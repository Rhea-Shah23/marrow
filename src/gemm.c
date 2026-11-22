#include "gemm.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TP 4            /* token pairs per tile: 8 tokens */
#define RP 2            /* weight row pairs per tile: 4 rows */

static void *alloc16(size_t n)
{
    void *p = NULL;

    return posix_memalign(&p, 16384, (n + 15) & ~(size_t)15 ? (n + 15) & ~(size_t)15 : 16) ? NULL : p;
}

int qbatch_init(qbatch *b, uint32_t max_tokens, uint32_t cols)
{
    size_t pairs;

    memset(b, 0, sizeof *b);
    b->cols = cols;
    b->blocks = cols / QK;
    b->cap = (max_tokens + 1) & ~1u;
    pairs = b->cap / 2;
    b->q = alloc16(pairs * b->blocks * 64);
    b->scale = alloc16(pairs * b->blocks * 2 * sizeof *b->scale);
    b->nsum = alloc16(pairs * b->blocks * 2 * sizeof *b->nsum);
    if (!b->q || !b->scale || !b->nsum) {
        qbatch_free(b);
        return -1;
    }
    return 0;
}

void qbatch_free(qbatch *b)
{
    free(b->q); free(b->scale); free(b->nsum);
    memset(b, 0, sizeof *b);
}

typedef struct {
    qbatch *b;
    const float *x;
    uint32_t n;
} qjob;

static void quantize_rows(void *ctx, uint32_t t0, uint32_t t1)
{
    qjob *j = ctx;
    qbatch *b = j->b;

    for (uint32_t t = t0; t < t1; t++) {
        const float *x = t < j->n ? j->x + (size_t)t * b->cols : NULL;
        uint32_t tp = t / 2, lane = t & 1;

        for (uint32_t blk = 0; blk < b->blocks; blk++) {
            size_t base = ((size_t)tp * b->blocks + blk);
            int8_t *dst = b->q + base * 64;
            float amax = 0.0f, d, id;
            int32_t isum = 0;

            if (x) {
                for (uint32_t i = 0; i < QK; i++) {
                    float v = fabsf(x[(size_t)blk * QK + i]);

                    if (v > amax)
                        amax = v;
                }
            }
            d = amax / 127.0f;
            id = d != 0.0f ? 1.0f / d : 0.0f;
            d = (float)(_Float16)d;

            for (uint32_t i = 0; i < QK; i++) {
                int8_t q = x ? (int8_t)roundf(x[(size_t)blk * QK + i] * id) : 0;

                dst[(i / 8) * 16 + lane * 8 + (i % 8)] = q;
                isum += q;
            }
            b->scale[base * 2 + lane] = d;
            b->nsum[base * 2 + lane] = -8.0f * d * (float)isum;
        }
    }
}

void qbatch_quantize(qbatch *b, pool *p, const float *x, uint32_t n)
{
    qjob j = { b, x, n };
    uint32_t padded = (n + 1) & ~1u;

    b->n = n;
    /* Tokens are paired in memory but independent in value, so splitting
     * them across threads is safe as long as no two threads share a pair. */
    pool_for(p, padded, 2, 0, quantize_rows, &j);
}

/* One tile: RP*2 weight rows by up to TP*2 tokens, over every block.
 *
 * Accumulators hold the 2x2 result tiles as float, one per (row pair, token
 * pair). Each block adds its 2x2 int32 sum, converted and scaled by
 * weight_scale * activation_scale, with the Q4_0 bias folded in by the nsum
 * term exactly as in the decode kernel. */
static void tile_q4(float *out, uint32_t stride, const qmat *w, const qbatch *x,
                    uint32_t r, uint32_t tp0, uint32_t ntp, uint32_t nrp)
{
    float32x4_t acc[RP][TP];
    const uint8x16_t mask = vdupq_n_u8(0x0F);

    for (uint32_t i = 0; i < RP; i++)
        for (uint32_t j = 0; j < TP; j++)
            acc[i][j] = vdupq_n_f32(0.0f);

    for (uint32_t b = 0; b < w->blocks; b++) {
        uint8x16_t wc[RP][4];
        float32x4_t S[RP];

        /* The four-row layout: vector j holds, for rows 0..3 in turn, four
         * source bytes. Zipping two of them at 32-bit granularity yields
         * [row0 | row1] and [row2 | row3] as 8-byte halves -- the row pairs
         * SMMLA wants -- so one group of four rows is two pairs. */
        {
            const uint8_t *q0 = w->qs + ((size_t)(r / 4) * w->blocks + b) * 64;
            uint32x4_t lo[4], hi[4];
            const _Float16 *sc = w->scale + ((size_t)(r / 4) * w->blocks + b) * 4;

            for (uint32_t k = 0; k < 4; k++) {
                const uint8x16_t v = vld1q_u8(q0 + 16 * k);

                lo[k] = vreinterpretq_u32_u8(vandq_u8(v, mask));
                hi[k] = vreinterpretq_u32_u8(vshrq_n_u8(v, 4));
            }
            wc[0][0] = vreinterpretq_u8_u32(vzip1q_u32(lo[0], lo[1]));
            wc[1][0] = vreinterpretq_u8_u32(vzip2q_u32(lo[0], lo[1]));
            wc[0][1] = vreinterpretq_u8_u32(vzip1q_u32(lo[2], lo[3]));
            wc[1][1] = vreinterpretq_u8_u32(vzip2q_u32(lo[2], lo[3]));
            wc[0][2] = vreinterpretq_u8_u32(vzip1q_u32(hi[0], hi[1]));
            wc[1][2] = vreinterpretq_u8_u32(vzip2q_u32(hi[0], hi[1]));
            wc[0][3] = vreinterpretq_u8_u32(vzip1q_u32(hi[2], hi[3]));
            wc[1][3] = vreinterpretq_u8_u32(vzip2q_u32(hi[2], hi[3]));
            S[0] = (float32x4_t){ (float)sc[0], (float)sc[0], (float)sc[1], (float)sc[1] };
            S[1] = (float32x4_t){ (float)sc[2], (float)sc[2], (float)sc[3], (float)sc[3] };
        }

        for (uint32_t j = 0; j < ntp; j++) {
            size_t base = (size_t)(tp0 + j) * x->blocks + b;
            const int8_t *xq = x->q + base * 64;
            const float32x2_t dx = vld1_f32(x->scale + base * 2);
            const float32x2_t ns = vld1_f32(x->nsum + base * 2);
            const float32x4_t X = vcombine_f32(dx, dx), N = vcombine_f32(ns, ns);
            const int8x16_t a0 = vld1q_s8(xq), a1 = vld1q_s8(xq + 16);
            const int8x16_t a2 = vld1q_s8(xq + 32), a3 = vld1q_s8(xq + 48);

            for (uint32_t i = 0; i < nrp; i++) {
                int32x4_t t = vdupq_n_s32(0);

                t = vusmmlaq_s32(t, wc[i][0], a0);
                t = vusmmlaq_s32(t, wc[i][1], a1);
                t = vusmmlaq_s32(t, wc[i][2], a2);
                t = vusmmlaq_s32(t, wc[i][3], a3);
                acc[i][j] = vfmaq_f32(acc[i][j], S[i], vfmaq_f32(N, vcvtq_f32_s32(t), X));
            }
        }
    }

    /* Lanes are (row0,tok0), (row0,tok1), (row1,tok0), (row1,tok1). */
    for (uint32_t i = 0; i < nrp; i++)
        for (uint32_t j = 0; j < ntp; j++) {
            size_t t = (size_t)(tp0 + j) * 2, row = r + 2 * i;

            out[t * stride + row]           = vgetq_lane_f32(acc[i][j], 0);
            out[t * stride + row + 1]       = vgetq_lane_f32(acc[i][j], 2);
            if (t + 1 < x->n) {     /* an odd batch ends in a padding token */
                out[(t + 1) * stride + row]     = vgetq_lane_f32(acc[i][j], 1);
                out[(t + 1) * stride + row + 1] = vgetq_lane_f32(acc[i][j], 3);
            }
        }
}

static void tile_q8(float *out, uint32_t stride, const qmat *w, const qbatch *x,
                    uint32_t r, uint32_t tp0, uint32_t ntp, uint32_t nrp)
{
    float32x4_t acc[RP][TP];

    for (uint32_t i = 0; i < RP; i++)
        for (uint32_t j = 0; j < TP; j++)
            acc[i][j] = vdupq_n_f32(0.0f);

    for (uint32_t b = 0; b < w->blocks; b++) {
        int8x16_t wc[RP][4];
        float32x4_t S[RP];

        for (uint32_t i = 0; i < nrp; i++) {
            const int8_t *q0 = (const int8_t *)w->qs + (size_t)(r + 2 * i) * w->row_bytes + (size_t)b * 32;
            const int8_t *q1 = q0 + w->row_bytes;
            const int64x2_t a0 = vreinterpretq_s64_s8(vld1q_s8(q0)), a1 = vreinterpretq_s64_s8(vld1q_s8(q0 + 16));
            const int64x2_t b0 = vreinterpretq_s64_s8(vld1q_s8(q1)), b1 = vreinterpretq_s64_s8(vld1q_s8(q1 + 16));
            const float d0 = (float)w->scale[(size_t)(r + 2 * i) * w->blocks + b];
            const float d1 = (float)w->scale[(size_t)(r + 2 * i + 1) * w->blocks + b];

            wc[i][0] = vreinterpretq_s8_s64(vzip1q_s64(a0, b0));
            wc[i][1] = vreinterpretq_s8_s64(vzip2q_s64(a0, b0));
            wc[i][2] = vreinterpretq_s8_s64(vzip1q_s64(a1, b1));
            wc[i][3] = vreinterpretq_s8_s64(vzip2q_s64(a1, b1));
            S[i] = (float32x4_t){ d0, d0, d1, d1 };
        }

        for (uint32_t j = 0; j < ntp; j++) {
            size_t base = (size_t)(tp0 + j) * x->blocks + b;
            const int8_t *xq = x->q + base * 64;
            const float32x2_t dx = vld1_f32(x->scale + base * 2);
            const float32x4_t X = vcombine_f32(dx, dx);
            const int8x16_t a0 = vld1q_s8(xq), a1 = vld1q_s8(xq + 16);
            const int8x16_t a2 = vld1q_s8(xq + 32), a3 = vld1q_s8(xq + 48);

            for (uint32_t i = 0; i < nrp; i++) {
                int32x4_t t = vdupq_n_s32(0);

                t = vmmlaq_s32(t, wc[i][0], a0);
                t = vmmlaq_s32(t, wc[i][1], a1);
                t = vmmlaq_s32(t, wc[i][2], a2);
                t = vmmlaq_s32(t, wc[i][3], a3);
                acc[i][j] = vfmaq_f32(acc[i][j], vmulq_f32(S[i], X), vcvtq_f32_s32(t));
            }
        }
    }

    for (uint32_t i = 0; i < nrp; i++)
        for (uint32_t j = 0; j < ntp; j++) {
            size_t t = (size_t)(tp0 + j) * 2, row = r + 2 * i;

            out[t * stride + row]           = vgetq_lane_f32(acc[i][j], 0);
            out[t * stride + row + 1]       = vgetq_lane_f32(acc[i][j], 2);
            if (t + 1 < x->n) {     /* an odd batch ends in a padding token */
                out[(t + 1) * stride + row]     = vgetq_lane_f32(acc[i][j], 1);
                out[(t + 1) * stride + row + 1] = vgetq_lane_f32(acc[i][j], 3);
            }
        }
}

void gemm_rows(float *out, uint32_t stride, const qmat *w, const qbatch *x,
               uint32_t r0, uint32_t r1)
{
    const uint32_t tpairs = (x->n + 1) / 2;

    for (uint32_t r = r0; r < r1; r += 2 * RP) {
        uint32_t nrp = (r1 - r) >= 2 * RP ? RP : 1;

        for (uint32_t tp = 0; tp < tpairs; tp += TP) {
            uint32_t ntp = tpairs - tp < TP ? tpairs - tp : TP;

            if (w->type == GGML_Q4_0)
                tile_q4(out, stride, w, x, r, tp, ntp, nrp);
            else
                tile_q8(out, stride, w, x, r, tp, ntp, nrp);
        }
    }
}

typedef struct {
    float *out;
    uint32_t stride;
    const qmat *w;
    const qbatch *x;
} gjob;

static void gemm_work(void *ctx, uint32_t b, uint32_t e)
{
    const gjob *j = ctx;

    gemm_rows(j->out, j->stride, j->w, j->x, b, e);
}

void gemm(pool *p, float *out, uint32_t stride, const qmat *w, const qbatch *x)
{
    gjob j = { out, stride, w, x };

    pool_for(p, w->rows, 2 * RP, 1, gemm_work, &j);
}

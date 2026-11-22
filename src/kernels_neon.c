#include "kernels_neon.h"

#include <arm_neon.h>

#define ROWS 4

/* Q4_0 on the four-row interleaved layout.
 *
 * One group is four rows. Per block: the integer accumulator starts at the
 * bias correction, four 16-byte loads bring in all four rows' packed weights,
 * each is split into low and high nibbles, and eight SDOT-by-element
 * instructions fold them against the activation block. Each lane of the
 * result is one row's block sum, so converting, scaling and accumulating
 * handles four rows with one instruction apiece. No horizontal reduction
 * exists anywhere in the loop; the accumulator is the four outputs.
 *
 * NG groups are processed together so each activation load feeds NG * 4 rows. */
#define NG 2

#define STEP(j)                                                                    \
    {                                                                              \
        const uint8x16_t v = vld1q_u8(p + 16 * (j));                               \
        t = vdotq_laneq_s32(t, vreinterpretq_s8_u8(vandq_u8(v, mask)), x0, j);     \
        t = vdotq_laneq_s32(t, vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), x1, j);      \
    }

static void q4_groups(float *out, const qmat *w, const qact *x, uint32_t g0, uint32_t ng)
{
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const uint8_t *q[NG];
    const __fp16 *s[NG];
    float32x4_t acc[NG];

    for (uint32_t i = 0; i < ng; i++) {
        q[i] = w->qs + (size_t)(g0 + i) * w->blocks * 64;
        s[i] = (const __fp16 *)w->scale + (size_t)(g0 + i) * w->blocks * 4;
        acc[i] = vdupq_n_f32(0.0f);
    }

    for (uint32_t b = 0; b < w->blocks; b++) {
        const int8x16_t x0 = vld1q_s8(x->q + (size_t)b * QK);
        const int8x16_t x1 = vld1q_s8(x->q + (size_t)b * QK + 16);
        const int32x4_t bias = vdupq_n_s32(x->nq[b]);
        const float dx = x->scale[b];

        for (uint32_t i = 0; i < ng; i++) {
            const uint8_t *p = q[i] + (size_t)b * 64;
            int32x4_t t = bias;

            STEP(0) STEP(1) STEP(2) STEP(3)
            acc[i] = vfmaq_f32(acc[i], vcvtq_f32_s32(t),
                               vmulq_n_f32(vcvt_f32_f16(vld1_f16(s[i] + 4 * b)), dx));
        }
    }
    for (uint32_t i = 0; i < ng; i++)
        vst1q_f32(out + 4 * (g0 + i), acc[i]);
}
#undef STEP

static void q8_rows(float *out, const qmat *w, const qact *x, uint32_t r)
{
    const uint8_t *q[ROWS];
    const _Float16 *s[ROWS];
    float32x4_t acc[ROWS];

    for (uint32_t i = 0; i < ROWS; i++) {
        q[i] = w->qs + (size_t)(r + i) * w->row_bytes;
        s[i] = w->scale + (size_t)(r + i) * w->blocks;
        acc[i] = vdupq_n_f32(0.0f);
    }

    for (uint32_t b = 0; b < w->blocks; b++) {
        const int8x16_t x0 = vld1q_s8(x->q + (size_t)b * QK);
        const int8x16_t x1 = vld1q_s8(x->q + (size_t)b * QK + 16);
        const float dx = x->scale[b];

        for (uint32_t i = 0; i < ROWS; i++) {
            const int8_t *p = (const int8_t *)q[i] + (size_t)b * QK;
            int32x4_t t = vdotq_s32(vdupq_n_s32(0), vld1q_s8(p), x0);

            t = vdotq_s32(t, vld1q_s8(p + 16), x1);
            acc[i] = vfmaq_n_f32(acc[i], vcvtq_f32_s32(t), (float)s[i][b] * dx);
        }
    }

    for (uint32_t i = 0; i < ROWS; i++)
        out[r + i] = vaddvq_f32(acc[i]);
}

/* Q4_1: nibbles are unsigned and at most 15, so they are valid int8 and go
 * straight into SDOT with no bias to remove. The minimum is a per-block
 * constant added to every weight, which contributes min * sum(x). */
static void q4_1_rows(float *out, const qmat *w, const qact *x, uint32_t r)
{
    const uint8x16_t mask = vdupq_n_u8(0x0F);

    for (uint32_t i = 0; i < ROWS; i++) {
        const uint8_t *q = w->qs + (size_t)(r + i) * w->row_bytes;
        const _Float16 *s = w->scale + (size_t)(r + i) * w->blocks;
        const _Float16 *mn = w->min + (size_t)(r + i) * w->blocks;
        float32x4_t acc = vdupq_n_f32(0.0f);
        float bias = 0.0f;

        for (uint32_t b = 0; b < w->blocks; b++) {
            const uint8x16_t p = vld1q_u8(q + (size_t)b * 16);
            int32x4_t t = vdotq_s32(vdupq_n_s32(0),
                                    vreinterpretq_s8_u8(vandq_u8(p, mask)),
                                    vld1q_s8(x->q + (size_t)b * QK));

            t = vdotq_s32(t, vreinterpretq_s8_u8(vshrq_n_u8(p, 4)),
                          vld1q_s8(x->q + (size_t)b * QK + 16));
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(t), (float)s[b] * x->scale[b]);
            bias += (float)mn[b] * x->sum[b];
        }
        out[r + i] = vaddvq_f32(acc) + bias;
    }
}

/* Q6_K: one row at a time. Each 128-weight half unpacks into eight 16-lane
 * vectors by recombining low nibbles from ql with 2-bit pieces from qh; every
 * vector has its own int8 group scale. Group products stay in int32 lanes,
 * weighted by the scale, and reduce once per super-block. */
static float q6k_row(const block_q6_k *blk, uint32_t n, const qact *x)
{
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m2 = vdupq_n_u8(0x03);
    const int8x16_t off = vdupq_n_s8(32);
    float32x4_t acc = vdupq_n_f32(0.0f);

    for (uint32_t b = 0; b < n; b++) {
        const int8_t *xq = x->qk + (size_t)b * QKK;
        const uint8_t *ql = blk[b].ql, *qh = blk[b].qh;
        const int8_t *sc = blk[b].scales;
        int32x4_t t = vdupq_n_s32(0);

        for (uint32_t half = 0; half < 2; half++) {
            const uint8x16_t l0 = vld1q_u8(ql), l1 = vld1q_u8(ql + 16);
            const uint8x16_t l2 = vld1q_u8(ql + 32), l3 = vld1q_u8(ql + 48);
            const uint8x16_t h0 = vld1q_u8(qh), h1 = vld1q_u8(qh + 16);
            int8x16_t v[8];

            v[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(h0, m2), 4)));
            v[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(vandq_u8(h1, m2), 4)));
            v[2] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l2, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h0, 2), m2), 4)));
            v[3] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l3, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h1, 2), m2), 4)));
            v[4] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h0, 4), m2), 4)));
            v[5] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h1, 4), m2), 4)));
            v[6] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l2, 4), vshlq_n_u8(vshrq_n_u8(h0, 6), 4)));
            v[7] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l3, 4), vshlq_n_u8(vshrq_n_u8(h1, 6), 4)));

            for (uint32_t i = 0; i < 8; i++) {
                int32x4_t p = vdotq_s32(vdupq_n_s32(0), vsubq_s8(v[i], off),
                                        vld1q_s8(xq + 16 * i));

                t = vmlaq_n_s32(t, p, sc[i]);
            }
            xq += 128; ql += 64; qh += 32; sc += 8;
        }
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(t), (float)blk[b].d * x->kscale[b]);
    }
    return vaddvq_f32(acc);
}

void neon_matvec(float *out, const qmat *w, const qact *x,
                 uint32_t r0, uint32_t r1)
{
    uint32_t r = r0;

    if (w->type == GGML_Q6_K) {
        for (; r < r1; r++)
            out[r] = q6k_row((const block_q6_k *)(w->qs + (size_t)r * w->row_bytes),
                             w->blocks, x);
        return;
    }
    if (w->type == GGML_Q4_0) {
        /* Slices must start on a group of four rows; every caller's does. */
        uint32_t g = r / 4, ge = r1 / 4;

        for (; g + NG <= ge; g += NG)
            q4_groups(out, w, x, g, NG);
        if (g < ge)
            q4_groups(out, w, x, g, ge - g);
        r = ge * 4;
        if (r < r1)
            qref_matvec(out, w, x, r, r1);
        return;
    }
    for (; r + ROWS <= r1; r += ROWS) {
        if (w->type == GGML_Q4_1)
            q4_1_rows(out, w, x, r);
        else
            q8_rows(out, w, x, r);
    }
    /* Tail rows go through the reference. Row counts here are all multiples
     * of four, so this is a correctness backstop, not a code path. */
    if (r < r1)
        qref_matvec(out, w, x, r, r1);
}

/* fp16 weights against a float vector. Four accumulators over 16 weights per
 * step; the conversion to float is the whole cost beyond the loads. This is
 * the unquantized baseline: it moves four times the bytes of Q4_0 per weight,
 * so it is the reference for what quantization buys. */
void neon_matvec_f16(float *out, const _Float16 *w, const float *x,
                     uint32_t n_in, uint32_t r0, uint32_t r1)
{
    for (uint32_t r = r0; r < r1; r++) {
        const __fp16 *row = (const __fp16 *)(w + (size_t)r * n_in);
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        float32x4_t a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
        uint32_t i = 0;

        for (; i + 16 <= n_in; i += 16) {
            const float16x8_t h0 = vld1q_f16(row + i), h1 = vld1q_f16(row + i + 8);

            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)), vld1q_f32(x + i));
            a1 = vfmaq_f32(a1, vcvt_high_f32_f16(h0), vld1q_f32(x + i + 4));
            a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h1)), vld1q_f32(x + i + 8));
            a3 = vfmaq_f32(a3, vcvt_high_f32_f16(h1), vld1q_f32(x + i + 12));
        }
        {
            float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));

            for (; i < n_in; i++)
                sum += (float)row[i] * x[i];
            out[r] = sum;
        }
    }
}

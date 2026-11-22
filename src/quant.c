#include "quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *alloc16(size_t n)
{
    void *p = NULL;

    n = (n + 15) & ~(size_t)15;
    if (posix_memalign(&p, 16384, n ? n : 16) != 0)
        return NULL;
    return p;
}

int quant_supported(uint32_t t)
{
    return t == GGML_Q4_0 || t == GGML_Q4_1 || t == GGML_Q8_0 || t == GGML_Q6_K;
}

int qact_init(qact *a, uint32_t n)
{
    memset(a, 0, sizeof *a);
    a->n = n;
    a->q = alloc16(n);
    a->scale = alloc16((size_t)(n / QK + 1) * sizeof *a->scale);
    a->sum = alloc16((size_t)(n / QK + 1) * sizeof *a->sum);
    a->nq = alloc16((size_t)(n / QK + 1) * sizeof *a->nq);
    a->qk = alloc16(n);
    a->kscale = alloc16((size_t)(n / QKK + 1) * sizeof *a->kscale);
    if (!a->q || !a->scale || !a->sum || !a->nq || !a->qk || !a->kscale) {
        qact_free(a);
        return -1;
    }
    return 0;
}

void qact_free(qact *a)
{
    free(a->q); free(a->scale); free(a->sum); free(a->nq); free(a->qk); free(a->kscale);
    memset(a, 0, sizeof *a);
}

/* Block-wise symmetric quantization to int8: scale is max|x| / 127, values
 * are x / scale rounded to nearest. The same recipe llama.cpp uses for the
 * activation side of every quantized dot product. */
void qact_quantize(qact *a, const float *x, uint32_t n)
{
    for (uint32_t b = 0; b < n / QK; b++) {
        const float *xb = x + (size_t)b * QK;
        float amax = 0.0f, d, id;
        int32_t isum = 0;

        for (uint32_t i = 0; i < QK; i++) {
            float v = fabsf(xb[i]);

            if (v > amax)
                amax = v;
        }
        d = amax / 127.0f;
        id = d != 0.0f ? 1.0f / d : 0.0f;
        a->scale[b] = (float)(_Float16)d;

        for (uint32_t i = 0; i < QK; i++) {
            int8_t q = (int8_t)roundf(xb[i] * id);

            a->q[(size_t)b * QK + i] = q;
            isum += q;
        }
        a->sum[b] = a->scale[b] * (float)isum;
        a->nq[b] = -8 * isum;
    }
}

/* Q8_K: 256-wide blocks. The scale is taken from the signed value of
 * largest magnitude, which is how ggml does it; the sign only flips the
 * rounding direction of ties, but matching it keeps the numbers identical. */
void qact_quantize_k(qact *a, const float *x, uint32_t n)
{
    for (uint32_t b = 0; b < n / QKK; b++) {
        const float *xb = x + (size_t)b * QKK;
        float amax = 0.0f, max = 0.0f, iscale;

        for (uint32_t i = 0; i < QKK; i++) {
            if (fabsf(xb[i]) > amax) {
                amax = fabsf(xb[i]);
                max = xb[i];
            }
        }
        if (amax == 0.0f) {
            a->kscale[b] = 0.0f;
            memset(a->qk + (size_t)b * QKK, 0, QKK);
            continue;
        }
        iscale = -127.0f / max;
        for (uint32_t i = 0; i < QKK; i++) {
            int v = (int)nearbyintf(iscale * xb[i]);

            a->qk[(size_t)b * QKK + i] = (int8_t)(v > 127 ? 127 : v);
        }
        a->kscale[b] = 1.0f / iscale;
    }
}

int qmat_repack(qmat *m, const gguf_tensor *t, uint32_t cols, uint32_t rows)
{
    uint32_t qk = t->type == GGML_Q6_K ? QKK : QK;
    uint32_t blocks = cols / qk;
    uint64_t nb = (uint64_t)rows * blocks;
    uint32_t data;

    if (!quant_supported(t->type) || cols % qk != 0)
        return -1;
    if (t->type == GGML_Q4_0 && rows % 4 != 0)
        return -1;          /* the four-row layout needs whole groups */

    memset(m, 0, sizeof *m);
    m->type = t->type;
    m->rows = rows;
    m->cols = cols;
    m->blocks = blocks;

    if (t->type == GGML_Q6_K) {
        m->row_bytes = blocks * (uint32_t)sizeof(block_q6_k);
        m->qs = (uint8_t *)t->data;
        return 0;
    }

    data = t->type == GGML_Q8_0 ? QK : QK / 2;
    m->owned = 1;
    m->row_bytes = blocks * data;
    m->qs = alloc16((size_t)nb * data);
    m->scale = alloc16((size_t)nb * sizeof *m->scale);
    if (t->type == GGML_Q4_1)
        m->min = alloc16((size_t)nb * sizeof *m->min);
    if (!m->qs || !m->scale || (t->type == GGML_Q4_1 && !m->min)) {
        qmat_free(m);
        return -1;
    }

    if (t->type == GGML_Q4_0) {
        m->interleave = 4;
        for (uint32_t g = 0; g < rows / 4; g++)
            for (uint32_t b = 0; b < blocks; b++) {
                uint8_t *dst = m->qs + ((size_t)g * blocks + b) * 64;

                for (uint32_t r = 0; r < 4; r++) {
                    const block_q4_0 *s = (const block_q4_0 *)t->data
                                          + (size_t)(4 * g + r) * blocks + b;

                    m->scale[((size_t)g * blocks + b) * 4 + r] = s->d;
                    for (uint32_t j = 0; j < 4; j++)
                        memcpy(dst + j * 16 + r * 4, s->qs + j * 4, 4);
                }
            }
        return 0;
    }

    for (uint64_t b = 0; b < nb; b++) {
        if (t->type == GGML_Q4_1) {
            const block_q4_1 *s = (const block_q4_1 *)t->data + b;

            m->scale[b] = s->d;
            m->min[b] = s->m;
            memcpy(m->qs + b * data, s->qs, data);
        } else {
            const block_q8_0 *s = (const block_q8_0 *)t->data + b;

            m->scale[b] = s->d;
            memcpy(m->qs + b * data, s->qs, data);
        }
    }
    return 0;
}

void qmat_free(qmat *m)
{
    if (m->owned)
        free(m->qs);
    free(m->scale);
    free(m->min);
    memset(m, 0, sizeof *m);
}

/* The 6-bit value, minus its bias, at position k of a Q6_K super-block, and
 * the group scale that applies to it. The packing is ggml's: each 128-weight
 * half stores four 32-wide planes, two nibbles of low bits sharing a byte and
 * four 2-bit high parts sharing another. */
static int q6k_value(const block_q6_k *b, uint32_t k, int *scale)
{
    uint32_t half = k / 128, r = k % 128;
    uint32_t plane = r / 32, l = r % 32;
    const uint8_t *ql = b->ql + half * 64;
    const uint8_t *qh = b->qh + half * 32;
    uint32_t lo = (plane & 1 ? ql[l + 32] : ql[l]);
    uint32_t hi = (qh[l] >> (2 * plane)) & 3;

    lo = plane >= 2 ? lo >> 4 : lo & 0x0F;
    *scale = b->scales[half * 8 + plane * 2 + l / 16];
    return (int)(lo | (hi << 4)) - 32;
}

void qref_matvec(float *out, const qmat *w, const qact *x,
                 uint32_t r0, uint32_t r1)
{
    for (uint32_t r = r0; r < r1; r++) {
        double sum = 0.0;

        if (w->type == GGML_Q6_K) {
            const block_q6_k *q = (const block_q6_k *)(w->qs + (size_t)r * w->row_bytes);

            for (uint32_t b = 0; b < w->blocks; b++) {
                int64_t isum = 0;

                for (uint32_t k = 0; k < QKK; k++) {
                    int sc;
                    int v = q6k_value(&q[b], k, &sc);

                    isum += (int64_t)sc * v * x->qk[(size_t)b * QKK + k];
                }
                sum += (double)isum * (double)(float)q[b].d * (double)x->kscale[b];
            }
        } else if (w->type == GGML_Q4_0) {
            /* Row r of an interleaved matrix: group r / 4, position r % 4
             * within it. Source byte m (0..15) of a block sits at vector
             * m / 4, offset 4 * (r % 4) + m % 4, and holds weight m in its
             * low nibble and weight m + 16 in its high one. */
            const uint8_t *g = w->qs + (size_t)(r / 4) * w->blocks * 64 + 4 * (r % 4);

            for (uint32_t b = 0; b < w->blocks; b++) {
                const int8_t *xb = x->q + (size_t)b * QK;
                int32_t dot = 0;

                for (uint32_t m = 0; m < 16; m++) {
                    uint8_t byte = g[(size_t)b * 64 + (m / 4) * 16 + m % 4];

                    dot += ((int32_t)(byte & 0x0F) - 8) * xb[m]
                         + ((int32_t)(byte >> 4) - 8) * xb[m + 16];
                }
                sum += (double)dot * (double)(float)w->scale[((size_t)(r / 4) * w->blocks + b) * 4 + r % 4]
                       * (double)x->scale[b];
            }
        } else {
            uint32_t data = w->type == GGML_Q8_0 ? QK : QK / 2;
            const uint8_t *q = w->qs + (size_t)r * w->row_bytes;
            const _Float16 *s = w->scale + (size_t)r * w->blocks;

            for (uint32_t b = 0; b < w->blocks; b++) {
                const uint8_t *wb = q + (size_t)b * data;
                const int8_t *xb = x->q + (size_t)b * QK;
                int32_t dot = 0;

                for (uint32_t j = 0; j < QK; j++) {
                    int v;

                    if (w->type == GGML_Q8_0)
                        v = (int8_t)wb[j];
                    else {
                        v = j < QK / 2 ? (wb[j] & 0x0F) : (wb[j - QK / 2] >> 4);
                        if (w->type == GGML_Q4_0)
                            v -= 8;
                    }
                    dot += v * xb[j];
                }
                sum += (double)dot * (double)(float)s[b] * (double)x->scale[b];
                if (w->type == GGML_Q4_1)
                    sum += (double)(float)w->min[(size_t)r * w->blocks + b]
                           * (double)x->sum[b];
            }
        }
        out[r] = (float)sum;
    }
}

float quant_file_get(const gguf_tensor *t, uint64_t i)
{
    uint64_t b;
    uint32_t j;

    if (t->type == GGML_Q6_K) {
        const block_q6_k *s = (const block_q6_k *)t->data + i / QKK;
        int sc, v = q6k_value(s, (uint32_t)(i % QKK), &sc);

        return (float)(v * sc) * (float)s->d;
    }

    b = i / QK;
    j = (uint32_t)(i % QK);
    if (t->type == GGML_Q4_0) {
        const block_q4_0 *s = (const block_q4_0 *)t->data + b;
        int v = j < QK / 2 ? (s->qs[j] & 0x0F) : (s->qs[j - QK / 2] >> 4);

        return (float)(v - 8) * (float)s->d;
    }
    if (t->type == GGML_Q4_1) {
        const block_q4_1 *s = (const block_q4_1 *)t->data + b;
        int v = j < QK / 2 ? (s->qs[j] & 0x0F) : (s->qs[j - QK / 2] >> 4);

        return (float)v * (float)s->d + (float)s->m;
    }
    if (t->type == GGML_Q8_0) {
        const block_q8_0 *s = (const block_q8_0 *)t->data + b;

        return (float)s->qs[j] * (float)s->d;
    }
    return 0.0f;
}

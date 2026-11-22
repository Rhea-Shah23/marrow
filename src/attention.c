#include "attention.h"

#include <arm_neon.h>
#include <math.h>
#include <string.h>

#define TILE 64
#define MAX_HEAD_DIM 256

static float dot(const float *a, const float *b, uint32_t n)
{
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    uint32_t i = 0;

    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    {
        float sum = vaddvq_f32(vaddq_f32(s0, s1));

        for (; i < n; i++)
            sum += a[i] * b[i];
        return sum;
    }
}

void attention_head(float *out, const float *q, const float *k, const float *v,
                    uint32_t kv_dim, uint32_t head_dim, uint32_t n_keys,
                    float scale)
{
    float acc[MAX_HEAD_DIM];
    float s[TILE];
    float m = -INFINITY, l = 0.0f;

    memset(acc, 0, head_dim * sizeof *acc);

    for (uint32_t t0 = 0; t0 < n_keys; t0 += TILE) {
        uint32_t n = n_keys - t0 < TILE ? n_keys - t0 : TILE;
        float tile_max = -INFINITY, corr, sum = 0.0f;

        for (uint32_t i = 0; i < n; i++) {
            s[i] = dot(q, k + (size_t)(t0 + i) * kv_dim, head_dim) * scale;
            if (s[i] > tile_max)
                tile_max = s[i];
        }

        /* Fold this tile into the running state: if it holds a new maximum,
         * everything accumulated so far was scaled against the old one and
         * is multiplied down to match. */
        if (tile_max > m) {
            corr = expf(m - tile_max);          /* 0 on the first tile */
            for (uint32_t d = 0; d < head_dim; d++)
                acc[d] *= corr;
            l *= corr;
            m = tile_max;
        }
        for (uint32_t i = 0; i < n; i++) {
            s[i] = expf(s[i] - m);
            sum += s[i];
        }
        l += sum;

        for (uint32_t i = 0; i < n; i++) {
            const float *vt = v + (size_t)(t0 + i) * kv_dim;
            const float32x4_t w = vdupq_n_f32(s[i]);
            uint32_t d = 0;

            for (; d + 4 <= head_dim; d += 4)
                vst1q_f32(acc + d, vfmaq_f32(vld1q_f32(acc + d), w, vld1q_f32(vt + d)));
            for (; d < head_dim; d++)
                acc[d] += s[i] * vt[d];
        }
    }

    {
        float inv = 1.0f / l;

        for (uint32_t d = 0; d < head_dim; d++)
            out[d] = acc[d] * inv;
    }
}

void ref_attention_head(float *out, float *scores, const float *q,
                        const float *k, const float *v, uint32_t kv_dim,
                        uint32_t head_dim, uint32_t n_keys, float scale)
{
    float max, sum = 0.0f;

    for (uint32_t t = 0; t < n_keys; t++) {
        const float *kt = k + (size_t)t * kv_dim;
        double d = 0.0;

        for (uint32_t i = 0; i < head_dim; i++)
            d += (double)q[i] * kt[i];
        scores[t] = (float)d * scale;
    }
    max = scores[0];
    for (uint32_t t = 1; t < n_keys; t++)
        if (scores[t] > max)
            max = scores[t];
    for (uint32_t t = 0; t < n_keys; t++) {
        scores[t] = expf(scores[t] - max);
        sum += scores[t];
    }
    memset(out, 0, head_dim * sizeof *out);
    for (uint32_t t = 0; t < n_keys; t++) {
        const float *vt = v + (size_t)t * kv_dim;

        for (uint32_t i = 0; i < head_dim; i++)
            out[i] += scores[t] / sum * vt[i];
    }
}

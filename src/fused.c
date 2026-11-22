#include "fused.h"
#include "kernels.h"

#include <math.h>

/* The block quantizer, applied to 32 values already in a local array. Kept
 * identical to qact_quantize so fused and unfused outputs match exactly. */
static void quantize_block(qact *a, uint32_t b, const float *v)
{
    float amax = 0.0f, d, id;
    int32_t isum = 0;

    for (uint32_t i = 0; i < QK; i++) {
        float m = fabsf(v[i]);

        if (m > amax)
            amax = m;
    }
    d = amax / 127.0f;
    id = d != 0.0f ? 1.0f / d : 0.0f;
    a->scale[b] = (float)(_Float16)d;

    for (uint32_t i = 0; i < QK; i++) {
        int8_t q = (int8_t)roundf(v[i] * id);

        a->q[(size_t)b * QK + i] = q;
        isum += q;
    }
    a->sum[b] = a->scale[b] * (float)isum;
    a->nsum[b] = -8.0f * a->sum[b];
}

void qact_quantize_rmsnorm(qact *a, const float *x, const gguf_tensor *gain,
                           uint32_t n, float eps)
{
    double acc = 0.0;
    float ss, scale;
    float v[QK];

    for (uint32_t i = 0; i < n; i++)
        acc += (double)x[i] * (double)x[i];
    ss = (float)(acc / n);
    scale = 1.0f / sqrtf(ss + eps);

    for (uint32_t b = 0; b < n / QK; b++) {
        for (uint32_t i = 0; i < QK; i++) {
            uint32_t k = b * QK + i;

            v[i] = x[k] * scale * ref_get(gain, k);
        }
        quantize_block(a, b, v);
    }
}

void qact_quantize_silu_mul(qact *a, const float *gate, const float *up,
                            uint32_t n)
{
    float v[QK];

    for (uint32_t b = 0; b < n / QK; b++) {
        for (uint32_t i = 0; i < QK; i++) {
            uint32_t k = b * QK + i;
            float g = gate[k];

            v[i] = g / (1.0f + expf(-g)) * up[k];
        }
        quantize_block(a, b, v);
    }
}

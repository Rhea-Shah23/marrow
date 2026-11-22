#include "kernels.h"

#include "quant.h"

#include <math.h>

float ref_get(const gguf_tensor *t, uint64_t i)
{
    switch (t->type) {
    case GGML_F32: {
        const float *p = (const float *)t->data;
        return p[i];
    }
    case GGML_F16: {
        const _Float16 *p = (const _Float16 *)t->data;
        return (float)p[i];
    }
    case GGML_Q4_0:
    case GGML_Q4_1:
    case GGML_Q8_0:
    case GGML_Q6_K:
        return quant_file_get(t, i);
    default:
        return 0.0f;        /* model_load rejects anything else */
    }
}

void ref_row(float *out, const gguf_tensor *w, uint32_t row, uint32_t n)
{
    uint64_t base = (uint64_t)row * n;

    for (uint32_t i = 0; i < n; i++)
        out[i] = ref_get(w, base + i);
}

void ref_matvec(float *out, const gguf_tensor *w, const float *x,
                uint32_t n_in, uint32_t n_out)
{
    for (uint32_t j = 0; j < n_out; j++) {
        uint64_t base = (uint64_t)j * n_in;
        float sum = 0.0f;

        for (uint32_t i = 0; i < n_in; i++)
            sum += ref_get(w, base + i) * x[i];
        out[j] = sum;
    }
}

void ref_rmsnorm(float *out, const float *x, const gguf_tensor *gain,
                 uint32_t n, float eps)
{
    float ss = 0.0f, scale;

    /* No mean subtraction and no bias: this is RMSNorm, not LayerNorm. The
     * sum accumulates in double because 2048 squared floats in a single
     * float accumulator lose more than the epsilon is worth. */
    double acc = 0.0;
    for (uint32_t i = 0; i < n; i++)
        acc += (double)x[i] * (double)x[i];
    ss = (float)(acc / n);

    scale = 1.0f / sqrtf(ss + eps);
    for (uint32_t i = 0; i < n; i++)
        out[i] = x[i] * scale * ref_get(gain, i);
}

void ref_softmax(float *x, uint32_t n)
{
    float max = x[0], sum = 0.0f;

    /* Subtracting the maximum first is not optional: attention scores reach
     * magnitudes where expf overflows to infinity. */
    for (uint32_t i = 1; i < n; i++)
        if (x[i] > max)
            max = x[i];

    for (uint32_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - max);
        sum += x[i];
    }
    for (uint32_t i = 0; i < n; i++)
        x[i] /= sum;
}

void ref_silu_mul(float *out, const float *gate, const float *up, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        float g = gate[i];

        out[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

void ref_rope(float *v, uint32_t n_heads, uint32_t head_dim, uint32_t pos,
              const float *inv_freq)
{
    for (uint32_t h = 0; h < n_heads; h++) {
        float *head = v + (size_t)h * head_dim;

        for (uint32_t i = 0; i < head_dim / 2; i++) {
            float angle = (float)pos * inv_freq[i];
            float c = cosf(angle), s = sinf(angle);
            float a = head[2 * i], b = head[2 * i + 1];

            head[2 * i]     = a * c - b * s;
            head[2 * i + 1] = a * s + b * c;
        }
    }
}

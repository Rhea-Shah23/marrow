/* Fused operations against the sequences they replace, byte for byte. */

#include "fused.h"
#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng = 0xBB67AE8584CAA73Bull;

static float frand(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (float)(uint32_t)(rng >> 32) / 4294967296.0f * 2.0f - 1.0f;
}

static int same(const qact *a, const qact *b, uint32_t n)
{
    return !memcmp(a->q, b->q, n) && !memcmp(a->scale, b->scale, n / QK * sizeof(float))
        && !memcmp(a->sum, b->sum, n / QK * sizeof(float))
        && !memcmp(a->nsum, b->nsum, n / QK * sizeof(float));
}

int main(void)
{
    const uint32_t n = 2048;
    float *x = malloc(n * sizeof *x), *g = malloc(n * sizeof *g), *u = malloc(n * sizeof *u);
    float *t = malloc(n * sizeof *t);
    gguf_tensor gain = { .type = GGML_F32, .data = (const uint8_t *)g, .n_elems = n };
    qact fused, plain;
    int failures = 0;

    for (uint32_t i = 0; i < n; i++) {
        x[i] = frand() * (i % 97 == 0 ? 30.0f : 1.0f);
        g[i] = 0.5f + frand();
        u[i] = frand() * 3.0f;
    }
    qact_init(&fused, n);
    qact_init(&plain, n);

    qact_quantize_rmsnorm(&fused, x, &gain, n, 1e-5f);
    ref_rmsnorm(t, x, &gain, n, 1e-5f);
    qact_quantize(&plain, t, n);
    if (!same(&fused, &plain, n)) {
        printf("\n  rmsnorm + quantize differs");
        failures++;
    }

    qact_quantize_silu_mul(&fused, x, u, n);
    ref_silu_mul(t, x, u, n);
    qact_quantize(&plain, t, n);
    if (!same(&fused, &plain, n)) {
        printf("\n  silu*up + quantize differs");
        failures++;
    }

    if (!failures)
        printf("fused ops are bit-identical  ");
    return failures != 0;
}

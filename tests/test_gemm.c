/* The batched kernel against the per-token oracle.
 *
 * Every token of a batch must come out exactly as if it had been multiplied
 * alone: same quantization, same integer products, so the only difference
 * allowed is float summation order. Batch sizes cover a single token, a
 * padded odd pair, a full tile of eight, and sizes either side of it, since
 * the tile loop has a remainder path.
 */

#include "gemm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures, cases;
static uint64_t rng = 0x1F83D9ABFB41BD6Bull;

static uint32_t rnd(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

static float frand(void)
{
    return (float)rnd() / 4294967296.0f * 2.0f - 1.0f;
}

static void run(uint32_t type, uint32_t rows, uint32_t cols, uint32_t n)
{
    size_t bsize = type == GGML_Q4_0 ? 18 : 34, nb = (size_t)rows * cols / QK;
    uint8_t *raw = malloc(nb * bsize);
    gguf_tensor t = { .type = type, .data = raw };
    qmat w;
    qbatch b;
    qact a;
    float *x = malloc((size_t)n * cols * sizeof *x);
    float *got = calloc((size_t)n * rows, sizeof *got);
    float *ref = calloc(rows, sizeof *ref);
    double worst = 0, peak = 0;

    for (size_t i = 0; i < nb * bsize; i++)
        raw[i] = (uint8_t)rnd();
    for (size_t k = 0; k < nb; k++) {
        _Float16 d = (_Float16)(frand() * 0.05f);

        memcpy(raw + k * bsize, &d, 2);
    }
    for (size_t i = 0; i < (size_t)n * cols; i++)
        x[i] = frand() * (i % 53 == 0 ? 5.0f : 1.0f);

    qmat_repack(&w, &t, cols, rows);
    qact_init(&a, cols);
    qbatch_init(&b, n, cols);
    qbatch_quantize(&b, NULL, x, n);
    gemm(NULL, got, rows, &w, &b);

    for (uint32_t tk = 0; tk < n; tk++) {
        qact_quantize(&a, x + (size_t)tk * cols, cols);
        qref_matvec(ref, &w, &a, 0, rows);
        for (uint32_t r = 0; r < rows; r++)
            if (fabs(ref[r]) > peak)
                peak = fabs(ref[r]);
        for (uint32_t r = 0; r < rows; r++) {
            double e = fabs(got[(size_t)tk * rows + r] - ref[r]);

            if (e > worst)
                worst = e;
        }
    }
    cases++;
    if (worst / peak > 1e-5) {
        printf("\n  %s %ux%u, %u tokens: worst %.3g of peak %.3g",
               type == GGML_Q4_0 ? "q4_0" : "q8_0", rows, cols, n, worst, peak);
        failures++;
    }
    qmat_free(&w); qact_free(&a); qbatch_free(&b);
    free(raw); free(x); free(got); free(ref);
}

int main(void)
{
    static const uint32_t ns[] = { 1, 2, 3, 7, 8, 9, 16, 33, 64 };

    for (int f = 0; f < 2; f++)
        for (size_t i = 0; i < sizeof ns / sizeof *ns; i++) {
            run(f ? GGML_Q8_0 : GGML_Q4_0, 64, 512, ns[i]);
            run(f ? GGML_Q8_0 : GGML_Q4_0, 12, 2048, ns[i]);  /* three row groups */
        }
    if (!failures)
        printf("%d shapes match the per-token oracle  ", cases);
    return failures != 0;
}

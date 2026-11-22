/* Quantized kernels against the definition.
 *
 * For each format: build a weight matrix out of random but valid blocks,
 * quantize a random activation, and compute the product three ways.
 *
 *   want  weights dequantized one element at a time from the file layout,
 *         times the dequantized activation, summed in double. Shares no code
 *         with the kernels; this is the format's definition.
 *   ref   qref_matvec on the repacked matrix.
 *   neon  neon_matvec on the same.
 *
 * ref has to match want, which checks the repacking and the oracle; neon has
 * to match ref, which is the correctness gate every fast kernel passes. The
 * Q6_K unpacking is also checked against ggml's own dequantization loop,
 * transcribed independently of the shortcut quant.c uses.
 */

#include "kernels_neon.h"
#include "quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static uint64_t rng = 0x9E3779B97F4A7C15ull;

static uint32_t rnd(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

static float frand(void)
{
    return (float)rnd() / 4294967296.0f * 2.0f - 1.0f;
}

/* ggml's dequantize_row_q6_K, verbatim in structure. */
static void ggml_dequant_q6k(const block_q6_k *x, float *y)
{
    const float d = (float)x->d;
    const uint8_t *ql = x->ql, *qh = x->qh;
    const int8_t *sc = x->scales;

    for (int n = 0; n < QKK; n += 128) {
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;

            y[l +  0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

static const char *name_of(uint32_t t)
{
    return t == GGML_Q4_0 ? "q4_0" : t == GGML_Q4_1 ? "q4_1"
         : t == GGML_Q8_0 ? "q8_0" : "q6_k";
}

static void test_format(uint32_t type, uint32_t rows, uint32_t cols)
{
    size_t bsize = type == GGML_Q4_0 ? 18 : type == GGML_Q4_1 ? 20
                 : type == GGML_Q8_0 ? 34 : 210;
    size_t qk = type == GGML_Q6_K ? QKK : QK;
    size_t nb = (size_t)rows * cols / qk;
    uint8_t *raw = malloc(nb * bsize);
    gguf_tensor t;
    qmat w;
    qact a;
    float *x = malloc(cols * sizeof *x);
    float *ref = malloc(rows * sizeof *ref), *neon = malloc(rows * sizeof *neon);
    float *dq = malloc(cols * sizeof *dq);
    double worst_ref = 0, worst_neon = 0, peak = 0;
    double *want = malloc(rows * sizeof *want);

    for (size_t i = 0; i < nb * bsize; i++)
        raw[i] = (uint8_t)rnd();
    /* Random bytes make arbitrary fp16 scales, some of them NaN. Overwrite the
     * scale fields with sensible values and leave everything else random. */
    for (size_t b = 0; b < nb; b++) {
        uint8_t *p = raw + b * bsize;
        _Float16 d = (_Float16)(frand() * 0.05f), m = (_Float16)(frand() * 0.5f);

        if (type == GGML_Q6_K)
            memcpy(p + 208, &d, 2);
        else {
            memcpy(p, &d, 2);
            if (type == GGML_Q4_1)
                memcpy(p + 2, &m, 2);
        }
    }

    memset(&t, 0, sizeof t);
    t.type = type;
    t.data = raw;
    t.n_elems = (uint64_t)rows * cols;
    if (qmat_repack(&w, &t, cols, rows) != 0 || qact_init(&a, cols) != 0) {
        printf("\n  %s: setup failed", name_of(type));
        failures++;
        return;
    }

    for (uint32_t i = 0; i < cols; i++)
        x[i] = frand() * (i % 97 == 0 ? 8.0f : 1.0f);
    qact_quantize(&a, x, cols);
    qact_quantize_k(&a, x, cols);

    /* Dequantized activation, in the form this format's dot product uses. */
    for (uint32_t i = 0; i < cols; i++)
        dq[i] = type == GGML_Q6_K ? (float)a.qk[i] * a.kscale[i / QKK]
                                  : (float)a.q[i] * a.scale[i / QK];

    for (uint32_t r = 0; r < rows; r++) {
        double s = 0;

        for (uint32_t k = 0; k < cols; k++)
            s += (double)quant_file_get(&t, (uint64_t)r * cols + k) * dq[k];
        want[r] = s;
        if (fabs(s) > peak)
            peak = fabs(s);
    }

    qref_matvec(ref, &w, &a, 0, rows);
    neon_matvec(neon, &w, &a, 0, rows);

    for (uint32_t r = 0; r < rows; r++) {
        double e1 = fabs(ref[r] - want[r]) / peak;
        double e2 = fabs(neon[r] - ref[r]) / peak;

        if (e1 > worst_ref) worst_ref = e1;
        if (e2 > worst_neon) worst_neon = e2;
    }
    if (worst_ref > 1e-5 || worst_neon > 1e-5) {
        printf("\n  %s: ref vs definition %.3g, neon vs ref %.3g",
               name_of(type), worst_ref, worst_neon);
        failures++;
    }

    if (type == GGML_Q6_K) {
        float y[QKK];
        double worst = 0;

        for (size_t b = 0; b < 8; b++) {
            ggml_dequant_q6k((const block_q6_k *)raw + b, y);
            for (uint32_t k = 0; k < QKK; k++) {
                double e = fabs(y[k] - quant_file_get(&t, b * QKK + k));

                if (e > worst) worst = e;
            }
        }
        if (worst > 0) {
            printf("\n  q6_k unpacking differs from ggml by %.3g", worst);
            failures++;
        }
    }

    qmat_free(&w);
    qact_free(&a);
    free(raw); free(x); free(ref); free(neon); free(dq); free(want);
}

int main(void)
{
    /* Q6_K row counts that are not multiples of anything exercise its row loop. */
    test_format(GGML_Q8_0, 64, 512);
    test_format(GGML_Q4_0, 64, 512);
    test_format(GGML_Q4_1, 64, 512);
    test_format(GGML_Q6_K, 64, 512);
    test_format(GGML_Q4_0, 72, 8192);
    test_format(GGML_Q6_K, 33, 2048);
    return failures != 0;
}

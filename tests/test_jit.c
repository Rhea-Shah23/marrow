/* Generated matvec kernels against the scalar oracle.
 *
 * Sweeps schedules, not just the default, because each knob changes the
 * emitted code: row count changes register allocation, unroll decides whether
 * there is a loop, temps changes which registers carry which values, and
 * prefetch adds instructions that must not change the answer. A schedule that
 * produces different numbers is a bug in the generator no matter how fast it
 * runs.
 */

#include "jit/jit.h"
#include "jit/tune.h"
#include "kernels_neon.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures, cases, rejected;

static uint64_t rng = 0x243F6A8885A308D3ull;

static uint32_t rnd(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

static float frand(void)
{
    return (float)rnd() / 4294967296.0f * 2.0f - 1.0f;
}

static void run(jit_ctx *j, uint32_t type, uint32_t rows, uint32_t cols,
                const ksched *s)
{
    size_t bsize = type == GGML_Q4_0 ? 18 : 34, nb = (size_t)rows * cols / QK;
    uint8_t *raw = malloc(nb * bsize);
    gguf_tensor t;
    qmat w;
    qact a;
    float *x = malloc(cols * sizeof *x);
    float *ref = malloc(rows * sizeof *ref), *got = malloc(rows * sizeof *got);
    kalgo algo = { type, cols / QK };
    const jit_kernel *k;
    double peak = 0, worst = 0;

    for (size_t i = 0; i < nb * bsize; i++)
        raw[i] = (uint8_t)rnd();
    for (size_t b = 0; b < nb; b++) {
        _Float16 d = (_Float16)(frand() * 0.05f);

        memcpy(raw + b * bsize, &d, 2);
    }
    memset(&t, 0, sizeof t);
    t.type = type;
    t.data = raw;
    t.n_elems = (uint64_t)rows * cols;
    qmat_repack(&w, &t, cols, rows);
    qact_init(&a, cols);
    for (uint32_t i = 0; i < cols; i++)
        x[i] = frand() * (i % 61 == 0 ? 6.0f : 1.0f);
    qact_quantize(&a, x, cols);

    qref_matvec(ref, &w, &a, 0, rows);
    memset(got, 0, rows * sizeof *got);

    {
        const char *why;

        /* Legal rejection (too many registers for this many rows and
         * temporaries) is the generator working, not failing. */
        if (ksched_check(&algo, s, &why) != 0) {
            rejected++;
            goto done;
        }
    }
    k = jit_trial(j, &algo, s);
    cases++;
    if (!k) {
        printf("\n  rows %u unroll %u temps %u: not generated", s->rows, s->unroll, s->temps);
        failures++;
    } else {
        jit_matvec(k, got, &w, &a, 0, rows);
        /* Asked for less than one tile the kernel must do nothing. A range
         * shorter than a tile is what the last piece of a dynamically
         * scheduled matrix looks like, and the generated loop would
         * otherwise run off the end of the weights. */
        jit_matvec(k, got, &w, &a, rows, rows);
        jit_matvec(k, got, &w, &a, rows - 1, rows);
        for (uint32_t r = 0; r < rows; r++)
            if (fabs(ref[r]) > peak)
                peak = fabs(ref[r]);
        for (uint32_t r = 0; r < rows; r++) {
            double e = fabs(got[r] - ref[r]) / peak;

            if (e > worst)
                worst = e;
        }
        if (worst > 1e-5) {
            printf("\n  %s rows %u unroll %u temps %u prefetch %u, %u blocks: rel err %.3g",
                   type == GGML_Q4_0 ? "q4_0" : "q8_0", s->rows, s->unroll,
                   s->temps, s->prefetch, algo.blocks, worst);
            failures++;
        }
    }

done:
    qmat_free(&w);
    qact_free(&a);
    free(raw); free(x); free(ref); free(got);
}

int main(void)
{
    jit_ctx *j = jit_create();
    static const uint32_t row_opts_q8[] = { 1, 2, 3, 4, 6, 8 };
    static const uint32_t row_opts_q4[] = { 4, 8, 12, 16 };
    static const uint32_t unroll_opts[] = { 4, 8, 16, 32 };

    if (!j)
        return 2;

    for (int fmt = 0; fmt < 2; fmt++) {
        uint32_t type = fmt ? GGML_Q8_0 : GGML_Q4_0;

        const uint32_t *row_opts = fmt ? row_opts_q8 : row_opts_q4;
        const size_t n_rows = fmt ? sizeof row_opts_q8 / sizeof *row_opts_q8
                                  : sizeof row_opts_q4 / sizeof *row_opts_q4;

        for (size_t r = 0; r < n_rows; r++)
            for (size_t u = 0; u < sizeof unroll_opts / sizeof *unroll_opts; u++)
                for (uint32_t t = 1; t <= 3; t++) {
                    ksched s = { row_opts[r], unroll_opts[u], t, (t == 3) ? 512 : 0 };
                    uint32_t rows = row_opts[r] * 12, cols = 2048;

                    run(j, type, rows, cols, &s);
                }
        /* Full unroll: one iteration, no loop. */
        {
            ksched s = { 4, 64, 2, 0 };

            run(j, type, 32, 2048, &s);
        }
        /* The FFN-down width. */
        {
            ksched s = { 4, 16, 2, 256 };

            run(j, type, 64, 8192, &s);
        }
        {
            ksched s = { 8, 32, 1, 0 };

            run(j, type, 64, 8192, &s);
        }
    }

    /* Everything the autotuner can ask for, not just a hand-picked grid. 840
     * rows is the least common multiple of every tile height, so each
     * schedule covers the matrix in whole tiles. */
    {
        static ksched all[4096];
        static const struct { uint32_t type, cols; } shapes[] = {
            { GGML_Q4_0, 2048 }, { GGML_Q4_0, 8192 }, { GGML_Q8_0, 2048 },
        };

        for (size_t k = 0; k < sizeof shapes / sizeof *shapes; k++) {
            kalgo algo = { shapes[k].type, shapes[k].cols / QK };
            size_t n = tune_enumerate(&algo, all, 4096);

            for (size_t i = 0; i < n; i++)
                run(j, shapes[k].type, 1680, shapes[k].cols, &all[i]);
        }
    }

    jit_destroy(j);
    if (!failures)
        printf("%d schedules match the oracle (%d rejected as illegal)  ", cases, rejected);
    return failures != 0;
}

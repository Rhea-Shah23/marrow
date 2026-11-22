/* Matvec kernels in isolation, streaming from memory.
 *
 * Runs one projection shape over many distinct weight matrices in rotation,
 * so the total exceeds every cache and each pass is served from DRAM, the way
 * a real decode step is. Reports the best of several sweeps (the minimum is
 * the measurement least contaminated by the rest of the system) as GB/s of
 * weight data.
 *
 *   kernel [--rows N] [--cols N] [--mats N] [--threads N] [--type q4_0|q8_0]
 *          [--sched R,U,T,P] [--csv]
 */

#include "forward.h"
#include "jit/jit.h"
#include "kernels_neon.h"
#include "quant.h"
#include "thread.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void)
{
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

typedef struct {
    float *out;
    const qmat *w;
    const qact *x;
    const jit_kernel *k;
    int mode;               /* 0 neon, 1 neon-sub, 2 jit */
} job;

static void work(void *ctx, uint32_t b, uint32_t e)
{
    job *j = ctx;

    if (j->mode == 2) {
        uint32_t tile = j->k->sched.rows, whole = b + (e - b) / tile * tile;

        jit_matvec(j->k, j->out, j->w, j->x, b, whole);
        b = whole;
    }
    if (b >= e)
        return;
    if (j->mode == 1)
        neon_matvec_sub(j->out, j->w, j->x, b, e);
    else
        neon_matvec(j->out, j->w, j->x, b, e);
}

int main(int argc, char **argv)
{
    uint32_t rows = 8192, cols = 2048, mats = 32, type = GGML_Q4_0;
    ksched sched = jit_default_sched;
    int csv = 0;
    pool *p;
    int dynamic;
    qmat *w;
    qact a;
    float *x, *out;
    jit_ctx *jc;
    const char *names[] = { "neon", "neon-sub", "jit" };

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--rows") && i + 1 < argc) rows = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cols") && i + 1 < argc) cols = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mats") && i + 1 < argc) mats = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--type") && i + 1 < argc)
            type = !strcmp(argv[++i], "q8_0") ? GGML_Q8_0 : GGML_Q4_0;
        else if (!strcmp(argv[i], "--sched") && i + 1 < argc) {
            unsigned r, u, t, pf;

            if (sscanf(argv[++i], "%u,%u,%u,%u", &r, &u, &t, &pf) != 4)
                return 2;
            sched = (ksched){ r, u, t, pf };
        } else if (!strcmp(argv[i], "--csv")) csv = 1;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            char buf[16];

            snprintf(buf, sizeof buf, "%s", argv[++i]);
            setenv("MARROW_THREADS", buf, 1);
        } else {
            fprintf(stderr, "usage: kernel [--rows N] [--cols N] [--mats N] "
                            "[--threads N] [--type q4_0|q8_0] [--sched R,U,T,P] [--csv]\n");
            return 2;
        }
    }

    p = pool_from_env(&dynamic);
    jc = jit_create();
    w = calloc(mats, sizeof *w);
    x = malloc(cols * sizeof *x);
    out = calloc(rows, sizeof *out);
    qact_init(&a, cols);

    {
        size_t bsize = type == GGML_Q4_0 ? 18 : 34;
        size_t nb = (size_t)rows * cols / QK;
        uint8_t *raw = malloc(nb * bsize);
        gguf_tensor t = { .type = type, .data = raw };

        srand(1);
        for (uint32_t m = 0; m < mats; m++) {
            for (size_t i = 0; i < nb * bsize; i++)
                raw[i] = (uint8_t)rand();
            for (size_t b = 0; b < nb; b++) {
                _Float16 d = (_Float16)0.01f;

                memcpy(raw + b * bsize, &d, 2);
            }
            qmat_repack(&w[m], &t, cols, rows);
        }
        free(raw);
    }
    for (uint32_t i = 0; i < cols; i++)
        x[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    qact_quantize(&a, x, cols);

    {
        kalgo algo = { type, cols / QK };
        const jit_kernel *k = jit_trial(jc, &algo, &sched);
        double bytes = (double)w[0].rows * w[0].row_bytes
                       + (double)w[0].rows * w[0].blocks * 2;

        if (!k) {
            fprintf(stderr, "kernel: schedule rejected\n");
            return 1;
        }
        if (csv)
            printf("kernel,threads,gb_per_s,ms_per_matrix\n");
        else
            printf("%u x %u %s, %u matrices (%.0f MB), %u threads, schedule rows=%u unroll=%u temps=%u prefetch=%u\n\n",
                   rows, cols, type == GGML_Q4_0 ? "q4_0" : "q8_0", mats,
                   bytes * mats / 1e6, pool_threads(p), sched.rows, sched.unroll,
                   sched.temps, sched.prefetch);

        for (int mode = type == GGML_Q4_0 ? 0 : 0; mode < 3; mode++) {
            double best = 1e30;

            if (mode == 1 && type != GGML_Q4_0)
                continue;
            for (int rep = 0; rep < 9; rep++) {
                double t0 = now_sec();

                for (uint32_t m = 0; m < mats; m++) {
                    job j = { out, &w[m], &a, k, mode };

                    pool_for(p, rows, mode == 2 ? sched.rows : 4, dynamic, work, &j);
                }
                if (rep >= 2 && now_sec() - t0 < best)
                    best = now_sec() - t0;
            }
            if (csv)
                printf("%s,%u,%.2f,%.4f\n", names[mode], pool_threads(p),
                       bytes * mats / best / 1e9, best / mats * 1e3);
            else
                printf("  %-9s %7.2f GB/s   %.3f ms per matrix\n", names[mode],
                       bytes * mats / best / 1e9, best / mats * 1e3);
        }
    }
    return 0;
}

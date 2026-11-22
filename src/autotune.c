#include "autotune.h"

#include "jit/tune.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_TIMED 48

static double now_sec(void)
{
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

typedef struct {
    kalgo algo;
    qmat mats[MAX_TIMED];
    uint32_t n;
} shape;

static shape *find_shape(shape *shapes, uint32_t *n, const matrix *mx)
{
    kalgo a = { mx->q.type, mx->q.blocks };

    for (uint32_t i = 0; i < *n; i++)
        if (shapes[i].algo.type == a.type && shapes[i].algo.blocks == a.blocks)
            return &shapes[i];
    shapes[*n].algo = a;
    shapes[*n].n = 0;
    return &shapes[(*n)++];
}

void model_autotune(model *m, pool *p, int dynamic, int verbose)
{
    shape shapes[8];
    uint32_t n_shapes = 0;
    const char *e = getenv("MARROW_TUNE"), *b = getenv("MARROW_TUNE_BUDGET");
    const char *lp = getenv("MARROW_TUNE_LOG");
    size_t budget = b ? (size_t)strtoul(b, NULL, 10) : 96;
    uint32_t threads = pool_threads(p);
    FILE *log = lp ? fopen(lp, "a") : NULL;

    if (!m->jit)
        return;

    /* Collect real matrices by shape, layer by layer, until each shape has
     * enough to blow through the caches. */
    for (uint32_t l = 0; l < m->n_layers; l++) {
        matrix *all[] = { &m->layers[l].attn_q, &m->layers[l].attn_k,
                          &m->layers[l].attn_v, &m->layers[l].attn_out,
                          &m->layers[l].ffn_gate, &m->layers[l].ffn_up,
                          &m->layers[l].ffn_down };

        for (size_t i = 0; i < sizeof all / sizeof *all; i++) {
            shape *s;

            if (!all[i]->jk || n_shapes >= 8)
                continue;
            s = find_shape(shapes, &n_shapes, all[i]);
            if (s->n < MAX_TIMED)
                s->mats[s->n++] = all[i]->q;
        }
    }

    for (uint32_t i = 0; i < n_shapes; i++) {
        shape *s = &shapes[i];
        ksched sched;
        const char *how = "cache";

        if (tune_cache_get(&s->algo, threads, &sched) != 0) {
            tune_data d = { s->mats, s->n, NULL, NULL };
            tune_result best = {0}, dflt = {0};
            uint32_t max_rows = 0;
            size_t done;
            double t0;

            if (e && strcmp(e, "0") == 0)
                continue;
            for (uint32_t k = 0; k < s->n; k++)
                if (s->mats[k].rows > max_rows)
                    max_rows = s->mats[k].rows;
            d.x = malloc(sizeof *d.x);
            d.out = calloc(max_rows + 8, sizeof *d.out);
            qact_init(d.x, s->mats[0].cols);
            {
                float *x = malloc(s->mats[0].cols * sizeof *x);

                for (uint32_t k = 0; k < s->mats[0].cols; k++)
                    x[k] = (float)((k * 2654435761u) % 1000) / 1000.0f - 0.5f;
                qact_quantize(d.x, x, s->mats[0].cols);
                free(x);
            }

            t0 = now_sec();
            tune_measure(m->jit, p, dynamic, &s->algo, &jit_default_sched, &d, &dflt);
            done = tune_search(m->jit, p, dynamic, &s->algo, &d, budget, &best, log);
            sched = best.sched;
            tune_cache_put(&s->algo, threads, &sched, best.gb_per_s);
            how = "search";
            if (verbose)
                fprintf(stderr, "autotune %s x%u: %zu schedules, %.1f -> %.1f GB/s (%.1fs)\n",
                        s->algo.type == GGML_Q4_0 ? "q4_0" : "q8_0", s->algo.blocks,
                        done, dflt.gb_per_s, best.gb_per_s,
                        now_sec() - t0);
            qact_free(d.x);
            free(d.x);
            free(d.out);
        }
        jit_retune(m->jit, &s->algo, &sched);
        if (verbose)
            fprintf(stderr, "kernel %s x%u: rows=%u unroll=%u temps=%u prefetch=%u (%s)\n",
                    s->algo.type == GGML_Q4_0 ? "q4_0" : "q8_0", s->algo.blocks,
                    sched.rows, sched.unroll, sched.temps, sched.prefetch, how);
    }
    if (log)
        fclose(log);
}

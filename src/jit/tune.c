#include "jit/tune.h"

#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>

#define MAX_CANDIDATES 4096

static double now_sec(void)
{
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

size_t tune_enumerate(const kalgo *a, ksched *out, size_t cap)
{
    static const uint32_t rows_q8[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    static const uint32_t rows_q4[] = { 4, 8, 12, 16 };
    const uint32_t *rows = a->type == GGML_Q4_0 ? rows_q4 : rows_q8;
    const size_t n_rows = a->type == GGML_Q4_0 ? sizeof rows_q4 / sizeof *rows_q4
                                                : sizeof rows_q8 / sizeof *rows_q8;
    static const uint32_t unroll[] = { 4, 8, 12, 16, 32, 64, 128, 256 };
    static const uint32_t temps[] = { 1, 2, 3, 4 };
    static const uint32_t prefetch[] = { 0, 256, 512, 1024, 2048, 4096 };
    size_t n = 0;

    for (size_t r = 0; r < n_rows; r++)
    for (size_t u = 0; u < sizeof unroll / sizeof *unroll; u++)
    for (size_t t = 0; t < sizeof temps / sizeof *temps; t++)
    for (size_t p = 0; p < sizeof prefetch / sizeof *prefetch; p++) {
        ksched s = { rows[r], unroll[u], temps[t], prefetch[p] };
        const char *why;

        if (ksched_check(a, &s, &why) == 0 && n < cap)
            out[n++] = s;
    }
    return n;
}

typedef struct {
    const tune_data *d;
    uint32_t mat;
    const jit_kernel *k;
} sweep;

static void sweep_work(void *ctx, uint32_t b, uint32_t e)
{
    const sweep *s = ctx;
    uint32_t tile = s->k->sched.rows, whole = b + (e - b) / tile * tile;
    const qmat *w = &s->d->mats[s->mat];

    jit_matvec(s->k, s->d->out, w, s->d->x, b, whole);
    /* A tail shorter than one tile is not timed: it is a handful of rows and
     * the same for every candidate of equal tile height. */
}

int tune_measure(jit_ctx *j, pool *p, int dynamic, const kalgo *a,
                 const ksched *s, const tune_data *d, tune_result *out)
{
    const jit_kernel *k = jit_trial(j, a, s);
    double best = 1e30, bytes = 0;
    uint32_t data = a->type == GGML_Q4_0 ? 16 : 32;

    if (!k)
        return -1;
    for (uint32_t m = 0; m < d->n_mats; m++)
        bytes += (double)d->mats[m].rows * d->mats[m].blocks * (data + 2);

    /* Two warm-up sweeps, then the best of five. The minimum is the
     * measurement least disturbed by whatever else the machine is doing. */
    for (int rep = 0; rep < 7; rep++) {
        double t0 = now_sec(), dt;

        for (uint32_t m = 0; m < d->n_mats; m++) {
            sweep sw = { d, m, k };

            pool_for(p, d->mats[m].rows, s->rows, dynamic, sweep_work, &sw);
        }
        dt = now_sec() - t0;
        if (rep >= 2 && dt < best)
            best = dt;
    }
    out->sched = *s;
    out->ms = best * 1e3;
    out->gb_per_s = bytes / best / 1e9;
    return 0;
}

size_t tune_search(jit_ctx *j, pool *p, int dynamic, const kalgo *a,
                   const tune_data *d, size_t max_eval, tune_result *best,
                   FILE *log)
{
    static ksched cand[MAX_CANDIDATES];
    size_t n = tune_enumerate(a, cand, MAX_CANDIDATES), done = 0;

    /* Fixed-seed shuffle, so a budget smaller than the space samples it
     * uniformly and the same budget always tries the same schedules. */
    {
        uint64_t r = 0x9E3779B97F4A7C15ull;

        for (size_t i = n; i > 1; i--) {
            size_t k;
            ksched t;

            r ^= r << 13; r ^= r >> 7; r ^= r << 17;
            k = (size_t)(r % i);
            t = cand[i - 1]; cand[i - 1] = cand[k]; cand[k] = t;
        }
    }
    /* The hand-picked default is always in the running, so the report can say
     * whether searching beat it. */
    {
        size_t at = n;

        for (size_t i = 0; i < n; i++)
            if (!memcmp(&cand[i], &jit_default_sched, sizeof(ksched)))
                at = i;
        if (at == n && n < MAX_CANDIDATES)
            cand[n++] = jit_default_sched;
        else if (at < n) {
            ksched t = cand[0];

            cand[0] = cand[at];
            cand[at] = t;
        }
    }

    best->gb_per_s = 0;
    for (size_t i = 0; i < n && done < max_eval; i++) {
        tune_result r;

        if (log) {
            fprintf(log, "# trying %u,%u,%u,%u\n", cand[i].rows, cand[i].unroll,
                    cand[i].temps, cand[i].prefetch);
            fflush(log);
        }
        if (tune_measure(j, p, dynamic, a, &cand[i], d, &r) != 0)
            continue;
        done++;
        if (log) {
            fprintf(log, "%s,%u,%u,%u,%u,%u,%.3f,%.4f\n",
                    a->type == GGML_Q4_0 ? "q4_0" : "q8_0", a->blocks,
                    r.sched.rows, r.sched.unroll, r.sched.temps,
                    r.sched.prefetch, r.gb_per_s, r.ms);
            fflush(log);
        }
        if (r.gb_per_s > best->gb_per_s)
            *best = r;
    }
    return done;
}

/* ---- cache -------------------------------------------------------------- */

static const char *chip(void)
{
    static char buf[128];
    size_t len = sizeof buf;

    if (!buf[0] && sysctlbyname("machdep.cpu.brand_string", buf, &len, NULL, 0) != 0)
        strcpy(buf, "unknown");
    for (char *c = buf; *c; c++)
        if (*c == ' ' || *c == '\t')
            *c = '_';
    return buf;
}

static int cache_path(char *out, size_t n, int make_dir)
{
    const char *e = getenv("MARROW_CACHE"), *h = getenv("HOME");
    char dir[512];

    if (e) {
        snprintf(out, n, "%s", e);
        return 0;
    }
    if (!h)
        return -1;
    snprintf(dir, sizeof dir, "%s/.cache", h);
    if (make_dir)
        mkdir(dir, 0755);
    snprintf(dir, sizeof dir, "%s/.cache/marrow", h);
    if (make_dir)
        mkdir(dir, 0755);
    snprintf(out, n, "%s/schedules.tsv", dir);
    return 0;
}

int tune_cache_get(const kalgo *a, uint32_t threads, ksched *out)
{
    char path[600], line[256], c[128];
    unsigned th, ty, bl, r, u, t, p;
    int hit = -1;
    FILE *fp;

    if (cache_path(path, sizeof path, 0) != 0 || !(fp = fopen(path, "r")))
        return -1;
    while (fgets(line, sizeof line, fp)) {
        if (sscanf(line, "v2 %127s %u %u %u %u %u %u %u", c, &th, &ty, &bl,
                   &r, &u, &t, &p) == 8
            && !strcmp(c, chip()) && th == threads && ty == a->type
            && bl == a->blocks) {
            *out = (ksched){ r, u, t, p };
            hit = 0;         /* later lines override earlier ones */
        }
    }
    fclose(fp);
    return hit;
}

void tune_cache_put(const kalgo *a, uint32_t threads, const ksched *s, double gbps)
{
    char path[600];
    FILE *fp;

    if (cache_path(path, sizeof path, 1) != 0 || !(fp = fopen(path, "a")))
        return;
    fprintf(fp, "v2 %s %u %u %u %u %u %u %u %.2f\n", chip(), threads, a->type,
            a->blocks, s->rows, s->unroll, s->temps, s->prefetch, gbps);
    fclose(fp);
}

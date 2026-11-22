/* Measures what marrow actually achieves, and against what ceiling.
 *
 * Reports prefill and decode separately, because they are limited by
 * different things -- arithmetic and memory bandwidth respectively -- and a
 * single blended tokens-per-second figure hides the only interesting part.
 *
 * The headline number is not tokens per second. It is the fraction of the
 * machine's measured read bandwidth that decode achieves, since that is what
 * says how much room is left. Pass --peak with the figure from bench/stream
 * to have it computed.
 */

#include "forward.h"
#include "gguf.h"
#include "model.h"
#include "sample.h"
#include "tokenizer.h"
#include "vocab.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void)
{
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;

    return x < y ? -1 : x > y ? 1 : 0;
}

/* Percentile of a sorted array, nearest-rank. */
static double pct(const double *sorted, size_t n, double p)
{
    size_t i = (size_t)(p / 100.0 * (double)n);

    return sorted[i >= n ? n - 1 : i];
}

static void usage(void)
{
    fprintf(stderr,
            "usage: decode <model.gguf> [--prompt TEXT] [--tokens N]\n"
            "              [--prefill N] [--peak GB/S] [--csv]\n");
}

int main(int argc, char **argv)
{
    const char *path = NULL, *prompt = "The capital of France is";
    uint32_t n_new = 32;
    double peak = 0;
    uint32_t want_prefill = 0;
    int csv = 0;

    gguf_file f;
    model m;
    vocab v;
    state st;
    tokens t = {0};
    double *gap = NULL;
    double t_start, t_prefill;
    uint32_t next = 0, produced = 0;
    int rc = 1;

    for (int i = 1; i < argc; i++) {
        if (argv[i][0] != '-' && !path)
            path = argv[i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc)
            prompt = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc)
            n_new = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--prefill") == 0 && i + 1 < argc)
            want_prefill = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--peak") == 0 && i + 1 < argc)
            peak = strtod(argv[++i], NULL);
        else if (strcmp(argv[i], "--csv") == 0)
            csv = 1;
        else {
            usage();
            return 2;
        }
    }
    if (!path || n_new == 0) {
        usage();
        return 2;
    }

    if (gguf_open(&f, path) != 0)
        return 1;
    if (model_load(&m, &f) != 0)
        goto close_file;
    if (vocab_load(&v, &f) != 0)
        goto free_model;
    if (tokenize(&v, prompt, strlen(prompt), 1, &t) != 0 || t.n == 0) {
        fprintf(stderr, "decode: cannot tokenize prompt\n");
        goto free_vocab;
    }
    /* --prefill N: stretch the prompt to N tokens by repeating it, so prefill
     * throughput can be measured on a batch big enough to mean something. */
    if (want_prefill > t.n) {
        size_t base = t.n;
        uint32_t *ids = realloc(t.ids, want_prefill * sizeof *ids);

        if (!ids)
            goto free_tokens;
        t.ids = ids;
        for (size_t i = base; i < want_prefill; i++)
            t.ids[i] = t.ids[1 + (i - 1) % (base - 1 ? base - 1 : 1)];
        t.n = want_prefill;
    }
    if (state_init(&st, &m, (uint32_t)t.n + n_new) != 0)
        goto free_tokens;

    gap = calloc(n_new, sizeof *gap);
    if (!gap)
        goto free_state;

    /* One token through the whole stack before timing. The weights are
     * mapped, so the first pass would otherwise be charged for faulting in
     * 2.5 GB, and Apple Silicon ramps core frequency under sustained load. */
    forward(&st, t.ids[0], 0);
    forward_prefill(&st, t.ids, (uint32_t)t.n, 0, (uint32_t)t.n, NULL, NULL);

    t_start = now_sec();
    next = sample_greedy(forward_prefill(&st, t.ids, (uint32_t)t.n, 0,
                                         (uint32_t)t.n, NULL, NULL), m.vocab);
    t_prefill = now_sec();

    st.profile = 1;
    for (uint32_t i = 0; i < n_new; i++) {
        uint32_t pos = (uint32_t)t.n + i;
        double a, b;

        if (pos >= st.max_seq || v.types[next] == TOKEN_CONTROL)
            break;

        a = now_sec();
        next = sample_greedy(forward(&st, next, pos), m.vocab);
        b = now_sec();
        gap[produced++] = b - a;
    }

    if (produced == 0) {
        fprintf(stderr, "decode: model stopped before producing a token\n");
        goto free_gap;
    }

    {
        double prefill_s = t_prefill - t_start;
        double sum = 0;
        double tps, achieved, util;

        for (uint32_t i = 0; i < produced; i++)
            sum += gap[i];
        qsort(gap, produced, sizeof *gap, cmp_double);

        tps = (double)produced / sum;

        /* Every weight is read once per token, so the data section is the
         * traffic. This ignores the KV cache, which is small at these
         * context lengths but grows with it. */
        achieved = (double)f.data_size * tps / 1e9;
        util = peak > 0 ? achieved / peak * 100.0 : 0;

        if (csv) {
            printf("prompt_tokens,ttft_s,decode_tokens,tok_per_s,"
                   "p50_ms,p99_ms,achieved_gb_per_s,peak_gb_per_s,util_pct\n");
            printf("%zu,%.4f,%u,%.3f,%.3f,%.3f,%.2f,%.2f,%.1f\n",
                   t.n, prefill_s, produced, tps,
                   pct(gap, produced, 50) * 1e3, pct(gap, produced, 99) * 1e3,
                   achieved, peak, util);
        } else {
            printf("model            %s\n", path);
            printf("weights          %.2f GB read per token\n",
                   (double)f.data_size / 1e9);
            printf("\nprefill\n");
            printf("  prompt         %zu tokens\n", t.n);
            printf("  time to first  %.3f s\n", prefill_s);
            printf("  rate           %.2f tok/s\n", (double)t.n / prefill_s);
            printf("\ndecode\n");
            printf("  generated      %u tokens\n", produced);
            printf("  rate           %.3f tok/s\n", tps);
            printf("  latency p50    %.2f ms\n", pct(gap, produced, 50) * 1e3);
            printf("  latency p99    %.2f ms\n", pct(gap, produced, 99) * 1e3);
            printf("  latency min    %.2f ms\n", gap[0] * 1e3);
            printf("  latency max    %.2f ms\n", gap[produced - 1] * 1e3);
            if (st.steps) {
                double tot = (double)st.ns_total;

                printf("\nwhere a decode step goes\n");
                printf("  matvec         %5.1f %%  (%.2f ms)\n", 100.0 * (double)st.ns_matvec / tot,
                       (double)st.ns_matvec / (double)st.steps / 1e6);
                printf("    of which the vocabulary projection %.2f ms\n",
                       (double)st.ns_output / (double)st.steps / 1e6);
                printf("  quantize x     %5.1f %%\n", 100.0 * (double)st.ns_quantize / tot);
                printf("  attention      %5.1f %%\n", 100.0 * (double)st.ns_attention / tot);
                printf("  everything else%5.1f %%  (norms, rope, silu, residuals)\n",
                       100.0 * (tot - (double)st.ns_matvec - (double)st.ns_quantize
                                - (double)st.ns_attention) / tot);
            }
            printf("\nbandwidth\n");
            printf("  achieved       %.2f GB/s\n", achieved);
            if (peak > 0) {
                printf("  measured peak  %.2f GB/s\n", peak);
                printf("  utilisation    %.1f%%\n", util);
            } else {
                printf("  utilisation    pass --peak from bench/stream\n");
            }
        }
    }
    rc = 0;

free_gap:
    free(gap);
free_state:
    state_free(&st);
free_tokens:
    tokens_free(&t);
free_vocab:
    vocab_free(&v);
free_model:
    model_free(&m);
close_file:
    gguf_close(&f);
    return rc;
}

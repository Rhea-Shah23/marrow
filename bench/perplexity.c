/* Perplexity, the quality half of every speed claim.
 *
 * Quantization trades accuracy for bandwidth, so a decode speedup means
 * nothing without a number saying what it cost. This produces that number.
 *
 * Method, matching llama.cpp's perplexity tool so the two can be compared
 * directly rather than approximately:
 *
 *   - Tokenize the whole file once, with a leading BOS.
 *   - Split into chunks of ctx tokens. Chunks do not overlap.
 *   - Run the model over each chunk, but score only the second half. The
 *     first half exists to give those predictions a context to condition on;
 *     scoring a token that has seen three tokens of history measures the
 *     prompt boundary rather than the model.
 *   - Perplexity is exp of the mean negative log likelihood over all scored
 *     tokens.
 *
 * Each chunk goes through the model as one prefill batch, so the cost is
 * governed by prefill throughput rather than decode speed. --chunks limits the
 * run for quick checks; leave it off for the full test split.
 */

#include "forward.h"
#include "gguf.h"
#include "model.h"
#include "tokenizer.h"
#include "vocab.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void)
{
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

/* log(sum(exp(x))) without overflowing. Attention-scale logits reach
 * magnitudes where a naive exp saturates to infinity. */
static double log_sum_exp(const float *x, uint32_t n)
{
    float max = x[0];
    double sum = 0.0;

    for (uint32_t i = 1; i < n; i++)
        if (x[i] > max)
            max = x[i];
    for (uint32_t i = 0; i < n; i++)
        sum += exp((double)x[i] - (double)max);
    return (double)max + log(sum);
}

typedef struct {
    const uint32_t *ids;
    uint32_t ctx, vocab;
    double nll;
    uint64_t scored;
} score_ctx;

/* logits[i] predicts token i+1, so the last position in a chunk has nothing in
 * this chunk to be scored against. */
static void score_one(void *p, uint32_t i, const float *logits)
{
    score_ctx *sc = p;

    if (i + 1 < sc->ctx) {
        sc->nll += log_sum_exp(logits, sc->vocab) - (double)logits[sc->ids[i + 1]];
        sc->scored++;
    }
}

static char *read_file(const char *path, size_t *len)
{
    FILE *fp = fopen(path, "rb");
    char *buf;
    long n;

    if (!fp) {
        fprintf(stderr, "perplexity: cannot open %s\n", path);
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    n = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    buf = malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, fp) != (size_t)n) {
        fprintf(stderr, "perplexity: cannot read %s\n", path);
        free(buf);
        fclose(fp);
        return NULL;
    }
    buf[n] = '\0';
    *len = (size_t)n;
    fclose(fp);
    return buf;
}

static void usage(void)
{
    fprintf(stderr,
            "usage: perplexity <model.gguf> <text file>\n"
            "                  [--ctx N] [--chunks N] [--csv]\n");
}

int main(int argc, char **argv)
{
    const char *model_path = NULL, *text_path = NULL;
    uint32_t ctx = 512, max_chunks = 0;
    int csv = 0;

    gguf_file f;
    model m;
    vocab v;
    state st;
    tokens t = {0};
    char *text = NULL;
    size_t text_len = 0;
    double nll = 0, t0;
    uint64_t scored = 0;
    uint32_t chunks = 0;
    int rc = 1;

    for (int i = 1; i < argc; i++) {
        if (argv[i][0] != '-' && !model_path)
            model_path = argv[i];
        else if (argv[i][0] != '-' && !text_path)
            text_path = argv[i];
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc)
            ctx = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--chunks") == 0 && i + 1 < argc)
            max_chunks = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--csv") == 0)
            csv = 1;
        else {
            usage();
            return 2;
        }
    }
    if (!model_path || !text_path || ctx < 4) {
        usage();
        return 2;
    }

    text = read_file(text_path, &text_len);
    if (!text)
        return 1;

    if (gguf_open(&f, model_path) != 0)
        goto free_text;
    if (model_load(&m, &f) != 0)
        goto close_file;
    if (vocab_load(&v, &f) != 0)
        goto free_model;

    if (ctx > m.context) {
        fprintf(stderr, "perplexity: ctx %u exceeds the model's %u\n",
                ctx, m.context);
        goto free_vocab;
    }

    if (!csv)
        fprintf(stderr, "tokenizing %.2f MB...\n", (double)text_len / 1e6);
    if (tokenize(&v, text, text_len, 1, &t) != 0) {
        fprintf(stderr, "perplexity: tokenize failed\n");
        goto free_vocab;
    }

    chunks = (uint32_t)(t.n / ctx);
    if (max_chunks && chunks > max_chunks)
        chunks = max_chunks;
    if (chunks == 0) {
        fprintf(stderr, "perplexity: %zu tokens is under one %u-token chunk\n",
                t.n, ctx);
        goto free_tokens;
    }

    if (state_init(&st, &m, ctx) != 0)
        goto free_tokens;
    if (state_reserve_batch(&st, ctx) != 0)
        goto free_state;

    if (!csv) {
        printf("tokens         %zu\n", t.n);
        printf("context        %u\n", ctx);
        printf("chunks         %u of %u available\n",
               chunks, (uint32_t)(t.n / ctx));
        printf("scoring        second half of each chunk\n\n");
    }

    t0 = now_sec();
    for (uint32_t c = 0; c < chunks; c++) {
        const uint32_t *ids = t.ids + (size_t)c * ctx;
        uint32_t first = ctx / 2;

        score_ctx sc = { ids, ctx, m.vocab, 0.0, 0 };

        /* The whole chunk goes through as one batch. Logits come back only
         * for the scored half, one position at a time. */
        if (!forward_prefill(&st, ids, ctx, 0, first, score_one, &sc)) {
            fprintf(stderr, "perplexity: prefill failed\n");
            goto free_state;
        }
        nll += sc.nll;
        scored += sc.scored;

        /* The cache holds absolute positions, and each chunk restarts at
         * position zero, so nothing carries over. Rewinding is implicit:
         * the next chunk overwrites from position zero and never reads past
         * its own current position. */

        if (!csv) {
            double elapsed = now_sec() - t0;

            printf("  chunk %2u/%u  ppl %8.4f  (%.0f s elapsed, %.0f s left)\n",
                   c + 1, chunks, exp(nll / (double)scored),
                   elapsed, elapsed / (c + 1) * (chunks - c - 1));
            fflush(stdout);
        }
    }

    {
        double ppl = exp(nll / (double)scored);

        if (csv) {
            printf("model,ctx,chunks,scored_tokens,perplexity\n");
            printf("%s,%u,%u,%llu,%.4f\n", model_path, ctx, chunks,
                   (unsigned long long)scored, ppl);
        } else {
            printf("\nscored         %llu tokens\n", (unsigned long long)scored);
            printf("perplexity     %.4f\n", ppl);
        }
    }
    rc = 0;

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
free_text:
    free(text);
    return rc;
}

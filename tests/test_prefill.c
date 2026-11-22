/* Batched prefill against feeding the same tokens one at a time.
 *
 * Both paths quantize activations with the same recipe and multiply the same
 * integers, so they agree to float rounding at every matrix product; what can
 * differ is rounding flips between layers (see test_forward). The checks are
 * therefore cosine similarity and the top token at every scored position, and
 * -- the part prefill can silently get wrong -- that decoding the next token
 * after a batched prompt gives the same answer as after a sequential one,
 * which only holds if the KV cache was filled correctly.
 */

#include "forward.h"
#include "gguf.h"
#include "model.h"
#include "sample.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t prompt[] = { 128000, 791, 6864, 315, 9822, 374, 12366, 13, 578, 1403, 6 };
#define N ((uint32_t)(sizeof prompt / sizeof *prompt))

typedef struct { float *rows; uint32_t vocab, from; } sink;

static void collect(void *ctx, uint32_t i, const float *l)
{
    sink *s = ctx;

    memcpy(s->rows + (size_t)(i - s->from) * s->vocab, l, s->vocab * sizeof *l);
}

static double cosine(const float *a, const float *b, uint32_t n)
{
    double d = 0, x = 0, y = 0;

    for (uint32_t i = 0; i < n; i++) {
        d += (double)a[i] * b[i];
        x += (double)a[i] * a[i];
        y += (double)b[i] * b[i];
    }
    return d / sqrt(x * y);
}

static int check(const char *path)
{
    gguf_file f;
    model m;
    state seq, bat;
    const uint32_t from = 4;
    sink sk;
    float *want;
    int rc = 0;

    if (gguf_open(&f, path) != 0)
        return 0;
    if (model_load(&m, &f) != 0 || state_init(&seq, &m, 32) != 0
        || state_init(&bat, &m, 32) != 0) {
        gguf_close(&f);
        return 1;
    }
    sk = (sink){ malloc((size_t)(N - from) * m.vocab * sizeof(float)), m.vocab, from };
    want = malloc((size_t)(N - from) * m.vocab * sizeof *want);

    for (uint32_t i = 0; i < N; i++) {
        const float *l = forward(&seq, prompt[i], i);

        if (i >= from)
            memcpy(want + (size_t)(i - from) * m.vocab, l, m.vocab * sizeof *l);
    }
    forward_prefill(&bat, prompt, N, 0, from, collect, &sk);

    for (uint32_t i = from; i < N; i++) {
        const float *a = want + (size_t)(i - from) * m.vocab;
        const float *b = sk.rows + (size_t)(i - from) * m.vocab;
        double c = cosine(a, b, m.vocab);

        if (c < 0.998 || sample_greedy(a, m.vocab) != sample_greedy(b, m.vocab)) {
            printf("\n  %s position %u: cosine %.6f, top %u vs %u", path, i, c,
                   sample_greedy(a, m.vocab), sample_greedy(b, m.vocab));
            rc = 1;
        }
    }

    /* The cache: one more token after each prompt. */
    {
        uint32_t next = 578;
        const float *a = forward(&seq, next, N);
        const float *b = forward(&bat, next, N);
        double c = cosine(a, b, m.vocab);

        if (c < 0.998 || sample_greedy(a, m.vocab) != sample_greedy(b, m.vocab)) {
            printf("\n  %s decode after prefill: cosine %.6f", path, c);
            rc = 1;
        }
    }

    /* A prompt split across two prefill calls must equal one call. */
    {
        state two;
        const float *a, *b;

        state_init(&two, &m, 32);
        forward_prefill(&two, prompt, 5, 0, 5, NULL, NULL);
        a = forward_prefill(&two, prompt + 5, N - 5, 5, N, NULL, NULL);
        b = forward_prefill(&bat, prompt, N, 0, N, NULL, NULL);
        if (cosine(a, b, m.vocab) < 0.998) {
            printf("\n  %s split prefill: cosine %.6f", path, cosine(a, b, m.vocab));
            rc = 1;
        }
        state_free(&two);
    }

    free(sk.rows); free(want);
    state_free(&seq); state_free(&bat);
    model_free(&m);
    gguf_close(&f);
    return rc;
}

int main(void)
{
    int rc = 0;

    rc |= check("models/Llama-3.2-1B-Instruct-Q8_0.gguf");
    rc |= check("models/Llama-3.2-1B-Instruct-Q4_0.gguf");
    return rc;
}

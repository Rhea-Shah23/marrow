#include "tokenizer.h"
#include "pretok.h"
#include "unicode.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void tokens_free(tokens *t)
{
    free(t->ids);
    t->ids = NULL;
    t->n = t->cap = 0;
}

static int tokens_push(tokens *t, uint32_t id)
{
    if (t->n == t->cap) {
        size_t cap = t->cap ? t->cap * 2 : 64;
        uint32_t *p = realloc(t->ids, cap * sizeof *p);

        if (!p)
            return -1;
        t->ids = p;
        t->cap = cap;
    }
    t->ids[t->n++] = id;
    return 0;
}

/* Merges one pre-token chunk in place.
 *
 * Starts from one symbol per byte and repeatedly joins the adjacent pair with
 * the lowest merge rank, which is the whole of BPE. Rank is priority: rule 0
 * was the first merge learned during training and always wins.
 *
 * Rescanning for the best pair after every merge is quadratic in the chunk
 * length, and that is deliberate. The pre-tokenizer keeps chunks to a handful
 * of bytes, so n is tiny and a heap would cost more to maintain than the scan
 * costs to run. */
static void merge_chunk(const vocab *v, uint32_t *sym, size_t *count)
{
    size_t n = *count;

    while (n > 1) {
        uint32_t best_rank = UINT32_MAX, best_id = 0;
        size_t best = (size_t)-1;

        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t merged;
            int64_t rank = vocab_merge_rank(v, sym[i], sym[i + 1], &merged);

            if (rank >= 0 && (uint32_t)rank < best_rank) {
                best_rank = (uint32_t)rank;
                best_id   = merged;
                best      = i;
            }
        }
        if (best == (size_t)-1)
            break;

        sym[best] = best_id;
        memmove(sym + best + 1, sym + best + 2,
                (n - best - 2) * sizeof *sym);
        n--;
    }
    *count = n;
}

int tokenize(const vocab *v, const char *text, size_t len, int add_bos, tokens *out)
{
    size_t pos = 0;

    if (add_bos && tokens_push(out, v->bos_id) != 0)
        return -1;

    while (pos < len) {
        size_t chunk = pretok_next(text + pos, len - pos);
        uint32_t stack[256];
        uint32_t *sym = stack;
        size_t count = 0;

        if (chunk == 0)
            break;                          /* cannot happen; see pretok.h */

        if (chunk > sizeof stack / sizeof stack[0]) {
            sym = malloc(chunk * sizeof *sym);
            if (!sym)
                return -1;
        }

        /* One symbol per byte, mapped through the byte encoding. BPE operates
         * on bytes rather than characters, which is what lets it represent
         * any input at all without an unknown token. */
        for (size_t i = 0; i < chunk; i++)
            sym[count++] = (uint32_t)v->byte_token[(unsigned char)text[pos + i]];

        merge_chunk(v, sym, &count);

        for (size_t i = 0; i < count; i++) {
            if (tokens_push(out, sym[i]) != 0) {
                if (sym != stack)
                    free(sym);
                return -1;
            }
        }
        if (sym != stack)
            free(sym);

        pos += chunk;
    }
    return 0;
}

size_t detokenize(const vocab *v, uint32_t id, char *buf, size_t cap)
{
    const gguf_str *t;
    size_t in = 0, out = 0;

    if (id >= v->n_tokens)
        return 0;

    /* Control tokens carry a printable name such as <|eot_id|>, but that name
     * is not text the model produced -- emitting it would put literal angle
     * brackets in the output. */
    if (v->types[id] == TOKEN_CONTROL)
        return 0;

    t = &v->tokens[id];
    while (in < t->len) {
        size_t len;
        uint32_t cp = utf8_decode(t->data + in, t->len - in, &len);
        int16_t b = cp < 512 ? v->cp_to_byte[cp] : -1;

        in += len;
        if (b < 0)
            continue;                       /* not part of the byte alphabet */
        if (out >= cap)
            return 0;
        buf[out++] = (char)b;
    }
    return out;
}

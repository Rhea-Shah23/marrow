#include "vocab.h"
#include "unicode.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Smallest power of two that keeps a table under about 70% full. Open
 * addressing degrades sharply past that and memory here is cheap -- the whole
 * vocabulary is a few megabytes. */
static uint32_t table_size(uint32_t n)
{
    uint32_t size = 16;

    while (size < n * 3 / 2)
        size <<= 1;
    return size;
}

static uint64_t hash_bytes(const void *p, size_t n)
{
    const uint8_t *b = p;
    uint64_t h = 0xcbf29ce484222325u;      /* FNV-1a */

    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 0x100000001b3u;
    }
    return h;
}

static uint64_t hash_u64(uint64_t x)
{
    /* splitmix64 finalizer. The pair keys are two dense id ranges glued
     * together, so the low bits alone would collide constantly. */
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9u;
    x ^= x >> 27; x *= 0x94d049bb133111ebu;
    x ^= x >> 31;
    return x;
}

/* The GPT-2 byte encoder.
 *
 * Bytes that are already printable ASCII or printable Latin-1 stand for
 * themselves. The remaining 68 are pushed up into U+0100 and above. The effect
 * is that every byte has a printable representation, so vocabulary strings
 * never contain a control character and are always valid UTF-8. A literal
 * space becomes U+0120, which is why splitting a merge rule on a space is
 * safe. */
static void build_byte_encoding(vocab *v)
{
    int taken[256] = {0};
    uint32_t next = 256;

    for (int i = 0; i < 512; i++)
        v->cp_to_byte[i] = -1;

    for (int b = '!'; b <= '~'; b++) taken[b] = 1;
    for (int b = 0xA1; b <= 0xAC; b++) taken[b] = 1;
    for (int b = 0xAE; b <= 0xFF; b++) taken[b] = 1;

    for (int b = 0; b < 256; b++) {
        uint32_t cp = taken[b] ? (uint32_t)b : next++;

        v->byte_to_cp[b] = cp;
        if (cp < 512)
            v->cp_to_byte[cp] = (int16_t)b;
    }
}

static void text_insert(vocab *v, uint32_t id)
{
    const gguf_str *s = &v->tokens[id];
    uint32_t i = (uint32_t)hash_bytes(s->data, s->len) & v->text_mask;

    /* First writer wins. Duplicate strings do occur in these vocabularies --
     * unused slots share placeholder text -- and the lower id is the real
     * one. */
    while (v->by_text[i] != 0) {
        const gguf_str *o = &v->tokens[v->by_text[i] - 1];

        if (o->len == s->len && memcmp(o->data, s->data, s->len) == 0)
            return;
        i = (i + 1) & v->text_mask;
    }
    v->by_text[i] = id + 1;
}

int32_t vocab_lookup(const vocab *v, const char *text, size_t len)
{
    uint32_t i = (uint32_t)hash_bytes(text, len) & v->text_mask;

    while (v->by_text[i] != 0) {
        const gguf_str *o = &v->tokens[v->by_text[i] - 1];

        if (o->len == len && memcmp(o->data, text, len) == 0)
            return (int32_t)(v->by_text[i] - 1);
        i = (i + 1) & v->text_mask;
    }
    return -1;
}

static void pair_insert(vocab *v, uint32_t a, uint32_t b, uint32_t rank, uint32_t result)
{
    uint64_t key = ((uint64_t)a << 32) | b;
    uint32_t i = (uint32_t)hash_u64(key) & v->pair_mask;

    while (v->pair_rank[i] != UINT32_MAX) {
        if (v->pair_key[i] == key)
            return;                 /* first rule wins, as in the file order */
        i = (i + 1) & v->pair_mask;
    }
    v->pair_key[i]    = key;
    v->pair_rank[i]   = rank;
    v->pair_result[i] = result;
    v->n_pairs++;
}

int64_t vocab_merge_rank(const vocab *v, uint32_t a, uint32_t b, uint32_t *result)
{
    uint64_t key = ((uint64_t)a << 32) | b;
    uint32_t i = (uint32_t)hash_u64(key) & v->pair_mask;

    while (v->pair_rank[i] != UINT32_MAX) {
        if (v->pair_key[i] == key) {
            *result = v->pair_result[i];
            return v->pair_rank[i];
        }
        i = (i + 1) & v->pair_mask;
    }
    return -1;
}

/* Walks a string array in the mapping, filling out[] with one gguf_str per
 * element. The array was already validated at parse time, so the only job here
 * is to record where each element begins. */
static int split_str_array(const gguf_kv *kv, gguf_str *out)
{
    const uint8_t *p = kv->val.arr.data;

    for (uint64_t i = 0; i < kv->val.arr.n; i++) {
        uint64_t len;

        memcpy(&len, p, sizeof len);
        p += sizeof len;
        out[i].data = (const char *)p;
        out[i].len  = len;
        p += len;
    }
    return 0;
}

static const gguf_kv *require(const gguf_file *f, const char *key,
                              gguf_type want, gguf_type elem)
{
    const gguf_kv *kv = gguf_find(f, key);

    if (!kv) {
        fprintf(stderr, "vocab: missing metadata key %s\n", key);
        return NULL;
    }
    if (kv->type != want) {
        fprintf(stderr, "vocab: %s is %s, expected %s\n",
                key, gguf_type_name(kv->type), gguf_type_name(want));
        return NULL;
    }
    if (want == GGUF_ARRAY && kv->val.arr.type != elem) {
        fprintf(stderr, "vocab: %s holds %s, expected %s\n",
                key, gguf_type_name(kv->val.arr.type), gguf_type_name(elem));
        return NULL;
    }
    return kv;
}

int vocab_load(vocab *v, const gguf_file *f)
{
    const gguf_kv *kv_tokens, *kv_types, *kv_merges, *kv;
    gguf_str *tokens = NULL, *merges = NULL;

    memset(v, 0, sizeof *v);
    build_byte_encoding(v);

    kv_tokens = require(f, "tokenizer.ggml.tokens", GGUF_ARRAY, GGUF_STRING);
    kv_types  = require(f, "tokenizer.ggml.token_type", GGUF_ARRAY, GGUF_I32);
    kv_merges = require(f, "tokenizer.ggml.merges", GGUF_ARRAY, GGUF_STRING);
    if (!kv_tokens || !kv_types || !kv_merges)
        return -1;

    if (kv_types->val.arr.n != kv_tokens->val.arr.n) {
        fprintf(stderr, "vocab: %llu tokens but %llu token types\n",
                (unsigned long long)kv_tokens->val.arr.n,
                (unsigned long long)kv_types->val.arr.n);
        return -1;
    }
    if (kv_tokens->val.arr.n > UINT32_MAX / 2) {
        fprintf(stderr, "vocab: vocabulary of %llu is implausible\n",
                (unsigned long long)kv_tokens->val.arr.n);
        return -1;
    }

    v->n_tokens = (uint32_t)kv_tokens->val.arr.n;
    v->n_merges = (uint32_t)kv_merges->val.arr.n;

    /* Token text stays in the mapping; this array only records where each one
     * starts, since the on-disk form is length-prefixed and not indexable. */
    tokens = calloc(v->n_tokens, sizeof *tokens);
    merges = calloc(v->n_merges, sizeof *merges);
    if (!tokens || !merges) {
        fprintf(stderr, "vocab: out of memory\n");
        goto fail;
    }
    split_str_array(kv_tokens, tokens);
    split_str_array(kv_merges, merges);

    v->tokens = tokens;
    v->types  = (const int32_t *)kv_types->val.arr.data;

    v->text_mask = table_size(v->n_tokens) - 1;
    v->by_text   = calloc(v->text_mask + 1, sizeof *v->by_text);
    if (!v->by_text) {
        fprintf(stderr, "vocab: out of memory\n");
        goto fail;
    }
    for (uint32_t i = 0; i < v->n_tokens; i++)
        text_insert(v, i);

    v->pair_mask   = table_size(v->n_merges) - 1;
    v->pair_key    = calloc(v->pair_mask + 1, sizeof *v->pair_key);
    v->pair_rank   = malloc((size_t)(v->pair_mask + 1) * sizeof *v->pair_rank);
    v->pair_result = calloc(v->pair_mask + 1, sizeof *v->pair_result);
    if (!v->pair_key || !v->pair_rank || !v->pair_result) {
        fprintf(stderr, "vocab: out of memory\n");
        goto fail;
    }
    for (uint32_t i = 0; i <= v->pair_mask; i++)
        v->pair_rank[i] = UINT32_MAX;

    for (uint32_t r = 0; r < v->n_merges; r++) {
        const gguf_str *m = &merges[r];
        const char *sp = memchr(m->data, ' ', m->len);
        int32_t a, b, joined;
        char buf[512];

        /* A merge rule is two token strings separated by a space. No token can
         * contain a literal space -- the byte encoder turns it into U+0120 --
         * so the first space is always the separator. */
        if (!sp) {
            fprintf(stderr, "vocab: merge %u has no separator\n", r);
            goto fail;
        }

        size_t alen = (size_t)(sp - m->data);
        size_t blen = m->len - alen - 1;

        a = vocab_lookup(v, m->data, alen);
        b = vocab_lookup(v, sp + 1, blen);
        if (a < 0 || b < 0)
            continue;               /* rule references a token we do not have */

        if (alen + blen >= sizeof buf)
            continue;
        memcpy(buf, m->data, alen);
        memcpy(buf + alen, sp + 1, blen);
        joined = vocab_lookup(v, buf, alen + blen);
        if (joined < 0)
            continue;               /* nothing to merge into */

        pair_insert(v, (uint32_t)a, (uint32_t)b, r, (uint32_t)joined);
    }

    /* Resolve the 256 single-byte tokens now. Byte-level BPE guarantees they
     * exist, but a vocabulary that is missing one would fail much later and
     * much less clearly, on whichever input happened to contain that byte. */
    for (int b = 0; b < 256; b++) {
        char buf[4];
        size_t len = utf8_encode(v->byte_to_cp[b], buf);

        v->byte_token[b] = vocab_lookup(v, buf, len);
        if (v->byte_token[b] < 0) {
            fprintf(stderr, "vocab: no token for byte 0x%02x (U+%04X)\n",
                    b, v->byte_to_cp[b]);
            goto fail;
        }
    }

    kv = gguf_find(f, "tokenizer.ggml.bos_token_id");
    v->bos_id = kv ? (uint32_t)kv->val.u : 0;
    kv = gguf_find(f, "tokenizer.ggml.eos_token_id");
    v->eos_id = kv ? (uint32_t)kv->val.u : 0;

    free(merges);
    return 0;

fail:
    free(merges);
    free(tokens);
    v->tokens = NULL;
    vocab_free(v);
    return -1;
}

void vocab_free(vocab *v)
{
    free((void *)v->tokens);
    free(v->by_text);
    free(v->pair_key);
    free(v->pair_rank);
    free(v->pair_result);
    memset(v, 0, sizeof *v);
}

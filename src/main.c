#include "forward.h"
#include "gguf.h"
#include "model.h"
#include "sample.h"
#include "tokenizer.h"
#include "vocab.h"

#include <inttypes.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

/* Metadata values are printed one per line and are meant to be eyeballed
 * against config.json, so anything long gets cut rather than wrapped. */
#define VALUE_WIDTH 56

static void print_str(gguf_str s)
{
    if (s.len <= VALUE_WIDTH) {
        printf("%.*s", (int)s.len, s.data);
        return;
    }
    printf("%.*s...", VALUE_WIDTH - 3, s.data);
}

static void print_value(const gguf_kv *kv)
{
    switch (kv->type) {
    case GGUF_U8: case GGUF_U16: case GGUF_U32: case GGUF_U64:
        printf("%" PRIu64, kv->val.u);
        break;
    case GGUF_BOOL:
        printf("%s", kv->val.u ? "true" : "false");
        break;
    case GGUF_I8: case GGUF_I16: case GGUF_I32: case GGUF_I64:
        printf("%" PRId64, kv->val.i);
        break;
    case GGUF_F32: case GGUF_F64:
        printf("%g", kv->val.f);
        break;
    case GGUF_STRING:
        print_str(kv->val.s);
        break;
    case GGUF_ARRAY:
        /* The contents of a 128k-entry token list are not useful here. The
         * element type and count are, since they are what the loader has to
         * agree with. */
        printf("%s[%" PRIu64 "]", gguf_type_name(kv->val.arr.type), kv->val.arr.n);
        break;
    default:
        printf("?");
        break;
    }
}

static void print_bytes(uint64_t n)
{
    if (n >= 1u << 30) printf("%6.1f GB", (double)n / (1u << 30));
    else if (n >= 1u << 20) printf("%6.1f MB", (double)n / (1u << 20));
    else if (n >= 1u << 10) printf("%6.1f KB", (double)n / (1u << 10));
    else printf("%6" PRIu64 " B ", n);
}

static void print_dims(const gguf_tensor *t)
{
    int w = 0;

    w += printf("[");
    for (uint32_t d = 0; d < t->n_dims; d++)
        w += printf("%s%" PRIu64, d ? ", " : "", t->dims[d]);
    w += printf("]");

    /* Pad so the byte counts line up in a column. */
    for (; w < 20; w++)
        printf(" ");
}

static int cmd_dump(const char *path)
{
    gguf_file f;

    if (gguf_open(&f, path) != 0)
        return 1;

    printf("path      %s\n", path);
    printf("size      %.2f GB\n", (double)f.size / 1e9);
    printf("version   %u\n", f.version);
    printf("tensors   %" PRIu64 "\n", f.n_tensors);
    printf("\nmetadata (%" PRIu64 ")\n", f.n_kv);

    for (uint64_t i = 0; i < f.n_kv; i++) {
        const gguf_kv *kv = &f.kv[i];

        printf("  %-40.*s %-4s  ", (int)kv->key.len, kv->key.data,
               gguf_type_name(kv->type));
        print_value(kv);
        printf("\n");
    }

    printf("\ntensors (%" PRIu64 "), data section %.2f GB\n",
           f.n_tensors, (double)f.data_size / 1e9);

    for (uint64_t i = 0; i < f.n_tensors; i++) {
        const gguf_tensor *t = &f.tensors[i];

        printf("  %-28.*s %-5s ", (int)t->name.len, t->name.data,
               ggml_type_name(t->type));
        print_dims(t);
        printf(" ");
        print_bytes(t->n_bytes);
        printf("\n");
    }

    gguf_close(&f);
    return 0;
}

static const char *token_class(int32_t t)
{
    switch (t) {
    case TOKEN_NORMAL:  return "normal";
    case TOKEN_UNKNOWN: return "unknown";
    case TOKEN_CONTROL: return "control";
    case TOKEN_USER:    return "user";
    case TOKEN_UNUSED:  return "unused";
    case TOKEN_BYTE:    return "byte";
    default:            return "?";
    }
}

static void show_token(const vocab *v, uint32_t id)
{
    if (id >= v->n_tokens) {
        printf("  %-8u (out of range)\n", id);
        return;
    }
    printf("  %-8u %-8s '%.*s'\n", id, token_class(v->types[id]),
           (int)v->tokens[id].len, v->tokens[id].data);
}

static int cmd_vocab(const char *path)
{
    gguf_file f;
    vocab v;
    uint32_t collisions = 0;

    if (gguf_open(&f, path) != 0)
        return 1;
    if (vocab_load(&v, &f) != 0) {
        gguf_close(&f);
        return 1;
    }

    printf("tokens        %u\n", v.n_tokens);
    printf("merges        %u\n", v.n_merges);
    printf("text table    %u slots, %.0f%% full\n",
           v.text_mask + 1, 100.0 * v.n_tokens / (v.text_mask + 1));
    printf("pair table    %u slots, %u of %u rules installed\n",
           v.pair_mask + 1, v.n_pairs, v.n_merges);

    /* Every token must be findable by its own text. A miss here means the
     * table is wrong in a way that would silently corrupt tokenization. */
    for (uint32_t i = 0; i < v.n_tokens; i++)
        if (vocab_lookup(&v, v.tokens[i].data, v.tokens[i].len) < 0)
            collisions++;
    printf("unfindable    %u\n", collisions);

    /* One number covering every token in id order. Comparing this against the
     * same computation over tokenizer.json checks all 128k entries at once,
     * which eyeballing a sample does not. */
    {
        uint64_t h = 0xcbf29ce484222325u;

        for (uint32_t i = 0; i < v.n_tokens; i++) {
            const gguf_str *t = &v.tokens[i];

            for (size_t k = 0; k < t->len; k++) {
                h ^= (uint8_t)t->data[k];
                h *= 0x100000001b3u;
            }
            h ^= 0xff;                  /* separator, so "ab"+"c" != "a"+"bc" */
            h *= 0x100000001b3u;
        }
        printf("vocab digest  %016llx\n", (unsigned long long)h);
    }

    printf("\nspecial\n");
    show_token(&v, v.bos_id);
    show_token(&v, v.eos_id);

    printf("\nfirst tokens\n");
    for (uint32_t i = 0; i < 4; i++)
        show_token(&v, i);

    printf("\nbyte encoding\n");
    printf("  ' ' (0x20) -> U+%04X\n", v.byte_to_cp[0x20]);
    printf("  'A' (0x41) -> U+%04X\n", v.byte_to_cp[0x41]);
    printf("  0x00       -> U+%04X\n", v.byte_to_cp[0x00]);

    vocab_free(&v);
    gguf_close(&f);
    return 0;
}

/* Splits a file of NUL-separated records, printing the ids for each on its
 * own line. Consumed by tools/compare_tokenizer.py. */
static int tokenize_file(const vocab *v, const char *path)
{
    static char buf[1 << 22];
    FILE *fp = fopen(path, "rb");
    size_t n, pos = 0;

    if (!fp) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    n = fread(buf, 1, sizeof buf, fp);
    fclose(fp);

    while (pos < n) {
        size_t end = pos;
        tokens t = {0};

        while (end < n && buf[end] != '\0')
            end++;

        if (tokenize(v, buf + pos, end - pos, 0, &t) != 0)
            return 1;
        for (size_t i = 0; i < t.n; i++)
            printf("%u%s", t.ids[i], i + 1 < t.n ? " " : "");
        printf("\n");

        tokens_free(&t);
        pos = end + 1;
    }
    return 0;
}

/* Encodes then decodes every record and reports any that do not come back
 * byte for byte. Byte-level BPE is lossless by construction, so a failure here
 * means the byte alphabet or the decode path is wrong, not the merges. */
static int roundtrip_file(const vocab *v, const char *path)
{
    static char buf[1 << 22];
    static char back[1 << 16];
    FILE *fp = fopen(path, "rb");
    size_t n, pos = 0, records = 0, bad = 0;

    if (!fp) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    n = fread(buf, 1, sizeof buf, fp);
    fclose(fp);

    while (pos < n) {
        size_t end = pos, out = 0;
        tokens t = {0};

        while (end < n && buf[end] != '\0')
            end++;

        if (tokenize(v, buf + pos, end - pos, 0, &t) != 0)
            return 1;
        for (size_t i = 0; i < t.n; i++)
            out += detokenize(v, t.ids[i], back + out, sizeof back - out);

        if (out != end - pos || memcmp(back, buf + pos, out) != 0) {
            if (bad < 5)
                printf("record %zu: %zu bytes in, %zu out\n", records, end - pos, out);
            bad++;
        }
        records++;
        tokens_free(&t);
        pos = end + 1;
    }

    printf("%zu records, %zu round-trip failures\n", records, bad);
    return bad ? 1 : 0;
}

static int cmd_tokenize(const char *path, const char *arg, int from_file)
{
    gguf_file f;
    vocab v;
    tokens t = {0};
    int rc;

    if (gguf_open(&f, path) != 0)
        return 1;
    if (vocab_load(&v, &f) != 0) {
        gguf_close(&f);
        return 1;
    }

    if (from_file == 1) {
        rc = tokenize_file(&v, arg);
        goto done;
    }
    if (from_file == 2) {
        rc = roundtrip_file(&v, arg);
        goto done;
    }

    rc = tokenize(&v, arg, strlen(arg), 1, &t);
    if (rc != 0) {
        fprintf(stderr, "tokenize: out of memory\n");
        goto done;
    }

    printf("%zu tokens\n", t.n);
    for (size_t i = 0; i < t.n; i++) {
        char text[64];
        size_t len = detokenize(&v, t.ids[i], text, sizeof text);

        printf("  %-8u '%.*s'\n", t.ids[i], (int)len, text);
    }

done:
    tokens_free(&t);
    vocab_free(&v);
    gguf_close(&f);
    return rc;
}

static int cmd_model(const char *path)
{
    gguf_file f;
    model m;
    uint64_t weights = 0;

    if (gguf_open(&f, path) != 0)
        return 1;
    if (model_load(&m, &f) != 0) {
        gguf_close(&f);
        return 1;
    }

    for (uint64_t i = 0; i < f.n_tensors; i++)
        weights += f.tensors[i].n_elems;

    printf("layers        %u\n", m.n_layers);
    printf("d_model       %u\n", m.d_model);
    printf("heads         %u query, %u kv (%u per group)\n",
           m.n_heads, m.n_kv_heads, m.gqa_ratio);
    printf("head_dim      %u\n", m.head_dim);
    printf("ffn_hidden    %u\n", m.ffn_hidden);
    printf("vocab         %u\n", m.vocab);
    printf("context       %u\n", m.context);
    printf("rope base     %g\n", (double)m.rope_base);
    printf("rms eps       %g\n", (double)m.rms_eps);
    printf("rope scaling  %s\n", m.rope_freqs ? "yes (rope_freqs.weight)" : "none");
    printf("output proj   %s\n",
           m.output == m.token_embd ? "tied to token_embd" : "separate");
    printf("parameters    %.2f B\n", (double)weights / 1e9);

    /* Per-token decode traffic: every weight is read once. This is the
     * numerator of the bandwidth utilisation figure the project reports, so
     * it is worth printing next to the shapes it comes from. */
    printf("weight bytes  %.2f GB per token\n", (double)f.data_size / 1e9);

    model_free(&m);
    gguf_close(&f);
    return 0;
}

/* Runs a prompt and writes every position's logits to a file as raw f32,
 * shaped [tokens][vocab]. Consumed by tools/compare_logits.py.
 *
 * This path uses the reference kernels throughout, so it converts an fp16
 * weight to float for every multiply-accumulate. It is slow on purpose --
 * correctness first, and this is the oracle the fast paths answer to. */
static int cmd_logits(const char *path, const char *text, const char *out_path)
{
    gguf_file f;
    model m;
    vocab v;
    state st;
    tokens t = {0};
    FILE *out = NULL;
    int rc = 1;

    if (gguf_open(&f, path) != 0)
        return 1;
    if (model_load(&m, &f) != 0)
        goto close_file;
    if (vocab_load(&v, &f) != 0)
        goto free_model;
    if (tokenize(&v, text, strlen(text), 1, &t) != 0) {
        fprintf(stderr, "logits: tokenize failed\n");
        goto free_vocab;
    }
    if (t.n == 0) {
        fprintf(stderr, "logits: empty prompt\n");
        goto free_tokens;
    }
    if (state_init(&st, &m, (uint32_t)t.n) != 0)
        goto free_tokens;

    if (out_path) {
        out = fopen(out_path, "wb");
        if (!out) {
            fprintf(stderr, "logits: cannot write %s\n", out_path);
            goto free_state;
        }
    }

    for (size_t i = 0; i < t.n; i++) {
        const float *l = forward(&st, t.ids[i], (uint32_t)i);

        if (out && fwrite(l, sizeof *l, m.vocab, out) != m.vocab) {
            fprintf(stderr, "logits: short write\n");
            goto close_out;
        }
    }

    /* Summarise the final position, which is the one that picks the next
     * token, so a human can sanity check before running the full diff. */
    {
        const float *l = st.logits;
        uint32_t top[5];

        for (int k = 0; k < 5; k++) {
            uint32_t best = 0;

            for (uint32_t j = 1; j < m.vocab; j++) {
                int seen = 0;

                for (int q = 0; q < k; q++)
                    seen |= top[q] == j;
                if (!seen && l[j] > l[best])
                    best = j;
            }
            top[k] = best;
        }

        printf("%zu tokens, %u logits each\n", t.n, m.vocab);
        printf("top 5 at final position\n");
        for (int k = 0; k < 5; k++) {
            char buf[64];
            size_t len = detokenize(&v, top[k], buf, sizeof buf);

            printf("  %-8u %9.4f  '%.*s'\n", top[k], (double)l[top[k]],
                   (int)len, buf);
        }
    }
    rc = 0;

close_out:
    if (out)
        fclose(out);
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

static int cmd_run(const char *path, const char *prompt, uint32_t n_new)
{
    gguf_file f;
    model m;
    vocab v;
    state st;
    tokens t = {0};
    uint32_t pos = 0, next = 0;
    int rc = 1;

    if (gguf_open(&f, path) != 0)
        return 1;
    if (model_load(&m, &f) != 0)
        goto close_file;
    if (vocab_load(&v, &f) != 0)
        goto free_model;
    if (tokenize(&v, prompt, strlen(prompt), 1, &t) != 0 || t.n == 0) {
        fprintf(stderr, "run: cannot tokenize prompt\n");
        goto free_vocab;
    }
    if (state_init(&st, &m, (uint32_t)t.n + n_new) != 0)
        goto free_tokens;

    fputs(prompt, stdout);
    fflush(stdout);

    /* Prefill. Every prompt token still goes through one at a time, since
     * nothing here batches yet -- that is what phase 8 is for. */
    for (; pos < t.n; pos++)
        next = sample_greedy(forward(&st, t.ids[pos], pos), m.vocab);

    for (uint32_t i = 0; i < n_new && pos < st.max_seq; i++, pos++) {
        char buf[64];
        size_t len;

        /* Any control token means the model is finished. Emitting one would
         * put a literal <|eot_id|> in the output. */
        if (v.types[next] == TOKEN_CONTROL)
            break;

        len = detokenize(&v, next, buf, sizeof buf);
        fwrite(buf, 1, len, stdout);
        fflush(stdout);

        next = sample_greedy(forward(&st, next, pos), m.vocab);
    }
    printf("\n");
    rc = 0;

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

static void usage(void)
{
    fprintf(stderr,
            "usage: marrow dump     <model.gguf>\n"
            "       marrow vocab    <model.gguf>\n"
            "       marrow model    <model.gguf>\n"
            "       marrow tokenize <model.gguf> <text>\n"
            "       marrow tokenize <model.gguf> --file <records>\n"
            "       marrow logits   <model.gguf> <text> [out.f32]\n"
            "       marrow run      <model.gguf> <prompt> [n_tokens]\n");
}

int main(int argc, char **argv)
{
    if (argc == 3 && strcmp(argv[1], "dump") == 0)
        return cmd_dump(argv[2]);
    if (argc == 3 && strcmp(argv[1], "vocab") == 0)
        return cmd_vocab(argv[2]);
    if (argc == 3 && strcmp(argv[1], "model") == 0)
        return cmd_model(argv[2]);
    if ((argc == 4 || argc == 5) && strcmp(argv[1], "logits") == 0)
        return cmd_logits(argv[2], argv[3], argc == 5 ? argv[4] : NULL);
    if (argc == 4 && strcmp(argv[1], "run") == 0)
        return cmd_run(argv[2], argv[3], 32);
    if (argc == 5 && strcmp(argv[1], "run") == 0) {
        long n = strtol(argv[4], NULL, 10);

        if (n <= 0 || n > 4096) {
            fprintf(stderr, "run: token count must be 1..4096\n");
            return 2;
        }
        return cmd_run(argv[2], argv[3], (uint32_t)n);
    }
    if (argc == 4 && strcmp(argv[1], "tokenize") == 0)
        return cmd_tokenize(argv[2], argv[3], 0);
    if (argc == 5 && strcmp(argv[1], "tokenize") == 0
        && strcmp(argv[3], "--file") == 0)
        return cmd_tokenize(argv[2], argv[4], 1);
    if (argc == 5 && strcmp(argv[1], "tokenize") == 0
        && strcmp(argv[3], "--roundtrip") == 0)
        return cmd_tokenize(argv[2], argv[4], 2);

    usage();
    return 2;
}

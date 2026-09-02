#include "gguf.h"

#include <inttypes.h>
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

static void usage(void)
{
    fprintf(stderr, "usage: marrow dump <model.gguf>\n");
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "dump") == 0 && argc == 3)
        return cmd_dump(argv[2]);

    usage();
    return 2;
}

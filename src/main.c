#include "gguf.h"

#include <stdio.h>
#include <string.h>

static int cmd_dump(const char *path)
{
    gguf_file f;

    if (gguf_open(&f, path) != 0)
        return 1;

    printf("path      %s\n", path);
    printf("size      %.2f GB\n", (double)f.size / 1e9);
    printf("version   %u\n", f.version);
    printf("tensors   %llu\n", (unsigned long long)f.n_tensors);
    printf("metadata  %llu\n", (unsigned long long)f.n_kv);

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

#ifndef MARROW_GGUF_H
#define MARROW_GGUF_H

#include <stddef.h>
#include <stdint.h>

/* A GGUF file mapped into memory.
 *
 * The mapping stays live for as long as the model is in use. Tensor data is
 * read straight out of it and never copied, so closing the file invalidates
 * every pointer handed out from it. */
typedef struct {
    const uint8_t *base;
    size_t         size;
    int            fd;

    uint32_t version;
    uint64_t n_tensors;
    uint64_t n_kv;
} gguf_file;

/* Both return 0 on success. On failure gguf_open has already written a reason
 * to stderr and left *f untouched. */
int  gguf_open(gguf_file *f, const char *path);
void gguf_close(gguf_file *f);

#endif /* MARROW_GGUF_H */

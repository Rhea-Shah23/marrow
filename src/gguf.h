#ifndef MARROW_GGUF_H
#define MARROW_GGUF_H

#include <stddef.h>
#include <stdint.h>

/* Metadata value types, numbered as they appear on disk. */
typedef enum {
    GGUF_U8     = 0,
    GGUF_I8     = 1,
    GGUF_U16    = 2,
    GGUF_I16    = 3,
    GGUF_U32    = 4,
    GGUF_I32    = 5,
    GGUF_F32    = 6,
    GGUF_BOOL   = 7,
    GGUF_STRING = 8,
    GGUF_ARRAY  = 9,
    GGUF_U64    = 10,
    GGUF_I64    = 11,
    GGUF_F64    = 12,
    GGUF_TYPE_COUNT
} gguf_type;

/* Points into the mapping. Not NUL-terminated -- print with "%.*s". */
typedef struct {
    const char *data;
    uint64_t    len;
} gguf_str;

/* One metadata entry.
 *
 * Integers are widened to 64 bits regardless of how they were stored, because
 * callers care what a value means and not how many bytes it took. Strings and
 * arrays are left where they are and referenced by pointer. */
typedef struct {
    gguf_str  key;
    gguf_type type;
    union {
        uint64_t u;             /* unsigned ints, and bool */
        int64_t  i;
        double   f;
        gguf_str s;
        struct {
            gguf_type      type;
            uint64_t       n;
            const uint8_t *data;    /* first element, in the mapping */
        } arr;
    } val;
} gguf_kv;

typedef struct {
    const uint8_t *base;
    size_t         size;
    int            fd;

    uint32_t version;
    uint64_t n_tensors;
    uint64_t n_kv;

    gguf_kv *kv;                /* n_kv entries, owned */
} gguf_file;

/* Both return 0 on success. On failure gguf_open has already written a reason
 * to stderr and left *f untouched. */
int  gguf_open(gguf_file *f, const char *path);
void gguf_close(gguf_file *f);

const char    *gguf_type_name(gguf_type t);
const gguf_kv *gguf_find(const gguf_file *f, const char *key);

#endif /* MARROW_GGUF_H */

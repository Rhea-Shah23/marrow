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

/* ggml tensor types, numbered as they appear on disk. Only the ones we can
 * size are listed; anything else is rejected at load with its number, which is
 * more useful than a silently wrong byte count. */
typedef enum {
    GGML_F32  = 0,
    GGML_F16  = 1,
    GGML_Q4_0 = 2,
    GGML_Q4_1 = 3,
    GGML_Q8_0 = 8,
    GGML_Q6_K = 14,
} ggml_type;

#define GGUF_MAX_DIMS 4

typedef struct {
    gguf_str name;
    uint32_t type;
    uint32_t n_dims;
    uint64_t dims[GGUF_MAX_DIMS];

    /* Offset is relative to the data section; data is the absolute pointer it
     * resolves to, which is what every consumer actually wants. */
    uint64_t       offset;
    const uint8_t *data;
    uint64_t       n_bytes;
    uint64_t       n_elems;
} gguf_tensor;

typedef struct {
    const uint8_t *base;
    size_t         size;
    int            fd;

    uint32_t version;
    uint64_t n_tensors;
    uint64_t n_kv;

    gguf_kv     *kv;            /* n_kv entries, owned */
    gguf_tensor *tensors;       /* n_tensors entries, owned */

    const uint8_t *data;        /* start of the tensor data section */
    size_t         data_size;
} gguf_file;

/* Both return 0 on success. On failure gguf_open has already written a reason
 * to stderr and left *f untouched. */
int  gguf_open(gguf_file *f, const char *path);
void gguf_close(gguf_file *f);

const char        *gguf_type_name(gguf_type t);
const char        *ggml_type_name(uint32_t t);
const gguf_kv     *gguf_find(const gguf_file *f, const char *key);
const gguf_tensor *gguf_tensor_find(const gguf_file *f, const char *name);

#endif /* MARROW_GGUF_H */

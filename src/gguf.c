#include "gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* "GGUF" read as a little-endian u32. Everything in the format is
 * little-endian, which costs us nothing on ARM64 but would need byte swapping
 * to run anywhere else. */
#define GGUF_MAGIC 0x46554747u

/* v1 counted tensors and metadata pairs in 32 bits. v2 widened them to 64 and
 * v3 kept that layout, so the two are close enough to share a reader. Nothing
 * has shipped v1 in years and supporting it would mean a whole second path. */
#define GGUF_VERSION_MIN 2
#define GGUF_VERSION_MAX 3

/* Bounds-checked cursor over the mapping.
 *
 * A read past the end clears `ok` and returns zero, and every later read on
 * the same cursor does the same. That means a run of reads can go without a
 * check between each one, as long as `ok` is tested before the results are
 * used. Truncated files are the case this exists for, and one should not be
 * able to walk us off the end of the mapping. */
typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    int            ok;
} cursor;

static uint32_t rd_u32(cursor *c)
{
    uint32_t v;

    if (!c->ok || (size_t)(c->end - c->p) < sizeof v) {
        c->ok = 0;
        return 0;
    }
    /* memcpy rather than a cast: the fields are not guaranteed aligned and
     * clang turns this back into a single load anyway. */
    memcpy(&v, c->p, sizeof v);
    c->p += sizeof v;
    return v;
}

static uint64_t rd_u64(cursor *c)
{
    uint64_t v;

    if (!c->ok || (size_t)(c->end - c->p) < sizeof v) {
        c->ok = 0;
        return 0;
    }
    memcpy(&v, c->p, sizeof v);
    c->p += sizeof v;
    return v;
}

static gguf_str rd_str(cursor *c)
{
    gguf_str s = {NULL, 0};
    uint64_t len = rd_u64(c);

    if (!c->ok || len > (uint64_t)(c->end - c->p)) {
        c->ok = 0;
        return s;
    }
    s.data = (const char *)c->p;
    s.len  = len;
    c->p  += len;
    return s;
}

/* Byte width of the fixed-size types. Strings and arrays return 0 because
 * their length is not a property of the type. */
static size_t type_width(gguf_type t)
{
    switch (t) {
    case GGUF_U8: case GGUF_I8: case GGUF_BOOL:  return 1;
    case GGUF_U16: case GGUF_I16:                return 2;
    case GGUF_U32: case GGUF_I32: case GGUF_F32: return 4;
    case GGUF_U64: case GGUF_I64: case GGUF_F64: return 8;
    default:                                     return 0;
    }
}

/* Reads one fixed-width value, widening it into the union. */
static void rd_scalar(cursor *c, gguf_type t, gguf_kv *kv)
{
    size_t w = type_width(t);
    uint64_t raw = 0;

    if (!c->ok || (size_t)(c->end - c->p) < w) {
        c->ok = 0;
        return;
    }
    memcpy(&raw, c->p, w);
    c->p += w;

    switch (t) {
    case GGUF_U8: case GGUF_U16: case GGUF_U32: case GGUF_U64:
        kv->val.u = raw;
        break;
    case GGUF_BOOL:
        kv->val.u = raw != 0;
        break;
    /* Sign-extend by casting through the on-disk width. */
    case GGUF_I8:  kv->val.i = (int8_t)raw;  break;
    case GGUF_I16: kv->val.i = (int16_t)raw; break;
    case GGUF_I32: kv->val.i = (int32_t)raw; break;
    case GGUF_I64: kv->val.i = (int64_t)raw; break;
    case GGUF_F32: {
        float v;
        memcpy(&v, &raw, sizeof v);
        kv->val.f = v;
        break;
    }
    case GGUF_F64: {
        double v;
        memcpy(&v, &raw, sizeof v);
        kv->val.f = v;
        break;
    }
    default:
        c->ok = 0;
        break;
    }
}

/* Walks past an array body, leaving the cursor on whatever follows.
 *
 * Fixed-width elements can be stepped over arithmetically. Strings cannot --
 * each one has to be read to find where the next begins, so a large string
 * array costs a pass at load time. The token list is 128k strings and this is
 * the only time we walk it; the tokenizer builds its own index from it later. */
static void skip_array(cursor *c, gguf_type elem, uint64_t n)
{
    size_t w = type_width(elem);

    if (w != 0) {
        if (n > (uint64_t)(c->end - c->p) / w) {
            c->ok = 0;
            return;
        }
        c->p += n * w;
        return;
    }

    if (elem == GGUF_STRING) {
        for (uint64_t i = 0; i < n && c->ok; i++)
            rd_str(c);
        return;
    }

    /* Arrays of arrays are legal in the format and used by nothing we care
     * about. Refusing is better than guessing. */
    c->ok = 0;
}

static int read_metadata(gguf_file *f, cursor *c, const char *path)
{
    f->kv = calloc(f->n_kv, sizeof *f->kv);
    if (!f->kv) {
        fprintf(stderr, "gguf: out of memory for %llu metadata entries\n",
                (unsigned long long)f->n_kv);
        return -1;
    }

    for (uint64_t i = 0; i < f->n_kv; i++) {
        gguf_kv *kv = &f->kv[i];
        uint32_t t;

        kv->key = rd_str(c);
        t       = rd_u32(c);
        if (!c->ok)
            break;

        if (t >= GGUF_TYPE_COUNT) {
            fprintf(stderr, "gguf: %s: metadata key '%.*s' has unknown type %u\n",
                    path, (int)kv->key.len, kv->key.data, t);
            return -1;
        }
        kv->type = (gguf_type)t;

        if (kv->type == GGUF_STRING) {
            kv->val.s = rd_str(c);
        } else if (kv->type == GGUF_ARRAY) {
            uint32_t et = rd_u32(c);
            uint64_t n  = rd_u64(c);

            if (!c->ok)
                break;
            if (et >= GGUF_TYPE_COUNT) {
                fprintf(stderr, "gguf: %s: array '%.*s' has unknown element type %u\n",
                        path, (int)kv->key.len, kv->key.data, et);
                return -1;
            }
            kv->val.arr.type = (gguf_type)et;
            kv->val.arr.n    = n;
            kv->val.arr.data = c->p;
            skip_array(c, kv->val.arr.type, n);
        } else {
            rd_scalar(c, kv->type, kv);
        }
    }

    if (!c->ok) {
        fprintf(stderr, "gguf: %s: metadata block is truncated or malformed\n", path);
        return -1;
    }
    return 0;
}

/* Elements per block, and bytes per block.
 *
 * Quantized types store weights in fixed-size groups that share a scale, so a
 * tensor's byte count is (elements / block) * bytes, never elements * width.
 * Only the types we can actually read are here -- an unknown type is refused
 * by name rather than sized by guess. */
static int type_layout(uint32_t t, uint64_t *block, uint64_t *bytes)
{
    switch (t) {
    case GGML_F32:  *block = 1;  *bytes = 4;  return 0;
    case GGML_F16:  *block = 1;  *bytes = 2;  return 0;
    case GGML_Q4_0: *block = 32; *bytes = 18; return 0;   /* fp16 scale + 32 nibbles */
    case GGML_Q4_1: *block = 32; *bytes = 20; return 0;   /* fp16 scale, fp16 min, 32 nibbles */
    case GGML_Q8_0: *block = 32; *bytes = 34; return 0;   /* fp16 scale + 32 int8 */
    case GGML_Q6_K: *block = 256; *bytes = 210; return 0; /* 128 low + 64 high bits, 16 scales, fp16 */
    default:        return -1;
    }
}

const char *ggml_type_name(uint32_t t)
{
    switch (t) {
    case GGML_F32:  return "f32";
    case GGML_F16:  return "f16";
    case GGML_Q4_0: return "q4_0";
    case GGML_Q4_1: return "q4_1";
    case GGML_Q8_0: return "q8_0";
    case GGML_Q6_K: return "q6_k";
    default:        return "?";
    }
}

static int read_tensors(gguf_file *f, cursor *c, const char *path)
{
    uint64_t align = 32;
    const gguf_kv *kv = gguf_find(f, "general.alignment");

    /* Alignment is optional and defaults to 32. A value that is not a power of
     * two would make the padding arithmetic below meaningless. */
    if (kv && (kv->type == GGUF_U32 || kv->type == GGUF_U64)) {
        align = kv->val.u;
        if (align == 0 || (align & (align - 1)) != 0) {
            fprintf(stderr, "gguf: %s: alignment %llu is not a power of two\n",
                    path, (unsigned long long)align);
            return -1;
        }
    }

    f->tensors = calloc(f->n_tensors, sizeof *f->tensors);
    if (!f->tensors) {
        fprintf(stderr, "gguf: out of memory for %llu tensors\n",
                (unsigned long long)f->n_tensors);
        return -1;
    }

    for (uint64_t i = 0; i < f->n_tensors; i++) {
        gguf_tensor *t = &f->tensors[i];
        uint64_t block, bytes, elems = 1;

        t->name   = rd_str(c);
        t->n_dims = rd_u32(c);
        if (!c->ok)
            break;

        if (t->n_dims == 0 || t->n_dims > GGUF_MAX_DIMS) {
            fprintf(stderr, "gguf: %s: tensor '%.*s' has %u dimensions\n",
                    path, (int)t->name.len, t->name.data, t->n_dims);
            return -1;
        }
        for (uint32_t d = 0; d < t->n_dims; d++) {
            t->dims[d] = rd_u64(c);
            /* Guard the running product rather than checking it afterwards --
             * by then it has already wrapped. */
            if (t->dims[d] == 0 || elems > UINT64_MAX / t->dims[d]) {
                fprintf(stderr, "gguf: %s: tensor '%.*s' has an impossible shape\n",
                        path, (int)t->name.len, t->name.data);
                return -1;
            }
            elems *= t->dims[d];
        }
        t->type   = rd_u32(c);
        t->offset = rd_u64(c);
        if (!c->ok)
            break;

        if (type_layout(t->type, &block, &bytes) != 0) {
            fprintf(stderr, "gguf: %s: tensor '%.*s' has unsupported type %u\n",
                    path, (int)t->name.len, t->name.data, t->type);
            return -1;
        }
        if (elems % block != 0) {
            fprintf(stderr, "gguf: %s: tensor '%.*s' has %llu elements, "
                            "not a multiple of the %llu-element block\n",
                    path, (int)t->name.len, t->name.data,
                    (unsigned long long)elems, (unsigned long long)block);
            return -1;
        }
        t->n_elems = elems;
        t->n_bytes = elems / block * bytes;
    }

    if (!c->ok) {
        fprintf(stderr, "gguf: %s: tensor table is truncated\n", path);
        return -1;
    }

    /* Tensor data begins at the next alignment boundary after the table. */
    size_t used = (size_t)(c->p - f->base);
    size_t start = (used + align - 1) & ~(size_t)(align - 1);

    if (start > f->size) {
        fprintf(stderr, "gguf: %s: no room for tensor data\n", path);
        return -1;
    }
    f->data      = f->base + start;
    f->data_size = f->size - start;

    for (uint64_t i = 0; i < f->n_tensors; i++) {
        gguf_tensor *t = &f->tensors[i];

        if (t->offset > f->data_size || t->n_bytes > f->data_size - t->offset) {
            fprintf(stderr, "gguf: %s: tensor '%.*s' runs past the end of the file\n",
                    path, (int)t->name.len, t->name.data);
            return -1;
        }
        t->data = f->data + t->offset;
    }
    return 0;
}

const gguf_tensor *gguf_tensor_find(const gguf_file *f, const char *name)
{
    size_t n = strlen(name);

    for (uint64_t i = 0; i < f->n_tensors; i++) {
        const gguf_tensor *t = &f->tensors[i];
        if (t->name.len == n && memcmp(t->name.data, name, n) == 0)
            return t;
    }
    return NULL;
}

const char *gguf_type_name(gguf_type t)
{
    static const char *names[GGUF_TYPE_COUNT] = {
        "u8", "i8", "u16", "i16", "u32", "i32", "f32",
        "bool", "str", "arr", "u64", "i64", "f64",
    };
    return t < GGUF_TYPE_COUNT ? names[t] : "?";
}

const gguf_kv *gguf_find(const gguf_file *f, const char *key)
{
    size_t n = strlen(key);

    for (uint64_t i = 0; i < f->n_kv; i++) {
        const gguf_kv *kv = &f->kv[i];
        if (kv->key.len == n && memcmp(kv->key.data, key, n) == 0)
            return kv;
    }
    return NULL;
}

int gguf_open(gguf_file *f, const char *path)
{
    gguf_file out = {0};
    struct stat st;
    cursor c;
    uint32_t magic;

    out.fd = open(path, O_RDONLY);
    if (out.fd < 0) {
        fprintf(stderr, "gguf: cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }

    if (fstat(out.fd, &st) != 0) {
        fprintf(stderr, "gguf: cannot stat %s: %s\n", path, strerror(errno));
        close(out.fd);
        return -1;
    }
    out.size = (size_t)st.st_size;

    /* mmap rejects a zero-length mapping with EINVAL, which surfaces as a
     * baffling "Invalid argument" for the common case of an empty or
     * half-downloaded file. Check the size here, where we can say what is
     * actually wrong. 24 bytes is the fixed header: magic, version, and the
     * two counts. */
    if (out.size < 24) {
        fprintf(stderr, "gguf: %s is too short to hold a header (%zu bytes)\n",
                path, out.size);
        close(out.fd);
        return -1;
    }

    /* Mapped rather than read: the page cache then owns the residency
     * decision, startup does not wait on 2 GB of I/O, and page faults stay
     * visible to the profiler instead of hiding inside one big read(). */
    void *base = mmap(NULL, out.size, PROT_READ, MAP_PRIVATE, out.fd, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "gguf: cannot map %s: %s\n", path, strerror(errno));
        close(out.fd);
        return -1;
    }
    out.base = base;

    c.p   = out.base;
    c.end = out.base + out.size;
    c.ok  = 1;

    magic         = rd_u32(&c);
    out.version   = rd_u32(&c);
    out.n_tensors = rd_u64(&c);
    out.n_kv      = rd_u64(&c);

    if (!c.ok) {
        fprintf(stderr, "gguf: %s is too short to hold a header\n", path);
        goto fail;
    }
    if (magic != GGUF_MAGIC) {
        fprintf(stderr, "gguf: %s is not a GGUF file (magic %08x)\n", path, magic);
        goto fail;
    }
    if (out.version < GGUF_VERSION_MIN || out.version > GGUF_VERSION_MAX) {
        fprintf(stderr, "gguf: %s is version %u, need %u..%u\n",
                path, out.version, GGUF_VERSION_MIN, GGUF_VERSION_MAX);
        goto fail;
    }

    /* A corrupt count would otherwise turn straight into a huge allocation.
     * The smallest possible entry is an empty key (8 bytes of length), a type
     * tag, and a one-byte value, so the file has to be at least 13 bytes per
     * entry. Same reasoning for tensors, whose descriptors are larger still. */
    if (out.n_kv > out.size / 13 || out.n_tensors > out.size / 13) {
        fprintf(stderr, "gguf: %s claims %llu metadata and %llu tensors, "
                        "which does not fit in %zu bytes\n",
                path, (unsigned long long)out.n_kv,
                (unsigned long long)out.n_tensors, out.size);
        goto fail;
    }

    if (read_metadata(&out, &c, path) != 0)
        goto fail;
    if (read_tensors(&out, &c, path) != 0)
        goto fail;

    *f = out;
    return 0;

fail:
    free(out.tensors);
    free(out.kv);
    munmap((void *)out.base, out.size);
    close(out.fd);
    return -1;
}

void gguf_close(gguf_file *f)
{
    free(f->tensors);
    f->tensors = NULL;
    free(f->kv);
    f->kv = NULL;

    if (f->base) {
        munmap((void *)f->base, f->size);
        f->base = NULL;
    }
    if (f->fd >= 0) {
        close(f->fd);
        f->fd = -1;
    }
}

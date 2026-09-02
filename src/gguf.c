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

    *f = out;
    return 0;

fail:
    free(out.kv);
    munmap((void *)out.base, out.size);
    close(out.fd);
    return -1;
}

void gguf_close(gguf_file *f)
{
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

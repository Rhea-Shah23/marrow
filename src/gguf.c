#include "gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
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

    *f = out;
    return 0;

fail:
    munmap((void *)out.base, out.size);
    close(out.fd);
    return -1;
}

void gguf_close(gguf_file *f)
{
    if (f->base) {
        munmap((void *)f->base, f->size);
        f->base = NULL;
    }
    if (f->fd >= 0) {
        close(f->fd);
        f->fd = -1;
    }
}

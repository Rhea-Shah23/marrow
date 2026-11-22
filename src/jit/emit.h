#ifndef MARROW_JIT_EMIT_H
#define MARROW_JIT_EMIT_H

#include "jit/arm64.h"

#include <stddef.h>

/* Executable memory and a place to put instructions.
 *
 * Apple Silicon enforces W^X: a page is writable or executable on a given
 * thread, never both. Memory comes from mmap with MAP_JIT, and the thread
 * that writes toggles itself into write mode with pthread_jit_write_protect_np
 * for the duration of the emit, then back. The toggle is per thread, so a
 * pool worker that merely calls finished code needs nothing.
 *
 * After writing, the instruction cache has to be invalidated for the range.
 * ARM does not keep the instruction and data caches coherent, and skipping
 * this produces a bug that appears intermittently and depends on what the
 * core happened to have cached.
 *
 * Usage: begin, any number of emit/label/branch calls, end, then cast the
 * start address to a function pointer. Between begin and end the code is
 * not callable from this thread. */

typedef struct {
    insn *base;         /* start of the mapping */
    size_t cap;         /* capacity in instructions */
    size_t n;           /* instructions emitted */
    size_t map_bytes;
} cbuf;

int  cbuf_create(cbuf *c, size_t max_insns);
void cbuf_destroy(cbuf *c);

void cbuf_begin(cbuf *c);       /* make writable; appends after what is there */
void cbuf_reset(cbuf *c);       /* forget everything emitted so far */
void cbuf_end(cbuf *c);         /* make executable, flush icache */

/* Returns the instruction's index, which doubles as a label. */
size_t emit(cbuf *c, insn w);

/* Patches the branch at index `at` to land on index `target`. Handles B,
 * B.cond, CBZ and CBNZ, which keep their offsets in different fields. */
void cbuf_patch(cbuf *c, size_t at, size_t target);

typedef long (*fn_ll)(long, long);
static inline void *cbuf_entry(const cbuf *c) { return (void *)c->base; }

#endif /* MARROW_JIT_EMIT_H */

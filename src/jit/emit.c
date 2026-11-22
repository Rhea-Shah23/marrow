#include "jit/emit.h"

#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>

int cbuf_create(cbuf *c, size_t max_insns)
{
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t bytes = (max_insns * sizeof(insn) + page - 1) / page * page;
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);

    if (p == MAP_FAILED) {
        perror("jit: mmap(MAP_JIT)");
        return -1;
    }
    c->base = p;
    c->map_bytes = bytes;
    c->cap = bytes / sizeof(insn);
    c->n = 0;
    return 0;
}

void cbuf_destroy(cbuf *c)
{
    if (c->base)
        munmap(c->base, c->map_bytes);
    c->base = NULL;
    c->n = c->cap = c->map_bytes = 0;
}

void cbuf_begin(cbuf *c)
{
    (void)c;
    pthread_jit_write_protect_np(0);
}

void cbuf_reset(cbuf *c)
{
    c->n = 0;
}

void cbuf_end(cbuf *c)
{
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(c->base, c->n * sizeof(insn));
    __asm__ volatile("isb" ::: "memory");
}

size_t emit(cbuf *c, insn w)
{
    if (c->n >= c->cap) {
        fprintf(stderr, "jit: code buffer full\n");
        return c->n;
    }
    c->base[c->n] = w;
    return c->n++;
}

void cbuf_patch(cbuf *c, size_t at, size_t target)
{
    insn w = c->base[at];
    int off = (int)target - (int)at;

    if ((w & 0xFC000000u) == 0x14000000u)           /* B */
        w = (w & 0xFC000000u) | ((unsigned)off & 0x3FFFFFF);
    else                                            /* B.cond, CBZ, CBNZ */
        w = (w & 0xFF00001Fu) | ((unsigned)off & 0x7FFFF) << 5;
    c->base[at] = w;
}

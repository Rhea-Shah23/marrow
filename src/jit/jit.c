#include "jit/jit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_KERNELS 32
#define TRIAL_INSNS 65536

struct jit_ctx {
    cbuf code;
    cbuf trial;
    jit_kernel kernels[MAX_KERNELS];
    int n;
    jit_kernel scratch;
};

const ksched jit_default_sched = { .rows = 4, .unroll = 8, .temps = 2, .prefetch = 0 };

jit_ctx *jit_create(void)
{
    jit_ctx *j = calloc(1, sizeof *j);

    if (!j)
        return NULL;
    if (cbuf_create(&j->code, 1 << 18) != 0 || cbuf_create(&j->trial, TRIAL_INSNS) != 0) {
        jit_destroy(j);
        return NULL;
    }
    return j;
}

void jit_destroy(jit_ctx *j)
{
    if (!j)
        return;
    cbuf_destroy(&j->code);
    cbuf_destroy(&j->trial);
    free(j);
}

static const jit_kernel *build(cbuf *c, jit_kernel *k, const kalgo *a,
                               const ksched *s, int reset)
{
    long at;

    cbuf_begin(c);
    if (reset)
        cbuf_reset(c);
    at = kernel_lower(c, a, s);
    /* cbuf_end invalidates the icache from the start of the buffer to the
     * last instruction written, which is more than this kernel needs but
     * makes no difference at load time. */
    cbuf_end(c);
    if (at < 0)
        return NULL;
    k->algo = *a;
    k->sched = *s;
    k->fn = (kernel_fn)(void *)(c->base + at);
    return k;
}

const jit_kernel *jit_get(jit_ctx *j, const kalgo *a, const ksched *s)
{
    if (a->type != GGML_Q4_0 && a->type != GGML_Q8_0)
        return NULL;
    for (int i = 0; i < j->n; i++)
        if (j->kernels[i].algo.type == a->type
            && j->kernels[i].algo.blocks == a->blocks)
            return &j->kernels[i];
    if (j->n >= MAX_KERNELS)
        return NULL;
    if (!build(&j->code, &j->kernels[j->n], a, s ? s : &jit_default_sched, 0))
        return NULL;
    return &j->kernels[j->n++];
}

const jit_kernel *jit_retune(jit_ctx *j, const kalgo *a, const ksched *s)
{
    for (int i = 0; i < j->n; i++)
        if (j->kernels[i].algo.type == a->type
            && j->kernels[i].algo.blocks == a->blocks)
            return build(&j->code, &j->kernels[i], a, s, 0);
    return NULL;
}

const jit_kernel *jit_trial(jit_ctx *j, const kalgo *a, const ksched *s)
{
    return build(&j->trial, &j->scratch, a, s, 1);
}

void jit_matvec(const jit_kernel *k, float *out, const qmat *w, const qact *x,
                uint32_t r0, uint32_t r1)
{
    uint32_t data = w->type == GGML_Q4_0 ? 16 : 32;

    /* The generated loop is a do-while: asked for zero tiles it would count
     * down from zero and run off the end of the matrix. */
    if (r1 < r0 + k->sched.rows)
        return;
    k->fn(out + r0, w->qs + (size_t)r0 * w->blocks * data,
          w->scale + (size_t)r0 * w->blocks, x->q, x->scale, x->nsum,
          (long)((r1 - r0) / k->sched.rows));
}

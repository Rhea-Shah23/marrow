#ifndef MARROW_JIT_JIT_H
#define MARROW_JIT_JIT_H

#include "jit/ir.h"

/* A pool of generated matvec kernels, one per distinct (format, length).
 *
 * Every projection in a model with the same weight format and input width
 * shares a kernel: a Llama layer has two widths (d_model and ffn_hidden), so
 * a whole model needs two or three. All of them live in one executable
 * mapping that is written once, at load. */

typedef struct {
    kalgo algo;
    ksched sched;
    kernel_fn fn;
} jit_kernel;

typedef struct jit_ctx jit_ctx;

jit_ctx *jit_create(void);
void jit_destroy(jit_ctx *j);

/* The kernel for this algorithm, generated on first request. s may be NULL
 * for the default schedule, or the tuned one if the cache has it. Returns
 * NULL if the format is not one the generator handles. */
const jit_kernel *jit_get(jit_ctx *j, const kalgo *a, const ksched *s);

/* Replaces the kernel registered for this algorithm with one generated from
 * a new schedule. Existing pointers to it stay valid and see the new code. */
const jit_kernel *jit_retune(jit_ctx *j, const kalgo *a, const ksched *s);

/* Generates a kernel without registering it, for the autotuner. The result
 * stays valid until the next call to jit_trial on the same context. */
const jit_kernel *jit_trial(jit_ctx *j, const kalgo *a, const ksched *s);

/* Computes rows [r0, r1) of out. r0 and r1 must be multiples of the kernel's
 * row tile; rows outside the tile are the caller's to handle. */
void jit_matvec(const jit_kernel *k, float *out, const qmat *w, const qact *x,
                uint32_t r0, uint32_t r1);

extern const ksched jit_default_sched;

#endif /* MARROW_JIT_JIT_H */

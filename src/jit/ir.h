#ifndef MARROW_JIT_IR_H
#define MARROW_JIT_IR_H

#include "jit/emit.h"
#include "quant.h"

/* What to compute, kept apart from how to compute it.
 *
 * The algorithm is the whole of the problem statement: a quantized
 * matrix-vector product over rows of a given weight format and length. The
 * schedule is every decision about how to carry it out that does not change
 * the answer. lower.c turns one of each into machine code; the autotuner
 * searches over schedules while the algorithm stays fixed. This is the
 * Halide / TVM split, in its smallest useful form -- the JIT compiles one
 * family of kernels and has no pretensions to being a language. */

typedef struct {
    uint32_t type;      /* GGML_Q4_0 or GGML_Q8_0, the weight format */
    uint32_t blocks;    /* reduction length in 32-weight blocks */
} kalgo;

typedef struct {
    /* Output rows computed together. Each row's weights stream from a different
     * address while the activation block is loaded once and shared, so more
     * rows means fewer activation loads per weight byte and more independent
     * work in flight, at the cost of vector registers. For Q4_0, whose layout
     * interleaves four rows, this is a multiple of four. */
    uint32_t rows;

    /* Blocks per iteration of the generated loop. Must divide the block count
     * and be a multiple of four, since scales are converted four at a time.
     * Equal to the block count means no loop at all: the kernel is straight
     * line code with every offset an immediate. */
    uint32_t unroll;

    /* Rotating sets of scratch registers for the per-block temporaries. With
     * one set every row reuses the same names and the schedule leans entirely
     * on hardware register renaming; more sets spell the independence out. */
    uint32_t temps;

    /* Weight bytes ahead of the current position to issue PRFM for, per row,
     * once per cache line of the iteration. Zero emits none. */
    uint32_t prefetch;
} ksched;

typedef void (*kernel_fn)(float *out, const uint8_t *qs, const _Float16 *scale,
                          const int8_t *xq, const float *xscale,
                          const int32_t *xnq, long tiles);

/* Returns 0 if (a, s) can be lowered, else a negative value and a reason in
 * *why. Rejecting at the schedule level keeps the autotuner from having to
 * know which combinations are legal. */
int ksched_check(const kalgo *a, const ksched *s, const char **why);

/* Emits a kernel for (a, s) at the end of c, which must be in write mode
 * (between cbuf_begin and cbuf_end). Returns the instruction index it starts
 * at, or -1. */
long kernel_lower(cbuf *c, const kalgo *a, const ksched *s);

#endif /* MARROW_JIT_IR_H */

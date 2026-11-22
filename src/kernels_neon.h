#ifndef MARROW_KERNELS_NEON_H
#define MARROW_KERNELS_NEON_H

#include "quant.h"

/* Hand-written NEON matrix-vector products over repacked quantized weights.
 *
 * This is the baseline the JIT has to beat, so it is written the way a
 * careful person would write it in intrinsics: SDOT for the integer work,
 * four output rows at a time so each activation load feeds four weight rows,
 * and independent float accumulators per row so nothing serializes on the
 * latency of a fused multiply-add.
 *
 * Computes rows [r0, r1) of out = w * x. Splitting by row range is what lets
 * the thread pool hand each worker a contiguous slab of weights. */
void neon_matvec(float *out, const qmat *w, const qact *x,
                 uint32_t r0, uint32_t r1);

/* The same kernel with the Q4_0 bias removed by subtracting 8 from every
 * weight instead of by correction. Slower; kept so the cost of not knowing
 * about USDOT can be measured. */
void neon_matvec_sub(float *out, const qmat *w, const qact *x,
                     uint32_t r0, uint32_t r1);

/* Rows [r0, r1) of out = w * x for row-major fp16 weights. */
void neon_matvec_f16(float *out, const _Float16 *w, const float *x,
                     uint32_t n_in, uint32_t r0, uint32_t r1);

#endif /* MARROW_KERNELS_NEON_H */

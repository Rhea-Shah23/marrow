#ifndef MARROW_FUSED_H
#define MARROW_FUSED_H

#include "gguf.h"
#include "quant.h"

/* Elementwise operations folded into the quantization that follows them.
 *
 * In decode, the output of RMSNorm and of SiLU*up is read exactly once, by a
 * matrix product that wants it as int8. Unfused, each is written out as a
 * float vector and then read back to be quantized. Fused, the float values
 * exist only in registers: one pass, no intermediate vector, and the result
 * is bit-identical because the arithmetic is the same expressions in the same
 * order. tests/test_fused.c holds them to that. */

/* qact_quantize(rmsnorm(x, gain, eps)) */
void qact_quantize_rmsnorm(qact *a, const float *x, const gguf_tensor *gain,
                           uint32_t n, float eps);

/* qact_quantize(silu(gate) * up) */
void qact_quantize_silu_mul(qact *a, const float *gate, const float *up,
                            uint32_t n);

#endif /* MARROW_FUSED_H */

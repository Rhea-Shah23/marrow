#ifndef MARROW_KERNELS_H
#define MARROW_KERNELS_H

#include "gguf.h"

/* Reference kernels.
 *
 * Obvious, scalar, and never optimized. Every faster path added later is
 * checked against these, so their only job is to be transparently correct. If
 * a reading of this file and a reading of the paper disagree, this file is
 * wrong.
 */

/* Element i of a tensor, widened to float. */
float ref_get(const gguf_tensor *t, uint64_t i);

/* out[j] = sum_i w[j][i] * x[i].
 *
 * w is in ggml layout, so row j -- the weights for output j -- is contiguous
 * and starts at j * n_in. */
void ref_matvec(float *out, const gguf_tensor *w, const float *x,
                uint32_t n_in, uint32_t n_out);

/* One row of a weight matrix, read as an embedding lookup. */
void ref_row(float *out, const gguf_tensor *w, uint32_t row, uint32_t n);

void ref_rmsnorm(float *out, const float *x, const gguf_tensor *gain,
                 uint32_t n, float eps);
void ref_softmax(float *x, uint32_t n);
void ref_silu_mul(float *out, const float *gate, const float *up, uint32_t n);

/* Rotary embedding, applied in place to n_heads consecutive head_dim vectors.
 *
 * Rotates adjacent pairs (2i, 2i+1). HuggingFace instead rotates halves,
 * pairing i with i + head_dim/2 -- the two are equivalent only because the
 * GGUF converter permutes the q and k weights to match. Using the HuggingFace
 * convention on these weights gives fluent output and wrong logits. */
void ref_rope(float *v, uint32_t n_heads, uint32_t head_dim, uint32_t pos,
              const float *inv_freq);

#endif /* MARROW_KERNELS_H */

#ifndef MARROW_GEMM_H
#define MARROW_GEMM_H

#include "quant.h"
#include "thread.h"

/* Batched matrix products for prefill.
 *
 * Decode multiplies a matrix by one vector and is limited by how fast the
 * weights stream in. Prefill multiplies it by a batch of vectors, so each
 * weight byte is used once per token in the batch and the limit moves from
 * memory to arithmetic. The kernel here is built around SMMLA, which
 * multiplies a 2x8 block of int8 by an 8x2 block and accumulates a 2x2 int32
 * tile in a single instruction: sixteen MACs, with no horizontal reduction
 * afterwards, which is what makes the dot-product-per-output form of the
 * decode kernel unsuitable here.
 *
 * Activations are quantized to Q8_0 as in decode, but laid out for the
 * instruction: tokens in pairs, with the two tokens' 8-byte pieces
 * interleaved. */

typedef struct {
    uint32_t cols;          /* vector width, a multiple of QK */
    uint32_t blocks;        /* cols / QK */
    uint32_t cap;           /* most tokens it can hold, even */
    uint32_t n;             /* tokens currently held */
    int8_t  *q;             /* [token pair][block][4 chunks][2 tokens][8] */
    float   *scale;         /* [token pair][block][2 tokens] */
    float   *nsum;          /* likewise, -8 * scale * sum(q) */
} qbatch;

int  qbatch_init(qbatch *b, uint32_t max_tokens, uint32_t cols);
void qbatch_free(qbatch *b);

/* Quantizes n rows of x ([n][cols] floats). An odd n is padded with a zero
 * token. Rows are independent, so the pool may split them. */
void qbatch_quantize(qbatch *b, pool *p, const float *x, uint32_t n);

/* out[t * stride + r] = dot(weight row r, token t) for rows [r0, r1) and every
 * token in the batch. r0 and r1 must be even. Only Q4_0 and Q8_0 weights. */
void gemm_rows(float *out, uint32_t stride, const qmat *w, const qbatch *x,
               uint32_t r0, uint32_t r1);

/* Splits gemm_rows over the pool by weight rows. */
void gemm(pool *p, float *out, uint32_t stride, const qmat *w, const qbatch *x);

#endif /* MARROW_GEMM_H */

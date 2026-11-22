#ifndef MARROW_ATTENTION_H
#define MARROW_ATTENTION_H

#include <stdint.h>

/* One head of causal attention for one query: softmax(q . K^T * scale) . V.
 *
 * k and v point at this head's slice of the first cached position; position t
 * is at k + t * kv_dim, the stride between consecutive positions. n_keys is
 * how many positions to attend over (pos + 1 for a query at pos).
 *
 * Computed in one pass with an online softmax: the running maximum, running
 * denominator and running weighted sum of values are carried across tiles of
 * keys, and the sum is rescaled whenever a new maximum appears. No array of
 * scores the length of the context is ever built, so memory does not grow with
 * it and the result is exact regardless of context length. */
void attention_head(float *out, const float *q, const float *k, const float *v,
                    uint32_t kv_dim, uint32_t head_dim, uint32_t n_keys,
                    float scale);

/* The same, two-pass and scalar, with a materialized score array. The oracle
 * attention_head is checked against. scores must hold n_keys floats. */
void ref_attention_head(float *out, float *scores, const float *q,
                        const float *k, const float *v, uint32_t kv_dim,
                        uint32_t head_dim, uint32_t n_keys, float scale);

#endif /* MARROW_ATTENTION_H */

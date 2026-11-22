#ifndef MARROW_FORWARD_H
#define MARROW_FORWARD_H

#include "model.h"
#include "quant.h"
#include "thread.h"

/* Everything one generation needs that is not the weights.
 *
 * Allocated once and reused for every token: after state_init returns, the
 * decode loop performs no allocation at all. That is worth keeping true as
 * the faster paths arrive, since an allocator call in the inner loop is both
 * a stall and a source of latency variance. */
typedef struct {
    const model *m;

    float *x;        /* d_model, the residual stream */
    float *xb;       /* d_model, scratch */
    float *xb2;      /* n_heads * head_dim, attention output */
    float *hb;       /* ffn_hidden */
    float *hb2;      /* ffn_hidden */
    float *q;        /* n_heads * head_dim */
    float *att;      /* n_heads * max_seq */
    float *logits;   /* vocab */

    /* Keys and values for every position seen so far, laid out as
     * [layer][position][kv_dim]. Sized by kv heads rather than query heads,
     * which is what grouped-query attention buys. */
    float *k_cache;
    float *v_cache;

    float *inv_freq; /* head_dim / 2 */

    /* The current matmul input in Q8_0, shared by every projection that reads
     * the same vector. Sized for the widest input. */
    qact xq;

    /* Use the scalar oracle for quantized matrices instead of NEON. Only the
     * tests turn this on. */
    int ref_kernels;

    /* Optional. With a pool the quantized matvecs split their rows across
     * threads; without one everything runs on the calling thread. */
    pool *pool;
    int dynamic;            /* dynamic rather than static row scheduling */

    uint32_t max_seq;
} state;

int  state_init(state *s, const model *m, uint32_t max_seq);
void state_free(state *s);

/* Runs one token at one position, updating the cache. Returns the logits,
 * which belong to the state and are overwritten by the next call. */
const float *forward(state *s, uint32_t token, uint32_t pos);

#endif /* MARROW_FORWARD_H */

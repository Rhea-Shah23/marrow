#ifndef MARROW_FORWARD_H
#define MARROW_FORWARD_H

#include "model.h"
#include "gemm.h"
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
    int fuse;               /* fused decode path; MARROW_FUSE=0 turns it off */

    uint32_t max_seq;

    /* Where a decode step's time goes, in nanoseconds, summed over steps. Only
     * filled in when profile is set, since the clock reads are not free. */
    int profile;
    uint64_t ns_total, ns_matvec, ns_attention, ns_quantize, ns_output;
    uint64_t steps;

    /* Prefill scratch, allocated by state_reserve_batch. Everything is laid
     * out token-major: row t of an [n][width] array is token t. */
    uint32_t max_batch;
    float *bx, *bxb, *bq, *bao, *bh1, *bh2;
    qbatch qb_d, qb_q, qb_h;     /* batched activations: d_model, q_dim, ffn */
} state;

int  state_init(state *s, const model *m, uint32_t max_seq);

/* Makes room for prefill batches of up to n tokens. Grows if called again with
 * a larger n; never shrinks. */
int  state_reserve_batch(state *s, uint32_t n);
void state_free(state *s);

/* Runs one token at one position, updating the cache. Returns the logits,
 * which belong to the state and are overwritten by the next call. */
const float *forward(state *s, uint32_t token, uint32_t pos);

/* Called with each scored position's logits during prefill. The array is
 * reused for the next position. */
typedef void (*logits_fn)(void *ctx, uint32_t index, const float *logits);

/* Runs n tokens through the model at once, positions pos0 .. pos0 + n - 1,
 * filling the KV cache and returning the last token's logits.
 *
 * Positions score_from .. n - 1 are also handed to cb, which is how perplexity
 * gets the logits it needs without materializing n * vocab floats. Pass
 * score_from >= n (or a NULL cb) to compute only the last position, which is
 * all that generation needs from its prompt. */
const float *forward_prefill(state *s, const uint32_t *tokens, uint32_t n,
                             uint32_t pos0, uint32_t score_from,
                             logits_fn cb, void *ctx);

#endif /* MARROW_FORWARD_H */

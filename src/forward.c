#include "forward.h"
#include "attention.h"
#include "fused.h"
#include "autotune.h"
#include "kernels.h"
#include "kernels_neon.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int state_init(state *s, const model *m, uint32_t max_seq)
{
    uint32_t d = m->d_model;
    uint32_t q_dim = m->n_heads * m->head_dim;
    uint32_t kv_dim = m->n_kv_heads * m->head_dim;
    size_t cache = (size_t)m->n_layers * max_seq * kv_dim;

    memset(s, 0, sizeof *s);
    s->m = m;
    s->pool = pool_from_env(&s->dynamic);
    s->fuse = !(getenv("MARROW_FUSE") && !strcmp(getenv("MARROW_FUSE"), "0"));
    model_autotune((model *)m, s->pool, s->dynamic, getenv("MARROW_VERBOSE") != NULL);
    {
        uint32_t widest = d > q_dim ? d : q_dim;

        if (m->ffn_hidden > widest)
            widest = m->ffn_hidden;
        if (qact_init(&s->xq, widest) != 0) {
            fprintf(stderr, "state: out of memory\n");
            return -1;
        }
    }
    s->max_seq = max_seq;

    s->x       = calloc(d, sizeof *s->x);
    s->xb      = calloc(d, sizeof *s->xb);
    s->xb2     = calloc(q_dim, sizeof *s->xb2);
    s->hb      = calloc(m->ffn_hidden, sizeof *s->hb);
    s->hb2     = calloc(m->ffn_hidden, sizeof *s->hb2);
    s->q       = calloc(q_dim, sizeof *s->q);
    s->att     = calloc((size_t)m->n_heads * max_seq, sizeof *s->att);
    s->logits  = calloc(m->vocab, sizeof *s->logits);
    s->k_cache = calloc(cache, sizeof *s->k_cache);
    s->v_cache = calloc(cache, sizeof *s->v_cache);
    s->inv_freq = calloc(m->head_dim / 2, sizeof *s->inv_freq);

    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q || !s->att
        || !s->logits || !s->k_cache || !s->v_cache || !s->inv_freq) {
        fprintf(stderr, "state: out of memory\n");
        state_free(s);
        return -1;
    }

    /* Rotary frequencies, computed once.
     *
     * The base frequencies come from the metadata, but Llama 3.2 also scales
     * them to reach long context, and the scaling arrives as a precomputed
     * per-dimension divisor in rope_freqs.weight rather than as parameters.
     * Dividing here reproduces HuggingFace's scaled frequencies. */
    for (uint32_t i = 0; i < m->head_dim / 2; i++) {
        float f = 1.0f / powf(m->rope_base,
                              (float)(2 * i) / (float)m->head_dim);

        if (m->rope_freqs)
            f /= ref_get(m->rope_freqs, i);
        s->inv_freq[i] = f;
    }
    return 0;
}

void state_free(state *s)
{
    free(s->x); free(s->xb); free(s->xb2);
    free(s->hb); free(s->hb2); free(s->q);
    free(s->att); free(s->logits);
    free(s->k_cache); free(s->v_cache); free(s->inv_freq);
    qact_free(&s->xq);
    free(s->bx); free(s->bxb); free(s->bq); free(s->bao);
    free(s->bh1); free(s->bh2);
    qbatch_free(&s->qb_d); qbatch_free(&s->qb_q); qbatch_free(&s->qb_h);
    pool_destroy(s->pool);
    memset(s, 0, sizeof *s);
}

static uint64_t clock_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

/* Quantizes the vector a group of projections is about to read, once. */
static void prepare(state *s, const float *x, uint32_t n)
{
    uint64_t t0 = s->profile ? clock_ns() : 0;

    if (s->m->quantized)
        qact_quantize(&s->xq, x, n);
    if (s->profile)
        s->ns_quantize += clock_ns() - t0;
}

typedef struct {
    float *out;
    const matrix *m;
    const qact *x;
} mv_job;

static void mv_range(void *ctx, uint32_t b, uint32_t e)
{
    const mv_job *j = ctx;

    if (j->m->jk) {
        /* The generated kernel works in whole tiles; whatever is left over
         * at the end of a range goes to NEON. */
        uint32_t tile = j->m->jk->sched.rows;
        uint32_t whole = b + (e - b) / tile * tile;

        jit_matvec(j->m->jk, j->out, &j->m->q, j->x, b, whole);
        b = whole;
    }
    if (b < e)
        neon_matvec(j->out, &j->m->q, j->x, b, e);
}

typedef struct {
    float *out;
    const _Float16 *w;
    const float *x;
    uint32_t n_in;
} f16_job;

static void f16_range(void *ctx, uint32_t b, uint32_t e)
{
    const f16_job *j = ctx;

    neon_matvec_f16(j->out, j->w, j->x, j->n_in, b, e);
}

static void mv(state *s, float *out, const matrix *w, const float *x,
               uint32_t n_in, uint32_t n_out)
{
    mv_job job = { out, w, &s->xq };
    uint64_t t0 = s->profile ? clock_ns() : 0;

    if (!w->quant && w->t->type == GGML_F16 && !s->ref_kernels) {
        f16_job fj = { out, (const _Float16 *)w->t->data, x, n_in };

        pool_for(s->pool, n_out, 1, s->dynamic, f16_range, &fj);
    } else if (!w->quant)
        ref_matvec(out, w->t, x, n_in, n_out);
    else if (s->ref_kernels)
        qref_matvec(out, &w->q, &s->xq, 0, n_out);
    else
        pool_for(s->pool, n_out, w->jk ? w->jk->sched.rows : 4, s->dynamic,
                 mv_range, &job);
    if (s->profile)
        s->ns_matvec += clock_ns() - t0;
}

typedef struct {
    state *s;
    const float *k_layer, *v_layer;
    uint32_t pos;
    float scale;
} attn_job;

static void attn_heads(void *ctx, uint32_t h0, uint32_t h1)
{
    const attn_job *a = ctx;
    const model *m = a->s->m;
    const uint32_t hd = m->head_dim, kv_dim = m->n_kv_heads * hd;

    for (uint32_t h = h0; h < h1; h++) {
        /* Grouped-query attention: consecutive query heads share one
         * key/value head, so head h reads group h / gqa_ratio. Causal
         * masking is implicit: positions after pos have not been written to
         * the cache and are never scored. */
        const uint32_t kvh = h / m->gqa_ratio;

        attention_head(a->s->xb2 + (size_t)h * hd, a->s->q + (size_t)h * hd,
                       a->k_layer + (size_t)kvh * hd, a->v_layer + (size_t)kvh * hd,
                       kv_dim, hd, a->pos + 1, a->scale);
    }
}

/* Several projections of the same input as one parallel region.
 *
 * q, k and v read one vector and write three; gate and up likewise. Run as
 * three regions they pay three barriers and three ramp-up and drain phases
 * where cores wait on the slowest. Run as one region over the concatenated
 * rows, each worker takes a contiguous run that may cross from one matrix
 * into the next, and there is one barrier. This is horizontal fusion: the
 * arithmetic is untouched, only the scheduling changes. */
#define MAX_GROUP 3

typedef struct {
    state *s;
    int n;
    const matrix *w[MAX_GROUP];
    float *out[MAX_GROUP];
    uint32_t rows[MAX_GROUP];
} group_job;

static void group_range(void *ctx, uint32_t b, uint32_t e)
{
    const group_job *g = ctx;
    uint32_t base = 0;

    for (int i = 0; i < g->n && b < e; i++) {
        uint32_t lo = b > base ? b - base : 0;
        uint32_t hi = e - base < g->rows[i] ? e - base : g->rows[i];

        if (e > base && lo < hi) {
            mv_job job = { g->out[i], g->w[i], &g->s->xq };

            mv_range(&job, lo, hi);
        }
        base += g->rows[i];
    }
}

static void mv_group(state *s, int n, const matrix **w, float **out, uint32_t *rows)
{
    group_job g = { s, n, {0}, {0}, {0} };
    uint32_t total = 0;
    uint64_t t0 = s->profile ? clock_ns() : 0;

    for (int i = 0; i < n; i++) {
        g.w[i] = w[i];
        g.out[i] = out[i];
        g.rows[i] = rows[i];
        total += rows[i];
    }
    /* 24 is the least common multiple of the usual tile heights, so chunks
     * start on a tile boundary of every matrix in the group. */
    pool_for(s->pool, total, 24, s->dynamic, group_range, &g);
    if (s->profile)
        s->ns_matvec += clock_ns() - t0;
}

const float *forward(state *s, uint32_t token, uint32_t pos)
{
    const model *m = s->m;
    const uint32_t d = m->d_model;
    const uint32_t hd = m->head_dim;
    const uint32_t q_dim = m->n_heads * hd;
    const uint32_t kv_dim = m->n_kv_heads * hd;
    const float scale = 1.0f / sqrtf((float)hd);
    const uint64_t t_start = s->profile ? clock_ns() : 0;
    const int fuse = s->fuse && m->all_quant && !s->ref_kernels;

    ref_row(s->x, m->token_embd, token, d);

    for (uint32_t l = 0; l < m->n_layers; l++) {
        const layer *ly = &m->layers[l];
        float *k_layer = s->k_cache + (size_t)l * s->max_seq * kv_dim;
        float *v_layer = s->v_cache + (size_t)l * s->max_seq * kv_dim;
        float *k = k_layer + (size_t)pos * kv_dim;
        float *v = v_layer + (size_t)pos * kv_dim;

        /* Pre-norm: the block reads a normalized copy and the residual stream
         * itself is never normalized in place. */
        if (fuse) {
            qact_quantize_rmsnorm(&s->xq, s->x, ly->attn_norm, d, m->rms_eps);
            {
                const matrix *w[] = { &ly->attn_q, &ly->attn_k, &ly->attn_v };
                float *o[] = { s->q, k, v };
                uint32_t r[] = { q_dim, kv_dim, kv_dim };

                mv_group(s, 3, w, o, r);
            }
        } else {
            ref_rmsnorm(s->xb, s->x, ly->attn_norm, d, m->rms_eps);
            prepare(s, s->xb, d);
            mv(s, s->q, &ly->attn_q, s->xb, d, q_dim);
            mv(s, k, &ly->attn_k, s->xb, d, kv_dim);
            mv(s, v, &ly->attn_v, s->xb, d, kv_dim);
        }

        /* Position is applied to queries and keys only. Values carry no
         * position, which is why they can be cached untouched. */
        ref_rope(s->q, m->n_heads, hd, pos, s->inv_freq);
        ref_rope(k, m->n_kv_heads, hd, pos, s->inv_freq);

        {
            attn_job aj = { s, k_layer, v_layer, pos, scale };
            uint64_t ta = s->profile ? clock_ns() : 0;

            /* One head is microseconds of work at short context, less than
             * the cost of waking the pool. Past a few hundred positions it
             * is worth splitting across heads. */
            pool_for(pos >= 64 ? s->pool : NULL, m->n_heads, 1, 1, attn_heads, &aj);
            if (s->profile)
                s->ns_attention += clock_ns() - ta;
        }

        prepare(s, s->xb2, q_dim);
        mv(s, s->xb, &ly->attn_out, s->xb2, q_dim, d);
        for (uint32_t i = 0; i < d; i++)
            s->x[i] += s->xb[i];

        if (fuse) {
            const matrix *w[] = { &ly->ffn_gate, &ly->ffn_up };
            float *o[] = { s->hb, s->hb2 };
            uint32_t r[] = { m->ffn_hidden, m->ffn_hidden };

            qact_quantize_rmsnorm(&s->xq, s->x, ly->ffn_norm, d, m->rms_eps);
            mv_group(s, 2, w, o, r);
            qact_quantize_silu_mul(&s->xq, s->hb, s->hb2, m->ffn_hidden);
        } else {
            ref_rmsnorm(s->xb, s->x, ly->ffn_norm, d, m->rms_eps);
            prepare(s, s->xb, d);
            mv(s, s->hb,  &ly->ffn_gate, s->xb, d, m->ffn_hidden);
            mv(s, s->hb2, &ly->ffn_up,   s->xb, d, m->ffn_hidden);
            ref_silu_mul(s->hb, s->hb, s->hb2, m->ffn_hidden);
            prepare(s, s->hb, m->ffn_hidden);
        }
        mv(s, s->xb, &ly->ffn_down, s->hb, m->ffn_hidden, d);
        for (uint32_t i = 0; i < d; i++)
            s->x[i] += s->xb[i];
    }

    ref_rmsnorm(s->x, s->x, m->output_norm, d, m->rms_eps);
    prepare(s, s->x, d);
    if (m->output_k)
        qact_quantize_k(&s->xq, s->x, d);
    {
        uint64_t to = s->profile ? clock_ns() : 0;

        mv(s, s->logits, &m->output_mat, s->x, d, m->vocab);
        if (s->profile)
            s->ns_output += clock_ns() - to;
    }
    if (s->profile) {
        s->ns_total += clock_ns() - t_start;
        s->steps++;
    }
    return s->logits;
}

/* ---- prefill ------------------------------------------------------------ */

int state_reserve_batch(state *s, uint32_t n)
{
    const model *m = s->m;
    const uint32_t d = m->d_model, q_dim = m->n_heads * m->head_dim;

    if (n <= s->max_batch)
        return 0;

    free(s->bx); free(s->bxb); free(s->bq); free(s->bao);
    free(s->bh1); free(s->bh2);
    qbatch_free(&s->qb_d); qbatch_free(&s->qb_q); qbatch_free(&s->qb_h);

    s->bx  = malloc((size_t)n * d * sizeof *s->bx);
    s->bxb = malloc((size_t)n * d * sizeof *s->bxb);
    s->bq  = malloc((size_t)n * q_dim * sizeof *s->bq);
    s->bao = malloc((size_t)n * q_dim * sizeof *s->bao);
    s->bh1 = malloc((size_t)n * m->ffn_hidden * sizeof *s->bh1);
    s->bh2 = malloc((size_t)n * m->ffn_hidden * sizeof *s->bh2);
    s->max_batch = 0;
    if (!s->bx || !s->bxb || !s->bq || !s->bao || !s->bh1 || !s->bh2
        || qbatch_init(&s->qb_d, n, d) != 0 || qbatch_init(&s->qb_q, n, q_dim) != 0
        || qbatch_init(&s->qb_h, n, m->ffn_hidden) != 0) {
        fprintf(stderr, "state: out of memory for a %u-token batch\n", n);
        return -1;
    }
    s->max_batch = n;
    return 0;
}

/* Per-token work that is cheap next to the matrix products but still worth
 * spreading across the pool. Each wraps a loop over a token range. */
typedef struct {
    state *s;
    const layer *ly;
    uint32_t pos0, n;
    float *k_layer, *v_layer;
    float scale;
} pf_job;

static void pf_norm_attn(void *ctx, uint32_t t0, uint32_t t1)
{
    const pf_job *j = ctx;
    const model *m = j->s->m;

    for (uint32_t t = t0; t < t1; t++)
        ref_rmsnorm(j->s->bxb + (size_t)t * m->d_model,
                    j->s->bx + (size_t)t * m->d_model, j->ly->attn_norm,
                    m->d_model, m->rms_eps);
}

static void pf_norm_ffn(void *ctx, uint32_t t0, uint32_t t1)
{
    const pf_job *j = ctx;
    const model *m = j->s->m;

    for (uint32_t t = t0; t < t1; t++)
        ref_rmsnorm(j->s->bxb + (size_t)t * m->d_model,
                    j->s->bx + (size_t)t * m->d_model, j->ly->ffn_norm,
                    m->d_model, m->rms_eps);
}

static void pf_rope(void *ctx, uint32_t t0, uint32_t t1)
{
    const pf_job *j = ctx;
    const model *m = j->s->m;
    const uint32_t q_dim = m->n_heads * m->head_dim, kv_dim = m->n_kv_heads * m->head_dim;

    for (uint32_t t = t0; t < t1; t++) {
        ref_rope(j->s->bq + (size_t)t * q_dim, m->n_heads, m->head_dim,
                 j->pos0 + t, j->s->inv_freq);
        ref_rope(j->k_layer + (size_t)(j->pos0 + t) * kv_dim, m->n_kv_heads,
                 m->head_dim, j->pos0 + t, j->s->inv_freq);
    }
}

static void pf_attn(void *ctx, uint32_t t0, uint32_t t1)
{
    const pf_job *j = ctx;
    const model *m = j->s->m;
    const uint32_t hd = m->head_dim, q_dim = m->n_heads * hd, kv_dim = m->n_kv_heads * hd;

    for (uint32_t t = t0; t < t1; t++)
        for (uint32_t h = 0; h < m->n_heads; h++) {
            uint32_t kvh = h / m->gqa_ratio;

            attention_head(j->s->bao + (size_t)t * q_dim + (size_t)h * hd,
                           j->s->bq + (size_t)t * q_dim + (size_t)h * hd,
                           j->k_layer + (size_t)kvh * hd, j->v_layer + (size_t)kvh * hd,
                           kv_dim, hd, j->pos0 + t + 1, j->scale);
        }
}

static void pf_silu(void *ctx, uint32_t t0, uint32_t t1)
{
    const pf_job *j = ctx;
    const uint32_t f = j->s->m->ffn_hidden;

    for (uint32_t t = t0; t < t1; t++)
        ref_silu_mul(j->s->bh1 + (size_t)t * f, j->s->bh1 + (size_t)t * f,
                     j->s->bh2 + (size_t)t * f, f);
}

static void pf_add(void *ctx, uint32_t t0, uint32_t t1)
{
    const pf_job *j = ctx;
    const uint32_t d = j->s->m->d_model;
    const float *src = j->s->bxb;               /* the projection's output */

    for (uint32_t t = t0; t < t1; t++)
        for (uint32_t i = 0; i < d; i++)
            j->s->bx[(size_t)t * d + i] += src[(size_t)t * d + i];
}

/* out[t][r] = w . in[t] for every token. The SMMLA kernel handles Q4_0 and
 * Q8_0; everything else (Q4_1, Q6_K, float weights) goes token by token
 * through the matvec path, which is correct and slower. */
static void project(state *s, float *out, uint32_t stride, const matrix *w,
                    const float *in, uint32_t n_in, uint32_t n_out,
                    qbatch *qb, uint32_t n)
{
    if (w->quant && !s->ref_kernels
        && (w->q.type == GGML_Q4_0 || w->q.type == GGML_Q8_0)) {
        gemm(s->pool, out, stride, &w->q, qb);
        return;
    }
    for (uint32_t t = 0; t < n; t++) {
        prepare(s, in + (size_t)t * n_in, n_in);
        mv(s, out + (size_t)t * stride, w, in + (size_t)t * n_in, n_in, n_out);
    }
}

const float *forward_prefill(state *s, const uint32_t *tokens, uint32_t n,
                             uint32_t pos0, uint32_t score_from,
                             logits_fn cb, void *ctx)
{
    const model *m = s->m;
    const uint32_t d = m->d_model, hd = m->head_dim;
    const uint32_t q_dim = m->n_heads * hd, kv_dim = m->n_kv_heads * hd;
    const uint32_t f = m->ffn_hidden;
    const int fast = m->quantized && !s->ref_kernels;

    if (n == 0 || pos0 + n > s->max_seq || state_reserve_batch(s, n) != 0)
        return NULL;

    for (uint32_t t = 0; t < n; t++)
        ref_row(s->bx + (size_t)t * d, m->token_embd, tokens[t], d);

    for (uint32_t l = 0; l < m->n_layers; l++) {
        const layer *ly = &m->layers[l];
        pf_job j = { s, ly, pos0, n,
                     s->k_cache + (size_t)l * s->max_seq * kv_dim,
                     s->v_cache + (size_t)l * s->max_seq * kv_dim,
                     1.0f / sqrtf((float)hd) };
        float *k_out = j.k_layer + (size_t)pos0 * kv_dim;
        float *v_out = j.v_layer + (size_t)pos0 * kv_dim;

        pool_for(s->pool, n, 1, 0, pf_norm_attn, &j);
        if (fast)
            qbatch_quantize(&s->qb_d, s->pool, s->bxb, n);
        project(s, s->bq, q_dim, &ly->attn_q, s->bxb, d, q_dim, &s->qb_d, n);
        project(s, k_out, kv_dim, &ly->attn_k, s->bxb, d, kv_dim, &s->qb_d, n);
        project(s, v_out, kv_dim, &ly->attn_v, s->bxb, d, kv_dim, &s->qb_d, n);

        pool_for(s->pool, n, 1, 0, pf_rope, &j);
        /* Later tokens attend over more keys, so work per token grows
         * linearly; dynamic scheduling keeps the threads level. */
        pool_for(s->pool, n, 1, 1, pf_attn, &j);

        if (fast)
            qbatch_quantize(&s->qb_q, s->pool, s->bao, n);
        project(s, s->bxb, d, &ly->attn_out, s->bao, q_dim, d, &s->qb_q, n);
        pool_for(s->pool, n, 1, 0, pf_add, &j);

        pool_for(s->pool, n, 1, 0, pf_norm_ffn, &j);
        if (fast)
            qbatch_quantize(&s->qb_d, s->pool, s->bxb, n);
        project(s, s->bh1, f, &ly->ffn_gate, s->bxb, d, f, &s->qb_d, n);
        project(s, s->bh2, f, &ly->ffn_up, s->bxb, d, f, &s->qb_d, n);
        pool_for(s->pool, n, 1, 0, pf_silu, &j);
        if (fast)
            qbatch_quantize(&s->qb_h, s->pool, s->bh1, n);
        project(s, s->bxb, d, &ly->ffn_down, s->bh1, f, d, &s->qb_h, n);
        pool_for(s->pool, n, 1, 0, pf_add, &j);
    }

    /* Logits only where they are wanted: the vocabulary projection is the
     * single largest matrix, and doing it for positions nobody reads would
     * double the cost of a short prefill. */
    for (uint32_t t = cb && score_from < n ? score_from : n - 1; t < n; t++) {
        ref_rmsnorm(s->x, s->bx + (size_t)t * d, m->output_norm, d, m->rms_eps);
        prepare(s, s->x, d);
        if (m->output_k)
            qact_quantize_k(&s->xq, s->x, d);
        mv(s, s->logits, &m->output_mat, s->x, d, m->vocab);
        if (cb)
            cb(ctx, t, s->logits);
    }
    return s->logits;
}

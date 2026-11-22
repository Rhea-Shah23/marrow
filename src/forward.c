#include "forward.h"
#include "autotune.h"
#include "kernels.h"
#include "kernels_neon.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int state_init(state *s, const model *m, uint32_t max_seq)
{
    uint32_t d = m->d_model;
    uint32_t q_dim = m->n_heads * m->head_dim;
    uint32_t kv_dim = m->n_kv_heads * m->head_dim;
    size_t cache = (size_t)m->n_layers * max_seq * kv_dim;

    memset(s, 0, sizeof *s);
    s->m = m;
    s->pool = pool_from_env(&s->dynamic);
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
    pool_destroy(s->pool);
    memset(s, 0, sizeof *s);
}

/* Quantizes the vector a group of projections is about to read, once. */
static void prepare(state *s, const float *x, uint32_t n)
{
    if (s->m->quantized)
        qact_quantize(&s->xq, x, n);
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

static void mv(state *s, float *out, const matrix *w, const float *x,
               uint32_t n_in, uint32_t n_out)
{
    mv_job job = { out, w, &s->xq };

    if (!w->quant)
        ref_matvec(out, w->t, x, n_in, n_out);
    else if (s->ref_kernels)
        qref_matvec(out, &w->q, &s->xq, 0, n_out);
    else
        pool_for(s->pool, n_out, w->jk ? w->jk->sched.rows : 4, s->dynamic,
                 mv_range, &job);
}

const float *forward(state *s, uint32_t token, uint32_t pos)
{
    const model *m = s->m;
    const uint32_t d = m->d_model;
    const uint32_t hd = m->head_dim;
    const uint32_t q_dim = m->n_heads * hd;
    const uint32_t kv_dim = m->n_kv_heads * hd;
    const float scale = 1.0f / sqrtf((float)hd);

    ref_row(s->x, m->token_embd, token, d);

    for (uint32_t l = 0; l < m->n_layers; l++) {
        const layer *ly = &m->layers[l];
        float *k_layer = s->k_cache + (size_t)l * s->max_seq * kv_dim;
        float *v_layer = s->v_cache + (size_t)l * s->max_seq * kv_dim;
        float *k = k_layer + (size_t)pos * kv_dim;
        float *v = v_layer + (size_t)pos * kv_dim;

        /* Pre-norm: the block reads a normalized copy and the residual stream
         * itself is never normalized in place. */
        ref_rmsnorm(s->xb, s->x, ly->attn_norm, d, m->rms_eps);

        prepare(s, s->xb, d);
        mv(s, s->q, &ly->attn_q, s->xb, d, q_dim);
        mv(s, k, &ly->attn_k, s->xb, d, kv_dim);
        mv(s, v, &ly->attn_v, s->xb, d, kv_dim);

        /* Position is applied to queries and keys only. Values carry no
         * position, which is why they can be cached untouched. */
        ref_rope(s->q, m->n_heads, hd, pos, s->inv_freq);
        ref_rope(k, m->n_kv_heads, hd, pos, s->inv_freq);

        for (uint32_t h = 0; h < m->n_heads; h++) {
            const float *qh = s->q + (size_t)h * hd;
            float *att = s->att + (size_t)h * s->max_seq;
            float *out = s->xb2 + (size_t)h * hd;

            /* Grouped-query attention: consecutive query heads share one
             * key/value head, so head h reads group h / gqa_ratio. */
            const uint32_t kvh = h / m->gqa_ratio;

            for (uint32_t t = 0; t <= pos; t++) {
                const float *kt = k_layer + (size_t)t * kv_dim + (size_t)kvh * hd;
                float dot = 0.0f;

                for (uint32_t i = 0; i < hd; i++)
                    dot += qh[i] * kt[i];
                att[t] = dot * scale;
            }

            /* Causal masking is implicit: positions after pos have not been
             * written to the cache and are never scored. */
            ref_softmax(att, pos + 1);

            memset(out, 0, hd * sizeof *out);
            for (uint32_t t = 0; t <= pos; t++) {
                const float *vt = v_layer + (size_t)t * kv_dim + (size_t)kvh * hd;
                float a = att[t];

                for (uint32_t i = 0; i < hd; i++)
                    out[i] += a * vt[i];
            }
        }

        prepare(s, s->xb2, q_dim);
        mv(s, s->xb, &ly->attn_out, s->xb2, q_dim, d);
        for (uint32_t i = 0; i < d; i++)
            s->x[i] += s->xb[i];

        ref_rmsnorm(s->xb, s->x, ly->ffn_norm, d, m->rms_eps);
        prepare(s, s->xb, d);
        mv(s, s->hb,  &ly->ffn_gate, s->xb, d, m->ffn_hidden);
        mv(s, s->hb2, &ly->ffn_up,   s->xb, d, m->ffn_hidden);
        ref_silu_mul(s->hb, s->hb, s->hb2, m->ffn_hidden);
        prepare(s, s->hb, m->ffn_hidden);
        mv(s, s->xb, &ly->ffn_down, s->hb, m->ffn_hidden, d);
        for (uint32_t i = 0; i < d; i++)
            s->x[i] += s->xb[i];
    }

    ref_rmsnorm(s->x, s->x, m->output_norm, d, m->rms_eps);
    prepare(s, s->x, d);
    if (m->output_k)
        qact_quantize_k(&s->xq, s->x, d);
    mv(s, s->logits, &m->output_mat, s->x, d, m->vocab);
    return s->logits;
}

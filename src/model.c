#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int meta_u32(const gguf_file *f, const char *key, uint32_t *out, int required)
{
    const gguf_kv *kv = gguf_find(f, key);

    if (!kv) {
        if (required)
            fprintf(stderr, "model: missing %s\n", key);
        return required ? -1 : 1;
    }
    switch (kv->type) {
    case GGUF_U8: case GGUF_U16: case GGUF_U32: case GGUF_U64:
        *out = (uint32_t)kv->val.u;
        return 0;
    default:
        fprintf(stderr, "model: %s is %s, expected an unsigned integer\n",
                key, gguf_type_name(kv->type));
        return -1;
    }
}

static int meta_f32(const gguf_file *f, const char *key, float *out, float dflt)
{
    const gguf_kv *kv = gguf_find(f, key);

    if (!kv) {
        *out = dflt;
        return 0;
    }
    if (kv->type != GGUF_F32 && kv->type != GGUF_F64) {
        fprintf(stderr, "model: %s is %s, expected a float\n",
                key, gguf_type_name(kv->type));
        return -1;
    }
    *out = (float)kv->val.f;
    return 0;
}

/* Looks up a tensor and checks its shape.
 *
 * ggml stores dimensions in the opposite order from PyTorch: ne[0] is the
 * fastest-varying axis, so a linear layer PyTorch calls [out, in] appears here
 * as [in, out]. That is the layout a matrix-vector product wants, since one
 * output neuron's weights are then contiguous, but it means every shape check
 * reads backwards from the papers. Arguments below are in ggml order. */
static const gguf_tensor *want(const gguf_file *f, const char *name,
                               uint64_t ne0, uint64_t ne1)
{
    const gguf_tensor *t = gguf_tensor_find(f, name);
    uint32_t dims = ne1 ? 2 : 1;

    if (!t) {
        fprintf(stderr, "model: missing tensor %s\n", name);
        return NULL;
    }
    if (t->n_dims != dims) {
        fprintf(stderr, "model: %s has %u dimensions, expected %u\n",
                name, t->n_dims, dims);
        return NULL;
    }
    if (t->dims[0] != ne0 || (ne1 && t->dims[1] != ne1)) {
        fprintf(stderr, "model: %s is [%llu, %llu], expected [%llu, %llu]\n",
                name, (unsigned long long)t->dims[0],
                (unsigned long long)(t->n_dims > 1 ? t->dims[1] : 0),
                (unsigned long long)ne0, (unsigned long long)ne1);
        return NULL;
    }
    return t;
}

/* Resolves a matrix and, when it is quantized, repacks it for streaming. */
static int want_matrix(const gguf_file *f, jit_ctx *jit, const char *name,
                       uint64_t ne0, uint64_t ne1, matrix *out)
{
    const gguf_tensor *t = want(f, name, ne0, ne1);

    if (!t)
        return -1;
    out->t = t;
    out->quant = t->type != GGML_F32 && t->type != GGML_F16;
    out->jk = NULL;
    if (out->quant && qmat_repack(&out->q, t, (uint32_t)ne0, (uint32_t)ne1) != 0) {
        fprintf(stderr, "model: cannot repack %s\n", name);
        return -1;
    }
    if (out->quant && jit) {
        kalgo a = { t->type, (uint32_t)ne0 / QK };

        out->jk = jit_get(jit, &a, NULL);     /* NULL for formats it skips */
    }
    return 0;
}

int model_load(model *m, const gguf_file *f)
{
    const gguf_kv *arch = gguf_find(f, "general.architecture");
    uint32_t key_len = 0;
    int rc;

    memset(m, 0, sizeof *m);

    if (!arch || arch->type != GGUF_STRING
        || arch->val.s.len != 5 || memcmp(arch->val.s.data, "llama", 5) != 0) {
        fprintf(stderr, "model: only the llama architecture is supported\n");
        return -1;
    }

    if (meta_u32(f, "llama.block_count", &m->n_layers, 1) != 0
        || meta_u32(f, "llama.embedding_length", &m->d_model, 1) != 0
        || meta_u32(f, "llama.attention.head_count", &m->n_heads, 1) != 0
        || meta_u32(f, "llama.attention.head_count_kv", &m->n_kv_heads, 1) != 0
        || meta_u32(f, "llama.feed_forward_length", &m->ffn_hidden, 1) != 0
        || meta_u32(f, "llama.context_length", &m->context, 1) != 0)
        return -1;

    if (meta_f32(f, "llama.rope.freq_base", &m->rope_base, 10000.0f) != 0
        || meta_f32(f, "llama.attention.layer_norm_rms_epsilon", &m->rms_eps, 1e-5f) != 0)
        return -1;

    /* head_dim is stored, but derive it too and insist the two agree -- a
     * disagreement means one of our assumptions about the file is wrong. */
    rc = meta_u32(f, "llama.attention.key_length", &key_len, 0);
    if (rc < 0)
        return -1;
    if (m->n_heads == 0 || m->d_model % m->n_heads != 0) {
        fprintf(stderr, "model: %u heads do not divide d_model %u\n",
                m->n_heads, m->d_model);
        return -1;
    }
    m->head_dim = m->d_model / m->n_heads;
    if (rc == 0 && key_len != m->head_dim) {
        fprintf(stderr, "model: key_length %u but d_model/heads is %u\n",
                key_len, m->head_dim);
        return -1;
    }

    if (m->n_kv_heads == 0 || m->n_heads % m->n_kv_heads != 0) {
        fprintf(stderr, "model: %u query heads do not divide into %u kv heads\n",
                m->n_heads, m->n_kv_heads);
        return -1;
    }
    m->gqa_ratio = m->n_heads / m->n_kv_heads;

    /* vocab_size is advisory; the embedding table is the truth. */
    m->token_embd = gguf_tensor_find(f, "token_embd.weight");
    if (!m->token_embd || m->token_embd->n_dims != 2
        || m->token_embd->dims[0] != m->d_model) {
        fprintf(stderr, "model: token_embd.weight is missing or misshapen\n");
        return -1;
    }
    m->vocab = (uint32_t)m->token_embd->dims[1];

    m->output_norm = want(f, "output_norm.weight", m->d_model, 0);
    if (!m->output_norm)
        return -1;

    /* Tied embeddings: the output projection reuses the embedding table
     * rather than storing a second copy. Both layouts occur in the wild. */
    m->output = gguf_tensor_find(f, "output.weight");
    if (!m->output)
        m->output = m->token_embd;
    else if (!want(f, "output.weight", m->d_model, m->vocab))
        return -1;

    /* Present only when the model needs rope frequency scaling. Absence is
     * not an error -- it means the base frequencies are used unmodified. */
    m->rope_freqs = gguf_tensor_find(f, "rope_freqs.weight");
    if (m->rope_freqs
        && (m->rope_freqs->n_dims != 1 || m->rope_freqs->dims[0] != m->head_dim / 2)) {
        fprintf(stderr, "model: rope_freqs.weight is [%llu], expected [%u]\n",
                (unsigned long long)m->rope_freqs->dims[0], m->head_dim / 2);
        return -1;
    }

    m->layers = calloc(m->n_layers, sizeof *m->layers);
    if (!m->layers) {
        fprintf(stderr, "model: out of memory\n");
        return -1;
    }
    /* MARROW_KERNEL=neon turns generated kernels off, for measuring them. */
    {
        const char *k = getenv("MARROW_KERNEL");

        m->jit = k && strcmp(k, "neon") == 0 ? NULL : jit_create();
    }
    memset(&m->output_mat, 0, sizeof m->output_mat);
    m->output_mat.t = m->output;
    m->output_mat.quant = m->output->type != GGML_F32 && m->output->type != GGML_F16;
    if (m->output_mat.quant
        && qmat_repack(&m->output_mat.q, m->output, m->d_model, m->vocab) != 0) {
        fprintf(stderr, "model: cannot repack the output projection\n");
        model_free(m);
        return -1;
    }
    m->output_mat.jk = NULL;
    if (m->output_mat.quant && m->jit) {
        kalgo a = { m->output->type, m->d_model / QK };

        m->output_mat.jk = jit_get(m->jit, &a, NULL);
    }
    m->quantized = m->output_mat.quant;
    m->all_quant = m->output_mat.quant;
    m->output_k = m->output->type == GGML_Q6_K;

    for (uint32_t i = 0; i < m->n_layers; i++) {
        layer *l = &m->layers[i];
        uint32_t q_dim  = m->n_heads * m->head_dim;
        uint32_t kv_dim = m->n_kv_heads * m->head_dim;
        char name[64];

#define TENSOR(field, suffix, a, b)                                       \
        snprintf(name, sizeof name, "blk.%u." suffix, i);                 \
        if (want_matrix(f, m->jit, name, (a), (b), &l->field) != 0) {             \
            model_free(m); return -1;                                     \
        }                                                                 \
        m->quantized |= l->field.quant;                                   \
        m->all_quant &= l->field.quant;

        snprintf(name, sizeof name, "blk.%u.attn_norm.weight", i);
        l->attn_norm = want(f, name, m->d_model, 0);
        snprintf(name, sizeof name, "blk.%u.ffn_norm.weight", i);
        l->ffn_norm = want(f, name, m->d_model, 0);
        if (!l->attn_norm || !l->ffn_norm) { model_free(m); return -1; }

        TENSOR(attn_q,    "attn_q.weight",      m->d_model, q_dim)
        TENSOR(attn_k,    "attn_k.weight",      m->d_model, kv_dim)
        TENSOR(attn_v,    "attn_v.weight",      m->d_model, kv_dim)
        TENSOR(attn_out,  "attn_output.weight", q_dim,      m->d_model)
        TENSOR(ffn_gate,  "ffn_gate.weight",    m->d_model, m->ffn_hidden)
        TENSOR(ffn_up,    "ffn_up.weight",      m->d_model, m->ffn_hidden)
        TENSOR(ffn_down,  "ffn_down.weight",    m->ffn_hidden, m->d_model)
#undef TENSOR
    }
    return 0;
}

void model_free(model *m)
{
    for (uint32_t i = 0; m->layers && i < m->n_layers; i++) {
        layer *l = &m->layers[i];
        matrix *all[] = { &l->attn_q, &l->attn_k, &l->attn_v, &l->attn_out,
                          &l->ffn_gate, &l->ffn_up, &l->ffn_down };

        for (size_t j = 0; j < sizeof all / sizeof *all; j++)
            qmat_free(&all[j]->q);
    }
    qmat_free(&m->output_mat.q);
    jit_destroy(m->jit);
    m->jit = NULL;
    free(m->layers);
    m->layers = NULL;
}

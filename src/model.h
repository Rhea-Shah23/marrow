#ifndef MARROW_MODEL_H
#define MARROW_MODEL_H

#include "gguf.h"
#include "quant.h"
#include "jit/jit.h"

/* A weight matrix. Float tensors are read in place from the mapping; Q4_0 and
 * Q8_0 ones are repacked into q at load, and t is kept for the shape. */
typedef struct {
    const gguf_tensor *t;
    qmat q;
    int quant;
    const jit_kernel *jk;       /* generated kernel, or NULL for NEON */
} matrix;

typedef struct {
    const gguf_tensor *attn_norm;
    matrix attn_q, attn_k, attn_v, attn_out;
    const gguf_tensor *ffn_norm;
    matrix ffn_gate, ffn_up, ffn_down;
} layer;

typedef struct {
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t ffn_hidden;
    uint32_t vocab;
    uint32_t context;

    float rope_base;
    float rms_eps;

    /* n_heads / n_kv_heads. Grouped-query attention shares one key/value head
     * across this many query heads. */
    uint32_t gqa_ratio;

    const gguf_tensor *token_embd;
    const gguf_tensor *output_norm;
    const gguf_tensor *output;       /* token_embd when embeddings are tied */
    const gguf_tensor *rope_freqs;   /* NULL when rope needs no scaling */
    matrix output_mat;               /* the projection to logits */
    int output_k;                    /* output projection reads Q8_K activations */
    int quantized;                   /* any matrix is quantized */
    int all_quant;                   /* every matrix is, so activations are only ever read as int8 */

    layer *layers;
    jit_ctx *jit;                    /* owns the generated code */
} model;

/* Resolves every tensor the forward pass needs and checks its shape against
 * the metadata. Returns 0 on success. */
int  model_load(model *m, const gguf_file *f);
void model_free(model *m);

#endif /* MARROW_MODEL_H */

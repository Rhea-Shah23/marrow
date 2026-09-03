#ifndef MARROW_VOCAB_H
#define MARROW_VOCAB_H

#include "gguf.h"

/* Token classes, as stored in tokenizer.ggml.token_type. Only the ones we act
 * on are named. Control tokens matter because BPE must never produce one by
 * merging ordinary text -- they are only ever inserted deliberately. */
enum {
    TOKEN_NORMAL  = 1,
    TOKEN_UNKNOWN = 2,
    TOKEN_CONTROL = 3,
    TOKEN_USER    = 4,
    TOKEN_UNUSED  = 5,
    TOKEN_BYTE    = 6,
};

typedef struct {
    /* id -> token text, pointing into the file mapping. */
    const gguf_str *tokens;
    const int32_t  *types;
    uint32_t        n_tokens;

    /* text -> id. Open addressing; slot holds id + 1, so zero means empty. */
    uint32_t *by_text;
    uint32_t  text_mask;

    /* (left id, right id) -> merge rank and result. Ranks are priorities:
     * lower merges first. */
    uint64_t *pair_key;
    uint32_t *pair_rank;      /* UINT32_MAX marks an empty slot */
    uint32_t *pair_result;
    uint32_t  pair_mask;
    uint32_t  n_merges;       /* rules in the file */
    uint32_t  n_pairs;        /* rules actually installed */

    /* GPT-2 byte encoding. Raw bytes are not looked up directly -- each maps
     * to a printable codepoint first, so the vocabulary holds no control
     * characters and no invalid UTF-8. */
    uint32_t byte_to_cp[256];
    int16_t  cp_to_byte[512];   /* -1 where no byte maps to that codepoint */

    /* Every raw byte, as a token id. BPE starts from these, so a gap here
     * would make some input untokenizable; resolved once at load. */
    int32_t  byte_token[256];

    uint32_t bos_id;
    uint32_t eos_id;
} vocab;

/* Returns 0 on success, with a reason on stderr otherwise. The vocab borrows
 * from the gguf mapping and must not outlive it. */
int  vocab_load(vocab *v, const gguf_file *f);
void vocab_free(vocab *v);

/* Returns the token id for exact text, or -1. */
int32_t vocab_lookup(const vocab *v, const char *text, size_t len);

/* Returns the merge rank for a pair, or -1 if the pair is not a merge.
 * On success *result receives the id the pair merges into. */
int64_t vocab_merge_rank(const vocab *v, uint32_t a, uint32_t b, uint32_t *result);

#endif /* MARROW_VOCAB_H */

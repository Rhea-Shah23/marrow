#ifndef MARROW_TOKENIZER_H
#define MARROW_TOKENIZER_H

#include "vocab.h"

typedef struct {
    uint32_t *ids;
    size_t    n;
    size_t    cap;
} tokens;

void tokens_free(tokens *t);

/* Encodes text into out, which is appended to. Returns 0 on success.
 *
 * Special tokens written literally in the text are not recognised; the input
 * is treated as plain text throughout. That matches what we need for the
 * differential tests, and the chat template will need it revisited. */
int tokenize(const vocab *v, const char *text, size_t len, int add_bos, tokens *out);

/* Writes the text of one token to buf and returns its length, or 0 if it does
 * not fit. Control tokens have no text and produce nothing. */
size_t detokenize(const vocab *v, uint32_t id, char *buf, size_t cap);

#endif /* MARROW_TOKENIZER_H */

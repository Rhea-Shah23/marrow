#ifndef MARROW_UNICODE_H
#define MARROW_UNICODE_H

#include <stddef.h>
#include <stdint.h>

/* Decodes one UTF-8 sequence starting at s, which must not be empty.
 *
 * Returns the codepoint and writes its encoded length to *len. Malformed input
 * yields U+FFFD with a length of 1, so a caller stepping by *len always makes
 * progress and never reads past the end. Text reaching the tokenizer is
 * usually well formed, but "usually" is not a guarantee we can build on. */
uint32_t utf8_decode(const char *s, size_t avail, size_t *len);

/* Encodes cp into buf, which needs 4 bytes. Returns the length written. */
size_t utf8_encode(uint32_t cp, char *buf);

int uni_is_letter(uint32_t cp);
int uni_is_number(uint32_t cp);
int uni_is_space(uint32_t cp);

#endif /* MARROW_UNICODE_H */

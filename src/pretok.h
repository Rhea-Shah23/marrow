#ifndef MARROW_PRETOK_H
#define MARROW_PRETOK_H

#include <stddef.h>

/* Length in bytes of the pre-token beginning at s.
 *
 * Text is split into chunks before any BPE merging, and merges never cross a
 * chunk boundary, so this step decides a great deal about the final token
 * sequence. Never returns 0 for a non-empty input -- the pattern covers every
 * character, and the caller is guaranteed to advance. */
size_t pretok_next(const char *s, size_t n);

#endif /* MARROW_PRETOK_H */

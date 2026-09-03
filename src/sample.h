#ifndef MARROW_SAMPLE_H
#define MARROW_SAMPLE_H

#include <stdint.h>

/* Greedy selection: the highest-scoring token.
 *
 * Deterministic, which is what the differential tests want. Temperature and
 * nucleus sampling belong here too, but nothing needs them yet and an unused
 * knob is a thing that can be wrong without anyone noticing. */
uint32_t sample_greedy(const float *logits, uint32_t n);

#endif /* MARROW_SAMPLE_H */

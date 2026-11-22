#ifndef MARROW_QUANT_H
#define MARROW_QUANT_H

#include "gguf.h"

#define QK  32          /* weights per block, Q4_0 / Q4_1 / Q8_0 */
#define QKK 256         /* weights per super-block, Q6_K */

/* On-disk blocks, exactly as GGUF stores them.
 *
 *   Q8_0: fp16 scale, 32 int8 values.                         34 bytes
 *   Q4_0: fp16 scale, 16 bytes holding 32 unsigned nibbles.   18 bytes
 *   Q4_1: fp16 scale, fp16 minimum, 16 bytes of nibbles.      20 bytes
 *   Q6_K: 256 weights as 4 low bits (128 B) plus 2 high bits
 *         (64 B), sixteen int8 group scales, fp16 super scale. 210 bytes
 *
 * Nibbles are stored split rather than interleaved: byte j holds weight j in
 * its low half and weight j+16 in its high half. Q4_0 encodes
 * (nibble - 8) * scale, Q4_1 encodes nibble * scale + min, Q6_K encodes
 * (q - 32) * group_scale * super_scale with q a 6-bit value. */
typedef struct { _Float16 d; int8_t  qs[QK];     } block_q8_0;
typedef struct { _Float16 d; uint8_t qs[QK / 2]; } block_q4_0;
typedef struct { _Float16 d, m; uint8_t qs[QK / 2]; } block_q4_1;
typedef struct {
    uint8_t ql[QKK / 2];
    uint8_t qh[QKK / 4];
    int8_t  scales[QKK / 16];
    _Float16 d;
} block_q6_k;

/* A weight matrix repacked for streaming.
 *
 * The file interleaves a 2-byte scale with every 16 or 32 bytes of data, so
 * blocks are 18 or 34 bytes wide and nothing stays aligned. Here the data and
 * the scales are separate arrays: every vector load is 16-byte aligned, and
 * a row's data is one contiguous run. Same bytes, same arithmetic, different
 * address pattern.
 *
 * Q4_0 goes one step further and interleaves four rows. For each group of four
 * rows and each block, 64 bytes: four 16-byte vectors, where vector j holds,
 * for rows 0..3 in turn, the four source bytes 4j..4j+3 of that row's block.
 * Unpacking a vector's low nibbles gives weights 4j..4j+3 of all four rows
 * side by side, which is exactly the shape SDOT-by-element wants: one
 * instruction multiplies those into four rows' accumulator lanes against the
 * same four activation bytes. Scales are likewise grouped, four f16 per
 * (group, block). Row r's data starts at r * row_bytes either way, so slicing
 * by rows still works as long as slices begin on a multiple of four.
 *
 * Q6_K is the exception: it is left in the file, because its 210-byte
 * super-block is already dense and widening it to int8 would add a quarter
 * to the traffic of the largest tensor in the model. */
typedef struct {
    uint32_t type;
    uint32_t rows;          /* n_out */
    uint32_t cols;          /* n_in */
    uint32_t blocks;        /* per row, in units of the type's block */
    uint32_t row_bytes;     /* data bytes per row */
    uint8_t *qs;            /* rows * row_bytes */
    _Float16 *scale;        /* rows * blocks; NULL for Q6_K */
    _Float16 *min;          /* Q4_1 only */
    int owned;              /* qs was allocated here, not borrowed */
    int interleave;         /* 4 for the four-row Q4_0 layout, else 0 */
} qmat;

/* An activation vector in Q8_0: int8 values and one float scale per block.
 *
 * The scale is rounded through fp16 before use, as llama.cpp does, so that
 * both engines multiply by the same number and perplexities are comparable.
 * sum holds scale * sum(q) per block, which Q4_1's minimum term needs. nq is
 * -8 * sum(q) as an integer: Q4_0 weights are stored biased by 8, so the dot
 * of the raw nibbles with the activation overshoots by 8 * sum(x). Starting
 * the integer accumulator at nq instead of zero removes the bias for free.
 *
 * qk and kscale are the same vector quantized again with 256-wide blocks and
 * an unrounded float scale. That is the activation format Q6_K pairs with. */
typedef struct {
    int8_t *q;
    float  *scale;
    float  *sum;
    int32_t *nq;            /* -8 * sum(q) per block, the Q4_0 bias correction */
    int8_t *qk;
    float  *kscale;
    uint32_t n;
} qact;

int  qact_init(qact *a, uint32_t n);
void qact_free(qact *a);
void qact_quantize(qact *a, const float *x, uint32_t n);
void qact_quantize_k(qact *a, const float *x, uint32_t n);

int  qmat_repack(qmat *m, const gguf_tensor *t, uint32_t cols, uint32_t rows);
void qmat_free(qmat *m);

/* True for any type this module can load. */
int  quant_supported(uint32_t type);

/* The oracle. Straight from the formulas, integer products accumulated per
 * block exactly as the format defines them, float sum in double. Q6_K reads
 * the Q8_K form of the activation, everything else the Q8_0 form. */
void qref_matvec(float *out, const qmat *w, const qact *x,
                 uint32_t r0, uint32_t r1);

/* Element i of a quantized tensor, straight from the file layout. */
float quant_file_get(const gguf_tensor *t, uint64_t i);

#endif /* MARROW_QUANT_H */

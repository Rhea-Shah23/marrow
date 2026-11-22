#include "jit/ir.h"

#include <stdio.h>

/* Register plan.
 *
 * Scalar:
 *   x0  out            advanced by `rows` floats per tile
 *   x1  weights        tile base, advanced by rows * row_bytes per tile
 *   x2  scales         tile base, advanced by rows * blocks * 2 per tile
 *   x3  activation int8 values
 *   x4  activation scales
 *   x5  activation bias corrections (-8 * dx * sum(q))
 *   x6  tiles remaining
 *   x7..x9   running activation pointers within a tile
 *   x10      loop counter
 *   x11, x12 running weight and scale pointers within a tile
 *
 * Vector, allocated by `take` in this order so the callee-saved v8-v15 are
 * only touched when the schedule really needs them:
 *   accumulators, one per row, live across the whole tile
 *   combined scales (weight scale * activation scale), one per row, live
 *     for a group of four blocks
 *   the 0x0F mask, activation scales and corrections for the group
 *   two sets of activation block registers, alternated
 *   `temps` sets of {weights, low nibbles, dot product}, plus one set for
 *     scale conversion
 */

typedef struct {
    int next;
    int used_callee;
} regs;

static const int order[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31, 8, 9, 10, 11, 12, 13, 14, 15,
};

static int take(regs *r)
{
    int v;

    if (r->next >= 32)
        return -1;
    v = order[r->next++];
    if (v >= 8 && v <= 15)
        r->used_callee = 1;
    return v;
}

/* Loads two consecutive vectors. LDP reaches only +-1 KB, so past that this
 * falls back to a pair of single loads. */
static void ld2q(cbuf *c, int a, int b, int base, uint32_t off)
{
    if (off <= 1008) {
        emit(c, a64_ldp_q(a, b, base, (int)off));
    } else {
        emit(c, a64_ldr_q(a, base, off));
        emit(c, a64_ldr_q(b, base, off + 16));
    }
}

/* x = value, for values that do not fit an ADD immediate. */
static void mov_imm(cbuf *c, int x, uint32_t v)
{
    emit(c, a64_movz(x, v & 0xFFFF, 0));
    if (v >> 16)
        emit(c, a64_movk(x, v >> 16, 1));
}

/* x += v, for any v: ADD takes only a 12-bit immediate. Uses x15. */
static void add_big(cbuf *c, int x, uint32_t v)
{
    if (v <= 4095) {
        emit(c, a64_add_imm(x, x, v));
    } else {
        mov_imm(c, 15, v);
        emit(c, a64_add_reg(x, x, 15));
    }
}

int ksched_check(const kalgo *a, const ksched *s, const char **why)
{
    int need;

    if (a->type != GGML_Q4_0 && a->type != GGML_Q8_0) {
        *why = "only Q4_0 and Q8_0 are generated";
        return -1;
    }
    if (a->type == GGML_Q4_0 ? (s->rows < 4 || s->rows > 16 || s->rows % 4)
                             : (s->rows < 1 || s->rows > 8)) {
        *why = a->type == GGML_Q4_0 ? "Q4_0 rows must be 4, 8, 12 or 16"
                                    : "rows must be 1..8";
        return -1;
    }
    if (s->unroll < 4 || s->unroll % 4 || a->blocks % s->unroll) {
        *why = "unroll must be a multiple of 4 dividing the block count";
        return -1;
    }
    if (s->temps < 1 || s->temps > 4) {
        *why = "temps must be 1..4";
        return -1;
    }
    /* 2 per row, 3 scalars-per-group, 4 activation, 3 per temp set, 1 spare. */
    need = (a->type == GGML_Q4_0 ? 2 * (int)(s->rows / 4) : 2 * (int)s->rows)
           + 3 + 4 + 3 * (int)s->temps + 1;
    if (need > 32) {
        *why = "needs more than 32 vector registers";
        return -1;
    }
    {
        uint32_t data = a->type == GGML_Q4_0 ? 16 : 32;
        uint32_t row_bytes = a->blocks * data;
        uint32_t span = a->type == GGML_Q4_0
            ? (s->rows / 4 - 1) * a->blocks * 64 + s->unroll * 64
            : (s->rows - 1) * row_bytes + s->unroll * data;

        if (span > 65520 - 64) {
            *why = "row stride too large for immediate offsets";
            return -1;
        }
    }
    return 0;
}

/* Q4_0 on the four-row interleaved layout. See quant.h for the layout and
 * kernels_neon.c for the same computation in intrinsics.
 *
 * Scalar registers as in the general kernel, with x5 now pointing at the
 * int32 bias corrections. One tile is rows/4 groups of four rows; each group
 * has its own accumulator vector whose four lanes are its four output rows. */
static long lower_q4(cbuf *c, const kalgo *a, const ksched *s)
{
    const uint32_t G = s->rows / 4;
    const uint32_t group_bytes = a->blocks * 64;
    const uint32_t group_scale_bytes = a->blocks * 8;
    const uint32_t iters = a->blocks / s->unroll;
    regs rg = {0, 0};
    int acc[4], sv[4], mask, xsv, nqv, xb[2][2], tv[4], tl[4], tt[4], ws;
    size_t start, tile_top, loop_top = 0;
    uint32_t temp_ctr = 0, xsel = 0;

    for (uint32_t i = 0; i < G; i++) acc[i] = take(&rg);
    for (uint32_t i = 0; i < G; i++) sv[i] = take(&rg);
    mask = take(&rg);
    xsv = take(&rg);
    nqv = take(&rg);
    xb[0][0] = take(&rg); xb[0][1] = take(&rg);
    xb[1][0] = take(&rg); xb[1][1] = take(&rg);
    for (uint32_t t = 0; t < s->temps; t++) {
        tv[t] = take(&rg); tl[t] = take(&rg); tt[t] = take(&rg);
    }
    ws = take(&rg);

    while (c->n % 4)
        emit(c, a64_nop());
    start = c->n;

    if (rg.used_callee) {
        emit(c, a64_stp_d_pre_sp(8, 9, -64));
        emit(c, a64_stp_d_sp(10, 11, 16));
        emit(c, a64_stp_d_sp(12, 13, 32));
        emit(c, a64_stp_d_sp(14, 15, 48));
    }
    emit(c, a64_movi_16b(mask, 0x0F));

    tile_top = c->n;
    for (uint32_t i = 0; i < G; i++)
        emit(c, a64_movi_16b(acc[i], 0));
    emit(c, a64_mov(7, 3));
    emit(c, a64_mov(8, 4));
    emit(c, a64_mov(9, 5));
    emit(c, a64_mov(11, 1));
    emit(c, a64_mov(12, 2));
    if (iters > 1) {
        emit(c, a64_movz(10, iters, 0));
        loop_top = c->n;
    }

    for (uint32_t g4 = 0; g4 < s->unroll / 4; g4++) {
        /* Dequantization constants for four blocks: bias corrections and the
         * activation scales, each one 16-byte load shared by every group. */
        emit(c, a64_ldr_q(nqv, 9, g4 * 16));
        emit(c, a64_ldr_q(xsv, 8, g4 * 16));

        for (uint32_t j = 0; j < 4; j++) {
            uint32_t blk = g4 * 4 + j;
            int x0 = xb[xsel][0], x1 = xb[xsel][1];

            ld2q(c, x0, x1, 7, blk * 32);
            xsel ^= 1;

            for (uint32_t gi = 0; gi < G; gi++) {
                uint32_t k = temp_ctr++ % s->temps;

                /* The integer accumulator starts at -8 * sum(x), so the dot
                 * of raw nibbles comes out already bias-corrected. */
                emit(c, a64_dup_elem(tt[k], nqv, j));
                for (uint32_t jj = 0; jj < 4; jj++) {
                    emit(c, a64_ldr_q(tv[k], 11, gi * group_bytes + blk * 64 + jj * 16));
                    emit(c, a64_and_16b(tl[k], tv[k], mask));
                    emit(c, a64_ushr_16b(tv[k], tv[k], 4));
                    emit(c, a64_sdot_elem(tt[k], tl[k], x0, jj));
                    emit(c, a64_sdot_elem(tt[k], tv[k], x1, jj));
                }
                emit(c, a64_ldr_d(ws, 12, gi * group_scale_bytes + blk * 8));
                emit(c, a64_fcvtl(sv[gi], ws));
                emit(c, a64_fmul_elem(sv[gi], sv[gi], xsv, j));
                emit(c, a64_scvtf_4s(tt[k], tt[k]));
                emit(c, a64_fmla_4s(acc[gi], tt[k], sv[gi]));
            }
        }
    }

    if (s->prefetch) {
        for (uint32_t gi = 0; gi < G; gi++)
            for (uint32_t off = 0; off < s->unroll * 64; off += 128) {
                uint32_t at = s->prefetch + gi * group_bytes + off;

                if (at <= 32760)
                    emit(c, a64_prfm(1, 11, at));
            }
    }

    if (iters > 1) {
        add_big(c, 7, s->unroll * 32);
        add_big(c, 8, s->unroll * 4);
        add_big(c, 9, s->unroll * 4);
        add_big(c, 11, s->unroll * 64);
        add_big(c, 12, s->unroll * 8);
        emit(c, a64_subs_imm(10, 10, 1));
        cbuf_patch(c, emit(c, a64_b_cond(A64_NE, 0)), loop_top);
    }

    /* Each accumulator is four finished outputs. */
    for (uint32_t gi = 0; gi < G; gi++)
        emit(c, a64_str_q(acc[gi], 0, gi * 16));
    add_big(c, 0, G * 16);
    mov_imm(c, 13, G * group_bytes);
    mov_imm(c, 14, G * group_scale_bytes);
    emit(c, a64_add_reg(1, 1, 13));
    emit(c, a64_add_reg(2, 2, 14));
    emit(c, a64_sub_imm(6, 6, 1));
    cbuf_patch(c, emit(c, a64_cbnz(6, 0)), tile_top);

    if (rg.used_callee) {
        emit(c, a64_ldp_d_sp(14, 15, 48));
        emit(c, a64_ldp_d_sp(12, 13, 32));
        emit(c, a64_ldp_d_sp(10, 11, 16));
        emit(c, a64_ldp_d_post_sp(8, 9, 64));
    }
    emit(c, a64_ret());
    return (long)start;
}

static long lower_q8(cbuf *c, const kalgo *a, const ksched *s);

long kernel_lower(cbuf *c, const kalgo *a, const ksched *s)
{
    const char *why;

    if (ksched_check(a, s, &why) != 0) {
        fprintf(stderr, "jit: %s\n", why);
        return -1;
    }
    return a->type == GGML_Q4_0 ? lower_q4(c, a, s) : lower_q8(c, a, s);
}

static long lower_q8(cbuf *c, const kalgo *a, const ksched *s)
{
    const int q4 = 0;
    const uint32_t data = q4 ? 16 : 32;             /* weight bytes per block */
    const uint32_t row_bytes = a->blocks * data;
    const uint32_t row_scale_bytes = a->blocks * 2;
    const uint32_t iters = a->blocks / s->unroll;
    const uint32_t R = s->rows;
    regs rg = {0, 0};
    int acc[8], comb[8], mask = -1, xsv, xnv, xb[2][2];
    int tw[4], tl[4], tt[4], ws;
    size_t start, tile_top, loop_top = 0;
    uint32_t temp_ctr = 0, xsel = 0;

    for (uint32_t i = 0; i < R; i++) acc[i] = take(&rg);
    for (uint32_t i = 0; i < R; i++) comb[i] = take(&rg);
    if (q4) mask = take(&rg);
    xsv = take(&rg);
    xnv = take(&rg);
    xb[0][0] = take(&rg); xb[0][1] = take(&rg);
    xb[1][0] = take(&rg); xb[1][1] = take(&rg);
    for (uint32_t t = 0; t < s->temps; t++) {
        tw[t] = take(&rg); tl[t] = take(&rg); tt[t] = take(&rg);
    }
    ws = take(&rg);

    while (c->n % 4)
        emit(c, a64_nop());
    start = c->n;

    if (rg.used_callee) {
        emit(c, a64_stp_d_pre_sp(8, 9, -64));
        emit(c, a64_stp_d_sp(10, 11, 16));
        emit(c, a64_stp_d_sp(12, 13, 32));
        emit(c, a64_stp_d_sp(14, 15, 48));
    }
    if (q4)
        emit(c, a64_movi_16b(mask, 0x0F));

    tile_top = c->n;
    for (uint32_t i = 0; i < R; i++)
        emit(c, a64_eor_16b(acc[i], acc[i], acc[i]));
    emit(c, a64_mov(7, 3));
    emit(c, a64_mov(8, 4));
    emit(c, a64_mov(9, 5));
    emit(c, a64_mov(11, 1));
    emit(c, a64_mov(12, 2));
    if (iters > 1) {
        emit(c, a64_movz(10, iters, 0));
        loop_top = c->n;
    }

    /* One iteration of the block loop, `unroll` blocks, in groups of four. */
    for (uint32_t g = 0; g < s->unroll / 4; g++) {
        /* Four blocks' worth of scales for every row. The correction term
         * (-8 * dx * sum(q)) times the weight scale is added to the row's
         * accumulator here, once per group, and the combined scale
         * weight * dx is formed for the per-block multiply-adds below. */
        if (q4)
            emit(c, a64_ldr_q(xnv, 9, g * 16));
        emit(c, a64_ldr_q(xsv, 8, g * 16));
        for (uint32_t i = 0; i < R; i++) {
            emit(c, a64_ldr_d(ws, 12, i * row_scale_bytes + g * 8));
            emit(c, a64_fcvtl(comb[i], ws));
            if (q4)
                emit(c, a64_fmla_4s(acc[i], comb[i], xnv));
            emit(c, a64_fmul_4s(comb[i], comb[i], xsv));
        }

        for (uint32_t j = 0; j < 4; j++) {
            uint32_t blk = g * 4 + j;
            int x0 = xb[xsel][0], x1 = xb[xsel][1];

            ld2q(c, x0, x1, 7, blk * 32);
            xsel ^= 1;

            for (uint32_t i = 0; i < R; i++) {
                uint32_t k = temp_ctr++ % s->temps;
                uint32_t off = i * row_bytes + blk * data;

                emit(c, a64_movi_16b(tt[k], 0));
                if (q4) {
                    emit(c, a64_ldr_q(tw[k], 11, off));
                    emit(c, a64_and_16b(tl[k], tw[k], mask));
                    emit(c, a64_ushr_16b(tw[k], tw[k], 4));
                    emit(c, a64_usdot(tt[k], tl[k], x0));
                    emit(c, a64_usdot(tt[k], tw[k], x1));
                } else {
                    ld2q(c, tw[k], tl[k], 11, off);
                    emit(c, a64_sdot(tt[k], tw[k], x0));
                    emit(c, a64_sdot(tt[k], tl[k], x1));
                }
                emit(c, a64_scvtf_4s(tt[k], tt[k]));
                emit(c, a64_fmla_elem(acc[i], tt[k], comb[i], j));
            }
        }
    }

    if (s->prefetch) {
        for (uint32_t i = 0; i < R; i++)
            for (uint32_t off = 0; off < s->unroll * data; off += 128) {
                uint32_t at = s->prefetch + i * row_bytes + off;

                if (at <= 32760)
                    emit(c, a64_prfm(1, 11, at));
            }
    }

    if (iters > 1) {
        add_big(c, 7, s->unroll * 32);
        add_big(c, 8, s->unroll * 4);
        add_big(c, 9, s->unroll * 4);
        add_big(c, 11, s->unroll * data);
        add_big(c, 12, s->unroll * 2);
        emit(c, a64_subs_imm(10, 10, 1));
        cbuf_patch(c, emit(c, a64_b_cond(A64_NE, 0)), loop_top);
    }

    /* Horizontal sum of each accumulator into the output. */
    for (uint32_t i = 0; i < R; i++) {
        emit(c, a64_faddp_4s(acc[i], acc[i], acc[i]));
        emit(c, a64_faddp_s(acc[i], acc[i]));
        emit(c, a64_str_s(acc[i], 0, i * 4));
    }
    add_big(c, 0, R * 4);
    /* Tile strides can exceed the 12-bit immediate, so build them in a
     * register: x13 = rows * row_bytes, x14 = rows * row_scale_bytes. */
    mov_imm(c, 13, R * row_bytes);
    mov_imm(c, 14, R * row_scale_bytes);
    emit(c, a64_add_reg(1, 1, 13));
    emit(c, a64_add_reg(2, 2, 14));
    emit(c, a64_sub_imm(6, 6, 1));
    cbuf_patch(c, emit(c, a64_cbnz(6, 0)), tile_top);

    if (rg.used_callee) {
        emit(c, a64_ldp_d_sp(14, 15, 48));
        emit(c, a64_ldp_d_sp(12, 13, 32));
        emit(c, a64_ldp_d_sp(10, 11, 16));
        emit(c, a64_ldp_d_post_sp(8, 9, 64));
    }
    emit(c, a64_ret());
    return (long)start;
}

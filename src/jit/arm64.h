#ifndef MARROW_JIT_ARM64_H
#define MARROW_JIT_ARM64_H

/* ARM64 instruction encoders.
 *
 * Every A64 instruction is one 32-bit word, so encoding is bit packing: a
 * fixed opcode pattern with register numbers and immediates dropped into known
 * fields. Each function here returns the word for one instruction and does
 * nothing else. There is no state, no label handling, no buffer; those live
 * in emit.h. The set is exactly what the quantized matvec generator uses.
 *
 * tests/test_arm64.c assembles the same instructions from text with the
 * system assembler and requires the words to match, so the field layouts
 * below are checked rather than trusted.
 *
 * Register arguments are plain numbers. X31 is XZR in the instructions that
 * accept the zero register and SP in the ones that accept the stack pointer;
 * these encoders never emit SP.
 *
 * Vector arrangement is fixed per function and named in it: the Q suffix
 * means the full 128-bit register, 16B / 4S / 8H the lane layout.
 */

#include <stdint.h>

typedef uint32_t insn;

/* ---- integer ------------------------------------------------------------ */

static inline insn a64_add_imm(int rd, int rn, unsigned imm12)
{ return 0x91000000u | (imm12 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)rd; }

static inline insn a64_sub_imm(int rd, int rn, unsigned imm12)
{ return 0xD1000000u | (imm12 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)rd; }

/* CMP xn, #imm is SUBS xzr, xn, #imm. */
static inline insn a64_cmp_imm(int rn, unsigned imm12)
{ return 0xF100001Fu | (imm12 & 0xFFF) << 10 | (unsigned)rn << 5; }

static inline insn a64_subs_imm(int rd, int rn, unsigned imm12)
{ return 0xF1000000u | (imm12 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)rd; }

static inline insn a64_add_reg(int rd, int rn, int rm)
{ return 0x8B000000u | (unsigned)rm << 16 | (unsigned)rn << 5 | (unsigned)rd; }

/* ADD xd, xn, xm, LSL #shift */
static inline insn a64_add_lsl(int rd, int rn, int rm, unsigned shift)
{ return 0x8B000000u | (unsigned)rm << 16 | (shift & 63) << 10 | (unsigned)rn << 5 | (unsigned)rd; }

static inline insn a64_sub_reg(int rd, int rn, int rm)
{ return 0xCB000000u | (unsigned)rm << 16 | (unsigned)rn << 5 | (unsigned)rd; }

static inline insn a64_cmp_reg(int rn, int rm)
{ return 0xEB00001Fu | (unsigned)rm << 16 | (unsigned)rn << 5; }

static inline insn a64_mul(int rd, int rn, int rm)
{ return 0x9B007C00u | (unsigned)rm << 16 | (unsigned)rn << 5 | (unsigned)rd; }

static inline insn a64_mov(int rd, int rm)
{ return 0xAA0003E0u | (unsigned)rm << 16 | (unsigned)rd; }

static inline insn a64_movz(int rd, unsigned imm16, unsigned hw)
{ return 0xD2800000u | (hw & 3) << 21 | (imm16 & 0xFFFF) << 5 | (unsigned)rd; }

static inline insn a64_movk(int rd, unsigned imm16, unsigned hw)
{ return 0xF2800000u | (hw & 3) << 21 | (imm16 & 0xFFFF) << 5 | (unsigned)rd; }

static inline insn a64_ldr_x(int rt, int rn, unsigned byte_off)
{ return 0xF9400000u | (byte_off / 8 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)rt; }

static inline insn a64_str_x(int rt, int rn, unsigned byte_off)
{ return 0xF9000000u | (byte_off / 8 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)rt; }

static inline insn a64_ldr_w(int rt, int rn, unsigned byte_off)
{ return 0xB9400000u | (byte_off / 4 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)rt; }

static inline insn a64_prfm(int prfop, int rn, unsigned byte_off)
{ return 0xF9800000u | (byte_off / 8 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)prfop; }

static inline insn a64_nop(void) { return 0xD503201Fu; }

/* STP dt1, dt2, [sp, #off]!  and  LDP dt1, dt2, [sp], #off. The only stack
 * traffic the generator needs: d8-d15 are callee-saved, so a kernel that wants
 * more than the 24 free vector registers spills them around its body. */
static inline insn a64_stp_d_pre_sp(int vt1, int vt2, int byte_off)
{ return 0x6D800000u | ((unsigned)(byte_off / 8) & 0x7F) << 15
       | (unsigned)vt2 << 10 | 31u << 5 | (unsigned)vt1; }

static inline insn a64_ldp_d_post_sp(int vt1, int vt2, int byte_off)
{ return 0x6CC00000u | ((unsigned)(byte_off / 8) & 0x7F) << 15
       | (unsigned)vt2 << 10 | 31u << 5 | (unsigned)vt1; }

/* Signed-offset forms, no writeback: STP dt1, dt2, [sp, #off]. */
static inline insn a64_stp_d_sp(int vt1, int vt2, int byte_off)
{ return 0x6D000000u | ((unsigned)(byte_off / 8) & 0x7F) << 15
       | (unsigned)vt2 << 10 | 31u << 5 | (unsigned)vt1; }

static inline insn a64_ldp_d_sp(int vt1, int vt2, int byte_off)
{ return 0x6D400000u | ((unsigned)(byte_off / 8) & 0x7F) << 15
       | (unsigned)vt2 << 10 | 31u << 5 | (unsigned)vt1; }

static inline insn a64_ret(void) { return 0xD65F03C0u; }

/* ---- control flow --------------------------------------------------------
 * Branch offsets are in instructions, relative to the branch itself. */

enum { A64_EQ = 0, A64_NE = 1, A64_HS = 2, A64_LO = 3, A64_MI = 4, A64_PL = 5,
       A64_HI = 8, A64_LS = 9, A64_GE = 10, A64_LT = 11, A64_GT = 12, A64_LE = 13 };

static inline insn a64_b(int off)
{ return 0x14000000u | ((unsigned)off & 0x3FFFFFF); }

static inline insn a64_b_cond(int cond, int off)
{ return 0x54000000u | ((unsigned)off & 0x7FFFF) << 5 | (unsigned)cond; }

static inline insn a64_cbz(int rt, int off)
{ return 0xB4000000u | ((unsigned)off & 0x7FFFF) << 5 | (unsigned)rt; }

static inline insn a64_cbnz(int rt, int off)
{ return 0xB5000000u | ((unsigned)off & 0x7FFFF) << 5 | (unsigned)rt; }

/* ---- vector loads and stores --------------------------------------------- */

static inline insn a64_ldr_q(int vt, int rn, unsigned byte_off)
{ return 0x3DC00000u | (byte_off / 16 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)vt; }

static inline insn a64_ldr_d(int vt, int rn, unsigned byte_off)
{ return 0xFD400000u | (byte_off / 8 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)vt; }

static inline insn a64_ldr_s(int vt, int rn, unsigned byte_off)
{ return 0xBD400000u | (byte_off / 4 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)vt; }

static inline insn a64_ldr_h(int vt, int rn, unsigned byte_off)
{ return 0x7D400000u | (byte_off / 2 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)vt; }

static inline insn a64_str_q(int vt, int rn, unsigned byte_off)
{ return 0x3D800000u | (byte_off / 16 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)vt; }

static inline insn a64_str_s(int vt, int rn, unsigned byte_off)
{ return 0xBD000000u | (byte_off / 4 & 0xFFF) << 10 | (unsigned)rn << 5 | (unsigned)vt; }

/* LDP qt1, qt2, [xn, #off]. off is a signed multiple of 16 in [-1024, 1008]. */
static inline insn a64_ldp_q(int vt1, int vt2, int rn, int byte_off)
{ return 0xAD400000u | ((unsigned)(byte_off / 16) & 0x7F) << 15
       | (unsigned)vt2 << 10 | (unsigned)rn << 5 | (unsigned)vt1; }

/* ---- vector integer ------------------------------------------------------ */

static inline insn a64_and_16b(int vd, int vn, int vm)
{ return 0x4E201C00u | (unsigned)vm << 16 | (unsigned)vn << 5 | (unsigned)vd; }

static inline insn a64_orr_16b(int vd, int vn, int vm)
{ return 0x4EA01C00u | (unsigned)vm << 16 | (unsigned)vn << 5 | (unsigned)vd; }

static inline insn a64_eor_16b(int vd, int vn, int vm)
{ return 0x6E201C00u | (unsigned)vm << 16 | (unsigned)vn << 5 | (unsigned)vd; }

/* USHR vd.16b, vn.16b, #shift, shift in 1..8 */
static inline insn a64_ushr_16b(int vd, int vn, unsigned shift)
{ return 0x6F000400u | (16 - shift) << 16 | (unsigned)vn << 5 | (unsigned)vd; }

static inline insn a64_sub_16b(int vd, int vn, int vm)
{ return 0x6E208400u | (unsigned)vm << 16 | (unsigned)vn << 5 | (unsigned)vd; }

static inline insn a64_add_4s(int vd, int vn, int vm)
{ return 0x4EA08400u | (unsigned)vm << 16 | (unsigned)vn << 5 | (unsigned)vd; }

/* MOVI vd.16b, #imm8 */
static inline insn a64_movi_16b(int vd, unsigned imm8)
{ return 0x4F00E400u | (imm8 >> 5) << 16 | (imm8 & 31) << 5 | (unsigned)vd; }

/* SDOT vd.4s, vn.16b, vm.16b: four 4-way int8 dot products accumulated. */
static inline insn a64_sdot(int vd, int vn, int vm)
{ return 0x4E809400u | (unsigned)vm << 16 | (unsigned)vn << 5 | (unsigned)vd; }

/* SDOT vd.4s, vn.16b, vm.4b[idx]: every 32-bit lane of vd accumulates the
 * 4-way dot of its own four bytes of vn with the SAME four bytes of vm,
 * selected by idx (0..3). With four rows' weights interleaved in vn, one
 * instruction advances four rows at once and leaves each row's partial sum in
 * its own lane, with no horizontal add needed afterwards. */
static inline insn a64_sdot_elem(int vd, int vn, int vm, unsigned idx)
{ return 0x4F80E000u | (idx & 1) << 21 | (unsigned)(vm >> 4) << 20
       | (unsigned)(vm & 15) << 16 | (idx >> 1) << 11
       | (unsigned)vn << 5 | (unsigned)vd; }

/* DUP vd.4s, vn.s[idx]: broadcast one lane. */
static inline insn a64_dup_elem(int vd, int vn, unsigned idx)
{ return 0x4E000400u | ((idx << 3 | 4u) << 16) | (unsigned)vn << 5 | (unsigned)vd; }

/* USDOT vd.4s, vn.16b, vm.16b: as SDOT, but vn holds unsigned bytes. This is
 * what lets Q4_0 nibbles (0..15) be multiplied against signed activations
 * without first subtracting the bias of 8 from every weight; the bias is
 * instead removed once per block from a precomputed activation sum. Needs
 * FEAT_I8MM, which the M4 has. */
static inline insn a64_usdot(int vd, int vn, int vm)
{ return 0x4E809C00u | (unsigned)vm << 16 | (unsigned)vn << 5 | (unsigned)vd; }

/* ---- vector float -------------------------------------------------------- */

static inline insn a64_scvtf_4s(int vd, int vn)
{ return 0x4E21D800u | (unsigned)vn << 5 | (unsigned)vd; }

static inline insn a64_fmla_4s(int vd, int vn, int vm)
{ return 0x4E20CC00u | (unsigned)vm << 16 | (unsigned)vn << 5 | (unsigned)vd; }

/* FMLA vd.4s, vn.4s, vm.s[idx] */
static inline insn a64_fmla_elem(int vd, int vn, int vm, unsigned idx)
{ return 0x4F801000u | (idx & 1) << 21 | (unsigned)(vm >> 4) << 20
       | (unsigned)(vm & 15) << 16 | (idx >> 1) << 11
       | (unsigned)vn << 5 | (unsigned)vd; }

/* FMUL vd.4s, vn.4s, vm.s[idx] */
static inline insn a64_fmul_elem(int vd, int vn, int vm, unsigned idx)
{ return 0x4F809000u | (idx & 1) << 21 | (unsigned)(vm >> 4) << 20
       | (unsigned)(vm & 15) << 16 | (idx >> 1) << 11
       | (unsigned)vn << 5 | (unsigned)vd; }

static inline insn a64_fmul_4s(int vd, int vn, int vm)
{ return 0x6E20DC00u | (unsigned)vm << 16 | (unsigned)vn << 5 | (unsigned)vd; }

static inline insn a64_fadd_4s(int vd, int vn, int vm)
{ return 0x4E20D400u | (unsigned)vm << 16 | (unsigned)vn << 5 | (unsigned)vd; }

static inline insn a64_faddp_4s(int vd, int vn, int vm)
{ return 0x6E20D400u | (unsigned)vm << 16 | (unsigned)vn << 5 | (unsigned)vd; }

/* FADDP sd, vn.2s: sum of the two low lanes. */
static inline insn a64_faddp_s(int vd, int vn)
{ return 0x7E30D800u | (unsigned)vn << 5 | (unsigned)vd; }

/* FCVTL vd.4s, vn.4h and FCVTL2 vd.4s, vn.8h: widen four halves to floats. */
static inline insn a64_fcvtl(int vd, int vn)
{ return 0x0E217800u | (unsigned)vn << 5 | (unsigned)vd; }

static inline insn a64_fcvtl2(int vd, int vn)
{ return 0x4E217800u | (unsigned)vn << 5 | (unsigned)vd; }

/* ---- scalar float -------------------------------------------------------- */

static inline insn a64_fcvt_s_h(int sd, int hn)
{ return 0x1EE24000u | (unsigned)hn << 5 | (unsigned)sd; }

static inline insn a64_fmul_s(int sd, int sn, int sm)
{ return 0x1E200800u | (unsigned)sm << 16 | (unsigned)sn << 5 | (unsigned)sd; }

static inline insn a64_fadd_s(int sd, int sn, int sm)
{ return 0x1E202800u | (unsigned)sm << 16 | (unsigned)sn << 5 | (unsigned)sd; }

#endif /* MARROW_JIT_ARM64_H */

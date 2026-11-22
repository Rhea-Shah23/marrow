/* The ARM64 encoder against the system assembler.
 *
 * Each case pairs the instruction's assembly text with the word our encoder
 * produces for it. The text is assembled by clang and the resulting machine
 * code is read back, so the check is word-for-word equality with the real
 * assembler: no hand-computed expectations to get wrong in the same way the
 * encoder might.
 *
 * Operands are chosen to exercise the corners of each field: the highest
 * register numbers, the largest immediates, both signs of a branch offset,
 * and indexes that set every bit of an element selector.
 */

#include "jit/arm64.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { const char *text; insn word; } testcase;

#define T(text, enc) { text, enc }

int main(void)
{
    const testcase cases[] = {
    T("add x0, x1, #4095",              a64_add_imm(0, 1, 4095)),
    T("add x30, x29, #1",               a64_add_imm(30, 29, 1)),
    T("sub x5, x6, #16",                a64_sub_imm(5, 6, 16)),
    T("cmp x9, #100",                   a64_cmp_imm(9, 100)),
    T("subs x2, x2, #1",                a64_subs_imm(2, 2, 1)),
    T("add x3, x4, x5",                 a64_add_reg(3, 4, 5)),
    T("add x3, x4, x5, lsl #3",         a64_add_lsl(3, 4, 5, 3)),
    T("sub x7, x8, x9",                 a64_sub_reg(7, 8, 9)),
    T("cmp x10, x11",                   a64_cmp_reg(10, 11)),
    T("mul x12, x13, x14",              a64_mul(12, 13, 14)),
    T("mov x15, x16",                   a64_mov(15, 16)),
    T("movz x0, #0xffff",               a64_movz(0, 0xFFFF, 0)),
    T("movz x1, #0x1234, lsl #16",      a64_movz(1, 0x1234, 1)),
    T("movk x1, #0xbeef, lsl #32",      a64_movk(1, 0xBEEF, 2)),
    T("movk x1, #0xdead, lsl #48",      a64_movk(1, 0xDEAD, 3)),
    T("ldr x0, [x1]",                   a64_ldr_x(0, 1, 0)),
    T("ldr x2, [x3, #32760]",           a64_ldr_x(2, 3, 32760)),
    T("str x4, [x5, #8]",               a64_str_x(4, 5, 8)),
    T("ldr w6, [x7, #16380]",           a64_ldr_w(6, 7, 16380)),
    T("prfm pldl1strm, [x0, #512]",     a64_prfm(1, 0, 512)),
    T("ret",                            a64_ret()),

    T("b .+8",                          a64_b(2)),
    T("b .-16",                         a64_b(-4)),
    T("b.ne .-8",                       a64_b_cond(A64_NE, -2)),
    T("b.lo .+4",                       a64_b_cond(A64_LO, 1)),
    T("b.lt .+400",                     a64_b_cond(A64_LT, 100)),
    T("cbz x3, .+12",                   a64_cbz(3, 3)),
    T("cbnz x4, .-12",                  a64_cbnz(4, -3)),

    T("ldr q0, [x1]",                   a64_ldr_q(0, 1, 0)),
    T("ldr q31, [x30, #65520]",         a64_ldr_q(31, 30, 65520)),
    T("ldr d3, [x4, #8]",               a64_ldr_d(3, 4, 8)),
    T("ldr s5, [x6, #4]",               a64_ldr_s(5, 6, 4)),
    T("ldr h7, [x8, #2]",               a64_ldr_h(7, 8, 2)),
    T("str q9, [x10, #16]",             a64_str_q(9, 10, 16)),
    T("str s11, [x12, #12]",            a64_str_s(11, 12, 12)),
    T("ldp q0, q1, [x2]",               a64_ldp_q(0, 1, 2, 0)),
    T("ldp q30, q31, [x3, #1008]",      a64_ldp_q(30, 31, 3, 1008)),
    T("ldp q4, q5, [x6, #-1024]",       a64_ldp_q(4, 5, 6, -1024)),

    T("and v0.16b, v1.16b, v2.16b",     a64_and_16b(0, 1, 2)),
    T("orr v3.16b, v4.16b, v5.16b",     a64_orr_16b(3, 4, 5)),
    T("eor v6.16b, v7.16b, v8.16b",     a64_eor_16b(6, 7, 8)),
    T("ushr v9.16b, v10.16b, #4",       a64_ushr_16b(9, 10, 4)),
    T("ushr v9.16b, v10.16b, #1",       a64_ushr_16b(9, 10, 1)),
    T("ushr v9.16b, v10.16b, #8",       a64_ushr_16b(9, 10, 8)),
    T("sub v11.16b, v12.16b, v13.16b",  a64_sub_16b(11, 12, 13)),
    T("add v14.4s, v15.4s, v16.4s",     a64_add_4s(14, 15, 16)),
    T("movi v17.16b, #8",               a64_movi_16b(17, 8)),
    T("movi v18.16b, #15",              a64_movi_16b(18, 15)),
    T("movi v18.16b, #255",             a64_movi_16b(18, 255)),
    T("sdot v0.4s, v1.16b, v2.16b",     a64_sdot(0, 1, 2)),
    T("sdot v29.4s, v30.16b, v31.16b",  a64_sdot(29, 30, 31)),

    T("sdot v0.4s, v1.16b, v2.4b[0]",   a64_sdot_elem(0, 1, 2, 0)),
    T("sdot v0.4s, v1.16b, v2.4b[3]",   a64_sdot_elem(0, 1, 2, 3)),
    T("sdot v29.4s, v30.16b, v31.4b[2]", a64_sdot_elem(29, 30, 31, 2)),
    T("sdot v3.4s, v4.16b, v16.4b[1]",  a64_sdot_elem(3, 4, 16, 1)),
    T("dup v5.4s, v6.s[0]",             a64_dup_elem(5, 6, 0)),
    T("dup v5.4s, v6.s[3]",             a64_dup_elem(5, 6, 3)),
    T("fmul v7.4s, v8.4s, v9.s[2]",     a64_fmul_elem(7, 8, 9, 2)),
    T("fmul v7.4s, v8.4s, v25.s[1]",    a64_fmul_elem(7, 8, 25, 1)),
    T("usdot v3.4s, v4.16b, v5.16b",    a64_usdot(3, 4, 5)),
    T("usdot v28.4s, v29.16b, v30.16b", a64_usdot(28, 29, 30)),
    T("nop",                            a64_nop()),
    T("stp d8, d9, [sp, #-64]!",        a64_stp_d_pre_sp(8, 9, -64)),
    T("stp d14, d15, [sp, #-16]!",      a64_stp_d_pre_sp(14, 15, -16)),
    T("stp d10, d11, [sp, #16]",        a64_stp_d_sp(10, 11, 16)),
    T("ldp d14, d15, [sp, #48]",        a64_ldp_d_sp(14, 15, 48)),
    T("ldp d8, d9, [sp], #64",          a64_ldp_d_post_sp(8, 9, 64)),
    T("ldp d14, d15, [sp], #16",        a64_ldp_d_post_sp(14, 15, 16)),
    T("scvtf v0.4s, v1.4s",             a64_scvtf_4s(0, 1)),
    T("fmla v2.4s, v3.4s, v4.4s",       a64_fmla_4s(2, 3, 4)),
    T("fmla v5.4s, v6.4s, v7.s[0]",     a64_fmla_elem(5, 6, 7, 0)),
    T("fmla v5.4s, v6.4s, v7.s[1]",     a64_fmla_elem(5, 6, 7, 1)),
    T("fmla v5.4s, v6.4s, v7.s[2]",     a64_fmla_elem(5, 6, 7, 2)),
    T("fmla v5.4s, v6.4s, v7.s[3]",     a64_fmla_elem(5, 6, 7, 3)),
    T("fmla v5.4s, v6.4s, v31.s[3]",    a64_fmla_elem(5, 6, 31, 3)),
    T("fmla v5.4s, v6.4s, v16.s[2]",    a64_fmla_elem(5, 6, 16, 2)),
    T("fmul v8.4s, v9.4s, v10.4s",      a64_fmul_4s(8, 9, 10)),
    T("fadd v11.4s, v12.4s, v13.4s",    a64_fadd_4s(11, 12, 13)),
    T("faddp v14.4s, v15.4s, v16.4s",   a64_faddp_4s(14, 15, 16)),
    T("faddp s17, v18.2s",              a64_faddp_s(17, 18)),
    T("fcvtl v19.4s, v20.4h",           a64_fcvtl(19, 20)),
    T("fcvtl2 v21.4s, v22.8h",          a64_fcvtl2(21, 22)),

    T("fcvt s0, h1",                    a64_fcvt_s_h(0, 1)),
    T("fmul s2, s3, s4",                a64_fmul_s(2, 3, 4)),
    T("fadd s5, s6, s7",                a64_fadd_s(5, 6, 7)),
  };    const size_t n = sizeof cases / sizeof *cases;
    char dir[] = "/tmp/marrow-asm-XXXXXX";
    char path[128], cmd[512], line[512];
    uint32_t *got = calloc(n + 8, sizeof *got);
    size_t count = 0;
    int failures = 0;
    FILE *fp;

    if (!mkdtemp(dir)) {
        perror("mkdtemp");
        return 2;
    }

    snprintf(path, sizeof path, "%s/t.s", dir);
    fp = fopen(path, "w");
    fprintf(fp, ".text\n");
    for (size_t i = 0; i < n; i++)
        fprintf(fp, "%s\n", cases[i].text);
    fclose(fp);

    snprintf(cmd, sizeof cmd,
             "cd %s && clang -c -arch arm64 -march=armv8.6-a+dotprod+fp16+i8mm "
             "t.s -o t.o 2>&1 && otool -t t.o > words.txt", dir);
    if (system(cmd) != 0) {
        fprintf(stderr, "assembler failed; see %s\n", dir);
        return 2;
    }

    snprintf(path, sizeof path, "%s/words.txt", dir);
    fp = fopen(path, "r");
    /* otool prints "<addr> <w> <w> <w> <w>" with each word as it reads in
     * memory, i.e. already as a 32-bit little-endian value. */
    while (fgets(line, sizeof line, fp)) {
        /* Header lines have no address; data lines start with 16 hex digits
         * and a space. */
        char *p = strlen(line) > 17 && line[16] == ' '
                  && strspn(line, "0123456789abcdef") == 16 ? line + 16 : NULL;

        while (p && count < n + 8) {
            char *end;
            unsigned long w = strtoul(p + 1, &end, 16);

            if (end == p + 1)
                break;
            got[count++] = (uint32_t)w;
            p = end;
        }
    }
    fclose(fp);

    if (count != n) {
        fprintf(stderr, "assembled %zu words for %zu cases\n", count, n);
        return 2;
    }
    for (size_t i = 0; i < n; i++) {
        if (got[i] != cases[i].word) {
            printf("\n  %-34s encoder %08x  assembler %08x",
                   cases[i].text, cases[i].word, got[i]);
            failures++;
        }
    }

    snprintf(cmd, sizeof cmd, "rm -rf %s", dir);
    if (system(cmd) != 0)
        fprintf(stderr, "could not remove %s\n", dir);
    free(got);
    if (!failures)
        printf("%zu encodings match the assembler  ", n);
    return failures != 0;
}

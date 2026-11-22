/* The code buffer: can we write a function, run it, and get the right answer.
 *
 * Three functions, increasing in what they need from the machinery. The first
 * is straight-line. The second has a loop, so a branch has to land where it
 * was patched to. The third is written twice into the same buffer, which is
 * what an autotuner does hundreds of times, and checks that the second
 * version replaces the first rather than the stale one running out of the
 * instruction cache. */

#include "jit/emit.h"

#include <stdio.h>

static int failures;

static void expect(const char *what, long got, long want)
{
    if (got != want) {
        printf("\n  %s: got %ld, want %ld", what, got, want);
        failures++;
    }
}

int main(void)
{
    cbuf c;
    fn_ll f;

    if (cbuf_create(&c, 1024) != 0)
        return 2;

    /* long add(long a, long b) { return a + b; } */
    cbuf_begin(&c);
    cbuf_reset(&c);
    emit(&c, a64_add_reg(0, 0, 1));
    emit(&c, a64_ret());
    cbuf_end(&c);
    f = (fn_ll)cbuf_entry(&c);
    expect("add", f(40, 2), 42);
    expect("add negative", f(-5, 3), -2);

    /* long sum_to(long n, long unused) { long s = 0; while (n) s += n--; } */
    cbuf_begin(&c);
    cbuf_reset(&c);
    emit(&c, a64_movz(2, 0, 0));                    /* s = 0 */
    {
        size_t skip = emit(&c, a64_cbz(0, 0));      /* if n == 0 goto done */
        size_t top = emit(&c, a64_add_reg(2, 2, 0));/* s += n */
        emit(&c, a64_sub_imm(0, 0, 1));             /* n -= 1 */
        emit(&c, a64_cbnz(0, 0));
        cbuf_patch(&c, c.n - 1, top);
        cbuf_patch(&c, skip, c.n);
    }
    emit(&c, a64_mov(0, 2));
    emit(&c, a64_ret());
    cbuf_end(&c);
    f = (fn_ll)cbuf_entry(&c);
    expect("loop", f(100, 0), 5050);
    expect("loop zero", f(0, 0), 0);

    for (long k = 1; k <= 3; k++) {
        cbuf_begin(&c);
        cbuf_reset(&c);
        emit(&c, a64_movz(0, (unsigned)(k * 111), 0));
        emit(&c, a64_ret());
        cbuf_end(&c);
        expect("rewrite", ((fn_ll)cbuf_entry(&c))(0, 0), k * 111);
    }

    cbuf_destroy(&c);
    if (!failures)
        printf("generated code runs  ");
    return failures != 0;
}

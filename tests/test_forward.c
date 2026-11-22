/* The whole quantized forward pass, threaded NEON against the scalar oracle.
 *
 * test_quant checks each kernel on synthetic blocks. This checks that they
 * are wired together correctly on a real model: same activations quantized
 * the same way, same rows handled by each thread, nothing dropped at a seam
 * between threads. Skipped if the model files have not been fetched.
 *
 * The tolerance is loose on purpose, and the reason is worth knowing. The two
 * paths agree to float rounding on every individual matvec (test_quant), but
 * activations are rounded to int8 between layers, and a rounding that lands
 * on the other side of a tie moves one value by a whole step. The first token
 * is the attention sink and carries enormous activations; a flip there is
 * visible in every later position. Measured against the fp16 model, the
 * oracle and the NEON path are equally far off (cosine ~0.9997 each), so the
 * disagreement between them is quantization noise, not a kernel error. The
 * check is therefore that they stay in the same neighbourhood and agree on
 * the top token.
 */

#include "forward.h"
#include "gguf.h"
#include "model.h"
#include "sample.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t prompt[] = { 128000, 791, 6864, 315, 9822, 374 };

static int check(const char *path)
{
    gguf_file f;
    model m;
    state a, b;
    float *want;
    double dot = 0, na = 0, nb = 0, worst = 0;
    int rc = 0;
    const float *la = NULL, *lb = NULL;

    if (gguf_open(&f, path) != 0)
        return 0;               /* not fetched: nothing to test */
    if (model_load(&m, &f) != 0 || state_init(&a, &m, 8) != 0
        || state_init(&b, &m, 8) != 0) {
        gguf_close(&f);
        return 1;
    }
    a.ref_kernels = 1;

    for (size_t i = 0; i < sizeof prompt / sizeof *prompt; i++) {
        la = forward(&a, prompt[i], (uint32_t)i);
        lb = forward(&b, prompt[i], (uint32_t)i);
    }
    want = malloc(m.vocab * sizeof *want);
    memcpy(want, la, m.vocab * sizeof *want);

    for (uint32_t i = 0; i < m.vocab; i++) {
        double d = fabs((double)lb[i] - want[i]);

        dot += (double)lb[i] * want[i];
        na += (double)lb[i] * lb[i];
        nb += (double)want[i] * want[i];
        if (d > worst)
            worst = d;
    }
    if (getenv("VERBOSE"))
        printf("%s: cosine %.8f worst %.3g\n", path, dot / sqrt(na * nb), worst);
    if (dot / sqrt(na * nb) < 0.998
        || sample_greedy(want, m.vocab) != sample_greedy(lb, m.vocab)) {
        printf("\n  %s: cosine %.8f, worst abs diff %.3g", path,
               dot / sqrt(na * nb), worst);
        rc = 1;
    }
    free(want);
    state_free(&a);
    state_free(&b);
    model_free(&m);
    gguf_close(&f);
    return rc;
}

int main(void)
{
    int rc = 0;

    rc |= check("models/Llama-3.2-1B-Instruct-Q8_0.gguf");
    rc |= check("models/Llama-3.2-1B-Instruct-Q4_0.gguf");
    return rc;
}

/* Online-softmax attention against the two-pass definition.
 *
 * Key counts straddle the tile size, and one case makes a later tile hold the
 * largest score by a wide margin, which is the situation that forces the
 * running sum to be rescaled and is where an online softmax goes wrong if it
 * is going to.
 */

#include "attention.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng = 0x6A09E667F3BCC908ull;

static float frand(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (float)(uint32_t)(rng >> 32) / 4294967296.0f * 2.0f - 1.0f;
}

int main(void)
{
    static const uint32_t counts[] = { 1, 2, 63, 64, 65, 130, 1000 };
    const uint32_t hd = 64, kv_dim = 512;     /* 8 kv heads; use head 3 */
    int failures = 0;

    for (int boost = 0; boost < 2; boost++)
        for (size_t c = 0; c < sizeof counts / sizeof *counts; c++) {
            uint32_t n = counts[c];
            float *k = malloc((size_t)n * kv_dim * sizeof *k);
            float *v = malloc((size_t)n * kv_dim * sizeof *v);
            float *sc = malloc(n * sizeof *sc);
            float q[64], got[64], want[64];
            double worst = 0;

            for (size_t i = 0; i < (size_t)n * kv_dim; i++) {
                k[i] = frand();
                v[i] = frand();
            }
            for (uint32_t i = 0; i < hd; i++)
                q[i] = frand();
            if (boost && n > 70)        /* a huge score, late */
                for (uint32_t i = 0; i < hd; i++)
                    k[(size_t)(n - 5) * kv_dim + 3 * hd + i] = 20.0f * q[i];

            attention_head(got, q, k + 3 * hd, v + 3 * hd, kv_dim, hd, n, 0.125f);
            ref_attention_head(want, sc, q, k + 3 * hd, v + 3 * hd, kv_dim, hd, n, 0.125f);
            for (uint32_t i = 0; i < hd; i++)
                if (fabs(got[i] - want[i]) > worst)
                    worst = fabs(got[i] - want[i]);
            if (worst > 1e-5) {
                printf("\n  %u keys%s: worst %.3g", n, boost ? ", late maximum" : "", worst);
                failures++;
            }
            free(k); free(v); free(sc);
        }
    if (!failures)
        printf("14 cases match the two-pass definition  ");
    return failures != 0;
}

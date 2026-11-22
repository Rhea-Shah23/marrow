#ifndef MARROW_JIT_TUNE_H
#define MARROW_JIT_TUNE_H

#include "jit/jit.h"
#include "thread.h"

#include <stdio.h>

/* The autotuner: enumerate schedules, generate each, time each on real
 * weights, keep the best.
 *
 * There is no cost model. A candidate takes microseconds to generate and a
 * few milliseconds to time, so measuring is cheaper than predicting and does
 * not inherit the predictor's mistakes. Every measurement can be written out
 * as it is made; the table of all of them is the landscape the search ran
 * over, which is the interesting artifact -- it is not smooth, and its
 * optimum is not where intuition puts it. */

typedef struct {
    ksched sched;
    double gb_per_s;        /* weight bytes streamed / best sweep time */
    double ms;              /* best sweep time */
} tune_result;

typedef struct {
    const qmat *mats;       /* real matrices of the shape being tuned */
    uint32_t n_mats;
    qact *x;                /* a quantized activation of the right width */
    float *out;             /* at least max rows floats */
} tune_data;

/* Fills sched[] with every legal schedule for the algorithm and returns the
 * count. cap is the size of the array. */
size_t tune_enumerate(const kalgo *a, ksched *sched, size_t cap);

/* Times one schedule. Returns 0 on success. */
int tune_measure(jit_ctx *j, pool *p, int dynamic, const kalgo *a,
                 const ksched *s, const tune_data *d, tune_result *out);

/* Measures up to max_eval schedules (a fixed pseudo-random subset when that
 * is fewer than all of them) and returns the best in *best. Each measurement
 * is also written as a CSV row to log when log is not NULL. Returns the
 * number measured. */
size_t tune_search(jit_ctx *j, pool *p, int dynamic, const kalgo *a,
                   const tune_data *d, size_t max_eval, tune_result *best,
                   FILE *log);

/* On-disk cache of tuned schedules, keyed by chip, thread count, format and
 * block count. Returns 0 on a hit. */
int  tune_cache_get(const kalgo *a, uint32_t threads, ksched *out);
void tune_cache_put(const kalgo *a, uint32_t threads, const ksched *s, double gbps);

#endif /* MARROW_JIT_TUNE_H */

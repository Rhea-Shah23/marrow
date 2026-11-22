#ifndef MARROW_AUTOTUNE_H
#define MARROW_AUTOTUNE_H

#include "model.h"
#include "thread.h"

/* Picks the schedule for each generated kernel the model uses.
 *
 * For every distinct (weight format, reduction length) among the model's
 * matrices: if the schedule cache has a tuned entry for this chip and thread
 * count, use it; otherwise search, time candidates on the model's own
 * weights, and cache the winner. After the first run of a given model shape
 * on a given machine this costs one file read.
 *
 *   MARROW_TUNE=0         never search; cache hits are still used
 *   MARROW_TUNE_BUDGET=N  schedules measured per shape on a miss (default 96)
 *   MARROW_TUNE_LOG=path  append every measurement as CSV
 */
void model_autotune(model *m, pool *p, int dynamic, int verbose);

#endif /* MARROW_AUTOTUNE_H */

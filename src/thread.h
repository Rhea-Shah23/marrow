#ifndef MARROW_THREAD_H
#define MARROW_THREAD_H

#include <stdint.h>

/* A fixed pool of worker threads and a fork-join primitive.
 *
 * Decode issues over a hundred short parallel regions per token, each a few
 * hundred microseconds. A kernel-assisted barrier costs tens of microseconds
 * per wake-up, which would be a visible slice of every region, so waiting
 * threads spin on an atomic generation counter first and only fall back to a
 * condition variable after a long idle stretch.
 *
 * macOS has no thread affinity. The one lever is quality of service: a
 * user-interactive thread is steered to performance cores, a background one
 * to efficiency cores. So a "thread count" here really is a core-class
 * choice, and QOS_* names which class the workers ask for. */

typedef enum {
    POOL_QOS_PERFORMANCE,   /* QOS_CLASS_USER_INTERACTIVE */
    POOL_QOS_EFFICIENCY,    /* QOS_CLASS_BACKGROUND */
    POOL_QOS_DEFAULT,       /* leave the scheduler alone */
} pool_qos;

typedef struct pool pool;

typedef void (*pool_fn)(void *ctx, uint32_t begin, uint32_t end);

/* n_threads counts the caller, which works as thread 0. */
pool *pool_create(uint32_t n_threads, pool_qos qos);
void  pool_destroy(pool *p);
uint32_t pool_threads(const pool *p);

/* Runs fn over [0, n) split into contiguous ranges, each a multiple of
 * `align` (except the last), and returns when all of it is done.
 *
 * Static scheduling gives each thread one slab. Dynamic scheduling hands out
 * grain-sized pieces from a shared counter, which absorbs the difference
 * between fast and slow cores at the price of more, smaller streams. */
void pool_for(pool *p, uint32_t n, uint32_t align, int dynamic,
              pool_fn fn, void *ctx);

/* Builds a pool from the environment, so every tool in the project can be
 * swept without each growing its own flags:
 *
 *   MARROW_THREADS  worker count, default the number of performance cores
 *   MARROW_QOS      perf (default), eff or default
 *   MARROW_SCHED    dynamic (default) or static
 */
pool *pool_from_env(int *dynamic);

#endif /* MARROW_THREAD_H */

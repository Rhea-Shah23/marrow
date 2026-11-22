#include "thread.h"

#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#define SPIN_BEFORE_SLEEP 200000

struct pool {
    uint32_t n;
    pool_qos qos;
    pthread_t *threads;

    /* The job in flight. Written by the caller before the generation is
     * bumped, read by workers after they observe the new generation. */
    pool_fn fn;
    void *ctx;
    uint32_t total, align, grain, per;
    int dynamic;
    atomic_uint next;           /* dynamic scheduling cursor */

    atomic_uint generation;
    atomic_uint pending;        /* workers still inside the current job */
    atomic_int quit;

    pthread_mutex_t mu;
    pthread_cond_t wake;
    atomic_int sleepers;
};

typedef struct { pool *p; uint32_t id; } worker_arg;

static void set_qos(pool_qos q)
{
    if (q == POOL_QOS_PERFORMANCE)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    else if (q == POOL_QOS_EFFICIENCY)
        pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
}

static void run_share(pool *p, uint32_t id)
{
    if (p->dynamic) {
        for (;;) {
            uint32_t b = atomic_fetch_add_explicit(&p->next, p->grain,
                                                   memory_order_relaxed);

            if (b >= p->total)
                break;
            p->fn(p->ctx, b, b + p->grain < p->total ? b + p->grain : p->total);
        }
    } else {
        uint32_t b = id * p->per, e = b + p->per;

        if (b >= p->total)
            return;
        if (e > p->total || id == p->n - 1)
            e = p->total;
        p->fn(p->ctx, b, e);
    }
}

static void *worker(void *arg)
{
    worker_arg *wa = arg;
    pool *p = wa->p;
    uint32_t id = wa->id, seen = 0;

    free(wa);
    set_qos(p->qos);

    for (;;) {
        uint32_t spins = 0, g;

        while ((g = atomic_load_explicit(&p->generation, memory_order_acquire)) == seen) {
            if (atomic_load_explicit(&p->quit, memory_order_relaxed))
                return NULL;
            if (++spins > SPIN_BEFORE_SLEEP) {
                pthread_mutex_lock(&p->mu);
                atomic_fetch_add(&p->sleepers, 1);
                while (atomic_load(&p->generation) == seen && !atomic_load(&p->quit))
                    pthread_cond_wait(&p->wake, &p->mu);
                atomic_fetch_sub(&p->sleepers, 1);
                pthread_mutex_unlock(&p->mu);
                spins = 0;
            }
        }
        seen = g;
        /* Code may have been regenerated since this thread last ran. The
         * writer invalidated the instruction cache, but a core that already
         * fetched or speculated down the old instructions only discards them
         * at a context synchronization event, and an atomic load is not one.
         * Without this ISB a worker can execute the previous kernel's
         * instructions from the same address. */
        __asm__ volatile("isb" ::: "memory");
        run_share(p, id);
        atomic_fetch_sub_explicit(&p->pending, 1, memory_order_release);
    }
}

pool *pool_create(uint32_t n, pool_qos qos)
{
    pool *p = calloc(1, sizeof *p);

    if (!p)
        return NULL;
    p->n = n ? n : 1;
    p->qos = qos;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->wake, NULL);
    p->threads = calloc(p->n, sizeof *p->threads);
    if (!p->threads) {
        free(p);
        return NULL;
    }
    /* The caller is thread 0 and takes the same class as its workers, so
     * that a one-thread efficiency run really runs on an efficiency core. */
    set_qos(qos);
    for (uint32_t i = 1; i < p->n; i++) {
        worker_arg *wa = malloc(sizeof *wa);

        wa->p = p;
        wa->id = i;
        if (pthread_create(&p->threads[i], NULL, worker, wa) != 0) {
            p->n = i;
            break;
        }
    }
    return p;
}

void pool_destroy(pool *p)
{
    if (!p)
        return;
    atomic_store(&p->quit, 1);
    pthread_mutex_lock(&p->mu);
    pthread_cond_broadcast(&p->wake);
    pthread_mutex_unlock(&p->mu);
    for (uint32_t i = 1; i < p->n; i++)
        pthread_join(p->threads[i], NULL);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->wake);
    free(p->threads);
    free(p);
}

uint32_t pool_threads(const pool *p)
{
    return p ? p->n : 1;
}

void pool_for(pool *p, uint32_t n, uint32_t align, int dynamic,
              pool_fn fn, void *ctx)
{
    uint32_t per;

    if (!align)
        align = 1;
    if (!p || p->n == 1) {
        fn(ctx, 0, n);
        return;
    }

    per = (n + p->n - 1) / p->n;
    per = (per + align - 1) / align * align;

    p->fn = fn;
    p->ctx = ctx;
    p->total = n;
    p->align = align;
    p->per = per;
    p->dynamic = dynamic;
    /* Eight pieces per thread is enough to even out a fast core finishing
     * early without turning one stream into hundreds of tiny ones. */
    p->grain = (n / (p->n * 8) + align - 1) / align * align;
    if (p->grain < align)
        p->grain = align;
    atomic_store_explicit(&p->next, 0, memory_order_relaxed);
    atomic_store_explicit(&p->pending, p->n - 1, memory_order_relaxed);
    atomic_fetch_add(&p->generation, 1);

    if (atomic_load(&p->sleepers) > 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->wake);
        pthread_mutex_unlock(&p->mu);
    }

    run_share(p, 0);
    while (atomic_load_explicit(&p->pending, memory_order_acquire) != 0)
        ;
}

/* Default worker count: every physical core but two.
 *
 * Measured on an M4 (4 performance + 6 efficiency cores), decode bandwidth
 * climbs through eight threads, which spill onto efficiency cores even at the
 * performance QoS class, and falls off a cliff at ten: with every core
 * running a spinning worker, the OS has nowhere to put anything else and the
 * barriers start waiting on descheduled threads. Two cores of headroom is the
 * rule that fits that curve. Never fewer than the performance cores. */
static uint32_t default_threads(void)
{
    int all = 0, perf = 0;
    size_t len = sizeof all;

    if (sysctlbyname("hw.physicalcpu", &all, &len, NULL, 0) != 0 || all < 1)
        all = 4;
    len = sizeof perf;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &len, NULL, 0) != 0 || perf < 1)
        perf = 4;
    return (uint32_t)(all - 2 > perf ? all - 2 : perf);
}

pool *pool_from_env(int *dynamic)
{
    const char *t = getenv("MARROW_THREADS"), *q = getenv("MARROW_QOS");
    const char *s = getenv("MARROW_SCHED");
    uint32_t n = t ? (uint32_t)strtoul(t, NULL, 10) : default_threads();
    pool_qos qos = POOL_QOS_PERFORMANCE;

    if (q && strcmp(q, "eff") == 0)
        qos = POOL_QOS_EFFICIENCY;
    else if (q && strcmp(q, "default") == 0)
        qos = POOL_QOS_DEFAULT;
    *dynamic = !(s && strcmp(s, "static") == 0);
    return pool_create(n, qos);
}

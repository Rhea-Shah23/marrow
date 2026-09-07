/* Measures how fast this machine can read memory.
 *
 * Decode is bandwidth-bound: producing one token means reading every weight in
 * the model out of DRAM and doing two operations with each. So the ceiling is
 * bandwidth divided by model size, and the number this prints is the
 * denominator of every performance claim marrow makes.
 *
 * Read-only, deliberately. The usual STREAM benchmark measures a triad
 * (a[i] = b[i] + q*c[i]), which mixes writes in and answers a different
 * question -- writes cost read-for-ownership traffic and change the number.
 * Decode only reads weights.
 *
 * Apple quotes bandwidth for the whole SoC, shared with the GPU and Neural
 * Engine. The CPU cluster alone reaches meaningfully less, and that gap is
 * exactly what this exists to measure.
 */

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include <arm_neon.h>
#include <pthread/qos.h>

#define DEFAULT_MB    2048      /* far beyond the 16 MB L2 */
#define DEFAULT_REPS  7
#define DEFAULT_WARM  3

static double now_sec(void)
{
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

static uint32_t sysctl_u32(const char *name)
{
    uint32_t v = 0;
    size_t n = sizeof v;

    if (sysctlbyname(name, &v, &n, NULL, 0) != 0)
        return 0;
    return v;
}

/* macOS does not implement pthread_barrier_t -- it is an optional part of
 * POSIX that Apple left out. This is the piece we need: every thread blocks
 * until all of them have arrived, so thread creation stays outside the timed
 * window. */
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t  cv;
    unsigned        need;
    unsigned        arrived;
} barrier;

static void barrier_init(barrier *b, unsigned need)
{
    pthread_mutex_init(&b->lock, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->need = need;
    b->arrived = 0;
}

static void barrier_wait(barrier *b)
{
    pthread_mutex_lock(&b->lock);
    if (++b->arrived == b->need) {
        pthread_cond_broadcast(&b->cv);
    } else {
        /* Looped against spurious wakeups, which pthread_cond_wait allows. */
        while (b->arrived < b->need)
            pthread_cond_wait(&b->cv, &b->lock);
    }
    pthread_mutex_unlock(&b->lock);
}

static void barrier_destroy(barrier *b)
{
    pthread_mutex_destroy(&b->lock);
    pthread_cond_destroy(&b->cv);
}

typedef struct {
    const uint8_t  *base;
    size_t          bytes;
    int             qos;
    barrier        *start;
    uint64_t        sink;

    /* Each thread times its own span. The main thread cannot do this: it
     * would have to wake from the barrier's condition variable before reading
     * the clock, and the last worker to arrive is already reading by then.
     * That charges the elapsed window less time than the work actually took
     * and reports bandwidth above what the hardware can deliver. */
    double          t0, t1;
} slab;

/* Reads a contiguous span and returns something derived from every byte.
 *
 * Eight independent accumulators, because a single chain would serialise on
 * add latency and measure the ALU rather than the memory system. The adds are
 * far cheaper than the loads they consume, so what this measures is how fast
 * lines arrive.
 *
 * The result is returned rather than discarded so the compiler cannot delete
 * the loop. Volatile would also work and would be worse: it would force a
 * separate load per access and defeat the vectorisation we want. */
static uint64_t read_span(const uint8_t *p, size_t n)
{
    uint64x2_t a0 = vdupq_n_u64(0), a1 = vdupq_n_u64(0);
    uint64x2_t a2 = vdupq_n_u64(0), a3 = vdupq_n_u64(0);
    uint64x2_t a4 = vdupq_n_u64(0), a5 = vdupq_n_u64(0);
    uint64x2_t a6 = vdupq_n_u64(0), a7 = vdupq_n_u64(0);
    size_t i = 0;

    for (; i + 128 <= n; i += 128) {
        a0 = vaddq_u64(a0, vld1q_u64((const uint64_t *)(p + i)));
        a1 = vaddq_u64(a1, vld1q_u64((const uint64_t *)(p + i + 16)));
        a2 = vaddq_u64(a2, vld1q_u64((const uint64_t *)(p + i + 32)));
        a3 = vaddq_u64(a3, vld1q_u64((const uint64_t *)(p + i + 48)));
        a4 = vaddq_u64(a4, vld1q_u64((const uint64_t *)(p + i + 64)));
        a5 = vaddq_u64(a5, vld1q_u64((const uint64_t *)(p + i + 80)));
        a6 = vaddq_u64(a6, vld1q_u64((const uint64_t *)(p + i + 96)));
        a7 = vaddq_u64(a7, vld1q_u64((const uint64_t *)(p + i + 112)));
    }

    a0 = vaddq_u64(vaddq_u64(a0, a1), vaddq_u64(a2, a3));
    a4 = vaddq_u64(vaddq_u64(a4, a5), vaddq_u64(a6, a7));
    a0 = vaddq_u64(a0, a4);

    uint64_t sum = vgetq_lane_u64(a0, 0) + vgetq_lane_u64(a0, 1);
    for (; i < n; i++)
        sum += p[i];
    return sum;
}

static void *worker(void *arg)
{
    slab *s = arg;

    /* macOS has no thread affinity API. Quality of service is the only lever:
     * user-interactive lands on performance cores, background on efficiency
     * cores. So a thread sweep here is really a core-type sweep. */
    pthread_set_qos_class_self_np((qos_class_t)s->qos, 0);

    barrier_wait(s->start);
    s->t0 = now_sec();
    s->sink = read_span(s->base, s->bytes);
    s->t1 = now_sec();
    return NULL;
}

/* One timed pass with n threads over the whole buffer. Returns GB/s. */
static double one_pass(const uint8_t *buf, size_t bytes, int n, int qos)
{
    pthread_t th[64];
    slab slabs[64];
    barrier start;
    size_t per = bytes / (size_t)n;
    double first = 0, last = 0;
    uint64_t sink = 0;

    barrier_init(&start, (unsigned)n + 1);

    for (int i = 0; i < n; i++) {
        slabs[i] = (slab){
            .base  = buf + (size_t)i * per,
            .bytes = (i == n - 1) ? bytes - (size_t)i * per : per,
            .qos   = qos,
            .start = &start,
        };
        pthread_create(&th[i], NULL, worker, &slabs[i]);
    }

    /* Threads block here until all of them exist, so thread creation is not
     * inside the timed window. */
    barrier_wait(&start);
    for (int i = 0; i < n; i++)
        pthread_join(th[i], NULL);

    /* The window runs from the first thread starting to the last finishing.
     * Any thread that starts late or is descheduled therefore lengthens the
     * window rather than shortening it, which is the direction an honest
     * measurement should err in. */
    first = slabs[0].t0;
    last  = slabs[0].t1;
    for (int i = 0; i < n; i++) {
        if (slabs[i].t0 < first) first = slabs[i].t0;
        if (slabs[i].t1 > last)  last  = slabs[i].t1;
        sink ^= slabs[i].sink;
    }

    barrier_destroy(&start);

    /* Keep the sink observable so nothing above can be optimised away. */
    if (sink == 0x123456789abcdefull)
        fprintf(stderr, "");

    return (double)bytes / (last - first) / 1e9;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;

    return x < y ? -1 : x > y ? 1 : 0;
}

int main(int argc, char **argv)
{
    size_t mb = DEFAULT_MB, reps = DEFAULT_REPS, warm = DEFAULT_WARM;
    int csv = 0, max_threads;
    uint32_t p_cores, e_cores;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--csv") == 0)
            csv = 1;
        else if (strcmp(argv[i], "--mb") == 0 && i + 1 < argc)
            mb = (size_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc)
            reps = (size_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--warm") == 0 && i + 1 < argc)
            warm = (size_t)strtoul(argv[++i], NULL, 10);
        else {
            fprintf(stderr,
                    "usage: stream [--mb N] [--reps N] [--warm N] [--csv]\n");
            return 2;
        }
    }

    p_cores = sysctl_u32("hw.perflevel0.physicalcpu");
    e_cores = sysctl_u32("hw.perflevel1.physicalcpu");
    max_threads = (int)(p_cores + e_cores);
    if (max_threads <= 0 || max_threads > 64)
        max_threads = 8;

    size_t bytes = mb << 20;
    uint8_t *buf = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANON, -1, 0);
    if (buf == MAP_FAILED) {
        perror("mmap");
        return 1;
    }

    /* Touch every page before timing. Otherwise the first pass measures page
     * faults and zero-fill rather than memory bandwidth. */
    memset(buf, 1, bytes);

    if (reps > 64)
        reps = 64;

    if (!csv) {
        printf("buffer      %zu MB\n", mb);
        printf("cores       %u performance, %u efficiency\n", p_cores, e_cores);
        printf("reps        %zu timed, %zu discarded warm-up each\n\n", reps, warm);
        printf("%-8s %-18s %9s %9s %9s\n",
               "threads", "qos", "min", "median", "max");
    } else {
        printf("threads,qos,min_gb_per_s,median_gb_per_s,max_gb_per_s\n");
    }

    for (int pass = 0; pass < 2; pass++) {
        /* Pass 0 pins to performance cores. Pass 1 uses background quality of
         * service, which lands on efficiency cores -- worth measuring because
         * they can issue loads and therefore consume bandwidth, and it is not
         * obvious whether adding them helps or hurts. */
        int qos = pass == 0 ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_BACKGROUND;
        const char *label = pass == 0 ? "user-interactive" : "background";

        for (int n = 1; n <= max_threads; n++) {
            double r[64];

            /* Discarded warm-up. Apple Silicon ramps core frequency under
             * sustained load, so a cold first pass reads roughly half the
             * bandwidth a warm one does. Measuring without this makes the
             * sweep order visible in the results: whichever configuration
             * runs later looks faster, and efficiency cores appear to beat
             * performance cores. */
            for (size_t k = 0; k < warm; k++)
                one_pass(buf, bytes, n, qos);

            for (size_t k = 0; k < reps; k++)
                r[k] = one_pass(buf, bytes, n, qos);
            qsort(r, reps, sizeof r[0], cmp_double);

            /* Median is the honest headline and the spread is what says
             * whether the machine was quiet enough to believe it. */
            if (csv)
                printf("%d,%s,%.2f,%.2f,%.2f\n",
                       n, label, r[0], r[reps / 2], r[reps - 1]);
            else
                printf("%-8d %-18s %9.2f %9.2f %9.2f\n",
                       n, label, r[0], r[reps / 2], r[reps - 1]);
            fflush(stdout);
        }
    }

    munmap(buf, bytes);
    return 0;
}

/*
 * v100-idle-governor: Lightweight NVML warm-VRAM idle SM-clock governor.
 *
 * When all GPUs have 0% GPU and memory utilization for V100_IDLE_SEC seconds,
 * locks SM clocks to V100_IDLE_MHZ (default 135 MHz) via NVML, saving ~60 W
 * across 4x V100-SXM2 while keeping VRAM (weights + KV cache) 100% warm
 * and HBM2 clocks (e.g. 1053 MHz) untouched.
 *
 * Wakes all GPUs in parallel (pthreads) on the first sign of activity:
 *   - Any GPU utilization > 0% or memory utilization > 0% (polled every 30 ms), OR
 *   - Any GPU instantaneous power rising > V100_WAKE_DELTA_MW above its EMA idle
 *     floor (polled every 5th sleep tick = 150 ms to keep PMU/CPU overhead low).
 *
 * Always unlocks all GPUs on SIGINT/SIGTERM/exit.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MAX_GPUS 16

typedef int nvmlReturn_t;
typedef void *nvmlDevice_t;
typedef struct {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;

typedef nvmlReturn_t (*fn_init_t)(void);
typedef nvmlReturn_t (*fn_shutdown_t)(void);
typedef nvmlReturn_t (*fn_get_count_t)(unsigned int *);
typedef nvmlReturn_t (*fn_get_handle_t)(unsigned int, nvmlDevice_t *);
typedef nvmlReturn_t (*fn_get_util_t)(nvmlDevice_t, nvmlUtilization_t *);
typedef nvmlReturn_t (*fn_get_power_t)(nvmlDevice_t, unsigned int *);
typedef nvmlReturn_t (*fn_set_lgc_t)(nvmlDevice_t, unsigned int, unsigned int);
typedef nvmlReturn_t (*fn_reset_lgc_t)(nvmlDevice_t);
typedef const char *(*fn_err_str_t)(nvmlReturn_t);

static fn_init_t nvml_init;
static fn_shutdown_t nvml_shutdown;
static fn_get_count_t nvml_get_count;
static fn_get_handle_t nvml_get_handle;
static fn_get_util_t nvml_get_util;
static fn_get_power_t nvml_get_power;
static fn_set_lgc_t nvml_set_lgc;
static fn_reset_lgc_t nvml_reset_lgc;
static fn_err_str_t nvml_err_str;

static volatile sig_atomic_t g_stop = 0;

static void handle_sig(int sig) {
    (void)sig;
    g_stop = 1;
}

static double now_monotonic_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void sleep_ms(long ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR && !g_stop) {}
}

typedef enum { OP_NONE = 0, OP_LOCK = 1, OP_UNLOCK = 2, OP_EXIT = 3 } op_t;

typedef struct {
    unsigned int n_gpus;
    nvmlDevice_t handles[MAX_GPUS];
    unsigned int idle_mhz;
    pthread_mutex_t mu;
    pthread_cond_t cv_go;
    pthread_cond_t cv_done;
    op_t op;
    uint64_t epoch;
    unsigned int done_count;
    int errs[MAX_GPUS];
    pthread_t threads[MAX_GPUS];
} pool_t;

typedef struct {
    pool_t *pool;
    unsigned int idx;
} worker_arg_t;

static void *worker_fn(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    pool_t *p = wa->pool;
    unsigned int i = wa->idx;
    uint64_t seen = 0;

    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (p->epoch == seen) {
            pthread_cond_wait(&p->cv_go, &p->mu);
        }
        seen = p->epoch;
        op_t op = p->op;
        pthread_mutex_unlock(&p->mu);

        if (op == OP_EXIT) break;

        nvmlReturn_t rc = 0;
        if (op == OP_LOCK) {
            rc = nvml_set_lgc(p->handles[i], p->idle_mhz, p->idle_mhz);
        } else if (op == OP_UNLOCK) {
            rc = nvml_reset_lgc(p->handles[i]);
        }

        pthread_mutex_lock(&p->mu);
        p->errs[i] = rc;
        p->done_count++;
        if (p->done_count == p->n_gpus) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static int pool_exec(pool_t *p, op_t op) {
    pthread_mutex_lock(&p->mu);
    p->op = op;
    p->done_count = 0;
    p->epoch++;
    pthread_cond_broadcast(&p->cv_go);
    while (op != OP_EXIT && p->done_count < p->n_gpus) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    int first_err = 0;
    if (op != OP_EXIT) {
        for (unsigned int i = 0; i < p->n_gpus; i++) {
            if (p->errs[i] != 0 && first_err == 0) first_err = p->errs[i];
        }
    }
    pthread_mutex_unlock(&p->mu);
    return first_err;
}

static void *must_sym(void *lib, const char *name) {
    void *s = dlsym(lib, name);
    if (!s) {
        fprintf(stderr, "v100-idle-governor: missing NVML symbol %s: %s\n", name, dlerror());
        exit(1);
    }
    return s;
}

static double env_double(const char *name, double def) {
    const char *v = getenv(name);
    return (v && *v) ? strtod(v, NULL) : def;
}

static unsigned int env_uint(const char *name, unsigned int def) {
    const char *v = getenv(name);
    return (v && *v) ? (unsigned int)strtoul(v, NULL, 10) : def;
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IOLBF, 0);

    const double idle_sec = env_double("V100_IDLE_SEC", 15.0);
    const unsigned int idle_mhz = env_uint("V100_IDLE_MHZ", 135);
    const unsigned int active_poll_ms = env_uint("V100_ACTIVE_POLL_MS", 500);
    const unsigned int sleep_poll_ms = env_uint("V100_SLEEP_POLL_MS", 30);
    const unsigned int wake_delta_mw = env_uint("V100_WAKE_DELTA_MW", 5000);
    const double settle_sec = env_double("V100_SETTLE_SEC", 1.5);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_sig;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    void *lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "v100-idle-governor: dlopen libnvidia-ml.so.1 failed: %s\n", dlerror());
        return 1;
    }

    nvml_init = (fn_init_t)must_sym(lib, "nvmlInit_v2");
    nvml_shutdown = (fn_shutdown_t)must_sym(lib, "nvmlShutdown");
    nvml_get_count = (fn_get_count_t)must_sym(lib, "nvmlDeviceGetCount_v2");
    nvml_get_handle = (fn_get_handle_t)must_sym(lib, "nvmlDeviceGetHandleByIndex_v2");
    nvml_get_util = (fn_get_util_t)must_sym(lib, "nvmlDeviceGetUtilizationRates");
    nvml_get_power = (fn_get_power_t)must_sym(lib, "nvmlDeviceGetPowerUsage");
    nvml_set_lgc = (fn_set_lgc_t)must_sym(lib, "nvmlDeviceSetGpuLockedClocks");
    nvml_reset_lgc = (fn_reset_lgc_t)must_sym(lib, "nvmlDeviceResetGpuLockedClocks");
    nvml_err_str = (fn_err_str_t)must_sym(lib, "nvmlErrorString");

    nvmlReturn_t rc = nvml_init();
    if (rc != 0) {
        fprintf(stderr, "v100-idle-governor: nvmlInit_v2 failed: %s\n", nvml_err_str(rc));
        return 1;
    }

    unsigned int n_gpus = 0;
    if ((rc = nvml_get_count(&n_gpus)) != 0 || n_gpus == 0 || n_gpus > MAX_GPUS) {
        fprintf(stderr, "v100-idle-governor: unexpected GPU count=%u rc=%d\n", n_gpus, rc);
        nvml_shutdown();
        return 1;
    }

    pool_t pool;
    memset(&pool, 0, sizeof(pool));
    pool.n_gpus = n_gpus;
    pool.idle_mhz = idle_mhz;
    pthread_mutex_init(&pool.mu, NULL);
    pthread_cond_init(&pool.cv_go, NULL);
    pthread_cond_init(&pool.cv_done, NULL);

    worker_arg_t wargs[MAX_GPUS];
    for (unsigned int i = 0; i < n_gpus; i++) {
        if ((rc = nvml_get_handle(i, &pool.handles[i])) != 0) {
            fprintf(stderr, "v100-idle-governor: get_handle(%u) failed: %s\n", i, nvml_err_str(rc));
            nvml_shutdown();
            return 1;
        }
        wargs[i].pool = &pool;
        wargs[i].idx = i;
        pthread_create(&pool.threads[i], NULL, worker_fn, &wargs[i]);
    }

    pool_exec(&pool, OP_UNLOCK);
    printf("v100-idle-governor: started for %u GPUs (idle_sec=%.1f, idle_mhz=%u, wake_delta=%.1fW, sleep_poll=%ums, active_poll=%ums)\n",
           n_gpus, idle_sec, idle_mhz, wake_delta_mw / 1000.0, sleep_poll_ms, active_poll_ms);

    bool locked = false;
    double last_active_t = now_monotonic_s();
    double locked_at_t = 0.0;
    double base_mw[MAX_GPUS] = {0};
    bool baseline_ready = false;
    unsigned int sleep_tick = 0;

    while (!g_stop) {
        double t = now_monotonic_s();
        unsigned int max_gpu_util = 0;
        unsigned int max_mem_util = 0;
        unsigned int pwr_mw[MAX_GPUS] = {0};
        double pwr_sum_w = 0.0;
        bool read_pwr = (!locked) || (!baseline_ready && (t - locked_at_t) >= settle_sec) || ((sleep_tick % 5) == 0);
        if (locked) sleep_tick++; else sleep_tick = 0;

        for (unsigned int i = 0; i < n_gpus; i++) {
            nvmlUtilization_t u = {0, 0};
            if (nvml_get_util(pool.handles[i], &u) == 0) {
                if (u.gpu > max_gpu_util) max_gpu_util = u.gpu;
                if (u.memory > max_mem_util) max_mem_util = u.memory;
            }
            if (read_pwr && nvml_get_power(pool.handles[i], &pwr_mw[i]) == 0) {
                pwr_sum_w += (double)pwr_mw[i] / 1000.0;
            }
        }

        if (!locked) {
            if (max_gpu_util > 0 || max_mem_util > 0) {
                last_active_t = t;
            } else if ((t - last_active_t) >= idle_sec) {
                double t0 = now_monotonic_s();
                int lrc = pool_exec(&pool, OP_LOCK);
                double dt_ms = (now_monotonic_s() - t0) * 1000.0;
                if (lrc == 0) {
                    locked = true;
                    locked_at_t = now_monotonic_s();
                    baseline_ready = false;
                    printf("v100-idle-governor: SLEEP -> locked %u MHz in %.1f ms (pre-sleep %.1f W total)\n",
                           idle_mhz, dt_ms, pwr_sum_w);
                } else {
                    fprintf(stderr, "v100-idle-governor: lock failed (%s), retrying later\n", nvml_err_str(lrc));
                    last_active_t = t;
                }
            }
            sleep_ms(active_poll_ms);
        } else {
            bool should_wake = false;
            char reason[128] = "";

            if (max_gpu_util > 0 || max_mem_util > 0) {
                should_wake = true;
                snprintf(reason, sizeof(reason), "util gpu=%u%% mem=%u%% pwr=%.1fW",
                         max_gpu_util, max_mem_util, pwr_sum_w);
            } else if (!baseline_ready) {
                if ((t - locked_at_t) >= settle_sec) {
                    double base_sum = 0.0;
                    for (unsigned int i = 0; i < n_gpus; i++) {
                        base_mw[i] = (double)pwr_mw[i];
                        base_sum += base_mw[i] / 1000.0;
                    }
                    baseline_ready = true;
                    printf("v100-idle-governor: SLEEP settled at %.1f W total\n", base_sum);
                }
            } else if (read_pwr) {
                for (unsigned int i = 0; i < n_gpus; i++) {
                    if ((double)pwr_mw[i] > base_mw[i] + (double)wake_delta_mw) {
                        should_wake = true;
                        snprintf(reason, sizeof(reason), "gpu%u pwr=%.1fW (+%.1fW over %.1fW base)",
                                 i, pwr_mw[i] / 1000.0, (pwr_mw[i] - base_mw[i]) / 1000.0,
                                 base_mw[i] / 1000.0);
                        break;
                    }
                    base_mw[i] = 0.998 * base_mw[i] + 0.002 * (double)pwr_mw[i];
                }
            }

            if (should_wake) {
                double t0 = now_monotonic_s();
                pool_exec(&pool, OP_UNLOCK);
                double dt_ms = (now_monotonic_s() - t0) * 1000.0;
                locked = false;
                baseline_ready = false;
                last_active_t = now_monotonic_s();
                printf("v100-idle-governor: WAKE -> unlocked in %.1f ms (%s)\n", dt_ms, reason);
                sleep_ms(active_poll_ms);
            } else {
                sleep_ms(sleep_poll_ms);
            }
        }
    }

    printf("v100-idle-governor: shutting down, unlocking all GPUs...\n");
    pool_exec(&pool, OP_UNLOCK);
    pool_exec(&pool, OP_EXIT);
    for (unsigned int i = 0; i < n_gpus; i++) {
        pthread_join(pool.threads[i], NULL);
    }
    nvml_shutdown();
    dlclose(lib);
    return 0;
}

/*
 * Regression test for Checkpoint v109 (Phase 4A.1):
 * Verifies that kbase_ko_shim_set_doorbell_hook() is thread-local so
 * concurrent threads invoking gpu_model_glb_request_job_irq() never observe
 * or invoke another thread's active doorbell hook (eliminating the kctx->lock
 * re-entrancy race that corrupted csffw_emu_state::gpu_run_hook_fn).
 */
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                            \
	do {                                                                   \
		if (!(cond)) {                                                 \
			fprintf(stderr, "CHECK failed at %s:%d: %s\n",         \
				__FILE__, __LINE__, #cond);                    \
			exit(1);                                               \
		}                                                              \
	} while (0)

void kbase_ko_shim_set_doorbell_hook(void (*hook)(void *model));
void gpu_model_glb_request_job_irq(void *model);

static atomic_int g_hook_a_calls = 0;
static atomic_int g_hook_b_calls = 0;
static atomic_int g_wrong_model_calls = 0;

static int g_model_a = 0x1111;
static int g_model_b = 0x2222;
static int g_model_c = 0x3333;

static pthread_barrier_t g_barrier;

static void hook_a(void *model)
{
	if (model != &g_model_a)
		atomic_fetch_add(&g_wrong_model_calls, 1);
	atomic_fetch_add(&g_hook_a_calls, 1);
}

static void hook_b(void *model)
{
	if (model != &g_model_b)
		atomic_fetch_add(&g_wrong_model_calls, 1);
	atomic_fetch_add(&g_hook_b_calls, 1);
}

struct worker_args {
	void (*hook)(void *model);
	void *model;
	int iters;
};

static void *worker_fn(void *arg)
{
	struct worker_args *w = (struct worker_args *)arg;
	kbase_ko_shim_set_doorbell_hook(w->hook);
	pthread_barrier_wait(&g_barrier);

	for (int i = 0; i < w->iters; i++)
		gpu_model_glb_request_job_irq(w->model);

	pthread_barrier_wait(&g_barrier);
	kbase_ko_shim_set_doorbell_hook(NULL);

	/* After clearing TLS hook, firing IRQ on this thread must not invoke hook. */
	gpu_model_glb_request_job_irq(w->model);
	return NULL;
}

int main(void)
{
	const int kIters = 1000;
	pthread_t ta, tb, tc;
	struct worker_args wa = { hook_a, &g_model_a, kIters };
	struct worker_args wb = { hook_b, &g_model_b, kIters };
	struct worker_args wc = { NULL,   &g_model_c, kIters };

	CHECK(pthread_barrier_init(&g_barrier, NULL, 3) == 0);
	CHECK(pthread_create(&ta, NULL, worker_fn, &wa) == 0);
	CHECK(pthread_create(&tb, NULL, worker_fn, &wb) == 0);
	CHECK(pthread_create(&tc, NULL, worker_fn, &wc) == 0);

	CHECK(pthread_join(ta, NULL) == 0);
	CHECK(pthread_join(tb, NULL) == 0);
	CHECK(pthread_join(tc, NULL) == 0);
	pthread_barrier_destroy(&g_barrier);

	CHECK(atomic_load(&g_hook_a_calls) == kIters);
	CHECK(atomic_load(&g_hook_b_calls) == kIters);
	CHECK(atomic_load(&g_wrong_model_calls) == 0);

	printf("test_v109_doorbell_hook_tls: PASS (a=%d b=%d wrong=%d)\n",
	       atomic_load(&g_hook_a_calls), atomic_load(&g_hook_b_calls),
	       atomic_load(&g_wrong_model_calls));
	return 0;
}

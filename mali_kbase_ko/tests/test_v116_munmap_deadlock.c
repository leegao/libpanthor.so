#include <sched.h>
/* SPDX-License-Identifier: MIT */
/*
 * Regression test for Checkpoint v116:
 * Verifies the leaf-locked Mali VMA registry (kbase_ko_is_tracked_vma) used by
 * libmali_kbase_emu.so's munmap() hook so unrelated host unmaps (glibc free(),
 * Lavapipe/RADV/LLVM worker threads, WSI) never acquire kctx->lock and cannot
 * self-deadlock or AB-BA deadlock while kbase_ko_csf_worker_main drains CSF.
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MALI_USE_CSF
#define MALI_USE_CSF 1
#endif
#include "kbase_ko_host_abi.h"
#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>

static int g_checks = 0;

#define CHECK(cond)                                                            \
	do {                                                                   \
		g_checks++;                                                    \
		if (!(cond)) {                                                 \
			fprintf(stderr, "CHECK failed at %s:%d: %s\n",         \
				__FILE__, __LINE__, #cond);                    \
			exit(1);                                               \
		}                                                              \
	} while (0)

struct stress_args {
	atomic_int *stop_flag;
	atomic_int *false_positives;
	atomic_int *iters_done;
};

static void *host_mmap_stress_worker(void *arg)
{
	struct stress_args *a = (struct stress_args *)arg;
	const size_t sz = 256 * 1024;
	while (!atomic_load(a->stop_flag)) {
		void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE,
			       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (p == MAP_FAILED)
			break;
		struct kbase_ko_context *owner = (struct kbase_ko_context *)0x1;
		if (kbase_ko_is_tracked_vma(p, &owner) || owner != NULL)
			atomic_fetch_add(a->false_positives, 1);
		munmap(p, sz);
		atomic_fetch_add(a->iters_done, 1);
	}
	return NULL;
}

static struct kbase_ko_context *open_initialized_ctx(struct kbase_ko_device *dev,
						     void **out_track)
{
	struct kbase_ko_context *ctx = kbase_ko_open(dev);
	CHECK(ctx != NULL);

	struct kbase_ioctl_version_check ver = { 1, 30 };
	CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_VERSION_CHECK_RESERVED, &ver) == 0);

	struct kbase_ioctl_set_flags sf = { 0 };
	CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	void *track = kbase_ko_mmap(ctx, NULL, 4096, PROT_NONE, MAP_SHARED,
				    (off_t)BASE_MEM_MAP_TRACKING_HANDLE);
	CHECK(track != MAP_FAILED);
	if (out_track)
		*out_track = track;
	return ctx;
}

int main(void)
{
	struct kbase_ko_host_abi abi = kbase_ko_host_abi_default();
	struct kbase_ko_device *dev = kbase_ko_device_create(&abi);
	CHECK(dev != NULL);

	void *track = NULL;
	struct kbase_ko_context *ctx = open_initialized_ctx(dev, &track);

	/* 1. Tracking page is a tracked Mali VMA owned by ctx. */
	struct kbase_ko_context *owner = NULL;
	CHECK(kbase_ko_is_tracked_vma(track, &owner));
	CHECK(owner == ctx);

	/* 2. Allocate and mmap a 2-page Mali SAME_VA buffer. */
	union kbase_ioctl_mem_alloc ma;
	memset(&ma, 0, sizeof(ma));
	ma.in.va_pages = 2;
	ma.in.commit_pages = 2;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
		      BASE_MEM_SAME_VA;
	CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);

	void *mali_ptr = kbase_ko_mmap(ctx, NULL, 2 * 4096,
				       PROT_READ | PROT_WRITE, MAP_SHARED,
				       (off_t)ma.out.gpu_va);
	CHECK(mali_ptr != MAP_FAILED);

	/* Base and interior offset must both resolve to ctx. */
	owner = NULL;
	CHECK(kbase_ko_is_tracked_vma(mali_ptr, &owner));
	CHECK(owner == ctx);

	owner = NULL;
	CHECK(kbase_ko_is_tracked_vma((uint8_t *)mali_ptr + 4096, &owner));
	CHECK(owner == ctx);

	/* 3. Unrelated host mmap must NOT be classified as a Mali VMA. */
	void *host_ptr = mmap(NULL, 256 * 1024, PROT_READ | PROT_WRITE,
			      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	CHECK(host_ptr != MAP_FAILED);
	owner = (struct kbase_ko_context *)0xdeadbeef;
	CHECK(!kbase_ko_is_tracked_vma(host_ptr, &owner));
	CHECK(owner == NULL);
	CHECK(munmap(host_ptr, 256 * 1024) == 0);

	/* 4. Unmapping Mali VMA must remove it from the tracked VMA registry. */
	CHECK(kbase_ko_munmap(ctx, mali_ptr, 2 * 4096) == 0);
	owner = (struct kbase_ko_context *)0xdeadbeef;
	CHECK(!kbase_ko_is_tracked_vma(mali_ptr, &owner));
	CHECK(owner == NULL);

	/* 5. Concurrent host mmap/munmap stress while Mali VMAs churn. */
	atomic_int stop_flag = 0;
	atomic_int false_positives = 0;
	atomic_int iters_done = 0;
	struct stress_args sa = { &stop_flag, &false_positives, &iters_done };

	pthread_t workers[4];
	for (int i = 0; i < 4; i++)
		CHECK(pthread_create(&workers[i], NULL, host_mmap_stress_worker, &sa) == 0);

	for (int iter = 0; iter < 64; iter++) {
		union kbase_ioctl_mem_alloc m;
		memset(&m, 0, sizeof(m));
		m.in.va_pages = 1;
		m.in.commit_pages = 1;
		m.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			     BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			     BASE_MEM_SAME_VA;
		CHECK(kbase_ko_ioctl(ctx, KBASE_IOCTL_MEM_ALLOC, &m) == 0);
		void *p = kbase_ko_mmap(ctx, NULL, 4096, PROT_READ | PROT_WRITE,
					MAP_SHARED, (off_t)m.out.gpu_va);
		CHECK(p != MAP_FAILED);
		struct kbase_ko_context *o = NULL;
		CHECK(kbase_ko_is_tracked_vma(p, &o) && o == ctx);
		CHECK(kbase_ko_munmap(ctx, p, 4096) == 0);
		CHECK(!kbase_ko_is_tracked_vma(p, &o));
	}

	while (atomic_load(&iters_done) < 200)
		sched_yield();
	atomic_store(&stop_flag, 1);
	for (int i = 0; i < 4; i++)
		CHECK(pthread_join(workers[i], NULL) == 0);

	CHECK(atomic_load(&false_positives) == 0);
	CHECK(atomic_load(&iters_done) > 0);

	/* 6. kbase_ko_close() must purge remaining VMAs (e.g. tracking page). */
	kbase_ko_close(ctx);
	owner = (struct kbase_ko_context *)0xdeadbeef;
	CHECK(!kbase_ko_is_tracked_vma(track, &owner));
	CHECK(owner == NULL);

	kbase_ko_device_destroy(dev);

	printf("test_v116_munmap_deadlock: PASS (%d checks, %d concurrent host unmaps)\n",
	       g_checks, atomic_load(&iters_done));
	return 0;
}

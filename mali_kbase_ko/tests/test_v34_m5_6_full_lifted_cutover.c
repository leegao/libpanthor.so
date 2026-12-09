/* SPDX-License-Identifier: MIT */
/*
 * Checkpoint v34 verification test: Milestone M5.6a/b/c full live IOCTL cutover
 * through unmodified upstream ARM mali_kbase r54p3 kernel sources.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "kbase_ko_host_abi.h"
#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>

static int g_checks = 0;

#define CHECK(cond)                                                               \
	do {                                                                      \
		g_checks++;                                                       \
		if (!(cond)) {                                                    \
			fprintf(stderr, "FAIL [%s:%d]: %s (errno=%d)\n",          \
				__FILE__, __LINE__, #cond, errno);                \
			exit(1);                                                  \
		}                                                                 \
	} while (0)

static void test_m5_6a_lifted_memory_and_umm(struct kbase_ko_context *kctx)
{
	/* 1. SAME_VA alloc + zero-copy mmap + MEM_QUERY + MEM_COMMIT + MEM_FIND_CPU_OFFSET + munmap */
	union kbase_ioctl_mem_alloc ma;
	memset(&ma, 0, sizeof(ma));
	ma.in.va_pages = 4;
	ma.in.commit_pages = 2;
	ma.in.extension = 1;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
		      BASE_MEM_SAME_VA | BASE_MEM_GROW_ON_GPF;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
	CHECK(ma.out.gpu_va != 0);

	void *ptr = kbase_ko_mmap(kctx, NULL, 4 * 4096, PROT_READ | PROT_WRITE,
				  MAP_SHARED, (off_t)ma.out.gpu_va);
	CHECK(ptr != NULL && ptr != MAP_FAILED);
	uint64_t gpu_va = (uint64_t)(uintptr_t)ptr;
	((uint32_t *)ptr)[0] = 0xCAFEBABEU;

	union kbase_ioctl_mem_query mq;
	memset(&mq, 0, sizeof(mq));
	mq.in.gpu_addr = gpu_va;
	mq.in.query = KBASE_MEM_QUERY_COMMIT_SIZE;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_QUERY, &mq) == 0);
	CHECK(mq.out.value == 2);

	/* Grow commit from 2 to 4 pages */
	struct kbase_ioctl_mem_commit mc = { .gpu_addr = gpu_va, .pages = 4 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_COMMIT, &mc) == 0);
	memset(&mq, 0, sizeof(mq));
	mq.in.gpu_addr = gpu_va;
	mq.in.query = KBASE_MEM_QUERY_COMMIT_SIZE;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_QUERY, &mq) == 0);
	CHECK(mq.out.value == 4);

	/* MEM_FIND_CPU_OFFSET inside SAME_VA region */
	union kbase_ioctl_mem_find_cpu_offset fco;
	memset(&fco, 0, sizeof(fco));
	fco.in.gpu_addr = gpu_va;
	fco.in.cpu_addr = gpu_va + 0x1234ULL;
	fco.in.size = 64;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FIND_CPU_OFFSET, &fco) == 0);
	CHECK(fco.out.offset == 0x1234ULL);

	/* Upstream r54p3 contract: SAME_VA has BASEP_MEM_NO_USER_FREE, so MEM_FREE -> -EINVAL */
	struct kbase_ioctl_mem_free mf_same = { .gpu_addr = gpu_va };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FREE, &mf_same) == -EINVAL);
	CHECK(kbase_ko_munmap(kctx, ptr, 4 * 4096) == 0);

	/* Upstream r54p3 contract: BASE_MEM_GROW_ON_GPF with extension == 0 -> -ENOMEM */
	union kbase_ioctl_mem_alloc bad_ma;
	memset(&bad_ma, 0, sizeof(bad_ma));
	bad_ma.in.va_pages = 2;
	bad_ma.in.commit_pages = 1;
	bad_ma.in.extension = 0;
	bad_ma.in.flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_GROW_ON_GPF;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &bad_ma) < 0);

	/* 2. Zero-copy UMM DMA-BUF import via memfd */
	int mfd = memfd_create("v34_umm", 0);
	CHECK(mfd >= 0);
	CHECK(ftruncate(mfd, 4096) == 0);
	uint32_t *mfd_view = (uint32_t *)mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
	CHECK(mfd_view != MAP_FAILED);
	mfd_view[0] = 0x13579BDFU;

	union kbase_ioctl_mem_import mi;
	memset(&mi, 0, sizeof(mi));
	mi.in.phandle = (uint64_t)(uintptr_t)&mfd;
	mi.in.type = BASE_MEM_IMPORT_TYPE_UMM;
	mi.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_IMPORT_SHARED;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_IMPORT, &mi) == 0);
	CHECK(mi.out.va_pages == 1 && mi.out.gpu_va != 0);

	uint32_t *imp_view = (uint32_t *)kbase_ko_mmap(
		kctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)mi.out.gpu_va);
	CHECK(imp_view != NULL && imp_view != MAP_FAILED);
	CHECK(imp_view[0] == 0x13579BDFU);
	imp_view[1] = 0x2468ACE0U;
	CHECK(mfd_view[1] == 0x2468ACE0U);

	CHECK(kbase_ko_munmap(kctx, imp_view, 4096) == 0);
	munmap(mfd_view, 4096);
	close(mfd);
}

static void test_m5_6b_lifted_tiler_heap(struct kbase_ko_context *kctx)
{
	/* Upstream r54p3 requires MEM_JIT_INIT before CS_TILER_HEAP_INIT */
	struct kbase_ioctl_mem_jit_init ji;
	memset(&ji, 0, sizeof(ji));
	ji.va_pages = 4096;
	ji.max_allocations = 16;
	ji.phys_pages = 4096;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_JIT_INIT, &ji) == 0);

	/* 1. Normal tiler heap lifecycle */
	union kbase_ioctl_cs_tiler_heap_init thi;
	memset(&thi, 0, sizeof(thi));
	thi.in.chunk_size = 131072;
	thi.in.initial_chunks = 2;
	thi.in.max_chunks = 8;
	thi.in.target_in_flight = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_INIT, &thi) == 0);
	CHECK(thi.out.gpu_heap_va != 0 && thi.out.first_chunk_va != 0);

#ifdef KBASE_IOCTL_CS_TILER_HEAP_SIZE
	union kbase_ioctl_cs_tiler_heap_size ths;
	memset(&ths, 0, sizeof(ths));
	ths.in.heap_ptr = thi.out.gpu_heap_va;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_SIZE, &ths) == 0);
	CHECK(ths.out.size == 2U * 131072U);
#endif

	struct kbase_ioctl_cs_tiler_heap_term tht = { .gpu_heap_va = thi.out.gpu_heap_va };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_TERM, &tht) == 0);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_TERM, &tht) == -EINVAL);

	/* 2. Strict upstream -EINVAL when generic initial_chunks > max_chunks */
	union kbase_ioctl_cs_tiler_heap_init bad_thi;
	memset(&bad_thi, 0, sizeof(bad_thi));
	bad_thi.in.chunk_size = 131072;
	bad_thi.in.initial_chunks = 4;
	bad_thi.in.max_chunks = 2;
	bad_thi.in.target_in_flight = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_INIT, &bad_thi) == -EINVAL);

	/* 3. Narrow Pixel Android libGLES_mali.so vendor sentinel (max_chunks==0, target==0xFFFF) */
	union kbase_ioctl_cs_tiler_heap_init pixel_thi;
	memset(&pixel_thi, 0, sizeof(pixel_thi));
	pixel_thi.in.chunk_size = 131072;
	pixel_thi.in.initial_chunks = 1;
	pixel_thi.in.max_chunks = 0;
	pixel_thi.in.target_in_flight = 0xFFFFU;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_INIT, &pixel_thi) == 0);
	struct kbase_ioctl_cs_tiler_heap_term pixel_tht = { .gpu_heap_va = pixel_thi.out.gpu_heap_va };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_TILER_HEAP_TERM, &pixel_tht) == 0);
}

static void test_m5_6c_lifted_kcpu_sync_and_faults(struct kbase_ko_context *kctx)
{
	/* 1. Allocate BASE_MEM_CSF_EVENT SAME_VA page for CQS objects */
	union kbase_ioctl_mem_alloc ma;
	memset(&ma, 0, sizeof(ma));
	ma.in.va_pages = 1;
	ma.in.commit_pages = 1;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
		      BASE_MEM_SAME_VA | BASE_MEM_CSF_EVENT;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
	uint8_t *cqs_mem = (uint8_t *)kbase_ko_mmap(
		kctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)ma.out.gpu_va);
	CHECK(cqs_mem != NULL && cqs_mem != MAP_FAILED);
	uint64_t cqs_va = (uint64_t)(uintptr_t)cqs_mem;
	volatile uint32_t *cqs32 = (volatile uint32_t *)cqs_mem;
	volatile uint64_t *cqs64 = (volatile uint64_t *)(cqs_mem + 64);
	*cqs32 = 0;
	*cqs64 = 0;

	/* 2. KCPU queue create + strict nr_commands != 1 -> -EINVAL */
	struct kbase_ioctl_kcpu_queue_new kn = { 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_CREATE, &kn) == 0);

	struct base_kcpu_command two_cmds[2];
	memset(two_cmds, 0, sizeof(two_cmds));
	two_cmds[0].type = BASE_KCPU_COMMAND_TYPE_ERROR_BARRIER;
	two_cmds[1].type = BASE_KCPU_COMMAND_TYPE_ERROR_BARRIER;
	struct kbase_ioctl_kcpu_queue_enqueue bad_enq = {
		.addr = (uint64_t)(uintptr_t)two_cmds,
		.nr_commands = 2,
		.id = kn.id,
	};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &bad_enq) == -EINVAL);

	/* 3. CQS_SET -> CQS_SET_OPERATION(U64 ADD) -> CQS_WAIT -> FENCE_SIGNAL -> FENCE_WAIT */
	struct base_cqs_set set32 = { .addr = cqs_va };
	struct base_cqs_set_operation_info add64 = {
		.addr = cqs_va + 64,
		.val = 0x100000042ULL,
		.operation = BASEP_CQS_SET_OPERATION_ADD,
		.data_type = BASEP_CQS_DATA_TYPE_U64,
	};
	struct base_cqs_wait_info wait32 = { .addr = cqs_va, .val = 0 };
	struct base_fence out_fence;
	memset(&out_fence, 0, sizeof(out_fence));
	out_fence.basep.fd = -1;

	struct base_kcpu_command cmds[5];
	memset(cmds, 0, sizeof(cmds));
	cmds[0].type = BASE_KCPU_COMMAND_TYPE_CQS_SET;
	cmds[0].info.cqs_set.objs = (uint64_t)(uintptr_t)&set32;
	cmds[0].info.cqs_set.nr_objs = 1;
	cmds[1].type = BASE_KCPU_COMMAND_TYPE_CQS_SET_OPERATION;
	cmds[1].info.cqs_set_operation.objs = (uint64_t)(uintptr_t)&add64;
	cmds[1].info.cqs_set_operation.nr_objs = 1;
	cmds[2].type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT;
	cmds[2].info.cqs_wait.objs = (uint64_t)(uintptr_t)&wait32;
	cmds[2].info.cqs_wait.nr_objs = 1;
	cmds[3].type = BASE_KCPU_COMMAND_TYPE_FENCE_SIGNAL;
	cmds[3].info.fence.fence = (uint64_t)(uintptr_t)&out_fence;
	cmds[4].type = BASE_KCPU_COMMAND_TYPE_FENCE_WAIT;
	cmds[4].info.fence.fence = (uint64_t)(uintptr_t)&out_fence;

	for (int i = 0; i < 5; i++) {
		struct kbase_ioctl_kcpu_queue_enqueue enq = {
			.addr = (uint64_t)(uintptr_t)&cmds[i],
			.nr_commands = 1,
			.id = kn.id,
		};
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == 0);
	}
	CHECK(*cqs32 == 1U);
	CHECK(*cqs64 == 0x100000042ULL);
	CHECK(out_fence.basep.fd >= 0);

	/* Verify out-fence fd is signaled & pollable, and accepted by FENCE_VALIDATE */
	struct pollfd pfd = { .fd = out_fence.basep.fd, .events = POLLIN, .revents = 0 };
	CHECK(poll(&pfd, 1, 50) == 1 && (pfd.revents & POLLIN) != 0);
	struct kbase_ioctl_fence_validate fv = { .fd = out_fence.basep.fd };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_FENCE_VALIDATE, &fv) == 0);
	close(out_fence.basep.fd);

	/* 4. QUEUE_GROUP_CLEAR_FAULTS rejects unregistered VA with -EFAULT */
	uint64_t bogus_q = 0x123000ULL;
	struct kbase_ioctl_queue_group_clear_faults cf = {
		.addr = (uint64_t)(uintptr_t)&bogus_q,
		.nr_queues = 1,
	};
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_QUEUE_GROUP_CLEAR_FAULTS, &cf) == -EFAULT);

	/* 5. STREAM_CREATE + FENCE_VALIDATE negative + KCPU_QUEUE_DELETE + poll/read */
	struct kbase_ioctl_stream_create sc;
	memset(&sc, 0, sizeof(sc));
	snprintf(sc.name, sizeof(sc.name), "v34_stream");
	int sfd = kbase_ko_ioctl(kctx, KBASE_IOCTL_STREAM_CREATE, &sc);
	CHECK(sfd >= 0);
	fv.fd = sfd;
	/* STREAM_CREATE fd is an anon_inode stream, not a sync_file; real Linux rejects with -EINVAL */
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_FENCE_VALIDATE, &fv) == -EINVAL);
	fv.fd = -1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_FENCE_VALIDATE, &fv) == -EINVAL);
	close(sfd);

	CHECK(kbase_ko_poll_events(kctx, 10) >= 0);
	uint8_t notif[64];
	ssize_t nr = kbase_ko_read_event(kctx, notif, sizeof(notif));
	CHECK(nr == 64 || (nr == -1 && errno == EAGAIN));

	struct kbase_ioctl_kcpu_queue_delete kd = { .id = kn.id };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_DELETE, &kd) == 0);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_DELETE, &kd) == -EINVAL);

	CHECK(kbase_ko_munmap(kctx, cqs_mem, 4096) == 0);
}

int main(void)
{
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	CHECK(dev != NULL);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	CHECK(kctx != NULL);

	struct kbase_ioctl_version_check vc = { .major = 1, .minor = 35 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK, &vc) == 0);
	struct kbase_ioctl_set_flags sf = { .create_flags = 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	test_m5_6a_lifted_memory_and_umm(kctx);
	test_m5_6b_lifted_tiler_heap(kctx);
	test_m5_6c_lifted_kcpu_sync_and_faults(kctx);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
	printf("[PASS] test_v34_m5_6_full_lifted_cutover (%d checks)\n", g_checks);
	return 0;
}

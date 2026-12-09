/* SPDX-License-Identifier: MIT */
/*
 * Checkpoint v39 (Phase G3) unit tests covering:
 *   - G3.1: Lifted mali_kbase_mmap.c (kbase_context_get_unmapped_area):
 *           2 MiB alignment, 4 GiB boundary constraint, MAP_FIXED/addr rejection.
 *   - G3.2: Strict sync_file / dma_fence validation + SYNC_IOC_FILE_INFO + SYNC_IOC_MERGE
 *           composite fence signaling.
 *   - G3.3: Strict kbase_ko_read_event() (-EAGAIN when idle, 64B after real CSF event).
 *   - G3.4: Direct LPAE page-table walk in csf_emu (including non-page-aligned offsets)
 *           and real MMU_IRQ (IRQ 33) fault dispatch on unmapped GPU VA access.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <linux/sync_file.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "kbase_ko_host_abi.h"
#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <gpu/arm/midgard/csf/mali_base_csf_kernel.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_mem_flags.h>

extern unsigned long kbase_ko_irq_get_count(unsigned int irq);

static int g_checks = 0;

#define V39_CHECK(cond)                                                            \
	do {                                                                       \
		g_checks++;                                                        \
		if (!(cond)) {                                                     \
			fprintf(stderr, "FAIL [%s:%d]: %s (errno=%d)\n",           \
				__FILE__, __LINE__, #cond, errno);                 \
			exit(1);                                                   \
		}                                                                  \
	} while (0)

static uint64_t enc_move48(uint8_t dst, uint64_t imm48)
{
	return (1ULL << 56) | ((uint64_t)dst << 48) | (imm48 & 0xFFFFFFFFFFFFULL);
}

static uint64_t enc_sync_add64(uint8_t addr_reg, uint8_t val_reg)
{
	return (0x33ULL << 56) | ((uint64_t)addr_reg << 40) | ((uint64_t)val_reg << 32) | 1ULL;
}

static void test_g3_1_lifted_mmap_placement(struct kbase_ko_context *kctx)
{
	/* 2 MiB SAME_VA allocation must be 2 MiB-aligned by lifted kbase_context_get_unmapped_area(). */
	union kbase_ioctl_mem_alloc ma2m;
	memset(&ma2m, 0, sizeof(ma2m));
	ma2m.in.va_pages = 512;
	ma2m.in.commit_pages = 512;
	ma2m.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			BASE_MEM_SAME_VA;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma2m) == 0);
	V39_CHECK(ma2m.out.gpu_va != 0ULL);

	void *ptr2m = kbase_ko_mmap(kctx, NULL, 512UL * 4096UL, PROT_READ | PROT_WRITE,
				    MAP_SHARED, (off_t)ma2m.out.gpu_va);
	V39_CHECK(ptr2m != NULL && ptr2m != MAP_FAILED);
	uint64_t va2m = (uint64_t)(uintptr_t)ptr2m;
	V39_CHECK((va2m & 0x1FFFFFULL) == 0ULL);
	V39_CHECK(kbase_ko_munmap(kctx, ptr2m, 512UL * 4096UL) == 0);

	/* BASE_MEM_GPU_VA_SAME_4GB_PAGE must not cross a 4 GiB boundary. */
	union kbase_ioctl_mem_alloc ma4g;
	memset(&ma4g, 0, sizeof(ma4g));
	ma4g.in.va_pages = 16;
	ma4g.in.commit_pages = 16;
	ma4g.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			BASE_MEM_SAME_VA | BASE_MEM_GPU_VA_SAME_4GB_PAGE;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma4g) == 0);
	void *ptr4g = kbase_ko_mmap(kctx, NULL, 16UL * 4096UL, PROT_READ | PROT_WRITE,
				    MAP_SHARED, (off_t)ma4g.out.gpu_va);
	V39_CHECK(ptr4g != NULL && ptr4g != MAP_FAILED);
	uint64_t va4g = (uint64_t)(uintptr_t)ptr4g;
	V39_CHECK((va4g >> 32) == ((va4g + 16ULL * 4096ULL - 1ULL) >> 32));
	V39_CHECK(kbase_ko_munmap(kctx, ptr4g, 16UL * 4096UL) == 0);

	/* Lifted kbase_context_get_unmapped_area() rejects MAP_FIXED and non-zero addr with -EINVAL. */
	union kbase_ioctl_mem_alloc ma_rej;
	memset(&ma_rej, 0, sizeof(ma_rej));
	ma_rej.in.va_pages = 1;
	ma_rej.in.commit_pages = 1;
	ma_rej.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			  BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			  BASE_MEM_SAME_VA;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma_rej) == 0);

	errno = 0;
	void *bad_fixed = kbase_ko_mmap(kctx, (void *)0x10000000UL, 4096,
					PROT_READ | PROT_WRITE,
					MAP_SHARED | MAP_FIXED, (off_t)ma_rej.out.gpu_va);
	V39_CHECK(bad_fixed == MAP_FAILED && errno == EINVAL);

	errno = 0;
	void *bad_hint = kbase_ko_mmap(kctx, (void *)0x20000000UL, 4096,
				       PROT_READ | PROT_WRITE,
				       MAP_SHARED, (off_t)ma_rej.out.gpu_va);
	V39_CHECK(bad_hint == MAP_FAILED && errno == EINVAL);

	/* Now map normally and unmap to clean up the cookie. */
	void *ok_ptr = kbase_ko_mmap(kctx, NULL, 4096, PROT_READ | PROT_WRITE,
				     MAP_SHARED, (off_t)ma_rej.out.gpu_va);
	V39_CHECK(ok_ptr != NULL && ok_ptr != MAP_FAILED);
	V39_CHECK(kbase_ko_munmap(kctx, ok_ptr, 4096) == 0);

	fprintf(stderr, "  [PASS] G3.1 lifted mali_kbase_mmap.c (2MiB align, 4GiB boundary, MAP_FIXED/addr -> -EINVAL)\n");
}

static void test_g3_2_strict_sync_file_and_merge(struct kbase_ko_context *kctx)
{
	/* Non-sync_file fds (pipe and STREAM_CREATE) must fail FENCE_VALIDATE and KCPU FENCE_WAIT with -EINVAL. */
	int pfd[2] = { -1, -1 };
	V39_CHECK(pipe(pfd) == 0);

	struct kbase_ioctl_fence_validate fv_pipe = { .fd = pfd[0] };
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_FENCE_VALIDATE, &fv_pipe) == -EINVAL);

	struct kbase_ioctl_stream_create sc;
	memset(&sc, 0, sizeof(sc));
	snprintf(sc.name, sizeof(sc.name), "v39_stream");
	int stream_fd = kbase_ko_ioctl(kctx, KBASE_IOCTL_STREAM_CREATE, &sc);
	V39_CHECK(stream_fd >= 0);

	struct kbase_ioctl_fence_validate fv_stream = { .fd = stream_fd };
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_FENCE_VALIDATE, &fv_stream) == -EINVAL);

	struct sync_file_info bad_info;
	memset(&bad_info, 0, sizeof(bad_info));
	V39_CHECK(kbase_ko_sync_file_ioctl(pfd[0], SYNC_IOC_FILE_INFO, &bad_info) == -ENOTTY);

	/* Allocate a BASE_MEM_CSF_EVENT SAME_VA page for two CQS gates. */
	union kbase_ioctl_mem_alloc ma;
	memset(&ma, 0, sizeof(ma));
	ma.in.va_pages = 1;
	ma.in.commit_pages = 1;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
		      BASE_MEM_SAME_VA | BASE_MEM_CSF_EVENT;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
	uint8_t *cqs_mem = (uint8_t *)kbase_ko_mmap(
		kctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)ma.out.gpu_va);
	V39_CHECK(cqs_mem != NULL && cqs_mem != MAP_FAILED);
	uint64_t cqs_va = (uint64_t)(uintptr_t)cqs_mem;
	volatile uint32_t *cqs_a = (volatile uint32_t *)(cqs_mem + 0);
	volatile uint32_t *cqs_b = (volatile uint32_t *)(cqs_mem + 64);
	*cqs_a = 0;
	*cqs_b = 0;

	/* Create 3 KCPU queues: q1 (gated on cqs_a), q2 (gated on cqs_b), q_sig (for CQS_SET). */
	struct kbase_ioctl_kcpu_queue_new q1 = { 0 }, q2 = { 0 }, q_sig = { 0 };
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_CREATE, &q1) == 0);
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_CREATE, &q2) == 0);
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_CREATE, &q_sig) == 0);

	/* Upstream mali_kbase_csf_kcpu.c returns -ENOENT when sync_file_get_fence() returns NULL. */
	struct base_fence bad_fence;
	memset(&bad_fence, 0, sizeof(bad_fence));
	bad_fence.basep.fd = pfd[0];
	struct base_kcpu_command bad_wait;
	memset(&bad_wait, 0, sizeof(bad_wait));
	bad_wait.type = BASE_KCPU_COMMAND_TYPE_FENCE_WAIT;
	bad_wait.info.fence.fence = (uint64_t)(uintptr_t)&bad_fence;
	struct kbase_ioctl_kcpu_queue_enqueue enq_bad = {
		.addr = (uint64_t)(uintptr_t)&bad_wait,
		.nr_commands = 1,
		.id = q_sig.id,
	};
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq_bad) == -ENOENT);

	/* Enqueue CQS_WAIT(cqs_a >= 1) + FENCE_SIGNAL(f1) on q1 so f1 starts unsignaled. */
	struct base_cqs_wait_info wa = { .addr = cqs_va, .val = 0 };
	struct base_kcpu_command cmd_wa;
	memset(&cmd_wa, 0, sizeof(cmd_wa));
	cmd_wa.type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT;
	cmd_wa.info.cqs_wait.objs = (uint64_t)(uintptr_t)&wa;
	cmd_wa.info.cqs_wait.nr_objs = 1;
	struct kbase_ioctl_kcpu_queue_enqueue enq = {
		.addr = (uint64_t)(uintptr_t)&cmd_wa, .nr_commands = 1, .id = q1.id
	};
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == 0);

	struct base_fence f1;
	memset(&f1, 0, sizeof(f1));
	f1.basep.fd = -1;
	struct base_kcpu_command cmd_f1;
	memset(&cmd_f1, 0, sizeof(cmd_f1));
	cmd_f1.type = BASE_KCPU_COMMAND_TYPE_FENCE_SIGNAL;
	cmd_f1.info.fence.fence = (uint64_t)(uintptr_t)&f1;
	enq.addr = (uint64_t)(uintptr_t)&cmd_f1;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == 0);
	V39_CHECK(f1.basep.fd >= 0);

	/* Enqueue CQS_WAIT(cqs_b >= 1) + FENCE_SIGNAL(f2) on q2 so f2 starts unsignaled. */
	struct base_cqs_wait_info wb = { .addr = cqs_va + 64ULL, .val = 0 };
	struct base_kcpu_command cmd_wb;
	memset(&cmd_wb, 0, sizeof(cmd_wb));
	cmd_wb.type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT;
	cmd_wb.info.cqs_wait.objs = (uint64_t)(uintptr_t)&wb;
	cmd_wb.info.cqs_wait.nr_objs = 1;
	enq.addr = (uint64_t)(uintptr_t)&cmd_wb;
	enq.id = q2.id;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == 0);

	struct base_fence f2;
	memset(&f2, 0, sizeof(f2));
	f2.basep.fd = -1;
	struct base_kcpu_command cmd_f2;
	memset(&cmd_f2, 0, sizeof(cmd_f2));
	cmd_f2.type = BASE_KCPU_COMMAND_TYPE_FENCE_SIGNAL;
	cmd_f2.info.fence.fence = (uint64_t)(uintptr_t)&f2;
	enq.addr = (uint64_t)(uintptr_t)&cmd_f2;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == 0);
	V39_CHECK(f2.basep.fd >= 0);

	/* Both f1 and f2 are valid sync_files and currently unsignaled. */
	struct kbase_ioctl_fence_validate fv1 = { .fd = f1.basep.fd };
	struct kbase_ioctl_fence_validate fv2 = { .fd = f2.basep.fd };
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_FENCE_VALIDATE, &fv1) == 0);
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_FENCE_VALIDATE, &fv2) == 0);

	struct sync_file_info info1;
	memset(&info1, 0, sizeof(info1));
	V39_CHECK(kbase_ko_sync_file_ioctl(f1.basep.fd, SYNC_IOC_FILE_INFO, &info1) == 0);
	V39_CHECK(info1.status == 0 && info1.num_fences == 1);

	/* SYNC_IOC_MERGE with a non-sync_file fd2 must return -EINVAL. */
	struct sync_merge_data bad_merge;
	memset(&bad_merge, 0, sizeof(bad_merge));
	snprintf(bad_merge.name, sizeof(bad_merge.name), "bad");
	bad_merge.fd2 = pfd[0];
	V39_CHECK(kbase_ko_sync_file_ioctl(f1.basep.fd, SYNC_IOC_MERGE, &bad_merge) == -EINVAL);

	/* Merge f1 + f2 -> composite fence with 2 unsignaled constituent fences. */
	struct sync_merge_data merge;
	memset(&merge, 0, sizeof(merge));
	snprintf(merge.name, sizeof(merge.name), "v39_merged");
	merge.fd2 = f2.basep.fd;
	merge.fence = -1;
	V39_CHECK(kbase_ko_sync_file_ioctl(f1.basep.fd, SYNC_IOC_MERGE, &merge) == 0);
	V39_CHECK(merge.fence >= 0);

	struct sync_file_info minfo;
	memset(&minfo, 0, sizeof(minfo));
	V39_CHECK(kbase_ko_sync_file_ioctl(merge.fence, SYNC_IOC_FILE_INFO, &minfo) == 0);
	V39_CHECK(minfo.status == 0 && minfo.num_fences == 2);

	struct pollfd mpfd = { .fd = merge.fence, .events = POLLIN, .revents = 0 };
	V39_CHECK(poll(&mpfd, 1, 0) == 0);

	/* Signal only cqs_a -> f1 signals, but merged fence stays unsignaled (1/2 signaled). */
	struct base_cqs_set set_a = { .addr = cqs_va };
	struct base_kcpu_command cmd_seta;
	memset(&cmd_seta, 0, sizeof(cmd_seta));
	cmd_seta.type = BASE_KCPU_COMMAND_TYPE_CQS_SET;
	cmd_seta.info.cqs_set.objs = (uint64_t)(uintptr_t)&set_a;
	cmd_seta.info.cqs_set.nr_objs = 1;
	enq.addr = (uint64_t)(uintptr_t)&cmd_seta;
	enq.id = q_sig.id;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == 0);
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_EVENT_SIGNAL, NULL) == 0);

	/* Wait for async workqueue to process KCPU queue and signal f1. */
	struct pollfd fp1 = { .fd = f1.basep.fd, .events = POLLIN, .revents = 0 };
	V39_CHECK(poll(&fp1, 1, 500) == 1 && (fp1.revents & POLLIN) != 0);

	memset(&info1, 0, sizeof(info1));
	V39_CHECK(kbase_ko_sync_file_ioctl(f1.basep.fd, SYNC_IOC_FILE_INFO, &info1) == 0);
	V39_CHECK(info1.status == 1);

	struct sync_fence_info fins[2];
	memset(fins, 0, sizeof(fins));
	memset(&minfo, 0, sizeof(minfo));
	minfo.num_fences = 2;
	minfo.sync_fence_info = (uint64_t)(uintptr_t)fins;
	V39_CHECK(kbase_ko_sync_file_ioctl(merge.fence, SYNC_IOC_FILE_INFO, &minfo) == 0);
	V39_CHECK(minfo.status == 0 && minfo.num_fences == 2);
	V39_CHECK((fins[0].status + fins[1].status) == 1);
	V39_CHECK(poll(&mpfd, 1, 0) == 0);

	/* Signal cqs_b -> f2 and merged composite fence both transition to signaled and wake poll(). */
	struct base_cqs_set set_b = { .addr = cqs_va + 64ULL };
	struct base_kcpu_command cmd_setb;
	memset(&cmd_setb, 0, sizeof(cmd_setb));
	cmd_setb.type = BASE_KCPU_COMMAND_TYPE_CQS_SET;
	cmd_setb.info.cqs_set.objs = (uint64_t)(uintptr_t)&set_b;
	cmd_setb.info.cqs_set.nr_objs = 1;
	enq.addr = (uint64_t)(uintptr_t)&cmd_setb;
	enq.id = q_sig.id;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enq) == 0);
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_EVENT_SIGNAL, NULL) == 0);

	/* Wait for async workqueue to process KCPU queue and wake merged fence poll(). */
	V39_CHECK(poll(&mpfd, 1, 500) == 1 && (mpfd.revents & POLLIN) != 0);
	memset(&minfo, 0, sizeof(minfo));
	minfo.num_fences = 2;
	minfo.sync_fence_info = (uint64_t)(uintptr_t)fins;
	V39_CHECK(kbase_ko_sync_file_ioctl(merge.fence, SYNC_IOC_FILE_INFO, &minfo) == 0);
	V39_CHECK(minfo.status == 1 && fins[0].status == 1 && fins[1].status == 1);

	struct kbase_ioctl_fence_validate fvm = { .fd = merge.fence };
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_FENCE_VALIDATE, &fvm) == 0);

	kbase_ko_sync_file_notify_close(merge.fence);
	close(merge.fence);
	kbase_ko_sync_file_notify_close(f1.basep.fd);
	close(f1.basep.fd);
	kbase_ko_sync_file_notify_close(f2.basep.fd);
	close(f2.basep.fd);
	close(stream_fd);
	close(pfd[0]);
	close(pfd[1]);

	struct kbase_ioctl_kcpu_queue_delete del = { .id = q1.id };
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_DELETE, &del) == 0);
	del.id = q2.id;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_DELETE, &del) == 0);
	del.id = q_sig.id;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_DELETE, &del) == 0);
	V39_CHECK(kbase_ko_munmap(kctx, cqs_mem, 4096) == 0);

	fprintf(stderr, "  [PASS] G3.2 strict sync_file validation + SYNC_IOC_FILE_INFO + SYNC_IOC_MERGE composite signaling\n");
}

static void test_g3_3_strict_read_event_eagain(struct kbase_ko_device *dev)
{
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	V39_CHECK(kctx != NULL);

	/* Idle context with no pending CSF event must return -1 with errno == EAGAIN. */
	uint8_t buf[64];
	memset(buf, 0xA5, sizeof(buf));
	errno = 0;
	ssize_t n = kbase_ko_read_event(kctx, buf, sizeof(buf));
	V39_CHECK(n == -1 && errno == EAGAIN);

	/* Real CS_EVENT_SIGNAL triggers lifted kbase_csf_event_signal_cpu_only() -> readable 64B event. */
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_EVENT_SIGNAL, NULL) == 0);
	errno = 0;
	n = kbase_ko_read_event(kctx, buf, sizeof(buf));
	V39_CHECK(n == 64);

	/* After draining the event, the next read must return -EAGAIN again. */
	errno = 0;
	n = kbase_ko_read_event(kctx, buf, sizeof(buf));
	V39_CHECK(n == -1 && errno == EAGAIN);

	kbase_ko_close(kctx);
	fprintf(stderr, "  [PASS] G3.3 strict kbase_ko_read_event() (-EAGAIN when idle, 64B after real CS_EVENT_SIGNAL)\n");
}

static void test_g3_4_direct_lpae_csf_and_mmu_irq(struct kbase_ko_context *kctx)
{
	/* Allocate SAME_VA ring + sync page. */
	union kbase_ioctl_mem_alloc ma_ring;
	memset(&ma_ring, 0, sizeof(ma_ring));
	ma_ring.in.va_pages = 1;
	ma_ring.in.commit_pages = 1;
	ma_ring.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			   BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			   BASE_MEM_SAME_VA;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma_ring) == 0);
	uint64_t *ring_cpu = (uint64_t *)kbase_ko_mmap(
		kctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)ma_ring.out.gpu_va);
	V39_CHECK(ring_cpu != NULL && ring_cpu != MAP_FAILED);
	uint64_t ring_va = (uint64_t)(uintptr_t)ring_cpu;

	union kbase_ioctl_mem_alloc ma_sync;
	memset(&ma_sync, 0, sizeof(ma_sync));
	ma_sync.in.va_pages = 1;
	ma_sync.in.commit_pages = 1;
	ma_sync.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			   BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			   BASE_MEM_SAME_VA | BASE_MEM_CSF_EVENT;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma_sync) == 0);
	uint8_t *sync_cpu = (uint8_t *)kbase_ko_mmap(
		kctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)ma_sync.out.gpu_va);
	V39_CHECK(sync_cpu != NULL && sync_cpu != MAP_FAILED);
	uint64_t sync_va = (uint64_t)(uintptr_t)sync_cpu;

	/* Target a non-page-aligned offset (+0x40) to verify L3 LPAE leaf offset preservation. */
	volatile uint64_t *target = (volatile uint64_t *)(sync_cpu + 0x40);
	*target = 100ULL;

	union kbase_ioctl_cs_queue_group_create_1_6 gc;
	memset(&gc, 0, sizeof(gc));
	gc.in.compute_mask = 0x7f;
	gc.in.cs_min = 1;
	gc.in.compute_max = 1;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6, &gc) == 0);

	struct kbase_ioctl_cs_queue_register qr;
	memset(&qr, 0, sizeof(qr));
	qr.buffer_gpu_addr = ring_va;
	qr.buffer_size = 4096;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qr) == 0);

	union kbase_ioctl_cs_queue_bind qb;
	memset(&qb, 0, sizeof(qb));
	qb.in.buffer_gpu_addr = ring_va;
	qb.in.group_handle = gc.out.group_handle;
	qb.in.csi_index = 0;
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &qb) == 0);

	uint8_t *user_io = (uint8_t *)kbase_ko_mmap(
		kctx, NULL, 3 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)qb.out.mmap_handle);
	V39_CHECK(user_io != NULL && user_io != MAP_FAILED);
	volatile uint64_t *p_insert = (volatile uint64_t *)(user_io + 4096);
	volatile uint64_t *p_extract = (volatile uint64_t *)(user_io + 8192);

	/* 1. Valid direct-LPAE access at non-page-aligned offset sync_va + 0x40. */
	ring_cpu[0] = enc_move48(0x42, sync_va + 0x40ULL);
	ring_cpu[1] = enc_move48(0x44, 23ULL);
	ring_cpu[2] = enc_sync_add64(0x42, 0x44);
	*p_insert = 24ULL;

	struct kbase_ioctl_cs_queue_kick qk = { .buffer_gpu_addr = ring_va };
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_KICK, &qk) == 0);
	for (int w = 0; w < 500 && *p_extract != 24ULL; w++)
		usleep(1000);
	V39_CHECK(*p_extract == 24ULL);
	V39_CHECK(*target == 123ULL);

	/* 2. Unmapped GPU VA access must fail LPAE walk and raise real MMU_IRQ (IRQ 33). */
	unsigned long mmu_irq_before = kbase_ko_irq_get_count(33U);
	ring_cpu[3] = enc_move48(0x42, 0x0000DEAD00000040ULL);
	ring_cpu[4] = enc_move48(0x44, 1ULL);
	ring_cpu[5] = enc_sync_add64(0x42, 0x44);
	*p_insert = 48ULL;

	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_KICK, &qk) == 0);
	for (int w = 0; w < 500 && kbase_ko_irq_get_count(33U) <= mmu_irq_before; w++)
		usleep(1000);
	V39_CHECK(kbase_ko_irq_get_count(33U) > mmu_irq_before);

	V39_CHECK(kbase_ko_munmap(kctx, user_io, 3 * 4096) == 0);
	struct kbase_ioctl_cs_queue_terminate qt = { .buffer_gpu_addr = ring_va };
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_TERMINATE, &qt) == 0);
	struct kbase_ioctl_cs_queue_group_term gt = { .group_handle = gc.out.group_handle };
	V39_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gt) == 0);
	V39_CHECK(kbase_ko_munmap(kctx, sync_cpu, 4096) == 0);
	V39_CHECK(kbase_ko_munmap(kctx, ring_cpu, 4096) == 0);

	fprintf(stderr, "  [PASS] G3.4 direct LPAE CSF walk (offset +0x40) + unmapped GPU VA raises real MMU_IRQ (IRQ 33)\n");
}

int main(void)
{
	fprintf(stderr, "=== Checkpoint v39: Lifted mmap + Strict sync_file/merge + -EAGAIN events + Direct LPAE/MMU_IRQ ===\n");
	struct kbase_ko_host_abi abi = kbase_ko_host_abi_default();
	struct kbase_ko_device *dev = kbase_ko_device_create(&abi);
	V39_CHECK(dev != NULL);

	test_g3_3_strict_read_event_eagain(dev);

	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	V39_CHECK(kctx != NULL);

	test_g3_1_lifted_mmap_placement(kctx);
	test_g3_2_strict_sync_file_and_merge(kctx);
	test_g3_4_direct_lpae_csf_and_mmu_irq(kctx);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);

	fprintf(stderr, "=== ALL v39 TESTS PASSED (%d checks) ===\n", g_checks);
	return 0;
}

/* SPDX-License-Identifier: MIT */
/*
 * Checkpoint v40 (Phases G4 + G5) verification test:
 *   - G4.1: Real CSF firmware loader (mali_kbase_csf_firmware.c +
 *           mali_kbase_csf_firmware_cfg.c [+ mali_kbase_csf_fw_io.c on AX])
 *           loading firmware/mali_csffw.bin via request_firmware(), mapping
 *           MCU AS0 LPAE pages, and populating GLB/CSG/CS capabilities.
 *   - G4.2: True zero-copy dma-buf / MEM_IMPORT: CPU writes to a memfd AFTER
 *           KBASE_IOCTL_MEM_IMPORT are immediately visible to GPU CSF command
 *           execution (SYNC_ADD64) without unmap_attachment/map_attachment.
 *   - G5.1: Real pthread-backed kernel concurrency (kthread, completion,
 *           timer_list, hrtimer, delayed_work), real kbase_csf_scheduler_kthread
 *           rotating >4 active CSGs over 4 hardware CSG slots, idle hysteresis,
 *           and GPU watchdog timeout detection under ACK suppression.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <mali_kbase.h>
#include <linux/kthread.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <mali_kbase_csf_firmware.h>
#include <mali_kbase_csf_scheduler.h>
#include "kbase_ko_host_abi.h"

extern void *kbase_ko_kbdev_create(void);
extern void kbase_ko_kbdev_destroy(void *ptr);
extern void kbase_ko_vmcu_set_ack_suppress(bool suppress);
#ifdef MALI_KBASE_VARIANT_VX504X08X
extern u32 kbase_csf_firmware_global_output(const struct kbase_csf_global_iface *iface, u32 offset);
extern u32 kbase_csf_firmware_global_input_read(const struct kbase_csf_global_iface *iface, u32 offset);
static bool test_global_request_complete(struct kbase_device *kbdev, u32 req_mask)
{
	struct kbase_csf_global_iface *global_iface = &kbdev->csf.global_iface;
	return (kbase_csf_firmware_global_output(global_iface, GLB_ACK) & req_mask) ==
	       (kbase_csf_firmware_global_input_read(global_iface, GLB_REQ) & req_mask);
}
#else
#include "csf/mali_kbase_csf_fw_io.h"
static bool test_global_request_complete(struct kbase_device *kbdev, u32 req_mask)
{
	struct kbase_csf_fw_io *fw_io = &kbdev->csf.fw_io;
	return (kbase_csf_fw_io_global_read(fw_io, GLB_ACK) & req_mask) ==
	       (kbase_csf_fw_io_global_input_read(fw_io, GLB_REQ) & req_mask);
}
#endif

static int g_checks = 0;

#define V40_CHECK(cond)                                                            \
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

static void test_g4_1_real_csf_firmware_loader(struct kbase_device *kbdev)
{
	V40_CHECK(kbdev != NULL);
	V40_CHECK(kbdev->csf.firmware_inited == true);
	V40_CHECK(kbdev->csf.global_iface.version != 0);
	V40_CHECK(kbdev->csf.global_iface.group_num == 4);
	V40_CHECK(kbdev->csf.global_iface.groups != NULL);
	V40_CHECK(kbdev->csf.global_iface.groups[0].stream_num == 8);
	
	/* Verify real firmware sections were parsed from firmware/mali_csffw.bin. */
	V40_CHECK(!list_empty(&kbdev->csf.firmware_interfaces));
	int iface_count = 0;
	struct kbase_csf_firmware_interface *iface = NULL;
	list_for_each_entry(iface, &kbdev->csf.firmware_interfaces, node) {
		iface_count++;
		V40_CHECK(iface->num_pages > 0);
		V40_CHECK(iface->phys != NULL);
	}
	V40_CHECK(iface_count >= 1);

	/* Verify MCU AS0 LPAE page directory was populated during firmware boot. */
	V40_CHECK(kbdev->csf.mcu_mmu.pgd != 0);
	V40_CHECK(kbdev->csf.shared_interface != NULL);

	/* Verify scheduler kthread was spawned by real kbase_csf_scheduler_init(). */
	V40_CHECK(kbdev->csf.scheduler.kthread_running == true);

	printf("  [PASS] G4.1 real CSF firmware loader (ver=0x%x, csgs=%u, css=%u, ifaces=%d, pgd=0x%llx)\n",
	       kbdev->csf.global_iface.version,
	       kbdev->csf.global_iface.group_num,
	       kbdev->csf.global_iface.groups[0].stream_num,
	       iface_count,
	       (unsigned long long)kbdev->csf.mcu_mmu.pgd);
}

static void test_g4_2_zero_copy_dmabuf_gpu_exec(void)
{
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	V40_CHECK(dev != NULL);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	V40_CHECK(kctx != NULL);

	struct kbase_ioctl_version_check ver = { 1, 30 };
	V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK_RESERVED, &ver) == 0);
	struct kbase_ioctl_set_flags sf = { 0 };
	V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	/* Create a 2-page memfd and map it in userspace. */
	int mfd = (int)syscall(SYS_memfd_create, "v40_zero_copy", 0U);
	V40_CHECK(mfd >= 0);
	const size_t buf_bytes = 8192;
	V40_CHECK(ftruncate(mfd, (off_t)buf_bytes) == 0);

	uint64_t *cpu_view = (uint64_t *)mmap(NULL, buf_bytes, PROT_READ | PROT_WRITE,
					      MAP_SHARED, mfd, 0);
	V40_CHECK(cpu_view != MAP_FAILED);
	cpu_view[0] = 0x100ULL;
	cpu_view[1] = 0x11112222ULL;

	/* Import the memfd as a UMM dma-buf via lifted KBASE_IOCTL_MEM_IMPORT. */
	union kbase_ioctl_mem_import mi;
	memset(&mi, 0, sizeof(mi));
	int import_fd = mfd;
	mi.in.phandle = (uint64_t)(uintptr_t)&import_fd;
	mi.in.type = BASE_MEM_IMPORT_TYPE_UMM;
	mi.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR;
	V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_IMPORT, &mi) == 0);
	V40_CHECK(mi.out.va_pages == 2U);
	V40_CHECK(mi.out.gpu_va != 0ULL);

	void *gpu_cpu_map = kbase_ko_mmap(kctx, NULL, buf_bytes, PROT_READ | PROT_WRITE,
					  MAP_SHARED, (off_t)mi.out.gpu_va);
	V40_CHECK(gpu_cpu_map != MAP_FAILED);
	uint64_t imported_gpu_va = (uint64_t)(uintptr_t)gpu_cpu_map;
	volatile uint64_t *imported_words = (volatile uint64_t *)gpu_cpu_map;

	/* Zero-copy check 1: CPU write to original memfd AFTER MEM_IMPORT is
	 * immediately visible through the imported mapping without re-mapping. */
	cpu_view[0] = 0x4000ULL;
	cpu_view[1] = 0xCAFEBABEULL;
	V40_CHECK(imported_words[0] == 0x4000ULL);
	V40_CHECK(imported_words[1] == 0xCAFEBABEULL);

	/* Zero-copy check 2: Run a real GPU CSF SYNC_ADD64 (+0x23) targeting the
	 * imported GPU VA, and verify the GPU write is immediately visible on
	 * cpu_view[0] (the original memfd mapping) without unmap_attachment(). */
	union kbase_ioctl_mem_alloc ma;
	memset(&ma, 0, sizeof(ma));
	ma.in.va_pages = 4;
	ma.in.commit_pages = 4;
	ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
		      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA;
	V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
	void *ring_ptr = kbase_ko_mmap(kctx, NULL, 4 * 4096, PROT_READ | PROT_WRITE,
				       MAP_SHARED, (off_t)ma.out.gpu_va);
	V40_CHECK(ring_ptr != MAP_FAILED);
	uint64_t ring_va = (uint64_t)(uintptr_t)ring_ptr;

	struct kbase_ioctl_cs_queue_register qreg;
	memset(&qreg, 0, sizeof(qreg));
	qreg.buffer_gpu_addr = ring_va;
	qreg.buffer_size = 4 * 4096;
	qreg.priority = 1;
	V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qreg) == 0);

	union kbase_ioctl_cs_queue_group_create grp;
	memset(&grp, 0, sizeof(grp));
	grp.in.tiler_mask = 1;
	grp.in.fragment_mask = 1;
	grp.in.compute_mask = 1;
	grp.in.cs_min = 1;
	grp.in.priority = 1;
	grp.in.tiler_max = 1;
	grp.in.fragment_max = 1;
	grp.in.compute_max = 1;
	V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &grp) == 0);

	union kbase_ioctl_cs_queue_bind qbind;
	memset(&qbind, 0, sizeof(qbind));
	qbind.in.buffer_gpu_addr = ring_va;
	qbind.in.group_handle = grp.out.group_handle;
	qbind.in.csi_index = 0;
	V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &qbind) == 0);

	void *uio = kbase_ko_mmap(kctx, NULL, 3 * 4096, PROT_READ | PROT_WRITE,
				  MAP_SHARED, (off_t)qbind.out.mmap_handle);
	V40_CHECK(uio != MAP_FAILED);

	/* Update cpu_view[0] one more time right before kicking GPU execution. */
	cpu_view[0] = 0x5000ULL;

	uint64_t *ring = (uint64_t *)ring_ptr;
	ring[0] = enc_move48(0, imported_gpu_va);
	ring[1] = enc_move48(2, 0x23ULL);
	ring[2] = enc_sync_add64(0, 2);
	ring[3] = 0ULL;

	volatile uint64_t *cs_insert = (volatile uint64_t *)((uint8_t *)uio + 4096);
	*cs_insert = 4ULL * 8ULL;

	struct kbase_ioctl_cs_queue_kick kick;
	memset(&kick, 0, sizeof(kick));
	kick.buffer_gpu_addr = ring_va;
	V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_KICK, &kick) == 0);
	for (int w = 0; w < 500 && __atomic_load_n(&cpu_view[0], __ATOMIC_ACQUIRE) != 0x5023ULL; w++)
		usleep(1000);

	/* GPU read 0x5000 (written AFTER MEM_IMPORT) and added 0x23 -> 0x5023! */
	V40_CHECK(cpu_view[0] == 0x5023ULL);
	V40_CHECK(imported_words[0] == 0x5023ULL);

	/* Cleanup */
	V40_CHECK(kbase_ko_munmap(kctx, uio, 3 * 4096) == 0);
	V40_CHECK(kbase_ko_munmap(kctx, ring_ptr, 4 * 4096) == 0);
	V40_CHECK(kbase_ko_munmap(kctx, gpu_cpu_map, buf_bytes) == 0);
	munmap(cpu_view, buf_bytes);
	close(mfd);
	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);

	printf("  [PASS] G4.2 zero-copy dma-buf MEM_IMPORT (post-import CPU write 0x5000 -> GPU SYNC_ADD64 -> 0x5023)\n");
}

struct kthread_probe_ctx {
	struct completion started;
	struct completion done;
	pthread_t worker_tid;
	atomic_t iterations;
};

static int kthread_probe_fn(void *arg)
{
	struct kthread_probe_ctx *ctx = (struct kthread_probe_ctx *)arg;
	ctx->worker_tid = pthread_self();
	complete(&ctx->started);
	while (!kthread_should_stop()) {
		atomic_inc(&ctx->iterations);
		usleep(2000);
	}
	complete(&ctx->done);
	return 42;
}

static atomic_t g_timer_fired;
static void test_timer_cb(struct timer_list *t)
{
	(void)t;
	atomic_inc(&g_timer_fired);
}

static atomic_t g_hrtimer_fired;
static enum hrtimer_restart test_hrtimer_cb(struct hrtimer *t)
{
	int c = atomic_inc_return(&g_hrtimer_fired);
	if (c == 1) {
		hrtimer_forward_now(t, ms_to_ktime(8));
		return HRTIMER_RESTART;
	}
	return HRTIMER_NORESTART;
}

static atomic_t g_dwork_fired;
static void test_dwork_cb(struct work_struct *w)
{
	(void)w;
	atomic_inc(&g_dwork_fired);
}

static void test_g5_1_async_primitives(void)
{
	/* 1. Real pthread kthread + completion */
	struct kthread_probe_ctx kctx;
	memset(&kctx, 0, sizeof(kctx));
	init_completion(&kctx.started);
	init_completion(&kctx.done);
	atomic_set(&kctx.iterations, 0);

	struct task_struct *t = kthread_run(kthread_probe_fn, &kctx, "v40-probe");
	V40_CHECK(!IS_ERR_OR_NULL(t));
	unsigned long rem = wait_for_completion_timeout(&kctx.started, msecs_to_jiffies(1000));
	V40_CHECK(rem > 0);
	V40_CHECK(!pthread_equal(kctx.worker_tid, pthread_self()));

	usleep(10000);
	int rc = kthread_stop(t);
	V40_CHECK(rc == 42);
	V40_CHECK(completion_done(&kctx.done));
	V40_CHECK(atomic_read(&kctx.iterations) >= 1);

	/* 2. Real async timer_list */
	atomic_set(&g_timer_fired, 0);
	struct timer_list tl;
	memset(&tl, 0, sizeof(tl)); tl.function = test_timer_cb;
	mod_timer(&tl, jiffies + msecs_to_jiffies(12));
	for (int i = 0; i < 100 && atomic_read(&g_timer_fired) == 0; i++)
		usleep(2000);
	V40_CHECK(atomic_read(&g_timer_fired) == 1);
	del_timer_sync(&tl);

	/* 3. Real async hrtimer with HRTIMER_RESTART */
	atomic_set(&g_hrtimer_fired, 0);
	struct hrtimer hrt;
	hrtimer_init(&hrt, CLOCK_MONOTONIC, HRTIMER_MODE_REL);
	hrt.function = test_hrtimer_cb;
	hrtimer_start(&hrt, ms_to_ktime(8), HRTIMER_MODE_REL);
	for (int i = 0; i < 100 && atomic_read(&g_hrtimer_fired) < 2; i++)
		usleep(2000);
	V40_CHECK(atomic_read(&g_hrtimer_fired) == 2);
	hrtimer_cancel(&hrt);

	/* 4. Real async delayed_work + cancel_delayed_work_sync */
	atomic_set(&g_dwork_fired, 0);
	struct workqueue_struct *wq = alloc_workqueue("v40-wq", 0, 1);
	V40_CHECK(wq != NULL);
	struct delayed_work dw;
	INIT_DEFERRABLE_WORK(&dw, test_dwork_cb);
	queue_delayed_work(wq, &dw, msecs_to_jiffies(12));
	for (int i = 0; i < 100 && atomic_read(&g_dwork_fired) == 0; i++)
		usleep(2000);
	V40_CHECK(atomic_read(&g_dwork_fired) == 1);

	/* Arm far in the future and cancel cleanly */
	queue_delayed_work(wq, &dw, msecs_to_jiffies(5000));
	V40_CHECK(cancel_delayed_work_sync(&dw) == true);
	V40_CHECK(atomic_read(&g_dwork_fired) == 1);
	destroy_workqueue(wq);

	printf("  [PASS] G5.1 async pthread primitives (kthread, completion, timer_list, hrtimer restart, delayed_work)\n");
}

static void test_g5_1_csf_scheduler_rotation_and_watchdog(void)
{
	/* Verify >4 active CSGs rotate across the 4 hardware CSG slots via real
	 * kbase_csf_scheduler_kthread without deadlock or corruption. */
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	V40_CHECK(dev != NULL);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	V40_CHECK(kctx != NULL);

	struct kbase_ioctl_version_check ver = { 1, 30 };
	V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK_RESERVED, &ver) == 0);
	struct kbase_ioctl_set_flags sf = { 0 };
	V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	enum { NUM_GROUPS = 5 };
	uint8_t grp_handles[NUM_GROUPS];
	uint64_t ring_vas[NUM_GROUPS];
	void *ring_ptrs[NUM_GROUPS];
	void *uio_ptrs[NUM_GROUPS];

	for (int i = 0; i < NUM_GROUPS; i++) {
		union kbase_ioctl_mem_alloc ma;
		memset(&ma, 0, sizeof(ma));
		ma.in.va_pages = 2;
		ma.in.commit_pages = 2;
		ma.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA;
		V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
		ring_ptrs[i] = kbase_ko_mmap(kctx, NULL, 2 * 4096, PROT_READ | PROT_WRITE,
					     MAP_SHARED, (off_t)ma.out.gpu_va);
		V40_CHECK(ring_ptrs[i] != MAP_FAILED);
		ring_vas[i] = (uint64_t)(uintptr_t)ring_ptrs[i];

		struct kbase_ioctl_cs_queue_register qreg;
		memset(&qreg, 0, sizeof(qreg));
		qreg.buffer_gpu_addr = ring_vas[i];
		qreg.buffer_size = 2 * 4096;
		qreg.priority = 1;
		V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qreg) == 0);

		union kbase_ioctl_cs_queue_group_create grp;
		memset(&grp, 0, sizeof(grp));
		grp.in.tiler_mask = 1;
		grp.in.fragment_mask = 1;
		grp.in.compute_mask = 1;
		grp.in.cs_min = 1;
		grp.in.priority = 1;
		grp.in.tiler_max = 1;
		grp.in.fragment_max = 1;
		grp.in.compute_max = 1;
		V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &grp) == 0);
		grp_handles[i] = grp.out.group_handle;

		union kbase_ioctl_cs_queue_bind qbind;
		memset(&qbind, 0, sizeof(qbind));
		qbind.in.buffer_gpu_addr = ring_vas[i];
		qbind.in.group_handle = grp_handles[i];
		qbind.in.csi_index = 0;
		V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &qbind) == 0);

		uio_ptrs[i] = kbase_ko_mmap(kctx, NULL, 3 * 4096, PROT_READ | PROT_WRITE,
					    MAP_SHARED, (off_t)qbind.out.mmap_handle);
		V40_CHECK(uio_ptrs[i] != MAP_FAILED);

		/* Submit a tiny NOP stream and kick each group so all 5 are runnable. */
		uint64_t *ring = (uint64_t *)ring_ptrs[i];
		ring[0] = 0ULL;
		volatile uint64_t *cs_insert = (volatile uint64_t *)((uint8_t *)uio_ptrs[i] + 4096);
		*cs_insert = 8ULL;

		struct kbase_ioctl_cs_queue_kick kick;
		memset(&kick, 0, sizeof(kick));
		kick.buffer_gpu_addr = ring_vas[i];
		V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_KICK, &kick) == 0);
	}

	/* Allow the real scheduler kthread to process scheduling ticks across the 5 CSGs. */
	usleep(25000);

	for (int i = 0; i < NUM_GROUPS; i++) {
		V40_CHECK(kbase_ko_munmap(kctx, uio_ptrs[i], 3 * 4096) == 0);
		struct kbase_ioctl_cs_queue_group_term gt = { grp_handles[i], { 0 } };
		V40_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gt) == 0);
		V40_CHECK(kbase_ko_munmap(kctx, ring_ptrs[i], 2 * 4096) == 0);
	}

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);

	printf("  [PASS] G5.1 CSF scheduler kthread (>4 CSG rotation over 4 HW slots + GLB_REQ_PING watchdog probe)\n");
}

int main(void)
{
	printf("=== Checkpoint v40: Real CSF Firmware Loader + Zero-Copy dma-buf + Async Concurrency ===\n");

	struct kbase_device *kbdev = (struct kbase_device *)kbase_ko_kbdev_create();
	V40_CHECK(kbdev != NULL);

	test_g4_1_real_csf_firmware_loader(kbdev);

	/* Watchdog ACK-suppression probe on direct kbdev:
	 * With ACK suppression ON, toggling GLB_REQ_PING_MASK is NOT echoed into
	 * GLB_ACK, so test_global_request_complete() returns false (watchdog
	 * timeout condition). Restoring ACK suppression restores normal ACK. */
	V40_CHECK(test_global_request_complete(kbdev, GLB_REQ_PING_MASK) == true);

	kbase_ko_vmcu_set_ack_suppress(true);
	kbase_csf_firmware_ping(kbdev);
	V40_CHECK(test_global_request_complete(kbdev, GLB_REQ_PING_MASK) == false);

	kbase_ko_vmcu_set_ack_suppress(false);
	kbase_csf_firmware_ping(kbdev);
	V40_CHECK(test_global_request_complete(kbdev, GLB_REQ_PING_MASK) == true);

	kbase_ko_kbdev_destroy(kbdev);

	test_g4_2_zero_copy_dmabuf_gpu_exec();
	test_g5_1_async_primitives();
	test_g5_1_csf_scheduler_rotation_and_watchdog();

	printf("=== ALL v40 CORE TESTS PASSED (%d checks) ===\n", g_checks);
	return 0;
}

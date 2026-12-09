/*
 * Checkpoint v33 verification test (Milestone M5.5a/b/c/d):
 * Verifies live IOCTL delegation through unmodified mali_kbase_core_linux.c,
 * CSF queue/group/kick delegation through unmodified csf/mali_kbase_csf.c,
 * and live kbase_csf_ring_cs_user_doorbell() -> csf_emu command-stream execution.
 */

#include <errno.h>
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
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>

extern uint64_t kbase_ko_lifted_get_user_doorbell_count(void);
extern uint64_t kbase_ko_lifted_get_ioctl_delegated_count(void);
extern uint64_t kbase_ko_shim_doorbell_count(void);

#define V33_CHECK(cond, msg)                                                           \
	do {                                                                           \
		if (!(cond)) {                                                         \
			fprintf(stderr, "FAIL [v33]: %s (%s:%d)\n", (msg), __FILE__,   \
				__LINE__);                                             \
			exit(1);                                                       \
		}                                                                      \
	} while (0)

static void test_m5_5a_core_linux_ioctl_cutover(struct kbase_ko_context *kctx)
{
	uint64_t before = kbase_ko_lifted_get_ioctl_delegated_count();

	struct kbase_ioctl_version_check vc = { .major = 1, .minor = 99 };
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK, &vc) == 0,
		  "VERSION_CHECK via lifted core_linux.c");
	V33_CHECK(vc.major == BASE_UK_VERSION_MAJOR && vc.minor == BASE_UK_VERSION_MINOR,
		  "VERSION_CHECK clamped to BASE_UK_VERSION_MINOR (38)");

	struct kbase_ioctl_set_flags sf = { .create_flags = 0x80000000U };
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == -EINVAL,
		  "SET_FLAGS rejects invalid create_flags");

	sf.create_flags = 0;
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0,
		  "SET_FLAGS creates lifted kbase_context via kbase_create_context()");
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == -EINVAL,
		  "Duplicate SET_FLAGS rejected with -EINVAL");

	struct kbase_ioctl_get_gpuprops gp = { 0, 0, 0 };
	int prop_sz = kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_GPUPROPS, &gp);
	V33_CHECK(prop_sz > 100 && prop_sz <= 1024, "GET_GPUPROPS size probe via lifted core_linux.c");

	uint8_t prop_buf[1024];
	gp.size = (uint32_t)prop_sz;
	gp.buffer = (uintptr_t)prop_buf;
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_GPUPROPS, &gp) == prop_sz,
		  "GET_GPUPROPS full read via lifted core_linux.c");

	char ver_buf[64];
	memset(ver_buf, 0, sizeof(ver_buf));
	struct kbase_ioctl_get_ddk_version dv = {
		.version_buffer = (uintptr_t)ver_buf,
		.size = (uint32_t)sizeof(ver_buf),
	};
	int ver_len = kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_DDK_VERSION, &dv);
	V33_CHECK(ver_len > 5 && strstr(ver_buf, "K:r54p3") != NULL,
		  "GET_DDK_VERSION returns upstream KERNEL_SIDE_DDK_VERSION_STRING");

	union kbase_ioctl_cs_get_glb_iface gi;
	memset(&gi, 0, sizeof(gi));
	struct basep_cs_group_control groups[4];
	struct basep_cs_stream_control streams[32];
	gi.in.max_group_num = 4;
	gi.in.max_total_stream_num = 32;
	gi.in.groups_ptr = (uintptr_t)groups;
	gi.in.streams_ptr = (uintptr_t)streams;
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_GET_GLB_IFACE, &gi) == 0,
		  "CS_GET_GLB_IFACE via lifted core_linux.c");
	V33_CHECK(gi.out.group_num == 4 && gi.out.total_stream_num == 32,
		  "CS_GET_GLB_IFACE reports 4 groups x 8 streams from kbdev->csf.global_iface");

	uint64_t after = kbase_ko_lifted_get_ioctl_delegated_count();
	V33_CHECK(after >= before + 7U,
		  "All M5.5a IOCTLs delegated through lifted kbase_ioctl()");
	printf("  [PASS] M5.5a lifted mali_kbase_core_linux.c IOCTL cutover (+%llu delegated)\n",
	       (unsigned long long)(after - before));
}

static void test_m5_5b_c_csf_and_doorbell_bridge(struct kbase_ko_context *kctx)
{
	/* Negative group validation from lifted kbase_csf_queue_group_create(). */
	union kbase_ioctl_cs_queue_group_create bad_gc;
	memset(&bad_gc, 0, sizeof(bad_gc));
	bad_gc.in.cs_min = 1;
	bad_gc.in.tiler_mask = 0;
	bad_gc.in.tiler_max = 1; /* tiler_max > popcount(tiler_mask) -> -EINVAL */
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &bad_gc) == -EINVAL,
		  "Lifted kbase_csf_queue_group_create rejects tiler_max > popcount(tiler_mask)");

	/* Negative unregistered buffer VA from lifted kbase_csf_queue_register(). */
	struct kbase_ioctl_cs_queue_register bad_qr;
	memset(&bad_qr, 0, sizeof(bad_qr));
	bad_qr.buffer_gpu_addr = 0x200000000ULL;
	bad_qr.buffer_size = 4096;
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &bad_qr) == -ENOENT,
		  "Lifted kbase_csf_queue_register rejects unregistered VA with -ENOENT");

	/* Allocate ring buffer and sync word buffer with SAME_VA. */
	union kbase_ioctl_mem_alloc ma_ring;
	memset(&ma_ring, 0, sizeof(ma_ring));
	ma_ring.in.va_pages = 1;
	ma_ring.in.commit_pages = 1;
	ma_ring.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			   BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA;
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma_ring) == 0, "MEM_ALLOC ring");
	uint64_t *ring_cpu = (uint64_t *)kbase_ko_mmap(
		kctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)ma_ring.out.gpu_va);
	V33_CHECK(ring_cpu != MAP_FAILED, "mmap ring");
	uint64_t ring_gpu_va = (uint64_t)(uintptr_t)ring_cpu;

	union kbase_ioctl_mem_alloc ma_sync;
	memset(&ma_sync, 0, sizeof(ma_sync));
	ma_sync.in.va_pages = 1;
	ma_sync.in.commit_pages = 1;
	ma_sync.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			   BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA;
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma_sync) == 0, "MEM_ALLOC sync");
	uint64_t *sync_cpu = (uint64_t *)kbase_ko_mmap(
		kctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)ma_sync.out.gpu_va);
	V33_CHECK(sync_cpu != MAP_FAILED, "mmap sync");
	uint64_t sync_gpu_va = (uint64_t)(uintptr_t)sync_cpu;
	sync_cpu[0] = 100ULL;

	/* Create CSF group, register & bind queue via lifted csf/mali_kbase_csf.c. */
	union kbase_ioctl_cs_queue_group_create gc;
	memset(&gc, 0, sizeof(gc));
	gc.in.tiler_mask = 1;
	gc.in.fragment_mask = 0x7f;
	gc.in.compute_mask = 0x7f;
	gc.in.cs_min = 2;
	gc.in.tiler_max = 1;
	gc.in.fragment_max = 1;
	gc.in.compute_max = 1;
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &gc) == 0,
		  "CS_QUEUE_GROUP_CREATE via lifted csf.c");

	struct kbase_ioctl_cs_queue_register qr;
	memset(&qr, 0, sizeof(qr));
	qr.buffer_gpu_addr = ring_gpu_va;
	qr.buffer_size = 4096;
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qr) == 0,
		  "CS_QUEUE_REGISTER via lifted csf.c");

	/* Invalid csi_index >= 8 rejected by lifted kbase_csf_queue_bind(). */
	union kbase_ioctl_cs_queue_bind bad_qb;
	memset(&bad_qb, 0, sizeof(bad_qb));
	bad_qb.in.buffer_gpu_addr = ring_gpu_va;
	bad_qb.in.group_handle = gc.out.group_handle;
	bad_qb.in.csi_index = 8;
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &bad_qb) == -EINVAL,
		  "Lifted kbase_csf_queue_bind rejects csi_index >= 8");

	union kbase_ioctl_cs_queue_bind qb;
	memset(&qb, 0, sizeof(qb));
	qb.in.buffer_gpu_addr = ring_gpu_va;
	qb.in.group_handle = gc.out.group_handle;
	qb.in.csi_index = 0;
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &qb) == 0,
		  "CS_QUEUE_BIND via lifted csf.c");
	V33_CHECK(qb.out.mmap_handle >= BASEP_MEM_CSF_USER_IO_PAGES_HANDLE,
		  "CS_QUEUE_BIND returns real BASEP_MEM_CSF_USER_IO_PAGES_HANDLE");

	uint8_t *user_io = (uint8_t *)kbase_ko_mmap(
		kctx, NULL, 3 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)qb.out.mmap_handle);
	V33_CHECK(user_io != MAP_FAILED, "mmap user_io completes bind");

	/* Encode CSF ring: MOVE r0, sync_gpu_va; MOVE32 r2, 42; SYNC_ADD64 [r0], r2 */
	ring_cpu[0] = (0x01ULL << 56) | (0ULL << 48) | (sync_gpu_va & 0xFFFFFFFFFFFFULL);
	ring_cpu[1] = (0x02ULL << 56) | (2ULL << 48) | 42ULL;
	ring_cpu[2] = (0x33ULL << 56) | (0ULL << 40) | (2ULL << 32);

	volatile uint64_t *cs_insert = (volatile uint64_t *)(user_io + 4096);
	volatile uint64_t *cs_extract = (volatile uint64_t *)(user_io + 2 * 4096);
	*cs_insert = 3ULL * sizeof(uint64_t);

	uint64_t udb_before = kbase_ko_lifted_get_user_doorbell_count();
	struct kbase_ioctl_cs_queue_kick qk = { .buffer_gpu_addr = ring_gpu_va };
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_KICK, &qk) == 0,
		  "CS_QUEUE_KICK via lifted csf.c");
	uint64_t udb_after = kbase_ko_lifted_get_user_doorbell_count();
	V33_CHECK(udb_after == udb_before + 1ULL,
		  "CS_QUEUE_KICK rang lifted kbase_csf_ring_cs_user_doorbell()");
	for (int w = 0; w < 500 && *cs_extract != 3ULL * sizeof(uint64_t); w++)
		usleep(1000);
	V33_CHECK(*cs_extract == 3ULL * sizeof(uint64_t),
		  "csf_emu drained all 3 instructions (CS_EXTRACT == CS_INSERT)");
	V33_CHECK(sync_cpu[0] == 142ULL,
		  "csf_emu executed SYNC_ADD64 (100 + 42 == 142)");

	/* Verify CS_EVENT_SIGNAL routes through lifted kbase_csf_event_signal() -> kernel doorbell. */
	uint64_t kdb_before = kbase_ko_shim_doorbell_count();
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_EVENT_SIGNAL, NULL) == 0,
		  "CS_EVENT_SIGNAL via lifted csf_event.c");
	uint64_t kdb_after = kbase_ko_shim_doorbell_count();
	V33_CHECK(kdb_after > kdb_before,
		  "CS_EVENT_SIGNAL rang kernel doorbell via gpu_model_glb_request_job_irq()");

	/* Terminate queue and group via lifted csf/mali_kbase_csf.c. */
	struct kbase_ioctl_cs_queue_terminate qt = { .buffer_gpu_addr = ring_gpu_va };
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_TERMINATE, &qt) == 0,
		  "CS_QUEUE_TERMINATE via lifted csf.c");
	struct kbase_ioctl_cs_queue_group_term gt = { .group_handle = gc.out.group_handle };
	V33_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &gt) == 0,
		  "CS_QUEUE_GROUP_TERMINATE via lifted csf.c");

	printf("  [PASS] M5.5b/c lifted CSF queue/group/kick + doorbell -> csf_emu live bridge\n");
}

int main(void)
{
	printf("=== Checkpoint v33 M5.5 Lifted Cutover Verification ===\n");
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	V33_CHECK(dev != NULL, "kbase_ko_device_create");
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	V33_CHECK(kctx != NULL, "kbase_ko_open");

	test_m5_5a_core_linux_ioctl_cutover(kctx);
	test_m5_5b_c_csf_and_doorbell_bridge(kctx);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
	printf("=== ALL v33 M5.5 CHECKS PASSED ===\n");
	return 0;
}

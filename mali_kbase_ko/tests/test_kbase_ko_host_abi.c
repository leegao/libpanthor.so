#include "kbase_ko_host_abi.h"
#include "mali_kbase.h"
#include "mali_kbase_cache_policy.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mali_kbase.h>
#include <mmu/mali_kbase_mmu.h>
#include <mmu/mali_kbase_mmu_internal.h>
#include <gpu/mali_kbase_gpu_fault.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include <unistd.h>
#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <gpu/arm/midgard/csf/mali_base_csf_kernel.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_mem_flags.h>

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		exit(1); \
	} \
} while (0)

static uint64_t enc_move48(uint8_t dst, uint64_t imm48)
{
	return (1ULL << 56) | ((uint64_t)dst << 48) | (imm48 & 0xFFFFFFFFFFFFULL);
}

static uint64_t enc_load_multiple(uint8_t base_reg, uint8_t addr_reg, uint16_t mask, int16_t off)
{
	return (0x14ULL << 56) | ((uint64_t)base_reg << 48) | ((uint64_t)addr_reg << 40) |
	       ((uint64_t)mask << 16) | (uint16_t)off;
}

static uint64_t enc_sync_add64(uint8_t addr_reg, uint8_t val_reg)
{
	return (0x33ULL << 56) | ((uint64_t)addr_reg << 40) | ((uint64_t)val_reg << 32) | 1ULL;
}

static uint64_t enc_sync_wait64_ge(uint8_t addr_reg, uint8_t val_reg)
{
	/* cond=5 (GE) at bits [18:16] or [3:0] per genxml: cond is bits 0..3 for sync_wait64 */
	return (53ULL << 56) | ((uint64_t)addr_reg << 40) | ((uint64_t)val_reg << 32) | (5ULL << 28);
}


static uint32_t g_mmu_tlb_flushes = 0;
static void test_mmu_flush_tlb(void *ctx, void *as_handle)
{
	(void)ctx;
	(void)as_handle;
	g_mmu_tlb_flushes++;
}

static uint32_t g_domain4_compute_calls = 0;
static uint64_t g_domain4_last_spd_va = 0;
static void test_domain4_on_compute(void *ctx, const MaliCsfGpuRunInfo *info)
{
	(void)ctx;
	g_domain4_compute_calls++;
	if (info) g_domain4_last_spd_va = info->spd_va;
}

int main(void)
{
	struct kbase_ko_host_abi abi = kbase_ko_host_abi_default();
	abi.exec.on_compute = test_domain4_on_compute;
	abi.mmu.flush_tlb = test_mmu_flush_tlb;
	/* M4.1 unmodified upstream mali_kbase_cache_policy.c */
	CHECK((kbase_cache_enabled((u32)BASE_MEM_CACHED_CPU, 1) & (KBASE_REG_CPU_CACHED | KBASE_REG_GPU_CACHED)) == (KBASE_REG_CPU_CACHED | KBASE_REG_GPU_CACHED));
	CHECK((kbase_cache_enabled((u32)BASE_MEM_UNCACHED_GPU, 1) & KBASE_REG_GPU_CACHED) == 0);
	CHECK(abi.abi_version == KBASE_KO_HOST_ABI_VERSION);
	CHECK(abi.os.alloc_pages != NULL);
	CHECK(abi.mmu.create_as != NULL);
	CHECK(abi.csf.exec_queue != NULL);

	struct kbase_ko_device *dev = kbase_ko_device_create(&abi);
	CHECK(dev != NULL);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	CHECK(kctx != NULL);

	/* 1. Allocate SAME_VA ring buffer + sync buffer + pointer table */
	union kbase_ioctl_mem_alloc ma_ring;
	memset(&ma_ring, 0, sizeof(ma_ring));
	ma_ring.in.va_pages = 1;
	ma_ring.in.commit_pages = 1;
	ma_ring.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			   BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma_ring) == 0);
	uint64_t *ring_cpu = (uint64_t *)kbase_ko_mmap(
		kctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)ma_ring.out.gpu_va);
	CHECK(ring_cpu != MAP_FAILED);
	uint64_t ring_gpu_va = (uint64_t)(uintptr_t)ring_cpu;

	union kbase_ioctl_mem_alloc ma_sync;
	memset(&ma_sync, 0, sizeof(ma_sync));
	ma_sync.in.va_pages = 1;
	ma_sync.in.commit_pages = 1;
	ma_sync.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			   BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_SAME_VA |
			   BASE_MEM_CSF_EVENT;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma_sync) == 0);
	uint64_t *sync_cpu = (uint64_t *)kbase_ko_mmap(
		kctx, NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)ma_sync.out.gpu_va);
	CHECK(sync_cpu != MAP_FAILED);
	uint64_t sync_gpu_va = (uint64_t)(uintptr_t)sync_cpu;

	/* Store sync_gpu_va + 0x10 inside sync_cpu[0] to exercise LOAD_MULTIPLE! */
	sync_cpu[0] = sync_gpu_va + 0x10ULL;
	sync_cpu[2] = 0; /* target at sync_gpu_va + 0x10 */
	sync_cpu[4] = 0; /* KCPU CQS target at sync_gpu_va + 0x20 */

	/* 2. Create CSF group, register & bind queue, map user-IO pages */
	union kbase_ioctl_cs_queue_group_create_1_6 gc;
	memset(&gc, 0, sizeof(gc));
	gc.in.compute_mask = 0x7f;
	gc.in.cs_min = 1;
	gc.in.compute_max = 1;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6, &gc) == 0);

	struct kbase_ioctl_cs_queue_register qr;
	memset(&qr, 0, sizeof(qr));
	qr.buffer_gpu_addr = ring_gpu_va;
	qr.buffer_size = 4096;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_REGISTER, &qr) == 0);

	union kbase_ioctl_cs_queue_bind qb;
	memset(&qb, 0, sizeof(qb));
	qb.in.buffer_gpu_addr = ring_gpu_va;
	qb.in.group_handle = gc.out.group_handle;
	qb.in.csi_index = 0;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_BIND, &qb) == 0);
	CHECK(qb.out.mmap_handle >= BASEP_MEM_CSF_USER_IO_PAGES_HANDLE);

	uint8_t *user_io = (uint8_t *)kbase_ko_mmap(
		kctx, NULL, 3 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (off_t)qb.out.mmap_handle);
	CHECK(user_io != MAP_FAILED);

	volatile uint64_t *p_insert = (volatile uint64_t *)(user_io + 4096);
	volatile uint64_t *p_extract = (volatile uint64_t *)(user_io + 8192);

	/* 3. Emit CSF ring: MOVE48 r90, sync_gpu_va; LOAD_MULTIPLE r66..r67, [r90];
	 *    MOVE48 r68, 7; SYNC_ADD64 [r66], r68 (increments sync_cpu[2] by 7!) */
	ring_cpu[0] = enc_move48(0x5a, sync_gpu_va);
	ring_cpu[1] = enc_load_multiple(0x42, 0x5a, 0x0003, 0);
	ring_cpu[2] = enc_move48(0x44, 7ULL);
	ring_cpu[3] = enc_move48(16, sync_gpu_va);
	ring_cpu[4] = (4ULL << 56) | 2ULL; /* RUN_COMPUTE */
	ring_cpu[5] = enc_sync_add64(0x42, 0x44);
	*p_insert = 48ULL;

	struct kbase_ioctl_cs_queue_kick qk = { .buffer_gpu_addr = ring_gpu_va };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_CS_QUEUE_KICK, &qk) == 0);
	for (int w = 0; w < 500 && *p_extract != 48ULL; w++)
		usleep(1000);
	CHECK(*p_extract == 48ULL);
	CHECK(g_domain4_compute_calls == 1);
	CHECK(g_domain4_last_spd_va == sync_gpu_va);
	CHECK(sync_cpu[2] == 7ULL);

	/* 4. Exercise KCPU queue CQS_SET_OPERATION (64-bit ADD +42) */
	struct kbase_ioctl_kcpu_queue_new kn = { 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_CREATE, &kn) == 0);

	struct base_cqs_set_operation_info cqs_obj;
	memset(&cqs_obj, 0, sizeof(cqs_obj));
	cqs_obj.addr = sync_gpu_va + 0x20ULL;
	cqs_obj.val = 42ULL;
	cqs_obj.operation = BASEP_CQS_SET_OPERATION_ADD;
	cqs_obj.data_type = BASEP_CQS_DATA_TYPE_U64;

	struct base_kcpu_command kcmd;
	memset(&kcmd, 0, sizeof(kcmd));
	kcmd.type = BASE_KCPU_COMMAND_TYPE_CQS_SET_OPERATION;
	kcmd.info.cqs_set_operation.objs = (uintptr_t)&cqs_obj;
	kcmd.info.cqs_set_operation.nr_objs = 1;

	struct kbase_ioctl_kcpu_queue_enqueue ke;
	memset(&ke, 0, sizeof(ke));
	ke.addr = (uintptr_t)&kcmd;
	ke.nr_commands = 1;
	ke.id = kn.id;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &ke) == 0);
	CHECK(sync_cpu[4] == 42ULL);

	struct kbase_ko_stats st;
	kbase_ko_device_get_stats(dev, &st);
	CHECK(st.mem_allocs == 2);
	CHECK(g_mmu_tlb_flushes >= 2);
	CHECK(st.csf_kicks == 1);
	CHECK(st.csf_sync_ops == 1);
	CHECK(st.kcpu_cqs_ops == 1);

	/* Verify Wave-4 unmodified mmu/backend/mali_kbase_mmu_csf.c & fault decoders */
	{
		struct kbase_mmu_table mmut;
		struct kbase_mmu_setup setup;
		memset(&mmut, 0, sizeof(mmut));
		memset(&setup, 0, sizeof(setup));
		mmut.pgd = 0x123456000ULL;
		kbase_mmu_get_as_setup(&mmut, &setup);
		CHECK(setup.transtab == 0x123456000ULL);
		CHECK(setup.memattr != 0ULL);
		CHECK(setup.transcfg == AS_TRANSCFG_MODE_SET(0ULL, AS_TRANSCFG_MODE_AARCH64_4K));
		const char *ex = kbase_gpu_exception_name(GPU_FAULTSTATUS_EXCEPTION_TYPE_GPU_BUS_FAULT);
		CHECK(ex != NULL && strcmp(ex, "GPU_BUS_FAULT") == 0);
		struct kbase_device dummy_dev;
		memset(&dummy_dev, 0, sizeof(dummy_dev));
		#ifdef MALI_KBASE_VARIANT_VX504X08X
		const char *acc = kbase_gpu_access_type_name(AS_FAULTSTATUS_ACCESS_TYPE_READ << 8);
#else
		const char *acc = kbase_gpu_access_type_name(&dummy_dev, AS_FAULTSTATUS_ACCESS_TYPE_READ << 8);
#endif
		CHECK(acc != NULL && strcmp(acc, "READ") == 0);
		CHECK(kbase_mmu_as_init(&dummy_dev, 1) == 0);
		CHECK(dummy_dev.as[1].number == 1);
	}

	/* Keep enc_sync_wait64_ge referenced for static cleanliness */
	CHECK(enc_sync_wait64_ge(0x42, 0x44) != 0);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
	printf("PASS: test_kbase_ko_host_abi (4-domain ABI, CSF LOAD_MULTIPLE+SYNC_ADD64, KCPU CQS)\n");
	return 0;
}

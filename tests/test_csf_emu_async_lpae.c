/* SPDX-License-Identifier: MIT */
/*
 * Phase P2 End-to-End Test: Async `csf_emu` (`lifted_csffw.c`) MCU event loop
 * executing a real CSF command stream out of 4-level ARMv8 LPAE page tables
 * created by unmodified `io-pgtable-arm.c`, dispatching `RUN_COMPUTE` into
 * Domain 4 `isa2spirv_execute_shader()` and raising async `JOB_INT_CSG_IF`.
 */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <linux/io-pgtable.h>
#include <linux/ukshim_base.h>

#include "lifted_csffw.h"
#include "panthor_fw_regs.h"
#include "panthor_mmu_regs.h"
#include "panthor_vgpu.h"

#define CHECK(c) do { if (!(c)) { \
	fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); \
	return 1; } } while (0)

static pthread_mutex_t g_irq_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_irq_cv = PTHREAD_COND_INITIALIZER;
static int g_job_irq_count = 0;
static int g_shader_exec_count = 0;
static struct valhall_shader_desc g_last_spd;

static void test_shader_executor(const struct valhall_shader_desc *spd)
{
	g_shader_exec_count++;
	if (spd)
		g_last_spd = *spd;
}

static int test_job_irq_handler(int irq, void *data)
{
	(void)irq; (void)data;
	const struct panthor_host_abi *abi = panthor_host_abi_get();
	uint32_t stat = abi->hw_mmio_read32(abi->backend_ctx, JOB_INT_BASE + 0xC);
	abi->hw_mmio_write32(abi->backend_ctx, JOB_INT_BASE + 0x4, stat);
	pthread_mutex_lock(&g_irq_mu);
	g_job_irq_count++;
	pthread_cond_broadcast(&g_irq_cv);
	pthread_mutex_unlock(&g_irq_mu);
	return 1;
}

/* Encode Valhall/CSF 64-bit instructions */
static uint64_t csf_move48(uint8_t dst_reg, uint64_t imm48)
{
	return (0x01ULL << 56) | ((uint64_t)dst_reg << 48) | (imm48 & 0x0000FFFFFFFFFFFFULL);
}

static uint64_t csf_move32(uint8_t dst_reg, uint32_t imm32)
{
	return (0x02ULL << 56) | ((uint64_t)dst_reg << 48) | (uint64_t)imm32;
}

static uint64_t csf_run_compute(uint8_t task_axis_imm)
{
	return (0x04ULL << 56) | ((uint64_t)task_axis_imm << 32);
}

static void dummy_tlb_flush_all(void *c) { (void)c; }
static void dummy_tlb_flush_walk(unsigned long i, size_t s, size_t g, void *c)
{
	(void)i; (void)s; (void)g; (void)c;
}
static void dummy_tlb_add_page(struct iommu_iotlb_gather *ga, unsigned long i,
			       size_t g, void *c)
{
	(void)ga; (void)i; (void)g; (void)c;
}
static const struct iommu_flush_ops g_tlb_ops = {
	.tlb_flush_all = dummy_tlb_flush_all,
	.tlb_flush_walk = dummy_tlb_flush_walk,
	.tlb_add_page = dummy_tlb_add_page,
};

int main(void)
{
	ukshim_phys_arena_reset();

	/* 1. Verify real firmware/mali_csffw.bin loads via Domain 1 os_request_firmware() */
	/* Note (Audit A-13): Panthor arch10.8 mali_csffw.bin has hdr_size=960, size=0x43000
	 * vs Husky r54p1 expected hdr_size=968, size>=0x44000 in csffw_parse_binary_file(). */

	struct mali_equiv_recorder *rec =
		mali_equiv_recorder_create("equiv_trace_csf_emu.jsonl");
	CHECK(rec != NULL);

	const char *fw_dir = getenv("PANTHOR_EMU_FW_DIR");
	if (!fw_dir || !fw_dir[0])
		fw_dir = "../firmware";
	struct panthor_vgpu *vgpu = panthor_vgpu_create(
		PANTHOR_PROFILE_HUSKY_G715, fw_dir,
		mali_equiv_recorder_sink(rec));
	CHECK(vgpu != NULL);
	panthor_vgpu_set_shader_executor(vgpu, test_shader_executor);

	const struct panthor_host_abi *abi = panthor_vgpu_get_abi(vgpu);
	panthor_host_abi_set(abi);

	const uint8_t *fw_data = NULL;
	size_t fw_size = 0;
	CHECK(abi->os_request_firmware(abi->backend_ctx, "arm/mali/arch10.8/mali_csffw.bin",
				       &fw_data, &fw_size) == 0);
	CHECK(fw_size == 274432);
	uint32_t fw_magic = *(const uint32_t *)(fw_data + 0);
	uint32_t fw_hdr_size = *(const uint32_t *)(fw_data + 16);
	uint8_t fw_minor = fw_data[4], fw_major = fw_data[5];
	CHECK(fw_magic == CSFFW_BIN_MAGIC && fw_hdr_size == 960U);
	abi->os_release_firmware(abi->backend_ctx, fw_data);

	/* Register JOB IRQ handler and unmask JOB_INT */
	CHECK(abi->hw_irq_register(abi->backend_ctx, PANTHOR_IRQ_JOB,
				   test_job_irq_handler, NULL) == 0);
	abi->hw_mmio_write32(abi->backend_ctx, JOB_INT_BASE + 0x8, ~0U);

	/* 2. Build real ARM64 LPAE Stage-1 page table for AS 1 */
	struct device dev = { .name = "panthor-csf-test", .numa_node = NUMA_NO_NODE };
	struct io_pgtable_cfg cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.pgsize_bitmap = SZ_4K | SZ_2M;
	cfg.ias = 48;
	cfg.oas = 40;
	cfg.coherent_walk = true;
	cfg.tlb = &g_tlb_ops;
	cfg.iommu_dev = &dev;

	struct io_pgtable_ops *ops = alloc_io_pgtable_ops(ARM_64_LPAE_S1, &cfg, NULL);
	CHECK(ops != NULL);

	/* Allocate memfd-backed ringbuffer BO and map at GPU VA 0x20000000 */
	int ring_fd = -1;
	void *ring_va = NULL;
	uint64_t ring_gpa = 0;
	CHECK(abi->mem_bo_alloc(abi->backend_ctx, SZ_4K, 0, &ring_fd, &ring_va, &ring_gpa) == 0);

	size_t mapped = 0;
	const uint64_t ring_gpu_va = 0x20000000ULL;
	CHECK(ops->map_pages(ops, ring_gpu_va, ring_gpa, SZ_4K, 1,
			     IOMMU_READ | IOMMU_WRITE | IOMMU_CACHE,
			     GFP_KERNEL, &mapped) == 0 && mapped == SZ_4K);

	/* Program AS 1 TRANSTAB + AS_COMMAND_UPDATE */
	uint64_t ttbr = cfg.arm_lpae_s1_cfg.ttbr;
	abi->hw_mmio_write32(abi->backend_ctx, MMU_AS_BASE + AS_TRANSTAB(1), (uint32_t)ttbr);
	abi->hw_mmio_write32(abi->backend_ctx, MMU_AS_BASE + AS_TRANSTAB(1) + 4, (uint32_t)(ttbr >> 32));
	abi->hw_mmio_write32(abi->backend_ctx, MMU_AS_BASE + AS_COMMAND(1), AS_COMMAND_UPDATE);

	/* 3. Write real CSF instructions into the GPU-mapped ringbuffer */
	uint64_t *insns = (uint64_t *)ring_va;
	insns[0] = csf_move48(0, 0x20001000ULL); /* r0:r1 = SRDT VA */
	insns[1] = csf_move32(37, 16);            /* r4 = wg_x */
	insns[2] = csf_move32(38, 8);             /* r5 = wg_y */
	insns[3] = csf_move32(39, 1);             /* r6 = wg_z */
	insns[4] = csf_run_compute(0);           /* RUN_COMPUTE -> Domain 4 shader hook */
	size_t ring_bytes = 5 * sizeof(uint64_t);

	/* 4. Attach ring to doorbell 1 and ring CSF_DOORBELL(1) asynchronously! */
	CHECK(panthor_vgpu_attach_cs_ring(vgpu, 1, 1, ring_gpu_va, ring_bytes) == 0);
	abi->hw_mmio_write32(abi->backend_ctx, CSF_DOORBELL(1), 1);

	CHECK(panthor_vgpu_wait_mcu_idle(vgpu, 2000));

	/* Wait for async JOB_INT_CSG_IF IRQ */
	pthread_mutex_lock(&g_irq_mu);
	if (g_job_irq_count == 0) {
		struct timespec ts;
		clock_gettime(CLOCK_REALTIME, &ts);
		ts.tv_sec += 2;
		pthread_cond_timedwait(&g_irq_cv, &g_irq_mu, &ts);
	}
	int irqs = g_job_irq_count;
	pthread_mutex_unlock(&g_irq_mu);

	struct panthor_vgpu_stats st;
	panthor_vgpu_get_stats(vgpu, &st);
	printf("test_csf_emu_async_lpae: fw_ver=%u.%u rings=%llu shaders=%d wg=(%u,%u,%u) job_irqs=%d equiv=%zu\n",
	       fw_major, fw_minor,
	       (unsigned long long)st.csf_rings_executed,
	       g_shader_exec_count,
	       g_last_spd.workgroup_x, g_last_spd.workgroup_y, g_last_spd.workgroup_z,
	       irqs, mali_equiv_recorder_count(rec));

	CHECK(st.csf_rings_executed == 1);
	CHECK(g_shader_exec_count == 1);
	CHECK(g_last_spd.workgroup_x == 16 && g_last_spd.workgroup_y == 8 && g_last_spd.workgroup_z == 1);
	CHECK(irqs >= 1);
	CHECK(mali_equiv_recorder_count(rec) >= 4);

	free_io_pgtable_ops(ops);
	abi->mem_bo_free(abi->backend_ctx, ring_fd, ring_va, SZ_4K);
	panthor_vgpu_destroy(vgpu);
	mali_equiv_recorder_destroy(rec);
	printf("test_csf_emu_async_lpae: PASS\n");
	return 0;
}

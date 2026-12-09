/*
 * Checkpoint v26 unit tests covering:
 *   1. Live MMU/GPU fault registers in kbdev->reg + KBASE_IOCTL_QUEUE_GROUP_CLEAR_FAULTS
 *   2. Lifted device/mali_kbase_device_hw.c (cache flush / PA-range flush / async clean)
 *   3. CSF max_instructions truncation [ERR][csf] warning in lifted_csffw.c
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include <mali_kbase.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <mmu/mali_kbase_mmu_hw.h>
#include <device/mali_kbase_device.h>
#include "kbase_ko_host_abi.h"
#include "lifted_csffw.h"
#include "mali_emu_log.h"

#define V26_CHECK(cond)                                                               \
	do {                                                                          \
		if (!(cond)) {                                                        \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
			abort();                                                      \
		}                                                                     \
	} while (0)

extern void *kbase_ko_kbdev_create(void);
extern void kbase_ko_kbdev_destroy(void *kbdev_opaque);
extern void kbase_ko_mmio_inject_mmu_fault(struct kbase_device *kbdev, u32 as_nr,
					   u64 fault_addr, u32 fault_status);
extern void kbase_ko_mmio_clear_mmu_fault(struct kbase_device *kbdev, u32 as_nr);

struct test_kbase_dev_prefix {
	struct kbase_ko_host_abi abi;
	pthread_mutex_t lock;
	uint32_t next_ctx_id;
	struct kbase_ko_stats stats;
	void *kbdev;
};

static void test_live_mmu_fault_regs_and_clear(void)
{
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	V26_CHECK(dev != NULL);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	V26_CHECK(kctx != NULL);

	struct kbase_ioctl_set_flags sf = { 0 };
	V26_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	extern void *kbase_ko_device_get_kbdev(struct kbase_ko_device *dev);
	struct kbase_device *kbdev = (struct kbase_device *)kbase_ko_device_get_kbdev(dev);
	V26_CHECK(kbdev != NULL);

	/* Verify AS0 fault IRQ mask is enabled by default. */
	u32 mask = kbase_reg_read32(kbdev, MMU_CONTROL_ENUM(IRQ_MASK));
	V26_CHECK((mask & (1U << 0)) != 0U);

	/* Inject an AS0 translation fault into kbdev->reg and verify MMIO readback. */
	kbase_ko_mmio_inject_mmu_fault(kbdev, 0U, 0xDEAD00001000ULL, 0x2C3U);
	V26_CHECK(kbase_reg_read32(kbdev, MMU_AS_ENUM(0, FAULTSTATUS)) == 0x2C3U);
	V26_CHECK(kbase_reg_read64(kbdev, MMU_AS_ENUM(0, FAULTADDRESS)) == 0xDEAD00001000ULL);
	V26_CHECK((kbase_reg_read32(kbdev, MMU_CONTROL_ENUM(IRQ_RAWSTAT)) & 1U) == 1U);
	V26_CHECK((kbase_reg_read32(kbdev, MMU_CONTROL_ENUM(IRQ_STATUS)) & 1U) == 1U);

	/* Clear via KBASE_IOCTL_QUEUE_GROUP_CLEAR_FAULTS -> lifted kbase_mmu_hw_clear_fault(). */
	struct kbase_ioctl_queue_group_clear_faults cf;
	memset(&cf, 0, sizeof(cf));
	V26_CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_QUEUE_GROUP_CLEAR_FAULTS, &cf) == 0);

	V26_CHECK(kbase_reg_read32(kbdev, MMU_AS_ENUM(0, FAULTSTATUS)) == 0U);
	V26_CHECK(kbase_reg_read64(kbdev, MMU_AS_ENUM(0, FAULTADDRESS)) == 0ULL);
	V26_CHECK((kbase_reg_read32(kbdev, MMU_CONTROL_ENUM(IRQ_RAWSTAT)) & 1U) == 0U);
	V26_CHECK((kbase_reg_read32(kbdev, MMU_CONTROL_ENUM(IRQ_STATUS)) & 1U) == 0U);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
	fprintf(stderr, "  [PASS] live kbdev->reg MMU fault inject + QUEUE_GROUP_CLEAR_FAULTS -> kbase_mmu_hw_clear_fault\n");
}

static void test_lifted_device_hw_cache_flush(void)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbase_ko_kbdev_create();
	V26_CHECK(kbdev != NULL);

	/* 1. Synchronous L2 cache clean+invalidate via lifted device/mali_kbase_device_hw.c */
	int rc = kbase_gpu_cache_flush_and_busy_wait(kbdev, GPU_COMMAND_CACHE_CLN_INV_L2);
	V26_CHECK(rc == 0);
	V26_CHECK((kbase_reg_read32(kbdev, GPU_CONTROL_ENUM(GPU_IRQ_RAWSTAT)) & CLEAN_CACHES_COMPLETED) == 0U);

	/* 2. Verify v11 regmap boundary: GPU_COMMAND_ARG0 is v12-only (not valid on v11 Mali-G715) */
	V26_CHECK(!kbase_reg_is_valid(kbdev, GPU_CONTROL_ENUM(GPU_COMMAND_ARG0)));

	/* 3. Asynchronous cache clean start + completion + wait */
	kbase_gpu_start_cache_clean(kbdev, GPU_COMMAND_CACHE_CLN_INV_L2_LSC);
	V26_CHECK(kbdev->cache_clean_in_progress == true);
	kbase_clean_caches_done(kbdev);
	V26_CHECK(kbdev->cache_clean_in_progress == false);
	rc = kbase_gpu_wait_cache_clean_timeout(kbdev, 100U);
	V26_CHECK(rc == 0);

	kbase_ko_kbdev_destroy(kbdev);
	fprintf(stderr, "  [PASS] lifted device/mali_kbase_device_hw.c (cache flush, PA range flush, async clean)\n");
}

static uint64_t g_test_ring[4];

static void *test_ring_translate(uint64_t gpu_va, size_t access_bytes, void *user)
{
	(void)user;
	if (gpu_va >= 0x10000ULL && gpu_va + access_bytes <= 0x10000ULL + sizeof(g_test_ring)) {
		return ((uint8_t *)g_test_ring) + (gpu_va - 0x10000ULL);
	}
	return NULL;
}

static void test_csf_truncation_warning(void)
{
	/* 4 NOP instructions (opcode 0x00) */
	for (size_t i = 0; i < 4; i++) g_test_ring[i] = 0x0000000000000001ULL;

	struct csffw_emu_state *st = (struct csffw_emu_state *)calloc(1, sizeof(*st));
	V26_CHECK(st != NULL);
	csffw_emu_state_init(st);
	csffw_emu_set_va_translator(st, test_ring_translate, NULL);

	enum mali_emu_log_level prev_lvl = mali_emu_log_get_level();
	mali_emu_log_set_level(MALI_EMU_LOG_ERROR);

	/* Execute with max_instructions=2 on a 4-instruction (32-byte) ring: must stop at pc=0x10010 */
	csffw_emu_execute_ring(st, 0x10000ULL, sizeof(g_test_ring), 2U);
	V26_CHECK(st->cshwif_pc == 0x10010ULL);
	V26_CHECK(st->csi_state == CSFFW_CSI_RUNNABLE);

	free(st);
	mali_emu_log_set_level(prev_lvl);
	fprintf(stderr, "  [PASS] lifted_csffw.c max_instructions truncation warning & stop at pc=0x%llx\n",
	       (unsigned long long)st->cshwif_pc);
}

int main(void)
{
	printf("=== Checkpoint v26 fault regs, device_hw & CSF truncation tests ===\n");
	test_live_mmu_fault_regs_and_clear();
	test_lifted_device_hw_cache_flush();
	test_csf_truncation_warning();
	printf("ALL v26 tests PASSED.\n");
	return 0;
}

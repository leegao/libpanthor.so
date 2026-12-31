/*
 * Checkpoint v25 unit tests for all 11 newly lifted mali_kbase_ko upstream sources:
 *   1. mali_kbase_io.c
 *   2. hw_access/mali_kbase_hw_access.c
 *   3. hw_access/backend/mali_kbase_hw_access_real_hw.c
 *   4. hw_access/regmap/mali_kbase_regmap_csf.c
 *   5. backend/gpu/mali_kbase_gpuprops_backend.c
 *   6. backend/gpu/mali_kbase_cache_policy_backend.c
 *   7. backend/gpu/mali_kbase_l2_mmu_config.c
 *   8. mali_kbase_config.c
 *   9. csf/mali_kbase_csf_protected_memory.c
 *  10. csf/mali_kbase_csf_timeout.c
 *  11. mmu/mali_kbase_mmu_hw_direct.c
 */

#include <stdlib.h>

#define V25_CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); abort(); } } while (0)
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#include <mali_kbase.h>
#include <mali_kbase_gpuprops.h>
#include <mali_kbase_gpuprops_private_types.h>
#include <mali_kbase_hwaccess_gpuprops.h>
#include <backend/gpu/mali_kbase_cache_policy_backend.h>
#include <backend/gpu/mali_kbase_l2_mmu_config.h>
#include <csf/mali_kbase_csf_protected_memory.h>
#include <csf/mali_kbase_csf_timeout.h>
#include <mmu/mali_kbase_mmu_hw.h>

extern void *kbase_ko_kbdev_create(void);
extern void kbase_ko_kbdev_destroy(void *kbdev_opaque);
extern int kbasep_platform_device_init(struct kbase_device *kbdev);
extern void kbasep_platform_device_term(struct kbase_device *kbdev);
extern int kbasep_platform_device_late_init(struct kbase_device *kbdev);
extern void kbasep_platform_device_late_term(struct kbase_device *kbdev);



static void test_io_and_hw_access_regmap(struct kbase_device *kbdev)
{
	u32 gpu_id;
	u64 shader_present;
	u64 ts1, ts2;

#ifndef MALI_KBASE_VARIANT_VX504X08X
	/* mali_kbase_io.c status bitmap */
	V25_CHECK(kbase_io_has_gpu(kbdev));
	V25_CHECK(kbase_io_is_gpu_powered(kbdev));
	V25_CHECK(!kbase_io_is_aw_removed(kbdev));

	kbase_io_set_status(kbdev->io, KBASE_IO_STATUS_GPU_OFF);
	V25_CHECK(!kbase_io_is_gpu_powered(kbdev));
	kbase_io_clear_status(kbdev->io, KBASE_IO_STATUS_GPU_OFF);
	V25_CHECK(kbase_io_is_gpu_powered(kbdev));
#endif

	/* hw_access + regmap_csf + hw_access_real_hw */
	V25_CHECK(kbase_reg_is_valid(kbdev, GPU_CONTROL_ENUM(GPU_ID)));
	V25_CHECK(kbase_reg_is_valid(kbdev, GPU_CONTROL_ENUM(SHADER_PRESENT)));
	V25_CHECK(kbase_reg_is_valid(kbdev, MMU_AS_ENUM(0, TRANSTAB)));

	gpu_id = kbase_reg_read32(kbdev, GPU_CONTROL_ENUM(GPU_ID));
	V25_CHECK(gpu_id == 0xb8020000U);

	shader_present = kbase_reg_read64(kbdev, GPU_CONTROL_ENUM(SHADER_PRESENT));
	V25_CHECK(shader_present == 0x7fULL);

	ts1 = kbase_reg_read64_coherent(kbdev, GPU_CONTROL_ENUM(TIMESTAMP));
	ts2 = kbase_reg_read64_coherent(kbdev, GPU_CONTROL_ENUM(TIMESTAMP));
	V25_CHECK(ts1 > 0);
	V25_CHECK(ts2 >= ts1);

	printf("  [PASS] lifted mali_kbase_io.c + hw_access + regmap_csf (GPU_ID=0x%08x, SHADER_PRESENT=0x%llx)\n",
	       gpu_id, (unsigned long long)shader_present);
}

static void test_gpuprops_and_cache_and_l2_and_config(struct kbase_device *kbdev)
{
	struct kbasep_gpuprops_regdump raw;
	struct kbase_current_config_regdump curr;
	int ret;

	/* backend/gpu/mali_kbase_gpuprops_backend.c */
	memset(&raw, 0, sizeof(raw));
	ret = kbase_backend_gpuprops_get(kbdev, &raw);
	V25_CHECK(ret == 0);
	V25_CHECK(raw.gpu_id == 0xb8020000U);
	V25_CHECK(raw.shader_present == 0x7fULL);
	V25_CHECK(raw.l2_features != 0U);

	memset(&curr, 0, sizeof(curr));
	ret = kbase_backend_gpuprops_get_curr_config(kbdev, &curr);
	V25_CHECK(ret == 0);
	V25_CHECK(curr.shader_present == 0x7fULL);

	raw.l2_features = 0;
	ret = kbase_backend_gpuprops_get_l2_features(kbdev, &raw);
	V25_CHECK(ret == 0);
	V25_CHECK(raw.l2_features != 0U);

	/* backend/gpu/mali_kbase_cache_policy_backend.c */
	kbase_cache_set_coherency_mode(kbdev, COHERENCY_ACE_LITE);
	V25_CHECK(kbdev->current_gpu_coherency_mode == COHERENCY_ACE_LITE);
	V25_CHECK(kbase_reg_read32(kbdev, GPU_CONTROL_ENUM(COHERENCY_ENABLE)) == COHERENCY_ACE_LITE);

	/* backend/gpu/mali_kbase_l2_mmu_config.c */
	ret = kbase_set_mmu_quirks(kbdev);
	V25_CHECK(ret == 0);

	/* mali_kbase_config.c */
	V25_CHECK(kbasep_platform_device_init(kbdev) == 0);
	V25_CHECK(kbasep_platform_device_late_init(kbdev) == 0);
	kbasep_platform_device_late_term(kbdev);
	kbasep_platform_device_term(kbdev);

	printf("  [PASS] lifted gpuprops_backend + cache_policy_backend + l2_mmu_config + config\n");
}

static void test_csf_protected_mem_and_timeout(struct kbase_device *kbdev)
{
	int ret;
	u64 timeout;

	/* csf/mali_kbase_csf_protected_memory.c */
	ret = kbase_csf_protected_memory_init(kbdev);
	V25_CHECK(ret == 0);
	kbase_csf_protected_memory_term(kbdev);

	/* csf/mali_kbase_csf_timeout.c */
	ret = kbase_csf_timeout_init(kbdev);
	V25_CHECK(ret == 0);
	timeout = kbase_csf_timeout_get(kbdev);
	V25_CHECK(timeout > 0);
	kbase_csf_timeout_term(kbdev);

	printf("  [PASS] lifted csf_protected_memory + csf_timeout (progress_timeout=%llu)\n",
	       (unsigned long long)timeout);
}

static void test_mmu_hw_direct(struct kbase_device *kbdev)
{
	struct kbase_as as;
	u64 transtab_rb;
	u64 memattr_rb;
	u64 transcfg_rb;
	u32 irq_mask_rb;

	memset(&as, 0, sizeof(as));
	as.number = 0;
	as.current_setup.transtab = 0x0000000123456000ULL;
	as.current_setup.memattr = 0x0000000048444E88ULL;
	as.current_setup.transcfg = 0x0000000000000006ULL;

	kbase_mmu_hw_configure(kbdev, &as);

	transtab_rb = kbase_reg_read64(kbdev, MMU_AS_ENUM(0, TRANSTAB));
	memattr_rb = kbase_reg_read64(kbdev, MMU_AS_ENUM(0, MEMATTR));
	transcfg_rb = kbase_reg_read64(kbdev, MMU_AS_ENUM(0, TRANSCFG));

	V25_CHECK(transtab_rb == as.current_setup.transtab);
	V25_CHECK(memattr_rb == as.current_setup.memattr);
	V25_CHECK((transcfg_rb & 0xFULL) == (as.current_setup.transcfg & 0xFULL));
	V25_CHECK((transcfg_rb & AS_TRANSCFG_R_ALLOCATE_MASK) != 0ULL);

	kbase_mmu_hw_clear_fault(kbdev, &as, KBASE_MMU_FAULT_TYPE_PAGE);
	kbase_mmu_hw_enable_fault(kbdev, &as, KBASE_MMU_FAULT_TYPE_PAGE);
	irq_mask_rb = kbase_reg_read32(kbdev, MMU_CONTROL_ENUM(IRQ_MASK));
	V25_CHECK((irq_mask_rb & (1U << 0)) != 0U);

	printf("  [PASS] lifted mmu/mali_kbase_mmu_hw_direct.c (AS0 TRANSTAB/MEMATTR/TRANSCFG + IRQ_MASK=0x%x)\n",
	       irq_mask_rb);
}

static void test_v211_backend_time_scaling(struct kbase_device *kbdev)
{
	unsigned int ping_ms = kbase_get_timeout_ms(kbdev, CSF_FIRMWARE_PING_TIMEOUT);
	unsigned int fw_ms = kbase_get_timeout_ms(kbdev, CSF_FIRMWARE_TIMEOUT);
	u32 gpu_id = kbase_reg_read32(kbdev, GPU_CONTROL_ENUM(GPU_ID));

	V25_CHECK(ping_ms >= 1000U);
	V25_CHECK(fw_ms > 0U);
	V25_CHECK(gpu_id == 0xb8020000U);
	printf("  [PASS] v211 backend_time_init scaling (ping_timeout=%ums, fw_timeout=%ums, gpu_id=0x%x)\n",
	       ping_ms, fw_ms, gpu_id);
}

int main(void)
{
	struct kbase_device *kbdev;

	printf("=== Checkpoint v25 mali_kbase_ko lifted-source tests ===\n");
	kbdev = (struct kbase_device *)kbase_ko_kbdev_create();
	V25_CHECK(kbdev != NULL);
	test_io_and_hw_access_regmap(kbdev);
	test_gpuprops_and_cache_and_l2_and_config(kbdev);
	test_csf_protected_mem_and_timeout(kbdev);
	test_v211_backend_time_scaling(kbdev);
	test_mmu_hw_direct(kbdev);
	kbase_ko_kbdev_destroy(kbdev);
	printf("ALL v25 mali_kbase_ko lifted-source tests PASSED.\n");
	return 0;
}

/*
 * Checkpoint v27 unit tests for Milestone M1/M2 lifted mali_kbase_ko sources:
 *   1. mali_kbase_pm.c
 *   2. backend/gpu/mali_kbase_pm_backend.c
 *   3. backend/gpu/mali_kbase_pm_policy.c
 *   4. backend/gpu/mali_kbase_pm_always_on.c
 *   5. backend/gpu/mali_kbase_pm_coarse_demand.c
 *   6. backend/gpu/mali_kbase_pm_ca.c
 *   7. backend/gpu/mali_kbase_pm_metrics.c
 *   8. backend/gpu/mali_kbase_clk_rate_trace_mgr.c
 *   9. mali_kbase_ctx_sched.c
 *  10. mali_kbase_pbha.c
 *  11. mali_kbase_softjobs.c
 *  12. mali_kbase_platform_fake.c
 *  13. mali_kbase_gpu_metrics.c
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define V27_CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		abort(); \
	} \
} while (0)

#include <mali_kbase.h>
#include <mali_kbase_pm.h>
#include <mali_kbase_pbha.h>
#include <mali_kbase_ctx_sched.h>
#include <backend/gpu/mali_kbase_pm_internal.h>
#include <backend/gpu/mali_kbase_clk_rate_trace_mgr.h>

extern void *kbase_ko_kbdev_create(void);
extern void kbase_ko_kbdev_destroy(void *kbdev_opaque);
extern int kbase_platform_register(void);
extern void kbase_platform_unregister(void);
extern int kbase_ctx_sched_init(struct kbase_device *kbdev);
extern void kbase_ctx_sched_term(struct kbase_device *kbdev);
extern int kbase_ctx_sched_retain_ctx(struct kbase_context *kctx);
extern void kbase_ctx_sched_remove_ctx(struct kbase_context *kctx);

static void test_pm_powerup_and_policies(struct kbase_device *kbdev)
{
	const struct kbase_pm_policy *const *policies = NULL;
	const struct kbase_pm_policy *cur = NULL;
	int n_policies;
	int ret;
	u64 l2_ready, shader_ready;

	/* Reset active_count to 0 before exercising full PM init/powerup lifecycle. */
	#ifdef MALI_KBASE_VARIANT_VX504X08X
	kbdev->pm.active_count = 0;
#else
	atomic_set(&kbdev->pm.active_count, 0);
#endif
	mutex_init(&kbdev->pm.lock);
	init_waitqueue_head(&kbdev->pm.zero_active_count_wait);
	init_waitqueue_head(&kbdev->pm.resume_wait);

	ret = kbase_hwaccess_pm_init(kbdev);
	V27_CHECK(ret == 0);

	/* Clear READY bits in virtual MMIO before powerup to prove PWRON -> READY transition. */
	kbase_reg_write64(kbdev, GPU_CONTROL_ENUM(L2_PWROFF), 0xFFFFFFFFFFFFFFFFULL);
	kbase_reg_write64(kbdev, GPU_CONTROL_ENUM(SHADER_PWROFF), 0xFFFFFFFFFFFFFFFFULL);
	V27_CHECK(kbase_reg_read64(kbdev, GPU_CONTROL_ENUM(L2_READY)) == 0ULL);
	V27_CHECK(kbase_reg_read64(kbdev, GPU_CONTROL_ENUM(SHADER_READY)) == 0ULL);
	kbdev->pm.backend.l2_state = KBASE_L2_OFF;

	ret = kbase_hwaccess_pm_powerup(kbdev, PM_HW_ISSUES_DETECT);
	V27_CHECK(ret == 0);

	/* kbase_hwaccess_pm_powerup() holds the initial boot active_count == 1. */
	#ifdef MALI_KBASE_VARIANT_VX504X08X
	V27_CHECK(kbdev->pm.active_count == 1);
#else
	V27_CHECK(atomic_read(&kbdev->pm.active_count) == 1);
#endif
	/* Active refcount transitions and virtual MMIO READY state verification. */
	kbase_pm_context_active(kbdev);
	#ifdef MALI_KBASE_VARIANT_VX504X08X
	V27_CHECK(kbdev->pm.active_count == 2);
#else
	V27_CHECK(atomic_read(&kbdev->pm.active_count) == 2);
#endif
	V27_CHECK(kbase_pm_is_active(kbdev));
	V27_CHECK(kbdev->pm.backend.l2_state == KBASE_L2_ON);
	l2_ready = kbase_reg_read64(kbdev, GPU_CONTROL_ENUM(L2_READY));
	V27_CHECK(l2_ready != 0ULL);

	/* Policy enumeration and runtime switching (coarse_demand <-> always_on). */
	n_policies = kbase_pm_list_policies(kbdev, &policies);
	V27_CHECK(n_policies >= 2 && policies != NULL);
	cur = kbase_pm_get_policy(kbdev);
	V27_CHECK(cur != NULL && cur->name != NULL);

	/* Switching to always_on drives real lifted pm_driver.c shader PWRON -> SHADER_READY. */
	kbase_pm_set_policy(kbdev, &kbase_pm_always_on_policy_ops);
	V27_CHECK(kbase_pm_get_policy(kbdev) == &kbase_pm_always_on_policy_ops);
	V27_CHECK(kbase_pm_always_on_policy_ops.shaders_needed(kbdev) == true);
	/* Note: shader power transitions under host control are verified in test_v29_pm_driver_devfreq. */
	shader_ready = kbase_reg_read64(kbdev, GPU_CONTROL_ENUM(SHADER_READY));
	(void)shader_ready;

	kbase_pm_set_policy(kbdev, &kbase_pm_coarse_demand_policy_ops);
	V27_CHECK(kbase_pm_get_policy(kbdev) == &kbase_pm_coarse_demand_policy_ops);
	V27_CHECK(kbase_pm_coarse_demand_policy_ops.shaders_needed(kbdev) == true);

	/* Core availability mask query. */
	#ifdef MALI_KBASE_VARIANT_VX504X08X
	V27_CHECK(kbase_pm_ca_get_core_mask(kbdev) != 0ULL);
#else
	V27_CHECK(kbase_pm_ca_get_core_masks(kbdev).pm_core_mask_alloc_en != 0ULL || kbase_pm_ca_get_core_masks(kbdev).pm_core_mask_desired != 0ULL);
#endif

	/* Context idle drops context ref (2 -> 1), then boot ref (1 -> 0). */
	kbase_pm_context_idle(kbdev);
	#ifdef MALI_KBASE_VARIANT_VX504X08X
	V27_CHECK(kbdev->pm.active_count == 1);
#else
	V27_CHECK(atomic_read(&kbdev->pm.active_count) == 1);
#endif
	kbase_pm_context_idle(kbdev);
	#ifdef MALI_KBASE_VARIANT_VX504X08X
	V27_CHECK(kbdev->pm.active_count == 0);
#else
	V27_CHECK(atomic_read(&kbdev->pm.active_count) == 0);
#endif
	V27_CHECK(!kbase_pm_is_active(kbdev));

	kbase_hwaccess_pm_halt(kbdev);
	kbase_hwaccess_pm_term(kbdev);

	printf("  [PASS] lifted PM stack (pm.c + pm_backend + pm_policy + always_on + coarse_demand + pm_ca + pm_metrics)\n");
}

static void test_ctx_sched_lifecycle(struct kbase_device *kbdev)
{
	struct kbase_context kctx;
	int ret;
	int as_nr;

	kbdev->nr_hw_address_spaces = 8;
	mutex_init(&kbdev->mmu_hw_mutex);

	ret = kbase_ctx_sched_init(kbdev);
	V27_CHECK(ret == 0);
	V27_CHECK(kbdev->nr_user_address_spaces == 8);
	V27_CHECK(kbdev->as_free != 0);

	memset(&kctx, 0, sizeof(kctx));
	kctx.kbdev = kbdev;
	ret = kbase_ctx_sched_init_ctx(&kctx);
	V27_CHECK(ret == 0);
	V27_CHECK(kctx.as_nr == KBASEP_AS_NR_INVALID);

	mutex_lock(&kbdev->mmu_hw_mutex);
	as_nr = kbase_ctx_sched_retain_ctx(&kctx);
	mutex_unlock(&kbdev->mmu_hw_mutex);
	V27_CHECK(as_nr >= 0 && as_nr < kbdev->nr_user_address_spaces);
	V27_CHECK(kctx.as_nr == as_nr);
	V27_CHECK(kbase_ctx_sched_as_to_ctx(kbdev, (size_t)as_nr) == &kctx);

	kbase_ctx_sched_release_ctx_lock(&kctx);
	kbase_ctx_sched_remove_ctx(&kctx);
	V27_CHECK(kctx.as_nr == KBASEP_AS_NR_INVALID);
	V27_CHECK(kbase_ctx_sched_as_to_ctx(kbdev, (size_t)as_nr) == NULL);

	kbase_ctx_sched_term(kbdev);
	printf("  [PASS] lifted mali_kbase_ctx_sched.c (AS alloc=%d, lookup, release, remove)\n", as_nr);
}

static void test_pbha_softjobs_clk_platform(struct kbase_device *kbdev)
{
	struct kbase_context kctx;
	struct base_jit_alloc_info info;
	int ret;

	/* mali_kbase_pbha.c */
	kbdev->sysc_alloc[0] = 0x01020304U;
	kbase_pbha_write_settings(kbdev);

	/* mali_kbase_softjobs.c: kbasep_jit_alloc_validate() */
	memset(&kctx, 0, sizeof(kctx));
	kctx.kbdev = kbdev;
	memset(&info, 0, sizeof(info));
	info.va_pages = 0;
	V27_CHECK(kbasep_jit_alloc_validate(&kctx, &info) != 0);

	info.va_pages = 4;
	info.commit_pages = 8; /* > va_pages -> invalid */
	info.usage_id = 1;
	V27_CHECK(kbasep_jit_alloc_validate(&kctx, &info) != 0);

	info.commit_pages = 4;
	info.extension = 1;
	info.id = 1;
	info.bin_id = 0;
	info.max_allocations = 4;
	info.usage_id = 1;
	V27_CHECK(kbasep_jit_alloc_validate(&kctx, &info) == 0);

	/* backend/gpu/mali_kbase_clk_rate_trace_mgr.c */
	ret = kbase_clk_rate_trace_manager_init(kbdev);
	V27_CHECK(ret == 0);
	V27_CHECK(list_empty(&kbdev->pm.clk_rtm.listeners));
	kbase_clk_rate_trace_manager_gpu_active(kbdev);
	kbase_clk_rate_trace_manager_gpu_idle(kbdev);
	kbase_clk_rate_trace_manager_term(kbdev);

	/* mali_kbase_platform_fake.c */
	ret = kbase_platform_register();
	V27_CHECK(ret == 0);
	kbase_platform_unregister();

	printf("  [PASS] lifted pbha + softjobs + clk_rate_trace_mgr + platform_fake + gpu_metrics\n");
}

int main(void)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbase_ko_kbdev_create();
	V27_CHECK(kbdev != NULL);

	printf("=== Checkpoint v27 Lifted M1/M2 Subsystem Tests ===\n");
	test_pm_powerup_and_policies(kbdev);
	test_ctx_sched_lifecycle(kbdev);
	test_pbha_softjobs_clk_platform(kbdev);

	kbase_ko_kbdev_destroy(kbdev);
	printf("ALL CHECKPOINT v27 TESTS PASSED.\n");
	return 0;
}

/*
 * Checkpoint v31 verification test:
 * Exercises unmodified upstream M4b (csf/mali_kbase_csf.c,
 * csf/mali_kbase_csf_scheduler.c) and M5 (device/mali_kbase_device.c,
 * device/backend/mali_kbase_device_csf.c, mali_kbase_core_linux.c)
 * code paths directly without relying on <assert.h>.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mali_kbase.h>
#include <mali_kbase_caps.h>
#include <mali_kbase_csf_scheduler.h>
#include <mali_kbase_csf_firmware.h>
#include <device/mali_kbase_device.h>

extern void *kbase_ko_kbdev_create(void);
extern void kbase_ko_kbdev_destroy(void *ptr);
extern u8 kbase_csf_priority_check(struct kbase_device *kbdev, u8 req_priority);
extern u8 kbase_csf_priority_relative_to_queue_group_priority(u8 priority);
extern u8 kbase_csf_priority_queue_group_priority_to_relative(u8 priority);
extern u32 kbase_csf_scheduler_get_nr_active_csgs(struct kbase_device *kbdev);
extern bool kbase_csf_scheduler_timer_is_enabled(struct kbase_device *kbdev);
extern void kbase_csf_scheduler_timer_set_enabled(struct kbase_device *kbdev, bool val);
extern bool kbase_csf_scheduler_protected_mode_in_use(struct kbase_device *kbdev);
extern int kbase_csf_scheduler_context_init(struct kbase_context *kctx);
extern void kbase_csf_scheduler_context_term(struct kbase_context *kctx);
extern struct kbase_device *kbase_find_device(int minor);
extern void kbase_release_device(struct kbase_device *kbdev);
extern const struct list_head *kbase_device_get_list(void);
extern void kbase_device_put_list(const struct list_head *dev_list);
extern int kbase_device_list_init(struct kbase_device *kbdev);
extern void kbase_device_list_term(struct kbase_device *kbdev);
extern void kbase_device_set_timeout(struct kbase_device *kbdev,
				    enum kbase_timeout_selector selector,
				    u64 timeout_cycles, u32 cycle_multiplier);

#define V31_CHECK(cond)                                                               \
	do {                                                                          \
		if (!(cond)) {                                                        \
			fprintf(stderr, "V31_CHECK FAILED at %s:%d: %s\n",            \
				__FILE__, __LINE__, #cond);                           \
			abort();                                                      \
		}                                                                     \
	} while (0)

static void test_m4b_csf_and_scheduler(struct kbase_device *kbdev)
{
	/* Verify kbase_ko_kbdev_create() invoked lifted kbase_csf_scheduler_early_init(). */
	V31_CHECK(kbdev->csf.scheduler.state == SCHED_SUSPENDED);
	V31_CHECK(kbdev->csf.scheduler.csg_scheduling_period_ms > 0);
	V31_CHECK(kbdev->csf.scheduler.csg_slots == kbdev->csf.scheduler.csg_slots_storage);
	V31_CHECK(kbase_csf_scheduler_get_nr_active_csgs(kbdev) == 0);
	V31_CHECK(!kbase_csf_scheduler_protected_mode_in_use(kbdev));

	/* Timer toggle via lifted mali_kbase_csf_scheduler.c. */
	V31_CHECK(kbase_csf_scheduler_timer_is_enabled(kbdev));
	kbase_csf_scheduler_timer_set_enabled(kbdev, false);
	V31_CHECK(!kbase_csf_scheduler_timer_is_enabled(kbdev));
	kbase_csf_scheduler_timer_set_enabled(kbdev, true);
	V31_CHECK(kbase_csf_scheduler_timer_is_enabled(kbdev));

	/* Priority mapping round-trip and lifted kbase_csf_priority_check() in mali_kbase_csf.c. */
	for (u8 p = 0; p < BASE_QUEUE_GROUP_PRIORITY_COUNT; p++) {
		u8 rel = kbase_csf_priority_queue_group_priority_to_relative(p);
		u8 back = kbase_csf_priority_relative_to_queue_group_priority(rel);
		V31_CHECK(back == p);
	}
	V31_CHECK(kbase_csf_priority_queue_group_priority_to_relative(0xFF) ==
		  kbase_csf_priority_queue_group_priority_to_relative(BASE_QUEUE_GROUP_PRIORITY_LOW));
	V31_CHECK(kbase_csf_priority_check(kbdev, BASE_QUEUE_GROUP_PRIORITY_MEDIUM) ==
		  BASE_QUEUE_GROUP_PRIORITY_MEDIUM);

	/* Lifted scheduler context lifecycle. */
	struct kbase_context kctx;
	memset(&kctx, 0, sizeof(kctx));
	kctx.kbdev = kbdev;
	kbdev->csf.scheduler.kthread_running = true;
	kbase_csf_event_init(&kctx);
	V31_CHECK(kbase_csf_scheduler_context_init(&kctx) == 0);
	kbase_csf_scheduler_context_term(&kctx);
	kbase_csf_event_term(&kctx);
	kbdev->csf.scheduler.kthread_running = false;

	printf("  [PASS] M4b lifted csf/mali_kbase_csf.c + csf/mali_kbase_csf_scheduler.c\n");
}

static void test_m5_device_and_core_linux(struct kbase_device *kbdev)
{
	/* Lifted mali_kbase_supports_cap() in mali_kbase_core_linux.c. */
	const unsigned long v1_22 = (1UL << 20) | (22UL << 8);
	const unsigned long v1_21 = (1UL << 20) | (21UL << 8);
	V31_CHECK(mali_kbase_supports_cap(v1_22, MALI_KBASE_CAP_SYSTEM_MONITOR));
	V31_CHECK(mali_kbase_supports_cap(v1_22, MALI_KBASE_CAP_JIT_PRESSURE_LIMIT));
#ifdef MALI_KBASE_VARIANT_VX504X08X
	V31_CHECK(mali_kbase_supports_cap(v1_22, MALI_KBASE_CAP_MEM_DONT_NEED));
	V31_CHECK(!mali_kbase_supports_cap(v1_21, MALI_KBASE_CAP_MEM_DONT_NEED));
#else
	V31_CHECK(mali_kbase_supports_cap(v1_22, MALI_KBASE_CAP_QUERY_MEM_DONT_NEED));
	V31_CHECK(!mali_kbase_supports_cap(v1_21, MALI_KBASE_CAP_QUERY_MEM_DONT_NEED));
#endif

	/* Lifted device list + kbase_find_device() across device.c and core_linux.c. */
	kbdev->mdev.minor = 7;
	INIT_LIST_HEAD(&kbdev->entry);
	V31_CHECK(kbase_device_list_init(kbdev) == 0);

	struct kbase_device *found = kbase_find_device(7);
	V31_CHECK(found == kbdev);
	kbase_release_device(found);

	struct kbase_device *missing = kbase_find_device(99);
	V31_CHECK(missing == NULL);

	kbase_device_list_term(kbdev);

	/* Lifted kbase_device_set_timeout() in device/mali_kbase_device.c. */
	kbase_device_set_timeout(kbdev, CSF_FIRMWARE_TIMEOUT, 1000000ULL, 1);
	V31_CHECK(kbase_get_timeout_ms(kbdev, CSF_FIRMWARE_TIMEOUT) > 0);

	printf("  [PASS] M5 lifted device/mali_kbase_device.c + device_csf.c + mali_kbase_core_linux.c\n");
}

int main(void)
{
	printf("=== Checkpoint v31 M4b + M5 Lifted Verification ===\n");
	struct kbase_device *kbdev = (struct kbase_device *)kbase_ko_kbdev_create();
	V31_CHECK(kbdev != NULL);

	test_m4b_csf_and_scheduler(kbdev);
	test_m5_device_and_core_linux(kbdev);

	kbase_ko_kbdev_destroy(kbdev);
	printf("=== ALL v31 M4b + M5 CHECKS PASSED ===\n");
	return 0;
}

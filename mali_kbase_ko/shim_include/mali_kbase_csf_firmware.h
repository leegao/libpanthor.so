#ifndef _KBASE_SHIM_MALI_KBASE_CSF_FIRMWARE_H_
#define _KBASE_SHIM_MALI_KBASE_CSF_FIRMWARE_H_
#include <mali_kbase.h>
#ifndef GLB_PROGRESS_TIMER_TIMEOUT_MAX
#define GLB_PROGRESS_TIMER_TIMEOUT_MAX 0xFFFFFFFFULL
#endif
static inline void *dev_get_drvdata(const struct device *dev) { (void)dev; return NULL; }
static inline void kbase_device_set_timeout(struct kbase_device *kbdev,
					    enum kbase_timeout_selector selector,
					    u64 timeout_cycles, u32 cycle_multiplier)
{
	(void)kbdev; (void)selector; (void)timeout_cycles; (void)cycle_multiplier;
}
static inline int kbase_reset_gpu_try_prevent(struct kbase_device *kbdev) { (void)kbdev; return 0; }
static inline void kbase_reset_gpu_allow(struct kbase_device *kbdev) { (void)kbdev; }
static inline int kbase_csf_scheduler_killable_wait_mcu_active(struct kbase_device *kbdev) { (void)kbdev; return 0; }
static inline int kbase_csf_firmware_set_timeout(struct kbase_device *kbdev, u64 timeout) { (void)kbdev; (void)timeout; return 0; }
#endif

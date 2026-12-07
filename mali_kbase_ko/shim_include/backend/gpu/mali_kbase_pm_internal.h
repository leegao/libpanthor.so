#ifndef _KBASE_PM_INTERNAL_SHIM_H_
#define _KBASE_PM_INTERNAL_SHIM_H_
struct kbase_device;
static inline int kbase_hwaccess_pm_powerup(struct kbase_device *kbdev, unsigned int flags)
{ (void)kbdev; (void)flags; return 0; }
static inline void kbase_pm_context_active(struct kbase_device *kbdev) { (void)kbdev; }
static inline void kbase_pm_context_idle(struct kbase_device *kbdev) { (void)kbdev; }
static inline int kbase_pm_wait_for_desired_state(struct kbase_device *kbdev) { (void)kbdev; return 0; }
static inline void kbase_pm_wait_for_l2_powered(struct kbase_device *kbdev) { (void)kbdev; }
#endif

#ifndef _KBASE_SHIM_ARBITER_MALI_KBASE_ARBITER_PM_H_
#define _KBASE_SHIM_ARBITER_MALI_KBASE_ARBITER_PM_H_
#include <mali_kbase.h>
enum kbase_vm_state { KBASE_VM_STATE_IDLE = 0, KBASE_VM_STATE_ACTIVE };
#ifndef KBASE_VM_REF_EVENT
#define KBASE_VM_REF_EVENT 0U
#define KBASE_VM_GPU_IDLE_EVENT 1U
#define KBASE_VM_OS_SUSPEND_EVENT 2U
#define KBASE_VM_OS_RESUME_EVENT 3U
#endif
static inline int kbase_arbiter_pm_ctx_active_handle_suspend(struct kbase_device *kbdev, enum kbase_pm_suspend_handler suspend_handler, bool sched_lock_held) { (void)kbdev; (void)suspend_handler; (void)sched_lock_held; return 0; }
static inline void kbase_arbiter_pm_vm_event(struct kbase_device *kbdev, u32 evt) { (void)kbdev; (void)evt; }
static inline void kbase_arbiter_pm_vm_stopped(struct kbase_device *kbdev) { (void)kbdev; }
static inline void kbase_arbiter_pm_release_interrupts(struct kbase_device *kbdev) { (void)kbdev; }
static inline int kbase_arbiter_pm_install_interrupts(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_backend_invalidate_gpu_timestamp_offset(struct kbase_device *kbdev);
#endif

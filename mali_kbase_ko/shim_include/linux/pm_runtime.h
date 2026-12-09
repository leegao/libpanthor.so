#ifndef _KBASE_SHIM_LINUX_PM_RUNTIME_H_
#define _KBASE_SHIM_LINUX_PM_RUNTIME_H_
#include <mali_kbase.h>
static inline void pm_runtime_enable(struct device *dev) { (void)dev; }
static inline void pm_runtime_disable(struct device *dev) { (void)dev; }
static inline int pm_runtime_get_sync(struct device *dev) { (void)dev; return 0; }
static inline int pm_runtime_resume_and_get(struct device *dev) { (void)dev; return 0; }
static inline int pm_runtime_put_sync(struct device *dev) { (void)dev; return 0; }
static inline int pm_runtime_put_autosuspend(struct device *dev) { (void)dev; return 0; }
static inline void pm_runtime_mark_last_busy(struct device *dev) { (void)dev; }
static inline void pm_runtime_set_autosuspend_delay(struct device *dev, int delay) { (void)dev; (void)delay; }
static inline void pm_runtime_use_autosuspend(struct device *dev) { (void)dev; }
static inline bool pm_runtime_active(struct device *dev) { (void)dev; return true; }
static inline bool pm_runtime_status_suspended(struct device *dev) { (void)dev; return false; }
static inline int pm_runtime_get_if_in_use(struct device *dev) { (void)dev; return 1; }
#endif

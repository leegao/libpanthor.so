#ifndef _KBASE_UKSHIM_CSF_CSG_H_
#define _KBASE_UKSHIM_CSF_CSG_H_

#include <mali_kbase.h>

#define CS_INSERT_LO  0x0000U
#define CS_EXTRACT_LO 0x0000U
#define KBASEP_CSG_NR_INVALID ((s8)-1)

static inline void kbase_csf_scheduler_lock(struct kbase_device *kbdev) { (void)kbdev; }
static inline void kbase_csf_scheduler_unlock(struct kbase_device *kbdev) { (void)kbdev; }
static inline void kbase_csf_csg_update_status(struct kbase_device *kbdev) { (void)kbdev; }

#endif /* _KBASE_UKSHIM_CSF_CSG_H_ */

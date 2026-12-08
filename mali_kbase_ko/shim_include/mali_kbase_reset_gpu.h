#ifndef _KBASE_SHIM_RESET_GPU_H_
#define _KBASE_SHIM_RESET_GPU_H_
#include <mali_kbase.h>

#define RESET_FLAGS_NONE                   0U
#define RESET_FLAGS_HWC_UNRECOVERABLE_ERROR (1U << 0)

static inline bool kbase_prepare_to_reset_gpu(struct kbase_device *kbdev, unsigned int flags)
{
	(void)kbdev;
	(void)flags;
	return false;
}

static inline void kbase_reset_gpu(struct kbase_device *kbdev)
{
	(void)kbdev;
}
#endif

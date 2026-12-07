#ifndef _KBASE_SHIM_MALI_KBASE_IO_H_
#define _KBASE_SHIM_MALI_KBASE_IO_H_
#include <mali_kbase.h>
static inline bool kbase_io_is_gpu_powered(struct kbase_device *kbdev)
{
	(void)kbdev;
	return true;
}
#endif

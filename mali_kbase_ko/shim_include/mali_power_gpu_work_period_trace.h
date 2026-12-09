#ifndef _KBASE_SHIM_MALI_POWER_GPU_WORK_PERIOD_TRACE_H_
#define _KBASE_SHIM_MALI_POWER_GPU_WORK_PERIOD_TRACE_H_
#include <mali_kbase.h>
static inline void trace_gpu_work_period(u32 gpu_id, u32 uid, u64 start_time_ns, u64 end_time_ns, u64 total_active_duration_ns) {
	(void)gpu_id; (void)uid; (void)start_time_ns; (void)end_time_ns; (void)total_active_duration_ns;
}
#endif

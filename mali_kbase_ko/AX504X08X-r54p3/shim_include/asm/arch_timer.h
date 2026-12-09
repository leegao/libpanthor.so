#ifndef _KBASE_SHIM_ASM_ARCH_TIMER_H_
#define _KBASE_SHIM_ASM_ARCH_TIMER_H_
#include <mali_kbase.h>
static inline u32 arch_timer_get_cntfrq(void) { return 24000000U; }
static inline u64 arch_timer_read_counter(void) { return (ktime_get_raw_ns() / 1000ULL) * 24ULL; }
#endif

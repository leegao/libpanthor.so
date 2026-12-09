#ifndef _KBASE_SHIM_LINUX_KTHREAD_H_
#define _KBASE_SHIM_LINUX_KTHREAD_H_
#include <mali_kbase.h>
struct task_struct;
static inline bool kthread_should_stop(void) { return false; }
#endif

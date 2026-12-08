#ifndef _KBASE_SHIM_LINUX_SEMAPHORE_H_
#define _KBASE_SHIM_LINUX_SEMAPHORE_H_
#include <mali_kbase.h>
struct semaphore { int count; };
static inline void sema_init(struct semaphore *sem, int val) { sem->count = val; }
static inline void down(struct semaphore *sem) { (void)sem; }
static inline void up(struct semaphore *sem) { (void)sem; }
#endif

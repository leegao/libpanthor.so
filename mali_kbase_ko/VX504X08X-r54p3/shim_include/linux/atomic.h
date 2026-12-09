#ifndef _KBASE_UKSHIM_LINUX_ATOMIC_H_
#define _KBASE_UKSHIM_LINUX_ATOMIC_H_
#include <mali_kbase.h>

static inline void atomic_add(int i, atomic_t *v) { __atomic_add_fetch(&v->counter, i, __ATOMIC_SEQ_CST); }
static inline void atomic_sub(int i, atomic_t *v) { __atomic_sub_fetch(&v->counter, i, __ATOMIC_SEQ_CST); }
static inline int atomic_xchg(atomic_t *v, int n) { return __atomic_exchange_n(&v->counter, n, __ATOMIC_SEQ_CST); }

#endif /* _KBASE_UKSHIM_LINUX_ATOMIC_H_ */

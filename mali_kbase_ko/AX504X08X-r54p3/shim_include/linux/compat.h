#ifndef _KBASE_SHIM_LINUX_COMPAT_H_
#define _KBASE_SHIM_LINUX_COMPAT_H_
#include <mali_kbase.h>
#ifndef in_compat_syscall
static inline bool in_compat_syscall(void) { return false; }
#endif
#endif

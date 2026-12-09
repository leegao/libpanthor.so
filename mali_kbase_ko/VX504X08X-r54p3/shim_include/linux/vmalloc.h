#ifndef _KBASE_SHIM_LINUX_VMALLOC_H_
#define _KBASE_SHIM_LINUX_VMALLOC_H_
#include <mali_kbase.h>
static inline void *vmalloc(size_t sz) { return malloc(sz); }
#endif

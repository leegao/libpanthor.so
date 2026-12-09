#ifndef _KBASE_SHIM_LINUX_PFN_H_
#define _KBASE_SHIM_LINUX_PFN_H_
#include <mali_kbase.h>
#ifndef PFN_DOWN
#define PFN_DOWN(x) ((x) >> PAGE_SHIFT)
#endif
#ifndef PFN_UP
#define PFN_UP(x) (((x) + PAGE_SIZE - 1) >> PAGE_SHIFT)
#endif
#endif

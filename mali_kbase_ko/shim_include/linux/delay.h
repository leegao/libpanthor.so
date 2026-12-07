#ifndef _KBASE_UKSHIM_LINUX_DELAY_H_
#define _KBASE_UKSHIM_LINUX_DELAY_H_
#include <mali_kbase.h>
static inline void udelay(unsigned long usecs) { (void)usecs; }
static inline void ndelay(unsigned long nsecs) { (void)nsecs; }
#endif

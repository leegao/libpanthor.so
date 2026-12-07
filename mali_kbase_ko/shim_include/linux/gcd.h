#ifndef _KBASE_SHIM_LINUX_GCD_H_
#define _KBASE_SHIM_LINUX_GCD_H_
#include <mali_kbase.h>
static inline unsigned long gcd(unsigned long a, unsigned long b)
{
	while (b != 0) {
		unsigned long t = a % b;
		a = b;
		b = t;
	}
	return a;
}
#endif

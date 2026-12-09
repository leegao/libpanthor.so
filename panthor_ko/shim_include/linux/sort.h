/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_SORT_H
#define _UKSHIM_LINUX_SORT_H
#include <stdlib.h>
#include "linux/ukshim_base.h"

typedef int (*cmp_func_t)(const void *, const void *);
typedef void (*swap_func_t)(void *, void *, int);

static inline void sort(void *base, size_t num, size_t size,
			cmp_func_t cmp_func, swap_func_t swap_func)
{
	(void)swap_func;
	if (base && num > 1)
		qsort(base, num, size, cmp_func);
}
#endif

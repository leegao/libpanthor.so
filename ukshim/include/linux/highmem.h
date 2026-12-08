/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_HIGHMEM_H
#define _UKSHIM_LINUX_HIGHMEM_H
#include "linux/ukshim_base.h"
static inline void *kmap_atomic(struct page *page) { return page ? page->host_va : NULL; }
static inline void kunmap_atomic(void *addr) { (void)addr; }
#endif

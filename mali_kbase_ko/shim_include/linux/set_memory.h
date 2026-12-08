#ifndef _KBASE_SHIM_LINUX_SET_MEMORY_H_
#define _KBASE_SHIM_LINUX_SET_MEMORY_H_

#include <mali_kbase.h>

static inline int set_memory_uc(unsigned long addr, int numpages)
{
	(void)addr;
	(void)numpages;
	return 0;
}

static inline int set_memory_wc(unsigned long addr, int numpages)
{
	(void)addr;
	(void)numpages;
	return 0;
}

static inline int set_memory_wb(unsigned long addr, int numpages)
{
	(void)addr;
	(void)numpages;
	return 0;
}

static inline int set_pages_array_wc(struct page **pages, int addrinarray)
{
	(void)pages;
	(void)addrinarray;
	return 0;
}

static inline int set_pages_array_uc(struct page **pages, int addrinarray)
{
	(void)pages;
	(void)addrinarray;
	return 0;
}

static inline int set_pages_array_wb(struct page **pages, int addrinarray)
{
	(void)pages;
	(void)addrinarray;
	return 0;
}

#endif /* _KBASE_SHIM_LINUX_SET_MEMORY_H_ */

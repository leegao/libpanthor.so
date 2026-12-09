#ifndef _KBASE_SHIM_LINUX_HIGHMEM_H_
#define _KBASE_SHIM_LINUX_HIGHMEM_H_

#include <mali_kbase.h>

static inline void *kmap(struct page *page)
{
	return page ? page->va : NULL;
}

static inline void kunmap(struct page *page)
{
	(void)page;
}

static inline void *kmap_atomic(struct page *page)
{
	return page ? page->va : NULL;
}

static inline void kunmap_atomic(void *addr)
{
	(void)addr;
}

static inline void *kmap_local_page(struct page *page)
{
	return page ? page->va : NULL;
}

static inline void kunmap_local(const void *addr)
{
	(void)addr;
}

static inline void *kbase_kmap(struct page *page)
{
	return kmap(page);
}

static inline void kbase_kunmap(struct page *page, void *addr)
{
	(void)addr;
	kunmap(page);
}

static inline void *kbase_kmap_atomic(struct page *page)
{
	return kmap_atomic(page);
}

static inline void kbase_kunmap_atomic(void *addr)
{
	kunmap_atomic(addr);
}

static inline void clear_highpage(struct page *page)
{
	if (page && page->va)
		memset(page->va, 0, PAGE_SIZE);
}

#endif /* _KBASE_SHIM_LINUX_HIGHMEM_H_ */

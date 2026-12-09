#ifndef _KBASE_SHIM_LINUX_PMA_H_
#define _KBASE_SHIM_LINUX_PMA_H_
#include <mali_kbase.h>
struct protected_memory_allocation {
	phys_addr_t pa;
	unsigned int order;
};
struct protected_memory_allocator_ops {
	struct protected_memory_allocation *(*pma_alloc_page)(
		struct protected_memory_allocator_device *pma_dev, unsigned int order);
	phys_addr_t (*pma_get_phys_addr)(
		struct protected_memory_allocator_device *pma_dev,
		struct protected_memory_allocation *pma);
	void (*pma_free_page)(
		struct protected_memory_allocator_device *pma_dev,
		struct protected_memory_allocation *pma);
};
struct protected_memory_allocator_device {
	struct protected_memory_allocator_ops ops;
	struct module *owner;
	void *data;
};
#endif

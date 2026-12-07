#ifndef _UKSHIM_MALI_KBASE_MEM_H_
#define _UKSHIM_MALI_KBASE_MEM_H_

#include <mali_kbase.h>
#include <linux/memory_group_manager.h>

#define KBASE_MEM_POOL_SMALL_PAGE_TABLE_ORDER 0U
#define KBASE_MEM_POOL_2MB_PAGE_TABLE_ORDER   9U

struct kbase_mem_pool {
	struct kbase_device *kbdev;
	size_t max_size;
	size_t cur_size;
	uint8_t order;
	uint8_t group_id;
	bool initialized;
	bool dying;
	struct kbase_mem_pool *next_pool;
};

struct kbase_mem_pool_group {
	struct kbase_mem_pool small[MEMORY_GROUP_MANAGER_NR_GROUPS];
	struct kbase_mem_pool large[MEMORY_GROUP_MANAGER_NR_GROUPS];
};

int kbase_mem_pool_init(struct kbase_mem_pool *pool, size_t max_size,
			size_t order, int group_id, struct kbase_device *kbdev);
void kbase_mem_pool_term(struct kbase_mem_pool *pool);
void kbase_mem_pool_mark_dying(struct kbase_mem_pool *pool);

#endif

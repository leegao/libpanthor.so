#ifndef _UKSHIM_MALI_KBASE_MEM_H_
#define _UKSHIM_MALI_KBASE_MEM_H_

#include <linux/list.h>
#include <linux/atomic.h>
#include <linux/memory_group_manager.h>

#define KBASE_MEM_POOL_SMALL_PAGE_TABLE_ORDER 0U
#define KBASE_MEM_POOL_2MB_PAGE_TABLE_ORDER   9U

#ifndef KBASE_INVALID_PHYSICAL_ADDRESS
#define KBASE_INVALID_PHYSICAL_ADDRESS ((phys_addr_t)0)
#endif


#define HUGE_PAGE (1ULL << 0)
#define HUGE_HEAD (1ULL << 1)
#define FROM_PARTIAL (1ULL << 2)
#define TAGGED_ADDR_MASK (~0xFFFULL)

static inline struct tagged_addr as_tagged(phys_addr_t phys)
{
	struct tagged_addr t = { .tagged_addr = phys };
	return t;
}

static inline struct tagged_addr as_tagged_tag(phys_addr_t phys, int tag)
{
	struct tagged_addr t = { .tagged_addr = phys | (phys_addr_t)tag };
	return t;
}

static inline phys_addr_t as_phys_addr_t(struct tagged_addr t)
{
	return t.tagged_addr & TAGGED_ADDR_MASK;
}

static inline bool is_huge(struct tagged_addr t)
{
	return (t.tagged_addr & HUGE_PAGE) != 0;
}

static inline bool is_huge_head(struct tagged_addr t)
{
	return (t.tagged_addr & HUGE_HEAD) != 0;
}

typedef unsigned int gfp_t;
static inline bool is_valid_addr(struct tagged_addr t)
{
	return as_phys_addr_t(t) != KBASE_INVALID_PHYSICAL_ADDRESS;
}


enum kbase_page_status {
	MEM_POOL = 0,
	ALLOCATED_MAPPED,
	PT_MAPPED,
	SPILLOVER_CLEAN,
	ALLOCATE_IN_PROGRESS,
	FREE_IN_PROGRESS,
	FREE_ISOLATED_IN_PROGRESS,
	FREE_PT_ISOLATED_IN_PROGRESS,
	SPILL_IN_PROGRESS,
	NOT_MOVABLE,
};

#ifndef PAGE_STATUS_GET
#define PAGE_STATUS_GET(status) ((enum kbase_page_status)((status) & 0x7FU))
#endif
#ifndef PAGE_STATUS_SET
#define PAGE_STATUS_SET(status, new_status) (((status) & ~0x7FU) | ((u8)(new_status) & 0x7FU))
#endif
#ifndef IS_PAGE_ISOLATED
#define IS_PAGE_ISOLATED(status) (((status) & 0x80U) != 0)
#endif

struct kbase_device;
struct kbase_mem_pool;

struct kbase_page_metadata {
	struct kbase_device *kbdev;
	dma_addr_t dma_addr;
	spinlock_t migrate_lock;
	struct semaphore cpu_map_lock;
	union {
		struct {
			struct kbase_mem_pool *pool;
			struct kbase_va_region *reg;
			u64 vpfn;
			struct kbase_mmu_table *mmut;
		} mapped;
		struct {
			struct kbase_mmu_table *mmut;
			u64 vpfn;
			int level;
			u64 pgd_vpfn_level[4];
		} pt_mapped;
		struct {
			struct kbase_mem_pool *pool;
		} mem_pool;
	} data;
	u8 status;
	u8 vmap_count;
	u8 group_id;
};

#ifndef _KBASE_UKSHIM_SHRINKER_DEFINED
#define _KBASE_UKSHIM_SHRINKER_DEFINED
struct shrink_control {
	unsigned long nr_to_scan;
	unsigned long nr_scanned;
	int nid;
};

struct shrinker {
	unsigned long (*count_objects)(struct shrinker *s, struct shrink_control *sc);
	unsigned long (*scan_objects)(struct shrinker *s, struct shrink_control *sc);
	int seeks;
	long batch;
	void *private_data;
};

#define DEFAULT_SEEKS 2
#define SHRINK_STOP (~0UL)
#define DEFINE_KBASE_SHRINKER struct shrinker
#endif
#define KBASE_INIT_RECLAIM(pool, member, name) (&(pool)->member)
#define KBASE_SET_RECLAIM(pool, member, obj) ((void)(pool), (void)(obj))
#define KBASE_REGISTER_SHRINKER(reclaim, name, pool) do { (void)(reclaim); (void)(name); (void)(pool); } while (0)
#define KBASE_UNREGISTER_SHRINKER(reclaim) ((void)(reclaim))
#define KBASE_GET_KBASE_DATA_FROM_SHRINKER(s, type, member) \
	container_of((s), type, member)

#ifndef KBASE_MEM_POOL_MAX_SIZE_KBDEV
#define KBASE_MEM_POOL_MAX_SIZE_KBDEV (SZ_64M >> PAGE_SHIFT)
#endif
#ifndef SZ_64M
#define SZ_64M 0x04000000U
#endif

struct kbase_mem_pool_config {
	size_t max_size;
};

struct kbase_mem_pool_group_config {
	struct kbase_mem_pool_config small[MEMORY_GROUP_MANAGER_NR_GROUPS];
	struct kbase_mem_pool_config large[MEMORY_GROUP_MANAGER_NR_GROUPS];
};

static inline size_t kbase_mem_pool_config_get_max_size(const struct kbase_mem_pool_config *const config)
{
	return config ? config->max_size : 0;
}

static inline void kbase_mem_pool_config_set_max_size(struct kbase_mem_pool_config *const config, size_t max_size)
{
	if (config)
		config->max_size = max_size;
}

struct kbase_mem_pool {
	struct list_head link_to_ctrl;
	struct kbase_device *kbdev;
	size_t cur_size;
	size_t max_size;
	atomic_t deferred_size;
	u8 order;
	u8 group_id;
	spinlock_t pool_lock;
	struct list_head page_list;
	struct list_head deferred_pages_list;
	DEFINE_KBASE_SHRINKER reclaim;
	struct kbase_mem_pool *next_pool;
	atomic_t isolation_in_progress_cnt;
	atomic_t defer_seq;
	bool dying;
	bool dont_reclaim;
	bool pool_supports_reclaim;
	bool reclaim_allowed;
};

struct kbase_mem_pool_group {
	struct kbase_mem_pool small[MEMORY_GROUP_MANAGER_NR_GROUPS];
	struct kbase_mem_pool large[MEMORY_GROUP_MANAGER_NR_GROUPS];
};

static inline void kbase_mem_pool_lock(struct kbase_mem_pool *pool)
{
	spin_lock(&pool->pool_lock);
}

static inline void kbase_mem_pool_unlock(struct kbase_mem_pool *pool)
{
	spin_unlock(&pool->pool_lock);
}

static inline size_t kbase_mem_pool_size(struct kbase_mem_pool *pool)
{
	return pool ? pool->cur_size : 0;
}

static inline size_t kbase_mem_pool_max_size(struct kbase_mem_pool *pool)
{
	return pool ? pool->max_size : 0;
}

size_t kbase_mem_pool_deferred_list_size(struct kbase_mem_pool *pool);

static inline struct kbase_page_metadata *kbase_page_private(struct page *p)
{
	return p ? (struct kbase_page_metadata *)p->private_data : NULL;
}

static inline dma_addr_t kbase_dma_addr(struct page *p)
{
	struct kbase_page_metadata *md = kbase_page_private(p);
	return md ? md->dma_addr : (p ? (dma_addr_t)p->phys_addr : 0);
}

static inline dma_addr_t kbase_dma_addr_as_priv(struct page *p)
{
	return p ? (dma_addr_t)p->phys_addr : 0;
}

static inline void kbase_set_dma_addr_as_priv(struct page *p, dma_addr_t addr)
{
	if (p)
		p->phys_addr = (phys_addr_t)addr;
}
static inline void kbase_clear_dma_addr_as_priv(struct page *p)
{
	if (p)
		p->private_data = NULL;
}

bool kbase_is_page_migration_enabled(void);

int kbase_mem_pool_init(struct kbase_mem_pool *pool, const struct kbase_mem_pool_config *config,
			unsigned int order, int group_id, struct kbase_device *kbdev,
			struct kbase_mem_pool *next_pool);
int kbase_mem_pool_init_no_reclaim(struct kbase_mem_pool *pool, size_t max_size,
				   unsigned int order, int group_id, struct kbase_device *kbdev);
void kbase_mem_pool_term(struct kbase_mem_pool *pool);
void kbase_mem_pool_mark_dying(struct kbase_mem_pool *pool);
struct page *kbase_mem_pool_alloc(struct kbase_mem_pool *pool);
struct page *kbase_mem_pool_alloc_locked(struct kbase_mem_pool *pool);
void kbase_mem_pool_free(struct kbase_mem_pool *pool, struct page *page, bool dirty);
void kbase_mem_pool_free_locked(struct kbase_mem_pool *pool, struct page *p, bool dirty);
int kbase_mem_pool_alloc_pages(struct kbase_mem_pool *pool, size_t nr_4k_pages,
			       struct tagged_addr *pages, bool partial_allowed,
			       struct task_struct *page_owner);
int kbase_mem_pool_alloc_pages_locked(struct kbase_mem_pool *pool, size_t nr_4k_pages,
				      struct tagged_addr *pages);
void kbase_mem_pool_free_pages(struct kbase_mem_pool *pool, size_t nr_pages,
			       struct tagged_addr *pages, bool dirty, bool reclaimed);
void kbase_mem_pool_free_pages_locked(struct kbase_mem_pool *pool, size_t nr_pages,
				      struct tagged_addr *pages, bool dirty, bool reclaimed);
int kbase_mem_pool_grow(struct kbase_mem_pool *pool, size_t nr_to_grow,
			struct task_struct *page_owner);
void kbase_mem_pool_trim(struct kbase_mem_pool *pool, size_t new_size);
void kbase_mem_pool_set_max_size(struct kbase_mem_pool *pool, size_t max_size);
struct page *kbase_mem_alloc_page(struct kbase_mem_pool *pool);
void kbase_mem_pool_free_pages_from_deferred_list(struct kbase_mem_pool *pool, bool from_defer_ctrl);

/* Backing helpers implemented in kbase_ko_gpuprops_backend.c */
struct page *kbase_ko_alloc_backing_page(struct kbase_device *kbdev, unsigned int order,
					 int group_id, bool zero);
void kbase_ko_free_backing_page(struct kbase_device *kbdev, struct page *p, unsigned int order);
phys_addr_t page_to_phys(struct page *p);
struct page *phys_to_page(phys_addr_t phys);
bool kbase_alloc_page_metadata(struct kbase_device *kbdev, struct page *p, dma_addr_t dma_addr,
			       u8 group_id);
void kbase_free_page_later(struct kbase_device *kbdev, struct page *p);
void kbase_csf_scheduler_pages_defer_ctrl_add_pool(struct kbase_mem_pool *pool);
void kbase_csf_scheduler_pages_defer_ctrl_drop_pool(struct kbase_mem_pool *pool, bool from_defer_ctrl);
u32 kbase_csf_scheduler_get_protm_seq_num(struct kbase_device *kbdev);
bool is_csf_scheduler_protm_seq_completed(struct kbase_device *kbdev, u32 seq_num);
bool kbase_mem_is_pmode_deferral_required(struct kbase_device *kbdev);
unsigned int kbase_get_timeout_ms(struct kbase_device *kbdev, enum kbase_timeout_selector selector);

#endif

#ifndef _MALI_KBASE_UKSHIM_H_
#define _MALI_KBASE_UKSHIM_H_

#include <errno.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>
#include <pthread.h>
#include <fcntl.h>

#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>
#include <gpu/arm/midgard/mali_gpu_props.h>
#include <gpu/arm/midgard/gpu/mali_kbase_gpu_coherency.h>
#include <gpu/arm/midgard/csf/mali_base_csf_kernel.h>
#ifndef GPU_ASN_HASH_COUNT
#define GPU_ASN_HASH_COUNT 3U
#endif
#include <mali_kbase_gpuprops_types.h>

#include <linux/types.h>
#include <linux/list.h>
typedef u64 dma_addr_t;

#ifndef CONFIG_SYNC_FILE
#define CONFIG_SYNC_FILE 1
#endif
#ifndef CONFIG_MALI_NO_MALI
#define CONFIG_MALI_NO_MALI 0
#endif

#ifndef IS_ENABLED
#define __UKSHIM_ARG_PLACEHOLDER_1 0,
#define __ukshim_take_second_arg(__ignored, val, ...) val
#define __ukshim_is_defined(x) ___ukshim_is_defined(x)
#define ___ukshim_is_defined(val) ____ukshim_is_defined(__UKSHIM_ARG_PLACEHOLDER_##val)
#define ____ukshim_is_defined(arg1_or_junk) __ukshim_take_second_arg(arg1_or_junk 1, 0)
#define IS_ENABLED(option) __ukshim_is_defined(option)
#endif

#ifndef KERNEL_VERSION
#define KERNEL_VERSION(a, b, c) (((a) << 16) + ((b) << 8) + ((c) > 255 ? 255 : (c)))
#endif
#ifndef LINUX_VERSION_CODE
#define LINUX_VERSION_CODE KERNEL_VERSION(6, 1, 0)
#endif

#ifndef __stringify_1
#define __stringify_1(x...) #x
#define __stringify(x...)   __stringify_1(x)
#endif

#ifndef WARN_ON
static inline int __ukshim_warn_on(int c) { return c; }
#define WARN_ON(x) __ukshim_warn_on(!!(x))
#endif
#ifndef GPU_L2_SLICE_HASH_COUNT
#define GPU_L2_SLICE_HASH_COUNT 3U
#endif
#ifndef THREAD_FEATURES_IMPLEMENTATION_TECHNOLOGY_FPGA
#define THREAD_FEATURES_IMPLEMENTATION_TECHNOLOGY_FPGA 2U
#endif
#ifndef THREAD_FEATURES_IMPLEMENTATION_TECHNOLOGY_NO_MALI
#define THREAD_FEATURES_IMPLEMENTATION_TECHNOLOGY_NO_MALI 3U
#define THREAD_FEATURES_IMPLEMENTATION_TECHNOLOGY_SOFTWARE 3U
#endif
#ifndef U32_MAX
#define U32_MAX ((u32)~0U)
#endif
#ifndef L2_FEATURES_CACHE_SIZE_GET
#define L2_FEATURES_CACHE_SIZE_GET(x) (((x) >> 16) & 0xffU)
#endif
#ifndef L2_CONFIG_L2_SLICE_HASH_ENABLE_MASK
#define L2_CONFIG_L2_SLICE_HASH_ENABLE_MASK (1U << 2)
#endif
#ifndef of_machine_is_compatible
static inline bool of_machine_is_compatible(const char *s) { (void)s; return false; }
#endif
struct device_node;
#ifndef of_property_read_u8
static inline int of_property_read_u8(const struct device_node *np, const char *name, u8 *out) { (void)np; (void)name; (void)out; return -EINVAL; }
#endif

#ifndef __user
#define __user
#endif
#ifndef likely
#define likely(x)   __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)
#endif
#ifndef ARRAY_SIZE
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#endif
#ifndef BIT
#define BIT(n) (1UL << (n))
#endif
#ifndef BIT_ULL
#define BIT_ULL(n) (1ULL << (n))
#endif
#ifndef BITS_PER_BYTE
#define BITS_PER_BYTE 8U
#endif
#ifndef PAGE_SHIFT
#define PAGE_SHIFT 12U
#endif
#ifndef PAGE_SIZE
#define PAGE_SIZE (1UL << PAGE_SHIFT)
#endif
#ifndef PAGE_MASK
#define PAGE_MASK (~(PAGE_SIZE - 1UL))
#endif
#ifndef GFP_KERNEL
#define GFP_KERNEL 0
#endif
#ifndef MALI_USE_CSF
#define MALI_USE_CSF 1
#endif
#ifndef KBASE_DRV_NAME
#define KBASE_DRV_NAME "mali"
#endif

#ifndef min
#define min(a, b) ({ __typeof__(a) _min_a = (a); __typeof__(b) _min_b = (b); _min_a < _min_b ? _min_a : _min_b; })
#endif
static inline bool is_power_of_2(unsigned long n)
{
	return n != 0 && (n & (n - 1UL)) == 0;
}

static inline int scnprintf(char *buf, size_t size, const char *fmt, ...)
{
	if (!buf || size == 0)
		return 0;
	va_list ap;
	va_start(ap, fmt);
	int n = vsnprintf(buf, size, fmt, ap);
	va_end(ap);
	if (n < 0)
		return 0;
	if ((size_t)n >= size)
		return (int)(size - 1U);
	return n;
}

typedef struct { volatile int counter; } atomic_t;
static inline int atomic_read(const atomic_t *v) { return __atomic_load_n(&v->counter, __ATOMIC_SEQ_CST); }
static inline void atomic_set(atomic_t *v, int i) { __atomic_store_n(&v->counter, i, __ATOMIC_SEQ_CST); }
static inline void atomic_inc(atomic_t *v) { __atomic_add_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
static inline void atomic_dec(atomic_t *v) { __atomic_sub_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }

typedef atomic_t kbase_refcount_t;
static inline void kbase_refcount_set(kbase_refcount_t *r, int n) { atomic_set(r, n); }
static inline void kbase_refcount_inc(kbase_refcount_t *r) { atomic_inc(r); }
static inline bool kbase_refcount_dec_and_test(kbase_refcount_t *r)
{
	return __atomic_sub_fetch(&r->counter, 1, __ATOMIC_SEQ_CST) == 0;
}

struct mutex { int locked; };
static inline void mutex_lock(struct mutex *m) { if (m) m->locked = 1; }
static inline void mutex_unlock(struct mutex *m) { if (m) m->locked = 0; }
static inline void lockdep_assert_held(const struct mutex *m) { (void)m; }

static inline void *kzalloc(size_t sz, int gfp) { (void)gfp; return calloc(1, sz); }
static inline void kfree(const void *p) { free((void *)p); }
static inline unsigned long hweight64(u64 w) { return (unsigned long)__builtin_popcountll(w); }
static inline unsigned long hweight32(u32 w) { return (unsigned long)__builtin_popcount(w); }

#define CSTD_UNUSED(x) ((void)(x))
#ifndef BUILD_BUG_ON
#define BUILD_BUG_ON(cond) ((void)sizeof(char[1 - 2 * !!(cond)]))
#endif
#ifndef WRITE_ONCE
#define WRITE_ONCE(x, val) (*(volatile __typeof__(x) *)&(x) = (val))
#endif
#ifndef READ_ONCE
#define READ_ONCE(x) (*(const volatile __typeof__(x) *)&(x))
#endif
#ifndef THIS_MODULE
#define THIS_MODULE ((struct module *)0)
#endif
#ifndef pr_warn_once
#define pr_warn_once(fmt, ...) do { (void)(fmt); } while (0)
#endif
typedef unsigned int vm_fault_t;
typedef unsigned long pgprot_t;
typedef unsigned int gfp_t;
struct vm_area_struct { unsigned long vm_start, vm_end; };
struct file_operations { struct module *owner; };
typedef struct { int dummy; } wait_queue_head_t;
static inline void init_waitqueue_head(wait_queue_head_t *wq) { if (wq) wq->dummy = 0; }
static inline void wake_up_interruptible(wait_queue_head_t *wq) { (void)wq; }
static inline void wake_up_all(wait_queue_head_t *wq) { (void)wq; }
#ifndef MMA_VIOLATION
#define MMA_VIOLATION 0
#endif
#ifndef PTE_PBHA_SHIFT
#define PTE_PBHA_SHIFT 59
#define PTE_PBHA_MASK  (0xFULL << PTE_PBHA_SHIFT)
#endif
#ifndef PTE_RES_BIT_MULTI_AS_SHIFT
#define PTE_RES_BIT_MULTI_AS_SHIFT 63
#endif
#ifndef MEMORY_GROUP_MANAGER_NR_GROUPS
#define MEMORY_GROUP_MANAGER_NR_GROUPS BASE_MEM_GROUP_COUNT
#endif
#ifndef CSF_KERNEL_DOORBELL_NR
#define CSF_KERNEL_DOORBELL_NR 0U
#endif
#ifndef KBASE_KTRACE_ADD
#define KBASE_KTRACE_ADD(kbdev, code, kctx, info) do { (void)(kbdev); (void)(kctx); (void)(info); } while (0)
#endif
#ifndef CONFIG_PM
#define CONFIG_PM 0
#endif
struct kbase_mmu_setup {
	u64 transtab;
	u64 memattr;
	u64 transcfg;
};
struct kbase_as {
	int number;
	struct kbase_mmu_setup current_setup;
};

#define KBASE_EXPORT_TEST_API(fn)
#define KBASE_DEBUG_ASSERT(cond) do { (void)(cond); } while (0)
#define KBASE_REG_CPU_CACHED (1U << 2)
#define KBASE_REG_GPU_CACHED (1U << 3)
#define KBASE_L2_SLICE_HASH_COUNT 3U

#define pr_err(fmt, ...)        do { (void)(fmt); } while (0)
#define dev_notice(dev, fmt, ...) ((void)(dev))
#define dev_info(dev, fmt, ...) ((void)(dev))
#define dev_warn(dev, fmt, ...) ((void)(dev))
#define dev_err(dev, fmt, ...)  ((void)(dev))
#define dev_dbg(dev, fmt, ...)  ((void)(dev))

enum dma_data_direction {
	DMA_BIDIRECTIONAL = 0,
	DMA_TO_DEVICE = 1,
	DMA_FROM_DEVICE = 2,
	DMA_NONE = 3,
};

struct device_node;
struct clk;
struct module { int refcnt; };
static inline void module_put(struct module *m) { if (m) m->refcnt--; }

struct device {
	struct device_node *of_node;
};

struct kbase_disjoint_event {
	atomic_t count;
	atomic_t state;
};

#ifndef BITS_PER_LONG
#define BITS_PER_LONG (sizeof(unsigned long) * 8U)
#endif
#ifndef BITS_TO_LONGS
#define BITS_TO_LONGS(nr) (((nr) + BITS_PER_LONG - 1U) / BITS_PER_LONG)
#endif
static inline void set_bit(unsigned int nr, unsigned long *addr)
{
	addr[nr / BITS_PER_LONG] |= (1UL << (nr % BITS_PER_LONG));
}
static inline void clear_bit(unsigned int nr, unsigned long *addr)
{
	addr[nr / BITS_PER_LONG] &= ~(1UL << (nr % BITS_PER_LONG));
}
static inline bool test_bit(unsigned int nr, const unsigned long *addr)
{
	return ((addr[nr / BITS_PER_LONG] >> (nr % BITS_PER_LONG)) & 1UL) != 0;
}
static inline unsigned long find_next_bit(const unsigned long *addr, unsigned long size,
					  unsigned long offset)
{
	for (unsigned long i = offset; i < size; i++) {
		if (test_bit((unsigned int)i, addr))
			return i;
	}
	return size;
}
static inline unsigned long find_first_bit(const unsigned long *addr, unsigned long size)
{
	return find_next_bit(addr, size, 0);
}

/* Minimal dma_fence ABI for unmodified mali_kbase_fence_ops.c & mali_kbase_csf_sync.c */
struct dma_fence;
struct dma_fence_ops {
	const char *(*get_driver_name)(struct dma_fence *fence);
	const char *(*get_timeline_name)(struct dma_fence *fence);
	bool (*enable_signaling)(struct dma_fence *fence);
	long (*wait)(struct dma_fence *fence, bool intr, long timeout);
	void (*release)(struct dma_fence *fence);
	void (*fence_value_str)(struct dma_fence *fence, char *str, int size);
};

struct dma_fence {
	const struct dma_fence_ops *ops;
	u64 context;
	u64 seqno;
	atomic_t refcount;
	int status; /* >0 signaled, 0 active, <0 error */
};

long dma_fence_default_wait(struct dma_fence *fence, bool intr, long timeout);
static inline int dma_fence_get_status(struct dma_fence *fence)
{
	return fence ? fence->status : 0;
}
int anon_inode_getfd(const char *name, const struct file_operations *fops, void *priv, int flags);
struct dma_fence *sync_file_get_fence(int fd);
static inline struct dma_fence *dma_fence_get(struct dma_fence *fence)
{
	if (fence)
		atomic_inc(&fence->refcount);
	return fence;
}
static inline void dma_fence_put(struct dma_fence *fence)
{
	if (!fence)
		return;
	if (__atomic_sub_fetch(&fence->refcount.counter, 1, __ATOMIC_SEQ_CST) == 0) {
		if (fence->ops && fence->ops->release)
			fence->ops->release(fence);
		else
			kfree(fence);
	}
}

/* Minimal page/vmap shims for unmodified mali_kbase_csf_sync.c ringbuffer reader */
typedef uint64_t phys_addr_t;
typedef struct { pthread_mutex_t m; } spinlock_t;
static inline void spin_lock_init(spinlock_t *l) { pthread_mutex_init(&l->m, NULL); }
static inline void spin_lock(spinlock_t *l) { pthread_mutex_lock(&l->m); }
static inline void spin_unlock(spinlock_t *l) { pthread_mutex_unlock(&l->m); }
#define spin_lock_irqsave(l, f) do { (void)(f); spin_lock(l); } while (0)
#define spin_unlock_irqrestore(l, f) do { (void)(f); spin_unlock(l); } while (0)

struct work_struct { int dummy; };
struct workqueue_struct { int dummy; };
static inline bool queue_work(struct workqueue_struct *wq, struct work_struct *w)
{
	(void)wq; (void)w; return false;
}

struct page {
	void *va;
	struct list_head lru;
	void *private_data;
	phys_addr_t phys_addr;
	unsigned int order;
	int refcount;
};
struct tagged_addr {
	phys_addr_t tagged_addr;
};
#define VM_MAP 0x4UL
#define PAGE_KERNEL 0UL
static inline unsigned long pgprot_noncached(unsigned long p) { return p; }
struct page *phys_to_page(phys_addr_t phys);
static inline struct page *as_page(struct tagged_addr t) {
	struct page *p = phys_to_page(t.tagged_addr & ~0xFFFULL);
	return p ? p : (struct page *)(uintptr_t)t.tagged_addr;
}
static inline void *vmap(struct page **pages, unsigned int count,
			 unsigned long flags, unsigned long prot)
{
	(void)count; (void)flags; (void)prot;
	return (pages && pages[0]) ? pages[0]->va : NULL;
}
static inline void vunmap(const void *addr) { (void)addr; }

/* CSF KCPU & GPU queue structs for unmodified mali_kbase_csf_sync.c */
#define KBASEP_MAX_KCPU_QUEUES 32U
#define KBASEP_KCPU_QUEUE_SIZE 256U
#define KBASEP_MAX_CSG_SLOTS   8U

struct kbase_jd_atom;
struct kbase_context;
struct kbase_queue_group;

struct kbase_kcpu_command_fence_info {
	struct dma_fence *fence;
	bool force_signaled;
};

static inline bool kbase_kcpu_command_fence_has_force_signaled(
	const struct kbase_kcpu_command_fence_info *info)
{
	return info ? info->force_signaled : false;
}

struct kbase_kcpu_command_cqs_wait_info {
	struct base_cqs_wait_info *objs;
	u32 nr_objs;
};
struct kbase_kcpu_command_cqs_set_info {
	struct base_cqs_set *objs;
	u32 nr_objs;
};
struct kbase_kcpu_command_cqs_wait_operation_info {
	struct base_cqs_wait_operation_info *objs;
	u32 nr_objs;
};
struct kbase_kcpu_command_cqs_set_operation_info {
	struct base_cqs_set_operation_info *objs;
	u32 nr_objs;
};

struct kbase_kcpu_command {
	u8 type;
	union {
		struct kbase_kcpu_command_fence_info fence;
		struct kbase_kcpu_command_cqs_wait_info cqs_wait;
		struct kbase_kcpu_command_cqs_set_info cqs_set;
		struct kbase_kcpu_command_cqs_wait_operation_info cqs_wait_operation;
		struct kbase_kcpu_command_cqs_set_operation_info cqs_set_operation;
	} info;
};

struct kbase_kcpu_command_queue {
	struct mutex lock;
	u8 id;
	u8 start_offset;
	u16 num_pending_cmds;
	bool command_started;
	struct kbase_kcpu_command commands[KBASEP_KCPU_QUEUE_SIZE];
};

struct kbase_mem_phy_alloc {
	struct tagged_addr *pages;
};
struct kbase_va_region {
	struct kbase_mem_phy_alloc *gpu_alloc;
};
struct kbase_vmap_struct {
	void *addr;
};

struct kbase_queue {
	struct kbase_context *kctx;
	struct kbase_queue_group *group;
	struct kbase_va_region *queue_reg;
	u64 *user_io_addr;
	u32 size;
	u8 csi_index;
	bool enabled;
};

struct kbase_queue_group {
	struct kbase_context *kctx;
	u8 handle;
	s8 csg_nr;
	struct kbase_queue *bound_queues[BASEP_GPU_QUEUE_PER_QUEUE_GROUP_MAX];
};

struct kbase_csf_csg_slot {
	struct kbase_queue_group *resident_group;
};

struct kbase_cqs_va_map {
	u64 gpu_va;
	void *host_va;
};

struct kbase_context {
	struct kbase_device *kbdev;
	u32 id;
	pid_t tgid;
	struct {
		struct {
			struct mutex lock;
			unsigned long in_use[BITS_TO_LONGS(KBASEP_MAX_KCPU_QUEUES)];
			struct kbase_kcpu_command_queue *array[KBASEP_MAX_KCPU_QUEUES];
		} kcpu_queues;
		struct {
			struct list_head callback_list;
			struct list_head error_list;
			spinlock_t lock;
			atomic_t event_signal_cnt;
		} event;
	} csf;
	wait_queue_head_t event_queue;
	atomic_t event_count;
	bool event_closed;
	struct kbase_cqs_va_map cqs_maps[16];
	size_t cqs_map_count;
};

void *kbase_phy_alloc_mapping_get(struct kbase_context *kctx, u64 gpu_addr,
				  struct kbase_vmap_struct **mapping);
void kbase_phy_alloc_mapping_put(struct kbase_context *kctx,
				 struct kbase_vmap_struct *mapping);


#ifndef max
#define max(a, b) ({ __typeof__(a) _max_a = (a); __typeof__(b) _max_b = (b); _max_a > _max_b ? _max_a : _max_b; })
#endif
#ifndef WARN_ON_ONCE
#define WARN_ON_ONCE(x) WARN_ON(x)
#endif
#ifndef KBASE_EXPORT_TEST_API
#define KBASE_EXPORT_TEST_API(sym)
#endif
#ifndef CSTD_UNUSED
#define CSTD_UNUSED(x) ((void)(x))
#endif
#ifndef GFP_HIGHUSER
#define GFP_HIGHUSER 0
#endif
#ifndef GFP_HIGHUSER_MOVABLE
#define GFP_HIGHUSER_MOVABLE 0
#endif
#ifndef __GFP_ZERO
#define __GFP_ZERO 0x100U
#endif
#ifndef __GFP_NOWARN
#define __GFP_NOWARN 0x200U
#endif
#ifndef __GFP_NORETRY
#define __GFP_NORETRY 0x400U
#endif
#ifndef __GFP_COMP
#define __GFP_COMP 0x800U
#endif
#ifndef PF_EXITING
#define PF_EXITING 0x00000004U
#endif
#ifndef CSF_GPU_RESET_TIMEOUT
#define CSF_GPU_RESET_TIMEOUT 0
#endif
#ifndef CSF_SCHED_PROTM_PROGRESS_TIMEOUT
#define CSF_SCHED_PROTM_PROGRESS_TIMEOUT 1
#endif

struct task_struct {
	unsigned int flags;
	pid_t pid;
	char comm[16];
};

static inline bool fatal_signal_pending(struct task_struct *t)
{
	(void)t;
	return false;
}

static inline void cond_resched(void) {}
static inline void might_sleep(void) {}
static inline void msleep(unsigned int ms) { (void)ms; }
#ifndef lockdep_assert_held
#define lockdep_assert_held(l) ((void)(l))
#endif

#include <mali_kbase_mem.h>

struct memory_group_manager_device;
struct memory_group_manager_import_data {
	int type;
};
struct memory_group_manager_ops {
	struct page *(*mgm_alloc_page)(struct memory_group_manager_device *mgm_dev,
				       unsigned int group_id, gfp_t gfp_mask,
				       unsigned int order);
	void (*mgm_free_page)(struct memory_group_manager_device *mgm_dev,
			      unsigned int group_id, struct page *page,
			      unsigned int order);
	int (*mgm_get_import_memory_id)(struct memory_group_manager_device *mgm_dev,
					struct memory_group_manager_import_data *import_data);
	vm_fault_t (*mgm_vmf_insert_pfn_prot)(struct memory_group_manager_device *mgm_dev,
					      unsigned int group_id,
					      struct vm_area_struct *vma,
					      unsigned long addr, unsigned long pfn,
					      pgprot_t pgprot);
	u64 (*mgm_update_gpu_pte)(struct memory_group_manager_device *mgm_dev,
				  unsigned int group_id, unsigned int pbha_id,
				  unsigned int pte_flags, int mmu_level, u64 pte);
	u64 (*mgm_pte_to_original_pte)(struct memory_group_manager_device *mgm_dev,
				       unsigned int group_id, int mmu_level, u64 pte);
	bool (*mgm_get_import_memory_cached_access_permitted)(
		struct memory_group_manager_device *mgm_dev,
		struct memory_group_manager_import_data *import_data);
};
struct page *alloc_pages(gfp_t gfp_mask, unsigned int order);
void __free_pages(struct page *page, unsigned int order);
static inline vm_fault_t vmf_insert_pfn_prot(struct vm_area_struct *vma,
					     unsigned long addr, unsigned long pfn,
					     pgprot_t pgprot)
{
	(void)vma; (void)addr; (void)pfn; (void)pgprot;
	return 0;
}
struct memory_group_manager_device {
	struct memory_group_manager_ops ops;
	void *data;
};

struct kbase_mem_migrate {
	bool inode_allocated;
	struct workqueue_struct *free_pages_workq;
	struct work_struct free_pages_work;
};

struct kbase_csf_protm_mem_pages_defer_ctrl {
	struct mutex lock;
	int pools_term_wq;
};
static inline unsigned long msecs_to_jiffies(unsigned int m) { return (unsigned long)m; }
static inline void cpu_relax(void) { __asm__ __volatile__("" ::: "memory"); }
#define wait_event_timeout(wq, condition, timeout) ((void)(wq), (condition) ? (long)(timeout) : 0L)

static inline dma_addr_t dma_map_page(struct device *dev, struct page *p,
				      unsigned long offset, size_t size,
				      enum dma_data_direction dir)
{
	(void)dev; (void)size; (void)dir;
	return p ? (dma_addr_t)(p->phys_addr + offset) : 0;
}

static inline void dma_unmap_page(struct device *dev, dma_addr_t addr,
				  size_t size, enum dma_data_direction dir)
{
	(void)dev; (void)addr; (void)size; (void)dir;
}

static inline int dma_mapping_error(struct device *dev, dma_addr_t addr)
{
	(void)dev;
	return addr == 0;
}

static inline void *kmap_atomic(struct page *p)
{
	return p ? p->va : NULL;
}

static inline void kunmap_atomic(void *addr)
{
	(void)addr;
}

static inline void clear_highpage(struct page *p)
{
	if (p && p->va)
		memset(p->va, 0, PAGE_SIZE << p->order);
}

static inline void set_page_private(struct page *p, unsigned long priv)
{
	if (p)
		p->private_data = (void *)(uintptr_t)priv;
}

static inline unsigned long page_private(struct page *p)
{
	return p ? (unsigned long)(uintptr_t)p->private_data : 0UL;
}

void kbase_sync_single_for_device(struct kbase_device *kbdev, dma_addr_t handle, size_t size, enum dma_data_direction dir);

struct kbase_device {
	struct device *dev;
	struct device dev_storage;
	struct clk *clocks[2];
	unsigned int nr_clocks;
	struct kbase_gpu_props gpu_props;
	struct kbase_disjoint_event disjoint_event;
	spinlock_t hwaccess_lock;
	struct {
		atomic_t active_count;
		struct {
			bool db_mirror_interrupt_enabled;
			bool gpu_sleep_mode_active;
		} backend;
	} pm;
	struct kbase_as as[16];
	atomic_t live_fence_metadata;
	u8 l2_size_override;
	u8 l2_hash_override;
	u32 l2_hash_values[KBASE_L2_SLICE_HASH_COUNT];
	bool l2_hash_values_override;
	u64 current_gpu_coherency_mode;
	u32 system_coherency;
	bool gpu_props_init_done;
	unsigned long hw_issues_mask[8];
	unsigned long hw_features_mask[8];
	struct {
		struct {
			u32 group_num;
		} global_iface;
		struct {
			struct kbase_csf_csg_slot csg_slots[KBASEP_MAX_CSG_SLOTS];
			struct kbase_csf_protm_mem_pages_defer_ctrl pages_defer_ctrl;
		} scheduler;
	} csf;
	struct memory_group_manager_device *mgm_dev;
	struct memory_group_manager_device default_mgm_dev;
	struct kbase_mem_migrate mem_migrate;
};

static inline void dma_sync_single_for_device(struct device *dev, dma_addr_t addr,
					      size_t size, enum dma_data_direction dir)
{
	(void)dev; (void)addr; (void)size; (void)dir;
}

static inline void dma_sync_single_for_cpu(struct device *dev, dma_addr_t addr,
					   size_t size, enum dma_data_direction dir)
{
	(void)dev; (void)addr; (void)size; (void)dir;
}

#include <mali_kbase_hwconfig_features.h>
#include <mali_kbase_hwconfig_issues.h>
#include <mali_kbase_hw.h>

/* Disjoint event API from unmodified mali_kbase_disjoint_events.c */
void kbase_disjoint_init(struct kbase_device *kbdev);
void kbase_disjoint_event(struct kbase_device *kbdev);
void kbase_disjoint_state_up(struct kbase_device *kbdev);
void kbase_disjoint_state_down(struct kbase_device *kbdev);
void kbase_disjoint_event_potential(struct kbase_device *kbdev);
u32 kbase_disjoint_event_get(struct kbase_device *kbdev);
void kbase_csf_ring_doorbell(struct kbase_device *kbdev, int doorbell_nr);
#ifndef WARN
#define WARN(cond, fmt, ...) WARN_ON(cond)
#endif
enum kbase_csf_event_callback_action {
	KBASE_CSF_EVENT_CALLBACK_KEEP = 0,
	KBASE_CSF_EVENT_CALLBACK_REMOVE,
};
struct kbase_csf_notification {
	struct list_head link;
	struct base_csf_notification data;
};
static inline bool kbase_debug_csf_fault_dump_complete(struct kbase_device *kbdev)
{
	(void)kbdev;
	return true;
}
static inline void kbase_event_wakeup(struct kbase_context *kctx)
{
	if (kctx) {
		atomic_inc(&kctx->event_count);
		wake_up_interruptible(&kctx->event_queue);
	}
}

static inline u64 kbase_totalram_pages(void)
{
	return (4ULL * 1024ULL * 1024ULL * 1024ULL) >> PAGE_SHIFT;
}

#endif /* _MALI_KBASE_UKSHIM_H_ */

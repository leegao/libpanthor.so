#ifndef _MALI_KBASE_UKSHIM_H_
#define _MALI_KBASE_UKSHIM_H_

#include <errno.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifndef ULONG_MAX
#define ULONG_MAX (~0UL)
#endif
#ifndef LONG_MAX
#define LONG_MAX ((long)(~0UL >> 1))
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>
#include <pthread.h>
#include <fcntl.h>
#include <time.h>
#ifndef UINT_MAX
#define UINT_MAX (~0U)
#endif

#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>
#include <gpu/arm/midgard/mali_gpu_props.h>
#include <gpu/arm/midgard/gpu/mali_kbase_gpu_coherency.h>
#include <gpu/arm/midgard/csf/mali_base_csf_kernel.h>
#ifndef BASEP_GPU_QUEUE_PER_QUEUE_GROUP_MAX
#define BASEP_GPU_QUEUE_PER_QUEUE_GROUP_MAX 8
#ifndef MAX_SUPPORTED_STREAMS_PER_GROUP
#define MAX_SUPPORTED_STREAMS_PER_GROUP 8
#endif
#ifndef MAX_SUPPORTED_CSGS
#define MAX_SUPPORTED_CSGS 31
#endif
#ifndef CSF_NUM_DOORBELL
#define CSF_NUM_DOORBELL 32
#endif
#endif
#ifndef GPU_L2_SLICE_HASH_COUNT
#define GPU_L2_SLICE_HASH_COUNT 3
#endif
#ifndef GPU_ASN_HASH_COUNT
#define GPU_ASN_HASH_COUNT GPU_L2_SLICE_HASH_COUNT
#endif
#include <linux/types.h>
#include <mali_kbase_gpuprops_types.h>
#include <linux/list.h>
#include <linux/moduleparam.h>
#ifndef min_t
#define min_t(type, x, y) ({ type __min1 = (x); type __min2 = (y); __min1 < __min2 ? __min1 : __min2; })
#endif
#ifndef max_t
#define max_t(type, x, y) ({ type __max1 = (x); type __max2 = (y); __max1 > __max2 ? __max1 : __max2; })
#endif
typedef u64 dma_addr_t;

#ifndef CONFIG_SYNC_FILE
#define CONFIG_SYNC_FILE 1
#endif
#ifndef CONFIG_X86_64
#define CONFIG_X86_64 1
#endif
#ifndef KBASEP_AS_NR_INVALID
#define KBASEP_AS_NR_INVALID (-1)
#endif
#ifndef min_t
#define min_t(type, x, y) ({ type __x = (x); type __y = (y); __x < __y ? __x : __y; })
#endif
typedef unsigned int gfp_t;
#ifndef CONFIG_MALI_NO_MALI
#define CONFIG_MALI_NO_MALI 0
#endif
#ifndef CONFIG_MALI_REAL_HW
#define CONFIG_MALI_REAL_HW 1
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
#ifndef THREAD_FEATURES_IMPLEMENTATION_TECHNOLOGY_FPGA
#define THREAD_FEATURES_IMPLEMENTATION_TECHNOLOGY_FPGA 2U
#endif
#ifndef U32_MAX
#ifndef U8_MAX
#define U8_MAX ((u8)~0U)
#endif
#define U32_MAX ((u32)~0U)
#endif
#ifndef of_machine_is_compatible
static inline bool of_machine_is_compatible(const char *s) { (void)s; return false; }
#endif
struct device_node;
#ifndef of_property_read_u8
static inline int of_property_read_u8(const struct device_node *np, const char *name, u8 *out) { (void)np; (void)name; (void)out; return -EINVAL; }
#endif
#ifndef of_property_count_elems_of_size
static inline int of_property_count_elems_of_size(const struct device_node *np, const char *propname, int elem_size) { (void)np; (void)propname; (void)elem_size; return -EINVAL; }
#endif
#ifndef of_property_read_u32_array
static inline int of_property_read_u32_array(const struct device_node *np, const char *propname, u32 *out_values, size_t sz) { (void)np; (void)propname; (void)out_values; (void)sz; return -EINVAL; }
#endif
#ifndef of_get_child_by_name
static inline struct device_node *of_get_child_by_name(const struct device_node *node, const char *name) { (void)node; (void)name; return NULL; }
#endif
#ifndef of_node_put
static inline void of_node_put(struct device_node *node) { (void)node; }
#endif
#ifndef of_property_read_u32
static inline int of_property_read_u32(const struct device_node *np, const char *propname, u32 *out_value) { (void)np; (void)propname; (void)out_value; return -EINVAL; }
#endif
#ifndef of_property_read_bool
static inline bool of_property_read_bool(const struct device_node *np, const char *propname) { (void)np; (void)propname; return false; }
#endif
#ifndef of_get_property
static inline const void *of_get_property(const struct device_node *node, const char *name, int *lenp) { (void)node; (void)name; if (lenp) *lenp = 0; return NULL; }
#endif
#ifndef of_property_read_string
static inline int of_property_read_string(const struct device_node *np, const char *propname, const char **out_string) { (void)np; (void)propname; (void)out_string; return -EINVAL; }
#endif
#ifndef sysfs_streq
static inline bool sysfs_streq(const char *s1, const char *s2) {
	if (!s1 || !s2) return false;
	while (*s1 && *s1 == *s2) { s1++; s2++; }
	if (*s1 == '\n') s1++;
	if (*s2 == '\n') s2++;
	return *s1 == '\0' && *s2 == '\0';
}
#endif
#ifndef fallthrough
#define fallthrough do {} while (0)
#endif
#ifndef kbase_lockdep_assert_not_held
#define kbase_lockdep_assert_not_held(l) ((void)(l))
#endif
#ifndef KBASE_DEBUG_ASSERT_MSG
#include <mali_kbase_debug.h>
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
#ifndef LOCAL_PAGE_SHIFT
#define LOCAL_PAGE_SHIFT PAGE_SHIFT
#endif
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

static inline int vscnprintf(char *buf, size_t size, const char *fmt, va_list args)
{
	if (!buf || size == 0)
		return 0;
	int n = vsnprintf(buf, size, fmt, args);
	if (n < 0)
		return 0;
	if ((size_t)n >= size)
		return (int)(size - 1U);
	return n;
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
typedef struct { volatile int64_t counter; } atomic64_t;
static inline int64_t atomic64_read(const atomic64_t *v) { return __atomic_load_n(&v->counter, __ATOMIC_SEQ_CST); }
static inline void atomic64_set(atomic64_t *v, int64_t i) { __atomic_store_n(&v->counter, i, __ATOMIC_SEQ_CST); }
static inline void atomic64_inc(atomic64_t *v) { __atomic_add_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
static inline int64_t atomic64_dec_return(atomic64_t *v) { return __atomic_sub_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
struct kmem_cache { size_t obj_size; };
static inline struct kmem_cache *kmem_cache_create(const char *n, size_t sz, size_t al, unsigned long fl, void (*ctor)(void *))
{
	(void)n; (void)al; (void)fl; (void)ctor;
	struct kmem_cache *c = (struct kmem_cache *)calloc(1, sizeof(*c));
	if (c) c->obj_size = sz;
	return c;
}
static inline void kmem_cache_destroy(struct kmem_cache *c) { free(c); }
static inline void *kmem_cache_zalloc(struct kmem_cache *c, gfp_t gfp)
{
	(void)gfp;
	return c ? calloc(1, c->obj_size) : NULL;
}
static inline void kmem_cache_free(struct kmem_cache *c, void *p) { (void)c; free(p); }

typedef atomic_t kbase_refcount_t;
static inline void kbase_refcount_set(kbase_refcount_t *r, int n) { atomic_set(r, n); }
static inline void kbase_refcount_inc(kbase_refcount_t *r) { atomic_inc(r); }
static inline bool kbase_refcount_dec_and_test(kbase_refcount_t *r)
{
	return __atomic_sub_fetch(&r->counter, 1, __ATOMIC_SEQ_CST) == 0;
}

struct mutex { pthread_mutex_t m; int locked; };
#ifndef DEFINE_MUTEX
#define DEFINE_MUTEX(name) struct mutex name = { PTHREAD_MUTEX_INITIALIZER, 0 }
#endif
static inline void mutex_lock(struct mutex *m) { if (m) { pthread_mutex_lock(&m->m); m->locked = 1; } }
static inline void mutex_unlock(struct mutex *m) { if (m) { m->locked = 0; pthread_mutex_unlock(&m->m); } }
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
#ifndef _KBASE_SHIM_RWSEM_DEFINED
#define _KBASE_SHIM_RWSEM_DEFINED
struct rw_semaphore { pthread_rwlock_t lock; bool initialized; };
static inline void init_rwsem(struct rw_semaphore *sem) { if (sem) { pthread_rwlock_init(&sem->lock, NULL); sem->initialized = true; } }
static inline void down_read(struct rw_semaphore *sem) { if (sem && sem->initialized) pthread_rwlock_rdlock(&sem->lock); }
static inline int down_read_trylock(struct rw_semaphore *sem) { return (sem && sem->initialized) ? (pthread_rwlock_tryrdlock(&sem->lock) == 0) : 1; }
static inline void up_read(struct rw_semaphore *sem) { if (sem && sem->initialized) pthread_rwlock_unlock(&sem->lock); }
static inline void down_write(struct rw_semaphore *sem) { if (sem && sem->initialized) pthread_rwlock_wrlock(&sem->lock); }
static inline void up_write(struct rw_semaphore *sem) { if (sem && sem->initialized) pthread_rwlock_unlock(&sem->lock); }
#endif
struct mm_struct;
struct vm_operations_struct;
struct vm_area_struct {
	unsigned long vm_start;
	unsigned long vm_end;
	unsigned long vm_flags;
	unsigned long vm_pgoff;
	pgprot_t vm_page_prot;
	struct mm_struct *vm_mm;
	const struct vm_operations_struct *vm_ops;
	void *vm_private_data;
	struct file *vm_file;
	bool host_mmap_active;
};
struct inode;
struct vm_area_struct;
typedef unsigned int __poll_t;
typedef struct poll_table_struct poll_table;
struct file_operations {
	struct module *owner;
	int (*open)(struct inode *, struct file *);
	int (*release)(struct inode *, struct file *);
	ssize_t (*read)(struct file *, char __user *, size_t, loff_t *);
	ssize_t (*write)(struct file *, const char __user *, size_t, loff_t *);
	loff_t (*llseek)(struct file *, loff_t, int);
	__poll_t (*poll)(struct file *, poll_table *);
	long (*unlocked_ioctl)(struct file *, unsigned int, unsigned long);
	long (*compat_ioctl)(struct file *, unsigned int, unsigned long);
	int (*mmap)(struct file *, struct vm_area_struct *);
	int (*check_flags)(int);
	unsigned long (*get_unmapped_area)(struct file *, unsigned long, unsigned long, unsigned long, unsigned long);
};
typedef struct { int dummy; } wait_queue_head_t;
uint64_t kbase_ko_wq_seq(const void *wq);
void kbase_ko_wq_wake(const void *wq);
void kbase_ko_wq_wait_seq(const void *wq, uint64_t seq, unsigned int timeout_ms);
static inline void init_waitqueue_head(wait_queue_head_t *wq) { if (wq) wq->dummy = 0; }
static inline void wake_up_interruptible(wait_queue_head_t *wq) { if (wq) kbase_ko_wq_wake(wq); }
static inline void wake_up_all(wait_queue_head_t *wq) { if (wq) kbase_ko_wq_wake(wq); }
static inline void wake_up(wait_queue_head_t *wq) { if (wq) kbase_ko_wq_wake(wq); }
#ifndef wait_event_interruptible
#define wait_event_interruptible(wq, condition) ((void)(wq), (condition) ? 0 : 0)
#endif
#ifndef wait_event_killable_timeout
#define wait_event_killable_timeout(wq, condition, timeout) ((void)(wq), (condition) ? (((long)(timeout) > 0L) ? (long)(timeout) : 1L) : 1L)
#endif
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
struct work_struct {
	void (*func)(struct work_struct *work);
	struct list_head entry;
};

struct kbase_fault {
	u64 addr;
	u64 extra_addr;
	u32 status;
	bool protected_mode;
	const struct protected_mode_ops *protected_ops;
	struct protected_mode_device *protected_dev;
	bool poweroff_pending;
};

struct kbase_as {
	int number;
	struct kbase_mmu_setup current_setup;
	struct workqueue_struct *pf_wq;
	struct work_struct work_pagefault;
	struct work_struct work_busfault;
	struct work_struct work_gpufault;
	struct kbase_fault pf_data;
	struct kbase_fault bf_data;
	struct kbase_fault gf_data;
};

#define KBASE_EXPORT_TEST_API(fn)

#define KBASE_REG_FREE                 (1UL << 0)
#define KBASE_REG_CPU_WR               (1UL << 1)
#define KBASE_REG_GPU_WR               (1UL << 2)
#define KBASE_REG_GPU_NX               (1UL << 3)
#define KBASE_REG_CPU_CACHED           (1UL << 4)
#define KBASE_REG_GPU_CACHED           (1UL << 5)
#define KBASE_REG_GROWABLE             (1UL << 6)
#define KBASE_REG_PF_GROW              (1UL << 7)
#define KBASE_REG_GPU_VA_SAME_4GB_PAGE (1UL << 8)
#define KBASE_REG_SHARE_IN             (1UL << 9)
#define KBASE_REG_SHARE_BOTH           (1UL << 10)
#define KBASE_REG_GPU_RD               (1UL << 14)
#define KBASE_REG_CPU_RD               (1UL << 15)
#define KBASE_REG_MEMATTR_MASK         (7UL << 16)
#define KBASE_REG_MEMATTR_INDEX(x)     (((unsigned long)(x) & 7UL) << 16)
#define KBASE_REG_MEMATTR_VALUE(x)     (((x) & KBASE_REG_MEMATTR_MASK) >> 16)
#define KBASE_REG_DONT_NEED            (1UL << 19)
#define KBASE_REG_ACTIVE_JIT_ALLOC     (1UL << 20)
#define KBASE_REG_CSF_EVENT            (1UL << 21)
#define KBASE_REG_PROTECTED            (1UL << 22)
#define KBASE_REG_NO_USER_FREE         (1UL << 23)
#define KBASE_REG_FIXED_ADDRESS        (1UL << 24)
#define KBASE_REG_VA_FREED             (1UL << 25)
#define KBASE_REG_PERMANENT_KERNEL_MAPPING (1UL << 26)
#define KBASE_REG_GPU_CACHED_BIT       5
#define KBASE_L2_SLICE_HASH_COUNT 3U

#define pr_err(fmt, ...)        do { (void)(fmt); } while (0)
#define dev_notice(dev, fmt, ...) ((void)(dev))
#define dev_info(dev, fmt, ...) ((void)(dev))
extern int kbase_ko_kern_log_enabled(void);
extern void kbase_ko_kern_log(const char *lvl, const char *func, int line, const char *fmt, ...);
#define dev_warn(dev, fmt, ...) do { (void)(dev); if (kbase_ko_kern_log_enabled()) kbase_ko_kern_log("WARN", __func__, __LINE__, fmt, ##__VA_ARGS__); } while (0)
#define dev_err(dev, fmt, ...)  do { (void)(dev); if (kbase_ko_kern_log_enabled()) kbase_ko_kern_log("ERR", __func__, __LINE__, fmt, ##__VA_ARGS__); } while (0)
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

struct kobject {
	const char *name;
	struct kobject *parent;
	const struct kobj_type *ktype;
	atomic_t refcount;
};

struct attribute {
	const char *name;
	unsigned short mode;
};

struct sysfs_ops {
	ssize_t (*show)(struct kobject *, struct attribute *, char *);
	ssize_t (*store)(struct kobject *, struct attribute *, const char *, size_t);
};

struct attribute_group;

struct kobj_type {
	void (*release)(struct kobject *kobj);
	const struct sysfs_ops *sysfs_ops;
	const struct attribute_group **default_groups;
};

struct device {
	u64 *dma_mask;
	u64 coherent_dma_mask;
	void *dma_parms;
	struct kobject kobj;
	struct device_node *of_node;
	void *driver_data;
	struct {
		int runtime_status;
		int autosuspend_delay;
	} power;
};

struct notifier_block;
typedef int (*notifier_fn_t)(struct notifier_block *nb, unsigned long action, void *data);
struct notifier_block {
	notifier_fn_t notifier_call;
	struct notifier_block *next;
	int priority;
};

struct kbase_clk_rate_listener;
typedef void kbase_clk_rate_listener_on_change_t(struct kbase_clk_rate_listener *listener,
						 u32 clk_index, u32 clk_rate_hz);
struct kbase_clk_rate_listener {
	struct list_head node;
	kbase_clk_rate_listener_on_change_t *notify;
};
struct kbase_clk_data;
struct kbase_clk_rate_trace_op_conf;
#ifndef BASE_MAX_NR_CLOCKS_REGULATORS
#define BASE_MAX_NR_CLOCKS_REGULATORS 2
#endif


struct kbase_disjoint_event {
	atomic_t count;
	atomic_t state;
};

#ifndef BITS_PER_LONG
#define BITS_PER_LONG 64
#endif
#ifndef BITS_TO_LONGS
#define BITS_TO_LONGS(nr) (((nr) + BITS_PER_LONG - 1U) / BITS_PER_LONG)
#endif
#ifndef DECLARE_BITMAP
#define DECLARE_BITMAP(name, bits) unsigned long name[BITS_TO_LONGS(bits)]
#endif
#ifndef MAX_TILER_HEAPS
#define MAX_TILER_HEAPS 128U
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
	void *lock;
	u64 context;
	u64 seqno;
	atomic_t refcount;
	int status; /* >0 signaled, 0 active, <0 error */
	struct list_head cb_list;
};

long dma_fence_default_wait(struct dma_fence *fence, bool intr, long timeout);
static inline int dma_fence_get_status(struct dma_fence *fence)
{
	return fence ? fence->status : 0;
}
int anon_inode_getfd(const char *name, const struct file_operations *fops, void *priv, int flags);
struct dma_fence *kbase_ko_sync_file_get_fence(int fd);
static inline struct dma_fence *sync_file_get_fence(int fd) { return kbase_ko_sync_file_get_fence(fd); }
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

struct kbase_clk_rate_trace_manager {
	bool gpu_idle;
	struct kbase_clk_data *clks[BASE_MAX_NR_CLOCKS_REGULATORS];
	struct kbase_clk_rate_trace_op_conf *clk_rate_trace_ops;
	struct list_head listeners;
	spinlock_t lock;
};
#ifndef GPU_SYSC_ALLOC_COUNT
#define GPU_SYSC_ALLOC_COUNT 8
#endif
void kbase_ko_spinlock_enter(void);
void kbase_ko_spinlock_exit(void);
static inline void spin_lock(spinlock_t *l) { pthread_mutex_lock(&l->m); kbase_ko_spinlock_enter(); }
static inline void spin_unlock(spinlock_t *l) { pthread_mutex_unlock(&l->m); kbase_ko_spinlock_exit(); }
#define spin_lock_irqsave(l, f) do { (void)(f); spin_lock(l); } while (0)
#define spin_unlock_irqrestore(l, f) do { (void)(f); spin_unlock(l); } while (0)

/* struct work_struct moved above struct kbase_as */
struct workqueue_struct { int dummy; };

struct page {
	void *va;
	struct list_head lru;
	void *private_data;
	phys_addr_t phys_addr;
	unsigned int order;
	int refcount;
	atomic_t _refcount;
	bool is_external;
};
struct tagged_addr {
	phys_addr_t tagged_addr;
};
#define VM_MAP 0x4UL
#define PAGE_KERNEL 0UL
#ifndef pgprot_noncached
static inline unsigned long pgprot_noncached(unsigned long p) { return p; }
#endif
struct page *phys_to_page(phys_addr_t phys);
static inline struct page *as_page(struct tagged_addr t) {
	struct page *p = phys_to_page(t.tagged_addr & ~0xFFFULL);
	return p ? p : (struct page *)(uintptr_t)t.tagged_addr;
}
extern void *kbase_ko_vmap(struct page **pages, unsigned int count,
			   unsigned long flags, unsigned long prot);
extern void kbase_ko_vunmap(const void *addr);
#define vmap kbase_ko_vmap
#define vunmap kbase_ko_vunmap

/* CSF KCPU & GPU queue structs for unmodified mali_kbase_csf_sync.c */
#define KBASEP_MAX_KCPU_QUEUES 32U
#define KBASEP_MAX_CSG_SLOTS   8U

struct kbase_device;
struct kbase_vmap_struct;
struct kbase_jd_atom;
struct kbase_context;
struct kbase_queue_group;

#include <uapi/gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>

struct sync_file {
	struct file *file;
	struct dma_fence *fence;
};

struct dma_fence_cb {
	struct list_head node;
	void (*func)(struct dma_fence *fence, struct dma_fence_cb *cb);
};

struct timer_list {
	unsigned long expires;
	void (*function)(struct timer_list *t);
};

struct kbase_kcpu_dma_fence_meta;
#ifndef KBASE_KCPU_DMA_FENCE_DEFINED
#define KBASE_KCPU_DMA_FENCE_DEFINED
#endif
struct kbase_kcpu_command_queue;

struct kbase_csf_kcpu_queue_context {
	struct mutex lock;
	unsigned long in_use[BITS_TO_LONGS(KBASEP_MAX_KCPU_QUEUES)];
	struct kbase_kcpu_command_queue *array[KBASEP_MAX_KCPU_QUEUES];
	struct workqueue_struct *kcpu_wq;
	struct mutex jit_lock;
	struct list_head jit_blocked_queues;
	struct list_head jit_cmds_head;
	atomic64_t cmd_seq_num;
};

#include <linux/rbtree.h>
#include <mali_kbase_reg_track.h>

enum kbase_memory_type {
	KBASE_MEM_TYPE_NATIVE = 0,
	KBASE_MEM_TYPE_IMPORTED_UMM = 1,
	KBASE_MEM_TYPE_ALIAS = 2,
	KBASE_MEM_TYPE_RAW = 3,
	KBASE_MEM_TYPE_IMPORTED_USER_BUF = 4,
};
enum kbase_user_buf_state {
	KBASE_USER_BUF_STATE_EMPTY = 0,
	KBASE_USER_BUF_STATE_PINNED = 1,
	KBASE_USER_BUF_STATE_DMA_MAPPED = 2,
	KBASE_USER_BUF_STATE_GPU_MAPPED = 3,
	KBASE_USER_BUF_STATE_COUNT = 4,
};
typedef struct { long counter; } atomic_long_t;
struct mm_struct {
	struct rw_semaphore mmap_lock;
	atomic_t mm_count;
	atomic_t mm_users;
	spinlock_t page_table_lock;
	struct { atomic_long_t count[4]; } rss_stat;
	unsigned long mmap_base;
	int mm_mt;
	void *private_data;
};
struct kbase_cpu_mapping {
	struct list_head mappings_list;
	struct kbase_mem_phy_alloc *alloc;
	struct kbase_context *kctx;
	struct kbase_va_region *region;
	int count;
	int free_on_close;
};

struct kbase_aliased {
	struct kbase_mem_phy_alloc *alloc;
	u64 offset;
	u64 length;
};

struct kbase_ctx_ext_res_meta {
	struct list_head ext_res_node;
	struct kbase_va_region *reg;
	u32 ref;
};

struct kbasep_mem_device {
	atomic_t used_pages;
	struct mutex per_process_memory_lock;
};

struct dma_buf;
struct dma_buf_attachment;
struct sg_table;
struct kbase_vmap_struct;

struct kbase_mem_phy_alloc {
	kbase_refcount_t kref;
	atomic64_t gpu_mappings;
	atomic_t kernel_mappings;
	size_t nents;
	struct tagged_addr *pages;
	struct list_head mappings;
	struct list_head evict_node;
	size_t evicted;
	struct kbase_va_region *reg;
	enum kbase_memory_type type;
	struct kbase_vmap_struct *permanent_map;
	struct list_head delegate_hook;
	u8 properties;
	u8 group_id;
	union {
		struct {
			struct kbase_context *kctx;
			struct dma_buf *dma_buf;
			struct dma_buf_attachment *dma_attachment;
			unsigned int current_mapping_usage_count;
			struct sg_table *sgt;
			bool need_sync;
		} umm;
		struct {
			u64 stride;
			size_t nents;
			struct kbase_aliased *aliased;
		} alias;
		struct {
			struct kbase_context *kctx;
			size_t nr_struct_pages;
		} native;
		struct kbase_alloc_import_user_buf {
			unsigned long address;
			unsigned long size;
			unsigned long nr_pages;
			struct page **pages;
			u32 current_mapping_usage_count;
			struct mm_struct *mm;
			dma_addr_t *dma_addrs;
			struct kbase_device *kbdev;
			enum kbase_user_buf_state state;
		} user_buf;
	} imported;
};
struct kbase_va_region {
	struct rb_node rblink;
	struct rb_root *rbtree;
	struct list_head link;
	struct list_head jit_node;
	struct kbase_mem_phy_alloc *gpu_alloc;
	struct kbase_mem_phy_alloc *cpu_alloc;
	u64 start_pfn;
	size_t nr_pages;
	size_t initial_commit;
	size_t extension;
	unsigned long flags;
	atomic64_t no_user_free_count;
	kbase_refcount_t va_refcnt;
	u64 heap_info_gpu_addr;
	void *user_data;
	u8 jit_bin_id;
	u16 jit_usage_id;
};
struct kbase_csf_heap_context_allocator {
	struct kbase_context *kctx;
	struct kbase_va_region *region;
	u64 gpu_va;
	struct mutex lock;
	DECLARE_BITMAP(in_use, MAX_TILER_HEAPS);
	u32 heap_context_size_aligned;
};
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
static inline bool kbase_va_region_is_no_user_free(struct kbase_va_region *reg)
{
	return reg ? (atomic64_read(&reg->no_user_free_count) > 0) : false;
}
static inline void kbase_va_region_no_user_free_dec(struct kbase_va_region *reg)
{
	if (reg) atomic64_dec_return(&reg->no_user_free_count);
}
static inline void kbase_va_region_no_user_free_inc(struct kbase_va_region *reg)
{
	if (reg) atomic64_inc(&reg->no_user_free_count);
}
/* provided by lifted mmu/mali_kbase_mmu.c */
/* enum kbase_caller_mmu_sync_info from upstream mmu/mali_kbase_mmu.h */
#ifndef BASEP_MEM_NO_USER_FREE
#define BASEP_MEM_NO_USER_FREE ((base_mem_alloc_flags)1 << 62)
#endif
#ifndef PFN_UP
#define PFN_UP(x) (((x) + PAGE_SIZE - 1UL) >> PAGE_SHIFT)
#endif
#ifndef U64_MAX
#define U64_MAX ((u64)~0ULL)
#endif
#ifndef check_mul_overflow
#define check_mul_overflow(a, b, d) __builtin_mul_overflow((a), (b), (d))
#endif
#ifndef IS_ERR_OR_NULL
#define IS_ERR_OR_NULL(p) (!(p) || ((unsigned long)(p) >= (unsigned long)-4095L))
#endif
#ifndef DEFINE_DEBUGFS_ATTRIBUTE
#define DEFINE_DEBUGFS_ATTRIBUTE(name, get, set, fmt) static const int name = 0
#endif
static inline void *debugfs_create_file(const char *n, unsigned short m, void *p, void *d, const void *fops)
{
	(void)n; (void)m; (void)p; (void)d; (void)fops;
	return (void *)1;
}
static inline void bitmap_set(unsigned long *map, unsigned int start, int len)
{
	for (int i = 0; i < len; i++)
		set_bit(start + (unsigned int)i, map);
}
static inline struct tagged_addr *kbase_get_cpu_phy_pages(struct kbase_va_region *reg)
{
	return (reg && reg->cpu_alloc) ? reg->cpu_alloc->pages : NULL;
}
static inline struct tagged_addr *kbase_get_gpu_phy_pages(struct kbase_va_region *reg)
{
	return (reg && reg->gpu_alloc) ? reg->gpu_alloc->pages : NULL;
}
static inline u32 mali_arch_timer_get_cntfrq(void) { return 24000000U; }
#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef S64_MAX
#define S64_MAX ((int64_t)0x7fffffffffffffffLL)
#endif
int kbase_pm_gpu_freq_init(struct kbase_device *kbdev);
u64 kbase_csf_timeout_get(struct kbase_device *const kbdev);
void kbase_pm_register_access_enable(struct kbase_device *kbdev);
void kbase_pm_register_access_disable(struct kbase_device *kbdev);
/* provided by lifted mali_kbase_mem[_linux].c */
int kbase_mem_free_region(struct kbase_context *kctx, struct kbase_va_region *reg);
void *kbase_vmap_prot(struct kbase_context *kctx, u64 gpu_addr, size_t size,
		      unsigned long prot_request, struct kbase_vmap_struct *map);
void kbase_vunmap(struct kbase_context *kctx, struct kbase_vmap_struct *map);


/* KBASE_SYNC_TO_* defined by enum kbase_sync_type */
/* struct kbase_vmap_struct from upstream mali_kbase_mem_linux.h */

enum kbase_csf_queue_bind_state {
	KBASE_CSF_QUEUE_UNBOUND,
	KBASE_CSF_QUEUE_BIND_IN_PROGRESS,
	KBASE_CSF_QUEUE_BOUND,
};

enum kbase_csf_queue_oom_state {
	KBASE_CSF_QUEUE_OOM_NONE,
	KBASE_CSF_QUEUE_OOM_PENDING,
	KBASE_CSF_QUEUE_OOM_COMPLETE,
	KBASE_CSF_QUEUE_OOM_ERROR_ABORT,
};

enum kbase_csf_csg_slot_state {
	CSG_SLOT_READY,
	CSG_SLOT_READY2RUN,
	CSG_SLOT_RUNNING,
	CSG_SLOT_DOWN2STOP,
	CSG_SLOT_STOPPED,
	CSG_SLOT_READY2RUN_TIMEDOUT,
	CSG_SLOT_DOWN2STOP_TIMEDOUT,
};

struct kbase_queue_oom_transact {
	enum kbase_csf_queue_oom_state state;
	struct {
		u32 rp_in_flight;
		u32 pending_frag_cnt;
		u64 heap_va;
		u64 chunk_ptr;
	} info;
};

typedef atomic_t kbase_refcount_t;

struct kbase_queue {
	struct kbase_context *kctx;
	u64 user_io_gpu_va;
	struct tagged_addr phys[2];
	u64 *user_io_addr;
	u64 handle;
	int doorbell_nr;
	unsigned long db_file_offset;
	struct list_head link;
	atomic_t pending_kick;
	struct list_head pending_kick_link;
	kbase_refcount_t refcount;
	struct kbase_queue_group *group;
	struct kbase_va_region *queue_reg;
	struct work_struct oom_event_work;
	u64 base_addr;
	u32 size;
	u8 priority;
	u8 group_priority;
	s8 csi_index;
	enum kbase_csf_queue_bind_state bind_state;
	bool enabled;
	u32 status_wait;
	u64 sync_ptr;
	u32 sync_value;
	u32 sb_status;
	u32 blocked_reason;
	u64 trace_buffer_base;
	u64 trace_offset_ptr;
	u32 trace_buffer_size;
	u32 trace_cfg;
	struct work_struct cs_error_work;
	u64 cs_error_info;
	u32 cs_error;
	bool cs_error_fatal;
	bool cs_error_acked;
	u32 cs_error_trace_id0;
	u32 cs_error_trace_id1;
	u32 cs_error_trace_task;
	bool cs_error_has_trace;
	bool clear_faults;
	struct kbase_queue_oom_transact oom_track;
	u64 extract_ofs;
	u64 saved_cmd_ptr;
};


#include <linux/version_compat_defs.h>
enum kbase_queue_group_priority {
	KBASE_QUEUE_GROUP_PRIORITY_REALTIME = 0,
	KBASE_QUEUE_GROUP_PRIORITY_HIGH,
	KBASE_QUEUE_GROUP_PRIORITY_MEDIUM,
	KBASE_QUEUE_GROUP_PRIORITY_LOW,
	KBASE_QUEUE_GROUP_PRIORITY_COUNT
};

struct kbase_csf_ctx_heap_reclaim_info {
	struct list_head mgr_link;
	u32 nr_est_unused_pages;
	u32 nr_freed_pages;
	u32 on_slot_grps;
	u8 ep_c_evict_prio;
	u8 ep_r_evict_prio;
	bool on_reclaim_list;
};

enum kbase_csf_scheduler_state {
	SCHED_BUSY = 0,
	SCHED_INACTIVE,
	SCHED_SUSPENDED,
	SCHED_SLEEPING,
};
enum kbase_csf_group_state {
	KBASE_CSF_GROUP_INACTIVE = 0,
	KBASE_CSF_GROUP_RUNNABLE,
	KBASE_CSF_GROUP_IDLE,
	KBASE_CSF_GROUP_SUSPENDED,
	KBASE_CSF_GROUP_SUSPENDED_ON_IDLE,
	KBASE_CSF_GROUP_SUSPENDED_ON_WAIT_SYNC,
	KBASE_CSF_GROUP_FAULT_EVICTED,
	KBASE_CSF_GROUP_TERMINATED,
};

#ifndef _KBASE_UKSHIM_SHRINKER_DEFINED
#define _KBASE_UKSHIM_SHRINKER_DEFINED
struct shrink_control {
	gfp_t gfp_mask;
	unsigned long nr_to_scan;
	unsigned long nr_scanned;
};
struct shrinker {
	unsigned long (*count_objects)(struct shrinker *s, struct shrink_control *sc);
	unsigned long (*scan_objects)(struct shrinker *s, struct shrink_control *sc);
	int seeks;
	long batch;
	void *private_data;
};
#ifndef DEFAULT_SEEKS
#define DEFAULT_SEEKS 2
#endif
#ifndef SHRINK_STOP
#define SHRINK_STOP (~0UL)
#endif
#define DEFINE_KBASE_SHRINKER struct shrinker
#endif

struct kbase_csf_sched_heap_reclaim_mgr {
	struct list_head ctx_lists[KBASE_QUEUE_GROUP_PRIORITY_COUNT];
	struct shrinker heap_reclaim;
	atomic_t unused_pages;
	struct {
		u32 pages;
		u32 timeout_ms;
	} offslot_setting;
};

#ifndef SZ_4K
#define SZ_4K 0x00001000
#endif
#ifndef KBASEP_NUM_CS_USER_IO_PAGES
#define KBASEP_NUM_CS_USER_IO_PAGES (2)
#endif
#ifndef TRACE_BUFFER_ENTRY_NAME_OFFSET
#define TRACE_BUFFER_ENTRY_NAME_OFFSET (0x1C)
#endif
#ifndef KBASE_CSF_FIRMWARE_LOG_POLL_PERIOD_MS_DEFAULT
#define KBASE_CSF_FIRMWARE_LOG_POLL_PERIOD_MS_DEFAULT 25
#endif

struct kbase_csf_mapping {
	struct tagged_addr *phys;
	void *cpu_addr;
	struct kbase_va_region *va_reg;
	unsigned int num_pages;
};

struct kbase_csf_trace_buffers {
	struct list_head list;
	struct kbase_csf_mapping mcu_rw;
	struct kbase_csf_mapping mcu_write;
};

struct kbase_csf_cmd_stream_info {
	struct kbase_device *kbdev;
	u32 features;
	u32 gid;
	u32 sid;
	void *input;
	void *output;
};

struct kbase_csf_cmd_stream_group_info {
	struct kbase_device *kbdev;
	u32 features;
	u32 gid;
	u32 suspend_size;
	u32 protm_suspend_size;
	u32 stream_num;
	u32 stream_stride;
	void *input;
	void *output;
	struct kbase_csf_cmd_stream_info *streams;
};

struct kbase_csf_global_iface {
	struct kbase_device *kbdev;
	u32 version;
	u32 features;
	u32 group_num;
	u32 group_stride;
	u32 prfcnt_size;
	u32 instr_features;
	u32 prfcnt_features;
	void *input;
	void *output;
	struct kbase_csf_cmd_stream_group_info *groups;
};

struct kbase_csf_firmware_interface {
	struct list_head node;
	struct tagged_addr *phys;
	bool reuse_pages;
	bool is_small_page;
	char *name;
	u32 num_pages;
	u32 num_pages_aligned;
	u32 virtual;
	u32 flags;
	u32 data_start;
	u32 data_end;
	u32 virtual_exe_start;
	void *kernel_map;
	struct protected_memory_allocation **pma;
};

struct kbase_csf_hwcnt {
	bool request_pending;
	bool enable_pending;
};

struct kbase_csf_mcu_fw {
	size_t size;
	u8 *data;
};

struct kbase_csf_mcu_shared_regions {
	void *array_csg_regs;
	struct list_head unused_csg_regs;
	struct tagged_addr *dummy_phys;
	struct tagged_addr *pma_phys;
	unsigned long userio_mem_rd_flags;
	bool dummy_phys_allocated;
};

enum kbase_csf_reset_gpu_state {
	KBASE_CSF_RESET_GPU_NOT_PENDING,
	KBASE_CSF_RESET_GPU_PREPARED,
	KBASE_CSF_RESET_GPU_COMMITTED,
	KBASE_CSF_RESET_GPU_HAPPENING,
	KBASE_CSF_RESET_GPU_COMMITTED_SILENT,
	KBASE_CSF_RESET_GPU_FAILED,
};

struct kbase_csf_reset_gpu {
	struct workqueue_struct *workq;
	struct work_struct work;
	wait_queue_head_t wait;
	struct rw_semaphore sem;
	atomic_t state;
};

enum kbase_csf_firmware_log_mode {
	KBASE_CSF_FIRMWARE_LOG_MODE_MANUAL,
	KBASE_CSF_FIRMWARE_LOG_MODE_AUTO_PRINT,
	KBASE_CSF_FIRMWARE_LOG_MODE_AUTO_DISCARD
};

#ifndef noinline
#define noinline __attribute__((noinline))
#endif
#ifndef list_first_entry_or_null
#define list_first_entry_or_null(ptr, type, member) \
	(!list_empty(ptr) ? list_first_entry(ptr, type, member) : NULL)
#endif
#ifndef ATOMIC_INIT
#define ATOMIC_INIT(i) { (i) }
#endif
#ifndef S8_MAX
#define S8_MAX ((s8)127)
#endif
#ifndef MAX_LFS_FILESIZE
#define MAX_LFS_FILESIZE ((loff_t)0x7fffffffffffffffLL)
#endif
#ifndef VM_NORESERVE
#define VM_NORESERVE 0x00200000UL
#endif
#ifndef CSF_SCHED_PROTM_EVENT_ENTER
#define CSF_SCHED_PROTM_EVENT_ENTER (1 << 0)
#define CSF_SCHED_PROTM_EVENT_ENTER_FW_ACK (1 << 1)
#define CSF_SCHED_PROTM_EVENT_RESERVED_FLAG (1 << 2)
#define CSF_SCHED_PROTM_EVENT_NR_FLAGS (3)
#define CSF_SCHED_PROTM_EVENT_FLAGS_MASK ((1 << CSF_SCHED_PROTM_EVENT_NR_FLAGS) - 1)
#define MAX_PROTM_EVENT_SEQ_NR (INT_MAX >> CSF_SCHED_PROTM_EVENT_NR_FLAGS)
#define GET_PROTM_EVENT_ID_SEQ(event_id) ((event_id) >> CSF_SCHED_PROTM_EVENT_NR_FLAGS)
#endif
#ifndef KBASEP_TICK_PROTM_PEND_SCAN_SEQ_NR_INVALID
#define KBASEP_TICK_PROTM_PEND_SCAN_SEQ_NR_INVALID U32_MAX
#endif
#ifndef _KBASE_SHIM_DELAYED_WORK_DEFINED
#define _KBASE_SHIM_DELAYED_WORK_DEFINED
struct delayed_work {
	struct work_struct work;
	struct timer_list timer;
	struct workqueue_struct *wq;
};
#endif

struct kbase_csf_firmware_log {
	enum kbase_csf_firmware_log_mode mode;
	atomic_t busy;
	struct delayed_work poll_work;
	u8 *dump_buf;
	u32 func_call_list_va_start;
	u32 func_call_list_va_end;
	atomic_t poll_period_ms;
};

struct kbase_normal_suspend_buffer {
	u64 gpu_va;
	struct tagged_addr *phy;
};

struct kbase_protected_suspend_buffer {
	u64 gpu_va;
	struct protected_memory_allocation **pma;
	u8 alloc_retries;
};

struct kbase_csg_shared_region;

struct kbase_csf_notification {
	struct list_head link;
	struct base_csf_notification data;
};

struct kbase_queue_group {
	struct kbase_context *kctx;
	struct kbase_normal_suspend_buffer normal_suspend_buf;
	struct kbase_protected_suspend_buffer protected_suspend_buf;
	u8 handle;
	s8 csg_nr;
	u8 priority;
	u8 max_streams;
	u8 tiler_max;
	u8 fragment_max;
	u8 compute_max;
	u8 csi_handlers;
	u8 neural_max;
	u64 neural_mask;
	u8 comp_pri_threshold;
	u8 comp_pri_ratio;
	u8 cs_fault_report_enable;
	u64 tiler_mask;
	u64 fragment_mask;
	u64 compute_mask;
	u32 fragment_endpoint_task_limit;
	u32 group_uid;
	struct list_head link;
	struct list_head link_to_schedule;
	enum kbase_csf_group_state run_state;
	u32 prepared_seq_num;
	u32 scan_seq_num;
	bool faulted;
	bool cs_unrecoverable;
	bool reevaluate_idle_status;
	bool idle_on_stop;
	struct kbase_queue *bound_queues[BASEP_GPU_QUEUE_PER_QUEUE_GROUP_MAX];
	int doorbell_nr;
	u64 user_io_gpu_va;
	struct tagged_addr phys[KBASEP_NUM_CS_USER_IO_PAGES];
	u64 *user_io_addr;
	struct list_head protm_event_work;
	atomic_t pending_protm_event_work;
	DECLARE_BITMAP(protm_pending_bitmap, BASEP_GPU_QUEUE_PER_QUEUE_GROUP_MAX);
	struct kbase_csf_notification error_fatal;
	struct work_struct timer_event_work;
	u32 progress_timer_state;
	u64 dvs_buf;
	struct kbase_csg_shared_region *csg_reg;
	u8 csg_reg_bind_retries;
	u32 sched_act_seq_num;
};

struct kbase_csf_csg_slot {
	struct kbase_queue_group *resident_group;
	atomic_t state;
	u8 priority;
	unsigned long trigger_jiffies;
};

struct kbase_cqs_va_map {
	u64 gpu_va;
	void *host_va;
};

enum kbase_timeout_selector {
	CSF_FIRMWARE_TIMEOUT = 0,
	CSF_PM_TIMEOUT,
	CSF_GPU_RESET_TIMEOUT,
	CSF_GPU_SUSPEND_TIMEOUT,
	CSF_CSG_TERM_TIMEOUT,
	CSF_FIRMWARE_BOOT_TIMEOUT,
	CSF_FIRMWARE_WAKE_UP_TIMEOUT,
	CSF_FIRMWARE_SOI_HALT_TIMEOUT,
	CSF_FIRMWARE_PING_TIMEOUT,
	CSF_SCHED_PROTM_PROGRESS_TIMEOUT,
	MMU_AS_INACTIVE_WAIT_TIMEOUT,
	KBASE_PRFCNT_ACTIVE_TIMEOUT,
	KBASE_CLEAN_CACHE_TIMEOUT,
	KBASE_AS_INACTIVE_TIMEOUT,
	IPA_INACTIVE_TIMEOUT,
	CSF_FIRMWARE_STOP_TIMEOUT,
	CSF_PWR_DELEGATE_TIMEOUT,
	CSF_PWR_INSPECT_TIMEOUT,
	KCPU_FENCE_SIGNAL_TIMEOUT,
	KBASE_TIMEOUT_SELECTOR_COUNT,
	KBASE_DEFAULT_TIMEOUT = CSF_FIRMWARE_TIMEOUT
};

struct task_struct;
struct semaphore { int count; };
#include <mali_kbase_mem.h>

#ifndef KBASE_MEM_GROUP_SINK
#define KBASE_MEM_GROUP_SINK 0U
#endif
#ifndef BASE_PGD_MEM_POOL_MAX_SIZE_KBDEV
#define BASE_PGD_MEM_POOL_MAX_SIZE_KBDEV 64U
#endif
#ifndef BASE_MEM_COOKIE_BASE
#define BASE_MEM_COOKIE_BASE 64U
#endif
#ifndef KBASE_COOKIE_MASK
#define KBASE_COOKIE_MASK (~0UL)
#endif
#ifndef KBASE_PM_SUSPEND_HANDLER_DONT_INCREASE
#endif
#ifndef PIDTYPE_PID
#define PIDTYPE_PID 0
#endif
#ifndef TASK_COMM_LEN
#define TASK_COMM_LEN 16
#endif
enum kbase_context_flags {
	KCTX_COMPAT = (1U << 0),
	KCTX_RUNNABLE_REF = (1U << 1),
	KCTX_ACTIVE = (1U << 2),
	KCTX_DYING = (1U << 3),
	KCTX_SCHEDULED = (1U << 4),
};
struct address_space { const struct movable_operations *m_ops; };
struct inode { struct address_space *i_mapping; unsigned int i_rdev; void *i_private; };
struct file { int dummy; unsigned int f_mode; struct inode *f_inode; void *private_data; };
struct pid { pid_t nr; };
struct kbase_process {
	pid_t tgid;
	size_t total_gpu_pages;
	struct list_head kctx_list;
	struct rb_node kprcs_node;
	struct rb_root dma_buf_root;
	struct kbase_device *kbdev;
};
#ifndef MIDGARD_MMU_TOPLEVEL
#define MIDGARD_MMU_TOPLEVEL    0
#define MIDGARD_MMU_BOTTOMLEVEL 3
#define MIDGARD_MMU_LEVEL(x) (x)
#define GPU_PAGES_PER_CPU_PAGE 1U
#define PGD_VPFN_LEVEL_SET(vpfn, level) (((vpfn) << 2) | ((level) & 0x3ULL))
#define PGD_VPFN_LEVEL_GET_VPFN(v) ((v) >> 2)
#define PGD_VPFN_LEVEL_GET_LEVEL(v) ((int)((v) & 0x3ULL))
#define KBASEP_AS_NR_INVALID    (-1)
#ifndef KBASE_MMU_PAGE_ENTRIES
#define KBASE_MMU_PAGE_ENTRIES 512
#endif
#define GPU_PAGE_SHIFT          12U
#define GPU_PAGE_SIZE           (1ULL << GPU_PAGE_SHIFT)
#define GPU_PAGE_MASK           (~0xFFFULL)
#define NUM_PAGES_IN_2MB_LARGE_PAGE 512U
#define MAX_FREE_PGDS           64U
#define MAX_PAGES_FOR_FREE_PGDS 64U
#define SHARE_BOTH_BITS         (2ULL << 8)
#define SHARE_INNER_BITS        (3ULL << 8)
#define KBASE_MMU_MODE_HAS_NON_CACHEABLE (1U << 0)
#define PBHA_ID_DEFAULT         0U
#define PTE_FLAGS_NONE          0U
#define AS_TRANSTAB_LPAE_ADRMODE_TABLE       0x3ULL
#define AS_TRANSTAB_LPAE_READ_INNER          (1ULL << 2)
#define AS_TRANSTAB_LPAE_SHARE_OUTER         (1ULL << 4)
#define AS_TRANSCFG_ADRMODE_SET(reg, val)    AS_TRANSCFG_MODE_SET(reg, val)
#define AS_TRANSCFG_PTW_MEMATTR_NON_SHAREABLE 0x0ULL
#define AS_TRANSCFG_PTW_MEMATTR_OUTER_SHAREABLE 0x2ULL
#define AS_TRANSCFG_PTW_SH_OS                0x2ULL
#define AS_TRANSCFG_PTW_SH_IS                0x3ULL
#define AS_TRANSCFG_PTW_SH_NS                0x0ULL
#define AS_MEMATTR_AARCH64_INNER_ALLOC_IMPL  0x88ULL
#define AS_MEMATTR_AARCH64_INNER_ALLOC_EXPL(w, r) (0x88ULL | ((w) ? 1ULL : 0ULL) | ((r) ? 2ULL : 0ULL))
#define AS_MEMATTR_AARCH64_OUTER_IMPL_DEF    0x00ULL
#define AS_MEMATTR_AARCH64_SH_MIDGARD_INNER  0x00ULL
#define AS_MEMATTR_AARCH64_SH_CPU_INNER      0x04ULL
#define AS_MEMATTR_AARCH64_SH_IS             0x08ULL
#define AS_MEMATTR_INDEX_DEFAULT             0
#define AS_MEMATTR_INDEX_NON_CACHEABLE       1
#define AS_MEMATTR_INDEX_SHARED              2
#define AS_MEMATTR_INDEX_DEFAULT_ACE         3
#define AS_MEMATTR_INDEX_WRITE_ALLOC         4
#define AS_MEMATTR_INDEX_OUTER_WA            5
#define KBASE_MEMATTR_INDEX_DEFAULT          AS_MEMATTR_INDEX_DEFAULT
#define KBASE_MEMATTR_INDEX_DEFAULT_ACE      AS_MEMATTR_INDEX_DEFAULT_ACE
#endif

struct kbase_mmu_table {
	struct mutex mmu_lock;
	phys_addr_t pgd;
	u8 group_id;
	struct kbase_context *kctx;
	union {
		struct {
			u64 levels[MIDGARD_MMU_BOTTOMLEVEL][GPU_PAGE_SIZE / sizeof(u64)];
		} teardown_pages;
		struct {
			phys_addr_t pgds[MAX_FREE_PGDS];
			size_t head_index;
		} free_pgds;
	} scratch_mem;
};

struct kbase_mmu_mode {
	void (*update)(struct kbase_device *kbdev, struct kbase_mmu_table *mmut, int as_nr);
	void (*get_as_setup)(struct kbase_mmu_table *mmut, struct kbase_mmu_setup *const setup);
	void (*disable_as)(struct kbase_device *kbdev, int as_nr);
	phys_addr_t (*pte_to_phy_addr)(u64 entry);
	int (*ate_is_valid)(u64 ate, int const level);
	int (*pte_is_valid)(u64 pte, int const level);
	void (*entry_set_ate)(u64 *entry, struct tagged_addr phy, unsigned long flags, int const level);
	void (*entry_set_pte)(u64 *entry, phys_addr_t phy);
	void (*entries_invalidate)(u64 *entry, u32 count);
	unsigned int (*get_num_valid_entries)(u64 *pgd);
	void (*set_num_valid_entries)(u64 *pgd, unsigned int num_of_valid_entries);
	unsigned int flags;
};

const struct kbase_mmu_mode *kbase_mmu_mode_get_aarch64(void);
void kbase_mmu_get_as_setup(struct kbase_mmu_table *mmut, struct kbase_mmu_setup *const setup);
int kbase_mmu_as_init(struct kbase_device *kbdev, unsigned int i);
void kbase_mmu_hw_configure(struct kbase_device *kbdev, struct kbase_as *as);

#ifndef _KBASE_UKSHIM_COMPLETION_DEFINED
#define _KBASE_UKSHIM_COMPLETION_DEFINED
struct completion { unsigned int done; };
void init_completion(struct completion *c);
void reinit_completion(struct completion *c);
void complete(struct completion *c);
void complete_all(struct completion *c);
void wait_for_completion(struct completion *c);
int wait_for_completion_interruptible(struct completion *c);
int wait_for_completion_killable(struct completion *c);
unsigned long wait_for_completion_timeout(struct completion *c, unsigned long timeout);
long wait_for_completion_interruptible_timeout(struct completion *c, unsigned long timeout);
bool try_wait_for_completion(struct completion *c);
bool completion_done(struct completion *c);
#endif
static inline int atomic_cmpxchg(atomic_t *v, int old_val, int new_val)
{
	int cur = old_val;
	__atomic_compare_exchange_n(&v->counter, &cur, new_val, false,
				    __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
	return cur;
}
#ifndef u64_to_user_ptr
#define u64_to_user_ptr(x) ((void *)(uintptr_t)(x))
#endif
/* copy_from_user from linux/uaccess.h */

struct kbase_context {
	u64 limited_core_mask;
	struct kbase_device *kbdev;
	u32 id;
	pid_t tgid;
	struct {
		struct kbase_csf_kcpu_queue_context kcpu_queues;
		struct {
			struct list_head callback_list;
			struct list_head error_list;
			spinlock_t lock;
			atomic_t event_signal_cnt;
		} event;
		struct {
			struct mutex lock;
			struct list_head list;
			struct kbase_csf_heap_context_allocator ctx_alloc;
			u64 nr_of_heaps;
			u64 total_allocated_chunks;
		} tiler_heaps;
		struct list_head event_pages_head;
		struct {
			struct list_head runnable_groups[KBASE_QUEUE_GROUP_PRIORITY_COUNT];
			struct list_head idle_wait_groups;
			u32 num_runnable_grps;
			u32 num_idle_wait_grps;
			struct list_head sync_update_work;
			u32 ngrp_to_schedule;
			struct kbase_csf_ctx_heap_reclaim_info heap_info;
		} sched;
		struct {
			char *buffer;
			size_t buffer_size;
			atomic_t dump_req_status;
			struct completion dump_cmp;
		} cpu_queue;
		struct kbase_queue_group *queue_groups[256];
		struct list_head queue_list;
		struct kbase_queue *user_pages_info[64];
		DECLARE_BITMAP(cookies, 64);
		struct workqueue_struct *wq;
		struct list_head link;
		atomic_t pending_sync_update;
		struct { struct vm_area_struct *vma; struct list_head link; unsigned long file_offset; struct file *file_data; } user_reg;
		struct mutex lock;
	} csf;
	struct mutex reg_lock;
	wait_queue_head_t reset_wait;
	struct kbase_reg_zone reg_zone[KBASE_REG_ZONE_MAX];
	struct mutex jit_evict_lock;
	bool jit_va;
	struct kbase_va_region *jit_alloc[256];
	struct list_head jit_active_head;
	struct list_head jit_pool_head;
	u8 jit_current_allocations;
	u8 jit_current_allocations_per_bin[256];
	struct list_head evict_list;
	atomic_t evict_nents;
	DEFINE_KBASE_SHRINKER reclaim;
	struct list_head ext_res_meta_head;
	atomic_t permanent_mapped_pages;
	atomic64_t num_fixed_allocs;
	atomic64_t num_fixable_allocs;
	atomic_t prioritized;
	u8 jit_max_allocations;
	u8 trim_level;
	u8 jit_group_id;
	bool is_compat;
	u64 gpu_va_end;
	int as_nr;
	wait_queue_head_t event_queue;
	atomic_t event_count;
	bool event_closed;
	struct kbase_cqs_va_map cqs_maps[16];
	size_t cqs_map_count;
	pid_t pid;
	atomic_t refcount;
	struct file *filp;
	struct pid *leader_pid;
	char comm[TASK_COMM_LEN];
	unsigned long api_version;
	base_context_create_flags create_flags;
	unsigned long flags;
	struct kbase_process *kprcs;
	struct list_head kprcs_link;
	struct list_head kctx_list_link;
	u64 offslot_ts;
	struct kbase_mmu_table mmu;
	struct tagged_addr aliasing_sink_page;
	u64 running_total_tiler_heap_nr_chunks;
	u64 running_total_tiler_heap_memory;
	u64 peak_total_tiler_heap_memory;
	struct list_head jit_destroy_head;
	struct work_struct jit_work;
	unsigned long cookies[1];
	struct kbase_va_region *pending_regions[64];
	struct kbase_mem_pool_group mem_pools;
	struct kbase_mem_pool pgd_mem_pool;
	atomic_t used_pages;
	atomic_t nonmapped_pages;
	struct task_struct *task;
	void *process_mm;
	spinlock_t mem_partials_lock;
	struct list_head mem_partials;
	spinlock_t waiting_soft_jobs_lock;
	struct list_head waiting_soft_jobs;
	u64 mem_pool_config_small;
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

#ifndef NSEC_PER_SEC
#define NSEC_PER_SEC 1000000000ULL
#endif
#ifndef MSEC_PER_SEC
#define MSEC_PER_SEC 1000ULL
#endif
struct timespec64 {
	int64_t tv_sec;
	long tv_nsec;
};
typedef s64 ktime_t;
static inline ktime_t ktime_sub(ktime_t lhs, ktime_t rhs) { return lhs - rhs; }
static inline s64 ktime_to_ms(ktime_t kt) { return kt / 1000000LL; }
enum hrtimer_restart { HRTIMER_NORESTART = 0, HRTIMER_RESTART = 1 };
enum hrtimer_mode { HRTIMER_MODE_ABS = 0, HRTIMER_MODE_REL = 1 };
struct hrtimer {
	enum hrtimer_restart (*function)(struct hrtimer *);
	ktime_t expires;
};
void hrtimer_init(struct hrtimer *t, int clock_id, enum hrtimer_mode mode);
void hrtimer_start(struct hrtimer *t, ktime_t tim, enum hrtimer_mode mode);
int hrtimer_cancel(struct hrtimer *t);
int hrtimer_try_to_cancel(struct hrtimer *t);
bool hrtimer_active(const struct hrtimer *t);
bool hrtimer_is_queued(struct hrtimer *t);
u64 hrtimer_forward_now(struct hrtimer *t, ktime_t interval);
static inline ktime_t ns_to_ktime(u64 ns) { return (ktime_t)ns; }
static inline ktime_t ms_to_ktime(u64 ms) { return (ktime_t)(ms * 1000000ULL); }
static inline ktime_t ktime_set(const s64 secs, const unsigned long nsecs) { return (ktime_t)(secs * 1000000000LL + (s64)nsecs); }
static inline s64 ktime_to_ns(ktime_t kt) { return kt; }
static inline s64 ktime_to_us(ktime_t kt) { return kt / 1000LL; }

static inline u64 ktime_get_raw_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
	return (u64)ts.tv_sec * 1000000000ULL + (u64)ts.tv_nsec;
}
static inline void ktime_get_raw_ts64(struct timespec64 *ts)
{
	struct timespec raw;
	clock_gettime(CLOCK_MONOTONIC_RAW, &raw);
	if (ts) {
		ts->tv_sec = raw.tv_sec;
		ts->tv_nsec = raw.tv_nsec;
	}
}
static inline u64 div64_u64(u64 dividend, u64 divisor)
{
	return divisor ? (dividend / divisor) : 0ULL;
}
static inline u64 div_u64(u64 dividend, u32 divisor)
{
	return divisor ? (dividend / (u64)divisor) : 0ULL;
}
static inline u64 mul_u64_u32_div(u64 a, u32 mul, u32 divisor)
{
	if (!divisor)
		return 0ULL;
	return (u64)(((__uint128_t)a * (__uint128_t)mul) / (__uint128_t)divisor);
}
#ifndef DECLARE_BITMAP
#define DECLARE_BITMAP(name, bits) unsigned long name[BITS_TO_LONGS(bits)]
#endif
#ifndef MAX_TILER_HEAPS
#define MAX_TILER_HEAPS 128U
#endif
static inline void bitmap_clear(unsigned long *map, unsigned int start, int len)
{
	for (int i = 0; i < len; i++)
		clear_bit(start + (unsigned int)i, map);
}
static inline unsigned long find_first_zero_bit(const unsigned long *addr, unsigned long size)
{
	for (unsigned long i = 0; i < size; i++) {
		if (!test_bit((unsigned int)i, addr))
			return i;
	}
	return size;
}
static inline void mutex_init(struct mutex *m) { if (m) { pthread_mutex_init(&m->m, NULL); m->locked = 0; } }
static inline void mutex_destroy(struct mutex *m) { if (m) { pthread_mutex_destroy(&m->m); m->locked = 0; } }
#ifndef pr_warn
#define pr_warn(fmt, ...) do { (void)(fmt); } while (0)
#endif
#ifndef pr_info
#define pr_info(fmt, ...) do { (void)(fmt); } while (0)
#endif
/* enum kbase_mmu_op_type from upstream mmu/mali_kbase_mmu.h */
#include <backend/gpu/mali_kbase_pm_defs.h>
struct kbase_arbiter_vm_state {
	bool vm_arb_starting; struct mutex vm_state_lock; };
typedef int irqreturn_t;
typedef irqreturn_t (*irq_handler_t)(int, void *);
struct kbase_pm_device_data {
	struct mutex lock;
	int active_count;
	bool suspending;
	bool resuming;
	bool runtime_active;
	int runtime_suspend_result;
	atomic_t gpu_lost;
	wait_queue_head_t zero_active_count_wait;
	wait_queue_head_t resume_wait;
	u64 debug_core_mask;
	int (*callback_power_runtime_init)(struct kbase_device *kbdev);
	void (*callback_power_runtime_term)(struct kbase_device *kbdev);
	u32 dvfs_period;
	struct kbase_pm_backend_data backend;
	struct kbase_arbiter_vm_state *arb_vm_state;
	atomic_t gpu_users_waiting;
	struct kbase_clk_rate_trace_manager clk_rtm;
};
#ifndef KBASE_LOCK_REGION_MAX_SIZE_LOG2
#define KBASE_LOCK_REGION_MAX_SIZE_LOG2 48
#endif
#ifndef USEC_PER_MSEC
#define USEC_PER_MSEC 1000L
#endif
/* GPU_CONTROL_ENUM & register enums provided by lifted hw_access/regmap */
u64 kbase_reg_read64_coherent(struct kbase_device *kbdev, u32 reg);
void kbase_reg_write64(struct kbase_device *kbdev, u32 reg, u64 val);
void kbase_pm_request_gpu_cycle_counter(struct kbase_device *kbdev);
void kbase_pm_release_gpu_cycle_counter(struct kbase_device *kbdev);
void kbase_pm_request_gpu_cycle_counter_l2_is_on(struct kbase_device *kbdev);
void kbase_pm_release_gpu_cycle_counter_nolock(struct kbase_device *kbdev);


struct task_struct {
	unsigned int flags;
	pid_t pid;
	pid_t tgid;
	struct mm_struct *mm;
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


struct memory_group_manager_device;
enum memory_group_manager_import_type {
	MEMORY_GROUP_MANAGER_IMPORT_TYPE_DMA_BUF = 0,
};
struct memory_group_manager_import_data {
	enum memory_group_manager_import_type type;
	union {
		struct dma_buf *dma_buf;
	} u;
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
				  unsigned int group_id, int mmu_level, u64 pte);
	u64 (*mgm_pte_to_original_pte)(struct memory_group_manager_device *mgm_dev,
				       unsigned int group_id, int mmu_level, u64 pte);
	bool (*mgm_get_import_memory_cached_access_permitted)(
		struct memory_group_manager_device *mgm_dev,
		struct memory_group_manager_import_data *import_data);
};
struct page *alloc_pages(gfp_t gfp_mask, unsigned int order);
void __free_pages(struct page *page, unsigned int order);
vm_fault_t vmf_insert_pfn_prot(struct vm_area_struct *vma, unsigned long addr, unsigned long pfn, pgprot_t pgprot);
struct memory_group_manager_device {
	struct memory_group_manager_ops ops;
	void *data;
	struct module *owner;
};

struct kbase_mem_migrate {
	bool inode_allocated;
	struct inode *inode;
	struct vfsmount *mnt;
	struct workqueue_struct *free_pages_workq;
	struct work_struct free_pages_work;
	spinlock_t free_pages_lock;
	struct list_head free_pages_list;
};

struct kbase_csf_protm_mem_pages_defer_ctrl {
	spinlock_t mem_pools_op_lock;
	struct list_head mem_pools_list;
	struct list_head op_pending_list;
	struct list_head op_inflight_list;
	struct kbase_mem_pool *drop_op_pool;
	wait_queue_head_t drop_op_pool_wait;
	struct workqueue_struct *mem_pools_op_workq;
	struct work_struct mem_pools_op_work;
	wait_queue_head_t pools_term_wq;
	struct {
		struct list_head allocs_to_free;
		int defer_seq;
	} imported_bufs;
	atomic_t protm_event_id;
	bool do_defer;
};
static inline unsigned long msecs_to_jiffies(unsigned int m) { return (unsigned long)m; }
static inline void cpu_relax(void) { __asm__ __volatile__("" ::: "memory"); }
#define wait_event_timeout(wq, condition, timeout) ((void)(wq), (condition) ? (((long)(timeout) > 0L) ? (long)(timeout) : 1L) : 0L)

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

/* provided by linux/highmem.h */

/* provided by linux/highmem.h */

/* provided by linux/highmem.h */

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

#ifndef __iomem
#define __iomem
#endif
#ifndef __must_check
#define __must_check
#endif
struct kbase_io;
struct protected_memory_allocator_device;
struct kbase_regmap {
	void __iomem **regs;
	u32 *flags;
	u32 size;
};

#ifndef BASE_MAX_NR_CLOCKS_REGULATORS
#define BASE_MAX_NR_CLOCKS_REGULATORS 2
#endif
#ifndef MAX_SCHEDULE_TIMEOUT
#define MAX_SCHEDULE_TIMEOUT LONG_MAX
#endif
#ifndef RESET_TIMEOUT
#define RESET_TIMEOUT 500
#endif
#ifndef system_wq
#define system_wq ((struct workqueue_struct *)1)
#endif
enum kbase_devfreq_work_type {
	DEVFREQ_WORK_NONE = 0,
	DEVFREQ_WORK_SUSPEND,
	DEVFREQ_WORK_RESUME,
};
struct kbase_devfreq_opp {
	u64 opp_freq;
	u64 core_mask;
	u64 real_freqs[BASE_MAX_NR_CLOCKS_REGULATORS];
	u32 opp_volts[BASE_MAX_NR_CLOCKS_REGULATORS];
};
struct kbase_devfreq_queue_info {
	struct workqueue_struct *workq;
	struct work_struct work;
	enum kbase_devfreq_work_type req_type;
	enum kbase_devfreq_work_type acted_type;
};
struct protected_mode_device {
	void *data;
};
struct protected_mode_ops {
	int (*protected_mode_enable)(struct protected_mode_device *protected_dev);
	int (*protected_mode_disable)(struct protected_mode_device *protected_dev);
};
#include <linux/devfreq.h>

struct kbase_csf_fw_io { spinlock_t lock; bool gpu_suspended; };


#ifndef __force
#define __force
#endif
#ifndef MALI_RELEASE_NAME
#define MALI_RELEASE_NAME "r54p3-01eac0"
#endif
#ifndef ENOIOCTLCMD
#define ENOIOCTLCMD 515
#endif
#ifndef EPROBE_DEFER
#define EPROBE_DEFER 517
#endif
#ifndef NSEC_PER_USEC
#define NSEC_PER_USEC 1000L
#endif
#ifndef FMODE_UNSIGNED_OFFSET
#define FMODE_UNSIGNED_OFFSET 0x20000
#endif
#ifndef MISC_DYNAMIC_MINOR
#define MISC_DYNAMIC_MINOR 255
#endif
#ifndef PROBE_PREFER_ASYNCHRONOUS
#define PROBE_PREFER_ASYNCHRONOUS 1
#endif
#ifndef KBASE_VM_GPU_INITIALIZED_EVT
#define KBASE_VM_GPU_INITIALIZED_EVT 0
#endif
#ifndef of_match_ptr
#define of_match_ptr(_ptr) NULL
#endif
#ifndef MODULE_LICENSE
#define MODULE_LICENSE(x)
#define MODULE_VERSION(x)
#define MODULE_SOFTDEP(x)
#define MODULE_ALIAS(x)
#endif
#ifndef DEVICE_ATTR_RO
#define DEVICE_ATTR_RO(_name) struct device_attribute dev_attr_##_name = { .attr = { .name = #_name } }
#define DEVICE_ATTR_WO(_name) struct device_attribute dev_attr_##_name = { .attr = { .name = #_name } }
#endif

struct kbase_csf_firmware_core_dump {
	u32 mcu_regs_addr;
	u16 version;
	bool available;
};

struct kbase_timeline;


#ifndef VERIFY_OCTAL_PERMISSIONS
#define VERIFY_OCTAL_PERMISSIONS(perms) (perms)
#endif
#ifndef ATTRIBUTE_GROUPS
#define ATTRIBUTE_GROUPS(_name) 	static const struct attribute_group _name##_group = { .attrs = _name##_attrs }; 	static const struct attribute_group *_name##_groups[] = { &_name##_group, NULL }
#endif
#ifndef module_param_string
#define module_param_string(name, string, len, perm)
#endif
#ifndef round_up
#define round_up(x, y) ((((x) - 1) | ((y) - 1)) + 1)
#endif

static inline struct kobject *kobject_create_and_add(const char *name, struct kobject *parent)
{
	struct kobject *kobj = (struct kobject *)calloc(1, sizeof(*kobj));
	if (kobj) {
		kobj->name = name;
		kobj->parent = parent;
		atomic_set(&kobj->refcount, 1);
	}
	return kobj;
}
static inline int kobject_init_and_add(struct kobject *kobj, const struct kobj_type *ktype,
				       struct kobject *parent, const char *fmt, ...)
{
	(void)fmt;
	if (!kobj)
		return -EINVAL;
	kobj->ktype = ktype;
	kobj->parent = parent;
	atomic_set(&kobj->refcount, 1);
	return 0;
}
static inline void kobject_del(struct kobject *kobj) { (void)kobj; }
static inline void kobject_put(struct kobject *kobj)
{
	if (!kobj)
		return;
	if (__atomic_sub_fetch(&kobj->refcount.counter, 1, __ATOMIC_ACQ_REL) <= 0) {
		if (kobj->ktype && kobj->ktype->release)
			kobj->ktype->release(kobj);
		else
			free(kobj);
	}
}
static inline int of_property_count_u32_elems(const struct device_node *np, const char *propname)
{
	(void)np; (void)propname;
	return -EINVAL;
}

struct kbase_irq_info {
	int irq;
	unsigned long flags;
};

#ifndef _KBASE_SHIM_MISCDEVICE_DEFINED_
#define _KBASE_SHIM_MISCDEVICE_DEFINED_
struct miscdevice {
	int minor;
	const char *name;
	const struct file_operations *fops;
	struct device *parent;
	struct device *this_device;
	unsigned short mode;
};
static inline int misc_register(struct miscdevice *misc) { (void)misc; return 0; }
static inline void misc_deregister(struct miscdevice *misc) { (void)misc; }
#endif

struct attribute_group {
	const char *name;
	struct attribute **attrs;
};

struct dev_pm_ops {
	int (*suspend)(struct device *dev);
	int (*resume)(struct device *dev);
	int (*runtime_suspend)(struct device *dev);
	int (*runtime_resume)(struct device *dev);
	int (*runtime_idle)(struct device *dev);
};

struct kbase_device {
	struct device *dev;
	void __iomem *reg;
	struct kbase_io *io;
	struct kbase_regmap regmap;
	struct device dev_storage;
	struct clk *clocks[2];
	unsigned int nr_clocks;
	struct kbase_gpu_props gpu_props;
	struct kbase_disjoint_event disjoint_event;
	spinlock_t hwaccess_lock;
	spinlock_t mmu_mask_change;
	struct mutex mmu_hw_mutex;
	struct kbase_hwcnt_context *hwcnt_gpu_ctx;
	struct kbase_kinstr_prfcnt_context *kinstr_prfcnt_ctx;
	struct { int dummy; } hwcnt_gpu_iface;
	struct {
		struct {
			wait_queue_head_t reset_wait;
			atomic_t reset_gpu;
		} backend;
	} hwaccess;
	bool protected_mode;
	const struct protected_mode_ops *protected_ops;
	struct protected_mode_device *protected_dev;
	bool poweroff_pending;
	atomic_t faults_pending;
	int nr_hw_address_spaces;
	int nr_user_address_spaces;
	u16 as_free;
	struct kbase_context *as_to_kctx[16];
	bool mmu_unresponsive;
	bool irq_reset_flush;
	struct kbase_pm_device_data pm;
	u32 sysc_alloc[GPU_SYSC_ALLOC_COUNT];
	u32 mma_wa_id;
	u8 pbha_propagate_bits;
	bool cache_clean_in_progress;
	u32 cache_clean_queued;
	wait_queue_head_t cache_clean_wait;
	struct {
		u32 multiplier;
		u32 divisor;
		u64 gpu_timestamp_offset;
		unsigned int device_scaled_timeouts[KBASE_TIMEOUT_SELECTOR_COUNT];
	} backend_time;
	u32 lowest_gpu_freq_khz;
	void *mali_debugfs_directory;
	struct kmem_cache *va_region_slab;
	u32 id;
	atomic_t fence_signal_timeout_enabled;
	u32 kcpu_fence_signal_timeout_ms;
	struct kbase_as as[16];
	atomic_t live_fence_metadata;
	u32 hw_quirks_mmu;
	u32 hw_quirks_gpu;
	u32 hw_quirks_sc;
	u32 hw_quirks_tiler;
	u32 hw_quirks_ne;
	u8 l2_size_override;
	u8 l2_hash_override;
	u32 l2_hash_values[KBASE_L2_SLICE_HASH_COUNT];
	bool l2_hash_values_override;
	u64 current_gpu_coherency_mode;
	u32 system_coherency;
	bool gpu_props_init_done;
	unsigned long hw_issues_mask[8];
	unsigned long hw_features_mask[8];
	void *model;
	struct mutex fw_load_lock;
	u32 reset_timeout_ms;
	struct priority_control_manager_device *pcm_dev;
	struct notifier_block pcm_prioritized_process_nb;
	struct notifier_block oom_notifier_block;
	void *hwcnt_gpu_virt;
	void *hwcnt_watchdog_timer;
	void *hwcnt_backend_csf_if_fw;
	struct kbase_irq_info irqs[3];
	u32 nr_irqs;
	bool infinite_cache_active_default;
	struct kbase_timeline *timeline;
	atomic_t timeline_flags;
	struct list_head entry;
	struct work_struct protected_mode_hwcnt_disable_work;
	bool protected_mode_hwcnt_desired;
	bool protected_mode_hwcnt_disabled;
	u64 reg_size;
	struct miscdevice mdev;
	struct {
		struct kbase_csf_global_iface global_iface;
		struct list_head firmware_interfaces;
		struct list_head firmware_config;
		struct list_head firmware_timeline_metadata;
		struct kbase_csf_trace_buffers firmware_trace_buffers;
		void *shared_interface;
		struct kbase_reg_zone mcu_shared_zone;
		struct kbase_csf_fw_io fw_io;
		wait_queue_head_t event_wait;
		bool interrupt_received;
		struct kbase_csf_reset_gpu reset;
		struct work_struct fw_error_work;
		struct kbase_csf_hwcnt hwcnt;
		struct kbase_csf_mcu_fw fw;
		struct kbase_csf_firmware_log fw_log;
		struct kbase_csf_scheduler {
			u32 pm_active_count;
			struct mutex lock;
			spinlock_t interrupt_lock;
			enum kbase_csf_scheduler_state state;
			DECLARE_BITMAP(doorbell_inuse_bitmap, 64);
			DECLARE_BITMAP(csg_inuse_bitmap, 256);
			struct kbase_csf_csg_slot *csg_slots;
			struct kbase_csf_csg_slot csg_slots_storage[KBASEP_MAX_CSG_SLOTS];
			struct list_head runnable_kctxs;
			struct list_head groups_to_schedule;
			u32 ngrp_to_schedule;
			u32 num_active_address_spaces;
			u32 num_csg_slots_for_tick;
			u32 remaining_tick_slots;
			struct list_head idle_groups_to_schedule;
			u32 csg_scan_count_for_tick;
			u32 total_runnable_grps;
			DECLARE_BITMAP(csgs_events_enable_mask, 256);
			DECLARE_BITMAP(csg_slots_idle_mask, 256);
			DECLARE_BITMAP(csg_slots_prio_update, 256);
			unsigned long last_schedule;
			atomic_t timer_enabled;
			struct hrtimer tick_timer;
			atomic_t pending_sync_update_works;
			spinlock_t sync_update_work_ctxs_lock;
			struct list_head sync_update_work_ctxs;
			atomic_t pending_protm_event_works;
			spinlock_t protm_event_work_grps_lock;
			struct list_head protm_event_work_grps;
			atomic_t pending_tick_work;
			atomic_t pending_tock_work;
			atomic_t pending_gpu_idle_work;
			atomic_t pending_runtime_suspend_work;
			atomic_t pending_power_off_work;
			struct delayed_work ping_work;
			struct kbase_context *top_kctx;
			struct kbase_queue_group *top_grp;
			struct kbase_queue_group *active_protm_grp;
			bool fast_gpu_idle_handling;
			atomic_t gpu_no_longer_idle;
			atomic_t non_idle_offslot_grps;
			u32 non_idle_scanout_grps;
			unsigned int csg_scheduling_period_ms;
			u32 tick_protm_pending_seq;
			u32 csg_scan_sched_count;
			ktime_t protm_enter_time;
			struct kbase_csf_sched_heap_reclaim_mgr reclaim_mgr;
			struct kbase_csf_mcu_shared_regions mcu_regs_data;
			struct completion kthread_signal;
			bool kthread_running;
			struct task_struct *gpuq_kthread;
			struct completion kcpuq_kthread_signal;
			bool kcpuq_kthread_running;
			struct task_struct *kcpuq_kthread;
			atomic_t pending_kcpuq_works;
			spinlock_t kcpuq_work_queues_lock;
			struct list_head kcpuq_work_queues;
			wait_queue_head_t kcpuq_cmds_completed;
			atomic_t gpu_idle_timer_enabled;
			atomic_t fw_soi_enabled;
			atomic_t missed_suspend_on_idle_evt;
			struct kbase_csf_protm_mem_pages_defer_ctrl pages_defer_ctrl;
		} scheduler;
		atomic_t pending_gpuq_kicks;
		struct list_head pending_gpuq_kick_queues[KBASE_QUEUE_GROUP_PRIORITY_COUNT];
		spinlock_t pending_gpuq_kick_queues_lock;
		struct kobject *fw_cfg_kobj;
		struct kbase_csf_firmware_core_dump fw_core_dump;
		u32 *quirks_ext;
		u32 page_fault_cnt_ptr_address;
		u32 *page_fault_cnt_ptr;
		u32 page_fault_cnt;
		struct protected_memory_allocator_device *pma_dev;
		atomic64_t progress_timeout;
		u64 compute_progress_timeout_cc;
		u64 neural_allowed_mask;
		u64 mcu_core_pwroff_dur_ns;
		u32 mcu_core_pwroff_dur_count;
		u32 mcu_core_pwroff_dur_count_no_modifier;
		u32 mcu_core_pwroff_reg_shadow;
		u64 gpu_idle_hysteresis_ns;
		u32 gpu_idle_dur_count;
		u32 gpu_idle_dur_count_no_modifier;
		u32 csg_suspend_timeout_ms;
		u32 num_doorbells;
		u32 db_file_offsets;
		bool glb_init_request_pending;
		bool firmware_reloaded;
		bool firmware_booted_once;
		bool firmware_reload_needed;
		bool firmware_full_reload_needed;
		bool firmware_unrecoverable;
		struct work_struct firmware_reload_work;
		struct work_struct glb_fatal_work;
		bool firmware_hctl_core_pwr;
		bool firmware_inited;
		struct kbase_mmu_table mcu_mmu;
		struct rw_semaphore mmu_sync_sem;
		struct rw_semaphore pmode_sync_sem;
		struct tagged_addr dummy_db_page;
		struct file *db_filp;
		struct mutex reg_lock;
		struct { struct tagged_addr dummy_page; struct list_head list; struct file *filp; unsigned long file_offset; } user_reg;
	} csf;
	struct memory_group_manager_device *mgm_dev;
	struct memory_group_manager_device default_mgm_dev;
	struct kbase_mem_migrate mem_migrate;
	struct kmem_cache *page_metadata_slab;
	struct rb_root process_root;
	struct mutex kctx_list_lock;
	struct list_head kctx_list;
	atomic_t ctx_num;
	struct kbase_mem_pool_group mem_pools;
	struct kbase_mem_pool pgd_mem_pool;
	struct kbase_mem_pool_group_config mem_pool_defaults;
	struct { u32 flags; } dummy_job_wa;
	spinlock_t gpu_mem_usage_lock;
	size_t total_gpu_pages;
	struct kbasep_mem_device memdev;
	phys_addr_t reg_start;
	const struct kbase_mmu_mode *mmu_mode;
	struct rb_root dma_buf_root;
	struct mutex dma_buf_lock;
	struct {
		struct kbase_mem_pool small;
		struct kbase_mem_pool large;
	} fw_mem_pools;
	char devname[32];
	bool mmu_page_migrate_in_progress;
	int num_opps;
	struct kbase_devfreq_opp *devfreq_table;
	unsigned long current_nominal_freq;
	u64 current_freqs[BASE_MAX_NR_CLOCKS_REGULATORS];
	u64 current_core_mask;
	struct kbasep_pm_metrics last_devfreq_metrics;
	struct devfreq_dev_profile devfreq_profile;
	struct kbase_devfreq_queue_info devfreq_queue;
	struct devfreq *devfreq;
};

#ifndef _KBASE_SHIM_DMA_SYNC_SINGLE_DEV
#define _KBASE_SHIM_DMA_SYNC_SINGLE_DEV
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
#endif /* _KBASE_SHIM_DMA_SYNC_SINGLE_DEV */

#include <mali_base_hwconfig_features.h>
#include <mali_base_hwconfig_issues.h>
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
/* struct kbase_csf_notification defined above */
#include <gpu/arm/midgard/csf/mali_kbase_csf_errors_dumpfault.h>
void kbase_event_wakeup(struct kbase_context *kctx);

static inline u64 kbase_totalram_pages(void)
{
	return (4ULL * 1024ULL * 1024ULL * 1024ULL) >> PAGE_SHIFT;
}


static inline void kbase_unlink_event_mem_page(struct kbase_context *kctx, struct kbase_va_region *reg)
{
	(void)kctx; (void)reg;
}
static inline bool kbase_is_region_free(struct kbase_va_region *reg)
{
	return (!reg || (reg->flags & KBASE_REG_FREE));
}
static inline bool kbase_is_region_invalid(struct kbase_va_region *reg)
{
	return (!reg || reg->start_pfn == 0);
}
static inline bool kbase_is_region_invalid_or_free(struct kbase_va_region *reg)
{
	return (!reg || (reg->flags & KBASE_REG_FREE));
}
static inline struct kbase_mem_phy_alloc *kbase_mem_phy_alloc_put(struct kbase_mem_phy_alloc *alloc)
{
	return alloc;
}

#ifndef PFN_DOWN
#define PFN_DOWN(x) ((x) >> PAGE_SHIFT)
#endif
#ifndef KBASE_REG_ZONE_SAME_VA_PAGES
#define KBASE_REG_ZONE_SAME_VA_PAGES (1ULL << 24)
#endif

static inline int kbase_refcount_read(const kbase_refcount_t *r) { return atomic_read(r); }
bool kbase_ctx_compat_mode(struct kbase_context *kctx);
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
/* kbase_sticky_resource_release_force from lifted mali_kbase_mem.c */
extern void kbase_va_region_alloc_put(struct kbase_context *kctx, struct kbase_va_region *reg);

extern struct task_struct *kbase_ukshim_current(void);
#ifndef current
#define current kbase_ukshim_current()
#endif
static inline void get_task_comm(char *buf, struct task_struct *tsk)
{
	if (buf)
		snprintf(buf, TASK_COMM_LEN, "%s", tsk ? tsk->comm : "mali_app");
}
static inline struct pid *get_task_pid(struct task_struct *tsk, int type)
{
	static struct pid p = { .nr = 1 };
	(void)type;
	p.nr = tsk ? tsk->pid : getpid();
	return &p;
}
static inline void put_pid(struct pid *p) { (void)p; }
static inline bool kbase_ctx_flag(struct kbase_context *kctx, enum kbase_context_flags flag)
{
	return kctx ? ((kctx->flags & (unsigned long)flag) != 0) : false;
}
static inline void kbase_ctx_flag_set(struct kbase_context *kctx, enum kbase_context_flags flag)
{
	if (kctx) kctx->flags |= (unsigned long)flag;
}
static inline void kbase_ctx_flag_clear(struct kbase_context *kctx, enum kbase_context_flags flag)
{
	if (kctx) kctx->flags &= ~(unsigned long)flag;
}
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
int kbase_ctx_sched_init_ctx(struct kbase_context *kctx);
/* provided by lifted mmu/mali_kbase_mmu.c */
/* provided by lifted mmu/mali_kbase_mmu.c */
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
int kbase_csf_ctx_init(struct kbase_context *kctx);
void kbase_csf_ctx_term(struct kbase_context *kctx);
#include <mali_kbase_pm.h>
static inline bool kbase_pm_is_active(struct kbase_device *kbdev) { return kbdev && kbdev->pm.active_count > 0; }
bool kbase_is_gpu_removed(struct kbase_device *kbdev);
#ifndef dev_warn_once
#define dev_warn_once(dev, fmt, ...) do { (void)(dev); (void)(fmt); } while (0)
#endif
void kbase_csf_scheduler_pm_single_refcount(struct kbase_device *kbdev);
int kbase_csf_scheduler_pm_suspend_no_lock(struct kbase_device *kbdev);
void kbase_csf_scheduler_pm_resume_no_lock(struct kbase_device *kbdev);
u64 kbase_csf_firmware_get_mcu_core_pwroff_time(struct kbase_device *kbdev);
u32 kbase_csf_firmware_reset_mcu_core_pwroff_time(struct kbase_device *kbdev);
int kbase_reset_gpu_prevent_and_wait(struct kbase_device *kbdev);
void kbase_reset_gpu_allow(struct kbase_device *kbdev);
int kbase_reset_gpu_wait(struct kbase_device *kbdev);
bool kbase_reset_gpu_is_active(struct kbase_device *kbdev);
int kbase_csf_scheduler_pm_suspend(struct kbase_device *kbdev);
void kbase_csf_scheduler_pm_resume(struct kbase_device *kbdev);
static inline void kbase_kinstr_prfcnt_suspend(struct kbase_kinstr_prfcnt_context *ctx) { (void)ctx; }
static inline void kbase_kinstr_prfcnt_resume(struct kbase_kinstr_prfcnt_context *ctx) { (void)ctx; }

#ifndef KBASE_RESET_GPU_PREPARED
#define KBASE_RESET_GPU_PREPARED 1
#endif
#ifndef S32_MAX
#define S32_MAX ((s32)(~0U >> 1))
#endif
#ifndef PAGE_KERNEL_RO
#define PAGE_KERNEL_RO PAGE_KERNEL
#endif
#ifndef MCU_AS_BITMASK
#define MCU_AS_BITMASK (1U << MCU_AS_NR)
#endif
#ifndef CSF_NUM_DOORBELL_MAX
#define CSF_NUM_DOORBELL_MAX ((u8)64)
#endif
#ifndef GLB_PROGRESS_TIMER_TIMEOUT_SCALE
#define GLB_PROGRESS_TIMER_TIMEOUT_SCALE ((u64)1024)
#endif
#ifndef DEFAULT_GLB_PWROFF_TIMEOUT_NS
#define DEFAULT_GLB_PWROFF_TIMEOUT_NS (800 * 1000)
#endif
#ifndef DISABLE_GLB_PWROFF_TIMER
#define DISABLE_GLB_PWROFF_TIMER (0)
#endif
#ifndef FIRMWARE_IDLE_HYSTERESIS_TIME_NS
#define FIRMWARE_IDLE_HYSTERESIS_TIME_NS (10 * 1000 * 1000)
#endif
#ifndef FIRMWARE_IDLE_HYSTERESIS_GPU_SLEEP_SCALER
#define FIRMWARE_IDLE_HYSTERESIS_GPU_SLEEP_SCALER (5)
#endif

#ifndef KBASE_DUMMY_MODEL_BLOCK_SIZE
#define KBASE_DUMMY_MODEL_COUNTER_HEADER_DWORDS (4)
#define KBASE_DUMMY_MODEL_COUNTER_PER_CORE (65)
#define KBASE_DUMMY_MODEL_HEADERS_PER_BLOCK 4
#define KBASE_DUMMY_MODEL_COUNTERS_PER_BLOCK KBASE_DUMMY_MODEL_COUNTER_PER_CORE
#define KBASE_DUMMY_MODEL_VALUES_PER_BLOCK (KBASE_DUMMY_MODEL_COUNTERS_PER_BLOCK + KBASE_DUMMY_MODEL_HEADERS_PER_BLOCK)
#define KBASE_DUMMY_MODEL_BLOCK_SIZE (KBASE_DUMMY_MODEL_VALUES_PER_BLOCK * sizeof(u32))
#define KBASE_DUMMY_MODEL_MAX_MEMSYS_BLOCKS 8
#define KBASE_DUMMY_MODEL_MAX_SHADER_CORES 32
#define KBASE_DUMMY_MODEL_MAX_FIRMWARE_BLOCKS 0
#define KBASE_DUMMY_MODEL_MAX_NUM_HARDWARE_BLOCKS (1 + 1 + KBASE_DUMMY_MODEL_MAX_MEMSYS_BLOCKS + KBASE_DUMMY_MODEL_MAX_SHADER_CORES)
#define KBASE_DUMMY_MODEL_MAX_NUM_PERF_BLOCKS (KBASE_DUMMY_MODEL_MAX_NUM_HARDWARE_BLOCKS + KBASE_DUMMY_MODEL_MAX_FIRMWARE_BLOCKS)
#define KBASE_DUMMY_MODEL_MAX_VALUES_PER_SAMPLE (KBASE_DUMMY_MODEL_MAX_NUM_PERF_BLOCKS * KBASE_DUMMY_MODEL_VALUES_PER_BLOCK)
#define KBASE_DUMMY_MODEL_MAX_SAMPLE_SIZE (KBASE_DUMMY_MODEL_MAX_NUM_PERF_BLOCKS * KBASE_DUMMY_MODEL_BLOCK_SIZE)
#endif

struct gpu_model_prfcnt_en {
	u32 fe;
	u32 tiler;
	u32 l2;
	u32 shader;
};
void gpu_model_prfcnt_dump_request(u32 *sample_buf, struct gpu_model_prfcnt_en enable_maps);
void gpu_model_glb_request_job_irq(void *model);
void kbase_csf_glb_fatal_worker(struct work_struct *data);

#ifndef KBASE_RESET_GPU_NOT_PENDING
#define KBASE_RESET_GPU_NOT_PENDING 0
#endif
void kbase_csf_scheduler_reset(struct kbase_device *kbdev);
u32 kbase_csf_scheduler_get_nr_active_csgs(struct kbase_device *kbdev);
int kbase_csf_scheduler_handle_runtime_suspend(struct kbase_device *kbdev);
static inline void kbase_hwcnt_backend_csf_on_unrecoverable_error(void *iface) { (void)iface; }
bool is_gpu_level_suspend_supported(struct kbase_device *kbdev);
bool kbase_csf_scheduler_check_gls_success(struct kbase_device *kbdev);
bool kbase_csf_scheduler_finalize_gpu_suspend(struct kbase_device *kbdev);
int kbase_reset_gpu_try_prevent(struct kbase_device *kbdev);
void kbase_csf_scheduler_wakeup(struct kbase_device *kbdev);
#ifndef dev_WARN_ONCE
#define dev_WARN_ONCE(dev, cond, fmt, ...) do { (void)(dev); (void)(cond); (void)(fmt); } while (0)
#endif
#ifndef kbase_csf_wait_event_killable_timeout
#define kbase_csf_wait_event_killable_timeout(kbdev, wq, cond, timeout) ((void)(kbdev), (void)(wq), (cond) ? (((long)(timeout) > 0L) ? (long)(timeout) : 1L) : 1L)
#endif
/* provided by lifted mmu/mali_kbase_mmu.c */
/* provided by lifted mmu/mali_kbase_mmu.c */
void kbase_ctx_sched_remove_ctx_nolock(struct kbase_context *kctx);
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
#ifndef wait_event
#define wait_event(wq, cond) do { \
	unsigned int __wq_spins = 0; \
	while (!(cond)) { \
		uint64_t __wq_seq = kbase_ko_wq_seq(&(wq)); \
		if (cond) break; \
		kbase_ko_wq_wait_seq(&(wq), __wq_seq, 25U); \
		if (++__wq_spins >= 200U) break; \
	} \
} while (0)
#ifndef WQ_HIGHPRI
#define WQ_HIGHPRI (1U << 4)
#endif
#ifndef read_poll_timeout_atomic
#define read_poll_timeout_atomic(op, val, cond, delay_us, timeout_us, delay_before_read, args...) 	({ (void)(delay_us); (void)(timeout_us); (void)(delay_before_read); (val) = op(args); (cond) ? 0 : -ETIMEDOUT; })
#endif
#ifndef wait_event_killable
#define wait_event_killable(wq, cond) ((void)(wq), (cond) ? 0 : 0)
#endif
static inline bool mutex_is_locked(struct mutex *m) { return m ? (m->locked != 0) : false; }
#endif
#ifndef KBASE_TLSTREAM_TL_NEW_CTX
#define KBASE_TLSTREAM_TL_NEW_CTX(kbdev, kctx, id, tgid) do { (void)(kbdev); (void)(kctx); (void)(id); (void)(tgid); } while (0)
#define KBASE_TLSTREAM_TL_DEL_CTX(kbdev, kctx) do { (void)(kbdev); (void)(kctx); } while (0)
#endif
#ifndef BASE_CONTEXT_MMU_GROUP_ID_MASK
#define BASE_CONTEXT_MMU_GROUP_ID_MASK BASEP_CONTEXT_MMU_GROUP_ID_MASK
#define BASE_CONTEXT_MMU_GROUP_ID_SHIFT BASEP_CONTEXT_MMU_GROUP_ID_SHIFT
#endif
#ifndef KBASE_MEM_POOL_MAX_SIZE_KCTX
#define KBASE_MEM_POOL_MAX_SIZE_KCTX 1024U
#endif

static inline int atomic_add_return(int i, atomic_t *v) { return __atomic_add_fetch(&v->counter, i, __ATOMIC_SEQ_CST); }
static inline void rcu_read_lock(void) {}
static inline void rcu_read_unlock(void) {}
static inline struct pid *task_tgid(struct task_struct *t) { return get_task_pid(t, PIDTYPE_PID); }
static inline struct pid *get_pid(struct pid *p) { return p; }
static inline struct task_struct *pid_task(struct pid *p, int type) { (void)p; (void)type; return current; }
static inline void get_task_struct(struct task_struct *t) { (void)t; }
static inline void put_task_struct(struct task_struct *t) { (void)t; }
static inline void kbase_mem_mmgrab(void) {}
static inline void kbase_mem_mmdrop(void *mm) { (void)mm; }
static inline void bitmap_copy(unsigned long *dst, const unsigned long *src, unsigned int nbits)
{
	memcpy(dst, src, BITS_TO_LONGS(nbits) * sizeof(unsigned long));
}
static inline bool kbase_has_arbiter(struct kbase_device *kbdev) { (void)kbdev; return false; }
static inline bool kbase_pm_is_suspending(struct kbase_device *kbdev) { return kbdev ? kbdev->pm.suspending : false; }
static inline bool kbase_pm_is_resuming(struct kbase_device *kbdev) { return kbdev ? kbdev->pm.resuming : false; }
static inline void kbase_timeline_post_kbase_context_destroy(struct kbase_context *kctx) { (void)kctx; }
#ifndef vzalloc
static inline void *vzalloc(size_t sz) { return calloc(1, sz); }
#endif
#ifndef vfree
static inline void vfree(const void *p) { free((void *)p); }
#endif

/* mmdrop from linux/mm.h */
static inline void kbase_timeline_post_kbase_context_create(struct kbase_context *kctx) { (void)kctx; }
static inline void kbase_timeline_pre_kbase_context_destroy(struct kbase_context *kctx) { (void)kctx; }
/* kbase_context_mmu_group_id_get from upstream mmu/mali_kbase_mmu.h */
static inline int bitmap_andnot(unsigned long *dst, const unsigned long *src1,
				const unsigned long *src2, unsigned int nbits)
{
	unsigned int n = BITS_TO_LONGS(nbits);
	unsigned long nz = 0;
	for (unsigned int i = 0; i < n; i++) {
		dst[i] = src1[i] & ~src2[i];
		nz |= dst[i];
	}
	return nz != 0;
}

#ifndef KBASE_EXPORT_SYMBOL
#define KBASE_EXPORT_SYMBOL(sym)
#endif
#ifndef KBASE_EXPORT_TEST_API
#define KBASE_EXPORT_TEST_API(sym)
#endif


struct static_key_false { int enabled; };
#define DEFINE_STATIC_KEY_FALSE(name) struct static_key_false name = { 0 }
#define static_branch_unlikely(key) ((key)->enabled != 0)
#define static_branch_likely(key) ((key)->enabled != 0)
#define static_branch_enable(key) do { (key)->enabled = 1; } while (0)
#define static_branch_disable(key) do { (key)->enabled = 0; } while (0)
#ifndef module_param
#define module_param(name, type, perm)
#endif
#ifndef MODULE_PARM_DESC
#define MODULE_PARM_DESC(parm, desc)
#endif

typedef unsigned int isolate_mode_t;
enum migrate_mode { MIGRATE_ASYNC = 0, MIGRATE_SYNC_LIGHT, MIGRATE_SYNC, MIGRATE_SYNC_NO_COPY };
#ifndef GPU_PAGES_PER_CPU_PAGE
#define GPU_PAGES_PER_CPU_PAGE 1U
#endif
#ifndef WQ_UNBOUND
#define WQ_UNBOUND (1U << 1)
#endif
#ifndef WQ_MEM_RECLAIM
#define WQ_MEM_RECLAIM (1U << 3)
#endif
struct movable_operations {
	bool (*isolate_page)(struct page *page, isolate_mode_t mode);
	int (*migrate_page)(struct page *newpage, struct page *page, enum migrate_mode mode);
	void (*putback_page)(struct page *page);
};
static inline void kbase_mem_migrate_set_address_space_ops(struct kbase_device *kbdev, struct file *fp)
{
	(void)kbdev; (void)fp;
}


#ifndef _KBASE_MEM_MIGRATE_SHIM_HELPERS
#define _KBASE_MEM_MIGRATE_SHIM_HELPERS
#define SetPagePrivate(p) do { (void)(p); } while (0)
#define ClearPagePrivate(p) do { (void)(p); } while (0)
#define __SetPageMovable(p, m) do { (void)(p); (void)(m); } while (0)
#define __ClearPageMovable(p) do { (void)(p); } while (0)
#define lock_page(p) do { (void)(p); } while (0)
#define unlock_page(p) do { (void)(p); } while (0)
/* get_page from linux/mm.h */
/* put_page from linux/mm.h */
#define get_file(f) do { (void)(f); } while (0)
#define fput(f) do { (void)(f); } while (0)
/* unmap_mapping_range from linux/mm.h */
/* sema_init/down/up provided by linux/semaphore.h */
#ifndef preempt_disable
#define preempt_disable() do {} while (0)
#define preempt_enable() do {} while (0)
#endif
#ifndef spin_trylock
static inline int spin_trylock(spinlock_t *l) { if (pthread_mutex_trylock(&l->m) == 0) { kbase_ko_spinlock_enter(); return 1; } return 0; }
#endif
#ifndef WARN_ONCE
#define WARN_ONCE(cond, fmt, ...) WARN_ON(cond)
#endif
#ifndef dev_WARN
#define dev_WARN(dev, fmt, ...) do { (void)(dev); } while (0)
#endif
#ifndef alloc_workqueue
static inline struct workqueue_struct *alloc_workqueue(const char *fmt, unsigned int flags, int max_active, ...)
{
	(void)fmt; (void)flags; (void)max_active;
	return (struct workqueue_struct *)calloc(1, sizeof(int));
}
#endif
#ifndef destroy_workqueue
#endif
static inline bool is_partial(struct tagged_addr t) { (void)t; return false; }
/* provided by lifted mali_kbase_mem[_linux].c */
#define static_branch_inc(key) do { (key)->enabled++; } while (0)
#define static_branch_dec(key) do { if ((key)->enabled > 0) (key)->enabled--; } while (0)
/* provided by lifted mmu/mali_kbase_mmu.c */
/* provided by lifted mmu/mali_kbase_mmu.c */
#endif


#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
static inline u64 kbase_mem_group_id_set(u8 id)
{
	return ((u64)(id & 0xFU)) << 18;
}
static inline bool kbase_mem_allow_alloc(struct kbase_context *kctx)
{
	return kctx != NULL;
}
static inline bool kbase_is_region_shrinkable(struct kbase_va_region *reg)
{
	return reg && (reg->flags & KBASE_REG_DONT_NEED);
}
static inline size_t kbase_reg_current_backed_size(struct kbase_va_region *reg)
{
	return (reg && reg->gpu_alloc) ? reg->gpu_alloc->nents : 0;
}
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
/* kbase_sync_mem_regions from lifted mali_kbase_mem_linux.c */
/* provided by lifted mali_kbase_mem[_linux].c */

static inline int atomic_sub_return(int i, atomic_t *v)
{
	return __atomic_sub_fetch(&v->counter, i, __ATOMIC_SEQ_CST);
}
#ifndef for_each_set_bit
#define for_each_set_bit(bit, addr, size) 	for ((bit) = find_first_bit((addr), (size)); 	     (bit) < (size); 	     (bit) = find_next_bit((addr), (size), (bit) + 1))
#endif

static inline bool schedule_work(struct work_struct *work)
{
	(void)work;
	return true;
}

static inline int mutex_trylock(struct mutex *m)
{
	if (!m) return 0;
	if (pthread_mutex_trylock(&m->m) == 0) {
		m->locked = 1;
		return 1;
	}
	return 0;
}
/* kbase_csf_fw_io_wait_event_timeout provided by upstream csf/mali_kbase_csf_fw_io.h */

#include <mali_kbase_csf_scheduler.h>

#include "mali_kbase_csf_kcpu.h"
#ifndef DEFINE_SPINLOCK
#define DEFINE_SPINLOCK(x) spinlock_t x = { 0 }
#endif
#ifndef jiffies
#define jiffies ((unsigned long)(ktime_get_raw_ns() / 1000000ULL))
static inline ktime_t ktime_get_raw(void) { return (ktime_t)ktime_get_raw_ns(); }
static inline ktime_t ktime_get(void) { return (ktime_t)ktime_get_raw_ns(); }
static inline ktime_t ktime_get_real(void) { return (ktime_t)ktime_get_raw_ns(); }

#endif
#ifndef KBASE_RESERVED_REG_JIT_ALLOC
#define KBASE_RESERVED_REG_JIT_ALLOC ((struct kbase_va_region *)0x1)
#endif
#ifndef KBASE_KTRACE_ADD_CSF_KCPU
#define KBASE_KTRACE_ADD_CSF_KCPU(kbdev, code, queue, info_val, ...) do { (void)(kbdev); (void)(queue); (void)(info_val); } while (0)
#endif
enum {
	KCPU_QUEUE_CREATE = 1,
	KCPU_QUEUE_DELETE,
	KCPU_CQS_SET,
	KCPU_CQS_WAIT_START,
	KCPU_CQS_WAIT_END,
	KCPU_FENCE_SIGNAL,
	KCPU_FENCE_WAIT_START,
	KCPU_FENCE_WAIT_END,
};
#ifndef dev_warn_ratelimited
#define dev_warn_ratelimited(dev, fmt, ...) dev_warn(dev, fmt, ##__VA_ARGS__)
#endif
#ifndef dev_err_ratelimited
#define dev_err_ratelimited(dev, fmt, ...) dev_err(dev, fmt, ##__VA_ARGS__)
#endif
#ifndef KBASE_TLSTREAM_TL_KBASE_ARRAY_BEGIN_KCPUQUEUE_EXECUTE_JIT_ALLOC_END
#define KBASE_TLSTREAM_TL_KBASE_ARRAY_BEGIN_KCPUQUEUE_EXECUTE_JIT_ALLOC_END(...) do { } while (0)
#define KBASE_TLSTREAM_TL_KBASE_ARRAY_ITEM_KCPUQUEUE_EXECUTE_JIT_ALLOC_END(...) do { } while (0)
#define KBASE_TLSTREAM_TL_KBASE_ARRAY_BEGIN_KCPUQUEUE_EXECUTE_JIT_FREE_END(...) do { } while (0)
#define KBASE_TLSTREAM_TL_KBASE_ARRAY_ITEM_KCPUQUEUE_EXECUTE_JIT_FREE_END(...) do { } while (0)
#define KBASE_TLSTREAM_TL_KBASE_KCPUQUEUE_EXECUTE_CQS_SET_OPERATION(...) do { } while (0)
#endif

/* copy_to_user from linux/uaccess.h */
static inline void *kmalloc_array(size_t n, size_t size, gfp_t flags)
{
	(void)flags;
	return (n && size > ((size_t)-1) / n) ? NULL : calloc(n, size);
}
static inline void *kcalloc(size_t n, size_t size, gfp_t flags)
{
	return kmalloc_array(n, size, flags);
}
static inline int atomic_inc_return(atomic_t *v) { return __atomic_add_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
static inline int atomic_dec_return(atomic_t *v) { return __atomic_sub_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
static inline int64_t atomic64_inc_return(atomic64_t *v) { return __atomic_add_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
static inline bool kbase_refcount_inc_not_zero(kbase_refcount_t *r)
{
	int v = atomic_read(r);
	if (v == 0) return false;
	atomic_inc(r);
	return true;
}
static inline bool bitmap_full(const unsigned long *src, unsigned int nbits)
{
	for (unsigned int i = 0; i < nbits; i++) {
		if (!test_bit(i, src)) return false;
	}
	return true;
}
/* down_read provided by rw_semaphore */
/* up_read provided by rw_semaphore */
/* provided by lifted mali_kbase_mem[_linux].c */
static inline bool kbase_mem_is_imported(enum kbase_memory_type type)
{
	return type == KBASE_MEM_TYPE_IMPORTED_UMM || type == KBASE_MEM_TYPE_IMPORTED_USER_BUF;
}
/* provided by lifted mali_kbase_mem[_linux].c */
static inline void __module_get(struct module *m) { (void)m; }
static inline void kbase_timer_setup(struct timer_list *t, void (*cb)(struct timer_list *))
{
	if (t) { t->function = cb; t->expires = 0; }
}
int mod_timer(struct timer_list *t, unsigned long expires);
int del_timer(struct timer_list *t);
int del_timer_sync(struct timer_list *t);
int timer_pending(const struct timer_list *t);
bool kbase_ko_queue_work_on(struct workqueue_struct *wq, struct work_struct *w);
bool kbase_ko_queue_work(struct work_struct *w);
bool kbase_ko_flush_work(struct work_struct *w);
bool kbase_ko_cancel_work_sync(struct work_struct *w);
static inline bool cancel_work_sync(struct work_struct *w) { return kbase_ko_cancel_work_sync(w); }
#ifndef INIT_WORK
#define INIT_WORK(w, fn) do { (w)->func = (fn); INIT_LIST_HEAD(&(w)->entry); } while (0)
#endif
static inline bool queue_work(struct workqueue_struct *wq, struct work_struct *w)
{
	return kbase_ko_queue_work_on(wq, w);
}
void destroy_workqueue(struct workqueue_struct *wq);
void kbase_csf_scheduler_enqueue_kcpuq_work(struct kbase_kcpu_command_queue *q);
/* provided by lifted mali_kbase_mem[_linux].c */
/* provided by lifted mali_kbase_mem[_linux].c */
int kbasep_jit_alloc_validate(struct kbase_context *kctx, struct base_jit_alloc_info *info);
/* provided by lifted mali_kbase_mem[_linux].c */
/* kbase_sticky_resource_release from lifted mali_kbase_mem.c */
static inline u64 dma_fence_context_alloc(unsigned int num)
{
	static atomic64_t ctx = { 1 };
	return (u64)__atomic_fetch_add(&ctx.counter, (int64_t)num, __ATOMIC_SEQ_CST);
}
static inline void dma_fence_init(struct dma_fence *f, const struct dma_fence_ops *ops,
	spinlock_t *lock, u64 context, u64 seqno)
{
	memset(f, 0, sizeof(*f));
	f->ops = ops;
	f->lock = lock;
	f->context = context;
	f->seqno = seqno;
	f->status = 0;
	atomic_set(&f->refcount, 1);
	INIT_LIST_HEAD(&f->cb_list);
}
int kbase_ko_dma_fence_signal(struct dma_fence *f);
int kbase_ko_dma_fence_add_callback(struct dma_fence *f, struct dma_fence_cb *cb,
				    void (*func)(struct dma_fence *, struct dma_fence_cb *));
bool kbase_ko_dma_fence_remove_callback(struct dma_fence *f, struct dma_fence_cb *cb);
static inline int dma_fence_signal(struct dma_fence *f)
{
	return kbase_ko_dma_fence_signal(f);
}
static inline void dma_fence_set_error_helper(struct dma_fence *f, int err)
{
	if (f) f->status = err;
}
static inline int dma_fence_add_callback(struct dma_fence *f, struct dma_fence_cb *cb,
	void (*func)(struct dma_fence *, struct dma_fence_cb *))
{
	return kbase_ko_dma_fence_add_callback(f, cb, func);
}
static inline bool dma_fence_remove_callback(struct dma_fence *f, struct dma_fence_cb *cb)
{
	return kbase_ko_dma_fence_remove_callback(f, cb);
}
struct sync_file *kbase_ko_sync_file_create(struct dma_fence *f);
int kbase_ko_get_unused_fd_flags(unsigned int flags);
void kbase_ko_fd_install(unsigned int fd, struct file *f);
void kbase_ko_put_unused_fd(unsigned int fd);
static inline struct sync_file *sync_file_create(struct dma_fence *f) { return kbase_ko_sync_file_create(f); }
static inline int get_unused_fd_flags(unsigned int flags) { return kbase_ko_get_unused_fd_flags(flags); }
static inline void fd_install(unsigned int fd, struct file *f) { kbase_ko_fd_install(fd, f); }
static inline void put_unused_fd(unsigned int fd) { kbase_ko_put_unused_fd(fd); }
#include "mali_kbase_csf_event.h"

#ifndef KBASE_TLSTREAM_TL_KBASE_ARRAY_END_KCPUQUEUE_EXECUTE_JIT_ALLOC_END
#define KBASE_TLSTREAM_TL_KBASE_ARRAY_END_KCPUQUEUE_EXECUTE_JIT_ALLOC_END(...) do { } while (0)
#define KBASE_TLSTREAM_TL_KBASE_ARRAY_END_KCPUQUEUE_EXECUTE_JIT_FREE_END(...) do { } while (0)
#endif
#ifndef KBASE_ALLOW_ERROR_INJECTION_TEST_API
#define KBASE_ALLOW_ERROR_INJECTION_TEST_API(fn, etype)
#endif

/* Wave-4 MMU CSF + Fault Decoder shim definitions */
#ifndef MCU_AS_NR
#define MCU_AS_NR 0
#endif
#ifndef BASE_MAX_NR_AS
#define BASE_MAX_NR_AS 16
#endif
#ifndef KBASE_MEMATTR_IMPL_DEF_CACHE_POLICY
#define KBASE_MEMATTR_IMPL_DEF_CACHE_POLICY          0x48ULL
#define KBASE_MEMATTR_FORCE_TO_CACHE_ALL             0x88ULL
#define KBASE_MEMATTR_WRITE_ALLOC                    0x4EULL
#define KBASE_MEMATTR_AARCH64_OUTER_IMPL_DEF         0x48ULL
#define KBASE_MEMATTR_AARCH64_OUTER_WA               0x4EULL
#define KBASE_MEMATTR_AARCH64_NON_CACHEABLE          0x44ULL
#define KBASE_MEMATTR_AARCH64_SHARED                 0x48ULL
#define KBASE_MEMATTR_INDEX_IMPL_DEF_CACHE_POLICY    0
#define KBASE_MEMATTR_INDEX_FORCE_TO_CACHE_ALL       1
#define KBASE_MEMATTR_INDEX_WRITE_ALLOC              2
#define KBASE_MEMATTR_INDEX_OUTER_IMPL_DEF           3
#define KBASE_MEMATTR_INDEX_OUTER_WA                 4
#define KBASE_MEMATTR_INDEX_NON_CACHEABLE            5
#define KBASE_MEMATTR_INDEX_SHARED                   6
#endif
#ifndef AS_FAULTSTATUS_ACCESS_TYPE_ATOMIC
#define AS_FAULTSTATUS_ACCESS_TYPE_ATOMIC  0x0
#define AS_FAULTSTATUS_ACCESS_TYPE_EX      0x1
#define AS_FAULTSTATUS_ACCESS_TYPE_EXECUTE 0x1
#define AS_FAULTSTATUS_ACCESS_TYPE_READ    0x2
#define AS_FAULTSTATUS_ACCESS_TYPE_WRITE   0x3
#endif
#ifndef GPU_FAULTSTATUS_EXCEPTION_TYPE_GPU_BUS_FAULT
#define GPU_FAULTSTATUS_EXCEPTION_TYPE_GPU_BUS_FAULT              0x80
#define GPU_FAULTSTATUS_EXCEPTION_TYPE_GPU_SHAREABILITY_FAULT     0x88
#define GPU_FAULTSTATUS_EXCEPTION_TYPE_SYSTEM_SHAREABILITY_FAULT  0x89
#define GPU_FAULTSTATUS_EXCEPTION_TYPE_GPU_CACHEABILITY_FAULT     0x8A
#endif
#ifndef DF_GPU_PAGE_FAULT
#define DF_GPU_PAGE_FAULT 0
#endif
#ifndef KCTX_AS_DISABLED_ON_FAULT
#define KCTX_AS_DISABLED_ON_FAULT   20
#define KCTX_PAGE_FAULT_REPORT_SKIP 21
#endif
/* enum kbase_mmu_fault_type provided by lifted mmu/mali_kbase_mmu_hw.h */
/* MMU/GPU register enums provided by lifted hw_access/regmap */

/* Real kbase_io_* and kbase_reg_* are provided by lifted mali_kbase_io.c,
 * hw_access/mali_kbase_hw_access.c, hw_access/backend/mali_kbase_hw_access_real_hw.c,
 * and hw_access/regmap/mali_kbase_regmap_csf.c. */
/* mali_kbase_io.h not present in VX504X08X */
#include <hw_access/mali_kbase_hw_access_regmap.h>
#include <hw_access/mali_kbase_hw_access.h>
#include <backend/gpu/mali_kbase_pm_internal.h>
#include <mmu/mali_kbase_mmu_hw.h>
#include <device/mali_kbase_device.h>
#include <csf/mali_kbase_debug_csf_fault.h>
/* provided by lifted mmu/mali_kbase_mmu.c */
void kbase_csf_ctx_handle_fault(struct kbase_context *kctx, struct kbase_fault *fault);
void kbase_csf_ctx_report_page_fault_for_active_groups(struct kbase_context *kctx, struct kbase_fault *fault);
/* provided by lifted mmu/mali_kbase_mmu_hw_direct.c */
/* provided by lifted mmu/mali_kbase_mmu_hw_direct.c */
static inline bool kbase_as_has_bus_fault(struct kbase_as *as, struct kbase_fault *fault) { return fault == &as->bf_data; }
static inline bool kbase_as_has_page_fault(struct kbase_as *as, struct kbase_fault *fault) { return fault == &as->pf_data; }
struct kbase_context *kbase_ctx_sched_as_to_ctx_nolock(struct kbase_device *kbdev, size_t as_nr);
struct kbase_context *kbase_ctx_sched_as_to_ctx(struct kbase_device *kbdev, size_t as_nr);
struct kbase_context *kbase_ctx_sched_as_to_ctx_refcount(struct kbase_device *kbdev, size_t as_nr);
void kbase_ctx_sched_retain_ctx_refcount(struct kbase_context *kctx);
void kbase_ctx_sched_release_ctx(struct kbase_context *kctx);
void kbase_ctx_sched_release_ctx_lock(struct kbase_context *kctx);
/* provided by lifted mmu/mali_kbase_mmu.c */
/* provided by lifted mmu/mali_kbase_mmu.c */
#ifndef WQ_UNBOUND
#define WQ_UNBOUND 1
#endif


#ifndef KBASE_DEVICE_REG_SIZE
#define KBASE_DEVICE_REG_SIZE 0x480000U
#endif
#ifndef DEVICE_ATTR_RW
struct device_attribute { struct attribute attr; };
#define DEVICE_ATTR_RW(_name) struct device_attribute dev_attr_##_name = { .attr = { .name = #_name } }
#ifndef DEVICE_ATTR
#define DEVICE_ATTR(_name, _mode, _show, _store) struct device_attribute dev_attr_##_name = { .attr = { .name = #_name } }
#endif
static inline int kstrtoul(const char *s, unsigned int base, unsigned long *res)
{
	char *end = NULL;
	if (!s || !res) return -EINVAL;
	*res = strtoul(s, &end, (int)base);
	return (end && end != s) ? 0 : -EINVAL;
}
static inline size_t kbase_mem_pool_debugfs_size(void *array, size_t idx) { (void)array; (void)idx; return 0; }
static inline void kbase_mem_pool_debugfs_trim(void *array, size_t idx, size_t val) { (void)array; (void)idx; (void)val; }
static inline size_t kbase_mem_pool_debugfs_max_size(void *array, size_t idx) { (void)array; (void)idx; return 0; }
static inline void kbase_mem_pool_debugfs_set_max_size(void *array, size_t idx, size_t val) { (void)array; (void)idx; (void)val; }
static inline size_t kbase_mem_pool_config_debugfs_max_size(void *array, size_t idx) { (void)array; (void)idx; return 0; }
static inline ssize_t kbase_debugfs_helper_get_attr_to_string(char *buf, size_t size, void *array, size_t n, size_t (*fn)(void *, size_t)) { (void)buf; (void)size; (void)array; (void)n; (void)fn; return 0; }
static inline ssize_t kbase_debugfs_helper_set_attr_from_string(const char *buf, void *array, size_t n, void (*fn)(void *, size_t, size_t)) { (void)buf; (void)array; (void)n; (void)fn; return 0; }
#endif
#ifndef sysfs_create_file
static inline int sysfs_create_file(void *kobj, const struct attribute *attr) { (void)kobj; (void)attr; return 0; }
static inline void sysfs_remove_file(void *kobj, const struct attribute *attr) { (void)kobj; (void)attr; }
#endif
#ifndef kstrtou64
static inline int kstrtou64(const char *s, unsigned int base, u64 *res)
{
	if (!s || !res) return -EINVAL;
	char *end = NULL;
	unsigned long long v = strtoull(s, &end, (int)base);
	if (end == s) return -EINVAL;
	*res = (u64)v;
	return 0;
}
#endif
#ifndef sysfs_emit
static inline int sysfs_emit(char *buf, const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	int r = vsnprintf(buf, PAGE_SIZE, fmt, ap);
	va_end(ap);
	return r;
}
#endif

#ifndef KBASE_EXPORT_TEST_API
#define KBASE_EXPORT_TEST_API(sym)
#endif
#ifndef GPU_ID_PRODUCT_LBEX
#define GPU_ID_PRODUCT_LBEX 0x9000U
#define GPU_ID_PRODUCT_TBEX 0x9001U
#define GPU_ID_PRODUCT_TBAX 0x9002U
#define GPU_ID_PRODUCT_TTRX 0x9003U
#define GPU_ID_PRODUCT_TNAX 0x9004U
#define GPU_ID_PRODUCT_TGOX 0x7000U
#define GPU_ID_PRODUCT_TNOX 0x7001U
#endif
#ifndef kbase_hw_has_l2_slice_hash_feature
static inline bool kbase_hw_has_l2_slice_hash_feature(struct kbase_device *kbdev) { (void)kbdev; return false; }
#endif


#ifndef GENMASK
#define GENMASK(h, l) (((~0UL) - (1UL << (l)) + 1) & (~0UL >> (64 - 1 - (h))))
#endif
#ifndef PLATFORM_FUNCS
#include <mali_kbase_config.h>
#ifndef POWER_MANAGEMENT_CALLBACKS
#define POWER_MANAGEMENT_CALLBACKS NULL
#endif
/* enum kbase_devfreq_work_type defined above */
#define PLATFORM_FUNCS (NULL)
#endif


#ifndef fls64
static inline int fls64(u64 x)
{
	return x ? (64 - __builtin_clzll(x)) : 0;
}
#endif
#ifndef kbase_get_lock_region_min_size_log2
static inline u8 kbase_get_lock_region_min_size_log2(const struct kbase_gpu_props *props)
{
	(void)props;
	return 12U;
}
#endif
#ifndef mali_read_poll_timeout_atomic
#define mali_read_poll_timeout_atomic(op, val, cond, delay_us, timeout_us, sleep_before, args...) ({ 	int __ret = 0; 	(val) = op(args); 	if (!(cond)) { 		int __tries = 16; 		while (__tries-- > 0 && !(cond)) { (val) = op(args); } 		if (!(cond)) __ret = -ETIMEDOUT; 	} 	__ret; })
#endif
#ifndef kbase_gpu_cache_flush_and_busy_wait

#endif
/* provided by lifted mmu/mali_kbase_mmu.c */
#ifndef KBASE_TLSTREAM_AUX_MMU_COMMAND
#define KBASE_TLSTREAM_AUX_MMU_COMMAND(...) do {} while (0)
#define KBASE_TLSTREAM_TL_ATTRIB_AS_CONFIG(...) do {} while (0)
#define KBASE_TLSTREAM_JD_AS_INFO(...) do {} while (0)
#endif


#ifndef GROWABLE_FLAGS_REQUIRED
#define GROWABLE_FLAGS_REQUIRED (KBASE_REG_PF_GROW)
#endif
#ifndef BASEP_MEM_ACTIVE_JIT_ALLOC
#define BASEP_MEM_ACTIVE_JIT_ALLOC KBASE_REG_ACTIVE_JIT_ALLOC
#endif
#ifndef BASEP_MEM_PERMANENT_KERNEL_MAPPING
#define BASEP_MEM_PERMANENT_KERNEL_MAPPING ((base_mem_alloc_flags)1 << 63)
#endif
#ifndef BASEP_MEM_FIRST_FREE_FLAG
#define BASEP_MEM_FIRST_FREE_FLAG ((base_mem_alloc_flags)1 << (63 - BASEP_MEM_FLAGS_NR_BITS))
#endif
#ifndef KBASE_REG_IMPORT_PAD
#define KBASE_REG_IMPORT_PAD (1UL << 24)
#endif
#ifndef KBASE_MEM_PHY_ALLOC_ACCESSED_CACHED
#define KBASE_MEM_PHY_ALLOC_ACCESSED_CACHED (1U << 0)
#define KBASE_MEM_PHY_ALLOC_LARGE           (1U << 1)
#endif
#ifndef DEVNAME_SIZE
#define DEVNAME_SIZE 32
#endif
#ifndef KBASE_FW_MEM_POOL_MAX_SIZE_KBDEV
#define KBASE_FW_MEM_POOL_MAX_SIZE_KBDEV 16384U
#endif
struct kbase_sub_alloc {
	struct list_head link;
	struct page *page;
	u8 group_id;
	DECLARE_BITMAP(sub_pages, 16);
};
bool mmu_register_updateable(struct kbase_device *kbdev);
void kbase_mmu_page_fault_worker(struct work_struct *data);
void kbase_mmu_bus_fault_worker(struct work_struct *data);
void kbase_mmu_disable_as(struct kbase_device *kbdev, int as_nr);
void kbase_mmu_disable(struct kbase_context *kctx);
void kbase_mmu_update(struct kbase_device *kbdev, struct kbase_mmu_table *mmut, int as_nr);
int kbase_mmu_init(struct kbase_device *kbdev, struct kbase_mmu_table *mmut, struct kbase_context *kctx, int group_id);
void kbase_mmu_term(struct kbase_device *kbdev, struct kbase_mmu_table *mmut);



#ifndef KCTX_FORCE_SAME_VA
#define KCTX_FORCE_SAME_VA (1UL << 12)
#endif
#ifndef KBASE_PERMANENTLY_MAPPED_MEM_LIMIT_PAGES
#define KBASE_PERMANENTLY_MAPPED_MEM_LIMIT_PAGES 4096U
#endif
#ifndef CSF_HW_DOORBELL_PAGE_OFFSET
#define CSF_HW_DOORBELL_PAGE_OFFSET 0x80000UL
#define CSF_HW_DOORBELL_PAGE_SIZE   0x10000UL
#endif
#ifndef KBASE_MEM_GROUP_CSF_IO
#define KBASE_MEM_GROUP_CSF_IO 0U
#define KBASE_MEM_GROUP_CSF_FW 0U
#endif
enum kbase_sync_type {
	KBASE_SYNC_TO_CPU = 0,
	KBASE_SYNC_TO_DEVICE = 1,
};

/* Lifted mali_kbase_mem.c / mali_kbase_mem_linux.c / mmu/mali_kbase_mmu.c prototypes */
void kbase_gpu_vm_lock(struct kbase_context *kctx);
void kbase_gpu_vm_unlock(struct kbase_context *kctx);
void kbase_gpu_vm_lock_with_pmode_sync(struct kbase_context *kctx);
void kbase_gpu_vm_unlock_with_pmode_sync(struct kbase_context *kctx);
int kbase_gpu_munmap(struct kbase_context *kctx, struct kbase_va_region *reg);
bool kbase_is_large_pages_enabled(void);
int kbase_free_phy_pages_helper(struct kbase_mem_phy_alloc *alloc, size_t nr_pages_to_free);
void kbase_set_phy_alloc_page_status(struct kbase_context *kctx, struct kbase_mem_phy_alloc *alloc, enum kbase_page_status status);
int kbase_jit_init(struct kbase_context *kctx);
void kbase_jit_term(struct kbase_context *kctx);
struct kbase_va_region *kbase_jit_allocate(struct kbase_context *kctx, const struct base_jit_alloc_info *info, bool ignore_pressure_limit);
void kbase_jit_free(struct kbase_context *kctx, struct kbase_va_region *reg);
bool kbase_jit_evict(struct kbase_context *kctx);
int kbase_sticky_resource_init(struct kbase_context *kctx);
void kbase_sticky_resource_term(struct kbase_context *kctx);
struct kbase_ctx_ext_res_meta *kbase_sticky_resource_acquire(struct kbase_context *kctx, u64 gpu_addr, struct mm_struct *locked_mm);
bool kbase_sticky_resource_release(struct kbase_context *kctx, struct kbase_ctx_ext_res_meta *meta, u64 gpu_addr);
bool kbase_sticky_resource_release_force(struct kbase_context *kctx, struct kbase_ctx_ext_res_meta *meta, u64 gpu_addr);
int kbase_user_buf_from_empty_to_pinned(struct kbase_context *kctx, struct kbase_va_region *reg);
int kbase_mem_evictable_init(struct kbase_context *kctx);
void kbase_mem_evictable_deinit(struct kbase_context *kctx);
bool kbase_mem_evictable_unmake(struct kbase_mem_phy_alloc *alloc);
void kbase_mem_shrink_cpu_mapping(struct kbase_context *kctx, struct kbase_va_region *reg, u64 new_pages, u64 old_pages);
int kbase_mem_shrink_gpu_mapping(struct kbase_context *kctx, struct kbase_va_region *reg, u64 new_pages, u64 old_pages);

extern const struct vm_operations_struct kbase_vm_ops;

#ifndef BASEP_MEM_WRITE_ALLOC_PAGES_HANDLE
#define BASEP_MEM_WRITE_ALLOC_PAGES_HANDLE      (1ULL << 12)
#endif
#ifndef BASE_MEM_MMU_DUMP_HANDLE
#define BASE_MEM_MMU_DUMP_HANDLE                (2ULL << 12)
#endif
#ifndef BASEP_MEM_CSF_USER_REG_PAGE_HANDLE
#define BASEP_MEM_CSF_USER_REG_PAGE_HANDLE      (4ULL << 12)
#endif
#ifndef BASEP_MEM_CSF_USER_IO_PAGES_HANDLE
#define BASEP_MEM_CSF_USER_IO_PAGES_HANDLE      (5ULL << 12)
#endif
#ifndef BASE_MEM_COOKIE_BASE
#define BASE_MEM_COOKIE_BASE                    (64ULL << 12)
#endif
#ifndef BASE_MEM_FIRST_FREE_ADDRESS
#define BASE_MEM_FIRST_FREE_ADDRESS             (128ULL << 12)
#endif

#undef LOCAL_PAGE_SHIFT
#define LOCAL_PAGE_SHIFT PAGE_SHIFT
#include <mali_kbase_mem_linux.h>

#include <linux/highmem.h>
#include <linux/mm.h>
#include <linux/uaccess.h>
#include <mali_linux_trace.h>

#ifndef BUG_ON
#define BUG_ON(cond) do { (void)(cond); } while (0)
#endif
#ifndef PAGE_ALIGN
#define PAGE_ALIGN(addr) (((addr) + PAGE_SIZE - 1UL) & ~(PAGE_SIZE - 1UL))
#endif
#ifndef compiletime_assert
#define compiletime_assert(cond, msg) do { (void)(cond); (void)(msg); } while (0)
#endif
#ifndef pr_debug
#define pr_debug(fmt, ...) do { (void)(fmt); } while (0)
#endif
#ifndef pgprot_device
#define pgprot_device(prot) (prot)
#endif
#ifndef in_atomic
#define in_atomic() (0)
#endif
#ifndef cache_line_size
#define cache_line_size() (64U)
#endif
#ifndef IS_PAGE_MOVABLE
#ifndef IS_PAGE_MOVABLE
#define IS_PAGE_MOVABLE(status) (0)
#endif
#ifndef PAGE_ISOLATE_SET
#define PAGE_ISOLATE_SET(status, val) ((status) | ((val) ? 0x80U : 0U))
#endif
#ifndef PAGE_MOVABLE_CLEAR
#define PAGE_MOVABLE_CLEAR(status) (status)
#endif
#endif
#ifndef index_in_large_page
#define index_in_large_page(t) ((as_phys_addr_t(t) >> PAGE_SHIFT) & (NUM_PAGES_IN_2MB_LARGE_PAGE - 1U))
#endif
#ifndef kmalloc
static inline void *kmalloc(size_t size, gfp_t flags) { (void)flags; return malloc(size ? size : 1); }
#endif
#include <linux/vmalloc.h>
static inline void atomic64_dec(atomic64_t *v) { __atomic_sub_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
static inline void atomic_long_add(long i, atomic_long_t *v) { __atomic_add_fetch(&v->counter, i, __ATOMIC_SEQ_CST); }
static inline void downgrade_write(struct rw_semaphore *sem) { (void)sem; }
static inline void list_move_tail(struct list_head *list, struct list_head *head)
{
	list_del(list);
	list_add_tail(list, head);
}
static inline void __vm_flags_mod(struct vm_area_struct *vma, vm_flags_t set, vm_flags_t clear)
{
	if (vma) {
		vma->vm_flags |= set;
		vma->vm_flags &= ~clear;
	}
}
static inline bool flush_work(struct work_struct *work) { return kbase_ko_flush_work(work); }
void flush_workqueue(struct workqueue_struct *wq);
static inline dma_addr_t kbase_dma_addr_from_tagged(struct tagged_addr t)
{
	return (dma_addr_t)as_phys_addr_t(t);
}
static inline u8 kbase_mem_group_id_get(base_mem_alloc_flags flags)
{
	return (u8)((flags >> 22) & 0xFU);
}
static inline bool kbase_device_is_cpu_coherent(struct kbase_device *kbdev)
{
	return kbdev ? (kbdev->system_coherency == COHERENCY_ACE) : false;
}
/* mali_kbase_supports_cap declared by mali_kbase_caps.h */
static inline bool kbase_import_size_is_valid(struct kbase_device *kbdev, u64 size)
{
	(void)kbdev;
	return size > 0 && size <= (1ULL << 40);
}
static inline bool kbase_alias_size_is_valid(struct kbase_device *kbdev, u64 nents)
{
	(void)kbdev;
	return nents > 0 && nents <= (1ULL << 36);
}
static inline struct kbase_mem_phy_alloc *kbase_mem_phy_alloc_get(struct kbase_mem_phy_alloc *alloc)
{
	if (alloc)
		atomic_inc(&alloc->kref);
	return alloc;
}
static inline struct kbase_mem_phy_alloc *kbase_mem_phy_alloc_gpu_mapped(struct kbase_mem_phy_alloc *alloc)
{
	if (alloc)
		atomic64_inc(&alloc->gpu_mappings);
	return alloc;
}
static inline void kbase_mem_phy_alloc_gpu_unmapped(struct kbase_mem_phy_alloc *alloc)
{
	if (alloc)
		atomic64_dec(&alloc->gpu_mappings);
}
static inline struct kbase_mem_phy_alloc *kbase_mem_phy_alloc_kernel_mapped(struct kbase_mem_phy_alloc *alloc)
{
	if (alloc)
		atomic_inc(&alloc->kernel_mappings);
	return alloc;
}
static inline void kbase_mem_phy_alloc_kernel_unmapped(struct kbase_mem_phy_alloc *alloc)
{
	if (alloc)
		atomic_dec(&alloc->kernel_mappings);
}
static inline struct kbase_va_region *kbase_va_region_alloc_get(struct kbase_context *kctx, struct kbase_va_region *reg)
{
	(void)kctx;
	if (reg)
		atomic_inc(&reg->va_refcnt);
	return reg;
}
static inline void kbase_process_page_usage_inc(struct kbase_context *kctx, int pages)
{
	if (kctx)
		__atomic_add_fetch(&kctx->used_pages.counter, pages, __ATOMIC_SEQ_CST);
}
static inline void kbase_process_page_usage_dec(struct kbase_context *kctx, int pages)
{
	if (kctx)
		__atomic_sub_fetch(&kctx->used_pages.counter, pages, __ATOMIC_SEQ_CST);
}
struct kbase_mem_phy_alloc *kbase_alloc_create(struct kbase_context *kctx, size_t nr_pages,
					       enum kbase_memory_type type, int group_id);
int kbase_reg_prepare_native(struct kbase_va_region *reg, struct kbase_context *kctx, int group_id);
void kbase_add_dma_buf_usage(struct kbase_context *kctx, struct kbase_mem_phy_alloc *alloc);
void kbase_remove_dma_buf_usage(struct kbase_context *kctx, struct kbase_mem_phy_alloc *alloc);
bool kbase_csf_scheduler_delegate_imported_buf_alloc_free(struct kbase_mem_phy_alloc *alloc);
int kbase_csf_alloc_command_stream_user_pages(struct kbase_context *kctx, struct kbase_queue *queue);
void kbase_csf_queue_unbind(struct kbase_queue *queue, bool process_exit);
void kbase_csf_queue_unbind_stopped(struct kbase_queue *queue);
void kbase_link_event_mem_page(struct kbase_context *kctx, struct kbase_va_region *reg);
long kbase_get_user_pages(unsigned long start, unsigned long nr_pages, unsigned int gup_flags,
			  struct page **pages, struct vm_area_struct **vmas);
long kbase_pin_user_pages_remote(struct task_struct *tsk, struct mm_struct *mm, unsigned long start,
				 unsigned long nr_pages, unsigned int gup_flags, struct page **pages,
				 struct vm_area_struct **vmas, int *locked);
void kbase_unpin_user_buf_page(struct page *page);
struct vm_area_struct *find_vma_intersection(struct mm_struct *mm, unsigned long start_addr, unsigned long end_addr);
void kbase_ko_shim_register_vma(struct vm_area_struct *vma);
void kbase_ko_shim_unregister_vma(struct vm_area_struct *vma);
dma_addr_t dma_map_page_attrs(struct device *dev, struct page *page, size_t offset, size_t size,
			      enum dma_data_direction dir, unsigned long attrs);
void dma_unmap_page_attrs(struct device *dev, dma_addr_t addr, size_t size,
			  enum dma_data_direction dir, unsigned long attrs);


static inline unsigned int bitmap_weight(const unsigned long *src, unsigned int nbits)
{
	unsigned int w = 0, i;
	for (i = 0; i < nbits; i++) {
		if (test_bit(i, src))
			w++;
	}
	return w;
}
static inline unsigned long find_next_zero_bit(const unsigned long *addr,
					       unsigned long size, unsigned long offset)
{
	unsigned long i;
	for (i = offset; i < size; i++) {
		if (!test_bit((unsigned int)i, addr))
			return i;
	}
	return size;
}
static inline char *strstrip(char *str)
{
	size_t len;
	if (!str) return str;
	while (*str == ' ' || *str == '\t' || *str == '\n' || *str == '\r')
		str++;
	len = strlen(str);
	while (len > 0 && (str[len - 1] == ' ' || str[len - 1] == '\t' ||
			   str[len - 1] == '\n' || str[len - 1] == '\r'))
		str[--len] = '\0';
	return str;
}
static inline int remap_vmalloc_range(struct vm_area_struct *vma, void *addr, unsigned long pgoff)
{
	(void)vma; (void)addr; (void)pgoff;
	return 0;
}
void kbase_mem_pool_free_lite_defer(struct kbase_mem_pool *pool, struct page *p, bool dirty);


/* M2-Residual (pm_driver.c) hrtimer & M4 CSF/hwcnt/ipa boundary helpers */
#ifndef HR_TIMER_DELAY_MSEC
#define HR_TIMER_DELAY_MSEC(x) ((ktime_t)((s64)(x) * 1000000LL))
#define HR_TIMER_DELAY_NSEC(x) ((ktime_t)(x))
#endif
static inline void hrtimer_init_on_stack(struct hrtimer *timer, int clock_id, int mode)
{
	(void)timer; (void)clock_id; (void)mode;
}
static inline void destroy_hrtimer_on_stack(struct hrtimer *timer) { (void)timer; }
static inline bool kbase_csf_dev_has_ne(struct kbase_device *kbdev) { (void)kbdev; return false; }
static inline bool kbase_csf_dev_has_rtu(struct kbase_device *kbdev) { (void)kbdev; return false; }
/* Provided by lifted csf/mali_kbase_csf_firmware_no_mali.c and csf/mali_kbase_csf_fw_io_no_mali.c */
bool kbase_csf_firmware_core_attr_updated(struct kbase_device *kbdev);
void kbase_csf_firmware_disable_mcu(struct kbase_device *kbdev);
void kbase_csf_firmware_disable_mcu_wait(struct kbase_device *kbdev);
void kbase_csf_firmware_global_reinit(struct kbase_device *kbdev, u64 core_mask);
bool kbase_csf_firmware_global_reinit_complete(struct kbase_device *kbdev);
bool kbase_csf_firmware_is_mcu_in_sleep(struct kbase_device *kbdev);
bool kbase_csf_firmware_mcu_halt_req_complete(struct kbase_device *kbdev);
void kbase_csf_firmware_set_glb_state_active(struct kbase_device *kbdev);
void kbase_csf_firmware_trigger_mcu_halt(struct kbase_device *kbdev);
void kbase_csf_firmware_trigger_mcu_sleep(struct kbase_device *kbdev);
void kbase_csf_firmware_trigger_reload(struct kbase_device *kbdev);
void kbase_csf_firmware_update_core_attr(struct kbase_device *kbdev, bool update_core_pwroff_timer, bool update_core_mask, u64 core_mask);
bool kbase_csf_global_request_complete(struct kbase_device *kbdev, u32 const req_mask);
static inline u64 kbase_csf_ktrace_gpu_cycle_cnt(struct kbase_device *kbdev) { (void)kbdev; return 0; }
void kbase_csf_scheduler_enqueue_power_off_work(struct kbase_device *kbdev);
void kbase_csf_scheduler_invoke_tick(struct kbase_device *kbdev);
void kbase_csf_scheduler_reval_idleness_post_sleep(struct kbase_device *kbdev);
void kbase_csf_stop_firmware_and_wait(struct kbase_device *kbdev);
#ifndef kbase_csf_wait_event_timeout
#define kbase_csf_wait_event_timeout(kbdev, wq, cond, timeout) ({ (void)(kbdev); (void)(wq); (void)(timeout); (cond) ? 1L : 1L; })
#endif
static inline void kbase_hwcnt_backend_csf_on_after_mcu_off(void *iface) { (void)iface; }
static inline void kbase_hwcnt_backend_csf_on_after_mcu_off_reset(void *iface) { (void)iface; }
static inline void kbase_hwcnt_backend_csf_on_after_mcu_on(void *iface) { (void)iface; }
static inline void kbase_hwcnt_backend_csf_protm_exited(void *iface) { (void)iface; }
void kbase_synchronize_irqs(struct kbase_device *kbdev);
static inline void kbase_ipa_control_protm_exited(struct kbase_device *kbdev) { (void)kbdev; }


#ifndef ERR_PTR
static inline void *ERR_PTR(long error) { return (void *)(intptr_t)error; }
static inline long PTR_ERR(const void *ptr) { return (long)(intptr_t)ptr; }
static inline bool IS_ERR(const void *ptr) { return (uintptr_t)ptr >= (uintptr_t)-4095L; }
static inline int PTR_ERR_OR_ZERO(const void *ptr) { return IS_ERR(ptr) ? (int)PTR_ERR(ptr) : 0; }
#endif
static inline struct workqueue_struct *alloc_ordered_workqueue(const char *fmt, unsigned int flags, ...)
{
	(void)fmt; (void)flags;
	return alloc_workqueue("ordered", 0, 1);
}


static inline int dev_pm_genpd_set_performance_state(struct device *dev, unsigned int state) { (void)dev; (void)state; return 0; }
static inline void kbase_devfreq_set_core_mask(struct kbase_device *kbdev, u64 core_mask)
{
	if (kbdev)
		kbdev->current_core_mask = core_mask;
}

static inline void kbase_pm_get_dvfs_metrics(struct kbase_device *kbdev,
					     struct kbasep_pm_metrics *last,
					     struct kbasep_pm_metrics *diff)
{
	(void)kbdev; (void)last;
	if (diff)
		memset(diff, 0, sizeof(*diff));
}

#ifndef lockdep_assert_held_read
#define lockdep_assert_held_read(l) do { (void)(l); } while (0)
#endif
#ifndef might_lock_read
#define might_lock_read(l) do { (void)(l); } while (0)
#endif
void kbase_csf_pending_gpuq_kick_queues_init(struct kbase_device *kbdev);
void kbase_csf_pending_gpuq_kick_queues_term(struct kbase_device *kbdev);
int kbase_csf_doorbell_mapping_init(struct kbase_device *kbdev);
void kbase_csf_doorbell_mapping_term(struct kbase_device *kbdev);
int kbase_csf_setup_dummy_user_reg_page(struct kbase_device *kbdev);
void kbase_csf_free_dummy_user_reg_page(struct kbase_device *kbdev);
#include <hwcnt/mali_kbase_hwcnt_context.h>
#ifndef EXPORT_SYMBOL
#define EXPORT_SYMBOL(x)
#endif
static inline void kbase_hwcnt_backend_csf_set_hw_availability(void *iface, u64 shader_avail, u64 l2_avail, u64 tiler_avail)
{
	(void)iface; (void)shader_avail; (void)l2_avail; (void)tiler_avail;
}
static inline void kbase_hwcnt_backend_csf_on_before_mcu_cold_boot(void *iface) { (void)iface; }


#ifndef INIT_DEFERRABLE_WORK
#define INIT_DEFERRABLE_WORK(dw, fn) INIT_WORK(&(dw)->work, (fn))
#endif
#ifndef struct_size
#define struct_size(p, member, count) (sizeof(*(p)) + (size_t)(count) * sizeof((p)->member[0]))
#endif
#ifndef lockdep_assert_held_write
#define lockdep_assert_held_write(l) do { (void)(l); } while (0)
#endif
static inline bool schedule_delayed_work(struct delayed_work *dwork, unsigned long delay)
{
	(void)dwork; (void)delay;
	return true;
}
bool mod_delayed_work(struct workqueue_struct *wq, struct delayed_work *dwork, unsigned long delay);
bool cancel_delayed_work(struct delayed_work *dwork);
bool cancel_delayed_work_sync(struct delayed_work *dwork);
bool flush_delayed_work(struct delayed_work *dwork);
void kbase_ko_async_quiesce_range(const void *base, size_t len);
void kbase_ko_async_shutdown(void);
void kbase_ko_vmcu_set_ack_suppress(bool suppress);
static inline int kstrtoint(const char *s, unsigned int base, int *res)
{
	char *end = NULL;
	long v;
	if (!s || !res) return -EINVAL;
	v = strtol(s, &end, (int)base);
	if (end == s) return -EINVAL;
	*res = (int)v;
	return 0;
}
void kbase_csf_scheduler_enable_tick_timer(struct kbase_device *kbdev);
void kbase_flush_mmu_wqs(struct kbase_device *kbdev);
static inline void kbase_hwcnt_backend_csf_on_before_reset(void *iface) { (void)iface; }
void kbase_csf_scheduler_complete_protm_event(struct kbase_device *kbdev);
int kbase_pm_force_mcu_wakeup_after_sleep(struct kbase_device *kbdev);
int kbase_mcu_shared_interface_region_tracker_init(struct kbase_device *kbdev);
void kbase_mcu_shared_interface_region_tracker_term(struct kbase_device *kbdev);
void kbase_csf_add_group_fatal_error(struct kbase_queue_group *const group, struct base_gpu_queue_group_error const *const err_payload);


#ifndef KBASE_KTRACE_ADD_CSF_GRP
#define KBASE_KTRACE_ADD_CSF_GRP(kbdev, code, group, info_val) do { (void)(kbdev); (void)(group); (void)(info_val); } while (0)
#endif
#ifndef KBASE_KTRACE_ADD_CSF_GRP_Q
#define KBASE_KTRACE_ADD_CSF_GRP_Q(kbdev, code, group, queue, info_val) do { (void)(kbdev); (void)(group); (void)(queue); (void)(info_val); } while (0)
#endif
#ifndef dmb
#define dmb(opt) __sync_synchronize()
#endif
#ifndef system_long_wq
#define system_long_wq system_wq
#endif
#ifndef static_branch_unlikely
#define static_branch_unlikely(x) (0)
#define static_branch_likely(x) (1)
#endif
#ifndef DEFINE_STATIC_KEY_FALSE
#define DEFINE_STATIC_KEY_FALSE(name) int name = 0
#define DECLARE_STATIC_KEY_FALSE(name) extern int name
#endif
enum kbase_csf_event_callback_action kbase_csf_scheduler_check_group_sync_update_cb(void *param);

u32 kbase_csf_report_cs_fatal_info(struct kbase_queue *const queue, u32 cs_fatal, bool fatal);
u8 kbase_csf_priority_check(struct kbase_device *kbdev, u8 req_priority);

#ifndef U16_MAX
#define U16_MAX ((u16)~0U)
#endif
#ifndef NOTIFY_OK
#define NOTIFY_OK 0x0001
#endif
#ifndef NOTIFY_BAD
#define NOTIFY_BAD 0x8002
#endif
#ifndef KBASE_HWCNT_GPU_VIRTUALIZER_DUMP_THRESHOLD_NS
#define KBASE_HWCNT_GPU_VIRTUALIZER_DUMP_THRESHOLD_NS (1000000ULL)
#endif
#ifndef KBASE_HWCNT_BACKEND_CSF_RING_BUFFER_COUNT
#define KBASE_HWCNT_BACKEND_CSF_RING_BUFFER_COUNT 4
#endif
#ifndef param_get_uint
struct kernel_param;
static inline int param_get_uint(char *buffer, const struct kernel_param *kp) { (void)buffer; (void)kp; return 0; }
#endif
#ifndef kbase_ktrace_hook_wrapper
static inline void kbase_ktrace_hook_wrapper(void *param) { (void)param; }
#endif

enum kbase_file_state {
	KBASE_FILE_NEED_VSN,
	KBASE_FILE_VSN_IN_PROGRESS,
	KBASE_FILE_NEED_CTX,
	KBASE_FILE_CTX_IN_PROGRESS,
	KBASE_FILE_COMPLETE
};

struct kbase_file {
	struct kbase_device *kbdev;
	struct file *filp;
	struct kbase_context *kctx;
	unsigned long api_version;
	atomic_t setup_state;
};

int kbase_gpu_device_create(struct kbase_device *kbdev);
void kbase_gpu_device_destroy(struct kbase_device *kbdev);
int power_control_init(struct kbase_device *kbdev);
void power_control_term(struct kbase_device *kbdev);
int kbase_backend_time_init(struct kbase_device *kbdev);
int kbase_device_misc_init(struct kbase_device *kbdev);
void kbase_device_misc_term(struct kbase_device *kbdev);
int kbase_device_pcm_dev_init(struct kbase_device *kbdev);
void kbase_device_pcm_dev_term(struct kbase_device *kbdev);
int kbase_ctx_sched_init(struct kbase_device *kbdev);
void kbase_ctx_sched_term(struct kbase_device *kbdev);
int kbase_mem_init(struct kbase_device *kbdev);
void kbase_mem_term(struct kbase_device *kbdev);
int kbase_csf_protected_memory_init(struct kbase_device *kbdev);
void kbase_csf_protected_memory_term(struct kbase_device *kbdev);
int kbase_device_coherency_init(struct kbase_device *kbdev);


int kbase_protected_mode_init(struct kbase_device *kbdev);
void kbase_protected_mode_term(struct kbase_device *kbdev);
int kbase_device_debugfs_init(struct kbase_device *kbdev);
void kbase_device_debugfs_term(struct kbase_device *kbdev);
int kbase_csf_fence_timer_debugfs_init(struct kbase_device *kbdev);
void kbase_csf_fence_timer_debugfs_term(struct kbase_device *kbdev);
int kbase_sysfs_init(struct kbase_device *kbdev);
void kbase_sysfs_term(struct kbase_device *kbdev);
int kbase_gpuprops_populate_user_buffer(struct kbase_device *kbdev);
void kbase_gpuprops_free_user_buffer(struct kbase_device *kbdev);



#ifndef KCTX_INFINITE_CACHE
#define KCTX_INFINITE_CACHE (1U << 6)
#endif
#ifndef EPOLLERR
#define EPOLLERR POLLERR
#define EPOLLIN POLLIN
#define EPOLLRDNORM POLLRDNORM
#endif
#ifndef MODULE_INFO
#define MODULE_INFO(tag, info)
#endif


/* Pointer-returning declarations to prevent 64-bit pointer truncation on x86-64. */
const struct list_head *kbase_device_get_list(void);
void kbase_device_put_list(const struct list_head *dev_list);
struct kbase_device *kbase_device_alloc(void);
int kbase_device_init(struct kbase_device *kbdev);
void kbase_device_term(struct kbase_device *kbdev);
void kbase_device_free(struct kbase_device *kbdev);
struct kbase_context *kbase_create_context(struct kbase_device *kbdev, bool is_compat,
					   base_context_create_flags flags, unsigned long api_version,
					   struct file *filp);
void kbase_destroy_context(struct kbase_context *kctx);
struct device *get_device(struct device *dev);
void put_device(struct device *dev);
struct platform_device *to_platform_device(struct device *dev);
struct resource *platform_get_resource(struct platform_device *pdev, unsigned int type, unsigned int num);
void *mali_ioremap(u64 offset, size_t size);
char *kstrdup(const char *s, gfp_t gfp);
void mali_iounmap(void *addr);
void *irq_get_irq_data(unsigned int irq);
struct file *shmem_file_setup(const char *name, loff_t size, unsigned long flags);
struct task_struct *kthread_run(int (*threadfn)(void *data), void *data, const char *namefmt, ...);
int kthread_stop(struct task_struct *k);
struct kbase_queue_group *kbase_csf_scheduler_get_group_on_slot(struct kbase_device *kbdev, u32 slot_id);
struct protected_memory_allocation **kbase_csf_protected_memory_alloc(
	struct kbase_device *kbdev, struct tagged_addr *phys, size_t num_pages, bool is_small_page);
void kbase_csf_protected_memory_free(struct kbase_device *kbdev,
				     struct protected_memory_allocation **pma,
				     size_t num_pages, bool is_small_page);
int kbase_csf_scheduler_early_init(struct kbase_device *kbdev);


/* Explicit prototypes and macro shims for strict C17/C23 (GCC 14+) compliance. */
struct platform_driver;
struct kbase_sub_alloc;
struct kbase_csf_fw_io;
struct kbase_hwcnt_backend_csf_if;
struct kbase_hwcnt_watchdog_interface;
struct kbase_kinstr_prfcnt_context;
struct kbase_hwcnt_virtualizer;
struct kbase_hwcnt_context;
struct kbase_csf_scheduler_context;
struct kbase_ioctl_cs_queue_register;
struct kbase_ioctl_cs_queue_register_ex;
struct kbase_ioctl_cs_queue_terminate;
union kbase_ioctl_cs_queue_bind;
struct kbase_ioctl_cs_queue_kick;
struct kbase_ioctl_queue_group_clear_faults;
union kbase_ioctl_cs_queue_group_create;
struct kbase_ioctl_cs_queue_group_terminate;
union kbase_ioctl_cs_get_glb_iface;
struct kbase_ioctl_cs_cpu_queue_dump;
union kbase_ioctl_cs_tiler_heap_init;
struct kbase_ioctl_cs_tiler_heap_term;
struct kbase_ioctl_kinstr_prfcnt_enum_info;
union kbase_ioctl_kinstr_prfcnt_setup;
struct kbase_mem_pool;
struct kbase_va_region;
struct kbase_mem_phy_alloc;
struct kbase_queue;
struct kbase_queue_group;
struct kbase_context;
struct kbase_device;
struct kbase_ipa_control;

#ifndef DEFINE_STATIC_KEY_TRUE
#define DEFINE_STATIC_KEY_TRUE(name) struct static_key_false name = { 1 }
#endif
#ifndef module_init
#define module_init(fn) static int __attribute__((unused)) (*_kbase_module_init_##fn)(void) = (fn)
#endif
#ifndef module_exit
#define module_exit(fn) static void __attribute__((unused)) (*_kbase_module_exit_##fn)(void) = (fn)
#endif

u64 kbase_backend_get_cycle_cnt(struct kbase_device *kbdev);
int kstrtou32(const char *s, unsigned int base, u32 *res);
int kstrtouint(const char *s, unsigned int base, unsigned int *res);
int kstrtoull(const char *s, unsigned int base, unsigned long long *res);
int platform_driver_register(struct platform_driver *drv);
void platform_driver_unregister(struct platform_driver *drv);
int platform_get_irq_byname(struct platform_device *pdev, const char *name);
int platform_get_irq_byname_optional(struct platform_device *pdev, const char *name);

static inline u32 be32_to_cpup(const __be32 *p)
{
	const u8 *b = (const u8 *)p;
	return ((u32)b[0] << 24) | ((u32)b[1] << 16) | ((u32)b[2] << 8) | (u32)b[3];
}
static inline bool of_dma_is_coherent(struct device_node *np) { (void)np; return true; }
static inline void kbase_ipa_control_handle_gpu_sleep_enter(struct kbase_device *kbdev) { (void)kbdev; }
static inline void kbase_ipa_control_handle_gpu_sleep_exit(struct kbase_device *kbdev) { (void)kbdev; }

u64 DMA_BIT_MASK(int n);
void KBASE_KTRACE_RBUF_DUMP(struct kbase_device *kbdev);
void KBASE_TLSTREAM_TL_KBASE_DEVICE_CSG_IDLE(struct kbase_device *kbdev, u32 id, u32 csg_nr);
void KBASE_TLSTREAM_TL_KBASE_DEVICE_DEPROGRAM_CSG(struct kbase_device *kbdev, u32 id, u32 slot);
void KBASE_TLSTREAM_TL_KBASE_DEVICE_HALTING_CSG(struct kbase_device *kbdev, u32 id, u32 slot, u32 suspend);
void KBASE_TLSTREAM_TL_KBASE_DEVICE_PROGRAM_CSG(struct kbase_device *kbdev, u32 id, u32 ctx_id, u32 grp_handle, u32 slot, u32 resume);
void KBASE_TLSTREAM_TL_KBASE_DEVICE_PROTM_ENTER_CSG(struct kbase_device *kbdev, u32 id, u32 csg_nr);
void KBASE_TLSTREAM_TL_KBASE_DEVICE_SUSPEND_CSG(struct kbase_device *kbdev, u32 id, u32 csg_nr);
void KBASE_TLSTREAM_TL_KBASE_GPUCMDQUEUE_KICK(struct kbase_device *kbdev, u32 ctx_id, u64 gpu_addr);
bool __clk_is_enabled(struct clk *clk);
void bitmap_complement(unsigned long *dst, const unsigned long *src, unsigned int nbits);
void bitmap_fill(unsigned long *dst, unsigned int nbits);
void bitmap_or(unsigned long *dst, const unsigned long *src1, const unsigned long *src2, unsigned int nbits);
void clk_put(struct clk *clk);
const char *dev_name(const struct device *dev);
int dma_set_max_seg_size(struct device *dev, unsigned int size);
void down(struct semaphore *sem);
int fls(unsigned int x);
unsigned int iminor(const struct inode *inode);
u32 irqd_get_trigger_type(void *d);
unsigned int jiffies_to_msecs(const unsigned long j);
int kbase_alloc_phy_pages(struct kbase_va_region *reg, size_t vsize, size_t size);
int kbase_alloc_phy_pages_helper(struct kbase_mem_phy_alloc *alloc, size_t nr_pages_requested);
struct tagged_addr *kbase_alloc_phy_pages_helper_locked(struct kbase_mem_phy_alloc *alloc, struct kbase_mem_pool *pool, size_t nr_pages_requested, struct kbase_sub_alloc **prealloc_sa);
void kbase_arbiter_pm_early_term(struct kbase_device *kbdev);
void kbase_backend_update_gpu_timestamp_offset(struct kbase_device *kbdev);
void kbase_backend_invalidate_gpu_timestamp_offset(struct kbase_device *kbdev);
bool kbase_check_alloc_flags(unsigned long flags);
int kbase_check_alloc_sizes(struct kbase_context *kctx, unsigned long flags, u64 va_pages, u64 commit_pages, u64 large_extension);
bool kbase_check_import_flags(unsigned long flags);
void kbase_context_debugfs_term(struct kbase_context *const kctx);
unsigned long kbase_context_get_unmapped_area(struct kbase_context *kctx, unsigned long addr, unsigned long len, unsigned long pgoff, unsigned long flags);
void kbase_csf_active_queue_groups_reset(struct kbase_device *kbdev, struct kbase_context *kctx);
int kbase_csf_cs_get_pending_oom(struct kbase_device *kbdev, struct kbase_queue *queue, int const slot_id);
int kbase_csf_cs_prepare_pending_oom_tiler_heap_chunk(struct kbase_queue *queue);
int kbase_csf_debugfs_init(struct kbase_device *kbdev);
void kbase_csf_enter_protected_mode(struct kbase_device *kbdev);
void kbase_csf_firmware_cs_input(const struct kbase_csf_cmd_stream_info *const info, u32 offset, u32 value);
u32 kbase_csf_firmware_cs_input_read(const struct kbase_csf_cmd_stream_info *const info, u32 offset);
void kbase_csf_firmware_cs_input_mask(const struct kbase_csf_cmd_stream_info *const info, u32 offset, u32 value, u32 mask);
u32 kbase_csf_firmware_cs_output(const struct kbase_csf_cmd_stream_info *const info, u32 offset);
void kbase_csf_firmware_csg_input(const struct kbase_csf_cmd_stream_group_info *const info, u32 offset, u32 value);
u32 kbase_csf_firmware_csg_input_read(const struct kbase_csf_cmd_stream_group_info *const info, u32 offset);
void kbase_csf_firmware_csg_input_mask(const struct kbase_csf_cmd_stream_group_info *const info, u32 offset, u32 value, u32 mask);
u32 kbase_csf_firmware_csg_output(const struct kbase_csf_cmd_stream_group_info *const info, u32 offset);
void kbase_csf_firmware_global_input(const struct kbase_csf_global_iface *const iface, u32 offset, u32 value);
void kbase_csf_firmware_global_input_mask(const struct kbase_csf_global_iface *const iface, u32 offset, u32 value, u32 mask);
u32 kbase_csf_firmware_global_input_read(const struct kbase_csf_global_iface *const iface, u32 offset);
u32 kbase_csf_firmware_global_output(const struct kbase_csf_global_iface *const iface, u32 offset);
int kbase_csf_firmware_early_init(struct kbase_device *kbdev);
void kbase_csf_firmware_early_term(struct kbase_device *kbdev);
void kbase_csf_firmware_glb_idle_timer_update(struct kbase_device *kbdev);
int kbase_csf_firmware_late_init(struct kbase_device *kbdev);
int kbase_csf_firmware_load_init(struct kbase_device *kbdev);
void kbase_csf_firmware_ping(struct kbase_device *const kbdev);
int kbase_csf_firmware_ping_wait(struct kbase_device *const kbdev, unsigned int wait_timeout_ms);
void kbase_csf_firmware_reload_completed(struct kbase_device *kbdev);
int kbase_csf_firmware_soi_disable_on_scheduler_suspend(struct kbase_device *kbdev);
void kbase_csf_firmware_soi_update(struct kbase_device *kbdev);
void kbase_csf_firmware_unload_term(struct kbase_device *kbdev);
int kbase_csf_free_oom_tiler_heap_chunk(struct kbase_queue *queue);
void kbase_csf_fw_io_mock_fw_global_write(struct kbase_csf_fw_io *fw_io, u32 offset, u32 value);
void kbase_csf_handle_csg_sync_update(struct kbase_device *const kbdev, struct kbase_csf_cmd_stream_group_info *ginfo, struct kbase_queue_group *group, u32 req, u32 ack);
u8 kbase_csf_priority_queue_group_priority_to_relative(u8 priority);
u8 kbase_csf_priority_relative_to_queue_group_priority(u8 priority);
void kbase_csf_process_protm_event_request(struct kbase_queue_group *group);
void kbase_csf_process_queue_kick(struct kbase_queue *queue);
void kbase_csf_program_cs_oom_prepared_chunk(struct kbase_queue *queue, u32 slot_id, u32 cs_oom_req);
int kbase_csf_queue_bind(struct kbase_context *kctx, union kbase_ioctl_cs_queue_bind *bind);
int kbase_csf_queue_group_clear_faults(struct kbase_context *kctx, struct kbase_ioctl_queue_group_clear_faults *faults);
int kbase_csf_queue_group_create(struct kbase_context *const kctx, union kbase_ioctl_cs_queue_group_create *const create);
void kbase_csf_queue_group_terminate(struct kbase_context *kctx, u8 group_handle);
int kbase_csf_queue_kick(struct kbase_context *kctx, struct kbase_ioctl_cs_queue_kick *kick);
int kbase_csf_queue_register(struct kbase_context *kctx, struct kbase_ioctl_cs_queue_register *reg);
int kbase_csf_queue_register_ex(struct kbase_context *kctx, struct kbase_ioctl_cs_queue_register_ex *reg);
void kbase_csf_queue_terminate(struct kbase_context *kctx, struct kbase_ioctl_cs_queue_terminate *term);
void kbase_csf_read_firmware_memory(struct kbase_device *kbdev, u32 gpu_addr, u32 *value);
void kbase_csf_report_cs_fault_info(struct kbase_queue *const queue, u32 slot_id, bool atomic_ctx);
void kbase_csf_ring_cs_kernel_doorbell(struct kbase_device *kbdev, int csi_index, int csg_nr, bool ring_csg_doorbell);
void kbase_csf_ring_cs_user_doorbell(struct kbase_device *kbdev, struct kbase_queue *queue);
bool kbase_csf_scheduler_all_csgs_idle(struct kbase_device *kbdev);
void kbase_csf_scheduler_append_protm_flag(struct kbase_device *kbdev, u8 flag);
int kbase_csf_scheduler_context_init(struct kbase_context *kctx);
void kbase_csf_scheduler_context_term(struct kbase_context *kctx);
void kbase_csf_scheduler_early_term(struct kbase_device *kbdev);
void kbase_csf_scheduler_enqueue_protm_event_work(struct kbase_queue_group *group);
void kbase_csf_scheduler_enqueue_sync_update_work(struct kbase_context *kctx);
void kbase_csf_scheduler_evict_ctx_slots(struct kbase_device *kbdev, struct kbase_context *kctx, struct list_head *evicted_groups);
void kbase_csf_scheduler_group_deschedule(struct kbase_queue_group *group);
bool kbase_csf_scheduler_group_events_enabled(struct kbase_device *kbdev, struct kbase_queue_group *group);
int kbase_csf_scheduler_group_get_slot_locked(struct kbase_queue_group *group);
void kbase_csf_scheduler_group_protm_enter(struct kbase_queue_group *group);
void kbase_csf_scheduler_invoke_tock(struct kbase_device *kbdev);
void kbase_csf_scheduler_kick(struct kbase_device *kbdev);
void kbase_csf_scheduler_process_gpu_idle_event(struct kbase_device *kbdev);
bool kbase_csf_scheduler_protected_mode_in_use(struct kbase_device *kbdev);
int kbase_csf_scheduler_queue_start(struct kbase_queue *queue);
int kbase_csf_scheduler_queue_stop(struct kbase_queue *queue);
bool kbase_csf_scheduler_timer_is_enabled(struct kbase_device *kbdev);
void kbase_csf_scheduler_wait_for_kthread_pending_work(struct kbase_device *kbdev, atomic_t *pending);
void kbase_csf_term_descheduled_queue_group(struct kbase_queue_group *group);
void kbase_csf_update_firmware_memory_exe(struct kbase_device *kbdev, u32 gpu_addr, u32 value);
int kbase_csf_wait_protected_mode_enter(struct kbase_device *kbdev);
bool kbase_ctx_sched_inc_refcount_if_as_valid(struct kbase_context *kctx);
void kbase_ctx_sched_remove_ctx(struct kbase_context *kctx);
void kbase_ctx_sched_restore_all_as(struct kbase_device *kbdev);
int kbase_ctx_sched_retain_ctx(struct kbase_context *kctx);
int kbase_device_backend_init(struct kbase_device *kbdev);
void kbase_device_backend_term(struct kbase_device *kbdev);
int kbase_device_firmware_init_once(struct kbase_device *kbdev);
int kbase_device_populate_max_freq(struct kbase_device *kbdev);
void kbase_device_set_timeout(struct kbase_device *kbdev, enum kbase_timeout_selector selector, u64 timeout_cycles, u32 cycle_multiplier);
int kbase_event_pending(struct kbase_context *kctx);
int kbase_gpu_mmap(struct kbase_context *kctx, struct kbase_va_region *reg, u64 addr, size_t nr_pages, size_t align, enum kbase_caller_mmu_sync_info mmu_sync_info);
int kbase_gpuprops_get_curr_config_props(struct kbase_device *kbdev, struct curr_config_props *const curr_config);
int kbase_gpuprops_init(struct kbase_device *kbdev);
void kbase_gpuprops_parse_gpu_id(struct kbase_gpu_id_props *props, u64 gpu_id);
void kbase_gpuprops_term(struct kbase_device *kbdev);
int kbase_gpuprops_update_l2_features(struct kbase_device *kbdev);
bool kbase_has_exec_va_zone(struct kbase_context *kctx);
int kbase_hwcnt_backend_csf_create(void *if_fw, u32 ring_buf_cnt, void *watchdog, void *out);
void kbase_hwcnt_backend_csf_destroy(void *iface);
int kbase_hwcnt_backend_csf_if_fw_create(struct kbase_device *kbdev, void *out);
void kbase_hwcnt_backend_csf_if_fw_destroy(void *if_fw);
int kbase_hwcnt_backend_csf_metadata_init(void *iface);
void kbase_hwcnt_backend_csf_metadata_term(void *iface);
void kbase_hwcnt_backend_csf_on_prfcnt_disable(void *info);
void kbase_hwcnt_backend_csf_on_prfcnt_enable(void *info);
void kbase_hwcnt_backend_csf_on_prfcnt_overflow(void *info);
void kbase_hwcnt_backend_csf_on_prfcnt_sample(void *info);
void kbase_hwcnt_backend_csf_on_prfcnt_threshold(void *info);
void kbase_hwcnt_backend_csf_protm_entered(void *info);
void kbase_hwcnt_backend_csf_ring_buf_term(void *iface);
int kbase_hwcnt_context_init(void *iface, struct kbase_hwcnt_context **out);
void kbase_hwcnt_context_term(void *hctx);
int kbase_hwcnt_virtualizer_init(void *hctx, u64 threshold_ns, void **out);
void kbase_hwcnt_virtualizer_term(void *hvirt);
int kbase_hwcnt_watchdog_if_timer_create(void *out);
void kbase_hwcnt_watchdog_if_timer_destroy(void *w);
void kbase_increment_device_id(void);
int kbase_ipa_control_init(struct kbase_device *kbdev);
void kbase_ipa_control_protm_entered(struct kbase_device *kbdev);
void kbase_ipa_control_term(struct kbase_device *kbdev);
void kbase_ipa_protection_mode_switch_event(struct kbase_device *kbdev);
void kbase_jit_backing_lost(struct kbase_va_region *reg);
int kbase_kinstr_prfcnt_enum_info(void *ctx, void *enum_info);
int kbase_kinstr_prfcnt_init(void *hvirt, struct kbase_kinstr_prfcnt_context **out);
int kbase_kinstr_prfcnt_setup(void *ctx, void *setup);
void kbase_kinstr_prfcnt_term(void *ctx);
int kbase_ktrace_init(struct kbase_device *kbdev);
void kbase_ktrace_term(struct kbase_device *kbdev);
int kbase_mem_copy_to_pinned_user_pages(struct page **dest_pages, void *src_page, size_t *to_copy, unsigned int nr_pages, unsigned int *target_page_nr, size_t offset);
void kbase_mem_evictable_mark_reclaim(struct kbase_mem_phy_alloc *alloc);
int kbase_mem_free(struct kbase_context *kctx, u64 gpu_addr);
void kbase_mem_halt(struct kbase_device *kbdev);
void kbase_mem_migrate_init(struct kbase_device *kbdev);
void kbase_mem_migrate_term(struct kbase_device *kbdev);
int kbase_mem_umm_map(struct kbase_context *kctx, struct kbase_va_region *reg);
void kbase_mem_umm_unmap(struct kbase_context *kctx, struct kbase_va_region *reg, struct kbase_mem_phy_alloc *alloc);
void kbase_os_mem_map_lock(struct kbase_context *kctx);
void kbase_os_mem_map_unlock(struct kbase_context *kctx);
int kbase_param_set_uint_minmax(const char *val, const void *kp, unsigned int min, unsigned int max);
void kbase_pm_cancel_pending_runtime_suspend(struct kbase_device *kbdev);
int kbase_pm_handle_runtime_suspend(struct kbase_device *kbdev);
void kbase_release_device(struct kbase_device *kbdev);
int kbase_sync_imported_umm(struct kbase_context *kctx, struct kbase_va_region *reg, enum kbase_sync_type sync_fn);
int kbase_sync_now(struct kbase_context *kctx, struct basep_syncset *sset);
void kbase_sync_single(struct kbase_context *kctx, struct tagged_addr t_cpu_pa, struct tagged_addr t_gpu_pa, off_t offset, size_t size, enum kbase_sync_type sync_fn);
void kbase_sync_single_for_cpu(struct kbase_device *kbdev, dma_addr_t handle, size_t size, enum dma_data_direction dir);
int kbase_timeline_init(struct kbase_timeline **timeline, void *flags);
int kbase_timeline_io_acquire(struct kbase_device *kbdev, u32 flags);
void kbase_timeline_io_debugfs_init(struct kbase_device *kbdev);
void kbase_timeline_streams_flush(void *timeline);
void kbase_timeline_term(struct kbase_timeline *timeline);
int kbase_update_region_flags(struct kbase_context *kctx, struct kbase_va_region *reg, unsigned long flags);
void kbase_user_buf_empty_init(struct kbase_va_region *reg);
int kbase_user_buf_from_dma_mapped_to_gpu_mapped(struct kbase_context *kctx, struct kbase_va_region *reg);
void kbase_user_buf_from_dma_mapped_to_pinned(struct kbase_context *kctx, struct kbase_va_region *reg);
int kbase_user_buf_from_empty_to_gpu_mapped(struct kbase_context *kctx, struct kbase_va_region *reg);
void kbase_user_buf_from_gpu_mapped_to_pinned(struct kbase_context *kctx, struct kbase_va_region *reg);
int kbase_user_buf_from_pinned_to_gpu_mapped(struct kbase_context *kctx, struct kbase_va_region *reg);
void kbase_user_buf_unpin_pages(struct kbase_mem_phy_alloc *alloc);
bool kbasep_adjust_prioritized_process(struct kbase_device *kbdev, bool add, uint32_t tgid);
int kbasep_find_enclosing_cpu_mapping_offset(struct kbase_context *kctx, unsigned long uaddr, size_t size, u64 *offset);
int kbasep_find_enclosing_gpu_mapping_start_and_offset(struct kbase_context *kctx, u64 gpu_addr, size_t size, u64 *start, u64 *offset);
int kbasep_mem_profile_debugfs_insert(struct kbase_context *kctx, char *data, size_t size);
s64 ktime_ms_delta(const ktime_t later, const ktime_t earlier);
void mali_kbase_print_cs_experimental(void);
void poll_wait(struct file *filp, wait_queue_head_t *wait_address, poll_table *p);
bool queue_delayed_work(struct workqueue_struct *wq, struct delayed_work *dwork, unsigned long delay);
int register_oom_notifier(struct notifier_block *nb);
void reinit_completion(struct completion *x);
void release_mem_region(u64 start, u64 n);
void *request_mem_region(u64 start, u64 n, const char *name);
u64 resource_size(const struct resource *res);
void sema_init(struct semaphore *sem, int val);
int sysfs_create_group(void *kobj, const struct attribute_group *grp);
void sysfs_remove_group(void *kobj, const struct attribute_group *grp);
int unregister_oom_notifier(struct notifier_block *nb);
void up(struct semaphore *sem);
int wait_for_completion_interruptible(struct completion *x);

u32 kbase_csf_interface_version(u32 major, u32 minor, u32 patch);
bool kbase_csf_firmware_mcu_halted(struct kbase_device *kbdev);

#include <linux/seq_file.h>
#ifndef roundup
#define roundup(x, y) ((((x) + ((y) - 1)) / (y)) * (y))
#endif
#include "mali_kbase_csf_firmware.h"
int kbase_csf_scheduler_killable_wait_mcu_active(struct kbase_device *kbdev);
int kbase_csf_firmware_req_core_dump(struct kbase_device *const kbdev);
static inline int list_is_last(const struct list_head *list, const struct list_head *head) { return list->next == head; }
#endif /* _MALI_KBASE_UKSHIM_H_ */

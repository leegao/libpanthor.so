/* SPDX-License-Identifier: MIT */
/*
 * Core Userspace Linux Kernel Shim (`ukshim`) base definitions for compiling
 * unmodified upstream `panthor-drm-next` and `io-pgtable-arm.c` on x86-64.
 */
#ifndef UKSHIM_BASE_H
#define UKSHIM_BASE_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "linux/types.h"
#include "linux/ukshim_phys_arena.h"
#include "panthor_host_abi.h"

/* Basic Linux integer types are provided by linux/types.h */

typedef uint64_t phys_addr_t;
typedef uint64_t dma_addr_t;
typedef uint64_t resource_size_t;
typedef unsigned int gfp_t;
typedef uint64_t ktime_t;
typedef unsigned int vm_fault_t;
typedef uint64_t pgprot_t;

/* Compiler & address-space annotations */
#ifndef __iomem
#define __iomem
#endif
#ifndef __user
#define __user
#endif
#ifndef __force
#define __force
#endif
#ifndef __rcu
#define __rcu
#endif
#ifndef __init
#define __init
#endif
#ifndef __exit
#define __exit
#endif
#ifndef __initconst
#define __initconst
#endif
#ifndef __maybe_unused
#define __maybe_unused __attribute__((unused))
#endif
#ifndef __always_inline
#define __always_inline inline __attribute__((always_inline))
#endif
#ifndef noinline
#define noinline __attribute__((noinline))
#endif
#ifndef __packed
#define __packed __attribute__((packed))
#endif
#ifndef __aligned
#define __aligned(x) __attribute__((aligned(x)))
#endif
#ifndef __printf
#define __printf(a, b) __attribute__((format(printf, a, b)))
#endif
#ifndef fallthrough
#define fallthrough __attribute__((fallthrough))
#endif
#ifndef likely
#define likely(x)   __builtin_expect(!!(x), 1)
#endif
#ifndef unlikely
#define unlikely(x) __builtin_expect(!!(x), 0)
#endif
#ifndef unreachable
#define unreachable() __builtin_unreachable()
#endif

#define IS_ENABLED(opt) 0
#define EXPORT_SYMBOL(sym)
#define EXPORT_SYMBOL_GPL(sym)
#define MODULE_LICENSE(x)
#define MODULE_AUTHOR(x)
#define MODULE_DESCRIPTION(x)
#define MODULE_FIRMWARE(x)
#define MODULE_IMPORT_NS(x)
#define MODULE_PARM_DESC(x, y)
#define module_param_named(a, b, c, d)
#define THIS_MODULE NULL

/* Limits & sizes */
#ifndef U8_MAX
#define U8_MAX  ((u8)~0U)
#endif
#ifndef U16_MAX
#define U16_MAX ((u16)~0U)
#endif
#ifndef U32_MAX
#define U32_MAX ((u32)~0U)
#endif
#ifndef U64_MAX
#define U64_MAX ((u64)~0ULL)
#endif
#ifndef S32_MAX
#define S32_MAX ((s32)(U32_MAX >> 1))
#endif
#ifndef S64_MAX
#define S64_MAX ((s64)(U64_MAX >> 1))
#endif
#ifndef LONG_MAX
#define LONG_MAX ((long)(~0UL >> 1))
#endif

#define SZ_4K   0x00001000UL
#define SZ_8K   0x00002000UL
#define SZ_128K 0x00020000UL
#define SZ_8M   0x00800000UL
#define SZ_16K  0x00004000UL
#define SZ_64K  0x00010000UL
#define SZ_1M   0x00100000UL
#define SZ_2M   0x00200000UL
#define SZ_4M   0x00400000UL
#define SZ_16M  0x01000000UL
#define SZ_32M  0x02000000UL
#define SZ_512M 0x20000000UL
#define SZ_1G   0x40000000UL
#define SZ_4G   0x100000000ULL

#define PAGE_SHIFT UKSHIM_PAGE_SHIFT
#define PAGE_SIZE  UKSHIM_PAGE_SIZE
#define PAGE_MASK  UKSHIM_PAGE_MASK
#define BITS_PER_LONG 64

#define NSEC_PER_USEC 1000L
#define NSEC_PER_MSEC 1000000L
#define NSEC_PER_SEC  1000000000L
#define USEC_PER_MSEC 1000L
#define USEC_PER_SEC  1000000L
#define MSEC_PER_SEC  1000L

/* Common macros */
#define ARRAY_SIZE(arr) (sizeof(arr) / sizeof((arr)[0]))
#define container_of_const(ptr, type, member) container_of(ptr, type, member)
#define container_of(ptr, type, member) ({                      \
	void *__mptr = (void *)(ptr);                           \
	((type *)(__mptr - offsetof(type, member))); })

#define min(x, y) ({ typeof(x) _x = (x); typeof(y) _y = (y); _x < _y ? _x : _y; })
#define max(x, y) ({ typeof(x) _x = (x); typeof(y) _y = (y); _x > _y ? _x : _y; })
#define min_t(type, x, y) ({ type _x = (x); type _y = (y); _x < _y ? _x : _y; })
#define max_t(type, x, y) ({ type _x = (x); type _y = (y); _x > _y ? _x : _y; })
#define clamp(val, lo, hi) min((typeof(val))max(val, lo), hi)
#define swap(a, b) do { typeof(a) __tmp = (a); (a) = (b); (b) = __tmp; } while (0)

#define ALIGN(x, a)      (((x) + ((typeof(x))(a) - 1)) & ~((typeof(x))(a) - 1))
#define ALIGN_DOWN(x, a) ((x) & ~((typeof(x))(a) - 1))
#define IS_ALIGNED(x, a) (((x) & ((typeof(x))(a) - 1)) == 0)
#define PAGE_ALIGN(addr) ALIGN(addr, PAGE_SIZE)
#define DIV_ROUND_UP(n, d) (((n) + (d) - 1) / (d))
#define DIV_ROUND_UP_ULL(ll, d) DIV_ROUND_UP((unsigned long long)(ll), (d))

#define lower_32_bits(n) ((u32)((n) & 0xffffffffUL))
#define upper_32_bits(n) ((u32)(((n) >> 16) >> 16))

/* Bitops & bitfields */
#define BIT(nr)     (1UL << (nr))
#define BIT_ULL(nr) (1ULL << (nr))
#define BIT_U64(nr) BIT_ULL(nr)
#define GENMASK(h, l) \
	(((~0UL) - (1UL << (l)) + 1) & (~0UL >> (BITS_PER_LONG - 1 - (h))))
#define GENMASK_U64(h, l) GENMASK_ULL(h, l)
#define GENMASK_ULL(h, l) \
	(((~0ULL) - (1ULL << (l)) + 1) & (~0ULL >> (64 - 1 - (h))))

#define __bf_shf(x) (__builtin_ffsll(x) - 1)
#define FIELD_PREP(_mask, _val) \
	(((typeof(_mask))(_val) << __bf_shf(_mask)) & (_mask))
#define FIELD_GET(_mask, _reg) \
	((typeof(_mask))(((_reg) & (_mask)) >> __bf_shf(_mask)))

static inline unsigned long __ffs(unsigned long word)
{
	return (unsigned long)__builtin_ctzl(word);
}

static inline unsigned long __fls(unsigned long word)
{
	return (unsigned long)(63 - __builtin_clzl(word));
}

static inline int fls(unsigned int x)
{
	return x ? (32 - __builtin_clz(x)) : 0;
}

static inline int fls64(u64 x)
{
	return x ? (64 - __builtin_clzll(x)) : 0;
}

static inline unsigned int hweight32(unsigned int w)
{
	return (unsigned int)__builtin_popcount(w);
}

static inline unsigned int hweight64(u64 w)
{
	return (unsigned int)__builtin_popcountll(w);
}

static inline unsigned long hweight_long(unsigned long w)
{
	return (unsigned long)__builtin_popcountl(w);
}

static inline unsigned long ffz(unsigned long word)
{
	return __ffs(~word);
}

static inline int ilog2_u64(u64 n)
{
	return n ? (63 - __builtin_clzll(n)) : 0;
}
#define ilog2(n) (__builtin_constant_p(n) ? \
	((n) < 2 ? 0 : 63 - __builtin_clzll(n)) : ilog2_u64(n))

static inline int get_order(unsigned long size)
{
	if (size <= PAGE_SIZE)
		return 0;
	return ilog2_u64(size - 1) - PAGE_SHIFT + 1;
}

/* Error pointers */
#define MAX_ERRNO 4095
#define IS_ERR_VALUE(x) unlikely((unsigned long)(void *)(x) >= (unsigned long)-MAX_ERRNO)
static inline void *ERR_PTR(long error) { return (void *)error; }
static inline long PTR_ERR(const void *ptr) { return (long)ptr; }
static inline bool IS_ERR(const void *ptr) { return IS_ERR_VALUE((unsigned long)ptr); }
static inline bool IS_ERR_OR_NULL(const void *ptr) { return unlikely(!ptr) || IS_ERR(ptr); }
static inline void *ERR_CAST(const void *ptr) { return (void *)ptr; }

/* Warnings & BUGs */
#define BUILD_BUG_ON(cond) ((void)sizeof(char[1 - 2 * !!(cond)]))
#define WARN_ON(cond) ({ \
	int __ret_warn_on = !!(cond); \
	if (unlikely(__ret_warn_on)) \
		fprintf(stderr, "[ukshim WARN] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
	unlikely(__ret_warn_on); })
#define WARN_ON_ONCE(cond) WARN_ON(cond)
#define BUG_ON(cond) do { if (unlikely(cond)) { \
	fprintf(stderr, "[ukshim BUG] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
	abort(); } } while (0)
#define VM_BUG_ON(cond) BUG_ON(cond)

#define pr_err(fmt, ...)  fprintf(stderr, "[panthor ERR] " fmt "\n", ##__VA_ARGS__)
#define pr_warn(fmt, ...) fprintf(stderr, "[panthor WARN] " fmt "\n", ##__VA_ARGS__)
#define pr_info(fmt, ...) fprintf(stderr, "[panthor INFO] " fmt "\n", ##__VA_ARGS__)
#define pr_debug(fmt, ...) do { } while (0)

/* Memory barriers & READ_ONCE / WRITE_ONCE */
#define READ_ONCE(x)       __atomic_load_n(&(x), __ATOMIC_RELAXED)
#define WRITE_ONCE(x, val) __atomic_store_n(&(x), (val), __ATOMIC_RELAXED)
#define smp_mb()           __atomic_thread_fence(__ATOMIC_SEQ_CST)
#define smp_rmb()          __atomic_thread_fence(__ATOMIC_ACQUIRE)
#define smp_wmb()          __atomic_thread_fence(__ATOMIC_RELEASE)
#define mb()               smp_mb()
#define rmb()              smp_rmb()
#define wmb()              smp_wmb()
#define dma_wmb()          smp_wmb()
#define dma_rmb()          smp_rmb()

#define cmpxchg64_relaxed(ptr, old, new_val) ({ \
	typeof(*(ptr)) __old = (old); \
	__atomic_compare_exchange_n((ptr), &__old, (new_val), false, \
				    __ATOMIC_RELAXED, __ATOMIC_RELAXED); \
	__old; })

#define cmpxchg64_release(ptr, old, new_val) ({ \
	typeof(*(ptr)) __old = (old); \
	__atomic_compare_exchange_n((ptr), &__old, (new_val), false, \
				    __ATOMIC_RELEASE, __ATOMIC_RELAXED); \
	__old; })

/* Atomics & refcount */
typedef struct { volatile int counter; } atomic_t;
typedef struct { volatile s64 counter; } atomic64_t;
typedef struct { atomic_t refs; } refcount_t;

#define ATOMIC_INIT(i) { (i) }
#define ATOMIC64_INIT(i) { (i) }
static inline int atomic_read(const atomic_t *v) { return __atomic_load_n(&v->counter, __ATOMIC_RELAXED); }
static inline void atomic_set(atomic_t *v, int i) { __atomic_store_n(&v->counter, i, __ATOMIC_RELAXED); }
static inline int atomic_inc_return(atomic_t *v) { return __atomic_add_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
static inline int atomic_dec_return(atomic_t *v) { return __atomic_sub_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
static inline void atomic_inc(atomic_t *v) { (void)__atomic_add_fetch(&v->counter, 1, __ATOMIC_RELAXED); }
static inline void atomic_dec(atomic_t *v) { (void)__atomic_sub_fetch(&v->counter, 1, __ATOMIC_RELAXED); }
static inline int atomic_cmpxchg(atomic_t *v, int old, int new_val) {
	int expected = old;
	__atomic_compare_exchange_n(&v->counter, &expected, new_val, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
	return expected;
}
static inline s64 atomic64_read(const atomic64_t *v) { return __atomic_load_n(&v->counter, __ATOMIC_RELAXED); }
static inline void atomic64_set(atomic64_t *v, s64 i) { __atomic_store_n(&v->counter, i, __ATOMIC_RELAXED); }
static inline s64 atomic64_inc_return(atomic64_t *v) { return __atomic_add_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
static inline s64 atomic64_fetch_add(s64 i, atomic64_t *v) { return __atomic_fetch_add(&v->counter, i, __ATOMIC_SEQ_CST); }

static inline void refcount_set(refcount_t *r, unsigned int n) { atomic_set(&r->refs, (int)n); }
static inline unsigned int refcount_read(const refcount_t *r) { return (unsigned int)atomic_read(&r->refs); }
static inline void refcount_inc(refcount_t *r) { atomic_inc(&r->refs); }
static inline bool refcount_dec_and_test(refcount_t *r) { return atomic_dec_return(&r->refs) == 0; }
static inline bool refcount_dec_not_one(refcount_t *r)
{
	int v = atomic_read(&r->refs);
	while (v > 1) {
		if (__atomic_compare_exchange_n(&r->refs.counter, &v, v - 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
			return true;
	}
	return false;
}
static inline bool atomic_add_unless(atomic_t *v, int a, int u)
{
	int c = atomic_read(v);
	while (c != u) {
		if (__atomic_compare_exchange_n(&v->counter, &c, c + a, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
			return true;
	}
	return false;
}
static inline bool refcount_inc_not_zero(refcount_t *r) {
	int old = atomic_read(&r->refs);
	while (old > 0) {
		int prev = atomic_cmpxchg(&r->refs, old, old + 1);
		if (prev == old)
			return true;
		old = prev;
	}
	return false;
}

/* Doubly-linked intrusive list */
struct list_head {
	struct list_head *next, *prev;
};
#define LIST_HEAD_INIT(name) { &(name), &(name) }
#define LIST_HEAD(name) struct list_head name = LIST_HEAD_INIT(name)
static inline void INIT_LIST_HEAD(struct list_head *list) { list->next = list; list->prev = list; }
static inline bool list_empty(const struct list_head *head) { return head->next == head; }
static inline void __list_add(struct list_head *new_n, struct list_head *prev, struct list_head *next) {
	next->prev = new_n; new_n->next = next; new_n->prev = prev; prev->next = new_n;
}
static inline void list_add(struct list_head *new_n, struct list_head *head) { __list_add(new_n, head, head->next); }
static inline void list_add_tail(struct list_head *new_n, struct list_head *head) { __list_add(new_n, head->prev, head); }
static inline void list_del(struct list_head *entry) {
	entry->next->prev = entry->prev; entry->prev->next = entry->next;
	entry->next = entry->prev = NULL;
}
static inline void list_del_init(struct list_head *entry) {
	entry->next->prev = entry->prev; entry->prev->next = entry->next;
	INIT_LIST_HEAD(entry);
}
#define list_entry(ptr, type, member) container_of(ptr, type, member)
#define list_first_entry(ptr, type, member) list_entry((ptr)->next, type, member)
#define list_first_entry_or_null(ptr, type, member) \
	(!list_empty(ptr) ? list_first_entry(ptr, type, member) : NULL)
#define list_for_each_entry(pos, head, member) \
	for (pos = list_entry((head)->next, typeof(*pos), member); \
	     &pos->member != (head); \
	     pos = list_entry(pos->member.next, typeof(*pos), member))

/* Locks, wait queues, completions, workqueues */
typedef struct { pthread_mutex_t lock; } spinlock_t;
typedef struct { pthread_rwlock_t lock; } rwlock_t;
static inline void rwlock_init(rwlock_t *l) { pthread_rwlock_init(&l->lock, NULL); }
static inline void read_lock(rwlock_t *l) { pthread_rwlock_rdlock(&l->lock); }
static inline void read_unlock(rwlock_t *l) { pthread_rwlock_unlock(&l->lock); }
static inline void write_lock(rwlock_t *l) { pthread_rwlock_wrlock(&l->lock); }
static inline void write_unlock(rwlock_t *l) { pthread_rwlock_unlock(&l->lock); }
struct mutex { pthread_mutex_t lock; };

static inline void spin_lock_init(spinlock_t *l) { pthread_mutex_init(&l->lock, NULL); }
static inline void spin_lock(spinlock_t *l) { pthread_mutex_lock(&l->lock); }
static inline void spin_unlock(spinlock_t *l) { pthread_mutex_unlock(&l->lock); }
#define spin_lock_irqsave(l, flags) do { (void)(flags); spin_lock(l); } while (0)
#define spin_unlock_irqrestore(l, flags) do { (void)(flags); spin_unlock(l); } while (0)

static inline void mutex_init(struct mutex *m) { pthread_mutex_init(&m->lock, NULL); }
static inline void mutex_destroy(struct mutex *m) { pthread_mutex_destroy(&m->lock); }
static inline void mutex_lock(struct mutex *m) { pthread_mutex_lock(&m->lock); }
static inline void mutex_unlock(struct mutex *m) { pthread_mutex_unlock(&m->lock); }
static inline bool mutex_is_locked(struct mutex *m) { (void)m; return true; }
#define lockdep_assert_held(l) do { (void)(l); } while (0)
#define lockdep_assert_held_write(l) do { (void)(l); } while (0)

typedef struct wait_queue_head {
	pthread_mutex_t lock;
	pthread_cond_t cond;
} wait_queue_head_t;

static inline void init_waitqueue_head(wait_queue_head_t *wq)
{
	pthread_mutex_init(&wq->lock, NULL);
	pthread_cond_init(&wq->cond, NULL);
}

static inline void wake_up(wait_queue_head_t *wq)
{
	pthread_mutex_lock(&wq->lock);
	pthread_cond_signal(&wq->cond);
	pthread_mutex_unlock(&wq->lock);
}

static inline void wake_up_all(wait_queue_head_t *wq)
{
	pthread_mutex_lock(&wq->lock);
	pthread_cond_broadcast(&wq->cond);
	pthread_mutex_unlock(&wq->lock);
}

#define msecs_to_jiffies(m) ((unsigned long)(m))
#define jiffies_to_msecs(j) ((unsigned int)(j))

#define wait_event_timeout(wq, condition, timeout_ms) ({ \
	long __ret = (long)(timeout_ms); \
	if (!(condition)) { \
		struct timespec __ts; \
		clock_gettime(CLOCK_REALTIME, &__ts); \
		__ts.tv_sec += (timeout_ms) / 1000; \
		__ts.tv_nsec += ((timeout_ms) % 1000) * 1000000L; \
		if (__ts.tv_nsec >= 1000000000L) { __ts.tv_sec++; __ts.tv_nsec -= 1000000000L; } \
		pthread_mutex_lock(&(wq).lock); \
		while (!(condition)) { \
			if (pthread_cond_timedwait(&(wq).cond, &(wq).lock, &__ts) == ETIMEDOUT) { \
				__ret = (condition) ? 1 : 0; \
				break; \
			} \
		} \
		pthread_mutex_unlock(&(wq).lock); \
	} \
	__ret; })

struct completion {
	unsigned int done;
	wait_queue_head_t wait;
};

static inline void init_completion(struct completion *x)
{
	x->done = 0;
	init_waitqueue_head(&x->wait);
}

static inline void complete_all(struct completion *x)
{
	pthread_mutex_lock(&x->wait.lock);
	x->done = 1;
	pthread_cond_broadcast(&x->wait.cond);
	pthread_mutex_unlock(&x->wait.lock);
}

/* Workqueues */
struct work_struct;
typedef void (*work_func_t)(struct work_struct *work);
struct work_struct {
	work_func_t func;
	bool disabled;
};
struct timer_list {
	unsigned long expires;
};
struct delayed_work {
	struct work_struct work;
	struct timer_list timer;
};
struct workqueue_struct {
	char name[32];
};

static inline void INIT_WORK(struct work_struct *w, work_func_t fn) { w->func = fn; w->disabled = false; }
static inline void INIT_DELAYED_WORK(struct delayed_work *dw, work_func_t fn) { INIT_WORK(&dw->work, fn); }
static inline void disable_work(struct work_struct *w) { w->disabled = true; }
static inline void enable_work(struct work_struct *w) { w->disabled = false; }

/* GFP & slab allocation */
#define GFP_KERNEL 0x1U
#define GFP_ATOMIC 0x2U
#define __GFP_ZERO 0x100U
#define __GFP_HIGHMEM 0x200U
#define __GFP_NOWARN 0x400U
#define GFP_KERNEL_ACCOUNT GFP_KERNEL
#define GFP_HIGHUSER        GFP_KERNEL
#define __GFP_RETRY_MAYFAIL 0x10U
#define __GFP_DIRECT_RECLAIM 0x20U
#define __GFP_KSWAPD_RECLAIM 0x40U

void *ukshim_kmalloc(size_t size, gfp_t flags);
void *ukshim_kzalloc(size_t size, gfp_t flags);
void  ukshim_kfree(const void *ptr);

static inline void *kmalloc(size_t size, gfp_t flags) { return ukshim_kmalloc(size, flags); }
static inline void *kzalloc(size_t size, gfp_t flags) { return ukshim_kzalloc(size, flags); }
static inline void *kcalloc(size_t n, size_t size, gfp_t flags) { return ukshim_kzalloc(n * size, flags); }
static inline void *kvzalloc(size_t size, gfp_t flags) { return ukshim_kzalloc(size, flags); }
static inline void  kfree(const void *ptr) { ukshim_kfree(ptr); }
static inline void  kvfree(const void *ptr) { ukshim_kfree(ptr); }

/* Pages & Guest-Physical Address translation */
struct page {
	void *host_va;
	phys_addr_t gpa;
	unsigned int order;
};

struct page *ukshim_alloc_pages(gfp_t gfp, unsigned int order);
void ukshim_free_pages(struct page *page, unsigned int order);

static inline struct page *alloc_pages(gfp_t gfp, unsigned int order) { return ukshim_alloc_pages(gfp, order); }
static inline struct page *alloc_pages_node(int nid, gfp_t gfp, unsigned int order) { (void)nid; return ukshim_alloc_pages(gfp, order); }
static inline struct page *alloc_page(gfp_t gfp) { return ukshim_alloc_pages(gfp, 0); }
static inline void __free_pages(struct page *page, unsigned int order) { ukshim_free_pages(page, order); }
static inline void __free_page(struct page *page) { ukshim_free_pages(page, 0); }
static inline void free_pages(unsigned long addr, unsigned int order) { ukshim_phys_free_pages((void *)addr, 1UL << order); }
static inline void *page_address(const struct page *page) { return page ? page->host_va : NULL; }
static inline unsigned long page_to_pfn(const struct page *page) { return page ? (unsigned long)(page->gpa >> PAGE_SHIFT) : 0; }
static inline unsigned long __phys_to_pfn(phys_addr_t pa) { return (unsigned long)(pa >> PAGE_SHIFT); }
static inline struct page *virt_to_page(const void *va) {
	static __thread struct page tmp;
	tmp.host_va = (void *)va;
	tmp.gpa = ukshim_virt_to_phys(va);
	tmp.order = 0;
	return &tmp;
}

static inline phys_addr_t virt_to_phys(const volatile void *address)
{
	return (phys_addr_t)ukshim_virt_to_phys((const void *)address);
}

static inline void *phys_to_virt(phys_addr_t address)
{
	return ukshim_phys_to_virt((uint64_t)address);
}

#define __pa(x) virt_to_phys(x)
#define __va(x) phys_to_virt(x)
#define NUMA_NO_NODE (-1)

/* Time & delays */
u64 ukshim_ktime_get_ns(void);
static inline ktime_t ktime_get(void) { return (ktime_t)ukshim_ktime_get_ns(); }
static inline u64 ktime_get_ns(void) { return ukshim_ktime_get_ns(); }
static inline ktime_t ktime_add_us(ktime_t kt, u64 usecs) { return kt + (ktime_t)(usecs * 1000ULL); }
static inline int ktime_compare(ktime_t cmp1, ktime_t cmp2) { return cmp1 < cmp2 ? -1 : (cmp1 > cmp2 ? 1 : 0); }
static inline ktime_t ktime_add(ktime_t lhs, ktime_t rhs) { return lhs + rhs; }
static inline ktime_t ktime_sub(ktime_t lhs, ktime_t rhs) { return lhs - rhs; }
static inline s64 ktime_to_ns(ktime_t kt) { return (s64)kt; }
static inline void usleep_range(unsigned long min_us, unsigned long max_us) { (void)max_us; if (min_us) usleep((useconds_t)min_us); }
static inline void udelay(unsigned long us) { if (us) usleep((useconds_t)us); }
static inline void mdelay(unsigned long ms) { if (ms) usleep((useconds_t)(ms * 1000UL)); }

/* MMIO readl / writel routed through panthor_host_abi */
u32 ukshim_mmio_read32(const volatile void __iomem *addr);
void ukshim_mmio_write32(u32 val, volatile void __iomem *addr);

static inline u32 readl(const volatile void __iomem *addr) { return ukshim_mmio_read32(addr); }
static inline u32 readl_relaxed(const volatile void __iomem *addr) { return ukshim_mmio_read32(addr); }
static inline void writel(u32 val, volatile void __iomem *addr) { ukshim_mmio_write32(val, addr); }
static inline void writel_relaxed(u32 val, volatile void __iomem *addr) { ukshim_mmio_write32(val, addr); }

/* Device / platform_device / DMA / IRQ */
struct dev_pm_ops;
struct of_device_id;
struct attribute_group;
struct device_driver {
	const char *name;
	const struct dev_pm_ops *pm;
	const struct of_device_id *of_match_table;
	const struct attribute_group **dev_groups;
};

struct bus_type {
	const char *name;
};

extern struct bus_type platform_bus_type;

struct dev_pm_domain {
	int unused;
};
struct device {
	const char *name;
	void *driver_data;
	int numa_node;
	const void *of_match_data;
	struct dev_pm_domain *pm_domain;
};

struct platform_device {
	struct device dev;
	const char *name;
};

struct resource {
	resource_size_t start;
	resource_size_t end;
	const char *name;
	unsigned long flags;
	struct resource *parent, *sibling, *child;
};
extern struct resource iomem_resource;

static inline void *dev_get_drvdata(const struct device *dev) { return dev ? dev->driver_data : NULL; }
static inline void dev_set_drvdata(struct device *dev, void *data) { if (dev) dev->driver_data = data; }
static inline struct platform_device *to_platform_device(struct device *dev) {
	return container_of(dev, struct platform_device, dev);
}
static inline void platform_set_drvdata(struct platform_device *pdev, void *data) {
	dev_set_drvdata(&pdev->dev, data);
}
static inline int dev_to_node(struct device *dev) { return dev ? dev->numa_node : NUMA_NO_NODE; }
static inline const void *of_device_get_match_data(const struct device *dev) { return dev ? dev->of_match_data : NULL; }

#define dev_err(dev, fmt, ...)  fprintf(stderr, "[dev ERR] " fmt "\n", ##__VA_ARGS__)
#define dev_warn(dev, fmt, ...) fprintf(stderr, "[dev WARN] " fmt "\n", ##__VA_ARGS__)
#define dev_info(dev, fmt, ...) fprintf(stderr, "[dev INFO] " fmt "\n", ##__VA_ARGS__)
#define dev_dbg(dev, fmt, ...)  do { (void)(dev); } while (0)

struct device_driver *driver_find(const char *name, const struct bus_type *bus);
int driver_for_each_device(struct device_driver *drv, struct device *start,
			   void *data, int (*fn)(struct device *dev, void *data));

/* DMA mapping */
enum dma_data_direction {
	DMA_BIDIRECTIONAL = 0,
	DMA_TO_DEVICE = 1,
	DMA_FROM_DEVICE = 2,
	DMA_NONE = 3,
};

#define DMA_BIT_MASK(n) (((n) == 64) ? ~0ULL : ((1ULL << (n)) - 1))

static inline dma_addr_t dma_map_single(struct device *dev, void *ptr, size_t size,
					enum dma_data_direction dir)
{
	(void)dev; (void)size; (void)dir;
	return (dma_addr_t)virt_to_phys(ptr);
}

static inline void dma_unmap_single(struct device *dev, dma_addr_t addr, size_t size,
				    enum dma_data_direction dir)
{
	(void)dev; (void)addr; (void)size; (void)dir;
}

static inline int dma_mapping_error(struct device *dev, dma_addr_t dma_addr)
{
	(void)dev;
	return dma_addr == 0;
}

static inline void dma_sync_single_for_device(struct device *dev, dma_addr_t addr,
					      size_t size, enum dma_data_direction dir)
{
	(void)dev; (void)addr; (void)size; (void)dir;
}

static inline int dma_set_mask_and_coherent(struct device *dev, u64 mask)
{
	(void)dev; (void)mask;
	return 0;
}

static inline void dma_set_max_seg_size(struct device *dev, unsigned int size)
{
	(void)dev; (void)size;
}

/* IRQs */
typedef enum irqreturn {
	IRQ_NONE = 0,
	IRQ_HANDLED = 1,
	IRQ_WAKE_THREAD = 2,
} irqreturn_t;

typedef irqreturn_t (*irq_handler_t)(int, void *);

#define IRQF_SHARED 0x00000080
#define IRQF_ONESHOT 0x00002000

int platform_get_irq_byname(struct platform_device *pdev, const char *name);
int platform_get_irq_byname_optional(struct platform_device *pdev, const char *name);
int devm_request_threaded_irq(struct device *dev, unsigned int irq,
			      irq_handler_t handler, irq_handler_t thread_fn,
			      unsigned long irqflags, const char *devname,
			      void *dev_id);
void synchronize_irq(unsigned int irq);

/* PM runtime stubs */
static inline int pm_runtime_get_sync(struct device *dev) { (void)dev; return 0; }
static inline int pm_runtime_resume_and_get(struct device *dev) { (void)dev; return 0; }
static inline void pm_runtime_put(struct device *dev) { (void)dev; }
static inline void pm_runtime_put_autosuspend(struct device *dev) { (void)dev; }
static inline int pm_runtime_get_if_in_use(struct device *dev) { (void)dev; return 1; }
static inline int devm_pm_runtime_enable(struct device *dev) { (void)dev; return 0; }

/* NVMEM stub */
static inline int nvmem_cell_read_variable_le_u64(struct device *dev, const char *cell_id, u64 *val)
{
	(void)dev; (void)cell_id; (void)val;
	return -ENOENT;
}


#ifndef KBUILD_MODNAME
#define KBUILD_MODNAME "panthor"
#endif
#ifndef ENOTSUPP
#define ENOTSUPP 524
#endif

struct file;
struct vm_fault;
struct vm_operations_struct;
struct vm_area_struct {
	unsigned long vm_start;
	unsigned long vm_end;
	unsigned long vm_pgoff;
	unsigned long vm_flags;
	pgprot_t vm_page_prot;
	const struct vm_operations_struct *vm_ops;
	void *vm_private_data;
	struct file *vm_file;
	void *vm_mm;
};

#define check_sub_overflow(a, b, d) __builtin_sub_overflow((a), (b), (d))

bool ukshim_queue_work(struct workqueue_struct *wq, struct work_struct *w);
static inline bool queue_work(struct workqueue_struct *wq, struct work_struct *w)
{
	return ukshim_queue_work(wq, w);
}

static inline char *devm_kasprintf(struct device *dev, gfp_t gfp, const char *fmt, ...)
{
	(void)dev; (void)gfp;
	char *buf = (char *)malloc(128);
	if (!buf)
		return NULL;
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, 128, fmt, ap);
	va_end(ap);
	return buf;
}

static inline int dev_err_probe(const struct device *dev, int err, const char *fmt, ...)
{
	(void)dev; (void)fmt;
	return err;
}

static inline void pm_runtime_set_suspended(struct device *dev) { (void)dev; }
static inline bool pm_runtime_active(struct device *dev) { (void)dev; return true; }

enum dev_dma_attr {
	DEV_DMA_NOT_SUPPORTED,
	DEV_DMA_NON_COHERENT,
	DEV_DMA_COHERENT,
};
static inline enum dev_dma_attr device_get_dma_attr(struct device *dev)
{
	(void)dev;
	return DEV_DMA_COHERENT;
}


/* Additional kernel primitives for unmodified rbtree.c, drm_mm.c, drm_exec.c, drm_gpuvm.c */
#ifndef __always_inline
#define __always_inline inline __attribute__((always_inline))
#endif
#ifndef __rcu
#define __rcu
#endif
#define rcu_assign_pointer(p, v) do { smp_wmb(); WRITE_ONCE((p), (v)); } while (0)
#define rcu_dereference(p)       READ_ONCE(p)
#define rcu_dereference_protected(p, c) ((void)(c), (p))
#define rcu_read_lock()          do { } while (0)
#define rcu_read_unlock()        do { } while (0)
#define kfree_rcu(ptr, rcu_head) kfree(ptr)
#define synchronize_rcu()        do { } while (0)
#define rcu_barrier()            do { } while (0)
#define cond_resched()           do { } while (0)
#define might_sleep()            do { } while (0)
#define might_alloc(gfp)         do { (void)(gfp); } while (0)
#define in_interrupt()           (false)
#define ZERO_SIZE_PTR            ((void *)16)
#define ZERO_OR_NULL_PTR(x)      ((unsigned long)(x) <= (unsigned long)ZERO_SIZE_PTR)
#define sizeof_field(t, m)       sizeof((((t *)0)->m))

/* kref */
struct kref {
	refcount_t refcount;
};
static inline void kref_init(struct kref *kref) { refcount_set(&kref->refcount, 1); }
static inline unsigned int kref_read(const struct kref *kref) { return refcount_read(&kref->refcount); }
static inline void kref_get(struct kref *kref) { refcount_inc(&kref->refcount); }
static inline int kref_put(struct kref *kref, void (*release)(struct kref *kref))
{
	if (refcount_dec_and_test(&kref->refcount)) {
		release(kref);
		return 1;
	}
	return 0;
}
static inline int __must_check_kref_get_unless_zero(struct kref *kref)
{
	return refcount_inc_not_zero(&kref->refcount);
}
#define kref_get_unless_zero(k) __must_check_kref_get_unless_zero(k)

/* Extra list helpers */
static inline void list_move(struct list_head *list, struct list_head *head)
{
	list_del(list);
	list_add(list, head);
}
static inline void list_move_tail(struct list_head *list, struct list_head *head)
{
	list_del(list);
	list_add_tail(list, head);
}
static inline bool list_is_last(const struct list_head *list, const struct list_head *head)
{
	return list->next == head;
}
static inline bool list_is_first(const struct list_head *list, const struct list_head *head)
{
	return list->prev == head;
}
#define list_last_entry(ptr, type, member) list_entry((ptr)->prev, type, member)
#define list_next_entry(pos, member) list_entry((pos)->member.next, typeof(*(pos)), member)
#define list_prev_entry(pos, member) list_entry((pos)->member.prev, typeof(*(pos)), member)
#define list_for_each_entry_safe(pos, n, head, member) 	for (pos = list_entry((head)->next, typeof(*pos), member), 	     n = list_entry(pos->member.next, typeof(*pos), member); 	     &pos->member != (head); 	     pos = n, n = list_entry(n->member.next, typeof(*n), member))
#define list_for_each_entry_reverse(pos, head, member) 	for (pos = list_last_entry(head, typeof(*pos), member); 	     &pos->member != (head); 	     pos = list_prev_entry(pos, member))

/* llist (lock-less singly linked list) */
struct llist_node {
	struct llist_node *next;
};
struct llist_head {
	struct llist_node *first;
};
static inline void init_llist_head(struct llist_head *list) { list->first = NULL; }
static inline bool llist_empty(const struct llist_head *head) { return head->first == NULL; }
static inline bool llist_add(struct llist_node *new_n, struct llist_head *head)
{
	struct llist_node *first;
	do {
		first = READ_ONCE(head->first);
		new_n->next = first;
	} while (!__atomic_compare_exchange_n(&head->first, &first, new_n, false,
					      __ATOMIC_RELEASE, __ATOMIC_RELAXED));
	return first == NULL;
}
static inline struct llist_node *llist_del_all(struct llist_head *head)
{
	return __atomic_exchange_n(&head->first, NULL, __ATOMIC_ACQ_REL);
}
#define llist_entry(ptr, type, member) container_of(ptr, type, member)
#define llist_for_each_entry_safe(pos, n, node, member) 	for (pos = (node) ? llist_entry((node), typeof(*pos), member) : NULL; 	     pos && ({ n = pos->member.next ? llist_entry(pos->member.next, typeof(*pos), member) : NULL; 1; }); 	     pos = n)

/* ww_mutex & dma_resv (wound-wait mutex + reservation object for drm_exec.c / drm_gpuvm.c) */
struct ww_class {
	const char *name;
};
struct ww_acquire_ctx {
	unsigned long stamp;
	unsigned int acquired;
	bool wounded;
	bool is_wait_die;
};
struct ww_mutex {
	struct mutex base;
	struct ww_acquire_ctx *ctx;
};
static inline void ww_acquire_init(struct ww_acquire_ctx *ctx, struct ww_class *ww_class)
{
	(void)ww_class;
	memset(ctx, 0, sizeof(*ctx));
}
static inline void ww_acquire_done(struct ww_acquire_ctx *ctx) { (void)ctx; }
static inline void ww_acquire_fini(struct ww_acquire_ctx *ctx) { (void)ctx; }

struct dma_fence;
struct dma_resv;

static inline void *krealloc(const void *p, size_t new_size, gfp_t flags)
{
	(void)flags;
	return realloc((void *)p, new_size ? new_size : 1);
}
static inline void *kvrealloc(const void *p, size_t new_size, gfp_t flags)
{
	return krealloc(p, new_size, flags);
}
static inline void *kmalloc_array(size_t n, size_t size, gfp_t flags)
{
	return kmalloc(n * size, flags);
}
static inline void *kvmalloc_array(size_t n, size_t size, gfp_t flags)
{
	return kmalloc(n * size, flags);
}

#define clamp_t(type, val, lo, hi) min_t(type, max_t(type, val, lo), hi)
#define check_add_overflow(a, b, d) __builtin_add_overflow((a), (b), (d))
#define check_mul_overflow(a, b, d) __builtin_mul_overflow((a), (b), (d))
#define __must_check __attribute__((warn_unused_result))
#define EXPORT_SYMBOL_NS_GPL(sym, ns)


#define TYPEOF_UNQUAL(exp) typeof(exp)
#define rcu_dereference_raw(p) READ_ONCE(p)
#define BUILD_BUG_ON_INVALID(e) ((void)(sizeof((__force long)(e))))
#define WARN(cond, fmt, ...) ({ 	int __r = !!(cond); 	if (__r) fprintf(stderr, "[ukshim WARN] " fmt "\n", ##__VA_ARGS__); 	__r; })

static inline bool test_bit(int nr, const volatile unsigned long *addr)
{
	return ((addr[nr / BITS_PER_LONG] >> (nr % BITS_PER_LONG)) & 1UL) != 0;
}
static inline void __set_bit(int nr, volatile unsigned long *addr)
{
	addr[nr / BITS_PER_LONG] |= (1UL << (nr % BITS_PER_LONG));
}
static inline void __clear_bit(int nr, volatile unsigned long *addr)
{
	addr[nr / BITS_PER_LONG] &= ~(1UL << (nr % BITS_PER_LONG));
}
static inline void clear_bit_unlock(int nr, volatile unsigned long *addr)
{
	__atomic_fetch_and(&addr[nr / BITS_PER_LONG], ~(1UL << (nr % BITS_PER_LONG)), __ATOMIC_RELEASE);
}
static inline bool is_power_of_2(unsigned long n)
{
	return n != 0 && ((n & (n - 1)) == 0);
}
static inline u64 div64_u64_rem(u64 dividend, u64 divisor, u64 *remainder)
{
	*remainder = dividend % divisor;
	return dividend / divisor;
}
static inline void __list_del_entry(struct list_head *entry)
{
	entry->next->prev = entry->prev;
	entry->prev->next = entry->next;
}


static inline void atomic_add(int i, atomic_t *v)
{
	(void)__atomic_add_fetch(&v->counter, i, __ATOMIC_SEQ_CST);
}
static inline int kref_put_mutex(struct kref *kref,
				 void (*release)(struct kref *kref),
				 struct mutex *lock)
{
	if (refcount_dec_and_test(&kref->refcount)) {
		mutex_lock(lock);
		release(kref);
		return 1;
	}
	return 0;
}
static inline void init_llist_node(struct llist_node *node)
{
	node->next = node;
}
#define llist_for_each_entry(pos, node, member) 	for (pos = (node) ? llist_entry((node), typeof(*pos), member) : NULL; 	     pos != NULL; 	     pos = pos->member.next ? llist_entry(pos->member.next, typeof(*pos), member) : NULL)

static inline void __list_splice(const struct list_head *list,
				 struct list_head *prev, struct list_head *next)
{
	struct list_head *first = list->next;
	struct list_head *last = list->prev;
	first->prev = prev;
	prev->next = first;
	last->next = next;
	next->prev = last;
}
static inline void list_splice(const struct list_head *list, struct list_head *head)
{
	if (!list_empty(list))
		__list_splice(list, head, head->next);
}
static inline void *kmemdup(const void *src, size_t len, gfp_t gfp)
{
	void *p = kmalloc(len, gfp);
	if (p)
		memcpy(p, src, len);
	return p;
}
#define kzalloc_obj(obj, ...) ((typeof(obj) *)kzalloc(sizeof(obj), GFP_KERNEL))
#define kvmalloc_objs(obj, nr, ...) ((typeof(&(obj)))kcalloc((nr), sizeof(obj), GFP_KERNEL))


typedef unsigned long pgoff_t;
#define kmalloc_obj(obj, ...) kmalloc(sizeof(obj), GFP_KERNEL)
#define WARN_ONCE(cond, fmt, ...) WARN(cond, fmt, ##__VA_ARGS__)
static inline void set_bit(int nr, volatile unsigned long *addr)
{
	__atomic_fetch_or(&addr[nr / BITS_PER_LONG], (1UL << (nr % BITS_PER_LONG)), __ATOMIC_SEQ_CST);
}
struct folio {
	unsigned long flags;
	struct list_head lru;
	void *mapping;
	pgoff_t index;
	void *private;
	atomic_t _mapcount;
	atomic_t _refcount;
};
static inline struct folio *virt_to_folio(const void *va)
{
	static __thread struct folio tmp;
	memset(&tmp, 0, sizeof(tmp));
	return &tmp;
}


#define TASK_COMM_LEN 16
#define SZ_256M 0x10000000UL
#define SLAB_HWCACHE_ALIGN 0U
#define VM_MAP 0x00000004UL
#define PAGE_KERNEL ((pgprot_t)0)

#define TASK_RUNNING          0x0000U
#define TASK_INTERRUPTIBLE    0x0001U
#define TASK_UNINTERRUPTIBLE  0x0002U
#define TASK_NORMAL           (TASK_INTERRUPTIBLE | TASK_UNINTERRUPTIBLE)
#ifndef BITS_PER_TYPE
#define BITS_PER_TYPE(type)   (sizeof(type) * 8U)
#endif

struct task_struct {
	char comm[TASK_COMM_LEN];
	pid_t pid;
	pid_t tgid;
	struct task_struct *group_leader;
	pthread_mutex_t sched_mtx;
	pthread_cond_t sched_cv;
	unsigned int state;
	unsigned int flags;
	int exit_code;
	int woken;
	int initialized;
};
struct task_struct *ukshim_current(void);
void ukshim_set_current_state(unsigned int state);
int wake_up_process(struct task_struct *tsk);
int wake_up_state(struct task_struct *tsk, unsigned int state);
long schedule_timeout(long timeout);
static inline struct task_struct *get_task_struct(struct task_struct *t) { return t; }
static inline void put_task_struct(struct task_struct *t) { (void)t; }
#define current ukshim_current()
#define set_current_state(state_value) ukshim_set_current_state(state_value)
#define __set_current_state(state_value) ukshim_set_current_state(state_value)

struct kmem_cache;
struct kmem_cache *kmem_cache_create(const char *name, unsigned int size,
				     unsigned int align, unsigned int flags,
				     void (*ctor)(void *));
void kmem_cache_destroy(struct kmem_cache *s);
void *kmem_cache_alloc(struct kmem_cache *s, gfp_t gfp);
void kmem_cache_free(struct kmem_cache *s, void *x);
static inline void *kmem_cache_zalloc(struct kmem_cache *s, gfp_t gfp)
{
	return kmem_cache_alloc(s, gfp | __GFP_ZERO);
}


#ifndef HZ
#define HZ 1000
#endif
#define MAX_SCHEDULE_TIMEOUT LONG_MAX
#define WQ_UNBOUND (1U << 1)
#define WQ_HIGHPRI (1U << 4)
static inline struct workqueue_struct *alloc_workqueue(const char *fmt, unsigned int flags, int max_active, ...)
{
	(void)flags; (void)max_active;
	struct workqueue_struct *wq = (struct workqueue_struct *)calloc(1, sizeof(*wq));
	if (wq && fmt)
		snprintf(wq->name, sizeof(wq->name), "%s", fmt);
	return wq;
}
static inline struct workqueue_struct *alloc_ordered_workqueue(const char *fmt, unsigned int flags, ...)
{
	return alloc_workqueue(fmt, flags, 1);
}
static inline void destroy_workqueue(struct workqueue_struct *wq) { free(wq); }
static inline bool mod_delayed_work(struct workqueue_struct *wq, struct delayed_work *dwork, unsigned long delay)
{
	if (!dwork) return false;
	dwork->timer.expires = (unsigned long)(ukshim_ktime_get_ns() / 1000000ULL) + delay;
	if (delay == 0)
		return ukshim_queue_work(wq, &dwork->work);
	return true;
}
static inline bool cancel_delayed_work_sync(struct delayed_work *dwork) { (void)dwork; return false; }
static inline bool flush_work(struct work_struct *work) { (void)work; return false; }


/* Complete inline helpers for unmodified panthor_mmu.c, panthor_fw.c, panthor_heap.c */
#define const_ilog2(n) ilog2(n)
#define kzalloc_objs(obj, nr, ...) kcalloc((nr), sizeof(obj), GFP_KERNEL)
#define kmemleak_ignore(ptr) do { (void)(ptr); } while (0)
#define TASK_SIZE_OF(tsk) ((void)(tsk), (1ULL << 48))
#define min_not_zero(x, y) ({ typeof(x) __x = (x); typeof(y) __y = (y); __x == 0 ? __y : (__y == 0 ? __x : min(__x, __y)); })
#define range_overflows(first, size, max_v) ({ 	u64 __end; 	check_add_overflow((u64)(first), (u64)(size), &__end) || __end > (u64)(max_v); })

static inline unsigned long rounddown_pow_of_two(unsigned long n)
{
	if (n == 0)
		return 0;
	return 1UL << __fls(n);
}

static inline void clear_bit(int nr, volatile unsigned long *addr)
{
	__atomic_fetch_and(&addr[nr / BITS_PER_LONG], ~(1UL << (nr % BITS_PER_LONG)), __ATOMIC_SEQ_CST);
}

static inline void atomic_sub(int i, atomic_t *v)
{
	(void)__atomic_sub_fetch(&v->counter, i, __ATOMIC_SEQ_CST);
}

static inline bool mutex_trylock(struct mutex *m)
{
	return pthread_mutex_trylock(&m->lock) == 0;
}

static inline bool refcount_dec_and_mutex_lock(refcount_t *r, struct mutex *lock)
{
	if (refcount_dec_and_test(r)) {
		mutex_lock(lock);
		return true;
	}
	return false;
}

static inline void list_splice_init(struct list_head *list, struct list_head *head)
{
	if (!list_empty(list)) {
		__list_splice(list, head, head->next);
		INIT_LIST_HEAD(list);
	}
}

static inline void list_splice_tail(const struct list_head *list, struct list_head *head)
{
	if (!list_empty(list))
		__list_splice(list, head->prev, head);
}

static inline unsigned long clk_get_rate(void *clk)
{
	(void)clk;
	return 24000000UL;
}

static inline bool disable_delayed_work_sync(struct delayed_work *dwork)
{
	(void)dwork;
	return false;
}


static inline struct folio *page_folio(const struct page *pg)
{
	return virt_to_folio(pg ? pg->host_va : NULL);
}

static inline size_t folio_size(const struct folio *f)
{
	(void)f;
	return PAGE_SIZE;
}

int kmem_cache_alloc_bulk(struct kmem_cache *s, gfp_t flags, size_t size, void **p);
void kmem_cache_free_bulk(struct kmem_cache *s, size_t size, void **p);


/* Phase P3 additions for unmodified panthor_device.c, panthor_drv.c, panthor_sched.c */
#ifndef WQ_MEM_RECLAIM
#define WQ_MEM_RECLAIM (1U << 3)
#endif
#ifndef CAP_SYS_NICE
#define CAP_SYS_NICE 23
#endif
static inline bool capable(int cap) { (void)cap; return true; }

#define jiffies ((unsigned long)(ukshim_ktime_get_ns() / 1000000ULL))
#define time_after(a, b) ((long)((b) - (a)) < 0)
#define time_before(a, b) time_after(b, a)
#define time_after_eq(a, b) ((long)((a) - (b)) >= 0)
#define time_is_before_jiffies(a) time_after(jiffies, a)
#define jiffies_to_usecs(j) ((unsigned int)((j) * 1000U))

struct timespec64 {
	s64 tv_sec;
	long tv_nsec;
};
static inline void ktime_get_raw_ts64(struct timespec64 *ts)
{
	u64 ns = ukshim_ktime_get_ns();
	ts->tv_sec = (s64)(ns / 1000000000ULL);
	ts->tv_nsec = (long)(ns % 1000000000ULL);
}
static inline struct timespec64 ktime_to_timespec64(ktime_t kt)
{
	struct timespec64 ts;
	ts.tv_sec = kt / 1000000000LL;
	ts.tv_nsec = (long)(kt % 1000000000LL);
	return ts;
}
static inline u64 ktime_get_raw_ns(void) { return ukshim_ktime_get_ns(); }

typedef unsigned int vm_fault_t;
#define VM_FAULT_SIGBUS  0x0002U
#define VM_FAULT_NOPAGE  0x0100U
#define VM_READ          0x00000001UL
#define VM_WRITE         0x00000002UL
#define VM_EXEC          0x00000004UL
#define VM_SHARED        0x00000008UL
#define VM_MAYWRITE      0x00000020UL
#define VM_PFNMAP        0x00000400UL
#define VM_IO            0x00004000UL
#define VM_DONTCOPY      0x00020000UL
#define VM_DONTEXPAND    0x00040000UL
#define VM_NORESERVE     0x00200000UL
#define VM_DONTDUMP      0x04000000UL

struct vm_fault {
	struct vm_area_struct *vma;
	unsigned int flags;
	unsigned long address;
	unsigned long pgoff;
};

struct vm_operations_struct {
	vm_fault_t (*fault)(struct vm_fault *vmf);
	void (*open)(struct vm_area_struct *area);
	void (*close)(struct vm_area_struct *area);
};

static inline void vm_flags_set(struct vm_area_struct *vma, unsigned long flags)
{
	if (vma) vma->vm_flags |= flags;
}
static inline void vm_flags_clear(struct vm_area_struct *vma, unsigned long flags)
{
	if (vma) vma->vm_flags &= ~flags;
}
static inline vm_fault_t vmf_insert_pfn(struct vm_area_struct *vma, unsigned long addr, unsigned long pfn)
{
	(void)vma; (void)addr; (void)pfn;
	return VM_FAULT_NOPAGE;
}
static inline pgprot_t pgprot_noncached(pgprot_t p) { return p; }
static inline pgprot_t pgprot_writecombine(pgprot_t p) { return p; }
static inline void unmap_mapping_range(void *mapping, loff_t holebegin, loff_t holelen, int even_cows)
{
	(void)mapping; (void)holebegin; (void)holelen; (void)even_cows;
}

#define FOP_UNSIGNED_OFFSET (1U << 0)
struct inode {
	void *i_mapping;
};
struct address_space { unsigned long flags; };
struct file_operations;
struct poll_table_struct;
typedef struct poll_table_struct poll_table;
typedef unsigned int __poll_t;
struct file {
	const struct file_operations *f_op;
	struct address_space *f_mapping;
	void *private_data;
	struct inode *f_inode;
	atomic_t f_count;
	int ukshim_fd;
};
struct file_operations {
	void *owner;
	int (*open)(struct inode *, struct file *);
	int (*release)(struct inode *, struct file *);
	long (*unlocked_ioctl)(struct file *, unsigned int, unsigned long);
	long (*compat_ioctl)(struct file *, unsigned int, unsigned long);
	int (*mmap)(struct file *, struct vm_area_struct *);
	__poll_t (*poll)(struct file *, struct poll_table_struct *);
	ssize_t (*read)(struct file *, char *, size_t, loff_t *);
	loff_t (*llseek)(struct file *, loff_t, int);
	unsigned long (*get_unmapped_area)(struct file *, unsigned long, unsigned long, unsigned long, unsigned long);
	void (*show_fdinfo)(void *, struct file *);
	unsigned int fop_flags;
};

struct of_device_id {
	char compatible[128];
	const void *data;
};
#define MODULE_DEVICE_TABLE(type, name)

struct attribute {
	const char *name;
	unsigned short mode;
};
struct device_attribute {
	struct attribute attr;
	ssize_t (*show)(struct device *dev, struct device_attribute *attr, char *buf);
	ssize_t (*store)(struct device *dev, struct device_attribute *attr, const char *buf, size_t count);
};
struct attribute_group {
	struct attribute **attrs;
};
#define DEVICE_ATTR_RW(_name) 	struct device_attribute dev_attr_##_name = { 		.attr = { .name = #_name, .mode = 0644 }, 		.show = _name##_show, 		.store = _name##_store, 	}
#define ATTRIBUTE_GROUPS(_name) 	static const struct attribute_group _name##_group = { .attrs = _name##_attrs }; 	static const struct attribute_group *_name##_groups[] = { &_name##_group, NULL }

struct dev_pm_ops {
	int (*runtime_suspend)(struct device *dev);
	int (*runtime_resume)(struct device *dev);
	int (*runtime_idle)(struct device *dev);
};
#define DEFINE_RUNTIME_DEV_PM_OPS(name, suspend_fn, resume_fn, idle_fn) 	const struct dev_pm_ops name = { 		.runtime_suspend = suspend_fn, 		.runtime_resume = resume_fn, 		.runtime_idle = idle_fn, 	}
#define pm_ptr(_ptr) (_ptr)

struct platform_driver {
	int (*probe)(struct platform_device *);
	void (*remove)(struct platform_device *);
	struct device_driver driver;
};

void ukshim_set_panthor_module_init(int (*fn)(void));
int ukshim_run_panthor_module_init(void);
struct platform_driver *ukshim_get_registered_platform_driver(void);
int platform_driver_register(struct platform_driver *drv);
static inline void platform_driver_unregister(struct platform_driver *drv) { (void)drv; }
static inline void *platform_get_drvdata(const struct platform_device *pdev) { return pdev ? pdev->dev.driver_data : NULL; }
static inline int sysfs_emit(char *buf, const char *fmt, ...)
{
	va_list ap; va_start(ap, fmt);
	int n = vsnprintf(buf, PAGE_SIZE, fmt, ap);
	va_end(ap); return n;
}
static inline int kstrtouint(const char *s, unsigned int base, unsigned int *res)
{
	char *end = NULL;
	unsigned long v = strtoul(s, &end, (int)base);
	if (end == s) return -EINVAL;
	*res = (unsigned int)v;
	return 0;
}
static inline int kstrtou64(const char *s, unsigned int base, u64 *res)
{
	char *end = NULL;
	unsigned long long v = strtoull(s, &end, (int)base);
	if (end == s) return -EINVAL;
	*res = (u64)v;
	return 0;
}
static inline u64 arch_timer_read_counter(void) { return (ukshim_ktime_get_ns() / 1000ULL) * 26ULL; }
static inline int dev_pm_domain_attach_list(struct device *dev, const void *data, void **list) { (void)dev; (void)data; if (list) *list = NULL; return 0; }
static inline void dev_pm_domain_detach_list(void *list) { (void)list; }
static inline void pm_runtime_set_autosuspend_delay(struct device *dev, int delay) { (void)dev; (void)delay; }
static inline void pm_runtime_use_autosuspend(struct device *dev) { (void)dev; }
static inline void pm_runtime_dont_use_autosuspend(struct device *dev) { (void)dev; }
static inline void pm_runtime_set_active(struct device *dev) { (void)dev; }
static inline void pm_runtime_mark_last_busy(struct device *dev) { (void)dev; }
static inline void pm_runtime_put_sync_autosuspend(struct device *dev) { (void)dev; }
static inline int pm_runtime_get_if_active(struct device *dev) { (void)dev; return 1; }
static inline void pm_runtime_put_noidle(struct device *dev) { (void)dev; }
static inline void pm_runtime_get_noresume(struct device *dev) { (void)dev; }
static inline void drain_workqueue(struct workqueue_struct *wq) { (void)wq; }
static inline void flush_workqueue(struct workqueue_struct *wq) { (void)wq; }
static inline bool cancel_work_sync(struct work_struct *w) { (void)w; return false; }
static inline bool queue_delayed_work(struct workqueue_struct *wq, struct delayed_work *dw, unsigned long delay)
{
	if (!dw) return false;
	dw->timer.expires = jiffies + delay;
	if (delay == 0)
		return ukshim_queue_work(wq, &dw->work);
	return true;
}
static inline void *devm_clk_get(struct device *dev, const char *id) { (void)dev; (void)id; return (void *)0x1; }
static inline void *devm_clk_get_optional(struct device *dev, const char *id) { (void)dev; (void)id; return NULL; }
static inline int clk_prepare_enable(void *clk) { (void)clk; return 0; }
static inline void clk_disable_unprepare(void *clk) { (void)clk; }
void *ukshim_get_mmio_base(void);
static inline loff_t noop_llseek(struct file *f, loff_t off, int w) { (void)f; (void)off; (void)w; return 0; }
static inline void *devm_platform_ioremap_resource(struct platform_device *pdev, unsigned int index)
{
	(void)pdev; (void)index;
	return ukshim_get_mmio_base();
}
#define module_init(x) \
	static void __attribute__((constructor)) __ukshim_modinit_reg_##x(void) { \
		ukshim_set_panthor_module_init(x); \
	}
#define module_exit(x)
#define MODULE_AUTHOR(x)
#define MODULE_DESCRIPTION(x)
#define MODULE_LICENSE(x)
#define MODULE_FIRMWARE(x)
#define THIS_MODULE NULL


/* Atomic, bitop, uaccess, time, and workqueue helpers for P3 unmodified kernel files */
static inline bool test_and_set_bit(unsigned long nr, volatile unsigned long *addr)
{
	unsigned long mask = 1UL << (nr & (BITS_PER_LONG - 1));
	volatile unsigned long *p = addr + (nr / BITS_PER_LONG);
	unsigned long old = __atomic_fetch_or(p, mask, __ATOMIC_SEQ_CST);
	return (old & mask) != 0;
}

static inline bool atomic_dec_and_test(atomic_t *v)
{
	return __atomic_sub_fetch(&v->counter, 1, __ATOMIC_SEQ_CST) == 0;
}

static inline void atomic_or(int i, atomic_t *v)
{
	__atomic_fetch_or(&v->counter, i, __ATOMIC_SEQ_CST);
}

static inline int atomic_xchg(atomic_t *v, int new_val)
{
	return __atomic_exchange_n(&v->counter, new_val, __ATOMIC_SEQ_CST);
}

static inline u64 get_jiffies_64(void)
{
	return ukshim_ktime_get_ns() / 1000000ULL;
}

static inline bool time_before64(u64 a, u64 b)
{
	return (s64)(b - a) > 0;
}

static inline bool cancel_work(struct work_struct *w) { (void)w; return false; }
static inline bool cancel_delayed_work(struct delayed_work *dw) { (void)dw; return false; }
static inline bool delayed_work_pending(struct delayed_work *dw) { (void)dw; return false; }
static inline void enable_delayed_work(struct delayed_work *dw) { if (dw) dw->work.disabled = false; }
static inline void disable_work_sync(struct work_struct *w) { if (w) w->disabled = true; }
static inline void wait_for_completion(struct completion *c) { if (c) (void)wait_event_timeout(c->wait, c->done != 0, 5000); }

static inline void pm_runtime_get(struct device *dev) { (void)dev; }
static inline void pm_runtime_put_sync_suspend(struct device *dev) { (void)dev; }
struct dev_pm_domain_list;
static inline int devm_pm_domain_attach_list(struct device *dev, const void *data, struct dev_pm_domain_list **list)
{
	return dev_pm_domain_attach_list(dev, data, (void **)list);
}

static inline void *devm_platform_get_and_ioremap_resource(struct platform_device *pdev,
							   unsigned int index,
							   struct resource **res)
{
	static struct resource r = { .start = 0, .end = 0x100000 };
	if (res) *res = &r;
	return devm_platform_ioremap_resource(pdev, index);
}

static inline vm_fault_t vmf_insert_pfn_prot(struct vm_area_struct *vma, unsigned long addr,
					     unsigned long pfn, pgprot_t pgprot)
{
	(void)pgprot;
	return vmf_insert_pfn(vma, addr, pfn);
}

static inline char *kasprintf(gfp_t gfp, const char *fmt, ...)
{
	(void)gfp;
	char *buf = (char *)malloc(128);
	if (!buf) return NULL;
	va_list ap; va_start(ap, fmt);
	vsnprintf(buf, 128, fmt, ap);
	va_end(ap);
	return buf;
}

static inline char *get_task_comm(char *buf, struct task_struct *tsk)
{
	if (buf && tsk) {
		snprintf(buf, TASK_COMM_LEN, "%s", tsk->comm);
	}
	return buf;
}

static inline int PTR_ERR_OR_ZERO(const void *ptr)
{
	return IS_ERR(ptr) ? (int)PTR_ERR(ptr) : 0;
}

static inline void __user *u64_to_user_ptr(u64 x)
{
	return (void __user *)(uintptr_t)x;
}

static inline unsigned long copy_from_user(void *to, const void __user *from, unsigned long n)
{
	if (!to || !from) return n;
	memcpy(to, from, n);
	return 0;
}

static inline unsigned long copy_to_user(void __user *to, const void *from, unsigned long n)
{
	if (!to || !from) return n;
	memcpy(to, from, n);
	return 0;
}

static inline unsigned long clear_user(void __user *to, unsigned long n)
{
	if (!to) return n;
	memset(to, 0, n);
	return 0;
}

static inline int copy_struct_from_user(void *dst, size_t ksize, const void __user *src, size_t usize)
{
	if (!dst || !src) return -EFAULT;
	size_t size = ksize < usize ? ksize : usize;
	memcpy(dst, src, size);
	if (ksize > usize)
		memset((u8 *)dst + usize, 0, ksize - usize);
	return 0;
}

static inline char *strndup_user(const char __user *s, long n)
{
	if (!s || n <= 0) return ERR_PTR(-EFAULT);
	size_t len = strnlen((const char *)s, (size_t)n);
	if (len == (size_t)n) return ERR_PTR(-EINVAL);
	char *out = (char *)malloc(len + 1);
	if (!out) return ERR_PTR(-ENOMEM);
	memcpy(out, s, len);
	out[len] = '\0';
	return out;
}

static inline void preempt_disable(void) {}
static inline void preempt_enable(void) {}
#define local_irq_save(flags) do { (flags) = 0; } while (0)
#define local_irq_restore(flags) do { (void)(flags); } while (0)
static inline u64 local_clock(void) { return ukshim_ktime_get_ns(); }
static inline void ktime_get_ts64(struct timespec64 *ts) { ktime_get_raw_ts64(ts); }
static inline void timens_add_monotonic(struct timespec64 *ts) { (void)ts; }
static inline int kstrtou32(const char *s, unsigned int base, u32 *res)
{
	unsigned int tmp = 0;
	int r = kstrtouint(s, base, &tmp);
	if (!r && res) *res = tmp;
	return r;
}

#include "linux/cleanup.h"


#ifndef VM_FAULT_FALLBACK
#define VM_FAULT_FALLBACK 0x0010U
#endif
#ifndef VM_FAULT_RETRY
#define VM_FAULT_RETRY    0x0400U
#endif
#ifndef FAULT_FLAG_RETRY_NOWAIT
#define FAULT_FLAG_RETRY_NOWAIT 0x0040U
#endif
#ifndef FAULT_FLAG_VMA_LOCK
#define FAULT_FLAG_VMA_LOCK     0x0400U
#endif
#ifndef PMD_ORDER
#define PMD_ORDER 9
#endif

static inline bool fault_flag_allow_retry_first(unsigned int flags)
{
	(void)flags;
	return false;
}
static inline void vma_end_read(struct vm_area_struct *vma) { (void)vma; }
static inline void mmap_read_unlock(void *mm) { (void)mm; }
static inline bool vma_is_cow_mapping(struct vm_area_struct *vma) { (void)vma; return false; }
static inline pgprot_t vma_get_page_prot(struct vm_area_struct *vma) { (void)vma; return (pgprot_t){0}; }
static inline void mapping_set_gfp_mask(struct address_space *m, gfp_t mask) { (void)m; (void)mask; }

static inline const char *kstrdup_const(const char *s, gfp_t gfp)
{
	if (!s)
		return NULL;
	size_t n = strlen(s) + 1;
	char *p = (char *)kmalloc(n, gfp);
	if (p)
		memcpy(p, s, n);
	return p;
}
static inline void kfree_const(const void *x) { kfree(x); }
static inline const char *str_true_false(bool v) { return v ? "true" : "false"; }

static inline void dma_sync_single_for_cpu(struct device *dev, dma_addr_t addr,
					   size_t size, enum dma_data_direction dir)
{
	(void)dev; (void)addr; (void)size; (void)dir;
}
static inline void invalidate_kernel_vmap_range(void *vaddr, int size) { (void)vaddr; (void)size; }
static inline void flush_kernel_vmap_range(void *vaddr, int size) { (void)vaddr; (void)size; }


#ifndef __counted_by
#define __counted_by(x)
#endif
#ifndef __bitwise
#define __bitwise
#endif
#ifndef __must_hold
#define __must_hold(x)
#endif
#ifndef __releases
#define __releases(x)
#endif
#ifndef __acquires
#define __acquires(x)
#endif
#ifndef __kernel_long_t
typedef long __kernel_long_t;
#define __kernel_long_t __kernel_long_t
#endif
#ifndef __kernel_ulong_t
typedef unsigned long __kernel_ulong_t;
#define __kernel_ulong_t __kernel_ulong_t
#endif
#ifndef BITS_TO_LONGS
#define BITS_TO_LONGS(nr) DIV_ROUND_UP(nr, BITS_PER_LONG)
#endif
#ifndef _UKSHIM_CALLBACK_HEAD_DEFINED
#define _UKSHIM_CALLBACK_HEAD_DEFINED
struct callback_head {
	struct callback_head *next;
	void (*func)(struct callback_head *head);
};
#define rcu_head callback_head
typedef void (*rcu_callback_t)(struct rcu_head *head);
static inline void call_rcu(struct rcu_head *head, rcu_callback_t func)
{
	if (func)
		func(head);
}
#endif


#ifndef RCU_INIT_POINTER
#define RCU_INIT_POINTER(p, v) do { (p) = (v); } while (0)
#endif
#ifndef rcu_dereference_check
#define rcu_dereference_check(p, c) ((void)(c), (p))
#endif
#ifndef spin_lock_irq
#define spin_lock_irq(l) spin_lock(l)
#define spin_unlock_irq(l) spin_unlock(l)
#define spin_lock_bh(l) spin_lock(l)
#define spin_unlock_bh(l) spin_unlock(l)
#endif
#ifndef kmem_cache_alloc_lru
struct list_lru;
static inline void *kmem_cache_alloc_lru(struct kmem_cache *s, struct list_lru *lru, gfp_t gfp)
{
	(void)lru;
	return kmem_cache_zalloc(s, gfp);
}
#endif
#ifndef _UKSHIM_XARRAY_BITMAP_HELPERS
#define _UKSHIM_XARRAY_BITMAP_HELPERS
static inline bool __test_and_set_bit(unsigned long nr, volatile unsigned long *addr)
{
	unsigned long mask = 1UL << (nr % BITS_PER_LONG);
	volatile unsigned long *p = addr + (nr / BITS_PER_LONG);
	unsigned long old = *p;
	*p = old | mask;
	return (old & mask) != 0;
}
static inline bool __test_and_clear_bit(unsigned long nr, volatile unsigned long *addr)
{
	unsigned long mask = 1UL << (nr % BITS_PER_LONG);
	volatile unsigned long *p = addr + (nr / BITS_PER_LONG);
	unsigned long old = *p;
	*p = old & ~mask;
	return (old & mask) != 0;
}
static inline void bitmap_fill(unsigned long *dst, unsigned int nbits)
{
	unsigned int nlongs = BITS_TO_LONGS(nbits);
	for (unsigned int i = 0; i < nlongs; i++)
		dst[i] = ~0UL;
}
static inline void bitmap_clear(unsigned long *map, unsigned int start, int len)
{
	for (int i = 0; i < len; i++)
		clear_bit((unsigned long)(start + (unsigned int)i), map);
}
static inline bool bitmap_empty(const unsigned long *src, unsigned int nbits)
{
	unsigned int full = nbits / BITS_PER_LONG;
	unsigned int rem = nbits % BITS_PER_LONG;
	for (unsigned int i = 0; i < full; i++) {
		if (src[i])
			return false;
	}
	if (rem) {
		unsigned long mask = (1UL << rem) - 1UL;
		if (src[full] & mask)
			return false;
	}
	return true;
}
static inline unsigned long find_next_bit(const unsigned long *addr, unsigned long size,
					  unsigned long offset)
{
	for (unsigned long i = offset; i < size; i++) {
		if (test_bit(i, addr))
			return i;
	}
	return size;
}
#endif


#ifndef struct_size
#define struct_size(p, member, count) (sizeof(*(p)) + sizeof((p)->member[0]) * (size_t)(count))
#endif
#ifndef kmalloc_size_roundup
static inline size_t kmalloc_size_roundup(size_t size) { return size; }
#endif


#ifndef rcu_access_pointer
#define rcu_access_pointer(p) (p)
#endif
#ifndef rcu_pointer_handoff
#define rcu_pointer_handoff(p) (p)
#endif
#ifndef rcu_replace_pointer
#define rcu_replace_pointer(rcu_ptr, ptr, c) ({ typeof(rcu_ptr) __old = (rcu_ptr); (void)(c); (rcu_ptr) = (ptr); __old; })
#endif
#ifndef cpu_relax
#define cpu_relax() do { __asm__ __volatile__("" ::: "memory"); } while (0)
#endif
#ifndef lockdep_is_held
#define lockdep_is_held(l) (1)
#endif
#ifndef lockdep_assert_held
#define lockdep_assert_held(l) do { (void)(l); } while (0)
#endif
#ifndef krealloc_array
static inline void *krealloc_array(void *p, size_t new_n, size_t new_size, gfp_t flags)
{
	return krealloc(p, new_n * new_size, flags);
}
#endif


#ifndef kzalloc_flex
#define kzalloc_flex(obj, member, count, ...) kzalloc(sizeof(obj) + sizeof((obj).member[0]) * (size_t)(count), GFP_KERNEL)
#endif
#ifndef cmpxchg
#define cmpxchg(ptr, old, new_val) ({ \
	typeof(*(ptr)) __old = (old); \
	__atomic_compare_exchange_n((ptr), &__old, (new_val), false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); \
	__old; })
#endif
#ifndef atomic_read_acquire
static inline int atomic_read_acquire(const atomic_t *v)
{
	return __atomic_load_n(&v->counter, __ATOMIC_ACQUIRE);
}
#endif
#ifndef _UKSHIM_ROUNDUP_POW2
#define _UKSHIM_ROUNDUP_POW2
static inline unsigned long roundup_pow_of_two(unsigned long n)
{
	if (n <= 1UL)
		return 1UL;
	return 1UL << (BITS_PER_LONG - (unsigned int)__builtin_clzl(n - 1UL));
}
#endif


#ifndef EXPORT_TRACEPOINT_SYMBOL
#define EXPORT_TRACEPOINT_SYMBOL(name)
#endif
#ifndef _UKSHIM_LOCK_CLASS_KEY_DEFINED
#define _UKSHIM_LOCK_CLASS_KEY_DEFINED
struct lock_class_key { int dummy; };
#define lockdep_set_class(l, k) do { (void)(l); (void)(k); } while (0)
#endif
#ifndef _UKSHIM_LIST_REPLACE_DEFINED
#define _UKSHIM_LIST_REPLACE_DEFINED
static inline void list_replace(struct list_head *old, struct list_head *new_head)
{
	new_head->next = old->next;
	new_head->next->prev = new_head;
	new_head->prev = old->prev;
	new_head->prev->next = new_head;
}
#endif


#ifndef kmalloc_objs
#define kmalloc_objs(obj, nr, ...) kmalloc_array((nr), sizeof(obj), GFP_KERNEL)
#endif
#ifndef ns_to_ktime
static inline ktime_t ns_to_ktime(u64 ns) { return (ktime_t)ns; }
#endif
#ifndef ktime_after
static inline bool ktime_after(const ktime_t cmp1, const ktime_t cmp2) { return cmp1 > cmp2; }
#endif


#ifndef subsys_initcall
#define subsys_initcall(fn) \
	__attribute__((constructor)) static void __ukshim_subsys_init_##fn(void) { (void)fn(); }
#endif
#ifndef unrcu_pointer
#define unrcu_pointer(p) (p)
#endif
#ifndef RCU_INITIALIZER
#define RCU_INITIALIZER(p) (p)
#endif


#ifndef _UKSHIM_DRM_SCHED_HELPERS
#define _UKSHIM_DRM_SCHED_HELPERS
#include <linux/rbtree_types.h>
typedef atomic64_t atomic_long_t;
#define ATOMIC_LONG_INIT(i) ATOMIC64_INIT(i)
static inline long atomic_long_read(const atomic_long_t *v) { return (long)atomic64_read(v); }
static inline void atomic_long_set(atomic_long_t *v, long i) { atomic64_set(v, (s64)i); }
static inline long atomic_long_inc_return(atomic_long_t *v) { return (long)atomic64_inc_return(v); }
static inline void atomic_long_inc(atomic_long_t *v) { (void)atomic64_inc_return(v); }
static inline void atomic_long_dec(atomic_long_t *v) { (void)__atomic_sub_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
static inline long atomic_long_xchg(atomic_long_t *v, long new_val) { return (long)__atomic_exchange_n(&v->counter, (s64)new_val, __ATOMIC_SEQ_CST); }
static inline long atomic_long_cmpxchg(atomic_long_t *v, long old, long new_val) {
	s64 expected = (s64)old;
	__atomic_compare_exchange_n(&v->counter, &expected, (s64)new_val, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
	return (long)expected;
}
#ifndef PF_EXITING
#define PF_EXITING 0x00000004U
#endif
#ifndef SIGKILL
#define SIGKILL 9
#endif
#ifndef SLAB_HWCACHE_ALIGN
#define SLAB_HWCACHE_ALIGN 0U
#endif
#ifndef KMEM_CACHE
#define KMEM_CACHE(__struct, __flags) kmem_cache_create(#__struct, (unsigned int)sizeof(struct __struct), 0, (__flags), NULL)
#endif

#ifndef list_for_each_entry_safe_reverse
#define list_for_each_entry_safe_reverse(pos, n, head, member) \
	for (pos = list_last_entry(head, typeof(*pos), member), \
	     n = list_prev_entry(pos, member); \
	     &pos->member != (head); \
	     pos = n, n = list_prev_entry(n, member))
#endif
#ifndef _UKSHIM_SYSTEM_WQ_DECL
#define _UKSHIM_SYSTEM_WQ_DECL
extern struct workqueue_struct *system_wq;
#endif
#ifndef system_percpu_wq
#define system_percpu_wq system_wq
#endif
#ifndef module_init
#define module_init(fn) __attribute__((constructor)) static void __ukshim_mod_init_##fn(void) { (void)fn(); }
#endif
#ifndef module_exit
#define module_exit(fn)
#endif
#ifndef list_for_each_entry_from
#define list_for_each_entry_from(pos, head, member) \
	for (; &pos->member != (head); pos = list_next_entry(pos, member))
#endif
#ifndef list_for_each_entry_continue_reverse
#define list_for_each_entry_continue_reverse(pos, head, member) \
	for (pos = list_prev_entry(pos, member); &pos->member != (head); pos = list_prev_entry(pos, member))
#endif
#ifndef list_prev_entry
#define list_prev_entry(pos, member) list_entry((pos)->member.prev, typeof(*(pos)), member)
#endif
#endif


#ifndef smp_mb__after_atomic
#define smp_mb__after_atomic() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#endif
#ifndef smp_mb__before_atomic
#define smp_mb__before_atomic() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#endif
#ifndef BUILD_BUG_ON_NOT_POWER_OF_2
#define BUILD_BUG_ON_NOT_POWER_OF_2(n) do { (void)(n); } while (0)
#endif
#ifndef ktime_to_us
static inline s64 ktime_to_us(const ktime_t kt) { return ktime_to_ns(kt) / 1000LL; }
#endif
#ifndef schedule_work
static inline bool schedule_work(struct work_struct *work) { return queue_work(system_wq, work); }
#endif
#ifndef wait_event_killable
#define wait_event_killable(wq, cond) wait_event_interruptible(wq, cond)
#endif
#ifndef RB_CLEAR_NODE
#define RB_CLEAR_NODE(node) ((node)->__rb_parent_color = (unsigned long)(node))
#endif


#ifndef _UKSHIM_DRM_SCHED_LINK_HELPERS
#define _UKSHIM_DRM_SCHED_LINK_HELPERS
#ifndef smp_store_release
#define smp_store_release(p, v) do { __atomic_store_n((p), (v), __ATOMIC_RELEASE); } while (0)
#endif
#ifndef smp_load_acquire
#define smp_load_acquire(p) __atomic_load_n((p), __ATOMIC_ACQUIRE)
#endif
#ifndef ktime_before
static inline bool ktime_before(const ktime_t cmp1, const ktime_t cmp2) { return cmp1 < cmp2; }
#endif
#ifndef us_to_ktime
static inline ktime_t us_to_ktime(u64 us) { return (ktime_t)(us * 1000ULL); }
#endif
#ifndef ktime_add_ns
static inline ktime_t ktime_set(const s64 secs, const unsigned long nsecs)
{
	return secs * 1000000000LL + (s64)nsecs;
}
static inline ssize_t strscpy(char *dest, const char *src, size_t count)
{
	if (count == 0)
		return -E2BIG;
	size_t len = strlen(src);
	if (len >= count) {
		memcpy(dest, src, count - 1);
		dest[count - 1] = '\0';
		return -E2BIG;
	}
	memcpy(dest, src, len + 1);
	return (ssize_t)len;
}
static inline ktime_t ktime_add_ns(const ktime_t kt, u64 nsec) { return (ktime_t)(kt + (s64)nsec); }
#endif
#ifndef reinit_completion
static inline void reinit_completion(struct completion *x)
{
	__atomic_store_n(&x->done, 0U, __ATOMIC_RELEASE);
}
#endif
#ifndef wait_event_interruptible
#define wait_event_interruptible(wq, cond) ({ (void)wait_event_timeout((wq), (cond), MAX_SCHEDULE_TIMEOUT); 0; })
#endif
#ifndef dev_WARN
#define dev_WARN(dev, fmt, ...) do { (void)(dev); fprintf(stderr, "[dev WARN] " fmt, ##__VA_ARGS__); } while (0)
#endif
#ifndef DRM_WARN
#define DRM_WARN(fmt, ...) fprintf(stderr, "[drm WARN] " fmt, ##__VA_ARGS__)
#endif
#ifndef DRM_ERROR
#define DRM_ERROR(fmt, ...) fprintf(stderr, "[drm ERR] " fmt, ##__VA_ARGS__)
#endif
#endif


static inline u64 nsecs_to_jiffies64(u64 n)
{
	u64 ns_per_jiffy = 1000000000ULL / (u64)HZ;
	return (n + ns_per_jiffy - 1ULL) / ns_per_jiffy;
}
#ifndef lockdep_assert_none_held_once
#define lockdep_assert_none_held_once() do { } while (0)
#endif

#ifndef ARCH_DMA_MINALIGN
#define ARCH_DMA_MINALIGN 64
#endif
#ifndef __malloc
#define __malloc __attribute__((__malloc__))
#endif
#include <malloc.h>
static inline void *kmalloc_node_track_caller(size_t size, gfp_t flags, int node)
{
	(void)node;
	return ukshim_kmalloc(size, flags);
}
static inline size_t ksize(const void *objp)
{
	return objp ? malloc_usable_size((void *)objp) : 0;
}

#endif /* UKSHIM_BASE_H */


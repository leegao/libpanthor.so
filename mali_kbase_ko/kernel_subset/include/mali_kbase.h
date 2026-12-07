#ifndef _MALI_KBASE_UKSHIM_H_
#define _MALI_KBASE_UKSHIM_H_

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>
#include <gpu/arm/midgard/mali_gpu_props.h>
#include <gpu/arm/midgard/gpu/mali_kbase_gpu_coherency.h>
#ifndef GPU_ASN_HASH_COUNT
#define GPU_ASN_HASH_COUNT 3U
#endif
#include <mali_kbase_gpuprops_types.h>

#include <linux/types.h>
typedef u64 dma_addr_t;


#ifndef IS_ENABLED
#define IS_ENABLED(x) 0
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
#ifndef U32_MAX
#define U32_MAX ((u32)~0U)
#endif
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
#ifndef PAGE_SHIFT
#define PAGE_SHIFT 12U
#endif
#ifndef PAGE_SIZE
#define PAGE_SIZE (1UL << PAGE_SHIFT)
#endif
#ifndef GFP_KERNEL
#define GFP_KERNEL 0
#endif
#ifndef MALI_USE_CSF
#define MALI_USE_CSF 1
#endif
#ifndef CONFIG_MALI_NO_MALI
#define CONFIG_MALI_NO_MALI 0
#endif

typedef struct { volatile int counter; } atomic_t;
static inline int atomic_read(const atomic_t *v) { return __atomic_load_n(&v->counter, __ATOMIC_SEQ_CST); }
static inline void atomic_set(atomic_t *v, int i) { __atomic_store_n(&v->counter, i, __ATOMIC_SEQ_CST); }
static inline void atomic_inc(atomic_t *v) { __atomic_add_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }
static inline void atomic_dec(atomic_t *v) { __atomic_sub_fetch(&v->counter, 1, __ATOMIC_SEQ_CST); }

static inline void *kzalloc(size_t sz, int gfp) { (void)gfp; return calloc(1, sz); }
static inline void kfree(const void *p) { free((void *)p); }
static inline unsigned long hweight64(u64 w) { return (unsigned long)__builtin_popcountll(w); }
static inline unsigned long hweight32(u32 w) { return (unsigned long)__builtin_popcount(w); }

#define CSTD_UNUSED(x) ((void)(x))
#define KBASE_EXPORT_TEST_API(fn)
#define KBASE_DEBUG_ASSERT(cond) do { (void)(cond); } while (0)
#define KBASE_REG_CPU_CACHED (1U << 2)
#define KBASE_REG_GPU_CACHED (1U << 3)
#define KBASE_L2_SLICE_HASH_COUNT 3U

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

struct kbase_device {
	struct device *dev;
	struct device dev_storage;
	struct clk *clocks[2];
	unsigned int nr_clocks;
	struct kbase_gpu_props gpu_props;
	struct kbase_disjoint_event disjoint_event;
	struct { atomic_t active_count; } pm;
	u8 l2_size_override;
	u8 l2_hash_override;
	u32 l2_hash_values[KBASE_L2_SLICE_HASH_COUNT];
	bool l2_hash_values_override;
	u64 current_gpu_coherency_mode;
	u32 system_coherency;
	bool gpu_props_init_done;
	unsigned long hw_issues_mask[8];
	unsigned long hw_features_mask[8];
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

static inline u64 kbase_totalram_pages(void)
{
	return (4ULL * 1024ULL * 1024ULL * 1024ULL) >> PAGE_SHIFT;
}

#endif /* _MALI_KBASE_UKSHIM_H_ */

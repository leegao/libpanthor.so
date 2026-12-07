#ifndef _MALI_KBASE_UKSHIM_H_
#define _MALI_KBASE_UKSHIM_H_

#include <stddef.h>
#include <stdint.h>
#include <unistd.h>
#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>

typedef uint32_t u32;
typedef uint64_t dma_addr_t;

enum dma_data_direction {
	DMA_BIDIRECTIONAL = 0,
	DMA_TO_DEVICE = 1,
	DMA_FROM_DEVICE = 2,
	DMA_NONE = 3,
};

struct device;
struct kbase_device {
	struct device *dev;
};

#define CSTD_UNUSED(x) ((void)(x))
#define KBASE_EXPORT_TEST_API(fn)
#define KBASE_REG_CPU_CACHED (1U << 2)
#define KBASE_REG_GPU_CACHED (1U << 3)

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

#endif /* _MALI_KBASE_UKSHIM_H_ */

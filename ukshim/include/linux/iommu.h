#ifndef _UKSHIM_LINUX_IOMMU_H
#define _UKSHIM_LINUX_IOMMU_H
#include "linux/ukshim_base.h"

#define IOMMU_READ      (1 << 0)
#define IOMMU_WRITE     (1 << 1)
#define IOMMU_CACHE     (1 << 2)
#define IOMMU_NOEXEC    (1 << 3)
#define IOMMU_MMIO      (1 << 4)
#define IOMMU_PRIV      (1 << 5)

struct iommu_iotlb_gather {
	unsigned long start;
	unsigned long end;
	size_t pgsize;
	struct list_head freelist;
	bool queued;
};
static inline bool iommu_iotlb_gather_queued(struct iommu_iotlb_gather *gather) { return gather && gather->queued; }

#define IOMMU_DIRTY_NO_CLEAR (1UL << 0)
struct iommu_dirty_bitmap {
	int unused;
};
struct iommu_pages_list {
	struct list_head pages;
};
static inline void iommu_dirty_bitmap_record(struct iommu_dirty_bitmap *dirty,
					     unsigned long iova, size_t size)
{
	(void)dirty; (void)iova; (void)size;
}

#endif

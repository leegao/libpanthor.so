#ifndef _KBASE_SHIM_LINUX_DMA_MAPPING_H_
#define _KBASE_SHIM_LINUX_DMA_MAPPING_H_

#include <mali_kbase.h>

#ifndef _KBASE_SHIM_SCATTERLIST_DEFINED
#define _KBASE_SHIM_SCATTERLIST_DEFINED

struct scatterlist {
	unsigned long page_link;
	unsigned int offset;
	unsigned int length;
	dma_addr_t dma_address;
	unsigned int dma_length;
	struct page *page_ptr;
};

struct sg_table {
	struct scatterlist *sgl;
	unsigned int nents;
	unsigned int orig_nents;
};

static inline struct page *sg_page(const struct scatterlist *sg)
{
	return sg ? sg->page_ptr : NULL;
}

static inline dma_addr_t sg_dma_address(const struct scatterlist *sg)
{
	return sg ? sg->dma_address : 0;
}

static inline unsigned int sg_dma_len(const struct scatterlist *sg)
{
	return sg ? (sg->dma_length ? sg->dma_length : sg->length) : 0;
}

static inline struct scatterlist *sg_next(struct scatterlist *sg)
{
	return sg ? (sg + 1) : NULL;
}

static inline void sg_set_page(struct scatterlist *sg, struct page *page,
			       unsigned int len, unsigned int offset)
{
	if (!sg)
		return;
	sg->page_ptr = page;
	sg->page_link = (unsigned long)page;
	sg->length = len;
	sg->dma_length = len;
	sg->offset = offset;
	sg->dma_address = page ? (dma_addr_t)page->phys_addr + offset : 0;
}

#define for_each_sg(sglist, sg, nr, __i) \
	for (__i = 0, sg = (sglist); __i < (nr); __i++, sg = sg_next(sg))

#define for_each_sgtable_sg(sgt, sg, i) \
	for_each_sg((sgt)->sgl, sg, (sgt)->orig_nents, i)

#define for_each_sgtable_dma_sg(sgt, sg, i) \
	for_each_sg((sgt)->sgl, sg, (sgt)->nents, i)

int sg_alloc_table(struct sg_table *table, unsigned int nents, gfp_t gfp_mask);
int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages,
			      unsigned int n_pages, unsigned int offset,
			      unsigned long size, gfp_t gfp_mask);
void sg_free_table(struct sg_table *table);

#endif /* _KBASE_SHIM_SCATTERLIST_DEFINED */

int dma_map_sgtable(struct device *dev, struct sg_table *sgt,
		    enum dma_data_direction dir, unsigned long attrs);
void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt,
		       enum dma_data_direction dir, unsigned long attrs);

static inline int dma_map_sg_attrs(struct device *dev, struct scatterlist *sg,
				   int nents, enum dma_data_direction dir,
				   unsigned long attrs)
{
	(void)dev; (void)sg; (void)dir; (void)attrs;
	return nents;
}

static inline void dma_unmap_sg_attrs(struct device *dev, struct scatterlist *sg,
				      int nents, enum dma_data_direction dir,
				      unsigned long attrs)
{
	(void)dev; (void)sg; (void)nents; (void)dir; (void)attrs;
}

static inline void dma_sync_sg_for_cpu(struct device *dev, struct scatterlist *sg,
				       int nelems, enum dma_data_direction dir)
{
	(void)dev; (void)sg; (void)nelems; (void)dir;
}

static inline void dma_sync_sg_for_device(struct device *dev, struct scatterlist *sg,
					  int nelems, enum dma_data_direction dir)
{
	(void)dev; (void)sg; (void)nelems; (void)dir;
}

#ifndef _KBASE_SHIM_DMA_SYNC_SINGLE_DEV
#define _KBASE_SHIM_DMA_SYNC_SINGLE_DEV
static inline void dma_sync_single_for_cpu(struct device *dev, dma_addr_t addr,
					   size_t size, enum dma_data_direction dir)
{
	(void)dev; (void)addr; (void)size; (void)dir;
}

static inline void dma_sync_single_for_device(struct device *dev, dma_addr_t addr,
					      size_t size, enum dma_data_direction dir)
{
	(void)dev; (void)addr; (void)size; (void)dir;
}

#endif /* _KBASE_SHIM_DMA_SYNC_SINGLE_DEV */
static inline int dma_set_mask_and_coherent(struct device *dev, u64 mask)
{
	(void)dev; (void)mask;
	return 0;
}

static inline int dma_set_mask(struct device *dev, u64 mask)
{
	(void)dev; (void)mask;
	return 0;
}

static inline int dma_set_coherent_mask(struct device *dev, u64 mask)
{
	(void)dev; (void)mask;
	return 0;
}

#define DMA_ATTR_SKIP_CPU_SYNC (1UL << 5)

#endif /* _KBASE_SHIM_LINUX_DMA_MAPPING_H_ */

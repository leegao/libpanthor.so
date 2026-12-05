#ifndef _UKSHIM_LINUX_SCATTERLIST_H
#define _UKSHIM_LINUX_SCATTERLIST_H
#include "linux/ukshim_base.h"

struct scatterlist {
	unsigned long page_link;
	unsigned int offset;
	unsigned int length;
	dma_addr_t dma_address;
};

struct sg_table {
	struct scatterlist *sgl;
	unsigned int nents;
	unsigned int orig_nents;
};

static inline dma_addr_t sg_dma_address(const struct scatterlist *sg) { return sg->dma_address; }
static inline unsigned int sg_dma_len(const struct scatterlist *sg) { return sg->length; }

#define for_each_sgtable_dma_sg(sgt, sg, i) \
	for ((i) = 0, (sg) = (sgt)->sgl; (i) < (sgt)->nents; (i)++, (sg)++)

void sg_free_table(struct sg_table *table);
int dma_map_sgtable(struct device *dev, struct sg_table *sgt,
		    enum dma_data_direction dir, unsigned long attrs);
void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt,
		       enum dma_data_direction dir, unsigned long attrs);
#endif

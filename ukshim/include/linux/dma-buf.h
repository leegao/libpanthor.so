/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_DMA_BUF_H
#define _UKSHIM_LINUX_DMA_BUF_H

#include "linux/ukshim_base.h"
#include "linux/dma-resv.h"
#include "linux/scatterlist.h"
#include "linux/iosys-map.h"

struct dma_buf;
struct dma_buf_attachment;
struct vm_area_struct;

struct dma_buf_ops {
	bool cache_sgt_mapping;
	int (*attach)(struct dma_buf *, struct dma_buf_attachment *);
	void (*detach)(struct dma_buf *, struct dma_buf_attachment *);
	int (*pin)(struct dma_buf_attachment *attach);
	void (*unpin)(struct dma_buf_attachment *attach);
	struct sg_table *(*map_dma_buf)(struct dma_buf_attachment *,
					enum dma_data_direction);
	void (*unmap_dma_buf)(struct dma_buf_attachment *,
			      struct sg_table *,
			      enum dma_data_direction);
	void (*release)(struct dma_buf *);
	int (*begin_cpu_access)(struct dma_buf *, enum dma_data_direction);
	int (*end_cpu_access)(struct dma_buf *, enum dma_data_direction);
	int (*mmap)(struct dma_buf *, struct vm_area_struct *vma);
	int (*vmap)(struct dma_buf *, struct iosys_map *map);
	void (*vunmap)(struct dma_buf *, struct iosys_map *map);
};

struct dma_buf_export_info {
	const char *exp_name;
	struct module *owner;
	const struct dma_buf_ops *ops;
	size_t size;
	int flags;
	struct dma_resv *resv;
	void *priv;
};

#define DEFINE_DMA_BUF_EXPORT_INFO(name) \
	struct dma_buf_export_info name = { .exp_name = #name, .owner = THIS_MODULE }

struct dma_buf {
	size_t size;
	struct file *file;
	struct list_head attachments;
	const struct dma_buf_ops *ops;
	struct dma_resv *resv;
	void *priv;
};

struct dma_buf_attachment {
	struct dma_buf *dmabuf;
	struct device *dev;
	struct list_head node;
	struct sg_table *sgt;
	enum dma_data_direction dir;
	void *priv;
};

static inline int dma_buf_vmap(struct dma_buf *dmabuf, struct iosys_map *map)
{
	if (!dmabuf || !dmabuf->ops || !dmabuf->ops->vmap)
		return -EINVAL;
	return dmabuf->ops->vmap(dmabuf, map);
}

static inline void dma_buf_vunmap(struct dma_buf *dmabuf, struct iosys_map *map)
{
	if (dmabuf && dmabuf->ops && dmabuf->ops->vunmap)
		dmabuf->ops->vunmap(dmabuf, map);
}

static inline int dma_buf_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma,
			       unsigned long pgoff)
{
	(void)pgoff;
	if (!dmabuf || !dmabuf->ops || !dmabuf->ops->mmap)
		return -EINVAL;
	return dmabuf->ops->mmap(dmabuf, vma);
}

#endif /* _UKSHIM_LINUX_DMA_BUF_H */

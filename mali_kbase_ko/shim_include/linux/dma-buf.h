#ifndef _KBASE_SHIM_LINUX_DMA_BUF_H_
#define _KBASE_SHIM_LINUX_DMA_BUF_H_

#include <mali_kbase.h>
#include <linux/dma-mapping.h>

#ifndef DMA_BUF_SYNC_READ
#define DMA_BUF_SYNC_READ  (1 << 0)
#define DMA_BUF_SYNC_WRITE (2 << 0)
#define DMA_BUF_SYNC_RW    (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE)
#define DMA_BUF_SYNC_START (0 << 2)
#define DMA_BUF_SYNC_END   (1 << 2)
#endif

struct dma_buf;
struct dma_buf_attachment;

struct dma_buf_ops {
	int (*attach)(struct dma_buf *, struct dma_buf_attachment *);
	void (*detach)(struct dma_buf *, struct dma_buf_attachment *);
	struct sg_table *(*map_dma_buf)(struct dma_buf_attachment *, enum dma_data_direction);
	void (*unmap_dma_buf)(struct dma_buf_attachment *, struct sg_table *, enum dma_data_direction);
	void (*release)(struct dma_buf *);
	int (*begin_cpu_access)(struct dma_buf *, enum dma_data_direction);
	int (*end_cpu_access)(struct dma_buf *, enum dma_data_direction);
	int (*mmap)(struct dma_buf *, struct vm_area_struct *vma);
};

struct dma_buf {
	size_t size;
	struct file *file;
	const struct dma_buf_ops *ops;
	void *priv;
	int fd;
	int memfd;
	unsigned long st_dev;
	unsigned long st_ino;
	void *virt_base;
	struct page *ext_pages;
	uint64_t ext_gpa;
	struct page **pages;
	size_t nr_pages;
	uint64_t sync_count;
	atomic_t refcount;
};

struct dma_buf_attachment {
	struct dma_buf *dmabuf;
	struct device *dev;
	struct sg_table *sgt;
	enum dma_data_direction dir;
	void *priv;
};

/* Runtime-implemented dma-buf UMM shims backed by ukshim_phys_arena + memfd */
int kbase_ko_dmabuf_create_memfd(size_t size);
struct dma_buf *dma_buf_get(int fd);
void dma_buf_put(struct dma_buf *dmabuf);
struct dma_buf_attachment *dma_buf_attach(struct dma_buf *dmabuf, struct device *dev);
void dma_buf_detach(struct dma_buf *dmabuf, struct dma_buf_attachment *attach);
struct sg_table *dma_buf_map_attachment(struct dma_buf_attachment *attach,
					enum dma_data_direction direction);
void dma_buf_unmap_attachment(struct dma_buf_attachment *attach,
			      struct sg_table *sg_table,
			      enum dma_data_direction direction);
int dma_buf_begin_cpu_access(struct dma_buf *dmabuf, enum dma_data_direction direction);
int dma_buf_end_cpu_access(struct dma_buf *dmabuf, enum dma_data_direction direction);
int dma_buf_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma, unsigned long pgoff);
void get_dma_buf(struct dma_buf *dmabuf);
int kbase_ko_dmabuf_ioctl(int fd, unsigned long req, void *arg);
void kbase_ko_dmabuf_notify_close(int fd);

#endif /* _KBASE_SHIM_LINUX_DMA_BUF_H_ */

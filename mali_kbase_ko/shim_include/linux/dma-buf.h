#ifndef _KBASE_SHIM_LINUX_DMA_BUF_H_
#define _KBASE_SHIM_LINUX_DMA_BUF_H_
#include <mali_kbase.h>
struct dma_buf { size_t size; void *priv; };
struct dma_buf_attachment { struct dma_buf *dmabuf; struct device *dev; };
#endif

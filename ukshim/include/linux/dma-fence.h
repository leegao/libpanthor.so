/* SPDX-License-Identifier: MIT */
/*
 * Faithful userspace `dma_fence` shim with real refcounting, async callback
 * dispatch, and `pthread_cond` timed waits.
 */
#ifndef _UKSHIM_LINUX_DMA_FENCE_H
#define _UKSHIM_LINUX_DMA_FENCE_H

#include "linux/ukshim_base.h"

struct dma_fence;
struct dma_fence_cb;

typedef void (*dma_fence_func_t)(struct dma_fence *fence, struct dma_fence_cb *cb);

struct dma_fence_cb {
	struct list_head node;
	dma_fence_func_t func;
};

struct dma_fence_ops {
	const char *(*get_driver_name)(struct dma_fence *fence);
	const char *(*get_timeline_name)(struct dma_fence *fence);
	bool (*enable_signaling)(struct dma_fence *fence);
	bool (*signaled)(struct dma_fence *fence);
	void (*release)(struct dma_fence *fence);
};

#define DMA_FENCE_FLAG_SIGNALED_BIT 0
#define DMA_FENCE_FLAG_TIMESTAMP_BIT 1
#define DMA_FENCE_FLAG_ENABLE_SIGNAL_BIT 2

struct dma_fence {
	spinlock_t *lock;
	const struct dma_fence_ops *ops;
	struct list_head cb_list;
	u64 context;
	u64 seqno;
	unsigned long flags;
	struct kref refcount;
	int error;
	ktime_t timestamp;
	wait_queue_head_t waitq;
};

u64 dma_fence_context_alloc(unsigned num);
void dma_fence_init(struct dma_fence *fence, const struct dma_fence_ops *ops,
		    spinlock_t *lock, u64 context, u64 seqno);
struct dma_fence *dma_fence_get(struct dma_fence *fence);
void dma_fence_put(struct dma_fence *fence);
int dma_fence_signal(struct dma_fence *fence);
int dma_fence_signal_locked(struct dma_fence *fence);
bool dma_fence_is_signaled(struct dma_fence *fence);
int dma_fence_add_callback(struct dma_fence *fence, struct dma_fence_cb *cb,
			   dma_fence_func_t func);
long dma_fence_wait_timeout(struct dma_fence *fence, bool intr, long timeout);
void dma_fence_set_error(struct dma_fence *fence, int error);
void dma_fence_free(struct dma_fence *fence);
struct dma_fence *dma_fence_get_stub(void);

#endif /* _UKSHIM_LINUX_DMA_FENCE_H */

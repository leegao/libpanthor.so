/* SPDX-License-Identifier: MIT */
#include "linux/dma-fence.h"

#include <pthread.h>

static atomic64_t g_fence_ctx_counter = { 1 };
static spinlock_t g_stub_fence_lock;
static struct dma_fence g_stub_fence;
static pthread_once_t g_stub_fence_once = PTHREAD_ONCE_INIT;

static const char *stub_get_name(struct dma_fence *f) { (void)f; return "stub"; }
static const struct dma_fence_ops g_stub_ops = {
	.get_driver_name = stub_get_name,
	.get_timeline_name = stub_get_name,
};

static void stub_fence_init_once(void)
{
	spin_lock_init(&g_stub_fence_lock);
	dma_fence_init(&g_stub_fence, &g_stub_ops, &g_stub_fence_lock, 0, 0, 0);
	dma_fence_signal(&g_stub_fence);
}

u64 dma_fence_context_alloc(unsigned num)
{
	return (u64)__atomic_fetch_add(&g_fence_ctx_counter.counter, (s64)num, __ATOMIC_SEQ_CST);
}

void dma_fence_init(struct dma_fence *fence, const struct dma_fence_ops *ops,
		    spinlock_t *lock, u64 context, u64 seqno,
		    unsigned long flags)
{
	memset(fence, 0, sizeof(*fence));
	fence->ops = ops;
	fence->lock = lock;
	fence->context = context;
	fence->seqno = seqno;
	fence->flags = flags;
	kref_init(&fence->refcount);
	INIT_LIST_HEAD(&fence->cb_list);
	init_waitqueue_head(&fence->waitq);
}

struct dma_fence *dma_fence_get(struct dma_fence *fence)
{
	if (fence)
		kref_get(&fence->refcount);
	return fence;
}

static void dma_fence_release_kref(struct kref *kref)
{
	struct dma_fence *fence = container_of(kref, struct dma_fence, refcount);
	if (fence->ops && fence->ops->release)
		fence->ops->release(fence);
	else
		kfree(fence);
}

void dma_fence_put(struct dma_fence *fence)
{
	if (fence)
		kref_put(&fence->refcount, dma_fence_release_kref);
}

int dma_fence_signal_locked(struct dma_fence *fence)
{
	if (!fence)
		return -EINVAL;
	if (test_and_set_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &fence->flags))
		return -EINVAL;
	fence->timestamp = ktime_get();
	set_bit(DMA_FENCE_FLAG_TIMESTAMP_BIT, &fence->flags);

	struct dma_fence_cb *cb, *tmp;
	list_for_each_entry_safe(cb, tmp, &fence->cb_list, node) {
		list_del_init(&cb->node);
		cb->func(fence, cb);
	}
	wake_up_all(&fence->waitq);
	return 0;
}

int dma_fence_signal(struct dma_fence *fence)
{
	if (!fence)
		return -EINVAL;
	int ret;
	if (fence->lock)
		spin_lock(fence->lock);
	ret = dma_fence_signal_locked(fence);
	if (fence->lock)
		spin_unlock(fence->lock);
	return ret;
}

bool dma_fence_is_signaled_locked(struct dma_fence *fence)
{
	if (!fence)
		return true;
	if (test_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &fence->flags))
		return true;
	if (fence->ops && fence->ops->signaled && fence->ops->signaled(fence)) {
		dma_fence_signal_locked(fence);
		return true;
	}
	return false;
}

bool dma_fence_is_signaled(struct dma_fence *fence)
{
	if (!fence)
		return true;
	if (test_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &fence->flags))
		return true;
	if (fence->ops && fence->ops->signaled && fence->ops->signaled(fence)) {
		dma_fence_signal(fence);
		return true;
	}
	return false;
}

int dma_fence_add_callback(struct dma_fence *fence, struct dma_fence_cb *cb,
			   dma_fence_func_t func)
{
	if (!fence || !cb || !func)
		return -EINVAL;
	if (fence->lock)
		spin_lock(fence->lock);
	if (dma_fence_is_signaled_locked(fence)) {
		if (fence->lock)
			spin_unlock(fence->lock);
		return -ENOENT;
	}
	cb->func = func;
	list_add_tail(&cb->node, &fence->cb_list);
	if (fence->lock)
		spin_unlock(fence->lock);
	return 0;
}

bool dma_fence_remove_callback(struct dma_fence *fence, struct dma_fence_cb *cb)
{
	if (!fence || !cb)
		return false;
	bool ret = false;
	if (fence->lock)
		spin_lock(fence->lock);
	if (!list_empty(&cb->node)) {
		list_del_init(&cb->node);
		ret = true;
	}
	if (fence->lock)
		spin_unlock(fence->lock);
	return ret;
}

long dma_fence_wait_timeout(struct dma_fence *fence, bool intr, long timeout)
{
	(void)intr;
	if (!fence || dma_fence_is_signaled(fence))
		return timeout > 0 ? timeout : 1;
	if (timeout == 0)
		return 0;
	long rem = wait_event_timeout(fence->waitq, dma_fence_is_signaled(fence),
				      (unsigned long)timeout);
	return rem;
}

void dma_fence_set_error(struct dma_fence *fence, int error)
{
	if (fence)
		fence->error = error;
}

void dma_fence_free(struct dma_fence *fence)
{
	kfree(fence);
}

struct dma_fence *dma_fence_get_stub(void)
{
	pthread_once(&g_stub_fence_once, stub_fence_init_once);
	return dma_fence_get(&g_stub_fence);
}

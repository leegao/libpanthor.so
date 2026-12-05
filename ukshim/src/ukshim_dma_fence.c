/* SPDX-License-Identifier: MIT */
#include "linux/dma-fence.h"

static atomic64_t g_fence_ctx_counter = { 1 };
static spinlock_t g_stub_fence_lock;
static struct dma_fence g_stub_fence;
static bool g_stub_fence_inited = false;

static const char *stub_get_name(struct dma_fence *f) { (void)f; return "stub"; }
static const struct dma_fence_ops g_stub_ops = {
	.get_driver_name = stub_get_name,
	.get_timeline_name = stub_get_name,
};

u64 dma_fence_context_alloc(unsigned num)
{
	return (u64)__atomic_fetch_add(&g_fence_ctx_counter.counter, (s64)num, __ATOMIC_SEQ_CST);
}

void dma_fence_init(struct dma_fence *fence, const struct dma_fence_ops *ops,
		    spinlock_t *lock, u64 context, u64 seqno)
{
	memset(fence, 0, sizeof(*fence));
	fence->ops = ops;
	fence->lock = lock;
	fence->context = context;
	fence->seqno = seqno;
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
	if (test_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &fence->flags))
		return -EINVAL;
	set_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &fence->flags);
	fence->timestamp = ktime_get();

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

bool dma_fence_is_signaled(struct dma_fence *fence)
{
	if (!fence)
		return true;
	return test_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &fence->flags);
}

int dma_fence_add_callback(struct dma_fence *fence, struct dma_fence_cb *cb,
			   dma_fence_func_t func)
{
	if (!fence || !cb || !func)
		return -EINVAL;
	if (fence->lock)
		spin_lock(fence->lock);
	if (test_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &fence->flags)) {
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

long dma_fence_wait_timeout(struct dma_fence *fence, bool intr, long timeout)
{
	(void)intr;
	if (!fence || dma_fence_is_signaled(fence))
		return timeout > 0 ? timeout : 1;
	long rem = wait_event_timeout(fence->waitq, dma_fence_is_signaled(fence),
				      (unsigned long)(timeout > 0 ? timeout : 1));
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
	if (!g_stub_fence_inited) {
		spin_lock_init(&g_stub_fence_lock);
		dma_fence_init(&g_stub_fence, &g_stub_ops, &g_stub_fence_lock, 0, 0);
		dma_fence_signal(&g_stub_fence);
		g_stub_fence_inited = true;
	}
	return dma_fence_get(&g_stub_fence);
}

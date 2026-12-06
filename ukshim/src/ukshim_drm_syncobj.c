/* SPDX-License-Identifier: MIT */
#include "drm/drm_syncobj.h"

#include <stdlib.h>

static void syncobj_free_kref(struct kref *kref)
{
	struct drm_syncobj *syncobj = container_of(kref, struct drm_syncobj, refcount);
	if (syncobj->fence)
		dma_fence_put(syncobj->fence);
	kfree(syncobj);
}

int drm_syncobj_create(struct drm_syncobj **out_syncobj, uint32_t flags,
		       struct dma_fence *fence)
{
	if (!out_syncobj)
		return -EINVAL;
	struct drm_syncobj *s = (struct drm_syncobj *)kzalloc(sizeof(*s), GFP_KERNEL);
	if (!s)
		return -ENOMEM;
	kref_init(&s->refcount);
	spin_lock_init(&s->lock);
	init_waitqueue_head(&s->waitq);
	if (fence) {
		s->fence = dma_fence_get(fence);
		if (dma_fence_is_signaled(fence)) {
			s->signaled_point = 1;
			s->submitted_point = 1;
		}
	} else if (flags & 1U /* DRM_SYNCOBJ_CREATE_SIGNALED */) {
		s->fence = dma_fence_get_stub();
		s->signaled_point = 1;
		s->submitted_point = 1;
	}
	*out_syncobj = s;
	return 0;
}

void drm_syncobj_get(struct drm_syncobj *syncobj)
{
	if (syncobj)
		kref_get(&syncobj->refcount);
}

void drm_syncobj_put(struct drm_syncobj *syncobj)
{
	if (syncobj)
		kref_put(&syncobj->refcount, syncobj_free_kref);
}

struct drm_syncobj *drm_syncobj_find(struct drm_file *file_private, u32 handle)
{
	if (!file_private || handle == 0)
		return NULL;
	if (!file_private->idrs_inited)
		return NULL;
	struct drm_syncobj *s = (struct drm_syncobj *)xa_load(&file_private->syncobj_idr, handle);
	if (s)
		drm_syncobj_get(s);
	return s;
}

int drm_syncobj_get_handle(struct drm_file *file_private,
			   struct drm_syncobj *syncobj, u32 *handle)
{
	if (!file_private || !syncobj || !handle)
		return -EINVAL;
	if (!file_private->idrs_inited) {
		xa_init_flags(&file_private->object_idr, XA_FLAGS_ALLOC1);
		xa_init_flags(&file_private->syncobj_idr, XA_FLAGS_ALLOC1);
		file_private->idrs_inited = true;
	}
	u32 id = 0;
	int ret = xa_alloc(&file_private->syncobj_idr, &id, syncobj,
			   XA_LIMIT(1, U32_MAX), GFP_KERNEL);
	if (ret)
		return ret;
	drm_syncobj_get(syncobj);
	*handle = id;
	return 0;
}

int drm_syncobj_destroy_handle(struct drm_file *file_private, u32 handle)
{
	if (!file_private || !file_private->idrs_inited || handle == 0)
		return -EINVAL;
	struct drm_syncobj *s = (struct drm_syncobj *)xa_erase(&file_private->syncobj_idr, handle);
	if (!s)
		return -EINVAL;
	drm_syncobj_put(s);
	return 0;
}

struct syncobj_cb_ctx {
	struct dma_fence_cb cb;
	struct drm_syncobj *syncobj;
	u64 point;
};

static void syncobj_fence_signaled_cb(struct dma_fence *fence, struct dma_fence_cb *cb)
{
	(void)fence;
	struct syncobj_cb_ctx *ctx = container_of(cb, struct syncobj_cb_ctx, cb);
	struct drm_syncobj *s = ctx->syncobj;
	spin_lock(&s->lock);
	if (ctx->point > s->signaled_point)
		s->signaled_point = ctx->point;
	wake_up_all(&s->waitq);
	spin_unlock(&s->lock);
	drm_syncobj_put(s);
	kfree(ctx);
}

static void syncobj_attach_fence_cb_locked(struct drm_syncobj *s,
					   struct dma_fence *fence, u64 point)
{
	if (!fence)
		return;
	if (dma_fence_is_signaled(fence)) {
		if (point > s->signaled_point)
			s->signaled_point = point;
		wake_up_all(&s->waitq);
		return;
	}
	struct syncobj_cb_ctx *ctx = (struct syncobj_cb_ctx *)kzalloc(sizeof(*ctx), GFP_KERNEL);
	if (!ctx)
		return;
	drm_syncobj_get(s);
	ctx->syncobj = s;
	ctx->point = point;
	if (dma_fence_add_callback(fence, &ctx->cb, syncobj_fence_signaled_cb) != 0) {
		if (point > s->signaled_point)
			s->signaled_point = point;
		wake_up_all(&s->waitq);
		drm_syncobj_put(s);
		kfree(ctx);
	}
}

void drm_syncobj_replace_fence(struct drm_syncobj *syncobj,
			       struct dma_fence *fence)
{
	if (!syncobj)
		return;
	spin_lock(&syncobj->lock);
	struct dma_fence *old = syncobj->fence;
	syncobj->fence = fence ? dma_fence_get(fence) : NULL;
	if (!fence) {
		syncobj->signaled_point = 0;
		syncobj->submitted_point = 0;
	} else {
		syncobj->submitted_point = syncobj->submitted_point ? syncobj->submitted_point : 1;
		syncobj_attach_fence_cb_locked(syncobj, fence, 1);
	}
	wake_up_all(&syncobj->waitq);
	spin_unlock(&syncobj->lock);
	if (old)
		dma_fence_put(old);
}

void drm_syncobj_add_point(struct drm_syncobj *syncobj,
			   struct dma_fence_chain *chain,
			   struct dma_fence *fence,
			   uint64_t point)
{
	if (chain)
		kfree(chain);
	if (!syncobj)
		return;
	spin_lock(&syncobj->lock);
	syncobj->is_timeline = true;
	if (point > syncobj->submitted_point)
		syncobj->submitted_point = point;
	struct dma_fence *old = syncobj->fence;
	syncobj->fence = fence ? dma_fence_get(fence) : dma_fence_get_stub();
	syncobj_attach_fence_cb_locked(syncobj, syncobj->fence, point);
	wake_up_all(&syncobj->waitq);
	spin_unlock(&syncobj->lock);
	if (old)
		dma_fence_put(old);
}

int drm_syncobj_find_fence(struct drm_file *file_private,
			   u32 handle, u64 point, u64 flags,
			   struct dma_fence **fence)
{
	(void)flags;
	if (!fence)
		return -EINVAL;
	struct drm_syncobj *s = drm_syncobj_find(file_private, handle);
	if (!s)
		return -ENOENT;
	spin_lock(&s->lock);
	struct dma_fence *f = NULL;
	if (point == 0) {
		f = s->fence ? dma_fence_get(s->fence) : NULL;
	} else if (s->signaled_point >= point) {
		f = dma_fence_get_stub();
	} else if (s->fence) {
		f = dma_fence_get(s->fence);
	}
	spin_unlock(&s->lock);
	drm_syncobj_put(s);
	if (!f)
		return -EINVAL;
	*fence = f;
	return 0;
}

static bool syncobj_is_point_ready(struct drm_syncobj *s, u64 point, u32 flags)
{
	bool wait_avail = (flags & (1U << 2) /* DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE */) != 0;
	spin_lock(&s->lock);
	bool ready = false;
	if (point == 0) {
		if (wait_avail)
			ready = (s->fence != NULL || s->submitted_point > 0);
		else
			ready = (s->fence != NULL && dma_fence_is_signaled(s->fence)) ||
				(s->signaled_point > 0);
	} else {
		if (wait_avail)
			ready = (s->submitted_point >= point);
		else
			ready = (s->signaled_point >= point) ||
				(s->submitted_point >= point && s->fence && dma_fence_is_signaled(s->fence));
	}
	spin_unlock(&s->lock);
	return ready;
}

int ukshim_syncobj_wait(struct drm_file *filp, const u32 *handles,
			const u64 *points, u32 count, s64 timeout_nsec,
			u32 flags, u32 *first_signaled)
{
	if (!filp || !handles || count == 0)
		return -EINVAL;
	bool wait_all = (flags & 1U /* DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL */) != 0;

	u64 deadline_ns = 0;
	if (timeout_nsec > 0) {
		/* DRM syncobj timeout_nsec is absolute CLOCK_MONOTONIC nanoseconds */
		deadline_ns = (u64)timeout_nsec;
	}

	for (;;) {
		u32 ready_count = 0;
		for (u32 i = 0; i < count; i++) {
			struct drm_syncobj *s = drm_syncobj_find(filp, handles[i]);
			if (!s)
				return -ENOENT;
			u64 pt = points ? points[i] : 0;
			bool r = syncobj_is_point_ready(s, pt, flags);
			drm_syncobj_put(s);
			if (r) {
				ready_count++;
				if (!wait_all) {
					if (first_signaled)
						*first_signaled = i;
					return 0;
				}
			}
		}
		if (wait_all && ready_count == count) {
			if (first_signaled)
				*first_signaled = 0;
			return 0;
		}
		if (timeout_nsec <= 0)
			return -ETIME;
		u64 now = ukshim_ktime_get_ns();
		if (now >= deadline_ns)
			return -ETIME;
		usleep(200);
	}
}

int ukshim_syncobj_signal(struct drm_file *filp, const u32 *handles,
			  const u64 *points, u32 count)
{
	if (!filp || !handles)
		return -EINVAL;
	for (u32 i = 0; i < count; i++) {
		struct drm_syncobj *s = drm_syncobj_find(filp, handles[i]);
		if (!s)
			return -ENOENT;
		u64 pt = points ? points[i] : 1;
		if (pt == 0)
			pt = 1;
		struct dma_fence *stub = dma_fence_get_stub();
		spin_lock(&s->lock);
		if (pt > s->signaled_point)
			s->signaled_point = pt;
		if (pt > s->submitted_point)
			s->submitted_point = pt;
		if (s->fence)
			dma_fence_put(s->fence);
		s->fence = stub;
		wake_up_all(&s->waitq);
		spin_unlock(&s->lock);
		drm_syncobj_put(s);
	}
	return 0;
}

int ukshim_syncobj_reset(struct drm_file *filp, const u32 *handles, u32 count)
{
	if (!filp || !handles)
		return -EINVAL;
	for (u32 i = 0; i < count; i++) {
		struct drm_syncobj *s = drm_syncobj_find(filp, handles[i]);
		if (!s)
			return -ENOENT;
		drm_syncobj_replace_fence(s, NULL);
		drm_syncobj_put(s);
	}
	return 0;
}

int ukshim_syncobj_query(struct drm_file *filp, const u32 *handles,
			 u64 *points, u32 count, u32 flags)
{
	if (!filp || !handles || !points)
		return -EINVAL;
	bool last_submitted = (flags & 1U /* DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED */) != 0;
	for (u32 i = 0; i < count; i++) {
		struct drm_syncobj *s = drm_syncobj_find(filp, handles[i]);
		if (!s)
			return -ENOENT;
		spin_lock(&s->lock);
		points[i] = last_submitted ? s->submitted_point : s->signaled_point;
		spin_unlock(&s->lock);
		drm_syncobj_put(s);
	}
	return 0;
}

int ukshim_syncobj_transfer(struct drm_file *filp, u32 dst_handle, u64 dst_point,
			    u32 src_handle, u64 src_point, u32 flags)
{
	(void)flags;
	struct drm_syncobj *src = drm_syncobj_find(filp, src_handle);
	struct drm_syncobj *dst = drm_syncobj_find(filp, dst_handle);
	if (!src || !dst) {
		if (src) drm_syncobj_put(src);
		if (dst) drm_syncobj_put(dst);
		return -ENOENT;
	}
	struct dma_fence *f = NULL;
	int ret = drm_syncobj_find_fence(filp, src_handle, src_point, 0, &f);
	if (ret == 0 && f) {
		if (dst_point == 0)
			drm_syncobj_replace_fence(dst, f);
		else
			drm_syncobj_add_point(dst, NULL, f, dst_point);
		dma_fence_put(f);
	} else {
		drm_syncobj_replace_fence(dst, NULL);
	}
	drm_syncobj_put(src);
	drm_syncobj_put(dst);
	return 0;
}

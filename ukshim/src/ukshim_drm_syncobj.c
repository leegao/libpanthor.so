/* SPDX-License-Identifier: MIT */
#include "drm/drm_syncobj.h"

#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <uapi/drm/drm.h>
#include "mali_emu_log.h"

typedef int (*real_open_fn)(const char *, int, ...);
typedef int (*real_ioctl_fn)(int, unsigned long, ...);

static int host_drm_open_raw(void)
{
	if (getenv("PANTHOR_EMU_NO_HOST_SYNCOBJ"))
		return -1;
	real_open_fn fn = (real_open_fn)dlsym(RTLD_NEXT, "open");
	if (!fn)
		return -1;
	for (int idx = 128; idx < 132; idx++) {
		char path[32];
		snprintf(path, sizeof(path), "/dev/dri/renderD%d", idx);
		int fd = fn(path, O_RDWR | O_CLOEXEC);
		if (fd >= 0)
			return fd;
	}
	return -1;
}

static int host_drm_ioctl_raw(int fd, unsigned long req, void *arg)
{
	real_ioctl_fn fn = (real_ioctl_fn)dlsym(RTLD_NEXT, "ioctl");
	if (!fn || fd < 0)
		return -1;
	return fn(fd, req, arg);
}

static void syncobj_mirror_signal_host(struct drm_syncobj *s, u64 point)
{
	if (!s || s->host_drm_fd < 0 || s->host_handle == 0 || point == 0)
		return;
	u32 h = s->host_handle;
	u64 pt = point;
	struct drm_syncobj_timeline_array ta;
	memset(&ta, 0, sizeof(ta));
	ta.handles = (uintptr_t)&h;
	ta.points = (uintptr_t)&pt;
	ta.count_handles = 1;
	int rc = host_drm_ioctl_raw(s->host_drm_fd, DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &ta);
	mali_emu_log_printf(MALI_EMU_LOG_DEBUG, MALI_EMU_CAT_SYNCOBJ,
		"syncobj_mirror_signal_host host_h=%u pt=%llu -> rc=%d",
		h, (unsigned long long)pt, rc);
}

static void syncobj_poll_host_locked(struct drm_syncobj *s)
{
	if (!s || s->host_drm_fd < 0 || s->host_handle == 0)
		return;
	u32 h = s->host_handle;
	u64 sig_pt = 0, sub_pt = 0;
	struct drm_syncobj_timeline_array ta;
	memset(&ta, 0, sizeof(ta));
	ta.handles = (uintptr_t)&h;
	ta.points = (uintptr_t)&sig_pt;
	ta.count_handles = 1;
	ta.flags = 0;
	if (host_drm_ioctl_raw(s->host_drm_fd, DRM_IOCTL_SYNCOBJ_QUERY, &ta) == 0) {
		if (sig_pt > s->signaled_point)
			s->signaled_point = sig_pt;
	}
	ta.points = (uintptr_t)&sub_pt;
	ta.flags = 1U; /* DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED */
	if (host_drm_ioctl_raw(s->host_drm_fd, DRM_IOCTL_SYNCOBJ_QUERY, &ta) == 0) {
		if (sub_pt > s->submitted_point)
			s->submitted_point = sub_pt;
	}
}

static void syncobj_notify_eventfds_locked(struct drm_syncobj *s)
{
	for (int i = 0; i < 8; i++) {
		if (!s->eventfd_waiters[i].active)
			continue;
		u64 pt = s->eventfd_waiters[i].point;
		bool fire = false;
		if (s->eventfd_waiters[i].wait_available) {
			if (pt == 0)
				fire = (s->fence != NULL || s->submitted_point > 0);
			else
				fire = (s->submitted_point >= pt);
		} else {
			if (pt == 0)
				fire = (s->signaled_point > 0) || (s->fence && dma_fence_is_signaled(s->fence));
			else
				fire = (s->signaled_point >= pt);
		}
		if (fire) {
			uint64_t one = 1;
			ssize_t r = write(s->eventfd_waiters[i].dup_fd, &one, sizeof(one));
			(void)r;
			close(s->eventfd_waiters[i].dup_fd);
			s->eventfd_waiters[i].dup_fd = -1;
			s->eventfd_waiters[i].active = false;
		}
	}
}

static void syncobj_free_kref(struct kref *kref)
{
	struct drm_syncobj *syncobj = container_of(kref, struct drm_syncobj, refcount);
	for (int i = 0; i < 8; i++) {
		if (syncobj->eventfd_waiters[i].active && syncobj->eventfd_waiters[i].dup_fd >= 0) {
			close(syncobj->eventfd_waiters[i].dup_fd);
			syncobj->eventfd_waiters[i].active = false;
		}
	}
	if (syncobj->host_drm_fd >= 0) {
		if (syncobj->host_handle != 0) {
			struct drm_syncobj_destroy sd = { .handle = syncobj->host_handle, .pad = 0 };
			(void)host_drm_ioctl_raw(syncobj->host_drm_fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
		}
		close(syncobj->host_drm_fd);
		syncobj->host_drm_fd = -1;
		syncobj->host_handle = 0;
	}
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
	s->host_drm_fd = -1;
	s->host_handle = 0;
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
	syncobj_mirror_signal_host(s, ctx->point);
	syncobj_notify_eventfds_locked(s);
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
		syncobj_mirror_signal_host(s, point);
		syncobj_notify_eventfds_locked(s);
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
		syncobj_mirror_signal_host(s, point);
		syncobj_notify_eventfds_locked(s);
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
	syncobj_notify_eventfds_locked(syncobj);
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
	syncobj_notify_eventfds_locked(syncobj);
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
	syncobj_poll_host_locked(s);
	struct dma_fence *f = NULL;
	if (point == 0) {
		f = s->fence ? dma_fence_get(s->fence) : NULL;
	} else if (s->signaled_point >= point) {
		f = dma_fence_get_stub();
	} else if (s->submitted_point >= point && s->fence) {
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
	syncobj_poll_host_locked(s);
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
			if (!(flags & (2U /* WAIT_FOR_SUBMIT */ | 4U /* WAIT_AVAILABLE */))) {
				spin_lock(&s->lock);
				syncobj_poll_host_locked(s);
				bool unsubmitted = (pt == 0)
					? (s->fence == NULL && s->signaled_point == 0)
					: (s->submitted_point < pt && s->signaled_point < pt);
				spin_unlock(&s->lock);
				if (unsubmitted) {
					drm_syncobj_put(s);
					return -EINVAL;
				}
			}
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
		syncobj_mirror_signal_host(s, pt);
		if (s->fence)
			dma_fence_put(s->fence);
		s->fence = stub;
		syncobj_notify_eventfds_locked(s);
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
		syncobj_poll_host_locked(s);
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

#define UKSHIM_MAX_SYNCOBJ_FDS 256U
struct ukshim_syncobj_fd_entry {
	bool active;
	int fd;
	bool is_sync_file;
	struct drm_syncobj *syncobj;
	struct dma_fence *fence;
};

static pthread_mutex_t g_syncfd_lock = PTHREAD_MUTEX_INITIALIZER;
static struct ukshim_syncobj_fd_entry g_syncfds[UKSHIM_MAX_SYNCOBJ_FDS];

struct syncfd_cb_ctx {
	struct dma_fence_cb cb;
	int efd;
};

static void syncfd_register_slot(int fd, bool is_sync_file,
				 struct drm_syncobj *so, struct dma_fence *f)
{
	struct drm_syncobj *old_so = NULL;
	struct dma_fence *old_f = NULL;
	pthread_mutex_lock(&g_syncfd_lock);
	int slot = -1;
	for (u32 i = 0; i < UKSHIM_MAX_SYNCOBJ_FDS; i++) {
		if (g_syncfds[i].active && g_syncfds[i].fd == fd) {
			slot = (int)i;
			old_so = g_syncfds[i].syncobj;
			old_f = g_syncfds[i].fence;
			break;
		}
		if (slot < 0 && !g_syncfds[i].active)
			slot = (int)i;
	}
	if (slot >= 0) {
		g_syncfds[slot].active = true;
		g_syncfds[slot].fd = fd;
		g_syncfds[slot].is_sync_file = is_sync_file;
		g_syncfds[slot].syncobj = so;
		g_syncfds[slot].fence = f;
	} else {
		old_so = so;
		old_f = f;
	}
	pthread_mutex_unlock(&g_syncfd_lock);
	if (old_so) drm_syncobj_put(old_so);
	if (old_f) dma_fence_put(old_f);
}

static void syncfd_fence_cb(struct dma_fence *fence, struct dma_fence_cb *cb)
{
	(void)fence;
	struct syncfd_cb_ctx *ctx = container_of(cb, struct syncfd_cb_ctx, cb);
	uint64_t one = 1;
	ssize_t r = write(ctx->efd, &one, sizeof(one));
	(void)r;
	kfree(ctx);
}

int ukshim_syncobj_handle_to_fd(struct drm_file *filp, u32 handle, u32 flags, s32 *out_fd)
{
	if (!filp || !out_fd)
		return -EINVAL;
	struct drm_syncobj *so = drm_syncobj_find(filp, handle);
	if (!so)
		return -ENOENT;

	bool export_sf = (flags & 1U /* DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE */) != 0;
	struct dma_fence *f = NULL;
	bool already_signaled = false;
	spin_lock(&so->lock);
	if (so->fence) {
		f = dma_fence_get(so->fence);
		already_signaled = dma_fence_is_signaled(f);
	} else if (so->signaled_point > 0) {
		f = dma_fence_get_stub();
		already_signaled = true;
	}
	spin_unlock(&so->lock);

	if (export_sf && !f) {
		drm_syncobj_put(so);
		return -EINVAL;
	}

	if (!export_sf) {
		int host_fd = -1;
		u32 host_h = 0;
		spin_lock(&so->lock);
		if (so->host_drm_fd >= 0 && so->host_handle != 0) {
			host_fd = so->host_drm_fd;
			host_h = so->host_handle;
		}
		spin_unlock(&so->lock);
		if (host_fd < 0) {
			int rfd = host_drm_open_raw();
			if (rfd >= 0) {
				struct drm_syncobj_create sc = { .handle = 0, .flags = 0 };
				if (host_drm_ioctl_raw(rfd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) == 0) {
					spin_lock(&so->lock);
					so->host_drm_fd = rfd;
					so->host_handle = sc.handle;
					if (so->signaled_point > 0)
						syncobj_mirror_signal_host(so, so->signaled_point);
					host_fd = rfd;
					host_h = sc.handle;
					spin_unlock(&so->lock);
				} else {
					close(rfd);
				}
			}
		}
		if (host_fd >= 0 && host_h != 0) {
			struct drm_syncobj_handle sh;
			memset(&sh, 0, sizeof(sh));
			sh.handle = host_h;
			sh.flags = 0;
			sh.fd = -1;
			if (host_drm_ioctl_raw(host_fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sh) == 0 && sh.fd >= 0) {
				mali_emu_log_printf(MALI_EMU_LOG_DEBUG, MALI_EMU_CAT_SYNCOBJ,
					"syncobj_handle_to_fd handle=%u -> real host drm_syncobj fd=%d (host_h=%u)",
					handle, sh.fd, host_h);
				syncfd_register_slot(sh.fd, false, so, NULL);
				so = NULL;
				if (f) dma_fence_put(f);
				if (so) drm_syncobj_put(so);
				*out_fd = sh.fd;
				return 0;
			}
		}
	}

	int efd = eventfd(already_signaled ? 1U : 0U, EFD_NONBLOCK | EFD_CLOEXEC);
	if (efd < 0) {
		if (f) dma_fence_put(f);
		drm_syncobj_put(so);
		return -errno;
	}

	if (export_sf && f && !already_signaled) {
		struct syncfd_cb_ctx *ctx = (struct syncfd_cb_ctx *)kzalloc(sizeof(*ctx), GFP_KERNEL);
		if (ctx) {
			ctx->efd = efd;
			if (dma_fence_add_callback(f, &ctx->cb, syncfd_fence_cb) != 0) {
				uint64_t one = 1;
				ssize_t r = write(efd, &one, sizeof(one));
				(void)r;
				kfree(ctx);
			}
		}
	}

	if (export_sf) {
		syncfd_register_slot(efd, true, NULL, f);
		f = NULL;
	} else {
		syncfd_register_slot(efd, false, so, NULL);
		so = NULL;
	}
	if (so) drm_syncobj_put(so);
	if (f) dma_fence_put(f);
	*out_fd = efd;
	return 0;
}

int ukshim_syncobj_fd_to_handle(struct drm_file *filp, s32 fd, u32 flags, u32 *io_handle)
{
	if (!filp || !io_handle)
		return -EINVAL;
	bool import_sf = (flags & 1U /* DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE */) != 0;

	struct drm_syncobj *tracked_so = NULL;
	struct dma_fence *tracked_f = NULL;
	pthread_mutex_lock(&g_syncfd_lock);
	for (u32 i = 0; i < UKSHIM_MAX_SYNCOBJ_FDS; i++) {
		if (g_syncfds[i].active && g_syncfds[i].fd == fd) {
			if (g_syncfds[i].syncobj) {
				tracked_so = g_syncfds[i].syncobj;
				drm_syncobj_get(tracked_so);
			}
			if (g_syncfds[i].fence)
				tracked_f = dma_fence_get(g_syncfds[i].fence);
			break;
		}
	}
	pthread_mutex_unlock(&g_syncfd_lock);

	if (import_sf) {
		/* IMPORT_SYNC_FILE: *io_handle is an INPUT syncobj handle whose fence is replaced. */
		struct drm_syncobj *dst = drm_syncobj_find(filp, *io_handle);
		if (!dst) {
			if (tracked_so) drm_syncobj_put(tracked_so);
			if (tracked_f) dma_fence_put(tracked_f);
			return -ENOENT;
		}
		if (!tracked_f && fd >= 0) {
			struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
			if (poll(&pfd, 1, 0) == 0)
				(void)poll(&pfd, 1, 50);
		}
		struct dma_fence *f = tracked_f ? tracked_f : dma_fence_get_stub();
		drm_syncobj_replace_fence(dst, f);
		dma_fence_put(f);
		if (tracked_so) drm_syncobj_put(tracked_so);
		drm_syncobj_put(dst);
		return 0;
	}

	if (tracked_f) dma_fence_put(tracked_f);
	struct drm_syncobj *so = tracked_so;
	if (!so) {
		int rfd = (fd >= 0) ? host_drm_open_raw() : -1;
		if (rfd >= 0) {
			struct drm_syncobj_handle sh;
			memset(&sh, 0, sizeof(sh));
			sh.fd = fd;
			sh.flags = 0;
			if (host_drm_ioctl_raw(rfd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &sh) == 0 && sh.handle != 0) {
				int rc = drm_syncobj_create(&so, 0, NULL);
				if (rc < 0) {
					close(rfd);
					return rc;
				}
				spin_lock(&so->lock);
				so->host_drm_fd = rfd;
				so->host_handle = sh.handle;
				syncobj_poll_host_locked(so);
				spin_unlock(&so->lock);
				mali_emu_log_printf(MALI_EMU_LOG_DEBUG, MALI_EMU_CAT_SYNCOBJ,
					"syncobj_fd_to_handle fd=%d -> imported real host drm_syncobj (host_h=%u)",
					fd, sh.handle);
			} else {
				close(rfd);
			}
		}
		if (!so) {
			int rc = drm_syncobj_create(&so, 1U, NULL);
			if (rc < 0)
				return rc;
		}
	}
	int rc = drm_syncobj_get_handle(filp, so, io_handle);
	drm_syncobj_put(so);
	return rc;
}

bool ukshim_syncobj_is_emulated_sync_fd(int fd)
{
	if (fd < 0)
		return false;
	bool found = false;
	pthread_mutex_lock(&g_syncfd_lock);
	for (u32 i = 0; i < UKSHIM_MAX_SYNCOBJ_FDS; i++) {
		if (g_syncfds[i].active && g_syncfds[i].fd == fd && g_syncfds[i].is_sync_file) {
			found = true;
			break;
		}
	}
	pthread_mutex_unlock(&g_syncfd_lock);
	return found;
}

void ukshim_syncobj_notify_fd_closed(int fd)
{
	if (fd < 0)
		return;
	struct drm_syncobj *so = NULL;
	struct dma_fence *f = NULL;
	pthread_mutex_lock(&g_syncfd_lock);
	for (u32 i = 0; i < UKSHIM_MAX_SYNCOBJ_FDS; i++) {
		if (g_syncfds[i].active && g_syncfds[i].fd == fd) {
			so = g_syncfds[i].syncobj;
			f = g_syncfds[i].fence;
			g_syncfds[i].active = false;
			g_syncfds[i].syncobj = NULL;
			g_syncfds[i].fence = NULL;
			break;
		}
	}
	pthread_mutex_unlock(&g_syncfd_lock);
	if (so) drm_syncobj_put(so);
	if (f) dma_fence_put(f);
}

int ukshim_syncobj_eventfd(struct drm_file *filp, u32 handle, u64 point, s32 fd, u32 flags)
{
	if (!filp || fd < 0)
		return -EINVAL;
	if (flags & ~1U /* DRM_SYNCOBJ_EVENTFD_FLAGS_WAIT_AVAILABLE */)
		return -EINVAL;
	struct drm_syncobj *s = drm_syncobj_find(filp, handle);
	if (!s)
		return -ENOENT;

	int dup_fd = dup(fd);
	if (dup_fd < 0) {
		drm_syncobj_put(s);
		return -errno;
	}

	int ret = 0;
	spin_lock(&s->lock);
	bool wait_avail = (flags & 1U) != 0;
	bool fire_now = false;
	if (wait_avail) {
		fire_now = (point == 0) ? (s->fence != NULL || s->submitted_point > 0)
		                        : (s->submitted_point >= point);
	} else {
		fire_now = (point == 0) ? ((s->signaled_point > 0) || (s->fence && dma_fence_is_signaled(s->fence)))
		                        : (s->signaled_point >= point);
	}
	if (fire_now) {
		uint64_t one = 1;
		ssize_t r = write(dup_fd, &one, sizeof(one));
		(void)r;
		close(dup_fd);
	} else {
		int slot = -1;
		for (int i = 0; i < 8; i++) {
			if (!s->eventfd_waiters[i].active) { slot = i; break; }
		}
		if (slot < 0) {
			close(dup_fd);
			ret = -ENOSPC;
		} else {
			s->eventfd_waiters[slot].active = true;
			s->eventfd_waiters[slot].wait_available = wait_avail;
			s->eventfd_waiters[slot].point = point;
			s->eventfd_waiters[slot].dup_fd = dup_fd;
		}
	}
	spin_unlock(&s->lock);
	drm_syncobj_put(s);
	return ret;
}


#include <linux/dma-fence-unwrap.h>

struct ukshim_syncfd_cb {
	struct dma_fence_cb cb;
	int efd;
};

static void ukshim_syncfd_signal_cb(struct dma_fence *fence, struct dma_fence_cb *cb)
{
	(void)fence;
	struct ukshim_syncfd_cb *scb = container_of(cb, struct ukshim_syncfd_cb, cb);
	uint64_t one = 1;
	ssize_t r = write(scb->efd, &one, sizeof(one));
	(void)r;
	free(scb);
}

struct dma_fence *ukshim_syncfd_get_fence(int fd)
{
	if (fd < 0)
		return NULL;
	struct dma_fence *out = NULL;
	pthread_mutex_lock(&g_syncfd_lock);
	for (u32 i = 0; i < UKSHIM_MAX_SYNCOBJ_FDS; i++) {
		if (g_syncfds[i].active && g_syncfds[i].fd == fd) {
			if (g_syncfds[i].fence)
				out = dma_fence_get(g_syncfds[i].fence);
			break;
		}
	}
	pthread_mutex_unlock(&g_syncfd_lock);
	return out;
}

int ukshim_syncfd_create_from_fence(struct dma_fence *fence)
{
	if (!fence)
		fence = dma_fence_get_stub();
	else
		dma_fence_get(fence);

	bool already = dma_fence_is_signaled(fence);
	int efd = eventfd(already ? 1U : 0U, EFD_NONBLOCK | EFD_CLOEXEC);
	if (efd < 0) {
		dma_fence_put(fence);
		return -errno;
	}

	if (!already) {
		struct ukshim_syncfd_cb *scb = (struct ukshim_syncfd_cb *)calloc(1, sizeof(*scb));
		if (scb) {
			scb->efd = efd;
			if (dma_fence_add_callback(fence, &scb->cb, ukshim_syncfd_signal_cb) != 0) {
				uint64_t one = 1;
				ssize_t r = write(efd, &one, sizeof(one));
				(void)r;
				free(scb);
			}
		}
	}

	syncfd_register_slot(efd, true, NULL, dma_fence_get(fence));
	dma_fence_put(fence);
	return efd;
}

struct ukshim_sync_merge_data {
	char name[32];
	int32_t fd2;
	int32_t fence;
	uint32_t flags;
	uint32_t pad;
};

struct ukshim_sync_fence_info {
	char obj_name[32];
	char driver_name[32];
	int32_t status;
	uint32_t flags;
	uint64_t timestamp_ns;
};

struct ukshim_sync_file_info {
	char name[32];
	int32_t status;
	uint32_t flags;
	uint32_t num_fences;
	uint32_t pad;
	uint64_t sync_fence_info;
};

int ukshim_sync_file_ioctl(int fd, unsigned long request, void *arg)
{
	if (!arg || !ukshim_syncobj_is_emulated_sync_fd(fd))
		return -ENOTTY;

	if (request == 0xc0303e03UL /* SYNC_IOC_MERGE */) {
		struct ukshim_sync_merge_data *md = (struct ukshim_sync_merge_data *)arg;
		if (md->flags || md->pad)
			return -EINVAL;
		struct dma_fence *f1 = ukshim_syncfd_get_fence(fd);
		struct dma_fence *f2 = ukshim_syncfd_get_fence(md->fd2);
		if (!f1 || !f2) {
			if (f1) dma_fence_put(f1);
			if (f2) dma_fence_put(f2);
			return -EINVAL;
		}
		struct dma_fence *merged = dma_fence_unwrap_merge(f1, f2);
		dma_fence_put(f1);
		dma_fence_put(f2);
		if (!merged)
			return -ENOMEM;
		int new_fd = ukshim_syncfd_create_from_fence(merged);
		dma_fence_put(merged);
		if (new_fd < 0)
			return new_fd;
		md->fence = new_fd;
		return 0;
	}

	if (request == 0xc0383e04UL /* SYNC_IOC_FILE_INFO */) {
		struct ukshim_sync_file_info *info = (struct ukshim_sync_file_info *)arg;
		if (info->flags || info->pad)
			return -EINVAL;
		struct dma_fence *f = ukshim_syncfd_get_fence(fd);
		if (!f)
			f = dma_fence_get_stub();
		bool sig = dma_fence_is_signaled(f);
		strncpy(info->name, "panthor_sync_file", sizeof(info->name) - 1);
		info->name[sizeof(info->name) - 1] = '\0';
		info->status = sig ? 1 : 0;
		if (info->num_fences == 0) {
			info->num_fences = 1;
			dma_fence_put(f);
			return 0;
		}
		if (info->sync_fence_info) {
			struct ukshim_sync_fence_info *fi =
				(struct ukshim_sync_fence_info *)(uintptr_t)info->sync_fence_info;
			memset(fi, 0, sizeof(*fi));
			const char *drv = (f->ops && f->ops->get_driver_name) ? f->ops->get_driver_name(f) : "panthor";
			const char *tl = (f->ops && f->ops->get_timeline_name) ? f->ops->get_timeline_name(f) : "timeline";
			strncpy(fi->driver_name, drv, sizeof(fi->driver_name) - 1);
			strncpy(fi->obj_name, tl, sizeof(fi->obj_name) - 1);
			fi->status = sig ? 1 : 0;
			fi->timestamp_ns = sig ? (uint64_t)ktime_to_ns(dma_fence_timestamp(f)) : 0;
		}
		info->num_fences = 1;
		dma_fence_put(f);
		return 0;
	}
	return -ENOTTY;
}

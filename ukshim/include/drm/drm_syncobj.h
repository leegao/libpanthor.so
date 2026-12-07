/* SPDX-License-Identifier: MIT */
/*
 * Faithful binary + timeline DRM syncobj shim (`ukshim_drm_syncobj.c`).
 * Used by unmodified `panthor_drv.c` (`panthor_sync_op`) and `libpanthor_emu.so`.
 */
#ifndef _UKSHIM_DRM_DRM_SYNCOBJ_H
#define _UKSHIM_DRM_DRM_SYNCOBJ_H

#include "drm/ukshim_drm_base.h"
#include "linux/dma-fence.h"

struct dma_fence_chain {
	struct dma_fence base;
	struct dma_fence *fence;
	u64 seqno;
};

struct drm_syncobj {
	struct kref refcount;
	struct dma_fence *fence;
	spinlock_t lock;
	wait_queue_head_t waitq;
	u64 signaled_point;
	u64 submitted_point;
	bool is_timeline;
	int host_drm_fd;
	u32 host_handle;
	struct {
		bool active;
		bool wait_available;
		u64 point;
		int dup_fd;
	} eventfd_waiters[8];
};

static inline struct dma_fence_chain *dma_fence_chain_alloc(void)
{
	return (struct dma_fence_chain *)kzalloc(sizeof(struct dma_fence_chain), GFP_KERNEL);
}

static inline void dma_fence_chain_free(struct dma_fence_chain *chain)
{
	kfree(chain);
}

int drm_syncobj_create(struct drm_syncobj **out_syncobj, uint32_t flags,
		       struct dma_fence *fence);
void drm_syncobj_get(struct drm_syncobj *syncobj);
void drm_syncobj_put(struct drm_syncobj *syncobj);
struct drm_syncobj *drm_syncobj_find(struct drm_file *file_private, u32 handle);
int drm_syncobj_get_handle(struct drm_file *file_private,
			   struct drm_syncobj *syncobj, u32 *handle);
int drm_syncobj_destroy_handle(struct drm_file *file_private, u32 handle);
int drm_syncobj_find_fence(struct drm_file *file_private,
			   u32 handle, u64 point, u64 flags,
			   struct dma_fence **fence);
void drm_syncobj_replace_fence(struct drm_syncobj *syncobj,
			       struct dma_fence *fence);
void drm_syncobj_add_point(struct drm_syncobj *syncobj,
			   struct dma_fence_chain *chain,
			   struct dma_fence *fence,
			   uint64_t point);

/* Userspace IOCTL helpers for libpanthor_emu.so */
int ukshim_syncobj_wait(struct drm_file *filp, const u32 *handles,
			const u64 *points, u32 count, s64 timeout_nsec,
			u32 flags, u32 *first_signaled);
int ukshim_syncobj_signal(struct drm_file *filp, const u32 *handles,
			  const u64 *points, u32 count);
int ukshim_syncobj_reset(struct drm_file *filp, const u32 *handles, u32 count);
int ukshim_syncobj_query(struct drm_file *filp, const u32 *handles,
			 u64 *points, u32 count, u32 flags);
int ukshim_syncobj_transfer(struct drm_file *filp, u32 dst_handle, u64 dst_point,
			    u32 src_handle, u64 src_point, u32 flags);

int ukshim_syncobj_handle_to_fd(struct drm_file *filp, u32 handle, u32 flags, s32 *out_fd);
int ukshim_syncobj_fd_to_handle(struct drm_file *filp, s32 fd, u32 flags, u32 *io_handle);
int ukshim_syncobj_eventfd(struct drm_file *filp, u32 handle, u64 point, s32 fd, u32 flags);
void ukshim_syncobj_notify_fd_closed(int fd);
bool ukshim_syncobj_is_emulated_sync_fd(int fd);


struct dma_fence *ukshim_syncfd_get_fence(int fd);
int ukshim_syncfd_create_from_fence(struct dma_fence *fence);
int ukshim_sync_file_ioctl(int fd, unsigned long request, void *arg);

#endif /* _UKSHIM_DRM_DRM_SYNCOBJ_H */

/* SPDX-License-Identifier: MIT */
/*
 * Wrapper around unmodified upstream `kernel_subset/include/drm/drm_syncobj.h`
 * plus the userspace ioctl bridge and Wayland host-kernel syncobj mirror hook.
 */
#ifndef _UKSHIM_DRM_DRM_SYNCOBJ_H
#define _UKSHIM_DRM_DRM_SYNCOBJ_H

#include "drm/ukshim_drm_base.h"
#include "linux/dma-fence.h"
#include <linux/dma-fence-chain.h>
#include_next <drm/drm_syncobj.h>

/* Upstream drm_syncobj.c file-lifecycle & ioctl entrypoints */
void drm_syncobj_open(struct drm_file *file_private);
void drm_syncobj_release(struct drm_file *file_private);
int drm_syncobj_create_ioctl(struct drm_device *dev, void *data,
			     struct drm_file *file_private);
int drm_syncobj_destroy_ioctl(struct drm_device *dev, void *data,
			      struct drm_file *file_private);
int drm_syncobj_handle_to_fd_ioctl(struct drm_device *dev, void *data,
				   struct drm_file *file_private);
int drm_syncobj_fd_to_handle_ioctl(struct drm_device *dev, void *data,
				   struct drm_file *file_private);
int drm_syncobj_transfer_ioctl(struct drm_device *dev, void *data,
			       struct drm_file *file_private);
int drm_syncobj_wait_ioctl(struct drm_device *dev, void *data,
			   struct drm_file *file_private);
int drm_syncobj_timeline_wait_ioctl(struct drm_device *dev, void *data,
				    struct drm_file *file_private);
int drm_syncobj_eventfd_ioctl(struct drm_device *dev, void *data,
			      struct drm_file *file_private);
int drm_syncobj_reset_ioctl(struct drm_device *dev, void *data,
			    struct drm_file *file_private);
int drm_syncobj_signal_ioctl(struct drm_device *dev, void *data,
			     struct drm_file *file_private);
int drm_syncobj_timeline_signal_ioctl(struct drm_device *dev, void *data,
				      struct drm_file *file_private);
int drm_syncobj_query_ioctl(struct drm_device *dev, void *data,
			    struct drm_file *file_private);

/* Userspace IOCTL helpers for libpanthor_emu.so (backed by lifted drm_syncobj.c) */
int drm_syncobj_destroy_handle(struct drm_file *file_private, u32 handle);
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
void ukshim_syncobj_notify_fd_dup(int oldfd, int newfd);
bool ukshim_syncobj_is_emulated_sync_fd(int fd);

/* Wayland host-kernel syncobj mirror observer hooks */
void ukshim_syncobj_mirror_push_all_local(void);
void ukshim_syncobj_mirror_cleanup_all_stale(void);

/*
 * Injectable host-DRM mirror ops for deterministic unit/regression testing
 * without requiring a physical /dev/dri/renderD128 device. Passing NULL
 * restores the default real-host /dev/dri/renderD* backend.
 */
struct ukshim_syncobj_host_ops {
	int (*open_drm)(void *ctx);
	int (*ioctl_drm)(void *ctx, int fd, unsigned long req, void *arg);
	int (*close_drm)(void *ctx, int fd);
	void *ctx;
};
void ukshim_syncobj_set_host_ops(const struct ukshim_syncobj_host_ops *ops);

struct dma_fence *ukshim_syncfd_get_fence(int fd);
int ukshim_syncfd_create_from_fence(struct dma_fence *fence);
int ukshim_sync_file_ioctl(int fd, unsigned long request, void *arg);

#endif /* _UKSHIM_DRM_DRM_SYNCOBJ_H */

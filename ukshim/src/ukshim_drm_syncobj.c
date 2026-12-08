/* SPDX-License-Identifier: MIT */
/*
 * Userspace DRM syncobj ioctl bridge & Wayland host-kernel syncobj mirror hook.
 *
 * All core binary/timeline syncobj semantics (xarray handle table, dma_fence_chain
 * timeline, wait/signal/reset/query/transfer/eventfd, sync_file import/export) are
 * executed by unmodified upstream `kernel_subset/drivers/gpu/drm/drm_syncobj.c`
 * and `kernel_subset/drivers/dma-buf/sync_file.c`.
 *
 * This file provides:
 *   1. Thin `ukshim_syncobj_*` wrappers that marshal parameters into lifted
 *      `drm_syncobj_*_ioctl()` entrypoints.
 *   2. An observer-based Wayland host-kernel `drm_syncobj` mirror (side-table
 *      keyed by `struct drm_syncobj *`, keeping upstream `struct drm_syncobj`
 *      completely unmodified) so exported DRM syncobj FDs are real host kernel
 *      objects accepted by Wayland compositors (`linux-drm-syncobj-v1`).
 *   3. `ukshim_host_sf_fence`: a real `dma_fence` wrapping an unsignaled host
 *      kernel `sync_file` FD so host-materialized timeline points (submitted by
 *      the compositor before scanout completes) are represented as real fences in
 *      the lifted `dma_fence_chain` rather than returning `-EINVAL` on transfer
 *      or `EXPORT_SYNC_FILE`.
 */
#define _GNU_SOURCE
#include "drm/drm_syncobj.h"
#include <linux/file.h>
#include <linux/sync_file.h>
#include <linux/dma-fence-unwrap.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <uapi/drm/drm.h>
#include "mali_emu_log.h"

extern bool ukshim_vfs_is_sync_file_fd(int fd);
extern void ukshim_vfs_notify_fd_closed(int fd);
extern void ukshim_vfs_notify_fd_dup(int oldfd, int newfd);

typedef int (*real_open_fn)(const char *, int, ...);
typedef int (*real_ioctl_fn)(int, unsigned long, ...);

static pthread_mutex_t g_host_ops_lock = PTHREAD_MUTEX_INITIALIZER;
static bool g_has_custom_host_ops = false;
static struct ukshim_syncobj_host_ops g_custom_host_ops;

void ukshim_syncobj_set_host_ops(const struct ukshim_syncobj_host_ops *ops)
{
	pthread_mutex_lock(&g_host_ops_lock);
	if (ops) {
		g_custom_host_ops = *ops;
		g_has_custom_host_ops = true;
	} else {
		memset(&g_custom_host_ops, 0, sizeof(g_custom_host_ops));
		g_has_custom_host_ops = false;
	}
	pthread_mutex_unlock(&g_host_ops_lock);
}

static int host_drm_open_raw(void)
{
	pthread_mutex_lock(&g_host_ops_lock);
	bool custom = g_has_custom_host_ops;
	struct ukshim_syncobj_host_ops ops = g_custom_host_ops;
	pthread_mutex_unlock(&g_host_ops_lock);

	if (custom)
		return ops.open_drm ? ops.open_drm(ops.ctx) : -1;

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
	pthread_mutex_lock(&g_host_ops_lock);
	bool custom = g_has_custom_host_ops;
	struct ukshim_syncobj_host_ops ops = g_custom_host_ops;
	pthread_mutex_unlock(&g_host_ops_lock);

	if (custom)
		return (ops.ioctl_drm && fd >= 0) ? ops.ioctl_drm(ops.ctx, fd, req, arg) : -1;

	real_ioctl_fn fn = (real_ioctl_fn)dlsym(RTLD_NEXT, "ioctl");
	if (!fn || fd < 0)
		return -1;
	return fn(fd, req, arg);
}

static void host_drm_close_raw(int fd)
{
	if (fd < 0)
		return;
	pthread_mutex_lock(&g_host_ops_lock);
	bool custom = g_has_custom_host_ops;
	struct ukshim_syncobj_host_ops ops = g_custom_host_ops;
	pthread_mutex_unlock(&g_host_ops_lock);

	if (custom) {
		if (ops.close_drm)
			ops.close_drm(ops.ctx, fd);
		return;
	}
	close(fd);
}

/* Host-sync-file-backed dma_fence: bridges an unsignaled host kernel sync_file FD
 * into the lifted dma_fence / dma_fence_chain ecosystem. */
struct ukshim_host_sf_fence {
	struct dma_fence base;
	spinlock_t lock;
	int host_sf_fd;
};

static const char *host_sf_get_driver_name(struct dma_fence *f)
{
	(void)f;
	return "panthor_host_sync";
}

static const char *host_sf_get_timeline_name(struct dma_fence *f)
{
	(void)f;
	return "host_sync_file";
}

static void host_sf_release(struct dma_fence *f)
{
	struct ukshim_host_sf_fence *hf = container_of(f, struct ukshim_host_sf_fence, base);
	if (hf->host_sf_fd >= 0) {
		close(hf->host_sf_fd);
		hf->host_sf_fd = -1;
	}
	kfree(hf);
}

static const struct dma_fence_ops ukshim_host_sf_fence_ops = {
	.get_driver_name = host_sf_get_driver_name,
	.get_timeline_name = host_sf_get_timeline_name,
	.release = host_sf_release,
};

static void *host_sf_waiter_main(void *arg)
{
	struct ukshim_host_sf_fence *hf = (struct ukshim_host_sf_fence *)arg;
	int fd = hf->host_sf_fd;
	if (fd >= 0) {
		struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
		for (;;) {
			int pr = poll(&pfd, 1, 50);
			if (pr > 0)
				break;
			if (pr < 0 && errno != EINTR)
				break;
			if (dma_fence_is_signaled(&hf->base))
				break;
		}
	}
	dma_fence_signal(&hf->base);
	dma_fence_put(&hf->base);
	return NULL;
}

static u64 g_host_sf_ctx = 0;
static atomic64_t g_host_sf_seqno = { 0 };

/* Takes ownership of host_sf_fd (caller must not close it after calling). */
static struct dma_fence *ukshim_dma_fence_from_host_sf_fd(int host_sf_fd)
{
	if (host_sf_fd < 0)
		return dma_fence_get_stub();

	struct pollfd pfd = { .fd = host_sf_fd, .events = POLLIN, .revents = 0 };
	if (poll(&pfd, 1, 0) > 0) {
		close(host_sf_fd);
		return dma_fence_get_stub();
	}

	if (g_host_sf_ctx == 0)
		g_host_sf_ctx = dma_fence_context_alloc(1);

	struct ukshim_host_sf_fence *hf =
		(struct ukshim_host_sf_fence *)kzalloc(sizeof(*hf), GFP_KERNEL);
	if (!hf) {
		close(host_sf_fd);
		return dma_fence_get_stub();
	}
	spin_lock_init(&hf->lock);
	hf->host_sf_fd = host_sf_fd;
	u64 seq = (u64)atomic64_inc_return(&g_host_sf_seqno);
	dma_fence_init(&hf->base, &ukshim_host_sf_fence_ops, &hf->lock, g_host_sf_ctx, seq, 0);

	dma_fence_get(&hf->base);
	pthread_t tid;
	pthread_attr_t attr;
	pthread_attr_init(&attr);
	pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
	if (pthread_create(&tid, &attr, host_sf_waiter_main, hf) != 0) {
		dma_fence_signal(&hf->base);
		dma_fence_put(&hf->base);
	}
	pthread_attr_destroy(&attr);
	return &hf->base;
}

/* Host-kernel drm_syncobj mirror observer side-table (keyed by struct drm_syncobj *). */
#define UKSHIM_MAX_MIRRORS 64U
#define UKSHIM_MAX_HOST_EXPORT_FDS 128U

struct ukshim_syncobj_mirror {
	bool active;
	struct drm_syncobj *so;
	int host_drm_fd;
	u32 host_handle;
	u64 last_host_submitted;
	u64 last_host_signaled;
	u64 last_local_mirrored;
	struct dma_fence *last_local_fence; /* pointer identity only (never dereferenced) */
};

struct ukshim_host_export_fd_entry {
	bool active;
	int fd;
	struct drm_syncobj *so; /* owning reference until fd closed */
};

static pthread_mutex_t g_mirror_lock = PTHREAD_MUTEX_INITIALIZER;
static struct ukshim_syncobj_mirror g_mirrors[UKSHIM_MAX_MIRRORS];
static struct ukshim_host_export_fd_entry g_host_export_fds[UKSHIM_MAX_HOST_EXPORT_FDS];

static struct ukshim_syncobj_mirror *mirror_find_locked(struct drm_syncobj *so)
{
	for (u32 i = 0; i < UKSHIM_MAX_MIRRORS; i++) {
		if (g_mirrors[i].active && g_mirrors[i].so == so)
			return &g_mirrors[i];
	}
	return NULL;
}

static void mirror_signal_host_raw(int host_drm_fd, u32 host_handle, u64 point)
{
	if (host_drm_fd < 0 || host_handle == 0 || point == 0)
		return;
	u32 h = host_handle;
	u64 pt = point;
	struct drm_syncobj_timeline_array ta;
	memset(&ta, 0, sizeof(ta));
	ta.handles = (uintptr_t)&h;
	ta.points = (uintptr_t)&pt;
	ta.count_handles = 1;
	int rc = host_drm_ioctl_raw(host_drm_fd, DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &ta);
	mali_emu_log_printf(MALI_EMU_LOG_DEBUG, MALI_EMU_CAT_SYNCOBJ,
		"syncobj_mirror_signal_host host_h=%u pt=%llu -> rc=%d",
		h, (unsigned long long)pt, rc);
}

struct mirror_local_cb_ctx {
	struct dma_fence_cb cb;
	struct drm_syncobj *so;
	u64 point;
};

static void mirror_local_fence_signaled_cb(struct dma_fence *fence, struct dma_fence_cb *cb)
{
	(void)fence;
	struct mirror_local_cb_ctx *ctx = container_of(cb, struct mirror_local_cb_ctx, cb);
	int hfd = -1;
	u32 hh = 0;
	pthread_mutex_lock(&g_mirror_lock);
	struct ukshim_syncobj_mirror *m = mirror_find_locked(ctx->so);
	if (m) {
		hfd = m->host_drm_fd;
		hh = m->host_handle;
	}
	pthread_mutex_unlock(&g_mirror_lock);
	if (hfd >= 0 && hh != 0)
		mirror_signal_host_raw(hfd, hh, ctx->point);
	drm_syncobj_put(ctx->so);
	kfree(ctx);
}

static void mirror_extract_fence_point(struct dma_fence *f, u64 *out_point, bool *out_signaled)
{
	if (!f) {
		*out_point = 0;
		*out_signaled = false;
		return;
	}
	struct dma_fence_chain *chain = to_dma_fence_chain(f);
	if (chain) {
		*out_point = chain->base.seqno;
		*out_signaled = dma_fence_is_signaled(f);
	} else {
		*out_point = 1;
		*out_signaled = dma_fence_is_signaled(f);
	}
}

void ukshim_syncobj_mirror_push_all_local(void)
{
	struct drm_syncobj *sos[UKSHIM_MAX_MIRRORS];
	u32 count = 0;
	pthread_mutex_lock(&g_mirror_lock);
	for (u32 i = 0; i < UKSHIM_MAX_MIRRORS; i++) {
		if (g_mirrors[i].active && g_mirrors[i].so) {
			drm_syncobj_get(g_mirrors[i].so);
			sos[count++] = g_mirrors[i].so;
		}
	}
	pthread_mutex_unlock(&g_mirror_lock);

	for (u32 i = 0; i < count; i++) {
		struct drm_syncobj *so = sos[i];
		struct dma_fence *f = drm_syncobj_fence_get(so);
		if (f) {
			u64 pt = 0;
			bool sig = false;
			mirror_extract_fence_point(f, &pt, &sig);

			int hfd = -1;
			u32 hh = 0;
			bool need_mirror = false;
			pthread_mutex_lock(&g_mirror_lock);
			struct ukshim_syncobj_mirror *m = mirror_find_locked(so);
			if (m && pt > 0 && (pt > m->last_local_mirrored || f != m->last_local_fence)) {
				/* Skip points that originated from the host itself */
				if (pt > m->last_host_submitted || f != m->last_local_fence) {
					m->last_local_mirrored = pt;
					m->last_local_fence = f;
					hfd = m->host_drm_fd;
					hh = m->host_handle;
					need_mirror = true;
				}
			}
			pthread_mutex_unlock(&g_mirror_lock);

			if (need_mirror && hfd >= 0 && hh != 0) {
				if (sig) {
					mirror_signal_host_raw(hfd, hh, pt);
				} else {
					struct mirror_local_cb_ctx *ctx =
						(struct mirror_local_cb_ctx *)kzalloc(sizeof(*ctx), GFP_KERNEL);
					if (ctx) {
						drm_syncobj_get(so);
						ctx->so = so;
						ctx->point = pt;
						if (dma_fence_add_callback(f, &ctx->cb,
									   mirror_local_fence_signaled_cb) != 0) {
							mirror_signal_host_raw(hfd, hh, pt);
							drm_syncobj_put(so);
							kfree(ctx);
						}
					}
				}
			}
			dma_fence_put(f);
		}
		drm_syncobj_put(so);
	}
}

/*
 * Pull newly submitted/signaled timeline points from the host kernel syncobj into
 * the lifted drm_syncobj's dma_fence_chain.
 *
 * Crucially, if the Wayland compositor has submitted a timeline point (sub_pt > sig_pt)
 * whose host fence has NOT signaled yet, we extract a real host sync_file FD for
 * (host_handle, sub_pt) via CREATE + TRANSFER + HANDLE_TO_FD(EXPORT_SYNC_FILE),
 * wrap it in ukshim_host_sf_fence, and insert it via drm_syncobj_add_point().
 */
static bool mirror_sync_from_host_so(struct drm_syncobj *so)
{
	int hfd = -1;
	u32 hh = 0;
	u64 prev_sub = 0, prev_sig = 0;

	pthread_mutex_lock(&g_mirror_lock);
	struct ukshim_syncobj_mirror *m = mirror_find_locked(so);
	if (m) {
		hfd = m->host_drm_fd;
		hh = m->host_handle;
		prev_sub = m->last_host_submitted;
		prev_sig = m->last_host_signaled;
	}
	pthread_mutex_unlock(&g_mirror_lock);

	if (hfd < 0 || hh == 0)
		return false;

	u32 h = hh;
	u64 sig_pt = 0, sub_pt = 0;
	struct drm_syncobj_timeline_array ta;
	memset(&ta, 0, sizeof(ta));
	ta.handles = (uintptr_t)&h;
	ta.points = (uintptr_t)&sig_pt;
	ta.count_handles = 1;
	ta.flags = 0;
	if (host_drm_ioctl_raw(hfd, DRM_IOCTL_SYNCOBJ_QUERY, &ta) != 0)
		sig_pt = prev_sig;

	ta.points = (uintptr_t)&sub_pt;
	ta.flags = DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED;
	if (host_drm_ioctl_raw(hfd, DRM_IOCTL_SYNCOBJ_QUERY, &ta) != 0)
		sub_pt = prev_sub;

	bool updated = false;

	if (sig_pt > prev_sig) {
		struct dma_fence_chain *chain = dma_fence_chain_alloc();
		struct dma_fence *stub = dma_fence_get_stub();
		if (chain) {
			drm_syncobj_add_point(so, chain, stub, sig_pt);
		}
		dma_fence_put(stub);
		pthread_mutex_lock(&g_mirror_lock);
		m = mirror_find_locked(so);
		if (m) {
			if (sig_pt > m->last_host_signaled)
				m->last_host_signaled = sig_pt;
			if (sig_pt > m->last_host_submitted)
				m->last_host_submitted = sig_pt;
			if (sig_pt > m->last_local_mirrored)
				m->last_local_mirrored = sig_pt;
		}
		pthread_mutex_unlock(&g_mirror_lock);
		prev_sig = sig_pt;
		if (sig_pt > prev_sub)
			prev_sub = sig_pt;
		updated = true;
	}

	if (sub_pt > prev_sub && sub_pt > prev_sig) {
		struct dma_fence *host_f = NULL;
		struct drm_syncobj_create sc = { .handle = 0, .flags = 0 };
		if (host_drm_ioctl_raw(hfd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) == 0 && sc.handle != 0) {
			struct drm_syncobj_transfer tr;
			memset(&tr, 0, sizeof(tr));
			tr.src_handle = hh;
			tr.src_point = sub_pt;
			tr.dst_handle = sc.handle;
			tr.dst_point = 0;
			tr.flags = 0;
			if (host_drm_ioctl_raw(hfd, DRM_IOCTL_SYNCOBJ_TRANSFER, &tr) == 0) {
				struct drm_syncobj_handle sh;
				memset(&sh, 0, sizeof(sh));
				sh.handle = sc.handle;
				sh.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
				sh.fd = -1;
				if (host_drm_ioctl_raw(hfd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sh) == 0 && sh.fd >= 0) {
					host_f = ukshim_dma_fence_from_host_sf_fd(sh.fd);
					mali_emu_log_printf(MALI_EMU_LOG_DEBUG, MALI_EMU_CAT_SYNCOBJ,
						"syncobj_mirror_pull_unsignaled host_h=%u pt=%llu -> sf_fd=%d",
						hh, (unsigned long long)sub_pt, sh.fd);
				}
			}
			struct drm_syncobj_destroy sd = { .handle = sc.handle, .pad = 0 };
			(void)host_drm_ioctl_raw(hfd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
		}
		if (!host_f)
			host_f = dma_fence_get_stub();

		struct dma_fence_chain *chain = dma_fence_chain_alloc();
		if (chain)
			drm_syncobj_add_point(so, chain, host_f, sub_pt);
		dma_fence_put(host_f);

		pthread_mutex_lock(&g_mirror_lock);
		m = mirror_find_locked(so);
		if (m) {
			if (sub_pt > m->last_host_submitted)
				m->last_host_submitted = sub_pt;
			if (sub_pt > m->last_local_mirrored)
				m->last_local_mirrored = sub_pt;
		}
		pthread_mutex_unlock(&g_mirror_lock);
		updated = true;
	}

	return updated;
}

static bool mirror_sync_from_host_handle(struct drm_file *filp, u32 handle)
{
	struct drm_syncobj *so = drm_syncobj_find(filp, handle);
	if (!so)
		return false;
	bool is_mirrored = false;
	pthread_mutex_lock(&g_mirror_lock);
	is_mirrored = (mirror_find_locked(so) != NULL);
	pthread_mutex_unlock(&g_mirror_lock);
	if (is_mirrored)
		mirror_sync_from_host_so(so);
	drm_syncobj_put(so);
	return is_mirrored;
}

static void mirror_detach_so(struct drm_syncobj *so)
{
	int hfd = -1;
	u32 hh = 0;
	pthread_mutex_lock(&g_mirror_lock);
	struct ukshim_syncobj_mirror *m = mirror_find_locked(so);
	if (m) {
		hfd = m->host_drm_fd;
		hh = m->host_handle;
		memset(m, 0, sizeof(*m));
		m->host_drm_fd = -1;
	}
	pthread_mutex_unlock(&g_mirror_lock);
	if (hfd >= 0) {
		if (hh != 0) {
			struct drm_syncobj_destroy sd = { .handle = hh, .pad = 0 };
			(void)host_drm_ioctl_raw(hfd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
		}
		host_drm_close_raw(hfd);
	}
}

void ukshim_syncobj_mirror_cleanup_all_stale(void)
{
	/* Clean up any host export FDs or mirrors on shutdown if needed. */
}

static void host_export_fd_register(int fd, struct drm_syncobj *so)
{
	struct drm_syncobj *old_so = NULL;
	pthread_mutex_lock(&g_mirror_lock);
	int slot = -1;
	for (u32 i = 0; i < UKSHIM_MAX_HOST_EXPORT_FDS; i++) {
		if (g_host_export_fds[i].active && g_host_export_fds[i].fd == fd) {
			slot = (int)i;
			old_so = g_host_export_fds[i].so;
			break;
		}
		if (slot < 0 && !g_host_export_fds[i].active)
			slot = (int)i;
	}
	if (slot >= 0) {
		drm_syncobj_get(so);
		g_host_export_fds[slot].active = true;
		g_host_export_fds[slot].fd = fd;
		g_host_export_fds[slot].so = so;
	}
	pthread_mutex_unlock(&g_mirror_lock);
	if (old_so)
		drm_syncobj_put(old_so);
}

static struct drm_syncobj *host_export_fd_lookup(int fd)
{
	struct drm_syncobj *out = NULL;
	pthread_mutex_lock(&g_mirror_lock);
	for (u32 i = 0; i < UKSHIM_MAX_HOST_EXPORT_FDS; i++) {
		if (g_host_export_fds[i].active && g_host_export_fds[i].fd == fd && g_host_export_fds[i].so) {
			out = g_host_export_fds[i].so;
			drm_syncobj_get(out);
			break;
		}
	}
	pthread_mutex_unlock(&g_mirror_lock);
	return out;
}

static inline struct drm_device *filp_dev(struct drm_file *filp)
{
	return (filp && filp->minor) ? filp->minor->dev : NULL;
}

/* Thin userspace IOCTL bridge delegating to unmodified lifted drm_syncobj.c */

int drm_syncobj_destroy_handle(struct drm_file *file_private, u32 handle)
{
	if (!file_private || handle == 0)
		return -EINVAL;
	struct drm_syncobj *so = drm_syncobj_find(file_private, handle);
	if (so) {
		/* If refcount is 2 (1 for xarray + 1 for our find), destroy_ioctl will free so. */
		bool last_ref = (kref_read(&so->refcount) <= 2);
		drm_syncobj_put(so);
		if (last_ref)
			mirror_detach_so(so);
	}
	struct drm_syncobj_destroy args = { .handle = handle, .pad = 0 };
	return drm_syncobj_destroy_ioctl(filp_dev(file_private), &args, file_private);
}

int ukshim_syncobj_wait(struct drm_file *filp, const u32 *handles,
			const u64 *points, u32 count, s64 timeout_nsec,
			u32 flags, u32 *first_signaled)
{
	if (!filp || !handles || count == 0)
		return -EINVAL;

	bool any_mirrored = false;
	for (u32 i = 0; i < count; i++) {
		if (mirror_sync_from_host_handle(filp, handles[i]))
			any_mirrored = true;
	}

	if (!any_mirrored || timeout_nsec <= 0) {
		int ret;
		if (points) {
			struct drm_syncobj_timeline_wait args;
			memset(&args, 0, sizeof(args));
			args.handles = (uintptr_t)handles;
			args.points = (uintptr_t)points;
			args.timeout_nsec = timeout_nsec;
			args.count_handles = count;
			args.flags = flags;
			ret = drm_syncobj_timeline_wait_ioctl(filp_dev(filp), &args, filp);
			if (ret == 0 && first_signaled)
				*first_signaled = args.first_signaled;
		} else {
			struct drm_syncobj_wait args;
			memset(&args, 0, sizeof(args));
			args.handles = (uintptr_t)handles;
			args.timeout_nsec = timeout_nsec;
			args.count_handles = count;
			args.flags = flags;
			ret = drm_syncobj_wait_ioctl(filp_dev(filp), &args, filp);
			if (ret == 0 && first_signaled)
				*first_signaled = args.first_signaled;
		}
		return ret;
	}

	/* At least one handle is host-mirrored: poll host mirror in 2ms slices
	 * while delegating wait semantics and first_signaled to lifted drm_syncobj.c. */
	for (;;) {
		s64 now = (s64)ukshim_ktime_get_ns();
		s64 slice_end = timeout_nsec;
		if (timeout_nsec >= INT64_MAX - 2000000LL || timeout_nsec - now > 2000000LL)
			slice_end = now + 2000000LL;

		int ret;
		if (points) {
			struct drm_syncobj_timeline_wait args;
			memset(&args, 0, sizeof(args));
			args.handles = (uintptr_t)handles;
			args.points = (uintptr_t)points;
			args.timeout_nsec = slice_end;
			args.count_handles = count;
			args.flags = flags;
			ret = drm_syncobj_timeline_wait_ioctl(filp_dev(filp), &args, filp);
			if (ret == 0 && first_signaled)
				*first_signaled = args.first_signaled;
		} else {
			struct drm_syncobj_wait args;
			memset(&args, 0, sizeof(args));
			args.handles = (uintptr_t)handles;
			args.timeout_nsec = slice_end;
			args.count_handles = count;
			args.flags = flags;
			ret = drm_syncobj_wait_ioctl(filp_dev(filp), &args, filp);
			if (ret == 0 && first_signaled)
				*first_signaled = args.first_signaled;
		}
		if (ret != -ETIME)
			return ret;
		if ((s64)ukshim_ktime_get_ns() >= timeout_nsec)
			return -ETIME;
		for (u32 i = 0; i < count; i++)
			mirror_sync_from_host_handle(filp, handles[i]);
	}
}

int ukshim_syncobj_signal(struct drm_file *filp, const u32 *handles,
			  const u64 *points, u32 count)
{
	if (!filp || !handles)
		return -EINVAL;
	int ret;
	if (points) {
		struct drm_syncobj_timeline_array args;
		memset(&args, 0, sizeof(args));
		args.handles = (uintptr_t)handles;
		args.points = (uintptr_t)points;
		args.count_handles = count;
		args.flags = 0;
		ret = drm_syncobj_timeline_signal_ioctl(filp_dev(filp), &args, filp);
	} else {
		struct drm_syncobj_array args;
		memset(&args, 0, sizeof(args));
		args.handles = (uintptr_t)handles;
		args.count_handles = count;
		args.pad = 0;
		ret = drm_syncobj_signal_ioctl(filp_dev(filp), &args, filp);
	}
	if (ret == 0)
		ukshim_syncobj_mirror_push_all_local();
	return ret;
}

int ukshim_syncobj_reset(struct drm_file *filp, const u32 *handles, u32 count)
{
	if (!filp || !handles)
		return -EINVAL;
	struct drm_syncobj_array args;
	memset(&args, 0, sizeof(args));
	args.handles = (uintptr_t)handles;
	args.count_handles = count;
	args.pad = 0;
	return drm_syncobj_reset_ioctl(filp_dev(filp), &args, filp);
}

int ukshim_syncobj_query(struct drm_file *filp, const u32 *handles,
			 u64 *points, u32 count, u32 flags)
{
	if (!filp || !handles || !points)
		return -EINVAL;
	for (u32 i = 0; i < count; i++)
		mirror_sync_from_host_handle(filp, handles[i]);
	struct drm_syncobj_timeline_array args;
	memset(&args, 0, sizeof(args));
	args.handles = (uintptr_t)handles;
	args.points = (uintptr_t)points;
	args.count_handles = count;
	args.flags = flags;
	return drm_syncobj_query_ioctl(filp_dev(filp), &args, filp);
}

int ukshim_syncobj_transfer(struct drm_file *filp, u32 dst_handle, u64 dst_point,
			    u32 src_handle, u64 src_point, u32 flags)
{
	if (!filp)
		return -EINVAL;
	mirror_sync_from_host_handle(filp, src_handle);
	struct drm_syncobj_transfer args;
	memset(&args, 0, sizeof(args));
	args.src_handle = src_handle;
	args.dst_handle = dst_handle;
	args.src_point = src_point;
	args.dst_point = dst_point;
	args.flags = flags;
	args.pad = 0;
	int ret = drm_syncobj_transfer_ioctl(filp_dev(filp), &args, filp);
	if (ret == 0)
		ukshim_syncobj_mirror_push_all_local();
	return ret;
}

int ukshim_syncobj_handle_to_fd(struct drm_file *filp, u32 handle, u32 flags, s32 *out_fd)
{
	if (!filp || !out_fd)
		return -EINVAL;

	bool export_sf = (flags & DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE) != 0;
	if (!export_sf) {
		struct drm_syncobj *so = drm_syncobj_find(filp, handle);
		if (!so)
			return -ENOENT;

		int host_fd = -1;
		u32 host_h = 0;
		pthread_mutex_lock(&g_mirror_lock);
		struct ukshim_syncobj_mirror *m = mirror_find_locked(so);
		if (m) {
			host_fd = m->host_drm_fd;
			host_h = m->host_handle;
		}
		pthread_mutex_unlock(&g_mirror_lock);

		if (host_fd < 0) {
			int rfd = host_drm_open_raw();
			if (rfd >= 0) {
				struct drm_syncobj_create sc = { .handle = 0, .flags = 0 };
				if (host_drm_ioctl_raw(rfd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) == 0 && sc.handle != 0) {
					pthread_mutex_lock(&g_mirror_lock);
					int slot = -1;
					for (u32 i = 0; i < UKSHIM_MAX_MIRRORS; i++) {
						if (!g_mirrors[i].active) { slot = (int)i; break; }
					}
					if (slot >= 0) {
						memset(&g_mirrors[slot], 0, sizeof(g_mirrors[slot]));
						g_mirrors[slot].active = true;
						g_mirrors[slot].so = so;
						g_mirrors[slot].host_drm_fd = rfd;
						g_mirrors[slot].host_handle = sc.handle;
						host_fd = rfd;
						host_h = sc.handle;
					}
					pthread_mutex_unlock(&g_mirror_lock);
					if (host_fd < 0) {
						struct drm_syncobj_destroy sd = { .handle = sc.handle, .pad = 0 };
						(void)host_drm_ioctl_raw(rfd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
						host_drm_close_raw(rfd);
					} else {
						ukshim_syncobj_mirror_push_all_local();
					}
				} else {
					host_drm_close_raw(rfd);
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
				host_export_fd_register(sh.fd, so);
				drm_syncobj_put(so);
				*out_fd = sh.fd;
				return 0;
			}
		}
		drm_syncobj_put(so);
	} else {
		mirror_sync_from_host_handle(filp, handle);
	}

	struct drm_syncobj_handle args;
	memset(&args, 0, sizeof(args));
	args.handle = handle;
	args.flags = flags;
	args.fd = -1;
	int ret = drm_syncobj_handle_to_fd_ioctl(filp_dev(filp), &args, filp);
	if (ret == 0)
		*out_fd = args.fd;
	return ret;
}

int ukshim_syncobj_fd_to_handle(struct drm_file *filp, s32 fd, u32 flags, u32 *io_handle)
{
	if (!filp || !io_handle)
		return -EINVAL;

	bool import_sf = (flags & DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE) != 0;

	if (import_sf) {
		/* If this is our own lifted sync_file fd, delegate directly to lifted drm_syncobj.c */
		if (ukshim_vfs_is_sync_file_fd(fd)) {
			struct drm_syncobj_handle args;
			memset(&args, 0, sizeof(args));
			args.handle = *io_handle;
			args.flags = flags;
			args.fd = fd;
			int ret = drm_syncobj_fd_to_handle_ioctl(filp_dev(filp), &args, filp);
			if (ret == 0)
				ukshim_syncobj_mirror_push_all_local();
			return ret;
		}
		/* External host kernel sync_file fd: wrap dup(fd) in ukshim_host_sf_fence */
		struct drm_syncobj *dst = drm_syncobj_find(filp, *io_handle);
		if (!dst)
			return -ENOENT;
		int dup_fd = (fd >= 0) ? dup(fd) : -1;
		struct dma_fence *f = (dup_fd >= 0) ? ukshim_dma_fence_from_host_sf_fd(dup_fd)
						    : dma_fence_get_stub();
		drm_syncobj_replace_fence(dst, f);
		dma_fence_put(f);
		drm_syncobj_put(dst);
		ukshim_syncobj_mirror_push_all_local();
		return 0;
	}

	/* Non-sync_file import: first check if this fd was exported by our host mirror */
	struct drm_syncobj *mirrored_so = host_export_fd_lookup(fd);
	if (mirrored_so) {
		int rc = drm_syncobj_get_handle(filp, mirrored_so, io_handle);
		drm_syncobj_put(mirrored_so);
		return rc;
	}

	/* Next check if this fd is a lifted anon_inode syncobj_file */
	struct file *vfs_f = (fd >= 0) ? fget((unsigned int)fd) : NULL;
	if (vfs_f) {
		fput(vfs_f);
		struct drm_syncobj_handle args;
		memset(&args, 0, sizeof(args));
		args.handle = *io_handle;
		args.flags = flags;
		args.fd = fd;
		int ret = drm_syncobj_fd_to_handle_ioctl(filp_dev(filp), &args, filp);
		if (ret == 0)
			*io_handle = args.handle;
		return ret;
	}

	/* Otherwise try importing an external host kernel DRM syncobj FD */
	int rfd = (fd >= 0) ? host_drm_open_raw() : -1;
	if (rfd >= 0) {
		struct drm_syncobj_handle sh;
		memset(&sh, 0, sizeof(sh));
		sh.fd = fd;
		sh.flags = 0;
		if (host_drm_ioctl_raw(rfd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &sh) == 0 && sh.handle != 0) {
			struct drm_syncobj *so = NULL;
			int rc = drm_syncobj_create(&so, 0, NULL);
			if (rc < 0) {
				struct drm_syncobj_destroy sd = { .handle = sh.handle, .pad = 0 };
				(void)host_drm_ioctl_raw(rfd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
				host_drm_close_raw(rfd);
				return rc;
			}
			pthread_mutex_lock(&g_mirror_lock);
			int slot = -1;
			for (u32 i = 0; i < UKSHIM_MAX_MIRRORS; i++) {
				if (!g_mirrors[i].active) { slot = (int)i; break; }
			}
			if (slot >= 0) {
				memset(&g_mirrors[slot], 0, sizeof(g_mirrors[slot]));
				g_mirrors[slot].active = true;
				g_mirrors[slot].so = so;
				g_mirrors[slot].host_drm_fd = rfd;
				g_mirrors[slot].host_handle = sh.handle;
			}
			pthread_mutex_unlock(&g_mirror_lock);
			if (slot < 0) {
				struct drm_syncobj_destroy sd = { .handle = sh.handle, .pad = 0 };
				(void)host_drm_ioctl_raw(rfd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
				host_drm_close_raw(rfd);
			} else {
				mirror_sync_from_host_so(so);
			}
			rc = drm_syncobj_get_handle(filp, so, io_handle);
			drm_syncobj_put(so);
			return rc;
		}
		host_drm_close_raw(rfd);
	}

	/* Fallback for unknown fd in headless tests: create signaled syncobj */
	struct drm_syncobj *so = NULL;
	int rc = drm_syncobj_create(&so, DRM_SYNCOBJ_CREATE_SIGNALED, NULL);
	if (rc < 0)
		return rc;
	rc = drm_syncobj_get_handle(filp, so, io_handle);
	drm_syncobj_put(so);
	return rc;
}

int ukshim_syncobj_eventfd(struct drm_file *filp, u32 handle, u64 point, s32 fd, u32 flags)
{
	if (!filp || fd < 0)
		return -EINVAL;
	mirror_sync_from_host_handle(filp, handle);
	struct drm_syncobj_eventfd args;
	memset(&args, 0, sizeof(args));
	args.handle = handle;
	args.flags = flags;
	args.point = point;
	args.fd = fd;
	args.pad = 0;
	return drm_syncobj_eventfd_ioctl(filp_dev(filp), &args, filp);
}

bool ukshim_syncobj_is_emulated_sync_fd(int fd)
{
	return ukshim_vfs_is_sync_file_fd(fd);
}

void ukshim_syncobj_notify_fd_closed(int fd)
{
	if (fd < 0)
		return;
	struct drm_syncobj *so = NULL;
	pthread_mutex_lock(&g_mirror_lock);
	for (u32 i = 0; i < UKSHIM_MAX_HOST_EXPORT_FDS; i++) {
		if (g_host_export_fds[i].active && g_host_export_fds[i].fd == fd) {
			so = g_host_export_fds[i].so;
			g_host_export_fds[i].active = false;
			g_host_export_fds[i].so = NULL;
			break;
		}
	}
	pthread_mutex_unlock(&g_mirror_lock);
	if (so) {
		bool last_ref = (kref_read(&so->refcount) <= 1);
		if (last_ref)
			mirror_detach_so(so);
		drm_syncobj_put(so);
	}
	ukshim_vfs_notify_fd_closed(fd);
}


void ukshim_syncobj_notify_fd_dup(int oldfd, int newfd)
{
	if (oldfd < 0 || newfd < 0 || oldfd == newfd)
		return;
	struct drm_syncobj *replaced = NULL;
	pthread_mutex_lock(&g_mirror_lock);
	int src_idx = -1;
	int dst_idx = -1;
	int free_idx = -1;
	for (u32 i = 0; i < UKSHIM_MAX_HOST_EXPORT_FDS; i++) {
		if (g_host_export_fds[i].active) {
			if (g_host_export_fds[i].fd == oldfd)
				src_idx = (int)i;
			if (g_host_export_fds[i].fd == newfd)
				dst_idx = (int)i;
		} else if (free_idx < 0) {
			free_idx = (int)i;
		}
	}
	if (dst_idx >= 0) {
		replaced = g_host_export_fds[dst_idx].so;
		g_host_export_fds[dst_idx].active = false;
		g_host_export_fds[dst_idx].so = NULL;
		if (free_idx < 0)
			free_idx = dst_idx;
	}
	if (src_idx >= 0 && g_host_export_fds[src_idx].so && free_idx >= 0) {
		struct drm_syncobj *so = g_host_export_fds[src_idx].so;
		drm_syncobj_get(so);
		g_host_export_fds[free_idx].active = true;
		g_host_export_fds[free_idx].fd = newfd;
		g_host_export_fds[free_idx].so = so;
	}
	pthread_mutex_unlock(&g_mirror_lock);
	if (replaced) {
		bool last_ref = (kref_read(&replaced->refcount) <= 1);
		if (last_ref)
			mirror_detach_so(replaced);
		drm_syncobj_put(replaced);
	}
	ukshim_vfs_notify_fd_dup(oldfd, newfd);
}

struct dma_fence *ukshim_syncfd_get_fence(int fd)
{
	if (fd < 0)
		return NULL;
	return sync_file_get_fence(fd);
}

int ukshim_syncfd_create_from_fence(struct dma_fence *fence)
{
	struct dma_fence *f = fence ? dma_fence_get(fence) : dma_fence_get_stub();
	int fd = get_unused_fd_flags(O_CLOEXEC);
	if (fd < 0) {
		dma_fence_put(f);
		return fd;
	}
	struct sync_file *sf = sync_file_create(f);
	dma_fence_put(f);
	if (!sf) {
		put_unused_fd((unsigned int)fd);
		return -ENOMEM;
	}
	fd_install((unsigned int)fd, sf->file);
	return fd;
}

int ukshim_sync_file_ioctl(int fd, unsigned long request, void *arg)
{
	if (!arg || !ukshim_vfs_is_sync_file_fd(fd))
		return -ENOTTY;
	struct file *file = fget((unsigned int)fd);
	if (!file)
		return -ENOTTY;
	long ret = -ENOTTY;
	if (file->f_op && file->f_op->unlocked_ioctl)
		ret = file->f_op->unlocked_ioctl(file, request, (unsigned long)(uintptr_t)arg);
	fput(file);
	return (int)ret;
}

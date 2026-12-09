/* SPDX-License-Identifier: MIT */
/*
 * Checkpoint v18 regression test for the headed Wayland vkmark freeze
 * (vkmark_freeze.txt lines 5950-6471) and lifted drm_syncobj.c host mirror.
 *
 * Reproduces the exact failure sequence:
 *   1. 4 swapchain release timeline syncobjs exported via HANDLE_TO_FD(flags=0)
 *      to a host DRM mirror and re-imported via FD_TO_HANDLE(flags=0).
 *   2. TIMELINE_WAIT(count=4, pt=3, flags=WAIT_AVAILABLE, timeout=INT64_MAX)
 *      blocks until the Wayland compositor submits an UNSIGNALED release fence
 *      at point 3 on swapchain image #2.
 *   3. Verifies TIMELINE_WAIT returns 0 with first_signaled == 2.
 *   4. Verifies TRANSFER(src=rel[2]@3 -> tmp@0) + HANDLE_TO_FD(tmp, EXPORT_SYNC_FILE)
 *      returns 0 with a valid sync_file FD (previously returned -EINVAL ->
 *      VK_ERROR_OUT_OF_DEVICE_MEMORY -> orphaned fence #24 -> hang).
 *   5. Verifies the exported sync_file FD stays unsignaled until the compositor
 *      signals the host fence, then wakes poll(POLLIN) asynchronously.
 *   6. Verifies local TIMELINE_SIGNAL mirrors back to the host compositor.
 */
#include <cassert>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <pthread.h>
#include <sys/eventfd.h>
#include <unistd.h>

extern "C" {
#ifndef __user
#define __user
#endif
#include "drm/drm.h"
#include "panthor_emu.h"
struct ukshim_syncobj_host_ops {
	int (*open_drm)(void *ctx);
	int (*ioctl_drm)(void *ctx, int fd, unsigned long req, void *arg);
	int (*close_drm)(void *ctx, int fd);
	void *ctx;
};
void ukshim_syncobj_set_host_ops(const struct ukshim_syncobj_host_ops *ops);
void ukshim_syncobj_notify_fd_closed(int fd);
}

static int g_checks = 0;
#define CHECK(cond) do { \
	g_checks++; \
	if (!(cond)) { \
		fprintf(stderr, "FAIL [%s:%d]: %s (errno=%d)\n", __FILE__, __LINE__, #cond, errno); \
		exit(1); \
	} \
} while (0)

struct mock_host_syncobj {
	bool active;
	uint32_t handle;
	uint64_t submitted_point;
	uint64_t signaled_point;
	int unsignaled_sf_efd; /* host sync_file eventfd for unsignaled submitted_point */
};

struct mock_host_drm {
	pthread_mutex_t lock;
	uint32_t next_handle;
	mock_host_syncobj objs[32];
	uint64_t mirrored_signal_calls;
	uint64_t last_mirrored_point;
};

static mock_host_drm g_mock;

static mock_host_syncobj *mock_find_locked(uint32_t h)
{
	for (auto &o : g_mock.objs) {
		if (o.active && o.handle == h)
			return &o;
	}
	return nullptr;
}

static int mock_open_drm(void *ctx)
{
	(void)ctx;
	/* Return a real dummy fd (eventfd) so close/fd checks stay valid. */
	return eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
}

static int mock_close_drm(void *ctx, int fd)
{
	(void)ctx;
	if (fd >= 0)
		close(fd);
	return 0;
}

static int mock_ioctl_drm(void *ctx, int fd, unsigned long req, void *arg)
{
	(void)ctx;
	(void)fd;
	pthread_mutex_lock(&g_mock.lock);
	int rc = -1;

	if (req == DRM_IOCTL_SYNCOBJ_CREATE) {
		auto *sc = (struct drm_syncobj_create *)arg;
		for (auto &o : g_mock.objs) {
			if (!o.active) {
				o.active = true;
				o.handle = ++g_mock.next_handle;
				o.submitted_point = (sc->flags & DRM_SYNCOBJ_CREATE_SIGNALED) ? 1 : 0;
				o.signaled_point = o.submitted_point;
				o.unsignaled_sf_efd = -1;
				sc->handle = o.handle;
				rc = 0;
				break;
			}
		}
	} else if (req == DRM_IOCTL_SYNCOBJ_DESTROY) {
		auto *sd = (struct drm_syncobj_destroy *)arg;
		mock_host_syncobj *o = mock_find_locked(sd->handle);
		if (o) {
			if (o->unsignaled_sf_efd >= 0)
				close(o->unsignaled_sf_efd);
			o->active = false;
			o->unsignaled_sf_efd = -1;
			rc = 0;
		}
	} else if (req == DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD) {
		auto *sh = (struct drm_syncobj_handle *)arg;
		mock_host_syncobj *o = mock_find_locked(sh->handle);
		if (o) {
			if (sh->flags & DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE) {
				if (o->unsignaled_sf_efd >= 0) {
					sh->fd = dup(o->unsignaled_sf_efd);
					rc = (sh->fd >= 0) ? 0 : -1;
				} else if (o->signaled_point > 0) {
					sh->fd = eventfd(1, EFD_NONBLOCK | EFD_CLOEXEC);
					rc = (sh->fd >= 0) ? 0 : -1;
				}
			} else {
				sh->fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
				rc = (sh->fd >= 0) ? 0 : -1;
			}
		}
	} else if (req == DRM_IOCTL_SYNCOBJ_TRANSFER) {
		auto *tr = (struct drm_syncobj_transfer *)arg;
		mock_host_syncobj *src = mock_find_locked(tr->src_handle);
		mock_host_syncobj *dst = mock_find_locked(tr->dst_handle);
		if (src && dst && src->submitted_point >= tr->src_point) {
			if (dst->unsignaled_sf_efd >= 0) {
				close(dst->unsignaled_sf_efd);
				dst->unsignaled_sf_efd = -1;
			}
			if (src->signaled_point >= tr->src_point) {
				dst->signaled_point = 1;
				dst->submitted_point = 1;
			} else if (src->unsignaled_sf_efd >= 0) {
				dst->unsignaled_sf_efd = dup(src->unsignaled_sf_efd);
				dst->submitted_point = 1;
				dst->signaled_point = 0;
			}
			rc = 0;
		}
	} else if (req == DRM_IOCTL_SYNCOBJ_QUERY) {
		auto *ta = (struct drm_syncobj_timeline_array *)arg;
		const uint32_t *hs = (const uint32_t *)(uintptr_t)ta->handles;
		uint64_t *pts = (uint64_t *)(uintptr_t)ta->points;
		rc = 0;
		for (uint32_t i = 0; i < ta->count_handles; i++) {
			mock_host_syncobj *o = mock_find_locked(hs[i]);
			if (!o) { rc = -1; break; }
			pts[i] = (ta->flags & DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED)
				? o->submitted_point
				: o->signaled_point;
		}
	} else if (req == DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL) {
		auto *ta = (struct drm_syncobj_timeline_array *)arg;
		const uint32_t *hs = (const uint32_t *)(uintptr_t)ta->handles;
		const uint64_t *pts = (const uint64_t *)(uintptr_t)ta->points;
		rc = 0;
		for (uint32_t i = 0; i < ta->count_handles; i++) {
			mock_host_syncobj *o = mock_find_locked(hs[i]);
			if (!o) { rc = -1; break; }
			if (pts[i] > o->signaled_point) o->signaled_point = pts[i];
			if (pts[i] > o->submitted_point) o->submitted_point = pts[i];
			g_mock.mirrored_signal_calls++;
			g_mock.last_mirrored_point = pts[i];
		}
	}

	pthread_mutex_unlock(&g_mock.lock);
	return rc;
}

struct compositor_arg {
	uint32_t target_host_handle;
	int sf_efd;
};

static void *compositor_submit_unsignaled_thread(void *arg)
{
	auto *ca = (compositor_arg *)arg;
	usleep(15000); /* 15ms after main thread enters TIMELINE_WAIT(WAIT_AVAILABLE) */
	pthread_mutex_lock(&g_mock.lock);
	mock_host_syncobj *o = mock_find_locked(ca->target_host_handle);
	if (o) {
		o->unsignaled_sf_efd = dup(ca->sf_efd);
		o->submitted_point = 3;
		/* Intentionally keep signaled_point == 2 (unsignaled on host!) */
	}
	pthread_mutex_unlock(&g_mock.lock);
	return nullptr;
}

int main()
{
	memset(&g_mock, 0, sizeof(g_mock));
	pthread_mutex_init(&g_mock.lock, nullptr);

	struct ukshim_syncobj_host_ops ops = {};
	ops.open_drm = mock_open_drm;
	ops.ioctl_drm = mock_ioctl_drm;
	ops.close_drm = mock_close_drm;
	ops.ctx = &g_mock;
	ukshim_syncobj_set_host_ops(&ops);

	panthor_emu_set_firmware_dir(PANTHOR_TEST_FW_DIR);
	int fd = panthor_emu_open_drm("/dev/dri/renderD128", 0, 0);
	CHECK(fd >= 0);

	/* Create 4 swapchain release timelines, export via HANDLE_TO_FD(flags=0) to attach
	 * host mirrors, and re-import via FD_TO_HANDLE(flags=0) like Mesa Wayland WSI. */
	uint32_t raw_h[4] = {};
	uint32_t rel_h[4] = {};
	int exp_fds[4] = { -1, -1, -1, -1 };
	uint32_t host_h[4] = {};

	for (int i = 0; i < 4; i++) {
		struct drm_syncobj_create sc = {};
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) == 0);
		raw_h[i] = sc.handle;

		struct drm_syncobj_handle sh = {};
		sh.handle = raw_h[i];
		sh.flags = 0;
		sh.fd = -1;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sh) == 0);
		CHECK(sh.fd >= 0);
		exp_fds[i] = sh.fd;
		host_h[i] = (uint32_t)(i + 1);

		struct drm_syncobj_handle imp = {};
		imp.fd = exp_fds[i];
		imp.flags = 0;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imp) == 0);
		CHECK(imp.handle != 0);
		rel_h[i] = imp.handle;

		/* Advance timeline to signaled point 2 (simulating frames 1..2 completed). */
		uint64_t pt2 = 2;
		struct drm_syncobj_timeline_array ta = {};
		ta.handles = (uintptr_t)&rel_h[i];
		ta.points = (uintptr_t)&pt2;
		ta.count_handles = 1;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &ta) == 0);
	}
	CHECK(g_mock.mirrored_signal_calls >= 4);
	CHECK(g_mock.last_mirrored_point == 2);

	/* Immediate poll for point 3 must return -ETIME (matching vkmark_freeze.txt lines 5773-5949). */
	for (int i = 0; i < 4; i++) {
		uint64_t pt3 = 3;
		struct drm_syncobj_timeline_wait tw = {};
		tw.handles = (uintptr_t)&rel_h[i];
		tw.points = (uintptr_t)&pt3;
		tw.timeout_nsec = 0;
		tw.count_handles = 1;
		tw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == -1);
		CHECK(errno == ETIME);
	}

	/* Compositor submits an UNSIGNALED fence at point 3 on swapchain image #2. */
	int comp_sf_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
	CHECK(comp_sf_efd >= 0);
	compositor_arg carg = { .target_host_handle = host_h[2], .sf_efd = comp_sf_efd };
	pthread_t ctid;
	CHECK(pthread_create(&ctid, nullptr, compositor_submit_unsignaled_thread, &carg) == 0);

	/* Main thread blocks in count=4 TIMELINE_WAIT(WAIT_AVAILABLE, timeout=INT64_MAX). */
	uint64_t pts3[4] = { 3, 3, 3, 3 };
	struct drm_syncobj_timeline_wait tw4 = {};
	tw4.handles = (uintptr_t)rel_h;
	tw4.points = (uintptr_t)pts3;
	tw4.timeout_nsec = INT64_MAX;
	tw4.count_handles = 4;
	tw4.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw4) == 0);
	CHECK(tw4.first_signaled == 2);
	pthread_join(ctid, nullptr);

	/* Exact failing sequence from vkmark_freeze.txt lines 6243-6248:
	 * CREATE -> TRANSFER(src=rel[2]@3 -> dst=tmp@0) -> HANDLE_TO_FD(EXPORT_SYNC_FILE). */
	struct drm_syncobj_create sc_tmp = {};
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc_tmp) == 0);

	struct drm_syncobj_transfer tr = {};
	tr.src_handle = rel_h[2];
	tr.src_point = 3;
	tr.dst_handle = sc_tmp.handle;
	tr.dst_point = 0;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TRANSFER, &tr) == 0);

	struct drm_syncobj_handle exp_sf = {};
	exp_sf.handle = sc_tmp.handle;
	exp_sf.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
	exp_sf.fd = -1;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &exp_sf) == 0);
	CHECK(exp_sf.fd >= 0);

	/* Exported sync_file FD must be UNSIGNALED while compositor fence is still pending. */
	struct pollfd pfd = { .fd = exp_sf.fd, .events = POLLIN, .revents = 0 };
	CHECK(poll(&pfd, 1, 0) == 0);

	/* Compositor finishes scanout and signals the host sync_file -> exported FD wakes up! */
	uint64_t one = 1;
	CHECK(write(comp_sf_efd, &one, sizeof(one)) == (ssize_t)sizeof(one));
	CHECK(poll(&pfd, 1, 500) == 1);

	/* Now non-WAIT_AVAILABLE TIMELINE_WAIT on rel_h[2]@3 must also succeed immediately! */
	uint64_t pt3 = 3;
	struct drm_syncobj_timeline_wait tw_sig = {};
	tw_sig.handles = (uintptr_t)&rel_h[2];
	tw_sig.points = (uintptr_t)&pt3;
	tw_sig.timeout_nsec = INT64_MAX;
	tw_sig.count_handles = 1;
	tw_sig.flags = 0;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw_sig) == 0);

	/* Cleanup */
	close(exp_sf.fd);
	ukshim_syncobj_notify_fd_closed(exp_sf.fd);
	close(comp_sf_efd);
	struct drm_syncobj_destroy sd = { .handle = sc_tmp.handle, .pad = 0 };
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == 0);
	for (int i = 0; i < 4; i++) {
		close(exp_fds[i]);
		ukshim_syncobj_notify_fd_closed(exp_fds[i]);
		sd.handle = rel_h[i];
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == 0);
		sd.handle = raw_h[i];
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == 0);
	}
	CHECK(panthor_emu_close_drm(fd) == 0);
	ukshim_syncobj_set_host_ops(nullptr);

	printf("ALL v18 VKMARK HOST-MIRROR REGRESSION CHECKS PASSED (%d checks)\n", g_checks);
	return 0;
}

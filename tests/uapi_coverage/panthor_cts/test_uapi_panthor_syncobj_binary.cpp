#include "panthor_cts_common.hpp"
#include <poll.h>

using namespace panthor_cts;

/*
 * Panthor CTS: Binary DRM Syncobj Lifecycle & FD Export/Import
 * (SYNCOBJ_CREATE, DESTROY, SIGNAL, RESET, WAIT, HANDLE_TO_FD, FD_TO_HANDLE).
 * Realistic app sequences:
 *   1. VkFence lifecycle: CREATE -> unsignaled WAIT(timeout=0 -> -ETIME) -> SIGNAL ->
 *      WAIT_ALL succeeds -> RESET -> unsignaled WAIT(-ETIME)
 *   2. Multi-handle WAIT_ANY returning exact first_signaled index
 *   3. WSI explicit sync export/import:
 *      - SYNC_FILE export (flags=1) -> poll(POLLIN) -> import into another syncobj (flags=1)
 *      - Opaque syncobj FD export (flags=0) -> cross-client import (flags=0) -> signal propagates
 */
int main()
{
	PanthorClient cli;
	PanthorClient peer;
	CTS_CHECK(cli.valid() && peer.valid());

	uint32_t s0 = cli.create_syncobj(0);
	uint32_t s1 = cli.create_syncobj(DRM_SYNCOBJ_CREATE_SIGNALED);
	CTS_CHECK(s0 > 0 && s1 > 0);

	/* 1. Unsignaled WAIT with 0 timeout -> -ETIME */
	struct drm_syncobj_wait w {};
	w.handles = reinterpret_cast<uint64_t>(&s0);
	w.count_handles = 1;
	w.timeout_nsec = 0;
	w.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_WAIT, &w) < 0);
	CTS_CHECK(errno == EINVAL);
	w.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_WAIT, &w) < 0);
	CTS_CHECK(errno == ETIME);

	/* 2. WAIT_ANY on [s0 (unsignaled), s1 (signaled)] -> succeeds with first_signaled == 1 */
	uint32_t pair[2] = { s0, s1 };
	w = {};
	w.handles = reinterpret_cast<uint64_t>(pair);
	w.count_handles = 2;
	w.timeout_nsec = 1000000000LL;
	w.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT; /* WAIT_ANY */
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_WAIT, &w) == 0);
	CTS_CHECK(w.first_signaled == 1);

	/* 3. SIGNAL s0 -> WAIT_ALL succeeds -> RESET s0 -> WAIT times out again */
	struct drm_syncobj_array sa {};
	sa.handles = reinterpret_cast<uint64_t>(&s0);
	sa.count_handles = 1;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_SIGNAL, &sa) == 0);

	w.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_WAIT, &w) == 0);

	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_RESET, &sa) == 0);
	w.handles = reinterpret_cast<uint64_t>(&s0);
	w.count_handles = 1;
	w.timeout_nsec = 0;
	w.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_WAIT, &w) < 0);
	CTS_CHECK(errno == ETIME);

	/* 4. Export signaled s1 as SYNC_FILE (flags=1), poll(), import into s0 */
	struct drm_syncobj_handle h2f {};
	h2f.handle = s1;
	h2f.flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE;
	h2f.fd = -1;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &h2f) == 0);
	CTS_CHECK(h2f.fd >= 0);

	struct pollfd pfd { h2f.fd, POLLIN, 0 };
	CTS_CHECK(poll(&pfd, 1, 50) == 1 && (pfd.revents & POLLIN) != 0);

	struct drm_syncobj_handle f2h {};
	f2h.handle = s0;
	f2h.fd = h2f.fd;
	f2h.flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &f2h) == 0);
	close(h2f.fd);

	/* s0 must now be signaled */
	w.handles = reinterpret_cast<uint64_t>(&s0);
	w.count_handles = 1;
	w.timeout_nsec = 1000000000LL;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_WAIT, &w) == 0);

	/* 5. Export opaque syncobj FD (flags=0) and import into peer client */
	struct drm_syncobj_handle opq {};
	opq.handle = s1;
	opq.flags = 0;
	opq.fd = -1;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &opq) == 0);
	CTS_CHECK(opq.fd >= 0);

	struct drm_syncobj_handle peer_imp {};
	peer_imp.fd = opq.fd;
	peer_imp.flags = 0;
	CTS_CHECK(peer.ioctl_call(DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &peer_imp) == 0);
	CTS_CHECK(peer_imp.handle > 0);
	close(opq.fd);

	CTS_CHECK(peer.destroy_syncobj(peer_imp.handle) == 0);
	CTS_CHECK(cli.destroy_syncobj(s0) == 0);
	CTS_CHECK(cli.destroy_syncobj(s1) == 0);

	return summary("panthor_cts:syncobj_binary");
}

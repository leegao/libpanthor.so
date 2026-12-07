#include "panthor_cts_common.hpp"
#include <poll.h>
#include <sys/eventfd.h>

using namespace panthor_cts;

/*
 * Panthor CTS: Timeline DRM Syncobj & EventFD Notification
 * (SYNCOBJ_TIMELINE_SIGNAL, TIMELINE_WAIT, QUERY, TRANSFER, EVENTFD).
 * Realistic app sequences:
 *   1. VK_KHR_timeline_semaphore: signal pt=5 -> QUERY returns 5 -> TIMELINE_WAIT(pt=5) ok ->
 *      TIMELINE_WAIT(pt=10, timeout=0) returns -ETIME -> signal pt=10 -> TIMELINE_WAIT(pt=10) ok
 *   2. SYNCOBJ_TRANSFER: transfer timeline pt=10 into binary syncobj -> binary WAIT succeeds
 *   3. Wayland wp_linux_drm_syncobj_manager_v1: register SYNCOBJ_EVENTFD on future pt=15 ->
 *      poll() returns 0 (not ready) -> TIMELINE_SIGNAL(pt=15) -> poll() returns POLLIN!
 *   4. Negative EVENTFD compliance: non-zero pad -> -EINVAL, unknown flags -> -EINVAL
 */
int main()
{
	PanthorClient cli;
	CTS_CHECK(cli.valid());

	uint32_t tl = cli.create_syncobj(0);
	uint32_t bin = cli.create_syncobj(0);
	CTS_CHECK(tl > 0 && bin > 0);

	/* 1. Signal timeline to point 5 and query */
	uint64_t pt = 5;
	struct drm_syncobj_timeline_array ta {};
	ta.handles = reinterpret_cast<uint64_t>(&tl);
	ta.points = reinterpret_cast<uint64_t>(&pt);
	ta.count_handles = 1;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &ta) == 0);

	uint64_t queried = 0;
	ta.points = reinterpret_cast<uint64_t>(&queried);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_QUERY, &ta) == 0);
	CTS_CHECK(queried == 5);

	/* Wait for point 5 succeeds; wait for point 10 with timeout=0 returns -ETIME */
	uint64_t wpt = 5;
	struct drm_syncobj_timeline_wait tw {};
	tw.handles = reinterpret_cast<uint64_t>(&tl);
	tw.points = reinterpret_cast<uint64_t>(&wpt);
	tw.count_handles = 1;
	tw.timeout_nsec = 1000000000LL;
	tw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == 0);

	wpt = 10;
	tw.timeout_nsec = 0;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) < 0);
	CTS_CHECK(errno == EINVAL);
	tw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) < 0);
	CTS_CHECK(errno == ETIME);

	/* Signal point 10 and verify wait succeeds */
	pt = 10;
	ta.points = reinterpret_cast<uint64_t>(&pt);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &ta) == 0);
	tw.timeout_nsec = 1000000000LL;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == 0);

	/* 2. Transfer timeline point 10 -> binary syncobj */
	struct drm_syncobj_transfer tr {};
	tr.src_handle = tl;
	tr.dst_handle = bin;
	tr.src_point = 10;
	tr.dst_point = 0;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_TRANSFER, &tr) == 0);

	struct drm_syncobj_wait bw {};
	bw.handles = reinterpret_cast<uint64_t>(&bin);
	bw.count_handles = 1;
	bw.timeout_nsec = 1000000000LL;
	bw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_WAIT, &bw) == 0);

	/* 3. SYNCOBJ_EVENTFD on future point 15 */
	int efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
	CTS_CHECK(efd >= 0);

	struct drm_syncobj_eventfd ev {};
	ev.handle = tl;
	ev.flags = 0;
	ev.point = 15;
	ev.fd = efd;
	ev.pad = 0;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_EVENTFD, &ev) == 0);

	struct pollfd pfd { efd, POLLIN, 0 };
	CTS_CHECK(poll(&pfd, 1, 0) == 0); /* not yet signaled */

	pt = 15;
	ta.points = reinterpret_cast<uint64_t>(&pt);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &ta) == 0);
	CTS_CHECK(poll(&pfd, 1, 50) == 1 && (pfd.revents & POLLIN) != 0);

	/* 4. Negative EVENTFD checks */
	ev.pad = 1;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_EVENTFD, &ev) < 0);
	CTS_CHECK(errno == EINVAL);

	ev.pad = 0;
	ev.flags = 0xFEU; /* invalid flags */
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_EVENTFD, &ev) < 0);
	CTS_CHECK(errno == EINVAL);

	close(efd);
	CTS_CHECK(cli.destroy_syncobj(bin) == 0);
	CTS_CHECK(cli.destroy_syncobj(tl) == 0);

	return summary("panthor_cts:syncobj_timeline");
}

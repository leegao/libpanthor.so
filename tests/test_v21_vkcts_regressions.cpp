#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>

#ifndef __user
#define __user
#endif
#include "drm/drm.h"
#include "drm/panthor_drm.h"
extern "C" void ukshim_syncobj_notify_fd_closed(int fd);
extern "C" void ukshim_syncobj_notify_fd_dup(int oldfd, int newfd);
#include "panthor_emu.h"

#include "kbase_ko_host_abi.h"
#include "gpu/arm/midgard/mali_kbase_ioctl.h"

#define CHECK(cond) do { \
	if (!(cond)) { \
		std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		std::abort(); \
	} \
} while (0)

/* Regression for dEQP-VK.api.external.semaphore.opaque_fd.dup2_permanent:
 * Verify that duplicating an exported syncobj fd over another exported syncobj
 * fd via dup2() remaps ukshim's VFS/syncobj fd table so FD_TO_HANDLE imports
 * the new target syncobj rather than the stale replaced syncobj. */
static void test_panthor_syncobj_dup2_remap() {
	setenv("PANTHOR_EMU_FW_DIR", PANTHOR_TEST_FW_DIR, 1);
	int drm_fd = panthor_emu_open_drm("/dev/dri/renderD128", O_RDWR, 0);
	CHECK(drm_fd >= 0);

	struct drm_syncobj_create sc1 = { 0, 0 };
	struct drm_syncobj_create sc2 = { 0, 0 };
	CHECK(panthor_emu_ioctl_drm(drm_fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc1) == 0);
	CHECK(panthor_emu_ioctl_drm(drm_fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc2) == 0);

	struct drm_syncobj_handle exp1 = { sc1.handle, 0, -1, 0 };
	struct drm_syncobj_handle exp2 = { sc2.handle, 0, -1, 0 };
	CHECK(panthor_emu_ioctl_drm(drm_fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &exp1) == 0);
	CHECK(panthor_emu_ioctl_drm(drm_fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &exp2) == 0);
	CHECK(exp1.fd >= 0 && exp2.fd >= 0 && exp1.fd != exp2.fd);

	/* Overwrite exp2.fd with exp1.fd and mirror into ukshim (as LD_PRELOAD dup2 does) */
	CHECK(dup2(exp1.fd, exp2.fd) == exp2.fd);
	ukshim_syncobj_notify_fd_dup(exp1.fd, exp2.fd);

	/* Import exp2.fd -> must alias sc1.handle, NOT sc2.handle */
	struct drm_syncobj_handle imp = { 0, 0, exp2.fd, 0 };
	CHECK(panthor_emu_ioctl_drm(drm_fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imp) == 0);
	CHECK(imp.handle != 0);

	/* Signal sc1.handle */
	uint32_t sig_h = sc1.handle;
	struct drm_syncobj_array sa = { (uintptr_t)&sig_h, 1, 0 };
	CHECK(panthor_emu_ioctl_drm(drm_fd, DRM_IOCTL_SYNCOBJ_SIGNAL, &sa) == 0);

	/* Waiting on imp.handle must succeed immediately */
	uint32_t wait_h = imp.handle;
	struct drm_syncobj_wait sw;
	std::memset(&sw, 0, sizeof(sw));
	sw.handles = (uintptr_t)&wait_h;
	sw.count_handles = 1;
	sw.timeout_nsec = 0;
	sw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
	CHECK(panthor_emu_ioctl_drm(drm_fd, DRM_IOCTL_SYNCOBJ_WAIT, &sw) == 0);

	/* Waiting on sc2.handle must still time out (-ETIME), proving sc2 was untouched */
	uint32_t wait_h2 = sc2.handle;
	sw.handles = (uintptr_t)&wait_h2;
	sw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
	int r2 = panthor_emu_ioctl_drm(drm_fd, DRM_IOCTL_SYNCOBJ_WAIT, &sw);
	CHECK(r2 < 0 && errno == ETIME);

	ukshim_syncobj_notify_fd_closed(exp1.fd);
	close(exp1.fd);
	ukshim_syncobj_notify_fd_closed(exp2.fd);
	close(exp2.fd);

	struct drm_syncobj_destroy sd = { 0, 0 };
	sd.handle = sc1.handle;
	CHECK(panthor_emu_ioctl_drm(drm_fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == 0);
	sd.handle = sc2.handle;
	CHECK(panthor_emu_ioctl_drm(drm_fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == 0);
	sd.handle = imp.handle;
	CHECK(panthor_emu_ioctl_drm(drm_fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == 0);
	panthor_emu_close_drm(drm_fd);
}

/* Regression for dEQP-VK.memory.allocation.basic.size_128.forward.count_1000:
 * Verify mali_kbase_ko supports >1024 concurrent memory allocations without
 * hitting a premature ENOMEM table cap. */
static void test_kbase_high_alloc_count() {
	struct kbase_ko_device *dev = kbase_ko_device_create(nullptr);
	CHECK(dev != nullptr);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	CHECK(kctx != nullptr);

	struct kbase_ioctl_set_flags sf = { 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_SET_FLAGS, &sf) == 0);

	constexpr size_t kCount = 1200;
	std::vector<uint64_t> vas;
	vas.reserve(kCount);
	for (size_t i = 0; i < kCount; i++) {
		union kbase_ioctl_mem_alloc ma;
		std::memset(&ma, 0, sizeof(ma));
		ma.in.va_pages = 1;
		ma.in.commit_pages = 1;
		ma.in.flags = 0x0f | (1ULL << 29); /* non-SAME_VA (no 64-cookie cap) */
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_ALLOC, &ma) == 0);
		CHECK(ma.out.gpu_va != 0);
		vas.push_back(ma.out.gpu_va);
	}

	for (uint64_t va : vas) {
		struct kbase_ioctl_mem_free mf = { va };
		CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_MEM_FREE, &mf) == 0);
	}

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
}

int main() {
	test_panthor_syncobj_dup2_remap();
	test_kbase_high_alloc_count();
	std::printf("test_v21_vkcts_regressions: ALL PASSED\n");
	return 0;
}

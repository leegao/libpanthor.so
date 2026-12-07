#include "panthor_cts_common.hpp"

using namespace panthor_cts;

/*
 * Panthor CTS: DRM PRIME Export & Import (PRIME_HANDLE_TO_FD, PRIME_FD_TO_HANDLE)
 * across two independent Panthor DRM clients (simulating App -> Wayland/X11 Compositor WSI).
 * Realistic app sequence:
 *   1. Client A allocates an 8 KiB swapchain BO, writes pixel pattern via mmap()
 *   2. Client A exports BO to dma-buf/memfd FD via DRM_IOCTL_PRIME_HANDLE_TO_FD(DRM_CLOEXEC|DRM_RDWR)
 *   3. Client B imports the FD via DRM_IOCTL_PRIME_FD_TO_HANDLE
 *   4. Client B queries imported BO via BO_QUERY_INFO, mmaps it, verifies zero-copy pixel readback,
 *      writes compositor ack pattern, and Client A sees the update immediately
 *   5. Negative compliance: invalid GEM handle on export (-ENOENT), invalid FD on import (-EBADF)
 */
int main()
{
	PanthorClient app;
	PanthorClient compositor;
	CTS_CHECK(app.valid() && compositor.valid());

	uint32_t bo_a = app.create_bo(8192);
	CTS_CHECK(bo_a > 0);

	auto *ptr_a = static_cast<uint32_t *>(app.mmap_bo(app.bo_mmap_offset(bo_a), 8192));
	CTS_CHECK(ptr_a != MAP_FAILED);
	if (ptr_a == MAP_FAILED)
		return summary("panthor_cts:prime_dmabuf");

	ptr_a[0] = 0x11223344U;
	ptr_a[1024] = 0x55667788U;

	/* Export from Client A */
	struct drm_prime_handle exp {};
	exp.handle = bo_a;
	exp.flags = DRM_CLOEXEC | DRM_RDWR;
	exp.fd = -1;
	CTS_CHECK(app.ioctl_call(DRM_IOCTL_PRIME_HANDLE_TO_FD, &exp) == 0);
	CTS_CHECK(exp.fd >= 0);

	/* Import into Client B */
	struct drm_prime_handle imp {};
	imp.fd = exp.fd;
	CTS_CHECK(compositor.ioctl_call(DRM_IOCTL_PRIME_FD_TO_HANDLE, &imp) == 0);
	CTS_CHECK(imp.handle > 0);

	/* Client B queries imported BO info */
	struct drm_panthor_bo_query_info qi {};
	qi.handle = imp.handle;
	CTS_CHECK(compositor.ioctl_call(DRM_IOCTL_PANTHOR_BO_QUERY_INFO, &qi) == 0);
	CTS_CHECK(qi.create_flags == 0);

	/* Verify zero-copy visibility in both directions */
	auto *ptr_b = static_cast<uint32_t *>(compositor.mmap_bo(compositor.bo_mmap_offset(imp.handle), 8192));
	CTS_CHECK(ptr_b != MAP_FAILED);
	if (ptr_b != MAP_FAILED) {
		CTS_CHECK(ptr_b[0] == 0x11223344U);
		CTS_CHECK(ptr_b[1024] == 0x55667788U);
		ptr_b[1] = 0xCAFEBABEU;
		CTS_CHECK(ptr_a[1] == 0xCAFEBABEU);
		CTS_CHECK(compositor.munmap_bo(ptr_b, 8192) == 0);
	}

	/* Negative compliance */
	struct drm_prime_handle bad_exp {};
	bad_exp.handle = 0x9999U;
	CTS_CHECK(app.ioctl_call(DRM_IOCTL_PRIME_HANDLE_TO_FD, &bad_exp) < 0);
	CTS_CHECK(errno == ENOENT);

	struct drm_prime_handle bad_imp {};
	bad_imp.fd = -1;
	CTS_CHECK(compositor.ioctl_call(DRM_IOCTL_PRIME_FD_TO_HANDLE, &bad_imp) < 0);
	CTS_CHECK(errno == EBADF);

	close(exp.fd);
	CTS_CHECK(compositor.close_gem(imp.handle) == 0);
	CTS_CHECK(app.munmap_bo(ptr_a, 8192) == 0);
	CTS_CHECK(app.close_gem(bo_a) == 0);

	return summary("panthor_cts:prime_dmabuf");
}

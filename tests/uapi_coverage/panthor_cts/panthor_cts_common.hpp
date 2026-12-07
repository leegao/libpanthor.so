#ifndef PANTHOR_CTS_COMMON_HPP
#define PANTHOR_CTS_COMMON_HPP

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <time.h>

extern "C" {
#include "panthor_emu.h"
}

#ifndef __user
#define __user
#endif
#include <drm/drm.h>
#include <drm/panthor_drm.h>

#ifndef DRM_IOCTL_SYNCOBJ_EVENTFD
struct drm_syncobj_eventfd_uapi {
	__u32 handle;
	__u32 flags;
	__u64 point;
	__s32 fd;
	__u32 pad;
};
#define DRM_IOCTL_SYNCOBJ_EVENTFD_UAPI DRM_IOWR(0xCF, struct drm_syncobj_eventfd_uapi)
#endif

namespace panthor_cts {

inline int g_pass = 0;
inline int g_fail = 0;

inline void check_impl(bool cond, const char *expr, const char *file, int line)
{
	if (cond) {
		g_pass++;
	} else {
		std::fprintf(stderr, "FAIL [%s:%d]: %s (errno=%d: %s)\n",
			     file, line, expr, errno, std::strerror(errno));
		g_fail++;
	}
}

#define CTS_CHECK(expr) ::panthor_cts::check_impl((expr), #expr, __FILE__, __LINE__)

inline int summary(const char *suite_name)
{
	std::printf("[%s] pass=%d fail=%d\n", suite_name, g_pass, g_fail);
	return g_fail == 0 ? 0 : 1;
}

class PanthorClient {
public:
	PanthorClient()
	{
		fd_ = panthor_emu_open_drm("/dev/dri/renderD128", O_RDWR, 0);
	}
	~PanthorClient()
	{
		if (fd_ >= 0)
			panthor_emu_close_drm(fd_);
	}
	PanthorClient(const PanthorClient &) = delete;
	PanthorClient &operator=(const PanthorClient &) = delete;

	int fd() const { return fd_; }
	bool valid() const { return fd_ >= 0; }

	int ioctl_call(unsigned long req, void *arg) const
	{
		errno = 0;
		return panthor_emu_ioctl_drm(fd_, req, arg);
	}

	void *mmap_bo(uint64_t offset, size_t len, int prot = PROT_READ | PROT_WRITE) const
	{
		errno = 0;
		return panthor_emu_mmap_drm(nullptr, len, prot, MAP_SHARED, fd_,
					    static_cast<int64_t>(offset));
	}

	int munmap_bo(void *ptr, size_t len) const
	{
		return panthor_emu_munmap_drm(ptr, len);
	}

	uint32_t create_vm() const
	{
		struct drm_panthor_vm_create vc {};
		if (ioctl_call(DRM_IOCTL_PANTHOR_VM_CREATE, &vc) != 0)
			return 0;
		return vc.id;
	}

	int destroy_vm(uint32_t vm_id) const
	{
		struct drm_panthor_vm_destroy vd {};
		vd.id = vm_id;
		return ioctl_call(DRM_IOCTL_PANTHOR_VM_DESTROY, &vd);
	}

	uint32_t create_bo(uint64_t size, uint32_t flags = 0, uint32_t exclusive_vm_id = 0) const
	{
		struct drm_panthor_bo_create bc {};
		bc.size = size;
		bc.flags = flags;
		bc.exclusive_vm_id = exclusive_vm_id;
		if (ioctl_call(DRM_IOCTL_PANTHOR_BO_CREATE, &bc) != 0)
			return 0;
		return bc.handle;
	}

	int close_gem(uint32_t handle) const
	{
		struct drm_gem_close gc {};
		gc.handle = handle;
		return ioctl_call(DRM_IOCTL_GEM_CLOSE, &gc);
	}

	uint64_t bo_mmap_offset(uint32_t handle) const
	{
		struct drm_panthor_bo_mmap_offset mo {};
		mo.handle = handle;
		if (ioctl_call(DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &mo) != 0)
			return 0;
		return mo.offset;
	}

	int vm_bind_sync(uint32_t vm_id, uint32_t op_flags, uint32_t bo_handle,
			 uint64_t bo_offset, uint64_t va, uint64_t size) const
	{
		struct drm_panthor_vm_bind_op op {};
		op.flags = op_flags;
		op.bo_handle = bo_handle;
		op.bo_offset = bo_offset;
		op.va = va;
		op.size = size;

		struct drm_panthor_vm_bind vb {};
		vb.vm_id = vm_id;
		vb.flags = 0;
		vb.ops.stride = sizeof(op);
		vb.ops.count = 1;
		vb.ops.array = reinterpret_cast<uint64_t>(&op);
		return ioctl_call(DRM_IOCTL_PANTHOR_VM_BIND, &vb);
	}

	uint32_t create_syncobj(uint32_t flags = 0) const
	{
		struct drm_syncobj_create sc {};
		sc.flags = flags;
		if (ioctl_call(DRM_IOCTL_SYNCOBJ_CREATE, &sc) != 0)
			return 0;
		return sc.handle;
	}

	int destroy_syncobj(uint32_t handle) const
	{
		struct drm_syncobj_destroy sd {};
		sd.handle = handle;
		return ioctl_call(DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
	}

private:
	int fd_ = -1;
};

/* Minimal Valhall CSF bytecode encoders for realistic GPU command stream tests. */
inline int64_t abs_timeout_ns(int64_t delta_ns)
{
	struct timespec ts {};
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec + delta_ns;
}

inline uint64_t csf_nop() { return 0ULL; }

inline uint64_t csf_mov48(uint8_t dst_reg, uint64_t imm48)
{
	return (1ULL << 56) | (static_cast<uint64_t>(dst_reg) << 48) | (imm48 & 0xFFFFFFFFFFFFULL);
}

inline uint64_t csf_mov32(uint8_t dst_reg, uint32_t imm32)
{
	return (2ULL << 56) | (static_cast<uint64_t>(dst_reg) << 48) | static_cast<uint64_t>(imm32);
}

inline uint64_t csf_sync_set32(uint8_t addr_reg, uint8_t data_reg)
{
	return (38ULL << 56) | (static_cast<uint64_t>(addr_reg) << 40) |
	       (static_cast<uint64_t>(data_reg) << 32);
}

inline uint64_t csf_sync_add32(uint8_t addr_reg, uint8_t data_reg)
{
	return (37ULL << 56) | (static_cast<uint64_t>(addr_reg) << 40) |
	       (static_cast<uint64_t>(data_reg) << 32);
}

} // namespace panthor_cts

#endif

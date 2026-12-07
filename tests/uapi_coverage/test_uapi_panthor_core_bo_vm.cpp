// SPDX-License-Identifier: MIT
// E2E Panthor UAPI Coverage: DRM Core Discovery + Device Query + VM + BO Lifecycle
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef __user
#define __user
#endif
#include <drm/drm.h>
#include <drm/panthor_drm.h>

#include "panthor_emu.h"

static int g_checks = 0;
#define CHECK(cond) do { \
	g_checks++; \
	if (!(cond)) { \
		std::fprintf(stderr, "FAIL [%s:%d]: %s (errno=%d)\n", __FILE__, __LINE__, #cond, errno); \
		std::exit(1); \
	} \
} while (0)

int main()
{
	panthor_emu_reset_all();
	const char *fw = std::getenv("PANTHOR_EMU_FW_DIR");
	panthor_emu_set_firmware_dir((fw && fw[0]) ? fw : "../firmware");

	/* Step 1: Open /dev/dri/renderD128 and query DRM_IOCTL_VERSION + DRM_IOCTL_GET_CAP */
	int fd = panthor_emu_open_drm("/dev/dri/renderD128", O_RDWR | O_CLOEXEC, 0);
	CHECK(fd >= 0);

	char name_buf[32] = {}, date_buf[32] = {}, desc_buf[64] = {};
	struct drm_version ver {};
	ver.name_len = sizeof(name_buf);
	ver.name = name_buf;
	ver.date_len = sizeof(date_buf);
	ver.date = date_buf;
	ver.desc_len = sizeof(desc_buf);
	ver.desc = desc_buf;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_VERSION, &ver) == 0);
	CHECK(std::strcmp(name_buf, "panthor") == 0);
	CHECK(ver.version_major >= 1);

	const uint64_t caps[] = {
		DRM_CAP_PRIME,
		DRM_CAP_SYNCOBJ,
		DRM_CAP_SYNCOBJ_TIMELINE,
		DRM_CAP_DUMB_BUFFER,
		DRM_CAP_TIMESTAMP_MONOTONIC,
	};
	for (uint64_t cap : caps) {
		struct drm_get_cap gc {};
		gc.capability = cap;
		CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_GET_CAP, &gc) == 0);
		if (cap == DRM_CAP_SYNCOBJ || cap == DRM_CAP_SYNCOBJ_TIMELINE)
			CHECK(gc.value == 1);
	}

	/* Step 2: DRM_IOCTL_PANTHOR_DEV_QUERY (all 5 query types) */
	struct drm_panthor_gpu_info gpu_info {};
	struct drm_panthor_dev_query dq {};
	dq.type = DRM_PANTHOR_DEV_QUERY_GPU_INFO;
	dq.size = sizeof(gpu_info);
	dq.pointer = reinterpret_cast<uint64_t>(&gpu_info);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_DEV_QUERY, &dq) == 0);
	CHECK(gpu_info.gpu_id != 0);

	struct drm_panthor_csif_info csif_info {};
	dq.type = DRM_PANTHOR_DEV_QUERY_CSIF_INFO;
	dq.size = sizeof(csif_info);
	dq.pointer = reinterpret_cast<uint64_t>(&csif_info);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_DEV_QUERY, &dq) == 0);
	CHECK(csif_info.csg_slot_count > 0 && csif_info.cs_slot_count > 0);

	struct drm_panthor_timestamp_info ts_info {};
	dq.type = DRM_PANTHOR_DEV_QUERY_TIMESTAMP_INFO;
	dq.size = sizeof(ts_info);
	dq.pointer = reinterpret_cast<uint64_t>(&ts_info);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_DEV_QUERY, &dq) == 0);
	CHECK(ts_info.timestamp_frequency > 0);

	struct drm_panthor_group_priorities_info prio_info {};
	dq.type = DRM_PANTHOR_DEV_QUERY_GROUP_PRIORITIES_INFO;
	dq.size = sizeof(prio_info);
	dq.pointer = reinterpret_cast<uint64_t>(&prio_info);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_DEV_QUERY, &dq) == 0);
	CHECK(prio_info.allowed_mask != 0);

	struct drm_panthor_mmu_info mmu_info {};
	dq.type = DRM_PANTHOR_DEV_QUERY_MMU_INFO;
	dq.size = sizeof(mmu_info);
	dq.pointer = reinterpret_cast<uint64_t>(&mmu_info);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_DEV_QUERY, &dq) == 0);
	CHECK(mmu_info.page_size_bitmap != 0);

	/* Step 3: DRM_IOCTL_PANTHOR_SET_USER_MMIO_OFFSET */
	struct drm_panthor_set_user_mmio_offset mmio_off {};
	mmio_off.offset = DRM_PANTHOR_USER_MMIO_OFFSET_64BIT;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_SET_USER_MMIO_OFFSET, &mmio_off) == 0);

	/* Step 4: VM_CREATE + VM_GET_STATE */
	struct drm_panthor_vm_create vm_c {};
	vm_c.user_va_range = 1ULL << 40;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_CREATE, &vm_c) == 0);
	CHECK(vm_c.id != 0);

	struct drm_panthor_vm_get_state vm_st {};
	vm_st.vm_id = vm_c.id;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_GET_STATE, &vm_st) == 0);
	CHECK(vm_st.state == DRM_PANTHOR_VM_STATE_USABLE);

	/* Step 5: BO_CREATE + BO_SET_LABEL + BO_QUERY_INFO + BO_MMAP_OFFSET + mmap + BO_SYNC */
	struct drm_panthor_bo_create bo_c {};
	bo_c.size = 4096;
	bo_c.flags = 0;
	bo_c.exclusive_vm_id = vm_c.id;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_CREATE, &bo_c) == 0);
	CHECK(bo_c.handle != 0);

	const char *label = "uapi_coverage_ubo";
	struct drm_panthor_bo_set_label bo_lbl {};
	bo_lbl.handle = bo_c.handle;
	bo_lbl.label = reinterpret_cast<uint64_t>(label);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_SET_LABEL, &bo_lbl) == 0);

	struct drm_panthor_bo_query_info bo_qi {};
	bo_qi.handle = bo_c.handle;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_QUERY_INFO, &bo_qi) == 0);

	struct drm_panthor_bo_mmap_offset bo_mo {};
	bo_mo.handle = bo_c.handle;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &bo_mo) == 0);

	void *bo_ptr = panthor_emu_mmap_drm(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, static_cast<int64_t>(bo_mo.offset));
	CHECK(bo_ptr != MAP_FAILED && bo_ptr != nullptr);
	std::memset(bo_ptr, 0x5A, 4096);

	struct drm_panthor_bo_sync_op sync_op {};
	sync_op.handle = bo_c.handle;
	sync_op.offset = 0;
	sync_op.size = 4096;
	sync_op.type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH;
	struct drm_panthor_bo_sync bo_sync {};
	bo_sync.ops = DRM_PANTHOR_OBJ_ARRAY(1, &sync_op);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_SYNC, &bo_sync) == 0);

	/* Step 6: VM_BIND (MAP -> UNMAP) */
	struct drm_panthor_vm_bind_op bind_op {};
	bind_op.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP | DRM_PANTHOR_VM_BIND_OP_MAP_NOEXEC;
	bind_op.bo_handle = bo_c.handle;
	bind_op.bo_offset = 0;
	bind_op.va = 0x10000000ULL;
	bind_op.size = 4096;

	struct drm_panthor_vm_bind vb {};
	vb.vm_id = vm_c.id;
	vb.flags = 0;
	vb.ops = DRM_PANTHOR_OBJ_ARRAY(1, &bind_op);
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_BIND, &vb) == 0);

	bind_op.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_UNMAP;
	bind_op.bo_handle = 0;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_BIND, &vb) == 0);

	/* Step 7: Teardown (munmap, GEM_CLOSE, VM_DESTROY, close) */
	CHECK(panthor_emu_munmap_drm(bo_ptr, 4096) == 0);
	struct drm_gem_close gc {};
	gc.handle = bo_c.handle;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_GEM_CLOSE, &gc) == 0);

	struct drm_panthor_vm_destroy vm_d {};
	vm_d.id = vm_c.id;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_VM_DESTROY, &vm_d) == 0);
	CHECK(panthor_emu_close_drm(fd) == 0);

	std::printf("[PASS] test_uapi_panthor_core_bo_vm (%d checks)\n", g_checks);
	return 0;
}

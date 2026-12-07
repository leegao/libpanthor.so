#include "panthor_cts_common.hpp"
#include <string>

using namespace panthor_cts;

/*
 * Panthor CTS: BO Lifecycle (BO_CREATE, BO_MMAP_OFFSET, BO_SET_LABEL, BO_SYNC, BO_QUERY_INFO).
 * Realistic app sequences:
 *   1. Host-visible staging buffer: BO_CREATE -> BO_SET_LABEL -> BO_QUERY_INFO ->
 *      BO_MMAP_OFFSET -> mmap() -> CPU write -> BO_SYNC(TO_DEV) -> BO_SYNC(TO_CPU) -> readback
 *   2. Device-local NO_MMAP texture BO + VM-exclusive BO
 *   3. Negative compliance: zero-size BO, invalid flags, NO_MMAP mmap rejection,
 *      BO_SET_LABEL > 4096 bytes, BO_SYNC out-of-bounds offset/size, invalid handle
 */
int main()
{
	PanthorClient cli;
	CTS_CHECK(cli.valid());

	/* Sequence 1: Host-visible staging buffer full lifecycle */
	uint32_t bo = cli.create_bo(8192, 0, 0);
	CTS_CHECK(bo > 0);

	/* Tag BO with Vulkan debug label, replace label, then clear label */
	struct drm_panthor_bo_set_label lbl {};
	lbl.handle = bo;
	lbl.label = reinterpret_cast<uint64_t>("vk:staging_vertex_buf");
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SET_LABEL, &lbl) == 0);

	lbl.label = reinterpret_cast<uint64_t>("vk:staging_vertex_buf_v2");
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SET_LABEL, &lbl) == 0);

	lbl.label = 0; /* NULL clears label */
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SET_LABEL, &lbl) == 0);

	/* Query BO metadata */
	struct drm_panthor_bo_query_info qi {};
	qi.handle = bo;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_QUERY_INFO, &qi) == 0);
	CTS_CHECK(qi.create_flags == 0);

	/* Map to CPU, write pattern, sync TO_DEV and TO_CPU */
	uint64_t off = cli.bo_mmap_offset(bo);
	CTS_CHECK(off != 0);
	auto *ptr = static_cast<uint32_t *>(cli.mmap_bo(off, 8192));
	CTS_CHECK(ptr != MAP_FAILED);
	if (ptr != MAP_FAILED) {
		for (size_t i = 0; i < 64; i++)
			ptr[i] = static_cast<uint32_t>(0xBEEF0000U + i);

		struct drm_panthor_bo_sync_op ops[2] = {};
		ops[0].handle = bo;
		ops[0].offset = 0;
		ops[0].size = 4096;
		ops[0].type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH;
		ops[1].handle = bo;
		ops[1].offset = 4096;
		ops[1].size = 4096;
		ops[1].type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH_AND_INVALIDATE;

		struct drm_panthor_bo_sync bs {};
		bs.ops.stride = sizeof(ops[0]);
		bs.ops.count = 2;
		bs.ops.array = reinterpret_cast<uint64_t>(ops);
		CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SYNC, &bs) == 0);

		CTS_CHECK(ptr[0] == 0xBEEF0000U);
		CTS_CHECK(ptr[63] == 0xBEEF003FU);
		CTS_CHECK(cli.munmap_bo(ptr, 8192) == 0);
	}

	/* Sequence 2: NO_MMAP device-local BO & exclusive-VM private BO */
	uint32_t vm_id = cli.create_vm();
	CTS_CHECK(vm_id > 0);
	uint32_t dev_bo = cli.create_bo(4096, DRM_PANTHOR_BO_NO_MMAP, vm_id);
	CTS_CHECK(dev_bo > 0);

	struct drm_panthor_bo_query_info dev_qi {};
	dev_qi.handle = dev_bo;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_QUERY_INFO, &dev_qi) == 0);
	CTS_CHECK((dev_qi.create_flags & DRM_PANTHOR_BO_NO_MMAP) != 0);

	/* NO_MMAP BO must reject BO_MMAP_OFFSET */
	struct drm_panthor_bo_mmap_offset bad_mo {};
	bad_mo.handle = dev_bo;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &bad_mo) < 0);

	/* Sequence 3: Negative compliance checks */
	struct drm_panthor_bo_create bad_bc {};
	bad_bc.size = 0;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_CREATE, &bad_bc) < 0);
	CTS_CHECK(errno == EINVAL);

	bad_bc = {};
	bad_bc.size = 4096;
	bad_bc.flags = 0xDEADBEEFU;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_CREATE, &bad_bc) < 0);
	CTS_CHECK(errno == EINVAL);

	/* Label > 4096 bytes must fail */
	std::string long_label(5000, 'x');
	lbl.handle = bo;
	lbl.label = reinterpret_cast<uint64_t>(long_label.c_str());
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SET_LABEL, &lbl) < 0);

	/* Out-of-bounds BO_SYNC must fail */
	struct drm_panthor_bo_sync_op bad_op {};
	bad_op.handle = bo;
	bad_op.offset = 4096;
	bad_op.size = 8192; /* exceeds 8192 BO size */
	bad_op.type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH_AND_INVALIDATE;
	struct drm_panthor_bo_sync bad_bs {};
	bad_bs.ops.stride = sizeof(bad_op);
	bad_bs.ops.count = 1;
	bad_bs.ops.array = reinterpret_cast<uint64_t>(&bad_op);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SYNC, &bad_bs) < 0);

	/* Invalid handle on BO_QUERY_INFO */
	struct drm_panthor_bo_query_info inv_qi {};
	inv_qi.handle = 0x7777U;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_QUERY_INFO, &inv_qi) < 0);

	CTS_CHECK(cli.close_gem(dev_bo) == 0);
	CTS_CHECK(cli.close_gem(bo) == 0);
	CTS_CHECK(cli.destroy_vm(vm_id) == 0);

	return summary("panthor_cts:bo_lifecycle");
}

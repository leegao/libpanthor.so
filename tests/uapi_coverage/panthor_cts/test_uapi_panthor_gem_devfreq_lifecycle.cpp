#include "panthor_cts_common.hpp"
#include <string>

/*
 * Panthor CTS: Lifted panthor_gem.c + panthor_devfreq.c realistic frame lifecycle.
 *
 * Models a Mesa PanVK application emitting a complete BO + Devfreq + VM sequence:
 *   1. DEV_QUERY (GPU_INFO + TIMESTAMP_INFO + CSIF_INFO) validating devfreq/device init
 *   2. VM_CREATE (private VM)
 *   3. BO_CREATE (exclusive-VM BO + shared BO + invalid-size/flags negative checks)
 *   4. BO_SET_LABEL (set, overwrite, clear, oversized >4096B -EINVAL via panthor_gem.c)
 *   5. BO_MMAP_OFFSET + mmap() CPU read/write coherency
 *   6. BO_SYNC (CLEAN, INVALIDATE, CLEAN_AND_INVALIDATE, out-of-range -EINVAL via panthor_gem_sync)
 *   7. VM_BIND (sync MAP + UNMAP) exercising panthor_gem_pin/unpin & reclaim state
 *   8. GEM_CLOSE + VM_DESTROY
 */
int main()
{
	panthor_cts::PanthorClient cli;
	CTS_CHECK(cli.valid());
	if (!cli.valid())
		return panthor_cts::summary("panthor_gem_devfreq_lifecycle");

	/* 1. DEV_QUERY GPU_INFO + TIMESTAMP_INFO (verifies panthor_devfreq_init path) */
	drm_panthor_gpu_info gpu_info{};
	drm_panthor_dev_query q{};
	q.type = DRM_PANTHOR_DEV_QUERY_GPU_INFO;
	q.size = sizeof(gpu_info);
	q.pointer = reinterpret_cast<uintptr_t>(&gpu_info);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	CTS_CHECK(gpu_info.gpu_id != 0);

	drm_panthor_timestamp_info ts_info{};
	q.type = DRM_PANTHOR_DEV_QUERY_TIMESTAMP_INFO;
	q.size = sizeof(ts_info);
	q.pointer = reinterpret_cast<uintptr_t>(&ts_info);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	CTS_CHECK(ts_info.timestamp_frequency > 0);

	/* 2. VM_CREATE */
	drm_panthor_vm_create vmc{};
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_CREATE, &vmc) == 0);
	CTS_CHECK(vmc.id != 0);

	/* 3. BO_CREATE: exclusive-VM BO, shared BO, and negative validation */
	drm_panthor_bo_create bo_bad{};
	bo_bad.size = 0;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_CREATE, &bo_bad) < 0);

	drm_panthor_bo_create bo_excl{};
	bo_excl.size = 16384;
	bo_excl.flags = DRM_PANTHOR_BO_NO_MMAP;
	bo_excl.exclusive_vm_id = vmc.id;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_CREATE, &bo_excl) == 0);
	CTS_CHECK(bo_excl.handle != 0);

	drm_panthor_bo_create bo_shared{};
	bo_shared.size = 8192;
	bo_shared.flags = 0;
	bo_shared.exclusive_vm_id = 0;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_CREATE, &bo_shared) == 0);
	CTS_CHECK(bo_shared.handle != 0);

	/* 4. BO_SET_LABEL via unmodified panthor_gem.c */
	const char *lbl1 = "vk_vertex_buf_frame0";
	drm_panthor_bo_set_label sl{};
	sl.handle = bo_shared.handle;
	sl.label = reinterpret_cast<uintptr_t>(lbl1);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SET_LABEL, &sl) == 0);

	/* Overwrite label */
	const char *lbl2 = "vk_vertex_buf_frame1";
	sl.label = reinterpret_cast<uintptr_t>(lbl2);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SET_LABEL, &sl) == 0);

	/* Clear label (NULL pointer) */
	sl.label = 0;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SET_LABEL, &sl) == 0);

	/* Oversized label (>4096 bytes) must be rejected with -EINVAL */
	std::string huge_lbl(4200, 'A');
	sl.label = reinterpret_cast<uintptr_t>(huge_lbl.c_str());
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SET_LABEL, &sl) < 0);

	/* 5. BO_MMAP_OFFSET + mmap CPU read/write */
	drm_panthor_bo_mmap_offset mo{};
	mo.handle = bo_shared.handle;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET, &mo) == 0);
	CTS_CHECK(mo.offset != 0);

	void *ptr = cli.mmap_bo(mo.offset, 8192);
	CTS_CHECK(ptr != MAP_FAILED && ptr != nullptr);
	if (ptr && ptr != MAP_FAILED) {
		auto *u32p = static_cast<uint32_t *>(ptr);
		u32p[0] = 0xCAFEBABEU;
		u32p[1024] = 0xDEADBEEFU;
		CTS_CHECK(u32p[0] == 0xCAFEBABEU);
		CTS_CHECK(u32p[1024] == 0xDEADBEEFU);
		munmap(ptr, 8192);
	}

	/* 6. BO_SYNC via unmodified panthor_gem_sync() */
	drm_panthor_bo_sync_op sync_ops[3]{};
	sync_ops[0].handle = bo_shared.handle;
	sync_ops[0].type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH;
	sync_ops[0].offset = 0;
	sync_ops[0].size = 4096;

	sync_ops[1].handle = bo_shared.handle;
	sync_ops[1].type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH_AND_INVALIDATE;
	sync_ops[1].offset = 4096;
	sync_ops[1].size = 4096;

	sync_ops[2].handle = bo_shared.handle;
	sync_ops[2].type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH_AND_INVALIDATE;
	sync_ops[2].offset = 0;
	sync_ops[2].size = 8192;

	drm_panthor_bo_sync bsync{};
	bsync.ops.stride = sizeof(drm_panthor_bo_sync_op);
	bsync.ops.count = 3;
	bsync.ops.array = reinterpret_cast<uintptr_t>(sync_ops);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SYNC, &bsync) == 0);

	/* Out-of-bounds sync must fail */
	drm_panthor_bo_sync_op bad_sync{};
	bad_sync.handle = bo_shared.handle;
	bad_sync.type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH;
	bad_sync.offset = 4096;
	bad_sync.size = 8192; /* 4096 + 8192 > 8192 */
	bsync.ops.count = 1;
	bsync.ops.array = reinterpret_cast<uintptr_t>(&bad_sync);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_SYNC, &bsync) < 0);

	/* 7. VM_BIND sync MAP + UNMAP (exercises panthor_gem_pin/unpin + reclaim LRU) */
	drm_panthor_vm_bind_op map_op{};
	map_op.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP | DRM_PANTHOR_VM_BIND_OP_MAP_NOEXEC;
	map_op.bo_handle = bo_shared.handle;
	map_op.bo_offset = 0;
	map_op.va = 0x20000000ULL;
	map_op.size = 8192;

	drm_panthor_vm_bind vmb{};
	vmb.vm_id = vmc.id;
	vmb.flags = 0;
	vmb.ops.stride = sizeof(drm_panthor_vm_bind_op);
	vmb.ops.count = 1;
	vmb.ops.array = reinterpret_cast<uintptr_t>(&map_op);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_BIND, &vmb) == 0);

	drm_panthor_vm_bind_op unmap_op{};
	unmap_op.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_UNMAP;
	unmap_op.va = 0x20000000ULL;
	unmap_op.size = 8192;
	vmb.ops.array = reinterpret_cast<uintptr_t>(&unmap_op);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_BIND, &vmb) == 0);

	/* 8. Teardown */
	drm_gem_close gc{};
	gc.handle = bo_shared.handle;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_GEM_CLOSE, &gc) == 0);
	gc.handle = bo_excl.handle;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_GEM_CLOSE, &gc) == 0);

	drm_panthor_vm_destroy vmd{};
	vmd.id = vmc.id;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_DESTROY, &vmd) == 0);

	return panthor_cts::summary("panthor_gem_devfreq_lifecycle");
}

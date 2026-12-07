#include <time.h>
#include "panthor_cts_common.hpp"

using namespace panthor_cts;

/*
 * Panthor CTS: Asynchronous VM_BIND with Timeline & Binary Syncobjs.
 * Realistic app sequence (Mesa PanVK vkQueueBindSparse):
 *   1. Create timeline syncobj (point 0) + signaled binary syncobj
 *   2. Issue async VM_BIND(MAP) waiting on binary syncobj and signaling timeline point 1
 *   3. Wait on timeline point 1 via DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT
 *   4. Issue async VM_BIND(SYNC_ONLY) waiting on timeline point 1 and signaling point 2
 *   5. Issue async VM_BIND(UNMAP) waiting on timeline point 2 and signaling point 3
 *   6. Verify timeline query reaches point 3
 */
int main()
{
	PanthorClient cli;
	CTS_CHECK(cli.valid());

	uint32_t vm_id = cli.create_vm();
	CTS_CHECK(vm_id > 0);
	uint32_t bo = cli.create_bo(8192);
	CTS_CHECK(bo > 0);

	uint32_t bin_ready = cli.create_syncobj(DRM_SYNCOBJ_CREATE_SIGNALED);
	uint32_t tl_sync = cli.create_syncobj(0);
	CTS_CHECK(bin_ready > 0 && tl_sync > 0);

	/* Step 1: Async MAP waiting on bin_ready, signaling tl_sync @ point 1 */
	struct drm_panthor_sync_op map_syncs[2] = {};
	map_syncs[0].flags = DRM_PANTHOR_SYNC_OP_WAIT | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_SYNCOBJ;
	map_syncs[0].handle = bin_ready;
	map_syncs[1].flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
	map_syncs[1].handle = tl_sync;
	map_syncs[1].timeline_value = 1;

	struct drm_panthor_vm_bind_op op_map {};
	op_map.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP | DRM_PANTHOR_VM_BIND_OP_MAP_NOEXEC;
	op_map.bo_handle = bo;
	op_map.bo_offset = 0;
	op_map.va = 0x40000000ULL;
	op_map.size = 8192;
	op_map.syncs.stride = sizeof(map_syncs[0]);
	op_map.syncs.count = 2;
	op_map.syncs.array = reinterpret_cast<uint64_t>(map_syncs);

	struct drm_panthor_vm_bind vb {};
	vb.vm_id = vm_id;
	vb.flags = DRM_PANTHOR_VM_BIND_ASYNC;
	vb.ops.stride = sizeof(op_map);
	vb.ops.count = 1;
	vb.ops.array = reinterpret_cast<uint64_t>(&op_map);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_BIND, &vb) == 0);

	/* Step 2: Async SYNC_ONLY chaining point 1 -> point 2 */
	struct drm_panthor_sync_op sync_only_ops[2] = {};
	sync_only_ops[0].flags = DRM_PANTHOR_SYNC_OP_WAIT | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
	sync_only_ops[0].handle = tl_sync;
	sync_only_ops[0].timeline_value = 1;
	sync_only_ops[1].flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
	sync_only_ops[1].handle = tl_sync;
	sync_only_ops[1].timeline_value = 2;

	struct drm_panthor_vm_bind_op op_sync {};
	op_sync.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_SYNC_ONLY;
	op_sync.syncs.stride = sizeof(sync_only_ops[0]);
	op_sync.syncs.count = 2;
	op_sync.syncs.array = reinterpret_cast<uint64_t>(sync_only_ops);

	vb.ops.array = reinterpret_cast<uint64_t>(&op_sync);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_BIND, &vb) == 0);

	/* Step 3: Async UNMAP chaining point 2 -> point 3 */
	struct drm_panthor_sync_op unmap_syncs[2] = {};
	unmap_syncs[0].flags = DRM_PANTHOR_SYNC_OP_WAIT | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
	unmap_syncs[0].handle = tl_sync;
	unmap_syncs[0].timeline_value = 2;
	unmap_syncs[1].flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
	unmap_syncs[1].handle = tl_sync;
	unmap_syncs[1].timeline_value = 3;

	struct drm_panthor_vm_bind_op op_unmap {};
	op_unmap.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_UNMAP;
	op_unmap.va = 0x40000000ULL;
	op_unmap.size = 8192;
	op_unmap.syncs.stride = sizeof(unmap_syncs[0]);
	op_unmap.syncs.count = 2;
	op_unmap.syncs.array = reinterpret_cast<uint64_t>(unmap_syncs);

	vb.ops.array = reinterpret_cast<uint64_t>(&op_unmap);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_BIND, &vb) == 0);

	/* Wait for timeline point 3 */
	uint64_t wait_pt = 3;
	struct drm_syncobj_timeline_wait tw {};
	tw.handles = reinterpret_cast<uint64_t>(&tl_sync);
	tw.points = reinterpret_cast<uint64_t>(&wait_pt);
	tw.count_handles = 1;
	struct timespec ts_now{}; clock_gettime(CLOCK_MONOTONIC, &ts_now); tw.timeout_nsec = static_cast<int64_t>(ts_now.tv_sec) * 1000000000LL + ts_now.tv_nsec + 2000000000LL;
	tw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == 0);

	/* Verify queried point == 3 */
	uint64_t queried_pt = 0;
	struct drm_syncobj_timeline_array qa {};
	qa.handles = reinterpret_cast<uint64_t>(&tl_sync);
	qa.points = reinterpret_cast<uint64_t>(&queried_pt);
	qa.count_handles = 1;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_QUERY, &qa) == 0);
	CTS_CHECK(queried_pt == 3);

	CTS_CHECK(cli.destroy_syncobj(tl_sync) == 0);
	CTS_CHECK(cli.destroy_syncobj(bin_ready) == 0);
	CTS_CHECK(cli.close_gem(bo) == 0);
	CTS_CHECK(cli.destroy_vm(vm_id) == 0);

	return summary("panthor_cts:vm_bind_async");
}

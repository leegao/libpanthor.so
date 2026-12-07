#include "panthor_cts_common.hpp"

using namespace panthor_cts;

/*
 * Panthor CTS: CSF Group Lifecycle & Real Command Stream Execution
 * (GROUP_CREATE, GROUP_SUBMIT, GROUP_GET_STATE, GROUP_DESTROY).
 * Realistic app sequence (Vulkan frame submit):
 *   1. Allocate & VM-bind a 4 KiB command stream BO and a 4 KiB GPU output BO
 *   2. Create a 2-queue CSF scheduling group (queue 0: compute, queue 1: transfer/sync)
 *   3. Encode real Valhall CSF bytecode (MOV48 + MOV32 + SYNC_SET32) that writes
 *      0xC0FFEE42 into the output BO at GPU VA 0x50010000
 *   4. Submit both queues in a single GROUP_SUBMIT with timeline syncobj SIGNAL (pt=1)
 *   5. Wait on timeline point 1, read back CPU mmap of output BO, verify 0xC0FFEE42!
 *   6. Verify GROUP_GET_STATE == 0 (no fault/timeout), destroy group & verify double-destroy error
 */
int main()
{
	PanthorClient cli;
	CTS_CHECK(cli.valid());

	uint32_t vm_id = cli.create_vm();
	CTS_CHECK(vm_id > 0);

	const uint64_t cs_va = 0x50000000ULL;
	const uint64_t out_va = 0x50010000ULL;

	uint32_t cs_bo = cli.create_bo(4096);
	uint32_t out_bo = cli.create_bo(4096);
	CTS_CHECK(cs_bo > 0 && out_bo > 0);

	CTS_CHECK(cli.vm_bind_sync(vm_id, DRM_PANTHOR_VM_BIND_OP_TYPE_MAP, cs_bo, 0, cs_va, 4096) == 0);
	CTS_CHECK(cli.vm_bind_sync(vm_id, DRM_PANTHOR_VM_BIND_OP_TYPE_MAP | DRM_PANTHOR_VM_BIND_OP_MAP_NOEXEC,
				   out_bo, 0, out_va, 4096) == 0);

	auto *cs_ptr = static_cast<uint64_t *>(cli.mmap_bo(cli.bo_mmap_offset(cs_bo), 4096));
	auto *out_ptr = static_cast<uint32_t *>(cli.mmap_bo(cli.bo_mmap_offset(out_bo), 4096));
	CTS_CHECK(cs_ptr != MAP_FAILED && out_ptr != MAP_FAILED);
	if (cs_ptr == MAP_FAILED || out_ptr == MAP_FAILED)
		return summary("panthor_cts:group_submit");

	*out_ptr = 0;

	/* Encode CSF stream for Queue 0: write 0xC0FFEE42 to out_va */
	cs_ptr[0] = csf_mov48(0, out_va);
	cs_ptr[1] = csf_mov32(2, 0xC0FFEE42U);
	cs_ptr[2] = csf_sync_set32(0, 2);
	cs_ptr[3] = csf_nop();

	/* Encode CSF stream for Queue 1 (at +256B): add 0x10 to out_va+4 */
	cs_ptr[32] = csf_mov48(0, out_va + 8);
	cs_ptr[33] = csf_mov32(2, 0x00000077U);
	cs_ptr[34] = csf_sync_set32(0, 2);
	cs_ptr[35] = csf_nop();

	/* Query GPU_INFO for valid core masks */
	struct drm_panthor_gpu_info gi {};
	struct drm_panthor_dev_query dq {};
	dq.type = DRM_PANTHOR_DEV_QUERY_GPU_INFO;
	dq.size = sizeof(gi);
	dq.pointer = reinterpret_cast<uint64_t>(&gi);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &dq) == 0);

	/* Create 2-queue group */
	struct drm_panthor_queue_create queues[2] = {};
	queues[0].priority = 1;
	queues[0].ringbuf_size = 4096;
	queues[1].priority = 1;
	queues[1].ringbuf_size = 4096;

	struct drm_panthor_group_create gc {};
	gc.queues.stride = sizeof(queues[0]);
	gc.queues.count = 2;
	gc.queues.array = reinterpret_cast<uint64_t>(queues);
	gc.max_compute_cores = 1;
	gc.max_fragment_cores = 1;
	gc.max_tiler_cores = 1;
	gc.priority = PANTHOR_GROUP_PRIORITY_MEDIUM;
	gc.compute_core_mask = gi.shader_present;
	gc.fragment_core_mask = gi.shader_present;
	gc.tiler_core_mask = gi.tiler_present;
	gc.vm_id = vm_id;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_CREATE, &gc) == 0);
	CTS_CHECK(gc.group_handle > 0);

	/* Submit both queues in a single GROUP_SUBMIT signaling timeline syncobj */
	uint32_t tl = cli.create_syncobj(0);
	CTS_CHECK(tl > 0);

	struct drm_panthor_sync_op sig0 {};
	sig0.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
	sig0.handle = tl;
	sig0.timeline_value = 1;

	struct drm_panthor_sync_op sig1 {};
	sig1.flags = DRM_PANTHOR_SYNC_OP_SIGNAL | DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
	sig1.handle = tl;
	sig1.timeline_value = 2;

	struct drm_panthor_queue_submit qsubs[2] = {};
	qsubs[0].queue_index = 0;
	qsubs[0].stream_size = 4 * sizeof(uint64_t);
	qsubs[0].stream_addr = cs_va;
	qsubs[0].latest_flush = 1;
	qsubs[0].syncs.stride = sizeof(sig0);
	qsubs[0].syncs.count = 1;
	qsubs[0].syncs.array = reinterpret_cast<uint64_t>(&sig0);

	qsubs[1].queue_index = 1;
	qsubs[1].stream_size = 4 * sizeof(uint64_t);
	qsubs[1].stream_addr = cs_va + 32 * sizeof(uint64_t);
	qsubs[1].latest_flush = 1;
	qsubs[1].syncs.stride = sizeof(sig1);
	qsubs[1].syncs.count = 1;
	qsubs[1].syncs.array = reinterpret_cast<uint64_t>(&sig1);

	struct drm_panthor_group_submit gsub {};
	gsub.group_handle = gc.group_handle;
	gsub.queue_submits.stride = sizeof(qsubs[0]);
	gsub.queue_submits.count = 2;
	gsub.queue_submits.array = reinterpret_cast<uint64_t>(qsubs);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_SUBMIT, &gsub) == 0);

	/* Wait for timeline point 2 */
	uint64_t pt = 2;
	struct drm_syncobj_timeline_wait tw {};
	tw.handles = reinterpret_cast<uint64_t>(&tl);
	tw.points = reinterpret_cast<uint64_t>(&pt);
	tw.count_handles = 1;
	tw.timeout_nsec = abs_timeout_ns(2000000000LL);
	tw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == 0);

	/* Verify CSF bytecode actually executed and wrote to GPU output BO */
	CTS_CHECK(out_ptr[0] == 0xC0FFEE42U);
	CTS_CHECK(out_ptr[2] == 0x00000077U);

	/* Check GROUP_GET_STATE is healthy (0) */
	struct drm_panthor_group_get_state gst {};
	gst.group_handle = gc.group_handle;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_GET_STATE, &gst) == 0);
	CTS_CHECK(gst.state == 0);

	/* Destroy group + verify double-destroy & invalid GROUP_GET_STATE fail */
	struct drm_panthor_group_destroy gd {};
	gd.group_handle = gc.group_handle;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_DESTROY, &gd) == 0);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_DESTROY, &gd) < 0);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_GET_STATE, &gst) < 0);

	/* Negative GROUP_CREATE with 0 queues */
	struct drm_panthor_group_create bad_gc = gc;
	bad_gc.queues.count = 0;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_GROUP_CREATE, &bad_gc) < 0);

	CTS_CHECK(cli.destroy_syncobj(tl) == 0);
	CTS_CHECK(cli.munmap_bo(cs_ptr, 4096) == 0);
	CTS_CHECK(cli.munmap_bo(out_ptr, 4096) == 0);
	CTS_CHECK(cli.close_gem(cs_bo) == 0);
	CTS_CHECK(cli.close_gem(out_bo) == 0);
	CTS_CHECK(cli.destroy_vm(vm_id) == 0);

	return summary("panthor_cts:group_submit");
}

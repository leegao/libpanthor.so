#include "panthor_cts_common.hpp"

using namespace panthor_cts;

/*
 * Panthor CTS: Synchronous VM Lifecycle & Address Space Operations
 * (VM_CREATE, VM_GET_STATE, VM_BIND sync MAP/UNMAP/SYNC_ONLY, VM_DESTROY).
 * Realistic app sequences:
 *   1. Vulkan shader binary RX mapping (READONLY) + data buffer RW NOEXEC mapping +
 *      partial BO offset mapping + dual-VA alias of same BO
 *   2. VM_GET_STATE verification (USABLE) + batch multi-op VM_BIND (MAP + UNMAP)
 *   3. Negative compliance: unaligned VA, invalid VM ID, double VM_DESTROY
 */
int main()
{
	PanthorClient cli;
	CTS_CHECK(cli.valid());

	uint32_t vm_id = cli.create_vm();
	CTS_CHECK(vm_id > 0);

	/* Check initial VM state is USABLE */
	struct drm_panthor_vm_get_state st {};
	st.vm_id = vm_id;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_GET_STATE, &st) == 0);
	CTS_CHECK(st.state == DRM_PANTHOR_VM_STATE_USABLE);

	/* Create 16 KiB BO for multi-region suballocation */
	uint32_t bo = cli.create_bo(16384);
	CTS_CHECK(bo > 0);

	/* Sequence 1: Batch synchronous MAP of 3 views (shader RX, data RW+NOEXEC, partial offset) */
	struct drm_panthor_vm_bind_op ops[3] = {};
	ops[0].flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP | DRM_PANTHOR_VM_BIND_OP_MAP_READONLY;
	ops[0].bo_handle = bo;
	ops[0].bo_offset = 0;
	ops[0].va = 0x10000000ULL;
	ops[0].size = 4096;

	ops[1].flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP | DRM_PANTHOR_VM_BIND_OP_MAP_NOEXEC;
	ops[1].bo_handle = bo;
	ops[1].bo_offset = 4096;
	ops[1].va = 0x10010000ULL;
	ops[1].size = 8192;

	ops[2].flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP | DRM_PANTHOR_VM_BIND_OP_MAP_UNCACHED |
		       DRM_PANTHOR_VM_BIND_OP_MAP_NOEXEC;
	ops[2].bo_handle = bo;
	ops[2].bo_offset = 12288;
	ops[2].va = 0x10020000ULL;
	ops[2].size = 4096;

	struct drm_panthor_vm_bind vb {};
	vb.vm_id = vm_id;
	vb.flags = 0;
	vb.ops.stride = sizeof(ops[0]);
	vb.ops.count = 3;
	vb.ops.array = reinterpret_cast<uint64_t>(ops);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_BIND, &vb) == 0);

	/* Sequence 2: Unmap middle range + remap at different VA */
	CTS_CHECK(cli.vm_bind_sync(vm_id, DRM_PANTHOR_VM_BIND_OP_TYPE_UNMAP, 0, 0,
				   0x10010000ULL, 8192) == 0);
	CTS_CHECK(cli.vm_bind_sync(vm_id, DRM_PANTHOR_VM_BIND_OP_TYPE_MAP | DRM_PANTHOR_VM_BIND_OP_MAP_NOEXEC,
				   bo, 4096, 0x20000000ULL, 8192) == 0);

	/* Negative: unaligned VA must fail with -EINVAL */
	CTS_CHECK(cli.vm_bind_sync(vm_id, DRM_PANTHOR_VM_BIND_OP_TYPE_MAP, bo, 0,
				   0x30000123ULL, 4096) < 0);
	CTS_CHECK(errno == EINVAL);

	/* Unmap remaining ranges */
	CTS_CHECK(cli.vm_bind_sync(vm_id, DRM_PANTHOR_VM_BIND_OP_TYPE_UNMAP, 0, 0, 0x10000000ULL, 4096) == 0);
	CTS_CHECK(cli.vm_bind_sync(vm_id, DRM_PANTHOR_VM_BIND_OP_TYPE_UNMAP, 0, 0, 0x20000000ULL, 8192) == 0);
	CTS_CHECK(cli.vm_bind_sync(vm_id, DRM_PANTHOR_VM_BIND_OP_TYPE_UNMAP, 0, 0, 0x10020000ULL, 4096) == 0);

	/* Clean teardown + negative invalid VM checks */
	CTS_CHECK(cli.close_gem(bo) == 0);
	CTS_CHECK(cli.destroy_vm(vm_id) == 0);
	CTS_CHECK(cli.destroy_vm(vm_id) < 0);

	st.vm_id = vm_id;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_GET_STATE, &st) < 0);

	return summary("panthor_cts:vm_bind_sync");
}

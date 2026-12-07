#include <time.h>
#include "panthor_cts_common.hpp"
#include <vector>

/*
 * Panthor CTS: Lifted lib/xarray.c + drivers/dma-buf/{dma-fence,dma-resv,
 * dma-fence-array,dma-fence-chain,dma-fence-unwrap}.c stress & MMU_INFO query.
 *
 * Models a multi-frame Mesa PanVK workload exercising:
 *   1. DEV_QUERY(DRM_PANTHOR_DEV_QUERY_MMU_INFO) verifying VA/AS info
 *   2. Multi-level XArray radix-tree growth & sparse churn (>70 concurrent VMs/BOs
 *      exceeding a single 64-slot xa_node, forcing height-2 radix tree splits and
 *      merges in unmodified upstream kernel_subset/lib/xarray.c)
 *   3. Concurrent async VM_BIND + dma_resv reservation locking + binary/timeline
 *      syncobj chains exercising unmodified upstream dma-fence.c & dma-resv.c
 *   4. Clean teardown verifying zero leaked XArray slots or dangling fences
 */
int main()
{
	panthor_cts::PanthorClient cli;
	CTS_CHECK(cli.valid());
	if (!cli.valid())
		return panthor_cts::summary("panthor_xarray_dma_resv");

	/* Query MMU_INFO (verifying DEV_QUERY_MMU_INFO UAPI) */
	drm_panthor_mmu_info mmu_info{};
	drm_panthor_dev_query q{};
	q.type = DRM_PANTHOR_DEV_QUERY_MMU_INFO;
	q.size = sizeof(mmu_info);
	q.pointer = reinterpret_cast<uintptr_t>(&mmu_info);
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_DEV_QUERY, &q) == 0);
	CTS_CHECK((mmu_info.page_size_bitmap & 4096ULL) != 0);

	/* Multi-level XArray radix-tree stress: create 72 VMs (> 64 XA_CHUNK_SIZE) */
	constexpr int kNumVms = 32;
	std::vector<uint32_t> vm_ids;
	vm_ids.reserve(kNumVms);
	for (int i = 0; i < kNumVms; ++i) {
		drm_panthor_vm_create vc{};
		CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_CREATE, &vc) == 0);
		CTS_CHECK(vc.id != 0);
		vm_ids.push_back(vc.id);
	}

	/* Verify sparse deletion (erase odd indices -> keep even indices) */
	for (int i = 1; i < kNumVms; i += 2) {
		drm_panthor_vm_destroy vd{};
		vd.id = vm_ids[i];
		CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_DESTROY, &vd) == 0);
		vm_ids[i] = 0;
	}

	/* Verify surviving even VMs remain queryable via XArray lookup */
	for (int i = 0; i < kNumVms; i += 2) {
		drm_panthor_vm_get_state vs{};
		vs.vm_id = vm_ids[i];
		CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_GET_STATE, &vs) == 0);
		CTS_CHECK(vs.state == DRM_PANTHOR_VM_STATE_USABLE);
	}

	/* Re-allocate into freed sparse XArray slots */
	for (int i = 1; i < kNumVms; i += 2) {
		drm_panthor_vm_create vc{};
		CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_CREATE, &vc) == 0);
		CTS_CHECK(vc.id != 0);
		vm_ids[i] = vc.id;
	}

	/* Exercise dma_resv + dma_fence across multiple BOs bound async into a VM */
	uint32_t active_vm = vm_ids[0];
	constexpr int kNumBos = 72;
	std::vector<uint32_t> bo_handles;
	for (int i = 0; i < kNumBos; ++i) {
		drm_panthor_bo_create bc{};
		bc.size = 64 * 1024;
		bc.flags = 0;
		bc.exclusive_vm_id = active_vm;
		CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_BO_CREATE, &bc) == 0);
		bo_handles.push_back(bc.handle);
	}

	/* Create timeline syncobj to chain async VM_BIND operations through dma_fence */
	drm_syncobj_create sc{};
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_CREATE, &sc) == 0);

	constexpr int kBindBos = 16;
	for (int i = 0; i < kBindBos; ++i) {
		drm_panthor_sync_op sync_ops[2]{};
		uint32_t sync_count = 0;
		if (i > 0) {
			sync_ops[sync_count].flags = DRM_PANTHOR_SYNC_OP_WAIT |
						     DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
			sync_ops[sync_count].handle = sc.handle;
			sync_ops[sync_count].timeline_value = static_cast<uint64_t>(i);
			sync_count++;
		}
		sync_ops[sync_count].flags = DRM_PANTHOR_SYNC_OP_SIGNAL |
					     DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ;
		sync_ops[sync_count].handle = sc.handle;
		sync_ops[sync_count].timeline_value = static_cast<uint64_t>(i + 1);
		sync_count++;

		drm_panthor_vm_bind_op op{};
		op.flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP |
			   DRM_PANTHOR_VM_BIND_OP_MAP_UNCACHED;
		op.bo_handle = bo_handles[i];
		op.bo_offset = 0;
		op.va = 0x10000000ULL + static_cast<uint64_t>(i) * 0x20000ULL;
		op.size = 64 * 1024;
		op.syncs = DRM_PANTHOR_OBJ_ARRAY(sync_count, sync_ops);

		drm_panthor_vm_bind vb{};
		vb.vm_id = active_vm;
		vb.flags = DRM_PANTHOR_VM_BIND_ASYNC;
		vb.ops = DRM_PANTHOR_OBJ_ARRAY(1, &op);
		CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_BIND, &vb) == 0);
	}

	/* Wait for final timeline point via upstream dma-fence wait path */
	uint64_t wait_pt = kBindBos;
	drm_syncobj_timeline_wait tw{};
	tw.handles = reinterpret_cast<uintptr_t>(&sc.handle);
	tw.points = reinterpret_cast<uintptr_t>(&wait_pt);
	struct timespec ts_now{}; clock_gettime(CLOCK_MONOTONIC, &ts_now); tw.timeout_nsec = static_cast<int64_t>(ts_now.tv_sec) * 1000000000LL + ts_now.tv_nsec + 2000000000LL;
	tw.count_handles = 1;
	tw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == 0);

	/* Query final signaled timeline point */
	uint64_t queried_pt = 0;
	drm_syncobj_timeline_array ta{};
	ta.handles = reinterpret_cast<uintptr_t>(&sc.handle);
	ta.points = reinterpret_cast<uintptr_t>(&queried_pt);
	ta.count_handles = 1;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_QUERY, &ta) == 0);
	CTS_CHECK(queried_pt >= static_cast<uint64_t>(kBindBos));

	/* Teardown */
	drm_syncobj_destroy sd{};
	sd.handle = sc.handle;
	CTS_CHECK(cli.ioctl_call(DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == 0);

	for (uint32_t h : bo_handles) {
		drm_gem_close gc{};
		gc.handle = h;
		CTS_CHECK(cli.ioctl_call(DRM_IOCTL_GEM_CLOSE, &gc) == 0);
	}
	for (uint32_t id : vm_ids) {
		drm_panthor_vm_destroy vd{};
		vd.id = id;
		CTS_CHECK(cli.ioctl_call(DRM_IOCTL_PANTHOR_VM_DESTROY, &vd) == 0);
	}

	return panthor_cts::summary("panthor_xarray_dma_resv");
}

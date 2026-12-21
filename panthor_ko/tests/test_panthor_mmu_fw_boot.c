/* SPDX-License-Identifier: MIT */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "panthor_vgpu.h"
#include "panthor_device.h"
#include "panthor_hw.h"
#include "panthor_gpu.h"
#include "panthor_pwr.h"
#include "panthor_mmu.h"
#include "panthor_fw.h"
#include "panthor_gem.h"
#include "panthor_heap.h"

extern void *ukshim_get_mmio_base(void);

struct replay_map_rec {
	uint32_t as_nr;
	uint64_t guest_va;
	void *host_ptr;
	size_t size_bytes;
	uint32_t perm_flags;
};

static struct replay_map_rec g_replay_maps[64];
static size_t g_replay_map_cnt = 0;
static size_t g_replay_unmap_all_cnt = 0;
static uint32_t g_replay_last_unmap_as = 0;

void nterp_csf_bridge_notify_va_map(uint32_t as_nr, uint64_t guest_va, void *host_ptr,
				    size_t size_bytes, uint32_t perm_flags)
{
	if (g_replay_map_cnt < 64) {
		g_replay_maps[g_replay_map_cnt].as_nr = as_nr;
		g_replay_maps[g_replay_map_cnt].guest_va = guest_va;
		g_replay_maps[g_replay_map_cnt].host_ptr = host_ptr;
		g_replay_maps[g_replay_map_cnt].size_bytes = size_bytes;
		g_replay_maps[g_replay_map_cnt].perm_flags = perm_flags;
		g_replay_map_cnt++;
	}
}

void nterp_csf_bridge_notify_va_unmap(uint32_t as_nr, uint64_t guest_va, size_t size_bytes)
{
	if (guest_va == 0ULL && size_bytes == SIZE_MAX) {
		g_replay_unmap_all_cnt++;
		g_replay_last_unmap_as = as_nr;
	}
}

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		return 1; \
	} \
} while (0)

int main(void)
{
	struct mali_equiv_recorder *rec = mali_equiv_recorder_create(NULL);
	CHECK(rec != NULL);

	struct panthor_vgpu *vgpu = panthor_vgpu_create(PANTHOR_PROFILE_RK3588_G610,
							PANTHOR_TEST_FW_DIR,
							mali_equiv_recorder_sink(rec));
	CHECK(vgpu != NULL);
	panthor_host_abi_set(panthor_vgpu_get_abi(vgpu));

	struct platform_device pdev;
	memset(&pdev, 0, sizeof(pdev));
	pdev.dev.name = "panthor-vgpu-e2e";

	struct panthor_device *ptdev = (struct panthor_device *)calloc(1, sizeof(*ptdev));
	INIT_LIST_HEAD(&ptdev->base.managed.resources);
	spin_lock_init(&ptdev->base.managed.lock);
	CHECK(ptdev != NULL);
	ptdev->base.dev = &pdev.dev;
	ptdev->iomem = ukshim_get_mmio_base();
	platform_set_drvdata(&pdev, ptdev);
	ptdev->reset.wq = alloc_ordered_workqueue("panthor-reset", 0);
	mutex_init(&ptdev->pm.mmio_lock);
	atomic_set(&ptdev->pm.state, PANTHOR_DEVICE_PM_STATE_ACTIVE);
	/* unplug state zero-initialized */

	/* 1. Unmodified panthor_hw_init + panthor_gpu_init + panthor_pwr_init */
	CHECK(panthor_hw_init(ptdev) == 0);
	CHECK(panthor_gpu_init(ptdev) == 0);
	CHECK(panthor_pwr_init(ptdev) == 0);
	CHECK(panthor_hw_l2_power_on(ptdev) == 0);

	/* 2. Unmodified panthor_mmu_pt_cache_init + panthor_mmu_init */
	CHECK(panthor_gem_shrinker_init(ptdev) == 0);
	CHECK(panthor_mmu_pt_cache_init() == 0);
	CHECK(panthor_mmu_init(ptdev) == 0);

	/* 3. Unmodified panthor_fw_init: loads real mali_csffw.bin, maps AS 0 LPAE, boots Virtual MCU */
	CHECK(panthor_fw_init(ptdev) == 0);

	struct panthor_fw_global_iface *glb = panthor_fw_get_glb_iface(ptdev);
	CHECK(glb != NULL);
	CHECK(glb->control != NULL && glb->input != NULL && glb->output != NULL);
	CHECK(glb->control->version == ((1U << 24) | (1U << 16)));
	CHECK(glb->control->group_num == 4);

	/* Verify AS 0 LPAE walk reaches the exact same global control version */
	struct panthor_lpae_walk_result as0_walk;
	CHECK(panthor_vgpu_translate_as(vgpu, 0, 0x04000000ULL, &as0_walk));
	CHECK(as0_walk.valid);
	CHECK(*(uint32_t *)as0_walk.host_va == glb->control->version);

	/* Verify GLB_REQ -> GLB_ACK doorbell 0 handshake completed */
	CHECK(glb->output->ack == glb->input->req);

	/* Verify CSG & CS control interfaces populated via AS 0 LPAE */
	struct panthor_fw_csg_iface *csg0 = panthor_fw_get_csg_iface(ptdev, 0);
	struct panthor_fw_cs_iface *cs00 = panthor_fw_get_cs_iface(ptdev, 0, 0);
	CHECK(csg0 != NULL && csg0->control->stream_num == 8);
	CHECK(cs00 != NULL && cs00->input != NULL && cs00->output != NULL);

	/* 4. Unmodified panthor_vm_create + panthor_vm_active (AS 1) + memfd BO LPAE map */
	struct drm_panthor_vm_create vm_args;
	memset(&vm_args, 0, sizeof(vm_args));
	struct panthor_vm *user_vm = panthor_vm_create(ptdev, false, 0x10000000ULL, 0x10000000ULL, 0x10000000ULL, 0x08000000ULL);
	CHECK(!IS_ERR_OR_NULL(user_vm));

	CHECK(panthor_vm_active(user_vm) == 0);
	int as_nr = panthor_vm_as(user_vm);
	CHECK(as_nr >= 1 && as_nr < PANTHOR_VGPU_MAX_AS);

	struct panthor_kernel_bo *kbo = panthor_kernel_bo_create(
		ptdev, user_vm, 8192, 0,
		DRM_PANTHOR_VM_BIND_OP_MAP_NOEXEC, 0x10000000ULL, "test_user_bo");
	CHECK(!IS_ERR_OR_NULL(kbo));
	CHECK(panthor_kernel_bo_vmap(kbo) == 0);

	uint32_t *cpu_ptr = (uint32_t *)kbo->kmap;
	cpu_ptr[0] = 0x13579BDFU;
	cpu_ptr[1024] = 0x2468ACE0U;

	/* Walk AS 1 real LPAE page table programmed by unmodified panthor_mmu.c! */
	struct panthor_lpae_walk_result w0, w1;
	CHECK(panthor_vgpu_translate_as(vgpu, (uint32_t)as_nr, 0x10000000ULL, &w0));
	CHECK(panthor_vgpu_translate_as(vgpu, (uint32_t)as_nr, 0x10001000ULL, &w1));
	CHECK(*(uint32_t *)w0.host_va == 0x13579BDFU);
	CHECK(*(uint32_t *)w1.host_va == 0x2468ACE0U);

	/* 5. Unmodified panthor_heap_pool_create + panthor_heap_create + panthor_heap_grow */
	struct panthor_heap_pool *pool = panthor_heap_pool_create(ptdev, user_vm);
	CHECK(!IS_ERR_OR_NULL(pool));

	u64 heap_gpu_va = 0, first_chunk_va = 0, grown_chunk_va = 0;
	int heap_id = panthor_heap_create(pool, 2, 256 * 1024, 4, 1, &heap_gpu_va, &first_chunk_va);
	CHECK(heap_id >= 0);
	CHECK(heap_gpu_va != 0 && first_chunk_va != 0);

	/* Verify tiler heap chunk is genuinely mapped in AS 1 LPAE! */
	struct panthor_lpae_walk_result hw;
	CHECK(panthor_vgpu_translate_as(vgpu, (uint32_t)as_nr, first_chunk_va, &hw));
	CHECK(hw.valid);

	CHECK(panthor_heap_grow(pool, heap_gpu_va, 0, 0, &grown_chunk_va) == 0);
	CHECK(grown_chunk_va != 0 && grown_chunk_va != first_chunk_va);
	CHECK(panthor_vgpu_translate_as(vgpu, (uint32_t)as_nr, grown_chunk_va, &hw));
	CHECK(hw.valid);

	struct panthor_vgpu_stats st;
	panthor_vgpu_get_stats(vgpu, &st);
	CHECK(st.mcu_boots >= 1);
	CHECK(st.doorbells_rung >= 1);
	CHECK(st.as_updates >= 2);
	CHECK(mali_equiv_recorder_count(rec) >= 4);

	/* 6. Checkpoint v132: Pre-active VM_BIND replay on AS_COMMAND_UPDATE (multi-AS) */
	g_replay_map_cnt = 0;
	struct panthor_vm *user_vm2 = panthor_vm_create(ptdev, false, 0x10000000ULL, 0x10000000ULL, 0x10000000ULL, 0x08000000ULL);
	CHECK(!IS_ERR_OR_NULL(user_vm2));
	/* Map 8 KiB BO BEFORE panthor_vm_active() (simulating pre-GROUP_CREATE VM_BIND) */
	struct panthor_kernel_bo *kbo2 = panthor_kernel_bo_create(
		ptdev, user_vm2, 8192, 0,
		DRM_PANTHOR_VM_BIND_OP_MAP_NOEXEC, 0x10000000ULL, "test_pre_active_bo");
	CHECK(!IS_ERR_OR_NULL(kbo2));
	CHECK(panthor_kernel_bo_vmap(kbo2) == 0);
	/* No AS active yet -> zero replay notifications before panthor_vm_active() */
	CHECK(g_replay_map_cnt == 0);

	CHECK(panthor_vm_active(user_vm2) == 0);
	int as_nr2 = panthor_vm_as(user_vm2);
	CHECK(as_nr2 >= 1 && as_nr2 < PANTHOR_VGPU_MAX_AS && as_nr2 != as_nr);

	/* AS_COMMAND_UPDATE must have replayed the pre-bound 8 KiB range to as_nr2! */
	int found_replayed = 0;
	for (size_t i = 0; i < g_replay_map_cnt; i++) {
		if (g_replay_maps[i].as_nr == (uint32_t)as_nr2 &&
		    g_replay_maps[i].guest_va == 0x10000000ULL &&
		    g_replay_maps[i].size_bytes == 8192U &&
		    g_replay_maps[i].host_ptr == kbo2->kmap &&
		    (g_replay_maps[i].perm_flags & 3U) == 3U &&
		    (g_replay_maps[i].perm_flags & 4U) == 0U) {
			found_replayed = 1;
		}
	}
	CHECK(found_replayed == 1);

	panthor_kernel_bo_destroy(kbo2);
	panthor_vm_idle(user_vm2);
	panthor_vm_put(user_vm2);

	/* Clean teardown */
	panthor_heap_pool_destroy(pool);
	panthor_kernel_bo_destroy(kbo);
	panthor_vm_idle(user_vm);
	panthor_vm_put(user_vm);
	panthor_fw_unplug(ptdev);
	panthor_mmu_unplug(ptdev);
	panthor_gem_shrinker_unplug(ptdev);
	panthor_mmu_pt_cache_fini();
	destroy_workqueue(ptdev->reset.wq);
	free(ptdev);
	panthor_vgpu_destroy(vgpu);
	mali_equiv_recorder_destroy(rec);

	printf("test_panthor_mmu_fw_boot: PASS (FW v%u.%u.%u, AS0+AS%d LPAE, Heap #%d grow OK, %zu equiv events)\n",
	       1U, 1U, 0U, as_nr, heap_id, (size_t)st.as_updates);
	return 0;
}

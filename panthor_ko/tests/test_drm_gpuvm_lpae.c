/* SPDX-License-Identifier: MIT */
/*
 * Phase P1 End-to-End Test: Unmodified upstream `drm_gpuvm.c` + `drm_exec.c`
 * + `drm_mm.c` + `rbtree.c` + `io-pgtable-arm.c` driving `panthor_vgpu`
 * MMU Address Space 1 with real `memfd`-backed BOs and 4-level LPAE walk.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <drm/drm_exec.h>
#include <drm/drm_gpuvm.h>
#include <drm/drm_mm.h>
#include <linux/io-pgtable.h>
#include <linux/ukshim_base.h>

#include "panthor_mmu_regs.h"
#include "panthor_vgpu.h"

#define CHECK(c) do { if (!(c)) { \
	fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); \
	return 1; } } while (0)

struct test_bo {
	struct drm_gem_object base;
	int memfd;
	void *host_va;
	uint64_t gpa;
};

struct test_vm {
	struct drm_gpuvm gpuvm;
	struct io_pgtable_ops *pgtbl_ops;
	struct io_pgtable_cfg pgtbl_cfg;
	uint32_t sm_maps;
	uint32_t sm_remaps;
	uint32_t sm_unmaps;
};

static void dummy_tlb_flush_all(void *c) { (void)c; }
static void dummy_tlb_flush_walk(unsigned long i, size_t s, size_t g, void *c)
{
	(void)i; (void)s; (void)g; (void)c;
}
static void dummy_tlb_add_page(struct iommu_iotlb_gather *ga, unsigned long i,
			       size_t g, void *c)
{
	(void)ga; (void)i; (void)g; (void)c;
}
static const struct iommu_flush_ops g_tlb_ops = {
	.tlb_flush_all = dummy_tlb_flush_all,
	.tlb_flush_walk = dummy_tlb_flush_walk,
	.tlb_add_page = dummy_tlb_add_page,
};

static void map_bo_pages(struct test_vm *vm, uint64_t va, uint64_t size,
			 struct test_bo *bo, uint64_t bo_off)
{
	for (uint64_t off = 0; off < size; off += SZ_4K) {
		size_t mapped = 0;
		int r = vm->pgtbl_ops->map_pages(
			vm->pgtbl_ops, va + off, bo->gpa + bo_off + off,
			SZ_4K, 1, IOMMU_READ | IOMMU_WRITE | IOMMU_CACHE,
			GFP_KERNEL, &mapped);
		if (r != 0 || mapped != SZ_4K) {
			fprintf(stderr, "map_pages failed va=0x%llx r=%d\n",
				(unsigned long long)(va + off), r);
			abort();
		}
	}
}

static void unmap_va_pages(struct test_vm *vm, uint64_t va, uint64_t size)
{
	for (uint64_t off = 0; off < size; off += SZ_4K)
		vm->pgtbl_ops->unmap_pages(vm->pgtbl_ops, va + off, SZ_4K, 1, NULL);
}

static int sm_step_map(struct drm_gpuva_op *op, void *priv)
{
	struct test_vm *vm = (struct test_vm *)priv;
	struct drm_gpuva *va = (struct drm_gpuva *)calloc(1, sizeof(*va));
	struct test_bo *bo = container_of(op->map.gem.obj, struct test_bo, base);
	drm_gpuva_init_from_op(va, &op->map);
	drm_gpuva_insert(&vm->gpuvm, va);
	map_bo_pages(vm, op->map.va.addr, op->map.va.range, bo, op->map.gem.offset);
	vm->sm_maps++;
	return 0;
}

static int sm_step_unmap(struct drm_gpuva_op *op, void *priv)
{
	struct test_vm *vm = (struct test_vm *)priv;
	struct drm_gpuva *va = op->unmap.va;
	unmap_va_pages(vm, va->va.addr, va->va.range);
	drm_gpuva_remove(va);
	free(va);
	vm->sm_unmaps++;
	return 0;
}

static int sm_step_remap(struct drm_gpuva_op *op, void *priv)
{
	struct test_vm *vm = (struct test_vm *)priv;
	struct drm_gpuva *orig = op->remap.unmap->va;
	unmap_va_pages(vm, orig->va.addr, orig->va.range);
	drm_gpuva_remove(orig);
	free(orig);

	if (op->remap.prev) {
		struct drm_gpuva *prev = (struct drm_gpuva *)calloc(1, sizeof(*prev));
		struct test_bo *bo = container_of(op->remap.prev->gem.obj, struct test_bo, base);
		drm_gpuva_init_from_op(prev, op->remap.prev);
		drm_gpuva_insert(&vm->gpuvm, prev);
		map_bo_pages(vm, op->remap.prev->va.addr, op->remap.prev->va.range,
			     bo, op->remap.prev->gem.offset);
	}
	if (op->remap.next) {
		struct drm_gpuva *next = (struct drm_gpuva *)calloc(1, sizeof(*next));
		struct test_bo *bo = container_of(op->remap.next->gem.obj, struct test_bo, base);
		drm_gpuva_init_from_op(next, op->remap.next);
		drm_gpuva_insert(&vm->gpuvm, next);
		map_bo_pages(vm, op->remap.next->va.addr, op->remap.next->va.range,
			     bo, op->remap.next->gem.offset);
	}
	vm->sm_remaps++;
	return 0;
}

static void vm_free_cb(struct drm_gpuvm *gpuvm) { (void)gpuvm; }

static const struct drm_gpuvm_ops g_vm_ops = {
	.vm_free = vm_free_cb,
	.sm_step_map = sm_step_map,
	.sm_step_unmap = sm_step_unmap,
	.sm_step_remap = sm_step_remap,
};

static int alloc_test_bo(struct drm_device *drm, const struct panthor_host_abi *abi,
			 size_t size, struct test_bo *out)
{
	memset(out, 0, sizeof(*out));
	drm_gem_private_object_init(drm, &out->base, size);
	return abi->mem_bo_alloc(abi->backend_ctx, size, 0,
				 &out->memfd, &out->host_va, &out->gpa);
}

int main(void)
{
	ukshim_phys_arena_reset();
	struct panthor_vgpu *vgpu =
		panthor_vgpu_create(PANTHOR_PROFILE_HUSKY_G715, NULL, NULL);
	CHECK(vgpu != NULL);
	const struct panthor_host_abi *abi = panthor_vgpu_get_abi(vgpu);
	panthor_host_abi_set(abi);

	struct device dev = { .name = "panthor-gpuvm-test", .numa_node = NUMA_NO_NODE };
	struct drm_device drm;
	memset(&drm, 0, sizeof(drm));
	drm.dev = &dev;

	/* Verify unmodified drm_mm interval allocator */
	struct drm_mm mm;
	drm_mm_init(&mm, 0x10000000ULL, 0x10000000ULL);
	struct drm_mm_node n1, n2;
	memset(&n1, 0, sizeof(n1));
	memset(&n2, 0, sizeof(n2));
	CHECK(drm_mm_insert_node_generic(&mm, &n1, 0x20000, SZ_4K, 0, DRM_MM_INSERT_LOW) == 0);
	CHECK(drm_mm_insert_node_generic(&mm, &n2, 0x10000, SZ_4K, 0, DRM_MM_INSERT_LOW) == 0);
	CHECK(n1.start == 0x10000000ULL && n2.start == 0x10020000ULL);

	/* Allocate two memfd-backed BOs through Domain 2 Exit ABI */
	struct test_bo bo1, bo2;
	CHECK(alloc_test_bo(&drm, abi, 0x20000, &bo1) == 0);
	CHECK(alloc_test_bo(&drm, abi, 0x10000, &bo2) == 0);
	((uint64_t *)bo1.host_va)[0] = 0xAA11223344556677ULL;
	((uint64_t *)((uint8_t *)bo1.host_va + 0x10000))[0] = 0xBB11223344556677ULL;
	((uint64_t *)bo2.host_va)[0] = 0xCC99887766554433ULL;

	/* Lock both BOs using unmodified drm_exec.c */
	struct drm_exec exec;
	drm_exec_init(&exec, 0, 2);
	drm_exec_until_all_locked(&exec) {
		int r = drm_exec_lock_obj(&exec, &bo1.base);
		drm_exec_retry_on_contention(&exec);
		CHECK(r == 0);
		r = drm_exec_lock_obj(&exec, &bo2.base);
		drm_exec_retry_on_contention(&exec);
		CHECK(r == 0);
	}

	/* Initialize real drm_gpuvm + real io-pgtable-arm (ARM_64_LPAE_S1, 48b VA / 40b PA) */
	struct test_vm vm;
	memset(&vm, 0, sizeof(vm));
	vm.pgtbl_cfg.pgsize_bitmap = SZ_4K | SZ_2M;
	vm.pgtbl_cfg.ias = 48;
	vm.pgtbl_cfg.oas = 40;
	vm.pgtbl_cfg.coherent_walk = true;
	vm.pgtbl_cfg.tlb = &g_tlb_ops;
	vm.pgtbl_cfg.iommu_dev = &dev;
	vm.pgtbl_ops = alloc_io_pgtable_ops(ARM_64_LPAE_S1, &vm.pgtbl_cfg, &vm);
	CHECK(vm.pgtbl_ops != NULL);

	drm_gpuvm_init(&vm.gpuvm, "panthor-vm-1", 0, &drm, NULL,
		       0x10000000ULL, 0x10000000ULL, 0, 0, &g_vm_ops);

	/* 1. Map BO1 at [0x10000000, 0x10020000) */
	struct drm_gpuvm_map_req req1 = { .map = { .va = { .addr = 0x10000000ULL, .range = 0x20000 }, .gem = { .obj = &bo1.base, .offset = 0 } } };
	CHECK(drm_gpuvm_sm_map(&vm.gpuvm, &vm, &req1) == 0);
	/* 2. Overwrite middle [0x10008000, 0x10010000) with BO2 -> triggers real REMAP split! */
	struct drm_gpuvm_map_req req2 = { .map = { .va = { .addr = 0x10008000ULL, .range = 0x8000 }, .gem = { .obj = &bo2.base, .offset = 0 } } };
	CHECK(drm_gpuvm_sm_map(&vm.gpuvm, &vm, &req2) == 0);
	/* 3. Partially unmap [0x10014000, 0x10018000) -> punches a hole inside upper BO1 range! */
	CHECK(drm_gpuvm_sm_unmap(&vm.gpuvm, &vm, 0x10014000ULL, 0x4000) == 0);
	CHECK(vm.sm_maps == 2 && vm.sm_remaps == 2);

	/* Program AS 1 TRANSTAB + AS_COMMAND_UPDATE through Domain 3 MMIO ABI */
	uint64_t ttbr = vm.pgtbl_cfg.arm_lpae_s1_cfg.ttbr;
	abi->hw_mmio_write32(abi->backend_ctx, MMU_AS_BASE + AS_TRANSTAB(1), (uint32_t)ttbr);
	abi->hw_mmio_write32(abi->backend_ctx, MMU_AS_BASE + AS_TRANSTAB(1) + 4, (uint32_t)(ttbr >> 32));
	abi->hw_mmio_write32(abi->backend_ctx, MMU_AS_BASE + AS_COMMAND(1), AS_COMMAND_UPDATE);

	/* Walk AS 1 real 4-level LPAE page tables via panthor_vgpu_translate_as()! */
	struct panthor_lpae_walk_result w;
	CHECK(panthor_vgpu_translate_as(vgpu, 1, 0x10000000ULL, &w));
	CHECK(*(uint64_t *)w.host_va == 0xAA11223344556677ULL);

	CHECK(panthor_vgpu_translate_as(vgpu, 1, 0x10008000ULL, &w));
	CHECK(*(uint64_t *)w.host_va == 0xCC99887766554433ULL);

	CHECK(panthor_vgpu_translate_as(vgpu, 1, 0x10010000ULL, &w));
	CHECK(*(uint64_t *)w.host_va == 0xBB11223344556677ULL);

	/* Punched hole must NOT translate */
	CHECK(!panthor_vgpu_translate_as(vgpu, 1, 0x10014000ULL, &w));

	/* Clean unmap all */
	CHECK(drm_gpuvm_sm_unmap(&vm.gpuvm, &vm, 0x10000000ULL, 0x20000) == 0);
	drm_exec_fini(&exec);
	drm_gpuvm_put(&vm.gpuvm);
	free_io_pgtable_ops(vm.pgtbl_ops);
	drm_mm_remove_node(&n2);
	drm_mm_remove_node(&n1);
	drm_mm_takedown(&mm);
	abi->mem_bo_free(abi->backend_ctx, bo1.memfd, bo1.host_va, 0x20000);
	abi->mem_bo_free(abi->backend_ctx, bo2.memfd, bo2.host_va, 0x10000);
	panthor_vgpu_destroy(vgpu);

	printf("test_drm_gpuvm_lpae: PASS (maps=%u remaps=%u unmaps=%u, AS1 LPAE walk + split + hole verified)\n",
	       vm.sm_maps, vm.sm_remaps, vm.sm_unmaps);
	return 0;
}

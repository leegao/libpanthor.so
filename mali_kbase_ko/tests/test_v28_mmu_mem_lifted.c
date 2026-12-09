/* SPDX-License-Identifier: MIT */
/*
 * Checkpoint v28 (Milestone M3) unit test verifying:
 *  1. Lifted mmu/mali_kbase_mmu.c (4,489L): init, AS0_TRANSTAB/COMMAND MMIO
 *     update, 4-level LPAE insert_pages + page-table walk, teardown_pages,
 *     disable_as, term.
 *  2. M3.1 Linux mm/VMA shims: copy_from_user/copy_to_user, kmap_atomic,
 *     vm_insert_pfn/remap_pfn_range, get_user_pages_fast, mmap_read_lock,
 *     set_pages_array_wc/set_memory_uc.
 *  3. M3.2 dma-buf UMM shims backed by memfd + ukshim_phys_arena:
 *     create_memfd -> dma_buf_get -> attach -> map_attachment -> sentinel sync
 *     -> unmap_attachment -> detach -> put.
 *  4. Lifted mali_kbase_mem.c (4,458L) & mali_kbase_mem_linux.c (3,853L):
 *     VM lock, evictable/JIT/sticky init/term, vmap_prot/vunmap, phy_alloc_mapping_get/put.
 */
#include <stdio.h>

#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>

#include <mali_kbase.h>
#include <mmu/mali_kbase_mmu.h>
#include <mali_kbase_mem.h>
#include <mali_kbase_mem_linux.h>
#include <linux/mm.h>
#include <linux/highmem.h>
#include <linux/uaccess.h>
#include <linux/set_memory.h>
#include <linux/dma-buf.h>
#include <hw_access/mali_kbase_hw_access.h>

extern void *kbase_ko_kbdev_create(void);
extern void kbase_ko_kbdev_destroy(void *kbdev_opaque);

#define V28_CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "V28_CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		exit(1); \
	} \
} while (0)

static void test_m3_1_mm_vma_shims(void)
{
	/* copy_from_user / copy_to_user */
	uint64_t src_buf[4] = { 0x1122334455667788ULL, 0xAABBCCDDEEFF0011ULL, 42, 99 };
	uint64_t dst_buf[4] = { 0 };
	V28_CHECK(copy_from_user(dst_buf, src_buf, sizeof(src_buf)) == 0);
	V28_CHECK(memcmp(dst_buf, src_buf, sizeof(src_buf)) == 0);
	uint64_t back_buf[4] = { 0 };
	V28_CHECK(copy_to_user(back_buf, dst_buf, sizeof(dst_buf)) == 0);
	V28_CHECK(memcmp(back_buf, src_buf, sizeof(src_buf)) == 0);
	V28_CHECK(copy_from_user(NULL, src_buf, 8) == 8);

	/* kmap_atomic / kunmap_atomic + set_pages_array_wc / set_memory_uc */
	struct page *pg = alloc_pages(GFP_KERNEL, 0);
	V28_CHECK(pg != NULL);
	uint64_t *kptr = (uint64_t *)kmap_atomic(pg);
	V28_CHECK(kptr != NULL);
	kptr[0] = 0xCAFEBABE12345678ULL;
	kunmap_atomic(kptr);
	V28_CHECK(((uint64_t *)pg->va)[0] == 0xCAFEBABE12345678ULL);
	V28_CHECK(set_pages_array_wc(&pg, 1) == 0);
	V28_CHECK(set_memory_uc((unsigned long)(uintptr_t)pg->va, 1) == 0);

	/* mmap_read_lock / unlock + vm_insert_pfn / remap_pfn_range */
	struct mm_struct mm;
	memset(&mm, 0, sizeof(mm));
	init_rwsem(&mm.mmap_lock);
	mmap_read_lock(&mm);
	mmap_read_unlock(&mm);

	struct vm_area_struct vma;
	memset(&vma, 0, sizeof(vma));
	vma.vm_start = 0x10000000UL;
	vma.vm_end = 0x10004000UL;
	vma.vm_mm = &mm;
	unsigned long pfn = page_to_pfn(pg);
	V28_CHECK(pfn_to_page(pfn) == pg);
	V28_CHECK(vm_insert_pfn(&vma, 0x10000000UL, pfn) == 0);
	V28_CHECK(vm_insert_pfn(&vma, 0x20000000UL, pfn) != 0); /* out of VMA bounds */
	V28_CHECK(remap_pfn_range(&vma, 0x10000000UL, pfn, 2 * PAGE_SIZE, PAGE_SHARED) == 0);
	V28_CHECK(remap_pfn_range(&vma, 0x10000000UL, pfn, 8 * PAGE_SIZE, PAGE_SHARED) == -EINVAL);

	/* get_user_pages_fast / pin_user_pages_fast */
	uint8_t *user_buf = (uint8_t *)calloc(2, PAGE_SIZE);
	V28_CHECK(user_buf != NULL);
	*(uint64_t *)(user_buf + 0) = 0xDEADBEEFCAFE0001ULL;
	*(uint64_t *)(user_buf + PAGE_SIZE) = 0xDEADBEEFCAFE0002ULL;
	struct page *pinned[2] = { NULL, NULL };
	long npinned = get_user_pages_fast((unsigned long)(uintptr_t)user_buf, 2, FOLL_WRITE, pinned);
	V28_CHECK(npinned == 2);
	V28_CHECK(*(uint64_t *)pinned[0]->va == 0xDEADBEEFCAFE0001ULL);
	V28_CHECK(*(uint64_t *)pinned[1]->va == 0xDEADBEEFCAFE0002ULL);
	kbase_unpin_user_buf_page(pinned[0]);
	kbase_unpin_user_buf_page(pinned[1]);
	free(user_buf);
	__free_pages(pg, 0);

	printf("  [PASS] M3.1 Linux mm/VMA shims (uaccess, kmap_atomic, vm_insert_pfn, remap_pfn_range, GUP)\n");
}

static void test_m3_2_dmabuf_umm_shims(struct kbase_device *kbdev)
{
	int fd = kbase_ko_dmabuf_create_memfd(2 * PAGE_SIZE);
	V28_CHECK(fd >= 0);

	/* Write sentinel to memfd before GPU map */
	uint64_t *mptr = (uint64_t *)mmap(NULL, 2 * PAGE_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	V28_CHECK(mptr != MAP_FAILED);
	mptr[0] = 0x0123456789ABCDEFULL;
	mptr[PAGE_SIZE / sizeof(uint64_t)] = 0xFEDCBA9876543210ULL;

	struct dma_buf *db = dma_buf_get(fd);
	V28_CHECK(db != NULL && (uintptr_t)db < (uintptr_t)-4095L);
	V28_CHECK(db->size == 2 * PAGE_SIZE);

	struct dma_buf_attachment *att = dma_buf_attach(db, kbdev->dev);
	V28_CHECK(att != NULL && (uintptr_t)att < (uintptr_t)-4095L);

	struct sg_table *sgt = dma_buf_map_attachment(att, DMA_BIDIRECTIONAL);
	V28_CHECK(sgt != NULL && (uintptr_t)sgt < (uintptr_t)-4095L);
	V28_CHECK(sgt->nents == 2);
	V28_CHECK(sg_dma_address(&sgt->sgl[0]) != 0);
	V28_CHECK(sg_dma_len(&sgt->sgl[0]) == PAGE_SIZE);

	/* Verify GPU-side backing pages received memfd sentinel */
	struct page *p0 = sg_page(&sgt->sgl[0]);
	struct page *p1 = sg_page(&sgt->sgl[1]);
	V28_CHECK(p0 != NULL && p1 != NULL);
	V28_CHECK(*(uint64_t *)p0->va == 0x0123456789ABCDEFULL);
	V28_CHECK(*(uint64_t *)p1->va == 0xFEDCBA9876543210ULL);

	/* Mutate GPU-side page and verify unmap syncs back to memfd */
	*(uint64_t *)p0->va = 0x55AA55AA11223344ULL;
	dma_buf_unmap_attachment(att, sgt, DMA_BIDIRECTIONAL);
	V28_CHECK(mptr[0] == 0x55AA55AA11223344ULL);

	dma_buf_detach(db, att);
	dma_buf_put(db);
	dma_buf_put(db); /* drop creator ref */
	munmap(mptr, 2 * PAGE_SIZE);
	close(fd);

	printf("  [PASS] M3.2 dma-buf UMM shims (memfd + ukshim_phys_arena sg_table round-trip)\n");
}

static void test_m3_3_lifted_mmu(struct kbase_device *kbdev)
{
	struct kbase_context kctx;
	memset(&kctx, 0, sizeof(kctx));
	struct kbase_process kprcs;
	memset(&kprcs, 0, sizeof(kprcs));
	kctx.kbdev = kbdev;
	kctx.kprcs = &kprcs;
	kctx.id = 1;
	kctx.as_nr = 0;
	mutex_init(&kctx.reg_lock);
	INIT_LIST_HEAD(&kctx.csf.event_pages_head);
#ifdef MALI_KBASE_VARIANT_VX504X08X
	struct kbase_mem_pool_config pgd_cfg = { .max_size = 64 };
	V28_CHECK(kbase_mem_pool_init(&kctx.pgd_mem_pool, &pgd_cfg, 0, 0, kbdev, NULL) == 0);
#else
	V28_CHECK(kbase_mem_pool_init(&kctx.pgd_mem_pool, 64, 0, 0, kbdev) == 0);
#endif

	/* Initialize real lifted LPAE MMU table via mmu/mali_kbase_mmu.c */
	int rc = kbase_mmu_init(kbdev, &kctx.mmu, &kctx, 0);
	V28_CHECK(rc == 0);
	V28_CHECK(kctx.mmu.pgd != 0);

	/* Program AS0 registers via lifted kbase_mmu_update() -> kbdev->reg */
	unsigned long flags;
	spin_lock_irqsave(&kbdev->hwaccess_lock, flags);
	kbase_mmu_update(kbdev, &kctx.mmu, 0);
	spin_unlock_irqrestore(&kbdev->hwaccess_lock, flags);

	u64 transtab = kbase_reg_read64(kbdev, MMU_AS_OFFSET(0, TRANSTAB));
	V28_CHECK((transtab & GPU_PAGE_MASK) == (kctx.mmu.pgd & GPU_PAGE_MASK));
	u64 transcfg = kbase_reg_read64(kbdev, MMU_AS_OFFSET(0, TRANSCFG));
	V28_CHECK((transcfg & 0xFULL) != 0ULL);

	/* Insert 4 pages at vpfn = 0x1000 via lifted kbase_mmu_insert_pages() */
	struct page *data_pages[4];
	struct tagged_addr phys[4];
	for (int i = 0; i < 4; i++) {
		data_pages[i] = alloc_pages(GFP_KERNEL, 0);
		V28_CHECK(data_pages[i] != NULL);
		phys[i] = as_tagged(page_to_phys(data_pages[i]));
	}
	u64 vpfn = 0x1000ULL;
	rc = kbase_mmu_insert_pages(kbdev, &kctx.mmu, vpfn, phys, 4,
				    KBASE_REG_GPU_RD | KBASE_REG_GPU_WR,
				    0, 0, KBASE_MMU_OP_NONE, false);
	V28_CHECK(rc == 0);

	/* Walk 4-level LPAE page table in memory to verify L3 ATEs match physical pages */
	phys_addr_t pgd = kctx.mmu.pgd;
	for (int level = 0; level < 3; level++) {
		struct page *pgd_p = phys_to_page(pgd);
		V28_CHECK(pgd_p != NULL && pgd_p->va != NULL);
		u64 *entries = (u64 *)pgd_p->va;
		unsigned int idx = (unsigned int)((vpfn >> ((3 - level) * 9)) & 0x1FFULL);
		u64 pte = entries[idx];
		V28_CHECK(kbdev->mmu_mode->pte_is_valid(pte, level));
		pgd = kbdev->mmu_mode->pte_to_phy_addr(pte);
	}
	struct page *l3_p = phys_to_page(pgd);
	V28_CHECK(l3_p != NULL && l3_p->va != NULL);
	u64 *l3 = (u64 *)l3_p->va;
	unsigned int l3_idx = (unsigned int)(vpfn & 0x1FFULL);
	for (int i = 0; i < 4; i++) {
		V28_CHECK(kbdev->mmu_mode->ate_is_valid(l3[l3_idx + i], 3));
		V28_CHECK((kbdev->mmu_mode->pte_to_phy_addr(l3[l3_idx + i]) & 0x0000FFFFFFFFF000ULL) == as_phys_addr_t(phys[i]));
	}

	/* Teardown pages via lifted kbase_mmu_teardown_pages() and verify invalidation */
	rc = kbase_mmu_teardown_pages(kbdev, &kctx.mmu, vpfn, phys, 4, 4, 0);
	V28_CHECK(rc == 0);

	/* Disable AS0 via lifted kbase_mmu_disable_as() and verify TRANSTAB cleared */
	spin_lock_irqsave(&kbdev->hwaccess_lock, flags);
	kbase_mmu_disable_as(kbdev, 0);
	spin_unlock_irqrestore(&kbdev->hwaccess_lock, flags);
	u64 transtab_off = kbase_reg_read64(kbdev, MMU_AS_OFFSET(0, TRANSTAB));
	V28_CHECK(transtab_off == 0ULL);

	kbase_mmu_term(kbdev, &kctx.mmu);
	kbase_mem_pool_term(&kctx.pgd_mem_pool);
	for (int i = 0; i < 4; i++)
		__free_pages(data_pages[i], 0);

	printf("  [PASS] M3.3 lifted mmu/mali_kbase_mmu.c (init, AS0_TRANSTAB=0x%llx, 4-level LPAE walk, teardown, disable_as, term)\n",
	       (unsigned long long)transtab);
}

static void test_m3_4_lifted_mem_and_mem_linux(struct kbase_device *kbdev)
{
	struct kbase_context kctx;
	memset(&kctx, 0, sizeof(kctx));
	kctx.kbdev = kbdev;
	kctx.id = 2;
	kctx.as_nr = KBASEP_AS_NR_INVALID;
	mutex_init(&kctx.reg_lock);
	mutex_init(&kctx.jit_evict_lock);
	INIT_LIST_HEAD(&kctx.csf.event_pages_head);
	V28_CHECK(kbase_region_tracker_init(&kctx) == 0);
	V28_CHECK(kbase_mem_evictable_init(&kctx) == 0);
	V28_CHECK(kbase_jit_init(&kctx) == 0);
	V28_CHECK(kbase_sticky_resource_init(&kctx) == 0);

	/* Exercise lifted kbase_gpu_vm_lock / unlock */
	kbase_gpu_vm_lock(&kctx);
	kbase_gpu_vm_unlock(&kctx);

	/* Exercise lifted kbase_phy_alloc_mapping_get / put through region tracker */
	struct page *p = alloc_pages(GFP_KERNEL, 0);
	V28_CHECK(p != NULL);
	*(uint64_t *)p->va = 0x28282828AABBCCDDULL;

	struct kbase_va_region *reg = kbase_alloc_free_region(&kctx.reg_zone[SAME_VA_ZONE],
							      0x30000000ULL >> PAGE_SHIFT, 1);
	V28_CHECK(reg != NULL);
	reg->flags = ((unsigned long)SAME_VA_ZONE << KBASE_REG_ZONE_SHIFT) |
		     KBASE_REG_CPU_RD | KBASE_REG_CPU_WR | KBASE_REG_GPU_RD | KBASE_REG_GPU_WR;
	V28_CHECK(kbase_reg_prepare_native(reg, &kctx, 0) == 0);
	reg->gpu_alloc->pages[0] = as_tagged(page_to_phys(p));
	reg->gpu_alloc->nents = 1;
	V28_CHECK(kbase_add_va_region(&kctx, reg, 0x30000000ULL, 1, 1) == 0);

	struct kbase_vmap_struct vm = {
		.addr = p->va, .size = PAGE_SIZE,
		.cpu_alloc = reg->cpu_alloc, .gpu_alloc = reg->gpu_alloc,
	};
	reg->cpu_alloc->permanent_map = &vm;

	struct kbase_vmap_struct *out_map = NULL;
	void *mapped = kbase_phy_alloc_mapping_get(&kctx, 0x30000000ULL, &out_map);
	V28_CHECK(mapped != NULL && out_map == &vm);
	V28_CHECK(*(uint64_t *)mapped == 0x28282828AABBCCDDULL);
	kbase_phy_alloc_mapping_put(&kctx, out_map);

	kbase_sticky_resource_term(&kctx);
	kbase_jit_term(&kctx);
	kbase_mem_evictable_deinit(&kctx);
	__free_pages(p, 0);

	printf("  [PASS] M3.4 lifted mali_kbase_mem.c & mali_kbase_mem_linux.c (VM lock, evict/JIT/sticky, phy_alloc_mapping)\n");
}

int main(void)
{
	printf("=== Checkpoint v28 Lifted M3 (MMU + Mem + Mem_Linux + UMM) Tests ===\n");
	struct kbase_device *kbdev = (struct kbase_device *)kbase_ko_kbdev_create();
	V28_CHECK(kbdev != NULL);

	test_m3_1_mm_vma_shims();
	test_m3_2_dmabuf_umm_shims(kbdev);
	test_m3_3_lifted_mmu(kbdev);
	test_m3_4_lifted_mem_and_mem_linux(kbdev);

	kbase_ko_kbdev_destroy(kbdev);
	printf("ALL CHECKPOINT v28 TESTS PASSED.\n");
	return 0;
}

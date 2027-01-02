/* SPDX-License-Identifier: MIT */
/*
 * Checkpoint v145 unit test:
 *  1. Persistent per-AS software TLB hit/miss accounting in panthor_vgpu_translate_as()
 *     for both 4 KiB L3 pages and 2 MiB L2 blocks at arbitrary in-page offsets.
 *  2. Exact TLB invalidation on AS_COMMAND_FLUSH_PT (unmap + remap) and AS_COMMAND_UPDATE.
 *  3. Virgin-page zero-skip and recycled-page zeroing in ukshim_phys_alloc_pages().
 */
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "linux/io-pgtable.h"
#include "linux/ukshim_base.h"
#include "panthor_vgpu.h"

#define MMU_AS_BASE          0x2400U
#define AS_TRANSTAB_LO(as)   (MMU_AS_BASE + ((as) << 6) + 0x00U)
#define AS_TRANSTAB_HI(as)   (MMU_AS_BASE + ((as) << 6) + 0x04U)
#define AS_COMMAND(as)       (MMU_AS_BASE + ((as) << 6) + 0x18U)
#define AS_TRANSCFG_LO(as)   (MMU_AS_BASE + ((as) << 6) + 0x30U)
#define AS_COMMAND_NOP       0U
#define AS_COMMAND_UPDATE    1U
#define AS_COMMAND_LOCK      2U
#define AS_COMMAND_UNLOCK    3U
#define AS_COMMAND_FLUSH_PT  4U

static void dummy_tlb_flush_all(void *cookie) { (void)cookie; }
static void dummy_tlb_flush_walk(unsigned long iova, size_t size,
				 size_t granule, void *cookie)
{
	(void)iova; (void)size; (void)granule; (void)cookie;
}
static void dummy_tlb_add_page(struct iommu_iotlb_gather *gather,
			       unsigned long iova, size_t granule,
			       void *cookie)
{
	(void)gather; (void)iova; (void)granule; (void)cookie;
}

static const struct iommu_flush_ops g_tlb_ops = {
	.tlb_flush_all = dummy_tlb_flush_all,
	.tlb_flush_walk = dummy_tlb_flush_walk,
	.tlb_add_page = dummy_tlb_add_page,
};

static int test_virgin_and_recycled_arena_zeroing(void)
{
	ukshim_phys_arena_reset();

	/* 1. Virgin allocation must be zeroed without requiring explicit memset. */
	uint64_t gpa1 = 0;
	uint8_t *p1 = (uint8_t *)ukshim_phys_alloc_pages(4, &gpa1);
	CHECK(p1 != NULL && gpa1 != 0);
	for (size_t i = 0; i < 4 * 4096; i += 64) {
		CHECK(p1[i] == 0);
	}

	/* 2. Dirty every page, free, reset free pointer, and reallocate -> must be zeroed! */
	memset(p1, 0xA5, 4 * 4096);
	ukshim_phys_free_pages(p1, 4);
	ukshim_phys_arena_reset();

	uint64_t gpa2 = 0;
	uint8_t *p2 = (uint8_t *)ukshim_phys_alloc_pages(4, &gpa2);
	CHECK(p2 != NULL && gpa2 == gpa1);
	for (size_t i = 0; i < 4 * 4096; i++) {
		CHECK(p2[i] == 0);
	}

	ukshim_phys_free_pages(p2, 4);
	return 0;
}

static int test_lpae_sw_tlb(void)
{
	ukshim_phys_arena_reset();
	struct panthor_vgpu *vgpu =
		panthor_vgpu_create(PANTHOR_PROFILE_HUSKY_G715, NULL, NULL);
	CHECK(vgpu != NULL);
	const struct panthor_host_abi *abi = panthor_vgpu_get_abi(vgpu);
	panthor_host_abi_set(abi);

	struct device dev = { .name = "panthor-tlb-test", .numa_node = NUMA_NO_NODE };
	struct io_pgtable_cfg cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.pgsize_bitmap = SZ_4K | SZ_2M;
	cfg.ias = 48;
	cfg.oas = 40;
	cfg.coherent_walk = true;
	cfg.tlb = &g_tlb_ops;
	cfg.iommu_dev = &dev;

	struct io_pgtable_ops *ops =
		alloc_io_pgtable_ops(ARM_64_LPAE_S1, &cfg, NULL);
	CHECK(ops != NULL);
	const uint64_t ttbr = cfg.arm_lpae_s1_cfg.ttbr;
	CHECK(ttbr != 0);

	/* Program AS 1 TRANSTAB and issue AS_COMMAND_UPDATE. */
	abi->hw_mmio_write32(abi->backend_ctx, AS_TRANSTAB_LO(1), (uint32_t)(ttbr & 0xFFFFFFFFULL));
	abi->hw_mmio_write32(abi->backend_ctx, AS_TRANSTAB_HI(1), (uint32_t)(ttbr >> 32));
	abi->hw_mmio_write32(abi->backend_ctx, AS_TRANSCFG_LO(1), 0x4U /* ADRMODE_AARCH64_4K */);
	abi->hw_mmio_write32(abi->backend_ctx, AS_COMMAND(1), AS_COMMAND_UPDATE);

	uint64_t gpa_a = 0, gpa_b = 0, gpa_2m = 0;
	uint64_t *va_a = (uint64_t *)ukshim_phys_alloc_pages(1, &gpa_a);
	uint64_t *va_b = (uint64_t *)ukshim_phys_alloc_pages(1, &gpa_b);
	uint64_t *va_2m = (uint64_t *)ukshim_phys_alloc_pages(512, &gpa_2m);
	CHECK(va_a && va_b && va_2m);
	va_a[0] = 0x1111111111111111ULL;
	va_a[7] = 0xAAAAAAAAAAAAAAAAULL;
	va_b[0] = 0x2222222222222222ULL;
	va_2m[1024 + 5] = 0x3333333333333333ULL;

	const uint64_t iova_4k = 0x0000001000000000ULL;
	const uint64_t iova_2m = 0x0000002000200000ULL;
	size_t mapped = 0;
	CHECK(ops->map_pages(ops, iova_4k, gpa_a, SZ_4K, 1,
			     IOMMU_READ | IOMMU_WRITE | IOMMU_CACHE, GFP_KERNEL, &mapped) == 0);
	mapped = 0;
	CHECK(ops->map_pages(ops, iova_2m, gpa_2m, SZ_2M, 1,
			     IOMMU_READ | IOMMU_WRITE | IOMMU_CACHE, GFP_KERNEL, &mapped) == 0);

	/* Cold miss on 4K + 2M, then repeated hits at different in-page offsets. */
	struct panthor_lpae_walk_result w;
	CHECK(panthor_vgpu_translate_as(vgpu, 1, iova_4k + 0, &w));
	CHECK(w.gpa == gpa_a && *(uint64_t *)w.host_va == 0x1111111111111111ULL);

	for (int i = 0; i < 4; i++) {
		CHECK(panthor_vgpu_translate_as(vgpu, 1, iova_4k + 56, &w));
		CHECK(w.gpa == gpa_a + 56 && *(uint64_t *)w.host_va == 0xAAAAAAAAAAAAAAAAULL);
	}

	CHECK(panthor_vgpu_translate_as(vgpu, 1, iova_2m + 8192 + 40, &w));
	CHECK(w.level == 2 && w.page_size == SZ_2M && w.gpa == gpa_2m + 8192 + 40);
	CHECK(*(uint64_t *)w.host_va == 0x3333333333333333ULL);
	CHECK(panthor_vgpu_translate_as(vgpu, 1, iova_2m + 8192 + 40, &w));
	CHECK(*(uint64_t *)w.host_va == 0x3333333333333333ULL);

	struct panthor_vgpu_stats st;
	panthor_vgpu_get_stats(vgpu, &st);
	CHECK(st.tlb_misses == 2ULL);
	CHECK(st.tlb_hits == 5ULL);

	/* Unmap iova_4k + AS_COMMAND_FLUSH_PT -> must invalidate TLB immediately! */
	CHECK(ops->unmap_pages(ops, iova_4k, SZ_4K, 1, NULL) == SZ_4K);
	abi->hw_mmio_write32(abi->backend_ctx, AS_COMMAND(1), AS_COMMAND_FLUSH_PT);
	CHECK(!panthor_vgpu_translate_as(vgpu, 1, iova_4k, &w));

	/* Remap iova_4k -> gpa_b + AS_COMMAND_FLUSH_PT -> must resolve to gpa_b, not stale gpa_a! */
	mapped = 0;
	CHECK(ops->map_pages(ops, iova_4k, gpa_b, SZ_4K, 1,
			     IOMMU_READ | IOMMU_WRITE | IOMMU_CACHE, GFP_KERNEL, &mapped) == 0);
	abi->hw_mmio_write32(abi->backend_ctx, AS_COMMAND(1), AS_COMMAND_FLUSH_PT);
	CHECK(panthor_vgpu_translate_as(vgpu, 1, iova_4k, &w));
	CHECK(w.gpa == gpa_b && *(uint64_t *)w.host_va == 0x2222222222222222ULL);

	panthor_vgpu_get_stats(vgpu, &st);
	printf("[test_lpae_tlb_and_arena] tlb_hits=%llu tlb_misses=%llu\n",
	       (unsigned long long)st.tlb_hits, (unsigned long long)st.tlb_misses);

	free_io_pgtable_ops(ops);
	ukshim_phys_free_pages(va_a, 1);
	ukshim_phys_free_pages(va_b, 1);
	ukshim_phys_free_pages(va_2m, 512);
	panthor_vgpu_destroy(vgpu);
	return 0;
}

static int test_mixed_virgin_and_recycled_subruns(void)
{
	ukshim_phys_arena_reset();
	/* Allocate 2 pages, dirty them, and free them so pages [0..1] are recycled
	 * while pages [2..15] remain virgin in g_slab_ever_used. */
	uint64_t gpa_small = 0;
	uint8_t *small = (uint8_t *)ukshim_phys_alloc_pages(2, &gpa_small);
	CHECK(small != NULL);
	memset(small, 0xA5, 2 * SZ_4K);
	ukshim_phys_free_pages(small, 2);

	/* Allocate a 16-page block overlapping the 2 recycled pages + 14 virgin pages. */
	uint64_t gpa_big = 0;
	uint8_t *big = (uint8_t *)ukshim_phys_alloc_pages(16, &gpa_big);
	CHECK(big != NULL);
	for (size_t i = 0; i < 16 * SZ_4K; i++) {
		CHECK(big[i] == 0);
	}
	ukshim_phys_free_pages(big, 16);
	return 0;
}

static int test_lpae_sw_tlb_v226_huge_and_working_set(void)
{
	ukshim_phys_arena_reset();
	struct panthor_vgpu *vgpu =
		panthor_vgpu_create(PANTHOR_PROFILE_HUSKY_G715, NULL, NULL);
	CHECK(vgpu != NULL);
	const struct panthor_host_abi *abi = panthor_vgpu_get_abi(vgpu);
	panthor_host_abi_set(abi);

	struct device dev = { .name = "panthor-tlb-v226", .numa_node = NUMA_NO_NODE };
	struct io_pgtable_cfg cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.pgsize_bitmap = SZ_4K | SZ_2M;
	cfg.ias = 48;
	cfg.oas = 40;
	cfg.coherent_walk = true;
	cfg.tlb = &g_tlb_ops;
	cfg.iommu_dev = &dev;

	struct io_pgtable_ops *ops =
		alloc_io_pgtable_ops(ARM_64_LPAE_S1, &cfg, NULL);
	CHECK(ops != NULL);
	const uint64_t ttbr = cfg.arm_lpae_s1_cfg.ttbr;
	CHECK(ttbr != 0);

	abi->hw_mmio_write32(abi->backend_ctx, AS_TRANSTAB_LO(1), (uint32_t)(ttbr & 0xFFFFFFFFULL));
	abi->hw_mmio_write32(abi->backend_ctx, AS_TRANSTAB_HI(1), (uint32_t)(ttbr >> 32));
	abi->hw_mmio_write32(abi->backend_ctx, AS_TRANSCFG_LO(1), 0x4U);
	abi->hw_mmio_write32(abi->backend_ctx, AS_COMMAND(1), AS_COMMAND_UPDATE);

	/* 1. 2 MiB L2 block cross-4K-page test: 16 different 4 KiB sub-pages -> 1 miss, 15 hits! */
	uint64_t gpa_2m = 0;
	uint8_t *va_2m = (uint8_t *)ukshim_phys_alloc_pages(512, &gpa_2m);
	CHECK(va_2m != NULL);
	const uint64_t iova_2m = 0x0000003000200000ULL;
	size_t mapped = 0;
	CHECK(ops->map_pages(ops, iova_2m, gpa_2m, SZ_2M, 1,
			     IOMMU_READ | IOMMU_WRITE | IOMMU_CACHE, GFP_KERNEL, &mapped) == 0);

	struct panthor_lpae_walk_result w;
	for (uint32_t p = 0; p < 16; p++) {
		uint64_t off = (uint64_t)p * 131072ULL + 64ULL; /* 128 KiB stride across 2 MiB */
		va_2m[off] = (uint8_t)(0x40 + p);
		CHECK(panthor_vgpu_translate_as(vgpu, 1, iova_2m + off, &w));
		CHECK(w.level == 2 && w.page_size == SZ_2M);
		CHECK(w.gpa == gpa_2m + off && *(uint8_t *)w.host_va == (uint8_t)(0x40 + p));
	}
	struct panthor_vgpu_stats st;
	panthor_vgpu_get_stats(vgpu, &st);
	CHECK(st.tlb_misses == 1ULL && st.lpae_walks == 1ULL);
	CHECK(st.tlb_hits == 15ULL);

	/* 2. >4 MiB working set (2,048 x 4 KiB = 8 MiB): warm pass + re-sweep -> 0 extra misses! */
	const uint32_t npages = 2048U;
	uint64_t gpa_8m = 0;
	uint8_t *va_8m = (uint8_t *)ukshim_phys_alloc_pages(npages, &gpa_8m);
	CHECK(va_8m != NULL);
	const uint64_t iova_8m = 0x0000004000000000ULL;
	for (uint32_t i = 0; i < npages; i++) {
		mapped = 0;
		CHECK(ops->map_pages(ops, iova_8m + (uint64_t)i * SZ_4K,
				     gpa_8m + (uint64_t)i * SZ_4K, SZ_4K, 1,
				     IOMMU_READ | IOMMU_WRITE | IOMMU_CACHE, GFP_KERNEL, &mapped) == 0);
		va_8m[(size_t)i * SZ_4K] = (uint8_t)(i & 0xFF);
	}

	/* Warm pass: 2048 cold misses */
	for (uint32_t i = 0; i < npages; i++) {
		CHECK(panthor_vgpu_translate_as(vgpu, 1, iova_8m + (uint64_t)i * SZ_4K, &w));
		CHECK(w.gpa == gpa_8m + (uint64_t)i * SZ_4K);
		CHECK(*(uint8_t *)w.host_va == (uint8_t)(i & 0xFF));
	}
	panthor_vgpu_get_stats(vgpu, &st);
	CHECK(st.tlb_misses == 1ULL + npages);

	/* Second pass over all 8 MiB + re-checking the 2 MiB block in L1-2M -> 0 new misses! */
	for (uint32_t i = 0; i < npages; i++) {
		CHECK(panthor_vgpu_translate_as(vgpu, 1, iova_8m + (uint64_t)i * SZ_4K + 128ULL, &w));
		CHECK(w.gpa == gpa_8m + (uint64_t)i * SZ_4K + 128ULL);
	}
	CHECK(panthor_vgpu_translate_as(vgpu, 1, iova_2m + 1048576ULL + 64ULL, &w));
	CHECK(w.level == 2 && w.page_size == SZ_2M && w.gpa == gpa_2m + 1048576ULL + 64ULL);

	panthor_vgpu_get_stats(vgpu, &st);
	CHECK(st.tlb_misses == 1ULL + npages);
	CHECK(st.tlb_hits == 15ULL + npages + 1ULL);

	/* 3. AS_COMMAND_FLUSH_PT invalidates L0, L1-4K, and L1-2M in O(1). */
	CHECK(ops->unmap_pages(ops, iova_2m, SZ_2M, 1, NULL) == SZ_2M);
	abi->hw_mmio_write32(abi->backend_ctx, AS_COMMAND(1), AS_COMMAND_FLUSH_PT);
	CHECK(!panthor_vgpu_translate_as(vgpu, 1, iova_2m + 1048576ULL + 64ULL, &w));

	printf("[test_lpae_tlb_and_arena] v226 huge+8MiB PASS (hits=%llu misses=%llu walks=%llu)\n",
	       (unsigned long long)st.tlb_hits, (unsigned long long)st.tlb_misses,
	       (unsigned long long)st.lpae_walks);

	free_io_pgtable_ops(ops);
	ukshim_phys_free_pages(va_2m, 512);
	ukshim_phys_free_pages(va_8m, npages);
	panthor_vgpu_destroy(vgpu);
	return 0;
}

/*
 * Test 5 (v227): Explicit Mali AS_COMMAND LOCK -> mutate PTE -> UNLOCK contract
 * and fail-loud diagnostics on unmatched UNLOCK or unknown AS_COMMAND values.
 */
static int test_as_command_lock_unlock_contract(void)
{
	ukshim_phys_arena_reset();
	struct panthor_vgpu *vgpu = panthor_vgpu_create(PANTHOR_PROFILE_HUSKY_G715, NULL, NULL);
	CHECK(vgpu != NULL);
	const struct panthor_host_abi *abi = panthor_vgpu_get_abi(vgpu);
	panthor_host_abi_set(abi);

	struct device dev = { .name = "panthor-as-contract-v227", .numa_node = NUMA_NO_NODE };
	struct io_pgtable_cfg cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.pgsize_bitmap = SZ_4K | SZ_2M;
	cfg.ias = 48;
	cfg.oas = 40;
	cfg.coherent_walk = true;
	cfg.tlb = &g_tlb_ops;
	cfg.iommu_dev = &dev;
	struct io_pgtable_ops *ops = alloc_io_pgtable_ops(ARM_64_LPAE_S1, &cfg, NULL);
	CHECK(ops != NULL);

	uint64_t pgd_gpa = cfg.arm_lpae_s1_cfg.ttbr;
	abi->hw_mmio_write32(abi->backend_ctx, AS_TRANSTAB_LO(1), (uint32_t)(pgd_gpa & 0xFFFFFFFFU));
	abi->hw_mmio_write32(abi->backend_ctx, AS_TRANSTAB_HI(1), (uint32_t)(pgd_gpa >> 32));
	abi->hw_mmio_write32(abi->backend_ctx, AS_COMMAND(1), AS_COMMAND_UPDATE);

	uint64_t gpa_a = 0, gpa_b = 0;
	uint8_t *va_a = (uint8_t *)ukshim_phys_alloc_pages(1, &gpa_a);
	uint8_t *va_b = (uint8_t *)ukshim_phys_alloc_pages(1, &gpa_b);
	CHECK(va_a && va_b);
	va_a[0] = 0xAA;
	va_b[0] = 0xBB;

	const uint64_t iova = 0x10000000ULL;
	size_t mapped = 0;
	CHECK(ops->map_pages(ops, iova, gpa_a, SZ_4K, 1,
			     IOMMU_READ | IOMMU_WRITE, GFP_KERNEL, &mapped) == 0);

	struct panthor_lpae_walk_result w;
	CHECK(panthor_vgpu_translate_as(vgpu, 1, iova, &w));
	CHECK(w.gpa == gpa_a && *(uint8_t *)w.host_va == 0xAA);

	/* 1. LOCK does NOT flush TLB; mutate PTE to gpa_b while locked. */
	abi->hw_mmio_write32(abi->backend_ctx, AS_COMMAND(1), AS_COMMAND_LOCK);
	CHECK(ops->unmap_pages(ops, iova, SZ_4K, 1, NULL) == SZ_4K);
	CHECK(ops->map_pages(ops, iova, gpa_b, SZ_4K, 1,
			     IOMMU_READ | IOMMU_WRITE, GFP_KERNEL, &mapped) == 0);
	/* While locked and before UNLOCK, cached TLB entry still sees gpa_a. */
	CHECK(panthor_vgpu_translate_as(vgpu, 1, iova, &w));
	CHECK(w.gpa == gpa_a);

	/* 2. UNLOCK MUST flush TLB immediately so gpa_b is visible! */
	abi->hw_mmio_write32(abi->backend_ctx, AS_COMMAND(1), AS_COMMAND_UNLOCK);
	CHECK(panthor_vgpu_translate_as(vgpu, 1, iova, &w));
	CHECK(w.gpa == gpa_b && *(uint8_t *)w.host_va == 0xBB);

	struct panthor_vgpu_stats st;
	panthor_vgpu_get_stats(vgpu, &st);
	CHECK(st.as_cmd_contract_warnings == 0ULL);
	CHECK(st.as_cmd_invalid == 0ULL);

	/* 3. Unmatched UNLOCK increments contract warning counter. */
	abi->hw_mmio_write32(abi->backend_ctx, AS_COMMAND(1), AS_COMMAND_UNLOCK);
	panthor_vgpu_get_stats(vgpu, &st);
	CHECK(st.as_cmd_contract_warnings == 1ULL);

	/* 4. Unknown/invalid AS_COMMAND increments as_cmd_invalid and defensively flushes. */
	CHECK(ops->unmap_pages(ops, iova, SZ_4K, 1, NULL) == SZ_4K);
	abi->hw_mmio_write32(abi->backend_ctx, AS_COMMAND(1), 0x7U);
	CHECK(!panthor_vgpu_translate_as(vgpu, 1, iova, &w));
	panthor_vgpu_get_stats(vgpu, &st);
	CHECK(st.as_cmd_invalid == 1ULL);

	free_io_pgtable_ops(ops);
	ukshim_phys_free_pages(va_a, 1);
	ukshim_phys_free_pages(va_b, 1);
	panthor_vgpu_destroy(vgpu);
	printf("[test_lpae_tlb_and_arena] v227 AS_COMMAND LOCK/UNLOCK contract PASS\n");
	return 0;
}

int main(void)
{
	if (test_virgin_and_recycled_arena_zeroing() != 0)
		return 1;
	if (test_mixed_virgin_and_recycled_subruns() != 0)
		return 1;
	if (test_lpae_sw_tlb() != 0)
		return 1;
	if (test_lpae_sw_tlb_v226_huge_and_working_set() != 0)
		return 1;
	if (test_as_command_lock_unlock_contract() != 0)
		return 1;
	printf("[test_lpae_tlb_and_arena] PASS\n");
	return 0;
}

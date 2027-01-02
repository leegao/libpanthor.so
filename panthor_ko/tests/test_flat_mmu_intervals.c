/* SPDX-License-Identifier: MIT */
/*
 * Checkpoint v228 Sprint 1 unit test for Relaxed ("API-Directed") Flat MMU:
 *  1. panthor_mmu_backend_ops vtable (map, coalescing, partial unmap left/right/middle,
 *     overlapping remap, permission checks, cross-AS isolation, bulk read/write).
 *  2. Full io_pgtable_ops(ARM_64_LPAE_S1) -> panthor_vgpu_translate_as() round-trip
 *     under PANTHOR_MMU_MODE_RELAXED proving lpae_walks == 0.
 */
#include <linux/ukshim_base.h>
#include <linux/io-pgtable.h>
#include <linux/iommu.h>
#include <linux/sizes.h>
#include <linux/ukshim_phys_arena.h>
#include "panthor_vgpu.h"
#include "panthor_flat_mmu.h"
#include "panthor_mmu_mode.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		return 1; \
	} \
} while (0)

#define MMU_AS_BASE          0x2400U
#define AS_TRANSTAB_LO(as)   (MMU_AS_BASE + ((as) << 6) + 0x00U)
#define AS_TRANSTAB_HI(as)   (MMU_AS_BASE + ((as) << 6) + 0x04U)
#define AS_COMMAND(as)       (MMU_AS_BASE + ((as) << 6) + 0x18U)
#define AS_COMMAND_UPDATE    1U

static void noop_flush_all(void *cookie) { (void)cookie; }
static void noop_flush_walk(unsigned long iova, size_t size, size_t granule, void *cookie)
{
	(void)iova; (void)size; (void)granule; (void)cookie;
}
static void noop_add_page(struct iommu_iotlb_gather *g, unsigned long iova,
			  size_t granule, void *cookie)
{
	(void)g; (void)iova; (void)granule; (void)cookie;
}
static const struct iommu_flush_ops g_flat_tlb_ops = {
	.tlb_flush_all  = noop_flush_all,
	.tlb_flush_walk = noop_flush_walk,
	.tlb_add_page   = noop_add_page,
};

static int test_flat_mmu_backend_ops_and_splits(void)
{
	struct panthor_flat_mmu *mmu = panthor_flat_mmu_create();
	CHECK(mmu != NULL);
	const struct panthor_mmu_backend_ops *ops = panthor_flat_mmu_get_ops();
	CHECK(ops && ops->mode == PANTHOR_MMU_MODE_RELAXED);

	uint8_t *buf_a = (uint8_t *)calloc(1, 16 * SZ_4K);
	uint8_t *buf_b = (uint8_t *)calloc(1, 4 * SZ_4K);
	CHECK(buf_a && buf_b);
	for (size_t i = 0; i < 16 * SZ_4K; i++)
		buf_a[i] = (uint8_t)(i & 0xFF);
	memset(buf_b, 0x5A, 4 * SZ_4K);

	const uint32_t rw = PANTHOR_MMU_ACCESS_READ | PANTHOR_MMU_ACCESS_WRITE;
	const uint32_t ro = PANTHOR_MMU_ACCESS_READ;

	/* 1. Adjacent contiguous map coalescing: two 8-page halves -> 1 contiguous 16-page span. */
	CHECK(ops->map_bo_range(mmu, 1, 0x10000000ULL, 8 * SZ_4K, 100ULL, 0ULL,
				0x40000000ULL, buf_a, rw, 0U) == 0);
	CHECK(ops->map_bo_range(mmu, 1, 0x10008000ULL, 8 * SZ_4K, 100ULL, 8 * SZ_4K,
				0x40008000ULL, buf_a + 8 * SZ_4K, rw, 0U) == 0);

	struct panthor_mmu_span sp;
	CHECK(ops->translate_span(mmu, 1, 0x10000000ULL, 1ULL, rw, &sp));
	CHECK(sp.host_ptr == buf_a);
	CHECK(sp.contiguous_len == 16 * SZ_4K);
	CHECK(sp.bo_id == 100ULL);

	/* Second lookup hits lock-free 4-entry TLS MRU cache. */
	CHECK(ops->translate_span(mmu, 1, 0x10002010ULL, 1ULL, rw, &sp));
	CHECK(sp.host_ptr == buf_a + 0x2010ULL);
	CHECK(sp.contiguous_len == 16 * SZ_4K - 0x2010ULL);

	/* 2. Cross-AS isolation: AS 2 must not see AS 1's mapping. */
	CHECK(!ops->translate_span(mmu, 2, 0x10000000ULL, 1ULL, ro, &sp));

	/* 3. Middle-hole partial unmap: unmap pages [4..8) out of [0..16). */
	CHECK(ops->unmap_range(mmu, 1, 0x10004000ULL, 4 * SZ_4K, 0ULL) == 0);
	CHECK(ops->translate_span(mmu, 1, 0x10000000ULL, 1ULL, rw, &sp));
	CHECK(sp.contiguous_len == 4 * SZ_4K);
	CHECK(!ops->translate_span(mmu, 1, 0x10004000ULL, 1ULL, ro, &sp));
	CHECK(!ops->translate_span(mmu, 1, 0x10007FFFULL, 1ULL, ro, &sp));
	CHECK(ops->translate_span(mmu, 1, 0x10008000ULL, 1ULL, rw, &sp));
	CHECK(sp.host_ptr == buf_a + 8 * SZ_4K);
	CHECK(sp.bo_offset == 8 * SZ_4K);
	CHECK(sp.contiguous_len == 8 * SZ_4K);

	/* 4. Overlapping remap with RO permissions over [10..14) inside [8..16). */
	CHECK(ops->map_bo_range(mmu, 1, 0x1000A000ULL, 4 * SZ_4K, 200ULL, 0ULL,
				0x50000000ULL, buf_b, ro, 0U) == 0);
	CHECK(ops->translate_span(mmu, 1, 0x1000A000ULL, 1ULL, ro, &sp));
	CHECK(sp.host_ptr == buf_b && sp.bo_id == 200ULL && sp.contiguous_len == 4 * SZ_4K);
	/* Write permission check must fail on RO mapping. */
	CHECK(!ops->translate_span(mmu, 1, 0x1000A000ULL, 1ULL, rw, &sp));
	/* Right overhang [14..16) still points to buf_a + 14*4K. */
	CHECK(ops->translate_span(mmu, 1, 0x1000E000ULL, 1ULL, rw, &sp));
	CHECK(sp.host_ptr == buf_a + 14 * SZ_4K && sp.bo_offset == 14 * SZ_4K);

	/* 5. Bulk read_guest / write_guest across contiguous spans. */
	uint8_t tmp[128];
	CHECK(ops->read_guest(mmu, 1, 0x1000A000ULL, tmp, sizeof(tmp), ro));
	CHECK(tmp[0] == 0x5A && tmp[127] == 0x5A);
	CHECK(!ops->write_guest(mmu, 1, 0x1000A000ULL, tmp, sizeof(tmp)));
	memset(tmp, 0xCC, sizeof(tmp));
	CHECK(ops->write_guest(mmu, 1, 0x10000000ULL, tmp, sizeof(tmp)));
	CHECK(buf_a[0] == 0xCC && buf_a[127] == 0xCC);

	struct panthor_mmu_backend_stats st;
	ops->get_stats(mmu, &st);
	CHECK(st.coalesce_ops >= 1ULL);
	CHECK(st.split_ops >= 2ULL);
	CHECK(st.mru_hits >= 1ULL);

	ops->destroy(mmu);
	free(buf_a);
	free(buf_b);
	printf("[test_flat_mmu_intervals] backend_ops + splits PASS "
	       "(mru=%llu bsearch=%llu coalesce=%llu splits=%llu)\n",
	       (unsigned long long)st.mru_hits,
	       (unsigned long long)st.bsearch_hits,
	       (unsigned long long)st.coalesce_ops,
	       (unsigned long long)st.split_ops);
	return 0;
}

static int test_relaxed_io_pgtable_vgpu_roundtrip(void)
{
	ukshim_phys_arena_reset();
	panthor_set_mmu_mode_for_test(PANTHOR_MMU_MODE_RELAXED);

	struct panthor_vgpu *vgpu =
		panthor_vgpu_create(PANTHOR_PROFILE_HUSKY_G715, NULL, NULL);
	CHECK(vgpu != NULL);
	const struct panthor_host_abi *abi = panthor_vgpu_get_abi(vgpu);
	panthor_host_abi_set(abi);

	struct device dev = { .name = "panthor-flat-v228", .numa_node = NUMA_NO_NODE };
	struct io_pgtable_cfg cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.pgsize_bitmap = SZ_4K | SZ_2M;
	cfg.ias = 48;
	cfg.oas = 40;
	cfg.coherent_walk = true;
	cfg.tlb = &g_flat_tlb_ops;
	cfg.iommu_dev = &dev;

	struct io_pgtable_ops *ops = alloc_io_pgtable_ops(ARM_64_LPAE_S1, &cfg, NULL);
	CHECK(ops != NULL);
	const uint64_t ttbr = cfg.arm_lpae_s1_cfg.ttbr;
	CHECK(panthor_is_flat_ttbr(ttbr));

	abi->hw_mmio_write32(abi->backend_ctx, AS_TRANSTAB_LO(1), (uint32_t)(ttbr & 0xFFFFFFFFULL));
	abi->hw_mmio_write32(abi->backend_ctx, AS_TRANSTAB_HI(1), (uint32_t)(ttbr >> 32));
	abi->hw_mmio_write32(abi->backend_ctx, AS_COMMAND(1), AS_COMMAND_UPDATE);

	uint64_t gpa = 0;
	uint8_t *va = (uint8_t *)ukshim_phys_alloc_pages(512, &gpa); /* 2 MiB */
	CHECK(va != NULL);
	va[0] = 0x11;
	va[SZ_2M - 1] = 0x99;

	const uint64_t iova = 0x20000000ULL;
	size_t mapped = 0;
	CHECK(ops->map_pages(ops, iova, gpa, SZ_2M, 1,
			     IOMMU_READ | IOMMU_WRITE, GFP_KERNEL, &mapped) == 0);
	CHECK(mapped == SZ_2M);
	CHECK((uint64_t)ops->iova_to_phys(ops, iova + 12345ULL) == gpa + 12345ULL);

	struct panthor_lpae_walk_result w;
	for (uint64_t off = 0; off < SZ_2M; off += 65536ULL) {
		CHECK(panthor_vgpu_translate_as(vgpu, 1, iova + off, &w));
		CHECK(w.gpa == gpa + off);
	}
	CHECK(*(uint8_t *)w.host_va == va[SZ_2M - 65536ULL]);

	/* Verify ZERO 4-level LPAE walks occurred! */
	struct panthor_vgpu_stats st;
	panthor_vgpu_get_stats(vgpu, &st);
	CHECK(st.lpae_walks == 0ULL);
	CHECK(st.tlb_hits == 32ULL);

	/* Unmap middle 4 KiB and verify immediate visibility without any AS_COMMAND flush. */
	CHECK(ops->unmap_pages(ops, iova + 65536ULL, SZ_4K, 1, NULL) == SZ_4K);
	CHECK(!panthor_vgpu_translate_as(vgpu, 1, iova + 65536ULL, &w));
	CHECK(panthor_vgpu_translate_as(vgpu, 1, iova + 65536ULL + SZ_4K, &w));

	free_io_pgtable_ops(ops);
	ukshim_phys_free_pages(va, 512);
	panthor_vgpu_destroy(vgpu);
	panthor_set_mmu_mode_for_test(PANTHOR_MMU_MODE_STRICT);
	printf("[test_flat_mmu_intervals] relaxed io_pgtable + vgpu roundtrip PASS (lpae_walks=0)\n");
	return 0;
}

int main(void)
{
	if (test_flat_mmu_backend_ops_and_splits() != 0)
		return 1;
	if (test_relaxed_io_pgtable_vgpu_roundtrip() != 0)
		return 1;
	printf("[test_flat_mmu_intervals] PASS\n");
	return 0;
}

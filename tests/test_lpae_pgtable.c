/* SPDX-License-Identifier: MIT */
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "linux/io-pgtable.h"
#include "linux/ukshim_base.h"
#include "panthor_vgpu.h"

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

int main(void)
{
	ukshim_phys_arena_reset();
	struct panthor_vgpu *vgpu =
		panthor_vgpu_create(PANTHOR_PROFILE_HUSKY_G715, NULL, NULL);
	CHECK(vgpu != NULL);
	panthor_host_abi_set(panthor_vgpu_get_abi(vgpu));

	struct device dev = { .name = "panthor-test", .numa_node = NUMA_NO_NODE };
	struct io_pgtable_cfg cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.pgsize_bitmap = SZ_4K | SZ_2M;
	cfg.ias = 48;
	cfg.oas = 40; /* Real Mali-G715 PA_BITS = 40 (Audit A-01 regression check) */
	cfg.coherent_walk = true;
	cfg.tlb = &g_tlb_ops;
	cfg.iommu_dev = &dev;

	struct io_pgtable_ops *ops =
		alloc_io_pgtable_ops(ARM_64_LPAE_S1, &cfg, NULL);
	CHECK(ops != NULL);
	uint64_t ttbr = cfg.arm_lpae_s1_cfg.ttbr;
	CHECK(ttbr != 0);
	CHECK((ttbr >> 40) == 0); /* Must fit inside 40-bit PA! */

	/* Allocate a 4 KiB page and a 2 MiB block from ukshim_phys_arena. */
	uint64_t gpa_4k = 0, gpa_2m = 0;
	uint64_t *va_4k = (uint64_t *)ukshim_phys_alloc_pages(1, &gpa_4k);
	uint64_t *va_2m = (uint64_t *)ukshim_phys_alloc_pages(512, &gpa_2m);
	CHECK(va_4k != NULL && va_2m != NULL);
	CHECK((gpa_4k >> 40) == 0 && (gpa_2m >> 40) == 0);
	CHECK((gpa_2m & (SZ_2M - 1)) == 0);

	va_4k[7] = 0xDEADBEEFCAFEBABEULL;
	va_2m[1024 + 3] = 0x1122334455667788ULL;

	const uint64_t iova_4k = 0x0000001000000000ULL;
	const uint64_t iova_2m = 0x0000002000200000ULL;
	size_t mapped = 0;

	int ret = ops->map_pages(ops, iova_4k, gpa_4k, SZ_4K, 1,
				 IOMMU_READ | IOMMU_WRITE | IOMMU_CACHE,
				 GFP_KERNEL, &mapped);
	CHECK(ret == 0 && mapped == SZ_4K);

	mapped = 0;
	ret = ops->map_pages(ops, iova_2m, gpa_2m, SZ_2M, 1,
			     IOMMU_READ | IOMMU_WRITE | IOMMU_CACHE,
			     GFP_KERNEL, &mapped);
	CHECK(ret == 0 && mapped == SZ_2M);

	/* Verify unmodified io-pgtable-arm.c iova_to_phys(). */
	CHECK(ops->iova_to_phys(ops, iova_4k + 56) == gpa_4k + 56);
	CHECK(ops->iova_to_phys(ops, iova_2m + 8192 + 24) == gpa_2m + 8192 + 24);

	/* Walk raw 4-level LPAE PTEs directly from TTBR via panthor_vgpu! */
	struct panthor_lpae_walk_result w4k, w2m;
	CHECK(panthor_vgpu_walk_lpae_48bit(ttbr, iova_4k + 56, &w4k));
	CHECK(w4k.valid && w4k.level == 3 && w4k.page_size == SZ_4K);
	CHECK(w4k.gpa == gpa_4k + 56);
	CHECK(*(uint64_t *)w4k.host_va == 0xDEADBEEFCAFEBABEULL);

	CHECK(panthor_vgpu_walk_lpae_48bit(ttbr, iova_2m + 8192 + 24, &w2m));
	CHECK(w2m.valid && w2m.level == 2 && w2m.page_size == SZ_2M);
	CHECK(w2m.gpa == gpa_2m + 8192 + 24);
	CHECK(*(uint64_t *)w2m.host_va == 0x1122334455667788ULL);

	/* Unmap 4 KiB page and verify walker rejects it. */
	size_t unmapped = ops->unmap_pages(ops, iova_4k, SZ_4K, 1, NULL);
	CHECK(unmapped == SZ_4K);
	CHECK(ops->iova_to_phys(ops, iova_4k) == 0);
	CHECK(!panthor_vgpu_walk_lpae_48bit(ttbr, iova_4k, &w4k));

	free_io_pgtable_ops(ops);
	ukshim_phys_free_pages(va_4k, 1);
	ukshim_phys_free_pages(va_2m, 512);
	panthor_vgpu_destroy(vgpu);
	printf("test_lpae_pgtable: PASS (ttbr=0x%llx, 4K+2M LPAE walk verified)\n",
	       (unsigned long long)ttbr);
	return 0;
}

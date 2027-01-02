/* SPDX-License-Identifier: MIT */
/*
 * Linux `io_pgtable_init_fns` adapter for Relaxed ("API-Directed") MMU Mode.
 *
 * When PANTHOR_MMU_MODE=relaxed, `alloc_io_pgtable_ops(ARM_64_LPAE_S1)` returns
 * these flat ops instead of `io-pgtable-arm.c`, bypassing 4-level LPAE page
 * table allocation and per-page PTE writes while remaining 100% transparent to
 * unmodified upstream `panthor_mmu.c`, `panthor_fw.c`, and `panthor_heap.c`.
 */
#include <linux/io-pgtable.h>
#include <linux/iommu.h>
#include <linux/slab.h>
#include <linux/types.h>
#include "panthor_flat_mmu.h"
#include "panthor_vgpu.h"

/* Internal flat-TTBR helpers defined in panthor_flat_mmu.c */
extern uint64_t panthor_flat_ttbr_alloc(void);
extern void     panthor_flat_ttbr_free(uint64_t transtab);
extern int      panthor_flat_ttbr_map(uint64_t transtab, uint64_t iova,
				      uint64_t gpa, uint64_t size,
				      uint32_t perm_flags);
extern uint64_t panthor_flat_ttbr_unmap(uint64_t transtab, uint64_t iova,
					uint64_t size);

struct panthor_flat_io_pgtable {
	struct io_pgtable iop;
	uint64_t flat_ttbr;
};

static inline uint32_t iommu_prot_to_flat_perm(int prot)
{
	uint32_t perm = PANTHOR_MMU_ACCESS_READ;
	if (prot & IOMMU_WRITE)
		perm |= PANTHOR_MMU_ACCESS_WRITE;
	if (!(prot & IOMMU_NOEXEC))
		perm |= PANTHOR_MMU_ACCESS_EXEC;
	return perm;
}

static int flat_iopgt_map_pages(struct io_pgtable_ops *ops, unsigned long iova,
				phys_addr_t paddr, size_t pgsize,
				size_t pgcount, int prot, gfp_t gfp,
				size_t *mapped)
{
	(void)gfp;
	struct io_pgtable *iop = io_pgtable_ops_to_pgtable(ops);
	struct panthor_flat_io_pgtable *data =
		container_of(iop, struct panthor_flat_io_pgtable, iop);
	const uint64_t total = (uint64_t)pgsize * (uint64_t)pgcount;
	if (total == 0ULL) {
		if (mapped)
			*mapped = 0;
		return 0;
	}
	if (panthor_flat_ttbr_map(data->flat_ttbr, (uint64_t)iova,
				  (uint64_t)paddr, total,
				  iommu_prot_to_flat_perm(prot)) != 0) {
		if (mapped)
			*mapped = 0;
		return -ENOMEM;
	}
	if (mapped)
		*mapped = (size_t)total;
	return 0;
}

static size_t flat_iopgt_unmap_pages(struct io_pgtable_ops *ops,
				     unsigned long iova, size_t pgsize,
				     size_t pgcount,
				     struct iommu_iotlb_gather *gather)
{
	(void)gather;
	struct io_pgtable *iop = io_pgtable_ops_to_pgtable(ops);
	struct panthor_flat_io_pgtable *data =
		container_of(iop, struct panthor_flat_io_pgtable, iop);
	const uint64_t total = (uint64_t)pgsize * (uint64_t)pgcount;
	return (size_t)panthor_flat_ttbr_unmap(data->flat_ttbr, (uint64_t)iova, total);
}

static phys_addr_t flat_iopgt_iova_to_phys(struct io_pgtable_ops *ops,
					   unsigned long iova)
{
	struct io_pgtable *iop = io_pgtable_ops_to_pgtable(ops);
	struct panthor_flat_io_pgtable *data =
		container_of(iop, struct panthor_flat_io_pgtable, iop);
	struct panthor_lpae_walk_result w;
	if (!panthor_flat_ttbr_translate(data->flat_ttbr, (uint64_t)iova, &w))
		return 0;
	return (phys_addr_t)w.gpa;
}

static struct io_pgtable *flat_iopgt_alloc(struct io_pgtable_cfg *cfg, void *cookie)
{
	(void)cookie;
	struct panthor_flat_io_pgtable *data =
		kzalloc(sizeof(*data), GFP_KERNEL);
	if (!data)
		return NULL;

	data->flat_ttbr = panthor_flat_ttbr_alloc();
	if (data->flat_ttbr == 0ULL) {
		kfree(data);
		return NULL;
	}

	/* Populate ARM64 LPAE Stage-1 config fields expected by panthor_mmu.c */
	cfg->pgsize_bitmap &= (SZ_4K | SZ_2M | SZ_1G);
	cfg->arm_lpae_s1_cfg.ttbr = data->flat_ttbr;
	cfg->arm_lpae_s1_cfg.mair = 0x00000000000044FFULL;
	cfg->arm_lpae_s1_cfg.tcr.ips = 2; /* 40-bit PA */
	cfg->arm_lpae_s1_cfg.tcr.tg = 0;  /* 4 KiB granule */
	cfg->arm_lpae_s1_cfg.tcr.sh = 3;  /* Inner shareable */
	cfg->arm_lpae_s1_cfg.tcr.orgn = 1;
	cfg->arm_lpae_s1_cfg.tcr.irgn = 1;
	cfg->arm_lpae_s1_cfg.tcr.tsz = 64 - cfg->ias;

	data->iop.ops.map_pages = flat_iopgt_map_pages;
	data->iop.ops.unmap_pages = flat_iopgt_unmap_pages;
	data->iop.ops.iova_to_phys = flat_iopgt_iova_to_phys;
	return &data->iop;
}

static void flat_iopgt_free(struct io_pgtable *iop)
{
	struct panthor_flat_io_pgtable *data =
		container_of(iop, struct panthor_flat_io_pgtable, iop);
	panthor_flat_ttbr_free(data->flat_ttbr);
	kfree(data);
}

const struct io_pgtable_init_fns panthor_flat_io_pgtable_init_fns = {
	.alloc = flat_iopgt_alloc,
	.free  = flat_iopgt_free,
};

// SPDX-License-Identifier: GPL-2.0-only
/*
 * panthor_io_pgtable_dispatch.c — Tracked io_pgtable_ops allocator/dispatcher
 * for libpanthor_emu.
 *
 * Replaces the upstream drivers/iommu/io-pgtable.c compilation unit in
 * panthor_ko/CMakeLists.txt so upstream/ remains 100% unmodified while
 * ARM_64_LPAE_S1 transparently dispatches to either:
 *   - Strict mode  (default): upstream io_pgtable_arm_64_lpae_s1_init_fns
 *   - Relaxed mode (PANTHOR_MMU_MODE=relaxed): panthor_flat_io_pgtable_init_fns
 */

#include <linux/bug.h>
#include <linux/io-pgtable.h>
#include <linux/kernel.h>
#include <linux/types.h>

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

#include "panthor_mmu_mode.h"
#include "panthor_flat_mmu.h"

extern const struct io_pgtable_init_fns panthor_flat_io_pgtable_init_fns;

static _Atomic int g_mmu_mode_logged = 0;

static void panthor_mmu_log_mode_once(enum panthor_mmu_mode mode)
{
	if (atomic_exchange_explicit(&g_mmu_mode_logged, 1, memory_order_relaxed) != 0)
		return;
	const char *prof = getenv("VULKEND_PROFILE");
	const char *mlog = getenv("PANTHOR_MMU_LOG");
	if ((prof && prof[0] != '\0' && prof[0] != '0') ||
	    (mlog && mlog[0] != '\0' && mlog[0] != '0')) {
		fprintf(stderr,
			"[panthor_mmu] mode=%s (io_pgtable ARM_64_LPAE_S1 -> %s)\n",
			panthor_mmu_mode_name(mode),
			mode == PANTHOR_MMU_MODE_RELAXED
				? "panthor_flat_io_pgtable (API-directed O(log N) BO-interval table)"
				: "io_pgtable_arm_64_lpae_s1 (strict 4-level ARMv8 LPAE)");
	}
}

static const struct io_pgtable_init_fns *
io_pgtable_init_table[IO_PGTABLE_NUM_FMTS] = {
#ifdef CONFIG_IOMMU_IO_PGTABLE_LPAE
	[ARM_32_LPAE_S1] = &io_pgtable_arm_32_lpae_s1_init_fns,
	[ARM_32_LPAE_S2] = &io_pgtable_arm_32_lpae_s2_init_fns,
	[ARM_64_LPAE_S1] = &io_pgtable_arm_64_lpae_s1_init_fns,
	[ARM_64_LPAE_S2] = &io_pgtable_arm_64_lpae_s2_init_fns,
	[ARM_MALI_LPAE] = &io_pgtable_arm_mali_lpae_init_fns,
#endif
#ifdef CONFIG_IOMMU_IO_PGTABLE_DART
	[APPLE_DART] = &io_pgtable_apple_dart_init_fns,
	[APPLE_DART2] = &io_pgtable_apple_dart_init_fns,
#endif
#ifdef CONFIG_IOMMU_IO_PGTABLE_ARMV7S
	[ARM_V7S] = &io_pgtable_arm_v7s_init_fns,
#endif
};

static int check_custom_allocator(enum io_pgtable_fmt fmt,
				  struct io_pgtable_cfg *cfg)
{
	if (!cfg->alloc && !cfg->free)
		return 0;

	if (!cfg->alloc || !cfg->free)
		return -EINVAL;

	if (io_pgtable_init_table[fmt]->caps & IO_PGTABLE_CAP_CUSTOM_ALLOCATOR)
		return 0;

	return -EINVAL;
}

struct io_pgtable_ops *alloc_io_pgtable_ops(enum io_pgtable_fmt fmt,
					    struct io_pgtable_cfg *cfg,
					    void *cookie)
{
	struct io_pgtable *iop;
	const struct io_pgtable_init_fns *fns;

	if (fmt >= IO_PGTABLE_NUM_FMTS)
		return NULL;

	if (check_custom_allocator(fmt, cfg))
		return NULL;

	enum panthor_mmu_mode mode = panthor_get_mmu_mode();
	if (fmt == ARM_64_LPAE_S1)
		panthor_mmu_log_mode_once(mode);

	if (fmt == ARM_64_LPAE_S1 && mode == PANTHOR_MMU_MODE_RELAXED)
		fns = &panthor_flat_io_pgtable_init_fns;
	else
		fns = io_pgtable_init_table[fmt];
	if (!fns)
		return NULL;

	iop = fns->alloc(cfg, cookie);
	if (!iop)
		return NULL;

	iop->fmt	= fmt;
	iop->cookie	= cookie;
	iop->cfg	= *cfg;

	return &iop->ops;
}
EXPORT_SYMBOL_GPL(alloc_io_pgtable_ops);

void free_io_pgtable_ops(struct io_pgtable_ops *ops)
{
	struct io_pgtable *iop;

	if (!ops)
		return;

	iop = io_pgtable_ops_to_pgtable(ops);
	io_pgtable_tlb_flush_all(iop);
	if (iop->fmt == ARM_64_LPAE_S1 &&
	    panthor_is_flat_ttbr(iop->cfg.arm_lpae_s1_cfg.ttbr))
		panthor_flat_io_pgtable_init_fns.free(iop);
	else
		io_pgtable_init_table[iop->fmt]->free(iop);
}
EXPORT_SYMBOL_GPL(free_io_pgtable_ops);

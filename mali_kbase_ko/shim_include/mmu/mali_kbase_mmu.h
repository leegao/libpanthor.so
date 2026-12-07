#ifndef _KBASE_SHIM_MMU_H_
#define _KBASE_SHIM_MMU_H_
#include <mali_kbase.h>

#define MIDGARD_MMU_TOPLEVEL    0
#define MIDGARD_MMU_BOTTOMLEVEL 3
#define KBASEP_AS_NR_INVALID    (-1)
#define KBASE_MMU_PAGE_ENTRIES  512U
#define GPU_PAGE_MASK           (~0xFFFULL)
#define SHARE_BOTH_BITS         (2ULL << 8)
#define SHARE_INNER_BITS        (3ULL << 8)
#define KBASE_MMU_MODE_HAS_NON_CACHEABLE (1U << 0)

#define AS_TRANSTAB_LPAE_ADRMODE_TABLE       0x3ULL
#define AS_TRANSTAB_LPAE_READ_INNER          (1ULL << 2)
#define AS_TRANSTAB_LPAE_SHARE_OUTER         (1ULL << 4)
#define AS_TRANSCFG_MODE_UNMAPPED            0x1ULL
#define AS_TRANSCFG_MODE_AARCH64_4K          0x6ULL
#define AS_TRANSCFG_MODE_SET(reg, val)       (((reg) & ~0xFULL) | ((val) & 0xFULL))
#define AS_TRANSCFG_ADRMODE_SET(reg, val)    AS_TRANSCFG_MODE_SET(reg, val)
#define AS_TRANSCFG_PTW_MEMATTR_SET(reg, v)  ((reg) | (((u64)(v) & 0x3ULL) << 24))
#define AS_TRANSCFG_PTW_SH_SET(reg, v)       ((reg) | (((u64)(v) & 0x3ULL) << 28))
#define AS_TRANSCFG_PTW_MEMATTR_NON_SHAREABLE 0x0ULL
#define AS_TRANSCFG_PTW_MEMATTR_OUTER_SHAREABLE 0x2ULL
#define AS_TRANSCFG_PTW_SH_OS                0x2ULL
#define AS_TRANSCFG_PTW_SH_IS                0x3ULL
#define AS_TRANSCFG_PTW_SH_NS                0x0ULL
#define AS_MEMATTR_AARCH64_INNER_ALLOC_IMPL  0x88ULL
#define AS_MEMATTR_AARCH64_INNER_ALLOC_EXPL(w, r) (0x88ULL | ((w) ? 1ULL : 0ULL) | ((r) ? 2ULL : 0ULL))
#define AS_MEMATTR_AARCH64_OUTER_IMPL_DEF    0x00ULL
#define AS_MEMATTR_AARCH64_SH_MIDGARD_INNER  0x00ULL
#define AS_MEMATTR_AARCH64_SH_CPU_INNER      0x04ULL
#define AS_MEMATTR_AARCH64_SH_IS             0x08ULL
#define AS_MEMATTR_INDEX_DEFAULT             0
#define AS_MEMATTR_INDEX_NON_CACHEABLE       1
#define AS_MEMATTR_INDEX_SHARED              2
#define AS_MEMATTR_INDEX_DEFAULT_ACE         3
#define AS_MEMATTR_INDEX_WRITE_ALLOC         4
#define AS_MEMATTR_INDEX_OUTER_WA            5

#define KBASE_REG_GPU_RD      (1UL << 8)
#define KBASE_REG_GPU_WR      (1UL << 9)
#define KBASE_REG_GPU_NX      (1UL << 10)
#define KBASE_REG_SHARE_BOTH  (1UL << 11)
#define KBASE_REG_SHARE_IN    (1UL << 12)
#define KBASE_REG_MEMATTR_MASK (0x7UL << 13)
#define KBASE_REG_MEMATTR_INDEX(idx) (((unsigned long)(idx) & 0x7UL) << 13)
#define KBASE_REG_MEMATTR_VALUE(flags) (((flags) & KBASE_REG_MEMATTR_MASK) >> 13)

struct kbase_mmu_table {
	phys_addr_t pgd;
	u8 group_id;
};

struct kbase_mmu_mode {
	void (*update)(struct kbase_device *kbdev, struct kbase_mmu_table *mmut, int as_nr);
	void (*get_as_setup)(struct kbase_mmu_table *mmut, struct kbase_mmu_setup *const setup);
	void (*disable_as)(struct kbase_device *kbdev, int as_nr);
	phys_addr_t (*pte_to_phy_addr)(u64 entry);
	int (*ate_is_valid)(u64 ate, int const level);
	int (*pte_is_valid)(u64 pte, int const level);
	void (*entry_set_ate)(u64 *entry, struct tagged_addr phy, unsigned long flags, int const level);
	void (*entry_set_pte)(u64 *entry, phys_addr_t phy);
	void (*entries_invalidate)(u64 *entry, u32 count);
	unsigned int (*get_num_valid_entries)(u64 *pgd);
	void (*set_num_valid_entries)(u64 *pgd, unsigned int num_of_valid_entries);
	unsigned int flags;
};

const struct kbase_mmu_mode *kbase_mmu_mode_get_aarch64(void);
void kbase_mmu_get_as_setup(struct kbase_mmu_table *mmut, struct kbase_mmu_setup *const setup);
void kbase_mmu_hw_configure(struct kbase_device *kbdev, struct kbase_as *as);

#endif

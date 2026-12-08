/* SPDX-License-Identifier: MIT */
/*
 * Userspace kernel-shim runtime backing unmodified upstream mali_kbase r54p3
 * sources in mali_kbase_ko/kernel_subset/:
 *   - alloc_pages / __free_pages (backing mali_kbase_native_mgm.c & mem_pool.c)
 *   - anon_inode_getfd / sync_file_get_fence (backing mali_kbase_sync_file.c)
 *   - kbase_mmu_get_as_setup / kbase_mmu_hw_configure (backing mmu_mode_aarch64.c)
 *   - kbase_csf_ring_doorbell (backing mali_kbase_csf_event.c)
 */
#include <mali_kbase.h>
#include <mmu/mali_kbase_mmu.h>
#include <asm/arch_timer.h>
void *ukshim_phys_alloc_pages(size_t nr_pages, uint64_t *out_gpa);
void ukshim_phys_free_pages(void *va, size_t nr_pages);

#include <sys/eventfd.h>
#include <sys/stat.h>

static uint64_t g_kbase_doorbell_count = 0;

/* alloc_pages / __free_pages are provided by kbase_ko_gpuprops_backend.c with g_tracked_pages[] registration. */

int anon_inode_getfd(const char *name, const struct file_operations *fops,
		     void *priv, int flags)
{
	(void)name;
	(void)fops;
	(void)priv;
	int efd_flags = EFD_NONBLOCK;
	if (flags & O_CLOEXEC)
		efd_flags |= EFD_CLOEXEC;
	return eventfd(0, efd_flags);
}

__attribute__((weak)) struct dma_fence *sync_file_get_fence(int fd)
{
	if (fd < 0)
		return NULL;
	struct stat st;
	if (fstat(fd, &st) != 0)
		return NULL;
	/* Wrap valid fd in a lightweight signaled dma_fence for validation */
	struct dma_fence *f = (struct dma_fence *)calloc(1, sizeof(*f));
	if (!f)
		return NULL;
	atomic_set(&f->refcount, 1);
	f->status = 1;
	return f;
}

/* kbase_mmu_get_as_setup() is provided by unmodified mmu/backend/mali_kbase_mmu_csf.c */

/* kbase_mmu_hw_configure() is provided by lifted mmu/mali_kbase_mmu_hw_direct.c */

void kbase_csf_ring_doorbell(struct kbase_device *kbdev, int doorbell_nr)
{
	(void)kbdev;
	(void)doorbell_nr;
	__atomic_add_fetch(&g_kbase_doorbell_count, 1ULL, __ATOMIC_SEQ_CST);
}

uint64_t kbase_ko_shim_doorbell_count(void)
{
	return __atomic_load_n(&g_kbase_doorbell_count, __ATOMIC_SEQ_CST);
}

static u64 g_kbase_timestamp_offset = 0;
static u8 *g_kbase_mmio_base = NULL;
static size_t g_kbase_mmio_size = 0;
static struct kbase_device *g_kbase_active_kbdev = NULL;

void kbase_ko_register_mmio_window(void *base, size_t size)
{
	g_kbase_mmio_base = (u8 *)base;
	g_kbase_mmio_size = size;
}

void kbase_ko_register_active_kbdev(struct kbase_device *kbdev)
{
	g_kbase_active_kbdev = kbdev;
}

static bool kbase_ko_mmio_offset(const volatile void __iomem *addr, u32 *out_off)
{
	if (!g_kbase_mmio_base || !addr)
		return false;
	uintptr_t p = (uintptr_t)addr;
	uintptr_t b = (uintptr_t)g_kbase_mmio_base;
	if (p >= b && (p - b) < g_kbase_mmio_size) {
		*out_off = (u32)(p - b);
		return true;
	}
	return false;
}

u32 mali_readl(const volatile void __iomem *addr)
{
	u32 off = 0;
	if (kbase_ko_mmio_offset(addr, &off)) {
		if (off == 0x90U || off == 0x94U) {
			u64 cc = (ktime_get_raw_ns() / 1000ULL) * 800ULL;
			return (off == 0x90U) ? (u32)cc : (u32)(cc >> 32);
		}
		if (off == 0x98U || off == 0x9cU) {
			u64 ts = arch_timer_read_counter() + g_kbase_timestamp_offset;
			return (off == 0x98U) ? (u32)ts : (u32)(ts >> 32);
		}
		if (off == 0x88U || off == 0x8cU)
			return (off == 0x88U) ? (u32)g_kbase_timestamp_offset
					      : (u32)(g_kbase_timestamp_offset >> 32);
	}
	u32 val = 0;
	if (addr)
		memcpy(&val, (const void *)addr, sizeof(val));
	return val;
}

u64 mali_readq(const volatile void __iomem *addr)
{
	u32 off = 0;
	if (kbase_ko_mmio_offset(addr, &off)) {
		if (off == 0x90U)
			return (ktime_get_raw_ns() / 1000ULL) * 800ULL;
		if (off == 0x98U)
			return arch_timer_read_counter() + g_kbase_timestamp_offset;
		if (off == 0x88U)
			return g_kbase_timestamp_offset;
	}
	u64 val = 0;
	if (addr)
		memcpy(&val, (const void *)addr, sizeof(val));
	return val;
}

static u32 mmio_read32_raw(u32 off)
{
	u32 v = 0;
	if (g_kbase_mmio_base && off + 4U <= g_kbase_mmio_size)
		memcpy(&v, g_kbase_mmio_base + off, sizeof(v));
	return v;
}

static void mmio_write32_raw(u32 off, u32 v)
{
	if (g_kbase_mmio_base && off + 4U <= g_kbase_mmio_size)
		memcpy(g_kbase_mmio_base + off, &v, sizeof(v));
}

void mali_writel(u32 val, volatile void __iomem *addr)
{
	if (!addr)
		return;
	u32 off = 0;
	if (kbase_ko_mmio_offset(addr, &off)) {
		if (off == 0x88U)
			g_kbase_timestamp_offset = (g_kbase_timestamp_offset & 0xFFFFFFFF00000000ULL) | val;
		else if (off == 0x8cU)
			g_kbase_timestamp_offset = (g_kbase_timestamp_offset & 0x00000000FFFFFFFFULL) | ((u64)val << 32);
		else if (off == 0x20U) { /* GPU_IRQ_RAWSTAT */
			mmio_write32_raw(0x20U, val);
			mmio_write32_raw(0x2CU, val & mmio_read32_raw(0x28U));
			return;
		} else if (off == 0x24U) { /* GPU_IRQ_CLEAR (W1C) */
			u32 raw = mmio_read32_raw(0x20U) & ~val;
			mmio_write32_raw(0x20U, raw);
			mmio_write32_raw(0x2CU, raw & mmio_read32_raw(0x28U));
			return;
		} else if (off == 0x28U) { /* GPU_IRQ_MASK */
			mmio_write32_raw(0x28U, val);
			mmio_write32_raw(0x2CU, mmio_read32_raw(0x20U) & val);
			return;
		} else if (off == 0x30U) { /* GPU_COMMAND */
			u32 cmd = val & 0xFFU;
			mmio_write32_raw(0x30U, val);
			if (cmd == GPU_COMMAND_CODE_FLUSH_CACHES) {
				u32 raw = mmio_read32_raw(0x20U) | CLEAN_CACHES_COMPLETED;
				mmio_write32_raw(0x20U, raw);
				mmio_write32_raw(0x2CU, raw & mmio_read32_raw(0x28U));
			} else if (cmd == GPU_COMMAND_CODE_FLUSH_PA_RANGE) {
				u32 raw = mmio_read32_raw(0x20U) | FLUSH_PA_RANGE_COMPLETED;
				mmio_write32_raw(0x20U, raw);
				mmio_write32_raw(0x2CU, raw & mmio_read32_raw(0x28U));
			}
			return;
		} else if (off == 0x180U || off == 0x184U) { /* SHADER_PWRON LO/HI */
			u32 r_off = (off == 0x180U) ? 0x140U : 0x144U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) | val);
			return;
		} else if (off == 0x190U || off == 0x194U) { /* TILER_PWRON LO/HI */
			u32 r_off = (off == 0x190U) ? 0x150U : 0x154U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) | val);
			return;
		} else if (off == 0x1A0U || off == 0x1A4U) { /* L2_PWRON LO/HI */
			u32 r_off = (off == 0x1A0U) ? 0x160U : 0x164U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) | val);
			return;
		} else if (off == 0x1C0U || off == 0x1C4U) { /* SHADER_PWROFF LO/HI */
			u32 r_off = (off == 0x1C0U) ? 0x140U : 0x144U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) & ~val);
			return;
		} else if (off == 0x1D0U || off == 0x1D4U) { /* TILER_PWROFF LO/HI */
			u32 r_off = (off == 0x1D0U) ? 0x150U : 0x154U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) & ~val);
			return;
		} else if (off == 0x1E0U || off == 0x1E4U) { /* L2_PWROFF LO/HI */
			u32 r_off = (off == 0x1E0U) ? 0x160U : 0x164U;
			mmio_write32_raw(off, val);
			mmio_write32_raw(r_off, mmio_read32_raw(r_off) & ~val);
			return;
		} else if (off == 0x2000U) { /* MMU_CONTROL_IRQ_RAWSTAT */
			mmio_write32_raw(0x2000U, val);
			mmio_write32_raw(0x200CU, val & mmio_read32_raw(0x2008U));
			return;
		} else if (off == 0x2004U) { /* MMU_CONTROL_IRQ_CLEAR (W1C) */
			u32 raw = mmio_read32_raw(0x2000U) & ~val;
			mmio_write32_raw(0x2000U, raw);
			mmio_write32_raw(0x200CU, raw & mmio_read32_raw(0x2008U));
			return;
		} else if (off == 0x2008U) { /* MMU_CONTROL_IRQ_MASK */
			mmio_write32_raw(0x2008U, val);
			mmio_write32_raw(0x200CU, mmio_read32_raw(0x2000U) & val);
			return;
		}
	}
	if (addr)
		memcpy((void *)addr, &val, sizeof(val));
}

void kbase_ko_mmio_inject_mmu_fault(struct kbase_device *kbdev, u32 as_nr,
				  u64 fault_addr, u32 fault_status)
{
	if (!kbdev || !kbdev->reg || as_nr >= BASE_MAX_NR_AS)
		return;
	u32 as_base = 0x2400U + as_nr * 0x40U;
	mmio_write32_raw(as_base + 0x1CU, fault_status);
	mmio_write32_raw(as_base + 0x20U, (u32)fault_addr);
	mmio_write32_raw(as_base + 0x24U, (u32)(fault_addr >> 32));
	u32 raw = mmio_read32_raw(0x2000U) | MMU_PAGE_FAULT(as_nr);
	mmio_write32_raw(0x2000U, raw);
	mmio_write32_raw(0x200CU, raw & mmio_read32_raw(0x2008U));
}

void kbase_ko_mmio_clear_mmu_fault(struct kbase_device *kbdev, u32 as_nr)
{
	if (!kbdev || !kbdev->reg || as_nr >= BASE_MAX_NR_AS)
		return;
	kbase_mmu_hw_clear_fault(kbdev, &kbdev->as[as_nr], KBASE_MMU_FAULT_TYPE_PAGE);
	u32 as_base = 0x2400U + as_nr * 0x40U;
	mmio_write32_raw(as_base + 0x1CU, 0U);
	mmio_write32_raw(as_base + 0x20U, 0U);
	mmio_write32_raw(as_base + 0x24U, 0U);
}

void mali_writeq(u64 val, volatile void __iomem *addr)
{
	if (!addr)
		return;
	mali_writel((u32)(val & 0xFFFFFFFFULL), addr);
	mali_writel((u32)(val >> 32), (volatile void __iomem *)((volatile u8 *)addr + 4));
}

void kbase_pm_request_gpu_cycle_counter(struct kbase_device *kbdev) { (void)kbdev; }
void kbase_pm_release_gpu_cycle_counter(struct kbase_device *kbdev) { (void)kbdev; }
void kbase_pm_request_gpu_cycle_counter_l2_is_on(struct kbase_device *kbdev) { (void)kbdev; }
void kbase_pm_release_gpu_cycle_counter_nolock(struct kbase_device *kbdev) { (void)kbdev; }

struct kbase_va_region *kbase_mem_alloc(struct kbase_context *kctx, u64 va_pages, u64 commit_pages,
					u64 extension, u64 *flags, u64 *gpu_va,
					enum kbase_caller_mmu_sync_info mmu_sync_info)
{
	(void)kctx; (void)extension; (void)flags; (void)mmu_sync_info;
	if (va_pages == 0)
		return NULL;
	struct kbase_va_region *reg = (struct kbase_va_region *)calloc(1, sizeof(*reg));
	if (!reg)
		return NULL;
	struct kbase_mem_phy_alloc *alloc = (struct kbase_mem_phy_alloc *)calloc(1, sizeof(*alloc));
	if (!alloc) {
		free(reg);
		return NULL;
	}
	u64 n = commit_pages ? commit_pages : va_pages;
	alloc->pages = (struct tagged_addr *)calloc(n, sizeof(struct tagged_addr));
	if (!alloc->pages) {
		free(alloc);
		free(reg);
		return NULL;
	}
	for (u64 i = 0; i < n; i++) {
		struct page *pg = alloc_pages(GFP_KERNEL | __GFP_ZERO, 0);
		if (pg)
			alloc->pages[i].tagged_addr = pg->phys_addr;
	}
	reg->gpu_alloc = alloc;
	reg->cpu_alloc = alloc;
	reg->nr_pages = (size_t)va_pages;
	reg->start_pfn = (alloc->pages[0].tagged_addr >> PAGE_SHIFT);
	if (gpu_va)
		*gpu_va = reg->start_pfn << PAGE_SHIFT;
	return reg;
}

int kbase_mem_free_region(struct kbase_context *kctx, struct kbase_va_region *reg)
{
	(void)kctx;
	if (!reg)
		return -EINVAL;
	if (reg->gpu_alloc) {
		if (reg->gpu_alloc->pages) {
			for (size_t i = 0; i < reg->nr_pages; i++) {
				if (reg->gpu_alloc->pages[i].tagged_addr) {
					struct page *pg = phys_to_page(reg->gpu_alloc->pages[i].tagged_addr & ~0xFFFULL);
					if (pg)
						__free_pages(pg, 0);
				}
			}
			free(reg->gpu_alloc->pages);
		}
		free(reg->gpu_alloc);
	}
	free(reg);
	return 0;
}

void *kbase_vmap_prot(struct kbase_context *kctx, u64 gpu_addr, size_t size,
		      unsigned long prot_request, struct kbase_vmap_struct *map)
{
	(void)kctx; (void)size; (void)prot_request;
	struct page *pg = phys_to_page(gpu_addr & ~0xFFFULL);
	void *va = pg ? ((uint8_t *)pg->va + (gpu_addr & 0xFFFULL)) : NULL;
	if (map)
		map->addr = va;
	return va;
}

void kbase_vunmap(struct kbase_context *kctx, struct kbase_vmap_struct *map)
{
	(void)kctx;
	if (map)
		map->addr = NULL;
}

#include <mali_kbase_hwaccess_time.h>

void kbase_ko_get_cpu_gpu_timeinfo_from_upstream(void *kbdev_opaque,
						 uint64_t *out_cycle_counter,
						 uint64_t *out_timestamp,
						 uint64_t *out_sec,
						 uint32_t *out_nsec)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	u64 cc = 0, ts_gpu = 0;
	struct timespec64 ts_cpu = { 0, 0 };
	if (kbdev)
		kbase_backend_get_gpu_time_norequest(kbdev, &cc, &ts_gpu, &ts_cpu);
	if (out_cycle_counter) *out_cycle_counter = cc;
	if (out_timestamp) *out_timestamp = ts_gpu;
	if (out_sec) *out_sec = (uint64_t)ts_cpu.tv_sec;
	if (out_nsec) *out_nsec = (uint32_t)ts_cpu.tv_nsec;
}

#include <linux/seq_file.h>
#include <mali_kbase_reg_track.h>
#include <mali_kbase_csf_cpu_queue.h>
#include <mali_kbase_csf_util.h>

struct kbase_ko_regtrack_state {
	struct kbase_context kctx;
	uint32_t live_regions;
};

void *kbase_ko_regtrack_create(void *kbdev_opaque)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev)
		return NULL;
	struct kbase_ko_regtrack_state *st =
		(struct kbase_ko_regtrack_state *)calloc(1, sizeof(*st));
	if (!st)
		return NULL;
	st->kctx.kbdev = kbdev;
	st->kctx.as_nr = KBASEP_AS_NR_INVALID;
	st->kctx.gpu_va_end = (1ULL << 48) >> PAGE_SHIFT;
	mutex_init(&st->kctx.reg_lock);
	INIT_LIST_HEAD(&st->kctx.csf.event_pages_head);
	kbase_csf_cpu_queue_init(&st->kctx);
	kbase_csf_event_init(&st->kctx);
	(void)kbase_csf_kcpu_queue_context_init(&st->kctx);
	int init_rc = kbase_region_tracker_init(&st->kctx);
	if (init_rc != 0) {
		fprintf(stderr, "[mali_kbase_ko] kbase_region_tracker_init failed: %d (va_region_slab=%p, va_bits=%u)\n",
			init_rc, (void *)kbdev->va_region_slab,
			(unsigned)kbdev->gpu_props.mmu.va_bits);
		free(st);
		return NULL;
	}
	return st;
}

void kbase_ko_regtrack_destroy(void *rt_opaque)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st)
		return;
	if (st->kctx.csf.cpu_queue.buffer) {
		kfree(st->kctx.csf.cpu_queue.buffer);
		st->kctx.csf.cpu_queue.buffer = NULL;
		st->kctx.csf.cpu_queue.buffer_size = 0;
	}
	/* Remove any still-live wrapper regions before kbase_region_tracker_term()
	 * so upstream kbase_free_alloced_region() only sees KBASE_REG_FREE nodes
	 * and never dereferences our opaque cookie_ptr stored in cpu_alloc. */
	{
		struct kbase_reg_zone *zone = kbase_ctx_reg_zone_get(&st->kctx, SAME_VA_ZONE);
		if (zone) {
			bool removed;
			do {
				removed = false;
				struct rb_node *n = rb_first(&zone->reg_rbtree);
				while (n) {
					struct kbase_va_region *reg =
						rb_entry(n, struct kbase_va_region, rblink);
					n = rb_next(n);
					if (!(reg->flags & KBASE_REG_FREE)) {
						kbase_remove_va_region(st->kctx.kbdev, reg);
						kfree(reg);
						removed = true;
						break;
					}
				}
			} while (removed);
		}
	}
	kbase_csf_kcpu_queue_context_term(&st->kctx);
	kbase_csf_event_term(&st->kctx);
	kbase_region_tracker_term(&st->kctx);
	free(st);
}

int kbase_ko_regtrack_register_region(void *rt_opaque, uint64_t gpu_va,
				      size_t va_pages, void *cookie_ptr)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st || gpu_va == 0 || va_pages == 0)
		return -EINVAL;
	struct kbase_va_region *reg =
		(struct kbase_va_region *)kzalloc(sizeof(*reg), GFP_KERNEL);
	if (!reg)
		return -ENOMEM;
	struct kbase_reg_zone *zone = kbase_ctx_reg_zone_get(&st->kctx, SAME_VA_ZONE);
	if (!zone) {
		kfree(reg);
		return -EINVAL;
	}
	reg->rbtree = &zone->reg_rbtree;
	reg->flags = ((unsigned long)SAME_VA_ZONE << KBASE_REG_ZONE_SHIFT);
	reg->initial_commit = va_pages;
	kbase_refcount_set(&reg->va_refcnt, 1);
	/* Store opaque kbase_mem_region pointer in cpu_alloc slot for O(log N) lookup */
	reg->cpu_alloc = (struct kbase_mem_phy_alloc *)cookie_ptr;
	int rc = kbase_add_va_region(&st->kctx, reg, gpu_va, va_pages, 1);
	if (rc != 0) {
		kfree(reg);
		return rc;
	}
	st->live_regions++;
	return 0;
}

void kbase_ko_regtrack_unregister_region(void *rt_opaque, uint64_t gpu_va)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st || gpu_va == 0)
		return;
	struct kbase_va_region *reg =
		kbase_region_tracker_find_region_enclosing_address(&st->kctx, gpu_va);
	if (!reg || (reg->flags & KBASE_REG_FREE))
		return;
	kbase_remove_va_region(st->kctx.kbdev, reg);
	kfree(reg);
	if (st->live_regions > 0)
		st->live_regions--;
}

void *kbase_ko_regtrack_find_enclosing(void *rt_opaque, uint64_t gpu_va)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st || gpu_va == 0)
		return NULL;
	struct kbase_va_region *reg =
		kbase_region_tracker_find_region_enclosing_address(&st->kctx, gpu_va);
	if (!reg || (reg->flags & KBASE_REG_FREE))
		return NULL;
	return (void *)reg->cpu_alloc;
}

int kbase_ko_cpu_queue_dump(void *rt_opaque, uint64_t buffer, uint64_t size,
			    char *formatted_out, size_t formatted_cap)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st)
		return -EINVAL;
	if (size > (1ULL << 20))
		return -EINVAL;
	if (size > 0 && buffer == 0)
		return -EINVAL;

	/* Reset prior dump buffer if any so repeated calls succeed cleanly */
	if (st->kctx.csf.cpu_queue.buffer) {
		kfree(st->kctx.csf.cpu_queue.buffer);
		st->kctx.csf.cpu_queue.buffer = NULL;
		st->kctx.csf.cpu_queue.buffer_size = 0;
	}

	int rc = 0;
	if (size > 0) {
		atomic_set(&st->kctx.csf.cpu_queue.dump_req_status,
			   BASE_CSF_CPU_QUEUE_DUMP_PENDING);
		init_completion(&st->kctx.csf.cpu_queue.dump_cmp);
		rc = kbase_csf_cpu_queue_dump_buffer(&st->kctx, buffer, (size_t)size);
		if (rc != 0)
			return rc;
	}

	/* Format through unmodified lifted csf/mali_kbase_csf_util.c (kbasep_printer) */
	if (formatted_out && formatted_cap > 0) {
		formatted_out[0] = '\0';
		struct seq_file sf = {
			.private = NULL,
			.buf = formatted_out,
			.size = formatted_cap,
			.count = 0,
		};
		struct kbasep_printer *pr = kbasep_printer_file_init(&sf);
		if (pr) {
			kbasep_puts(pr, "CPU_QUEUE_DUMP: ");
			if (st->kctx.csf.cpu_queue.buffer && st->kctx.csf.cpu_queue.buffer_size > 0) {
				size_t copy_n = st->kctx.csf.cpu_queue.buffer_size;
				if (copy_n > 256) copy_n = 256;
				char tmp[260];
				memcpy(tmp, st->kctx.csf.cpu_queue.buffer, copy_n);
				tmp[copy_n] = '\0';
				kbasep_puts(pr, tmp);
			} else {
				kbasep_puts(pr, "(empty)");
			}
			kbasep_printer_term(pr);
		}
	}
	return 0;
}

int kbase_ko_kcpu_queue_new(void *rt_opaque, void *newq_ioctl)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st || !newq_ioctl)
		return -EINVAL;
	return kbase_csf_kcpu_queue_new(&st->kctx,
					(struct kbase_ioctl_kcpu_queue_new *)newq_ioctl);
}

int kbase_ko_kcpu_queue_delete(void *rt_opaque, void *del_ioctl)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	if (!st || !del_ioctl)
		return -EINVAL;
	return kbase_csf_kcpu_queue_delete(&st->kctx,
					   (struct kbase_ioctl_kcpu_queue_delete *)del_ioctl);
}

int kbase_ko_kcpu_queue_validate_enqueue(void *rt_opaque, const void *enq_ioctl)
{
	struct kbase_ko_regtrack_state *st = (struct kbase_ko_regtrack_state *)rt_opaque;
	const struct kbase_ioctl_kcpu_queue_enqueue *enq =
		(const struct kbase_ioctl_kcpu_queue_enqueue *)enq_ioctl;
	if (!st || !enq)
		return -EINVAL;
	if (enq->id >= KBASEP_MAX_KCPU_QUEUES)
		return -EINVAL;
	struct kbase_kcpu_command_queue *q = st->kctx.csf.kcpu_queues.array[enq->id];
	if (!q)
		return -EINVAL;
	if (enq->nr_commands > KBASEP_KCPU_QUEUE_SIZE)
		return -EINVAL;
	if (enq->nr_commands > 0 && enq->addr == 0)
		return -EINVAL;
	return 0;
}

void kbase_ko_mmio_record_va_fault(uint64_t gpu_va, uint32_t fault_status)
{
	if (g_kbase_active_kbdev)
		kbase_ko_mmio_inject_mmu_fault(g_kbase_active_kbdev, 0U, gpu_va, fault_status);
}

#include <linux/platform_device.h>

struct kbase_clk_rate_trace_op_conf arb_clk_rate_trace_ops;

struct platform_device *platform_device_alloc(const char *name, int id)
{
	struct platform_device *pdev = (struct platform_device *)calloc(1, sizeof(*pdev));
	if (!pdev)
		return NULL;
	pdev->name = name;
	pdev->id = id;
	return pdev;
}

int platform_device_add_resources(struct platform_device *pdev,
				  const struct resource *res, unsigned int num)
{
	if (!pdev)
		return -EINVAL;
	if (!res || num == 0)
		return 0;
	struct resource *copy = (struct resource *)calloc(num, sizeof(*copy));
	if (!copy)
		return -ENOMEM;
	memcpy(copy, res, num * sizeof(*copy));
	free(pdev->resource);
	pdev->resource = copy;
	pdev->num_resources = num;
	return 0;
}

int platform_device_add_data(struct platform_device *pdev,
			     const void *data, size_t size)
{
	(void)pdev;
	(void)data;
	(void)size;
	return 0;
}

int platform_device_add(struct platform_device *pdev)
{
	return pdev ? 0 : -EINVAL;
}

void platform_device_put(struct platform_device *pdev)
{
	if (!pdev)
		return;
	free(pdev->resource);
	free(pdev);
}

void platform_device_unregister(struct platform_device *pdev)
{
	platform_device_put(pdev);
}

/* Virtual-MMIO-backed PM driver hooks for lifted mali_kbase_pm*.c (M2). */
static void kbase_ko_mmio_sync_pm_state(struct kbase_device *kbdev)
{
	if (!kbdev)
		return;
	if (kbdev->pm.backend.l2_desired) {
		kbdev->pm.backend.l2_state = KBASE_L2_ON;
		kbdev->pm.backend.gpu_ready = true;
		if (kbdev->reg) {
			u64 l2_present = kbase_reg_read64(kbdev, GPU_CONTROL_ENUM(L2_PRESENT));
			if (l2_present == 0)
				l2_present = 1ULL;
			kbase_reg_write64(kbdev, GPU_CONTROL_ENUM(L2_PWRON), l2_present);
		}
	} else if (!kbdev->pm.backend.l2_always_on) {
		kbdev->pm.backend.l2_state = KBASE_L2_OFF;
	}
	if (!kbdev->pm.backend.shaders_desired && kbdev->pm.backend.pm_current_policy &&
	    kbdev->pm.backend.pm_current_policy->shaders_needed &&
	    kbdev->pm.backend.pm_current_policy->shaders_needed(kbdev))
		kbdev->pm.backend.shaders_desired = true;
	if (kbdev->pm.backend.shaders_desired) {
		kbdev->pm.backend.shaders_state = KBASE_SHADERS_ON_CORESTACK_ON;
		kbdev->pm.backend.shaders_avail = kbdev->gpu_props.shader_present ?
			kbdev->gpu_props.shader_present : 0x7fULL;
		if (kbdev->reg) {
			kbase_reg_write64(kbdev, GPU_CONTROL_ENUM(SHADER_PWRON),
					  kbdev->pm.backend.shaders_avail);
		}
	} else {
		kbdev->pm.backend.shaders_state = KBASE_SHADERS_OFF_CORESTACK_OFF;
		kbdev->pm.backend.shaders_avail = 0;
	}
	if (kbdev->pm.backend.mcu_desired)
		kbdev->pm.backend.mcu_state = KBASE_MCU_ON;
	else
		kbdev->pm.backend.mcu_state = KBASE_MCU_OFF;
}

void kbase_pm_update_state(struct kbase_device *kbdev)
{
	kbase_ko_mmio_sync_pm_state(kbdev);
}

int kbase_pm_wait_for_desired_state(struct kbase_device *kbdev)
{
	kbase_ko_mmio_sync_pm_state(kbdev);
	return 0;
}

int kbase_pm_wait_for_l2_powered(struct kbase_device *kbdev)
{
	if (!kbdev)
		return -EINVAL;
	kbdev->pm.backend.l2_desired = true;
	kbase_ko_mmio_sync_pm_state(kbdev);
	return 0;
}

int kbase_pm_wait_for_cores_ready(struct kbase_device *kbdev)
{
	kbase_ko_mmio_sync_pm_state(kbdev);
	return 0;
}

u64 kbase_pm_get_ready_cores(struct kbase_device *kbdev, enum kbase_pm_core_type type)
{
	if (!kbdev)
		return 0;
	if (type == KBASE_PM_CORE_SHADER)
		return kbdev->pm.backend.shaders_avail ?
			kbdev->pm.backend.shaders_avail : kbdev->gpu_props.shader_present;
	if (type == KBASE_PM_CORE_L2)
		return kbdev->gpu_props.l2_present ? kbdev->gpu_props.l2_present : 1ULL;
	if (type == KBASE_PM_CORE_TILER)
		return kbdev->gpu_props.tiler_present ? kbdev->gpu_props.tiler_present : 1ULL;
	return 0;
}

u64 kbase_pm_get_present_cores(struct kbase_device *kbdev, enum kbase_pm_core_type type)
{
	if (!kbdev)
		return 0;
	if (type == KBASE_PM_CORE_SHADER)
		return kbdev->gpu_props.shader_present ? kbdev->gpu_props.shader_present : 0x7fULL;
	if (type == KBASE_PM_CORE_L2)
		return kbdev->gpu_props.l2_present ? kbdev->gpu_props.l2_present : 1ULL;
	if (type == KBASE_PM_CORE_TILER)
		return kbdev->gpu_props.tiler_present ? kbdev->gpu_props.tiler_present : 1ULL;
	return 0;
}

u64 kbase_pm_get_trans_cores(struct kbase_device *kbdev, enum kbase_pm_core_type type)
{
	(void)kbdev;
	(void)type;
	return 0;
}

bool kbase_pm_is_mcu_desired(struct kbase_device *kbdev)
{
	return kbdev ? kbdev->pm.backend.mcu_desired : false;
}

bool kbase_pm_is_l2_desired(struct kbase_device *kbdev)
{
	return kbdev ? kbdev->pm.backend.l2_desired : false;
}





int kbase_pm_driver_init(struct kbase_device *kbdev)
{
	(void)kbdev;
	return 0;
}

void kbase_pm_driver_term(struct kbase_device *kbdev)
{
	(void)kbdev;
}



bool kbase_pm_is_mcu_inactive(struct kbase_device *kbdev, enum kbase_mcu_state state)
{
	(void)kbdev;
	return state == KBASE_MCU_OFF || state == KBASE_MCU_ON_HALT || state == KBASE_MCU_IN_SLEEP;
}

void kbase_pm_enable_interrupts(struct kbase_device *kbdev)
{
	(void)kbdev;
}

void kbase_pm_disable_interrupts(struct kbase_device *kbdev)
{
	(void)kbdev;
}

void kbase_pm_disable_interrupts_nolock(struct kbase_device *kbdev)
{
	(void)kbdev;
}

void kbase_pm_clock_on(struct kbase_device *kbdev, bool is_resume)
{
	(void)kbdev;
	(void)is_resume;
}

bool kbase_pm_clock_off(struct kbase_device *kbdev)
{
	(void)kbdev;
	return true;
}

int kbase_pm_protected_mode_disable(struct kbase_device *kbdev)
{
	if (kbdev)
		kbdev->protected_mode = false;
	return 0;
}

void kbase_pm_cancel_deferred_poweroff(struct kbase_device *kbdev)
{
	(void)kbdev;
}

void kbase_synchronize_irqs(struct kbase_device *kbdev)
{
	(void)kbdev;
}

int kbase_pm_state_machine_init(struct kbase_device *kbdev)
{
	if (!kbdev)
		return -EINVAL;
	kbdev->pm.backend.l2_state = KBASE_L2_OFF;
	kbdev->pm.backend.shaders_state = KBASE_SHADERS_OFF_CORESTACK_OFF;
	kbdev->pm.backend.mcu_state = KBASE_MCU_OFF;
	return 0;
}

void kbase_pm_state_machine_term(struct kbase_device *kbdev)
{
	if (!kbdev)
		return;
	kbdev->pm.backend.l2_state = KBASE_L2_OFF;
	kbdev->pm.backend.shaders_state = KBASE_SHADERS_OFF_CORESTACK_OFF;
	kbdev->pm.backend.mcu_state = KBASE_MCU_OFF;
}

int kbase_pm_init_hw(struct kbase_device *kbdev, unsigned int flags)
{
	(void)flags;
	if (!kbdev)
		return -EINVAL;
	kbdev->pm.backend.l2_desired = true;
	kbdev->pm.backend.shaders_desired = true;
	kbdev->pm.backend.mcu_desired = true;
	kbase_ko_mmio_sync_pm_state(kbdev);
	return 0;
}

int kbase_pm_wait_for_poweroff_work_complete(struct kbase_device *kbdev)
{
	(void)kbdev;
	return 0;
}

static struct kbase_io_resources g_kbase_fake_io_resources = {
	.job_irq_number = 32,
	.mmu_irq_number = 33,
	.gpu_irq_number = 34,
	.io_memory_region = {
		.start = 0x10000000ULL,
		.end = 0x1000FFFFULL,
	},
};

static struct kbase_platform_config g_kbase_fake_platform_config = {
	.io_resources = &g_kbase_fake_io_resources,
};

struct kbase_platform_config *kbase_get_platform_config(void)
{
	return &g_kbase_fake_platform_config;
}

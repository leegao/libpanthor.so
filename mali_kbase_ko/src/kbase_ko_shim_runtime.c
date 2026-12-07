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

struct dma_fence *sync_file_get_fence(int fd)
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

void kbase_mmu_get_as_setup(struct kbase_mmu_table *mmut,
			    struct kbase_mmu_setup *const setup)
{
	if (!mmut || !setup)
		return;
	setup->transtab = (u64)mmut->pgd & ~0xFFFULL;
	setup->transcfg = AS_TRANSCFG_MODE_SET(0ULL, AS_TRANSCFG_MODE_AARCH64_4K);
	setup->memattr = 0x8848ULL;
}

void kbase_mmu_hw_configure(struct kbase_device *kbdev, struct kbase_as *as)
{
	(void)kbdev;
	(void)as;
}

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

u64 kbase_reg_read64_coherent(struct kbase_device *kbdev, u32 reg)
{
	(void)kbdev;
	if (reg == TIMESTAMP)
		return arch_timer_read_counter() + g_kbase_timestamp_offset;
	if (reg == CYCLE_COUNT)
		return (ktime_get_raw_ns() / 1000ULL) * 800ULL;
	return 0ULL;
}

void kbase_reg_write64(struct kbase_device *kbdev, u32 reg, u64 val)
{
	(void)kbdev;
	if (reg == TIMESTAMP_OFFSET)
		g_kbase_timestamp_offset = val;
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

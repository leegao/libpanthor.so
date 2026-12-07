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

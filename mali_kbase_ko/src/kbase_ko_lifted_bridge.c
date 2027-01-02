#define _GNU_SOURCE
#include "kbase_ko_lifted_bridge.h"

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

extern void nterp_csf_bridge_notify_va_map(uint32_t as_nr, uint64_t guest_va, void *host_ptr,
					   size_t size_bytes, uint32_t perm_flags) __attribute__((weak));
extern void nterp_csf_bridge_notify_va_unmap(uint32_t as_nr, uint64_t guest_va,
					     size_t size_bytes) __attribute__((weak));
extern int panthor_get_mmu_mode(void) __attribute__((weak));
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <poll.h>

#include <mali_kbase.h>
#include <linux/ukshim_phys_arena.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <mali_kbase_mem.h>
#include <mali_kbase_reg_track.h>
#include <mali_kbase_csf_firmware.h>
#include <mali_kbase_csf_scheduler.h>
#include <device/mali_kbase_device.h>
#include <linux/seq_file.h>
#include <linux/dma-buf.h>
#include <mali_kbase_csf_cpu_queue.h>
#include <mali_kbase_csf_util.h>

extern void kbase_ko_shim_set_doorbell_hook(void (*fn)(void *model));
extern void kbase_csf_ring_cs_user_doorbell(struct kbase_device *kbdev, struct kbase_queue *queue);
extern int kbase_device_list_init(struct kbase_device *kbdev);

#define KBASE_KO_LIFTED_MAX_QUEUES 64U
#define KBASE_KO_LIFTED_MAX_SYNCED 8192U
#define KBASE_KO_LIFTED_HASH_SIZE  16384U
#define KBASE_KO_LIFTED_HASH_MASK  (KBASE_KO_LIFTED_HASH_SIZE - 1U)
#define KBASE_KO_LIFTED_MAX_VMAS   4096U

struct kbase_ko_queue_sidecar {
	bool active;
	struct kbase_queue *queue;
	uint64_t buffer_gpu_va;
	uint32_t buffer_size;
	uint8_t group_handle;
	uint8_t csi_index;
	int doorbell_nr;
	void *user_io_pages;
	void *cs_state;
	bool blocked;
	uint64_t pending_extract;
};

struct kbase_ko_synced_reg {
	uint32_t gen;
	uint64_t start_pfn;
	size_t va_pages;
	size_t nents;
	uint64_t first_phys;
	uint64_t last_phys;
	uint64_t flags;
};

/* Sprint 5 S5.1: Sorted non-overlapping flat VMA span for relaxed MMU parity. */
struct kbase_ko_flat_vma {
	uint64_t va_start;
	uint64_t va_end;
	uint64_t phys_base;
	void *host_base;
	bool writable;
	bool executable;
};

#define KBASE_KO_FLAT_MRU_SIZE 4U

struct kbase_ko_lifted_ctx {
	struct kbase_device *kbdev;
	struct address_space mapping;
	struct inode inode;
	struct file filp;
	void *owner_ctx;
	kbase_ko_csf_drain_fn drain_cb;
	kbase_ko_csf_queue_release_fn release_cb;
	kbase_ko_mmu_map_fn mmu_map_cb;
	kbase_ko_mmu_unmap_fn mmu_unmap_cb;
	bool explicit_flags_set;
	int next_doorbell_nr;
	int event_fd;
	const void *bound_event_wq;
	uint32_t sync_gen;
	uint32_t synced_count;
	uint32_t hash_tombstones;
	bool hash_initialized;
	int32_t synced_hash[KBASE_KO_LIFTED_HASH_SIZE];
	struct kbase_ko_queue_sidecar queues[KBASE_KO_LIFTED_MAX_QUEUES];
	struct kbase_ko_synced_reg synced_regs[KBASE_KO_LIFTED_MAX_SYNCED];
	struct vm_area_struct *vmas[KBASE_KO_LIFTED_MAX_VMAS];
	uint32_t vma_count;
	/* Sprint 5 S5.1: Per-context relaxed flat interval table + 4-entry MRU. */
	struct kbase_ko_flat_vma *flat_vmas;
	uint32_t flat_vma_count;
	uint32_t flat_vma_cap;
	struct kbase_ko_flat_vma flat_mru[KBASE_KO_FLAT_MRU_SIZE];
	uint32_t flat_mru_next;
	uint64_t stat_lpae_walks;
	uint64_t stat_flat_mmu_hits;
	uint64_t stat_flat_mmu_misses;
};

static uint64_t g_lifted_user_doorbell_count = 0;
static uint64_t g_lifted_ioctl_delegated_count = 0;
static int g_next_dev_minor = 10;
static pthread_mutex_t g_dev_reg_lock = PTHREAD_MUTEX_INITIALIZER;
#define KBASE_KO_MAX_REG_KBDEVS 64U
static struct kbase_device *g_registered_kbdevs[KBASE_KO_MAX_REG_KBDEVS];
extern void kbase_device_list_term(struct kbase_device *kbdev);
extern void kbase_ko_wq_bind_eventfd(const void *wq, int event_fd);
extern void kbase_ko_wq_unbind_eventfd(const void *wq);

void kbase_ko_lifted_unregister_kbdev(struct kbase_device *kbdev)
{
	if (!kbdev)
		return;
	pthread_mutex_lock(&g_dev_reg_lock);
	for (uint32_t i = 0; i < KBASE_KO_MAX_REG_KBDEVS; i++) {
		if (g_registered_kbdevs[i] == kbdev) {
			g_registered_kbdevs[i] = NULL;
			kbase_device_list_term(kbdev);
			break;
		}
	}
	pthread_mutex_unlock(&g_dev_reg_lock);
}

static __thread struct kbase_ko_lifted_ctx *g_active_event_lctx = NULL;

static void lifted_kernel_doorbell_hook(void *model)
{
	(void)model;
	struct kbase_ko_lifted_ctx *lctx = g_active_event_lctx;
	if (lctx && lctx->drain_cb)
		lctx->drain_cb(lctx->owner_ctx);
}

static struct kbase_file *lctx_get_kfile(struct kbase_ko_lifted_ctx *lctx)
{
	return lctx ? (struct kbase_file *)lctx->filp.private_data : NULL;
}

static struct kbase_context *lctx_get_kctx(struct kbase_ko_lifted_ctx *lctx)
{
	struct kbase_file *kfile = lctx_get_kfile(lctx);
	if (!kfile)
		return NULL;
	if (atomic_read(&kfile->setup_state) != KBASE_FILE_COMPLETE)
		return NULL;
	return kfile->kctx;
}

static void lctx_ensure_event_wq_bound(struct kbase_ko_lifted_ctx *lctx)
{
	if (!lctx || lctx->event_fd < 0 || lctx->bound_event_wq)
		return;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx)
		return;
	lctx->bound_event_wq = &kctx->event_queue;
	kbase_ko_wq_bind_eventfd(lctx->bound_event_wq, lctx->event_fd);
}

void kbase_ko_lifted_bind_event_fd(void *lctx_opaque, int event_fd)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx)
		return;
	lctx->event_fd = event_fd;
	lctx_ensure_event_wq_bound(lctx);
}


static bool kbase_ko_is_relaxed_mmu(void)
{
	if (panthor_get_mmu_mode)
		return panthor_get_mmu_mode() == 1;
	const char *e1 = getenv("PANTHOR_MMU_MODE");
	const char *e2 = getenv("VULKEND_MMU_MODE");
	const char *val = (e1 && e1[0] != '\0') ? e1 : ((e2 && e2[0] != '\0') ? e2 : NULL);
	if (!val)
		return true; /* v236 S5.4: default mode is relaxed */
	if (strcmp(val, "strict") == 0 || strcmp(val, "0") == 0)
		return false;
	return true;
}

static void lctx_flat_invalidate_mru(struct kbase_ko_lifted_ctx *lctx)
{
	memset(lctx->flat_mru, 0, sizeof(lctx->flat_mru));
	lctx->flat_mru_next = 0;
}

static void lctx_flat_unmap_range(struct kbase_ko_lifted_ctx *lctx,
				  uint64_t va_start, uint64_t size_bytes)
{
	if (!lctx || size_bytes == 0ULL || lctx->flat_vma_count == 0U)
		return;
	uint64_t va_end = va_start + size_bytes;
	if (va_end < va_start)
		va_end = UINT64_MAX;
	uint32_t i = 0;
	bool changed = false;
	while (i < lctx->flat_vma_count) {
		struct kbase_ko_flat_vma *v = &lctx->flat_vmas[i];
		if (v->va_end <= va_start) {
			i++;
			continue;
		}
		if (v->va_start >= va_end)
			break;
		changed = true;
		if (va_start <= v->va_start && va_end >= v->va_end) {
			/* Fully covered: remove entry. */
			memmove(&lctx->flat_vmas[i], &lctx->flat_vmas[i + 1],
				(lctx->flat_vma_count - i - 1U) * sizeof(*v));
			lctx->flat_vma_count--;
		} else if (va_start <= v->va_start && va_end < v->va_end) {
			/* Trim left. */
			uint64_t trim = va_end - v->va_start;
			v->va_start = va_end;
			v->phys_base += trim;
			if (v->host_base)
				v->host_base = (uint8_t *)v->host_base + trim;
			i++;
		} else if (va_start > v->va_start && va_end >= v->va_end) {
			/* Trim right. */
			v->va_end = va_start;
			i++;
		} else {
			/* Split middle hole into left + right. */
			if (lctx->flat_vma_count >= lctx->flat_vma_cap) {
				uint32_t ncap = lctx->flat_vma_cap ? lctx->flat_vma_cap * 2U : 64U;
				struct kbase_ko_flat_vma *nv = (struct kbase_ko_flat_vma *)realloc(
					lctx->flat_vmas, ncap * sizeof(*nv));
				if (!nv)
					break;
				lctx->flat_vmas = nv;
				lctx->flat_vma_cap = ncap;
				v = &lctx->flat_vmas[i];
			}
			struct kbase_ko_flat_vma right = *v;
			uint64_t rtrim = va_end - v->va_start;
			right.va_start = va_end;
			right.phys_base += rtrim;
			if (right.host_base)
				right.host_base = (uint8_t *)right.host_base + rtrim;
			v->va_end = va_start;
			memmove(&lctx->flat_vmas[i + 2], &lctx->flat_vmas[i + 1],
				(lctx->flat_vma_count - i - 1U) * sizeof(*v));
			lctx->flat_vmas[i + 1] = right;
			lctx->flat_vma_count++;
			break;
		}
	}
	if (changed)
		lctx_flat_invalidate_mru(lctx);
}

static void lctx_flat_map_span(struct kbase_ko_lifted_ctx *lctx,
			       uint64_t gpu_va, uint64_t phys, void *host_va,
			       size_t size_bytes, uint64_t reg_flags)
{
	if (!lctx || size_bytes == 0U)
		return;
	lctx_flat_unmap_range(lctx, gpu_va, (uint64_t)size_bytes);
	bool writable = (reg_flags & KBASE_REG_GPU_WR) != 0ULL;
	bool executable = (reg_flags & KBASE_REG_GPU_NX) == 0ULL;
	uint64_t va_end = gpu_va + (uint64_t)size_bytes;

	/* Binary search insertion point. */
	uint32_t lo = 0, hi = lctx->flat_vma_count;
	while (lo < hi) {
		uint32_t mid = lo + (hi - lo) / 2U;
		if (lctx->flat_vmas[mid].va_start < gpu_va)
			lo = mid + 1U;
		else
			hi = mid;
	}

	/* Try coalescing with left neighbor. */
	if (lo > 0) {
		struct kbase_ko_flat_vma *prev = &lctx->flat_vmas[lo - 1U];
		uint64_t prev_len = prev->va_end - prev->va_start;
		if (prev->va_end == gpu_va &&
		    prev->writable == writable &&
		    prev->executable == executable &&
		    prev->phys_base + prev_len == phys &&
		    ((prev->host_base == NULL && host_va == NULL) ||
		     (prev->host_base != NULL && (uint8_t *)prev->host_base + prev_len == (uint8_t *)host_va))) {
			prev->va_end = va_end;
			lctx_flat_invalidate_mru(lctx);
			return;
		}
	}

	if (lctx->flat_vma_count >= lctx->flat_vma_cap) {
		uint32_t ncap = lctx->flat_vma_cap ? lctx->flat_vma_cap * 2U : 64U;
		struct kbase_ko_flat_vma *nv = (struct kbase_ko_flat_vma *)realloc(
			lctx->flat_vmas, ncap * sizeof(*nv));
		if (!nv)
			return;
		lctx->flat_vmas = nv;
		lctx->flat_vma_cap = ncap;
	}
	if (lo < lctx->flat_vma_count) {
		memmove(&lctx->flat_vmas[lo + 1U], &lctx->flat_vmas[lo],
			(lctx->flat_vma_count - lo) * sizeof(*lctx->flat_vmas));
	}
	lctx->flat_vmas[lo].va_start = gpu_va;
	lctx->flat_vmas[lo].va_end = va_end;
	lctx->flat_vmas[lo].phys_base = phys;
	lctx->flat_vmas[lo].host_base = host_va;
	lctx->flat_vmas[lo].writable = writable;
	lctx->flat_vmas[lo].executable = executable;
	lctx->flat_vma_count++;
	lctx_flat_invalidate_mru(lctx);
}

static inline uint32_t kbase_flags_to_vulkend_perm(uint64_t flags)
{
	uint32_t perm = 0u;
	if (flags & KBASE_REG_GPU_RD)
		perm |= 1u;
	if (flags & KBASE_REG_GPU_WR)
		perm |= 2u;
	if ((flags & KBASE_REG_GPU_NX) == 0ULL)
		perm |= 4u;
	return perm ? perm : 3u;
}

static void lctx_map_region_runs(struct kbase_ko_lifted_ctx *lctx,
				 const struct kbase_va_region *reg)
{
	if (!lctx || !reg || !reg->gpu_alloc)
		return;
	if (reg->gpu_alloc->type == KBASE_MEM_TYPE_IMPORTED_UMM &&
	    reg->gpu_alloc->imported.umm.dma_buf &&
	    reg->gpu_alloc->imported.umm.dma_buf->virt_base) {
		struct dma_buf *db = reg->gpu_alloc->imported.umm.dma_buf;
		uint64_t gpu_va = (uint64_t)reg->start_pfn << PAGE_SHIFT;
		uint64_t phys = (reg->gpu_alloc->pages && reg->gpu_alloc->nents > 0)
				? (uint64_t)as_phys_addr_t(reg->gpu_alloc->pages[0])
				: gpu_va;
		lctx_flat_map_span(lctx, gpu_va, phys, db->virt_base,
				   reg->nr_pages << PAGE_SHIFT, (uint64_t)reg->flags);
		if (lctx->mmu_map_cb)
			(void)lctx->mmu_map_cb(lctx->owner_ctx, gpu_va, phys, db->virt_base,
					       reg->nr_pages, (uint64_t)reg->flags);
		if (nterp_csf_bridge_notify_va_map)
			nterp_csf_bridge_notify_va_map(0u, gpu_va, db->virt_base,
						       reg->nr_pages << PAGE_SHIFT,
						       kbase_flags_to_vulkend_perm((uint64_t)reg->flags));
		return;
	}
	if (!reg->gpu_alloc->pages)
		return;
	size_t nents = reg->gpu_alloc->nents;
	if (nents > reg->nr_pages)
		nents = reg->nr_pages;
	size_t i = 0;
	while (i < nents) {
		phys_addr_t pa = as_phys_addr_t(reg->gpu_alloc->pages[i]);
		struct page *pg = pa ? phys_to_page(pa) : NULL;
		if (!pg || !pg->va) {
			i++;
			continue;
		}
		size_t run_start = i;
		uint64_t run_phys = (uint64_t)pg->phys_addr;
		uint8_t *run_va = (uint8_t *)pg->va;
		size_t run_len = 1;
		while (i + run_len < nents) {
			phys_addr_t npa = as_phys_addr_t(reg->gpu_alloc->pages[i + run_len]);
			struct page *npg = npa ? phys_to_page(npa) : NULL;
			if (!npg || !npg->va)
				break;
			if ((uint64_t)npg->phys_addr != run_phys + run_len * PAGE_SIZE ||
			    (uint8_t *)npg->va != run_va + run_len * PAGE_SIZE)
				break;
			run_len++;
		}
		uint64_t gpu_va = (uint64_t)(reg->start_pfn + run_start) << PAGE_SHIFT;
		lctx_flat_map_span(lctx, gpu_va, run_phys, run_va,
				   run_len << PAGE_SHIFT, (uint64_t)reg->flags);
		if (lctx->mmu_map_cb)
			(void)lctx->mmu_map_cb(lctx->owner_ctx, gpu_va, run_phys, run_va, run_len,
					       (uint64_t)reg->flags);
		if (nterp_csf_bridge_notify_va_map)
			nterp_csf_bridge_notify_va_map(0u, gpu_va, run_va,
						       run_len << PAGE_SHIFT,
						       kbase_flags_to_vulkend_perm((uint64_t)reg->flags));
		i += run_len;
	}
}

static inline uint32_t lctx_pfn_hash(uint64_t pfn)
{
	uint64_t x = pfn ^ (pfn >> 30);
	x *= 0xbf58476d1ce4e5b9ULL;
	x ^= x >> 27;
	return (uint32_t)x & KBASE_KO_LIFTED_HASH_MASK;
}

static void lctx_hash_rebuild(struct kbase_ko_lifted_ctx *lctx)
{
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_HASH_SIZE; i++)
		lctx->synced_hash[i] = -1;
	lctx->hash_tombstones = 0;
	lctx->hash_initialized = true;
	for (uint32_t i = 0; i < lctx->synced_count; i++) {
		uint32_t h = lctx_pfn_hash(lctx->synced_regs[i].start_pfn);
		while (lctx->synced_hash[h] >= 0)
			h = (h + 1U) & KBASE_KO_LIFTED_HASH_MASK;
		lctx->synced_hash[h] = (int32_t)i;
	}
}

static int32_t lctx_hash_find(struct kbase_ko_lifted_ctx *lctx, uint64_t pfn, uint32_t *out_bucket)
{
	uint32_t h = lctx_pfn_hash(pfn);
	int32_t first_tomb = -1;
	for (uint32_t probe = 0; probe < KBASE_KO_LIFTED_HASH_SIZE; probe++) {
		int32_t idx = lctx->synced_hash[h];
		if (idx == -1) {
			if (out_bucket)
				*out_bucket = (first_tomb >= 0) ? (uint32_t)first_tomb : h;
			return -1;
		}
		if (idx == -2) {
			if (first_tomb < 0)
				first_tomb = (int32_t)h;
		} else if (lctx->synced_regs[idx].start_pfn == pfn) {
			if (out_bucket)
				*out_bucket = h;
			return idx;
		}
		h = (h + 1U) & KBASE_KO_LIFTED_HASH_MASK;
	}
	return -1;
}

static void lctx_refault_grown_vmas(struct kbase_ko_lifted_ctx *lctx,
				    const struct kbase_va_region *reg,
				    size_t old_nents, size_t new_nents)
{
	if (!reg || !reg->gpu_alloc || !reg->gpu_alloc->pages || new_nents <= old_nents)
		return;
	for (uint32_t i = 0; i < lctx->vma_count; i++) {
		struct vm_area_struct *vma = lctx->vmas[i];
		if (!vma || !vma->host_mmap_active)
			continue;
		struct kbase_cpu_mapping *cmap = (struct kbase_cpu_mapping *)vma->vm_private_data;
		if (!cmap || cmap->alloc != reg->gpu_alloc)
			continue;
		size_t vma_pages = (vma->vm_end - vma->vm_start) >> PAGE_SHIFT;
		size_t end_p = new_nents < vma_pages ? new_nents : vma_pages;
		for (size_t p = old_nents; p < end_p; p++) {
			phys_addr_t pa = as_phys_addr_t(reg->gpu_alloc->pages[p]);
			if (!pa)
				continue;
			(void)vmf_insert_pfn_prot(vma, vma->vm_start + (p << PAGE_SHIFT),
						  PFN_DOWN(pa), vma->vm_page_prot);
		}
	}
}

static void lctx_sync_host_mmu(struct kbase_ko_lifted_ctx *lctx)
{
	if (!lctx)
		return;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx)
		return;
	if (!lctx->hash_initialized || lctx->hash_tombstones > (KBASE_KO_LIFTED_HASH_SIZE / 4U))
		lctx_hash_rebuild(lctx);

	uint32_t gen = ++lctx->sync_gen;
	if (gen == 0)
		gen = ++lctx->sync_gen;

	kbase_gpu_vm_lock(kctx);
	for (enum kbase_memory_zone z = 0; z < CONTEXT_ZONE_MAX; z++) {
		struct rb_node *node = rb_first(&kctx->reg_zone[z].reg_rbtree);
		for (; node; node = rb_next(node)) {
			struct kbase_va_region *reg = rb_entry(node, struct kbase_va_region, rblink);
			if ((reg->flags & KBASE_REG_FREE) || !reg->gpu_alloc ||
			    !reg->gpu_alloc->pages || reg->gpu_alloc->nents == 0)
				continue;
			size_t nents = reg->gpu_alloc->nents;
			uint64_t first_phys = (uint64_t)as_phys_addr_t(reg->gpu_alloc->pages[0]);
			uint64_t last_phys = (uint64_t)as_phys_addr_t(reg->gpu_alloc->pages[nents - 1]);
			uint32_t bucket = 0;
			int32_t match = lctx_hash_find(lctx, reg->start_pfn, &bucket);
			if (match >= 0) {
				struct kbase_ko_synced_reg *sr = &lctx->synced_regs[match];
				sr->gen = gen;
				if (sr->va_pages == reg->nr_pages && sr->nents == nents &&
				    sr->first_phys == first_phys && sr->last_phys == last_phys &&
				    sr->flags == (uint64_t)reg->flags)
					continue;
				size_t old_nents = sr->nents;
				lctx_flat_unmap_range(lctx, sr->start_pfn << PAGE_SHIFT,
						      sr->va_pages << PAGE_SHIFT);
				if (lctx->mmu_unmap_cb)
					lctx->mmu_unmap_cb(lctx->owner_ctx,
							   sr->start_pfn << PAGE_SHIFT, sr->va_pages);
				if (nterp_csf_bridge_notify_va_unmap)
					nterp_csf_bridge_notify_va_unmap(UINT32_MAX,
									 sr->start_pfn << PAGE_SHIFT,
									 sr->va_pages << PAGE_SHIFT);
				lctx_map_region_runs(lctx, reg);
				if (nents > old_nents)
					lctx_refault_grown_vmas(lctx, reg, old_nents, nents);
				sr->va_pages = reg->nr_pages;
				sr->nents = nents;
				sr->first_phys = first_phys;
				sr->last_phys = last_phys;
				sr->flags = (uint64_t)reg->flags;
			} else if (lctx->synced_count < KBASE_KO_LIFTED_MAX_SYNCED) {
				uint32_t idx = lctx->synced_count++;
				struct kbase_ko_synced_reg *sr = &lctx->synced_regs[idx];
				lctx_map_region_runs(lctx, reg);
				sr->gen = gen;
				sr->start_pfn = reg->start_pfn;
				sr->va_pages = reg->nr_pages;
				sr->nents = nents;
				sr->first_phys = first_phys;
				sr->last_phys = last_phys;
				sr->flags = (uint64_t)reg->flags;
				if (lctx->synced_hash[bucket] == -2 && lctx->hash_tombstones > 0)
					lctx->hash_tombstones--;
				lctx->synced_hash[bucket] = (int32_t)idx;
			}
		}
	}
	kbase_gpu_vm_unlock(kctx);

	uint32_t i = 0;
	while (i < lctx->synced_count) {
		if (lctx->synced_regs[i].gen != gen) {
			uint64_t dead_pfn = lctx->synced_regs[i].start_pfn;
			lctx_flat_unmap_range(lctx, dead_pfn << PAGE_SHIFT,
					      lctx->synced_regs[i].va_pages << PAGE_SHIFT);
			if (lctx->mmu_unmap_cb)
				lctx->mmu_unmap_cb(lctx->owner_ctx,
						   dead_pfn << PAGE_SHIFT,
						   lctx->synced_regs[i].va_pages);
			if (nterp_csf_bridge_notify_va_unmap)
				nterp_csf_bridge_notify_va_unmap(UINT32_MAX,
								 dead_pfn << PAGE_SHIFT,
								 lctx->synced_regs[i].va_pages << PAGE_SHIFT);
			uint32_t dead_b = 0;
			if (lctx_hash_find(lctx, dead_pfn, &dead_b) >= 0) {
				lctx->synced_hash[dead_b] = -2;
				lctx->hash_tombstones++;
			}
			uint32_t last = --lctx->synced_count;
			if (i != last) {
				lctx->synced_regs[i] = lctx->synced_regs[last];
				uint32_t moved_b = 0;
				if (lctx_hash_find(lctx, lctx->synced_regs[i].start_pfn, &moved_b) >= 0)
					lctx->synced_hash[moved_b] = (int32_t)i;
			}
		} else {
			i++;
		}
	}
}

static void release_queue_sidecar(struct kbase_ko_lifted_ctx *lctx,
				  struct kbase_ko_queue_sidecar *sc)
{
	if (!sc || !sc->active)
		return;
	if (sc->queue) {
		/* Clear user_io_addr and user doorbell before lifted teardown. */
		sc->queue->user_io_addr = NULL;
		sc->queue->doorbell_nr = KBASEP_USER_DB_NR_INVALID;
		sc->queue->handle = BASEP_MEM_INVALID_HANDLE;
	}
	if (lctx->release_cb)
		lctx->release_cb(lctx->owner_ctx, sc->user_io_pages, sc->cs_state);
	memset(sc, 0, sizeof(*sc));
}

void *kbase_ko_lifted_open(void *kbdev_opaque,
			   void *owner_ctx,
			   kbase_ko_csf_drain_fn drain_cb,
			   kbase_ko_csf_queue_release_fn release_cb,
			   kbase_ko_mmu_map_fn mmu_map_cb,
			   kbase_ko_mmu_unmap_fn mmu_unmap_cb)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbdev_opaque;
	if (!kbdev || !kbdev->mdev.fops || !kbdev->mdev.fops->open)
		return NULL;

	pthread_mutex_lock(&g_dev_reg_lock);
	bool already_reg = false;
	for (uint32_t i = 0; i < KBASE_KO_MAX_REG_KBDEVS; i++) {
		if (g_registered_kbdevs[i] == kbdev) { already_reg = true; break; }
	}
	if (!already_reg) {
		kbdev->mdev.minor = g_next_dev_minor++;
		INIT_LIST_HEAD(&kbdev->entry);
		(void)kbase_device_list_init(kbdev);
		for (uint32_t i = 0; i < KBASE_KO_MAX_REG_KBDEVS; i++) {
			if (!g_registered_kbdevs[i]) { g_registered_kbdevs[i] = kbdev; break; }
		}
	}
	int minor = kbdev->mdev.minor;
	pthread_mutex_unlock(&g_dev_reg_lock);

	struct kbase_ko_lifted_ctx *lctx =
		(struct kbase_ko_lifted_ctx *)calloc(1, sizeof(*lctx));
	if (!lctx)
		return NULL;

	lctx->kbdev = kbdev;
	lctx->owner_ctx = owner_ctx;
	lctx->drain_cb = drain_cb;
	lctx->release_cb = release_cb;
	lctx->mmu_map_cb = mmu_map_cb;
	lctx->mmu_unmap_cb = mmu_unmap_cb;
	lctx->inode.i_rdev = (unsigned int)minor;
	lctx->inode.i_mapping = &lctx->mapping;
	lctx->filp.f_inode = &lctx->inode;
	lctx->next_doorbell_nr = 1;
	lctx->event_fd = -1;
	lctx->bound_event_wq = NULL;

	/* Lifted kbase_open() in mali_kbase_core_linux.c creates struct kbase_file. */
	int err = kbdev->mdev.fops->open(&lctx->inode, &lctx->filp);
	if (err != 0) {
		free(lctx);
		return NULL;
	}
	return lctx;
}

void kbase_ko_lifted_close(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx)
		return;

	/* Release host-owned CSF sidecars before lifted kbase_destroy_context(). */
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (lctx->queues[i].active)
			release_queue_sidecar(lctx, &lctx->queues[i]);
	}

	/*
	 * Run lifted kbase_release() -> kbase_destroy_context() BEFORE freeing
	 * region allocs: kbase_csf_ctx_term() accesses queue->queue_reg and then
	 * kbase_region_tracker_term() frees all struct kbase_va_region nodes.
	 */
	for (uint32_t i = 0; i < lctx->vma_count; i++) {
		struct vm_area_struct *vma = lctx->vmas[i];
		if (!vma)
			continue;
		kbase_ko_shim_unregister_vma(vma);
		if (vma->vm_ops && vma->vm_ops->close)
			vma->vm_ops->close(vma);
		syscall(SYS_munmap, (void *)vma->vm_start, vma->vm_end - vma->vm_start);
		free(vma);
		lctx->vmas[i] = NULL;
	}
	lctx->vma_count = 0;
	for (uint32_t i = 0; i < lctx->synced_count; i++) {
		if (lctx->mmu_unmap_cb) {
			lctx->mmu_unmap_cb(lctx->owner_ctx,
					   lctx->synced_regs[i].start_pfn << PAGE_SHIFT,
					   lctx->synced_regs[i].va_pages);
		}
		if (nterp_csf_bridge_notify_va_unmap) {
			nterp_csf_bridge_notify_va_unmap(UINT32_MAX,
							 lctx->synced_regs[i].start_pfn << PAGE_SHIFT,
							 lctx->synced_regs[i].va_pages << PAGE_SHIFT);
		}
	}
	lctx->synced_count = 0;

	if (lctx->bound_event_wq) {
		kbase_ko_wq_unbind_eventfd(lctx->bound_event_wq);
		lctx->bound_event_wq = NULL;
	}
	struct kbase_context *closing_kctx = lctx_get_kctx(lctx);
	if (closing_kctx && lctx->kbdev && lctx->kbdev->csf.scheduler.kthread_running) {
		/* VX504X08X kbase_csf_ctx_term() omits draining pending_sync_update;
		 * drain before release() so mali-gpuq-kthread never dereferences a freed kctx. */
		kbase_csf_scheduler_wait_for_kthread_pending_work(
			lctx->kbdev, &closing_kctx->csf.pending_sync_update);
	}

	if (lctx->kbdev && lctx->kbdev->mdev.fops && lctx->kbdev->mdev.fops->release)
		(void)lctx->kbdev->mdev.fops->release(&lctx->inode, &lctx->filp);

	free(lctx->flat_vmas);
	lctx->flat_vmas = NULL;
	free(lctx);
}

int kbase_ko_lifted_ioctl(void *lctx_opaque, unsigned int cmd, void *arg)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !lctx->kbdev || !lctx->kbdev->mdev.fops ||
	    !lctx->kbdev->mdev.fops->unlocked_ioctl)
		return -EBADF;

	struct kbase_file *kfile = lctx_get_kfile(lctx);
	if (!kfile)
		return -EBADF;

	unsigned int nr = _IOC_NR(cmd);

	/* Allow repeated VERSION_CHECK probes prior to SET_FLAGS (e.g. test_v32). */
	if (nr == _IOC_NR(KBASE_IOCTL_VERSION_CHECK)) {
		if (!arg)
			return -EINVAL;
		if (atomic_read(&kfile->setup_state) == KBASE_FILE_NEED_CTX)
			atomic_set(&kfile->setup_state, KBASE_FILE_NEED_VSN);
	}

	/*
	 * Legacy tests may call SET_FLAGS without an explicit VERSION_CHECK first.
	 * Run a default 1.38 handshake through lifted kbase_ioctl() so the
	 * upstream kbase_file state machine advances cleanly to KBASE_FILE_NEED_CTX.
	 */
	if (nr == _IOC_NR(KBASE_IOCTL_SET_FLAGS)) {
		if (!arg)
			return -EINVAL;
		if (lctx->explicit_flags_set)
			return -EINVAL;
		if (atomic_read(&kfile->setup_state) == KBASE_FILE_NEED_VSN) {
			struct kbase_ioctl_version_check vc = {
				.major = BASE_UK_VERSION_MAJOR,
				.minor = BASE_UK_VERSION_MINOR,
			};
			long verr = lctx->kbdev->mdev.fops->unlocked_ioctl(
				&lctx->filp, KBASE_IOCTL_VERSION_CHECK, (unsigned long)&vc);
			if (verr < 0)
				return (int)verr;
		}
		if (atomic_read(&kfile->setup_state) == KBASE_FILE_COMPLETE) {
			/* Context was lazily created earlier; validate flags & record explicit set. */
			struct kbase_ioctl_set_flags *sf = (struct kbase_ioctl_set_flags *)arg;
			if (sf->create_flags != (sf->create_flags & BASEP_CONTEXT_CREATE_KERNEL_FLAGS))
				return -EINVAL;
			lctx->explicit_flags_set = true;
			return 0;
		}
	}

	__atomic_add_fetch(&g_lifted_ioctl_delegated_count, 1ULL, __ATOMIC_RELAXED);
	long ret = lctx->kbdev->mdev.fops->unlocked_ioctl(&lctx->filp, cmd, (unsigned long)arg);

	if (nr == _IOC_NR(KBASE_IOCTL_SET_FLAGS)) {
		if (ret == 0) {
			lctx->explicit_flags_set = true;
			lctx_ensure_event_wq_bound(lctx);
		}
		else if (ret == -EPERM && atomic_read(&kfile->setup_state) == KBASE_FILE_COMPLETE)
			ret = -EINVAL;
	}
	if (ret >= 0) {
		switch (nr) {
		case _IOC_NR(KBASE_IOCTL_MEM_ALLOC):
		case _IOC_NR(KBASE_IOCTL_MEM_ALLOC_EX):
		case _IOC_NR(KBASE_IOCTL_MEM_COMMIT):
		case _IOC_NR(KBASE_IOCTL_MEM_FREE):
		case _IOC_NR(KBASE_IOCTL_MEM_FLAGS_CHANGE):
		case _IOC_NR(KBASE_IOCTL_MEM_ALIAS):
		case _IOC_NR(KBASE_IOCTL_MEM_IMPORT):
		case _IOC_NR(KBASE_IOCTL_STICKY_RESOURCE_MAP):
		case _IOC_NR(KBASE_IOCTL_STICKY_RESOURCE_UNMAP):
		case _IOC_NR(KBASE_IOCTL_MEM_JIT_INIT):
		case _IOC_NR(KBASE_IOCTL_MEM_EXEC_INIT):
		case _IOC_NR(KBASE_IOCTL_CS_TILER_HEAP_INIT):
		case _IOC_NR(KBASE_IOCTL_CS_TILER_HEAP_TERM):
		case _IOC_NR(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE):
		case _IOC_NR(KBASE_IOCTL_CS_QUEUE_REGISTER):
		case _IOC_NR(KBASE_IOCTL_CS_QUEUE_REGISTER_EX):
		case _IOC_NR(KBASE_IOCTL_CS_QUEUE_BIND):
		case _IOC_NR(KBASE_IOCTL_CS_QUEUE_TERMINATE):
		case _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE):
		case _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE):
			lctx_sync_host_mmu(lctx);
			break;
		default:
			break;
		}
	}
	return (int)ret;
}

int kbase_ko_lifted_ensure_kctx(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx)
		return -EBADF;
	struct kbase_file *kfile = lctx_get_kfile(lctx);
	if (!kfile)
		return -EBADF;
	if (atomic_read(&kfile->setup_state) == KBASE_FILE_COMPLETE && kfile->kctx)
		return 0;

	if (atomic_read(&kfile->setup_state) == KBASE_FILE_NEED_VSN) {
		struct kbase_ioctl_version_check vc = {
			.major = BASE_UK_VERSION_MAJOR,
			.minor = BASE_UK_VERSION_MINOR,
		};
		long err = lctx->kbdev->mdev.fops->unlocked_ioctl(
			&lctx->filp, KBASE_IOCTL_VERSION_CHECK, (unsigned long)&vc);
		if (err < 0)
			return (int)err;
	}
	if (atomic_read(&kfile->setup_state) == KBASE_FILE_NEED_CTX) {
		struct kbase_ioctl_set_flags sf = { .create_flags = 0 };
		long err = lctx->kbdev->mdev.fops->unlocked_ioctl(
			&lctx->filp, KBASE_IOCTL_SET_FLAGS, (unsigned long)&sf);
		if (err < 0)
			return (int)err;
	}
	lctx_ensure_event_wq_bound(lctx);
	return lctx_get_kctx(lctx) ? 0 : -EPERM;
}

bool kbase_ko_lifted_is_flags_set(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	return lctx ? lctx->explicit_flags_set : false;
}

uint32_t kbase_ko_lifted_get_ctx_id(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	return kctx ? (uint32_t)kctx->id : 0U;
}

int kbase_ko_lifted_mmap(void *lctx_opaque, void *addr, size_t length,
			 int prot, int flags, off_t offset, void **out_ptr)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !lctx->kbdev || !lctx->kbdev->mdev.fops ||
	    !lctx->kbdev->mdev.fops->mmap || length == 0 || !out_ptr)
		return -EINVAL;
	int err = kbase_ko_lifted_ensure_kctx(lctx);
	if (err != 0)
		return err;

	size_t aligned_len = (length + PAGE_SIZE - 1U) & ~(size_t)(PAGE_SIZE - 1U);
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx)
		return -EPERM;
	unsigned long pgoff = (unsigned long)((uint64_t)offset >> PAGE_SHIFT);
	unsigned long unmapped = kbase_context_get_unmapped_area(
		kctx, (unsigned long)(uintptr_t)addr, aligned_len, pgoff, (unsigned long)flags);
	if (IS_ERR_VALUE(unmapped))
		return (int)(long)unmapped;
	void *hint = (void *)(uintptr_t)unmapped;

	extern void kbase_ko_install_sigsegv_handler(void);
	kbase_ko_install_sigsegv_handler();
	void *reserved = mmap(hint, aligned_len, PROT_NONE,
			      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (reserved == MAP_FAILED)
		return -ENOMEM;

	struct vm_area_struct *vma = (struct vm_area_struct *)calloc(1, sizeof(*vma));
	if (!vma) {
		syscall(SYS_munmap, reserved, aligned_len);
		return -ENOMEM;
	}
	vma->vm_start = (unsigned long)(uintptr_t)reserved;
	vma->vm_end = vma->vm_start + aligned_len;
	vma->vm_pgoff = (unsigned long)((uint64_t)offset >> PAGE_SHIFT);
	vma->vm_file = &lctx->filp;
	vma->vm_mm = current->mm;
	vma->vm_page_prot = PAGE_SHARED;
	vma->vm_flags = 0;
	if (prot & PROT_READ)
		vma->vm_flags |= VM_READ | VM_MAYREAD;
	if (prot & PROT_WRITE)
		vma->vm_flags |= VM_WRITE | VM_MAYWRITE;
	if (prot & PROT_EXEC)
		vma->vm_flags |= VM_EXEC | VM_MAYEXEC;
	if (flags & MAP_SHARED)
		vma->vm_flags |= VM_SHARED | VM_MAYSHARE;
	vma->host_mmap_active = true;

	err = lctx->kbdev->mdev.fops->mmap(&lctx->filp, vma);
	if (err != 0) {
		syscall(SYS_munmap, reserved, aligned_len);
		free(vma);
		return err;
	}
	/*
	 * Alias UMM via dma_buf_mmap; USER_BUF CPU mmap uses a writable host copy
	 * (while GPU LPAE walks share the original host pages zero-copy via external
	 * page registration). Normal kbase VMAs remain PROT_NONE until first CPU
	 * touch traps SIGSEGV into kbase_ko_handle_cpu_fault() -> vma->vm_ops->fault().
	 */
	/* Only normal kbase memory VMAs (not tracking/user_reg/user_io special handles) store kbase_cpu_mapping in vm_private_data. */
	bool is_special_handle =
		(pgoff == (BASE_MEM_MAP_TRACKING_HANDLE >> PAGE_SHIFT)) ||
		(pgoff == (BASEP_MEM_CSF_USER_REG_PAGE_HANDLE >> PAGE_SHIFT)) ||
		(pgoff >= (BASEP_MEM_CSF_USER_IO_PAGES_HANDLE >> PAGE_SHIFT) &&
		 pgoff < (BASE_MEM_COOKIE_BASE >> PAGE_SHIFT));
	struct kbase_cpu_mapping *cmap =
		is_special_handle ? NULL : (struct kbase_cpu_mapping *)vma->vm_private_data;
	if (cmap && cmap->alloc && cmap->alloc->type == KBASE_MEM_TYPE_IMPORTED_UMM &&
	    cmap->alloc->imported.umm.dma_buf) {
		(void)dma_buf_mmap(cmap->alloc->imported.umm.dma_buf, vma, 0);
	} else if (cmap && cmap->alloc && cmap->alloc->type == KBASE_MEM_TYPE_IMPORTED_USER_BUF &&
		   cmap->alloc->imported.user_buf.address != 0) {
		(void)syscall(SYS_mprotect, reserved, aligned_len, PROT_READ | PROT_WRITE);
		size_t cp = cmap->alloc->imported.user_buf.size;
		if (cp > aligned_len)
			cp = aligned_len;
		memcpy((void *)vma->vm_start,
		       (const void *)(uintptr_t)cmap->alloc->imported.user_buf.address, cp);
		if (prot != (PROT_READ | PROT_WRITE))
			(void)syscall(SYS_mprotect, reserved, aligned_len, prot);
	}

	if (lctx->vma_count < KBASE_KO_LIFTED_MAX_VMAS)
		lctx->vmas[lctx->vma_count++] = vma;
	kbase_ko_shim_register_vma(vma);
	lctx_sync_host_mmu(lctx);
	*out_ptr = reserved;
	return 0;
}

int kbase_ko_lifted_munmap(void *lctx_opaque, void *addr, size_t length)
{
	(void)length;
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !addr)
		return -EINVAL;
	for (uint32_t i = 0; i < lctx->vma_count; i++) {
		struct vm_area_struct *vma = lctx->vmas[i];
		if (vma && vma->vm_start == (unsigned long)(uintptr_t)addr) {
			lctx->vmas[i] = lctx->vmas[--lctx->vma_count];
			lctx->vmas[lctx->vma_count] = NULL;
			kbase_ko_shim_unregister_vma(vma);
			if (vma->vm_ops && vma->vm_ops->close)
				vma->vm_ops->close(vma);
			syscall(SYS_munmap, (void *)vma->vm_start, vma->vm_end - vma->vm_start);
			free(vma);
			lctx_sync_host_mmu(lctx);
			return 0;
		}
	}
	return -ENOENT;
}

int kbase_ko_lifted_csf_complete_bind_mmap(void *lctx_opaque,
					   uint64_t mmap_offset,
					   void *(*alloc_user_io)(void *owner_ctx),
					   void *(*create_cs_state)(void *owner_ctx),
					   void **out_user_io_pages)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx)
		return 0;

	uint64_t base_off = (uint64_t)BASEP_MEM_CSF_USER_IO_PAGES_HANDLE;
	uint64_t end_off = base_off + (uint64_t)KBASE_CSF_NUM_USER_IO_PAGES_HANDLE * PAGE_SIZE;
	if (mmap_offset < base_off || mmap_offset >= end_off)
		return 0;

	unsigned long cookie_nr = (unsigned long)((mmap_offset - base_off) >> PAGE_SHIFT);
	mutex_lock(&kctx->csf.lock);
	struct kbase_queue *queue = kctx->csf.user_pages_info[cookie_nr];
	if (!queue) {
		mutex_unlock(&kctx->csf.lock);
		return -EINVAL;
	}

	/* Check if already bound with a sidecar. */
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (lctx->queues[i].active && lctx->queues[i].queue == queue) {
			if (out_user_io_pages)
				*out_user_io_pages = lctx->queues[i].user_io_pages;
			mutex_unlock(&kctx->csf.lock);
			return 1;
		}
	}

	int slot = -1;
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (!lctx->queues[i].active) {
			slot = (int)i;
			break;
		}
	}
	if (slot < 0) {
		mutex_unlock(&kctx->csf.lock);
		return -ENOMEM;
	}

	void *user_io_pages = alloc_user_io ? alloc_user_io(lctx->owner_ctx) : NULL;
	if (!user_io_pages) {
		mutex_unlock(&kctx->csf.lock);
		return -ENOMEM;
	}
	void *cs_state = create_cs_state ? create_cs_state(lctx->owner_ctx) : NULL;

	/* Assign a valid user doorbell number (1 .. num_doorbells-1). */
	int db_nr = lctx->next_doorbell_nr++;
	if (db_nr >= (int)lctx->kbdev->csf.num_doorbells) {
		lctx->next_doorbell_nr = 1;
		db_nr = lctx->next_doorbell_nr++;
	}

	queue->user_io_addr = (u64 *)((uint8_t *)user_io_pages + PAGE_SIZE);
	queue->doorbell_nr = db_nr;
	queue->bind_state = KBASE_CSF_QUEUE_BOUND;
	queue->enabled = true;

	/* Release cookie slot after bind completes, matching upstream mmap_user_io_pages(). */
	kctx->csf.user_pages_info[cookie_nr] = NULL;
	bitmap_set(kctx->csf.cookies, cookie_nr, 1);

	struct kbase_ko_queue_sidecar *sc = &lctx->queues[slot];
	memset(sc, 0, sizeof(*sc));
	sc->active = true;
	sc->queue = queue;
	sc->buffer_gpu_va = queue->base_addr;
	sc->buffer_size = queue->size;
	sc->group_handle = queue->group ? queue->group->handle : 0U;
	sc->csi_index = (queue->csi_index >= 0) ? (uint8_t)queue->csi_index : 0U;
	sc->doorbell_nr = db_nr;
	sc->user_io_pages = user_io_pages;
	sc->cs_state = cs_state;

	mutex_unlock(&kctx->csf.lock);

	if (out_user_io_pages)
		*out_user_io_pages = user_io_pages;
	return 1;
}

bool kbase_ko_lifted_csf_owns_user_io(void *lctx_opaque, void *addr)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !addr)
		return false;
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (lctx->queues[i].active && lctx->queues[i].user_io_pages == addr)
			return true;
	}
	return false;
}

extern uint64_t kbase_ko_get_user_doorbell_mmio_count(void);

int kbase_ko_lifted_csf_queue_kick(void *lctx_opaque, void *kick_ioctl)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !kick_ioctl)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;

	uint64_t mmio_before = kbase_ko_get_user_doorbell_mmio_count();

	/* Delegate through unmodified mali_kbase_core_linux.c -> kbase_csf_queue_kick(). */
	int ret = kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_CS_QUEUE_KICK, kick_ioctl);
	if (ret != 0)
		return ret;

	/*
	 * Drain kbdev->csf.pending_gpuq_kick_queues[] and ring lifted
	 * kbase_csf_ring_cs_user_doorbell(kbdev, queue) so the user doorbell MMIO
	 * write wakes the async csf_emu worker. If the upstream scheduler kthread
	 * popped the pending_kick entry before this loop ran without writing
	 * DOORBELL_BLOCK_n, fall back to ringing the bound queue directly so no
	 * kick is lost in the kthread-vs-ioctl race.
	 */
	struct kbase_device *kbdev = lctx->kbdev;
	bool rang_any = false;
	for (unsigned int prio = 0; prio < KBASE_QUEUE_GROUP_PRIORITY_COUNT; prio++) {
		for (;;) {
			struct kbase_queue *q = NULL;
			spin_lock(&kbdev->csf.pending_gpuq_kick_queues_lock);
			if (!list_empty(&kbdev->csf.pending_gpuq_kick_queues[prio])) {
				q = list_first_entry(&kbdev->csf.pending_gpuq_kick_queues[prio],
						     struct kbase_queue, pending_kick_link);
				list_del_init(&q->pending_kick_link);
			}
			spin_unlock(&kbdev->csf.pending_gpuq_kick_queues_lock);
			if (!q)
				break;

			kbase_csf_ring_cs_user_doorbell(kbdev, q);
			__atomic_add_fetch(&g_lifted_user_doorbell_count, 1ULL, __ATOMIC_SEQ_CST);
			if (atomic_read(&q->pending_kick) > 0)
				atomic_dec(&q->pending_kick);
			rang_any = true;
		}
	}
	atomic_set(&kbdev->csf.pending_gpuq_kicks, false);

	if (!rang_any && kbase_ko_get_user_doorbell_mmio_count() == mmio_before) {
		const struct kbase_ioctl_cs_queue_kick *k =
			(const struct kbase_ioctl_cs_queue_kick *)kick_ioctl;
		struct kbase_context *kctx = lctx_get_kctx(lctx);
		if (kctx) {
			for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
				struct kbase_ko_queue_sidecar *sc = &lctx->queues[i];
				if (!sc->active || sc->buffer_gpu_va != k->buffer_gpu_addr)
					continue;
				struct kbase_queue_group *g = kctx->csf.queue_groups[sc->group_handle];
				struct kbase_queue *q =
					(g && (size_t)sc->csi_index < ARRAY_SIZE(g->bound_queues)) ?
					g->bound_queues[sc->csi_index] : NULL;
				if (q) {
					kbase_csf_ring_cs_user_doorbell(kbdev, q);
					__atomic_add_fetch(&g_lifted_user_doorbell_count, 1ULL, __ATOMIC_SEQ_CST);
				}
				break;
			}
		}
	}

	const char *sync_env = getenv("KBASE_EMU_SYNC_DOORBELL");
	if (sync_env && sync_env[0] == '1' && lctx->drain_cb)
		lctx->drain_cb(lctx->owner_ctx);
	return 0;
}

int kbase_ko_lifted_csf_queue_terminate(void *lctx_opaque, void *term_ioctl)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !term_ioctl)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;

	const struct kbase_ioctl_cs_queue_terminate *qt =
		(const struct kbase_ioctl_cs_queue_terminate *)term_ioctl;
	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (lctx->queues[i].active &&
		    lctx->queues[i].buffer_gpu_va == qt->buffer_gpu_addr) {
			release_queue_sidecar(lctx, &lctx->queues[i]);
			break;
		}
	}
	return kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_CS_QUEUE_TERMINATE, term_ioctl);
}

int kbase_ko_lifted_csf_group_terminate(void *lctx_opaque, void *term_ioctl)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !term_ioctl)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;

	const struct kbase_ioctl_cs_queue_group_term *gt =
		(const struct kbase_ioctl_cs_queue_group_term *)term_ioctl;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx ||
	    !kctx->csf.queue_groups[gt->group_handle])
		return -EINVAL;

	for (uint32_t i = 0; i < KBASE_KO_LIFTED_MAX_QUEUES; i++) {
		if (lctx->queues[i].active && lctx->queues[i].group_handle == gt->group_handle)
			release_queue_sidecar(lctx, &lctx->queues[i]);
	}
	return kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, term_ioctl);
}

int kbase_ko_lifted_csf_event_signal(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;

	/*
	 * Hook gpu_model_glb_request_job_irq() so lifted kbase_csf_event_signal() ->
	 * kbase_csf_ring_doorbell(CSF_KERNEL_DOORBELL_NR) invokes drain_cb().
	 */
	g_active_event_lctx = lctx;
	kbase_ko_shim_set_doorbell_hook(lifted_kernel_doorbell_hook);
	int ret = kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_CS_EVENT_SIGNAL, NULL);
	kbase_ko_shim_set_doorbell_hook(NULL);
	g_active_event_lctx = NULL;
	return ret;
}

void kbase_ko_lifted_signal_cpu_event(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx)
		return;
	kbase_csf_event_signal_cpu_only(kctx);
}

void kbase_ko_lifted_csf_foreach_bound_queue(void *lctx_opaque,
					     kbase_ko_bound_queue_iter_fn fn,
					     void *user)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !fn)
		return;
	static uint32_t rr_cursor = 0;
	const uint32_t start =
		__atomic_fetch_add(&rr_cursor, 1u, __ATOMIC_RELAXED) %
		KBASE_KO_LIFTED_MAX_QUEUES;
	for (uint32_t step = 0; step < KBASE_KO_LIFTED_MAX_QUEUES; step++) {
		const uint32_t i = (start + step) % KBASE_KO_LIFTED_MAX_QUEUES;
		struct kbase_ko_queue_sidecar *sc = &lctx->queues[i];
		if (!sc->active)
			continue;
		fn(user, i, sc->buffer_gpu_va, sc->buffer_size,
		   sc->group_handle, sc->csi_index,
		   sc->user_io_pages, sc->cs_state,
		   &sc->blocked, &sc->pending_extract, sc->doorbell_nr);
	}
}

uint64_t kbase_ko_lifted_get_user_doorbell_count(void)
{
	return __atomic_load_n(&g_lifted_user_doorbell_count, __ATOMIC_SEQ_CST);
}

uint64_t kbase_ko_lifted_get_ioctl_delegated_count(void)
{
	return __atomic_load_n(&g_lifted_ioctl_delegated_count, __ATOMIC_SEQ_CST);
}

int kbase_ko_lifted_poll(void *lctx_opaque)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !lctx->kbdev || !lctx->kbdev->mdev.fops || !lctx->kbdev->mdev.fops->poll)
		return 0;
	if (!lctx_get_kctx(lctx))
		return 0;
	__poll_t mask = lctx->kbdev->mdev.fops->poll(&lctx->filp, NULL);
	return (mask & (EPOLLIN | EPOLLRDNORM)) ? 1 : 0;
}

ssize_t kbase_ko_lifted_read(void *lctx_opaque, void *buf, size_t count)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || !lctx->kbdev || !lctx->kbdev->mdev.fops || !lctx->kbdev->mdev.fops->read)
		return -EBADF;
	if (!lctx_get_kctx(lctx))
		return -EPERM;
	loff_t pos = 0;
	return lctx->kbdev->mdev.fops->read(&lctx->filp, (char *)buf, count, &pos);
}

int kbase_ko_lifted_cpu_queue_dump(void *lctx_opaque, uint64_t buffer, uint64_t size,
				   char *formatted_out, size_t formatted_cap)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx)
		return -EINVAL;
	if (size > (1ULL << 20))
		return -EINVAL;
	if (size > 0 && buffer == 0)
		return -EINVAL;
	if (kbase_ko_lifted_ensure_kctx(lctx) != 0)
		return -EPERM;
	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx)
		return -EINVAL;

	if (kctx->csf.cpu_queue.buffer) {
		kfree(kctx->csf.cpu_queue.buffer);
		kctx->csf.cpu_queue.buffer = NULL;
		kctx->csf.cpu_queue.buffer_size = 0;
	}
	int rc = 0;
	if (size > 0) {
		atomic_set(&kctx->csf.cpu_queue.dump_req_status,
			   BASE_CSF_CPU_QUEUE_DUMP_PENDING);
		init_completion(&kctx->csf.cpu_queue.dump_cmp);
		rc = kbase_csf_cpu_queue_dump_buffer(kctx, buffer, (size_t)size);
		if (rc != 0)
			return rc;
	}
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
			if (kctx->csf.cpu_queue.buffer) {
				kbasep_print(pr, "CPU_QUEUE_DUMP[%zu]: %.*s\n",
					     kctx->csf.cpu_queue.buffer_size,
					     (int)kctx->csf.cpu_queue.buffer_size,
					     kctx->csf.cpu_queue.buffer);
			} else {
				kbasep_print(pr, "CPU_QUEUE_DUMP[0]: <empty>\n");
			}
			kbasep_printer_term(pr);
		}
	}
	return 0;
}

int kbase_ko_lpae_translate(void *lctx_opaque, uint64_t gpu_va, bool is_write,
			    struct kbase_ko_lpae_result *out)
{
	struct kbase_ko_lpae_result res;
	memset(&res, 0, sizeof(res));
	res.status = KBASE_KO_LPAE_TRANSLATION_FAULT;
	res.fault_level = 0;

	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx) {
		if (out) *out = res;
		return -EFAULT;
	}

	/* Sprint 5 S5.1: In relaxed MMU mode, translate via O(1) MRU / O(log N) flat VMA
	 * interval table with zero 4-level LPAE page-table walks. */
	if (kbase_ko_is_relaxed_mmu()) {
		const struct kbase_ko_flat_vma *hit = NULL;
		for (uint32_t m = 0; m < KBASE_KO_FLAT_MRU_SIZE; m++) {
			const struct kbase_ko_flat_vma *mv = &lctx->flat_mru[m];
			if (mv->va_end > mv->va_start && gpu_va >= mv->va_start && gpu_va < mv->va_end) {
				hit = mv;
				break;
			}
		}
		if (!hit && lctx->flat_vma_count > 0U) {
			uint32_t lo = 0, hi = lctx->flat_vma_count;
			while (lo < hi) {
				uint32_t mid = lo + (hi - lo) / 2U;
				if (lctx->flat_vmas[mid].va_end <= gpu_va)
					lo = mid + 1U;
				else
					hi = mid;
			}
			if (lo < lctx->flat_vma_count && gpu_va >= lctx->flat_vmas[lo].va_start) {
				hit = &lctx->flat_vmas[lo];
				lctx->flat_mru[lctx->flat_mru_next++ & (KBASE_KO_FLAT_MRU_SIZE - 1U)] = *hit;
			}
		}
		if (!hit) {
			lctx->stat_flat_mmu_misses++;
			res.status = KBASE_KO_LPAE_TRANSLATION_FAULT;
			res.fault_level = 3;
			if (out) *out = res;
			return -EFAULT;
		}
		lctx->stat_flat_mmu_hits++;
		uint64_t off = gpu_va - hit->va_start;
		res.phys_addr = hit->phys_base + off;
		res.host_ptr = hit->host_base ? ((uint8_t *)hit->host_base + off)
					      : ukshim_phys_to_virt(res.phys_addr);
		res.raw_ate = 0ULL;
		res.fault_level = 3;
		res.writable = hit->writable;
		res.executable = hit->executable;
		if (is_write && !hit->writable) {
			res.status = KBASE_KO_LPAE_PERMISSION_FAULT;
			if (out) *out = res;
			return -EACCES;
		}
		res.status = KBASE_KO_LPAE_OK;
		if (out) *out = res;
		return 0;
	}

	struct kbase_context *kctx = lctx_get_kctx(lctx);
	if (!kctx || !kctx->mmu.pgd) {
		if (out) *out = res;
		return -EFAULT;
	}
	lctx->stat_lpae_walks++;

	uint64_t table_pa = (uint64_t)kctx->mmu.pgd;
	uint64_t entry = 0;
	int level = 0;

	/* Walk AArch64 4-level LPAE page tables (levels 0..3, 9 bits/level, 4 KiB granule). */
	for (level = 0; level < 4; level++) {
		uint64_t *table = (uint64_t *)ukshim_phys_to_virt(table_pa);
		if (!table) {
			res.fault_level = level;
			if (out) *out = res;
			return -EFAULT;
		}
		unsigned int shift = (unsigned int)(39 - level * 9);
		unsigned int idx = (unsigned int)((gpu_va >> shift) & 0x1FFULL);
		entry = table[idx];
		uint64_t desc_type = entry & 3ULL;

		if (level < 3) {
			if (desc_type == 3ULL) {
				/* Valid next-level table descriptor. */
				table_pa = entry & 0x0000FFFFFFFFF000ULL;
				continue;
			}
			if (desc_type == 1ULL) {
				/* Valid block/huge-page leaf ATE at level 0..2. */
				break;
			}
			res.fault_level = level;
			if (out) *out = res;
			return -EFAULT;
		} else {
			if (desc_type != 3ULL) {
				res.fault_level = 3;
				if (out) *out = res;
				return -EFAULT;
			}
			break;
		}
	}

	/* Mask out upper attribute bits (54:63) and lower 12 offset bits. */
	uint64_t leaf_shift = (uint64_t)(39 - level * 9);
	uint64_t page_mask = ~((1ULL << leaf_shift) - 1ULL) & 0x0000FFFFFFFFF000ULL;
	uint64_t pa = (entry & page_mask) | (gpu_va & ((1ULL << leaf_shift) - 1ULL));

	/* AArch64 AP[2:1] in bits [7:6]: 1 (0b01) = RW, 3 (0b11) = RO. */
	uint64_t ap = (entry >> 6) & 3ULL;
	bool writable = (ap == 1ULL || ap == 0ULL);
	bool executable = ((entry & (1ULL << 54)) == 0ULL);

	res.phys_addr = pa;
	res.host_ptr = ukshim_phys_to_virt(pa);
	res.raw_ate = entry;
	res.fault_level = level;
	res.writable = writable;
	res.executable = executable;

	if (is_write && !writable) {
		res.status = KBASE_KO_LPAE_PERMISSION_FAULT;
		if (out) *out = res;
		return -EACCES;
	}

	res.status = KBASE_KO_LPAE_OK;
	if (out) *out = res;
	return 0;
}

void kbase_ko_lifted_get_mmu_stats(void *lctx_opaque, struct kbase_ko_mmu_stats *out)
{
	if (!out)
		return;
	memset(out, 0, sizeof(*out));
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx)
		return;
	out->lpae_walks = lctx->stat_lpae_walks;
	out->flat_mmu_hits = lctx->stat_flat_mmu_hits;
	out->flat_mmu_misses = lctx->stat_flat_mmu_misses;
	out->flat_vma_count = lctx->flat_vma_count;
}

void *kbase_ko_lifted_find_same_va_host(void *lctx_opaque, uint64_t gpu_va, size_t access_bytes)
{
	struct kbase_ko_lifted_ctx *lctx = (struct kbase_ko_lifted_ctx *)lctx_opaque;
	if (!lctx || gpu_va == 0ULL || access_bytes == 0U)
		return NULL;
	uint64_t end = gpu_va + (uint64_t)access_bytes;
	for (uint32_t i = 0; i < lctx->vma_count; i++) {
		struct vm_area_struct *vma = lctx->vmas[i];
		if (!vma || !vma->host_mmap_active)
			continue;
		if (gpu_va >= (uint64_t)vma->vm_start && end <= (uint64_t)vma->vm_end)
			return (void *)(uintptr_t)gpu_va;
	}
	return NULL;
}

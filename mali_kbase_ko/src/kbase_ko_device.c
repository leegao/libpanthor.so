#define _GNU_SOURCE
#include "kbase_ko_host_abi.h"
#include "mali_emu_log.h"
#include "generated/kbase_uapi_ioctls_gen.h"
#include "mali_uapi_recorder.h"

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/eventfd.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
int kbase_sync_fence_stream_create(const char *name, int *const out_fd);
int kbase_sync_fence_validate(int fd);
void kbase_ko_get_cpu_gpu_timeinfo_from_upstream(void *kbdev_opaque,
						 uint64_t *out_cycle_counter,
						 uint64_t *out_timestamp,
						 uint64_t *out_sec,
						 uint32_t *out_nsec);
#include <sys/eventfd.h>

#define LOCAL_PAGE_SIZE  4096ULL

#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <gpu/arm/midgard/csf/mali_base_csf_kernel.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_mem_flags.h>

#define KBASE_MAX_ALLOCS 8192U
#define KBASE_MAX_GROUPS 32U
#define KBASE_MAX_QUEUES 64U
#define KBASE_MAX_KCPU   256U
#define KBASE_MAX_HEAPS  32U
#define KBASE_MAX_EVENTS 64U

#define KBASE_UK_VER_MAJOR 1U
#define KBASE_UK_VER_MINOR 35U

struct kbase_mem_region {
	bool active;
	uint64_t gpu_va;
	uint64_t phys;
	void *host_va;
	size_t va_pages;
	size_t commit_pages;
	uint64_t flags;
	uint64_t cookie_pgoff;
	bool same_va;
	bool cpu_mapped;
	uint32_t sticky_refcount;
	bool is_external_mmap;
	int imported_fd;
};

struct kbase_cs_group {
	bool active;
	uint8_t handle;
	uint32_t uid;
	uint8_t cs_min;
	uint8_t priority;
};

struct kbase_cs_queue {
	bool active;
	bool bound;
	uint64_t buffer_gpu_va;
	uint32_t buffer_size;
	uint8_t priority;
	uint8_t group_handle;
	uint8_t csi_index;
	uint64_t user_io_pgoff;
	void *user_io_pages; /* 3 pages: [0]=doorbell, [1]=input(CS_INSERT), [2]=output(CS_EXTRACT) */
	void *cs_state;
	bool blocked;
	uint64_t pending_extract;
};

struct kbase_tiler_heap {
	bool active;
	uint64_t gpu_heap_va;
	uint64_t first_chunk_va;
	uint32_t chunk_size;
	uint32_t initial_chunks;
	uint32_t max_chunks;
};

struct kbase_kcpu_queue {
	bool active;
	uint8_t id;
};

struct kbase_ko_device {
	struct kbase_ko_host_abi abi;
	pthread_mutex_t lock;
	uint32_t next_ctx_id;
	struct kbase_ko_stats stats;
	void *kbdev;
};

struct kbase_ko_context {
	struct kbase_ko_device *dev;
	pthread_mutex_t lock;
	uint32_t id;
	uint32_t create_flags;
	bool flags_set;
	void *as_handle;
	int event_fd;
	uint64_t next_gpu_va;
	uint64_t next_cookie_pfn;
	uint64_t next_user_io_pfn;
	void *tracking_page;
	void *user_reg_page;
	struct kbase_mem_region allocs[KBASE_MAX_ALLOCS];
	struct kbase_cs_group groups[KBASE_MAX_GROUPS];
	struct kbase_cs_queue queues[KBASE_MAX_QUEUES];
	struct kbase_tiler_heap heaps[KBASE_MAX_HEAPS];
	struct kbase_kcpu_queue kcpu[KBASE_MAX_KCPU];
	uint32_t next_group_uid;
	void *mem_profile_buf;
	size_t mem_profile_len;
	void *regtrack_ctx;
	uint32_t num_fixed_allocs;
	uint32_t num_fixable_allocs;
};

/* Unmodified upstream mali_kbase_gpuprops.c + mali_kbase_disjoint_events.c bridge */
extern void *kbase_ko_kbdev_create(void);
extern void kbase_ko_kbdev_destroy(void *kbdev_opaque);
extern void kbase_ko_mmio_clear_mmu_fault(void *kbdev_opaque, uint32_t as_nr);
extern const void *kbase_ko_kbdev_get_gpuprops_buf(void *kbdev_opaque, size_t *out_size);
extern uint32_t kbase_ko_kbdev_get_disjoint_count(void *kbdev_opaque);
extern void kbase_ko_kbdev_signal_disjoint(void *kbdev_opaque);
extern int kbase_ko_kbdev_verify_mem_pool_group(void *kbdev_opaque, uint32_t *out_small_inited, uint32_t *out_large_inited);
extern int kbase_ko_kbdev_verify_fence_and_csf_sync(void *kbdev_opaque, char *kcpu_dump_out, size_t kcpu_dump_cap, char *gpu_dump_out, size_t gpu_dump_cap);
extern void kbase_ko_kbdev_get_hw_mask_counts(void *kbdev_opaque, uint32_t *out_feature_bits, uint32_t *out_issue_bits);
extern void *kbase_ko_regtrack_create(void *kbdev_opaque);
extern void kbase_ko_regtrack_destroy(void *rt_opaque);
extern int kbase_ko_regtrack_register_region(void *rt_opaque, uint64_t gpu_va, size_t va_pages, void *cookie_ptr);
extern void kbase_ko_regtrack_unregister_region(void *rt_opaque, uint64_t gpu_va);
extern void *kbase_ko_regtrack_find_enclosing(void *rt_opaque, uint64_t gpu_va);
extern int kbase_ko_kcpu_queue_new(void *rt_opaque, void *newq_ioctl);
extern int kbase_ko_kcpu_queue_delete(void *rt_opaque, void *del_ioctl);
extern int kbase_ko_kcpu_queue_validate_enqueue(void *rt_opaque, const void *enq_ioctl);
extern int kbase_ko_cpu_queue_dump(void *rt_opaque, uint64_t buffer, uint64_t size, char *formatted_out, size_t formatted_cap);

struct kbase_ko_device *kbase_ko_device_create(const struct kbase_ko_host_abi *abi)
{
	struct kbase_ko_device *dev = (struct kbase_ko_device *)calloc(1, sizeof(*dev));
	if (!dev)
		return NULL;
	if (abi)
		dev->abi = *abi;
	else
		dev->abi = kbase_ko_host_abi_default();
	pthread_mutex_init(&dev->lock, NULL);
	dev->next_ctx_id = 1;
	dev->kbdev = kbase_ko_kbdev_create();
	if (!dev->kbdev) {
		pthread_mutex_destroy(&dev->lock);
		free(dev);
		return NULL;
	}
	return dev;
}

void kbase_ko_device_destroy(struct kbase_ko_device *dev)
{
	if (!dev)
		return;
	kbase_ko_kbdev_destroy(dev->kbdev);
	pthread_mutex_destroy(&dev->lock);
	free(dev);
}

void kbase_ko_device_get_stats(struct kbase_ko_device *dev, struct kbase_ko_stats *out)
{
	if (!dev || !out)
		return;
	pthread_mutex_lock(&dev->lock);
	*out = dev->stats;
	pthread_mutex_unlock(&dev->lock);
}

struct kbase_ko_context *kbase_ko_open(struct kbase_ko_device *dev)
{
	if (!dev)
		return NULL;
	struct kbase_ko_context *kctx = (struct kbase_ko_context *)calloc(1, sizeof(*kctx));
	if (!kctx)
		return NULL;
	kctx->dev = dev;
	pthread_mutex_init(&kctx->lock, NULL);

	pthread_mutex_lock(&dev->lock);
	kctx->id = dev->next_ctx_id++;
	pthread_mutex_unlock(&dev->lock);

	kctx->as_handle = dev->abi.mmu.create_as(dev->abi.ctx, 48U);
	kctx->event_fd = dev->abi.os.alloc_event_fd ? dev->abi.os.alloc_event_fd(dev->abi.ctx) : -1;
	kctx->next_gpu_va = 0x100000000ULL; /* 4 GiB base for GPU-only / non-SAME_VA allocations */
	kctx->next_cookie_pfn = (BASE_MEM_COOKIE_BASE >> LOCAL_PAGE_SHIFT);
	kctx->next_user_io_pfn = 0x40000ULL; /* 0x40000000 byte base, 64 KiB stride */
	kctx->next_group_uid = 1;
	kctx->regtrack_ctx = kbase_ko_regtrack_create(dev->kbdev);

	uint64_t phys = 0;
	kctx->tracking_page = dev->abi.os.alloc_pages(dev->abi.ctx, 1, &phys);
	kctx->user_reg_page = dev->abi.os.alloc_pages(dev->abi.ctx, 1, &phys);
	return kctx;
}

void kbase_ko_close(struct kbase_ko_context *kctx)
{
	if (!kctx)
		return;
	struct kbase_ko_device *dev = kctx->dev;
	for (uint32_t i = 0; i < KBASE_MAX_QUEUES; i++) {
		if (!kctx->queues[i].active)
			continue;
		if (kctx->queues[i].cs_state && dev->abi.csf.destroy_cs_state)
			dev->abi.csf.destroy_cs_state(dev->abi.ctx, kctx->queues[i].cs_state);
		if (kctx->queues[i].user_io_pages)
			dev->abi.os.free_pages(dev->abi.ctx, kctx->queues[i].user_io_pages, 3);
	}
	for (uint32_t i = 0; i < KBASE_MAX_ALLOCS; i++) {
		if (!kctx->allocs[i].active)
			continue;
		dev->abi.mmu.unmap(dev->abi.ctx, kctx->as_handle,
				   kctx->allocs[i].gpu_va, kctx->allocs[i].va_pages);
		if (kctx->allocs[i].is_external_mmap) {
			munmap(kctx->allocs[i].host_va, kctx->allocs[i].va_pages * LOCAL_PAGE_SIZE);
			if (kctx->allocs[i].imported_fd >= 0)
				close(kctx->allocs[i].imported_fd);
		} else {
			dev->abi.os.free_pages(dev->abi.ctx, kctx->allocs[i].host_va,
					       kctx->allocs[i].va_pages);
		}
	}
	free(kctx->mem_profile_buf);
	if (kctx->tracking_page)
		dev->abi.os.free_pages(dev->abi.ctx, kctx->tracking_page, 1);
	if (kctx->user_reg_page)
		dev->abi.os.free_pages(dev->abi.ctx, kctx->user_reg_page, 1);
	if (kctx->as_handle)
		dev->abi.mmu.destroy_as(dev->abi.ctx, kctx->as_handle);
	if (kctx->event_fd >= 0 && dev->abi.os.close_event_fd)
		dev->abi.os.close_event_fd(dev->abi.ctx, kctx->event_fd);
	pthread_mutex_destroy(&kctx->lock);
	free(kctx);
}

static struct kbase_mem_region *find_alloc_by_va_unlocked(struct kbase_ko_context *kctx,
							  uint64_t gpu_va)
{
	/* Primary O(log N) lookup through unmodified upstream mali_kbase_reg_track.c RB-tree */
	if (kctx->regtrack_ctx && gpu_va != 0) {
		struct kbase_mem_region *rt_r =
			(struct kbase_mem_region *)kbase_ko_regtrack_find_enclosing(kctx->regtrack_ctx, gpu_va);
		if (rt_r && rt_r->active)
			return rt_r;
	}
	for (uint32_t i = 0; i < KBASE_MAX_ALLOCS; i++) {
		if (!kctx->allocs[i].active)
			continue;
		if (kctx->allocs[i].same_va &&
		    (kctx->allocs[i].cookie_pgoff << LOCAL_PAGE_SHIFT) == gpu_va)
			return &kctx->allocs[i];
		uint64_t start = kctx->allocs[i].gpu_va;
		uint64_t end = start + (uint64_t)kctx->allocs[i].va_pages * LOCAL_PAGE_SIZE;
		if (gpu_va >= start && gpu_va < end)
			return &kctx->allocs[i];
	}
	return NULL;
}

static int do_mem_alloc_unlocked(struct kbase_ko_context *kctx,
				 uint64_t va_pages, uint64_t commit_pages,
				 uint64_t flags, uint64_t fixed_va,
				 uint64_t *out_va, uint64_t *out_flags)
{
	if (va_pages == 0 || va_pages > (256ULL * 1024ULL) || commit_pages > va_pages)
		return -EINVAL;
	int slot = -1;
	for (uint32_t i = 0; i < KBASE_MAX_ALLOCS; i++) {
		if (!kctx->allocs[i].active) {
			slot = (int)i;
			break;
		}
	}
	if (slot < 0)
		return -ENOMEM;

	struct kbase_ko_device *dev = kctx->dev;
	uint64_t phys = 0;
	void *host_va = dev->abi.os.alloc_pages(dev->abi.ctx, (size_t)va_pages, &phys);
	if (!host_va)
		return -ENOMEM;

	/* r54p3 mali_kbase_mem.c: BASE_MEM_CSF_EVENT (1<<19) implies BASE_MEM_SAME_VA. */
	if (flags & (1ULL << 19))
		flags |= BASE_MEM_SAME_VA;
	bool same_va = (flags & BASE_MEM_SAME_VA) != 0;
	uint64_t gpu_va;
	uint64_t cookie_pgoff = 0;
	if (fixed_va != 0) {
		gpu_va = fixed_va;
	} else if (same_va) {
		/* For SAME_VA, kbase returns a cookie handle; mmap() returns the real VA. */
		cookie_pgoff = kctx->next_cookie_pfn++;
		gpu_va = (uint64_t)(uintptr_t)host_va;
	} else {
		gpu_va = kctx->next_gpu_va;
		kctx->next_gpu_va += (va_pages + 1ULL) * LOCAL_PAGE_SIZE;
	}

	int rc = dev->abi.mmu.map(dev->abi.ctx, kctx->as_handle,
				  gpu_va, phys, host_va, (size_t)va_pages, flags);
	if (rc < 0) {
		dev->abi.os.free_pages(dev->abi.ctx, host_va, (size_t)va_pages);
		return rc;
	}

	struct kbase_mem_region *r = &kctx->allocs[slot];
	r->active = true;
	r->gpu_va = gpu_va;
	r->phys = phys;
	r->host_va = host_va;
	r->va_pages = (size_t)va_pages;
	r->commit_pages = (size_t)(commit_pages ? commit_pages : va_pages);
	r->flags = flags;
	r->cookie_pgoff = cookie_pgoff;
	r->same_va = same_va;
	r->cpu_mapped = false;
	r->sticky_refcount = 0;
	r->is_external_mmap = false;
	r->imported_fd = -1;

	if (kctx->regtrack_ctx)
		(void)kbase_ko_regtrack_register_region(kctx->regtrack_ctx, r->gpu_va, r->va_pages, r);
	if (r->flags & BASE_MEM_FIXED)
		kctx->num_fixed_allocs++;
	if (r->flags & BASE_MEM_FIXABLE)
		kctx->num_fixable_allocs++;

	pthread_mutex_lock(&dev->lock);
	dev->stats.mem_allocs++;
	pthread_mutex_unlock(&dev->lock);

	if (out_va)
		*out_va = same_va ? (cookie_pgoff << LOCAL_PAGE_SHIFT) : gpu_va;
	if (out_flags)
		*out_flags = flags;
	return 0;
}

static void drain_runnable_cs_queues_unlocked(struct kbase_ko_context *kctx)
{
	struct kbase_ko_device *dev = kctx->dev;
	for (int pass = 0; pass < 16; pass++) {
		bool progress = false;
		for (uint32_t i = 0; i < KBASE_MAX_QUEUES; i++) {
			struct kbase_cs_queue *q = &kctx->queues[i];
			if (!q->active || !q->bound || !q->user_io_pages || !q->cs_state)
				continue;

			/* ARM r54p3 CSF user I/O page layout places CSI N's {CS_INSERT, CS_EXTRACT_INIT}
			 * at +0x1000 + N*16 and {CS_EXTRACT, CS_ACTIVE} at +0x2000 + N*16 (while direct
			 * unit tests may write to +0x1000). Support both seamlessly. */
			size_t csi_slot_off = (size_t)q->csi_index * 16U;
			volatile uint64_t *p_insert =
				(volatile uint64_t *)((uint8_t *)q->user_io_pages + LOCAL_PAGE_SIZE + csi_slot_off);
			volatile uint64_t *p_extract =
				(volatile uint64_t *)((uint8_t *)q->user_io_pages + 2ULL * LOCAL_PAGE_SIZE + csi_slot_off);
			if (csi_slot_off != 0 && *p_insert == 0 &&
			    *(volatile uint64_t *)((uint8_t *)q->user_io_pages + LOCAL_PAGE_SIZE) != 0) {
				p_insert = (volatile uint64_t *)((uint8_t *)q->user_io_pages + LOCAL_PAGE_SIZE);
				p_extract = (volatile uint64_t *)((uint8_t *)q->user_io_pages + 2ULL * LOCAL_PAGE_SIZE);
			}
			uint64_t ins = *p_insert;
			uint64_t ext = *p_extract;
			if (!q->blocked && ins <= ext)
				continue;

			struct kbase_ko_csf_queue_desc desc = {
				.buffer_gpu_va = q->buffer_gpu_va,
				.buffer_size = q->buffer_size,
				.insert_offset = ins,
				.extract_offset = ext,
				.group_handle = q->group_handle,
				.csi_index = q->csi_index,
				.exec_ops = &dev->abi.exec,
			};
			MaliCsfExecStats delta;
			memset(&delta, 0, sizeof(delta));
			bool still_blocked = false;
			uint64_t cur = q->blocked ? q->pending_extract : ext;

			if (q->blocked && dev->abi.csf.resume_queue) {
				dev->abi.csf.resume_queue(dev->abi.ctx, kctx->as_handle,
							  q->cs_state, &desc, &cur,
							  &still_blocked, &delta);
				if (!still_blocked)
					*p_extract = cur;
			}
			if (!still_blocked && cur < ins && dev->abi.csf.exec_queue) {
				dev->abi.csf.exec_queue(dev->abi.ctx, kctx->as_handle,
							q->cs_state, &desc, &cur,
							&still_blocked, &delta);
				if (!still_blocked)
					*p_extract = cur;
			}

			q->blocked = still_blocked;
			q->pending_extract = cur;
			mali_emu_log_printf(MALI_EMU_LOG_VERBOSE, MALI_EMU_CAT_CSF,
				"csf_drain q=%u ins=%llu ext=%llu->%llu syncs=%llu faults=%llu blocked=%d",
				i, (unsigned long long)ins, (unsigned long long)ext, (unsigned long long)cur,
				(unsigned long long)delta.sync_ops, (unsigned long long)delta.fault_ops, (int)still_blocked);
			if (!still_blocked || delta.sync_ops > 0) {
				progress = true;
				pthread_mutex_lock(&dev->lock);
				dev->stats.csf_sync_ops += delta.sync_ops;
				dev->stats.csf_compute_ops +=
					delta.run_compute_ops + delta.run_compute_indirect_ops;
				dev->stats.csf_tiler_ops +=
					delta.run_tiler_idvs_ops;
				dev->stats.csf_fragment_ops +=
					delta.run_fragment_ops + delta.run_fullscreen_ops;
				pthread_mutex_unlock(&dev->lock);
			}
		}
		if (progress && kctx->event_fd >= 0 && dev->abi.os.signal_event_fd)
			dev->abi.os.signal_event_fd(dev->abi.ctx, kctx->event_fd);
		if (!progress)
			break;
	}
}

static int handle_kcpu_enqueue_unlocked(struct kbase_ko_context *kctx,
					const struct kbase_ioctl_kcpu_queue_enqueue *enq)
{
	if (!enq || enq->id >= KBASE_MAX_KCPU || !kctx->kcpu[enq->id].active)
		return -EINVAL;
	if (!enq->addr || enq->nr_commands == 0)
		return 0;
	struct kbase_ko_device *dev = kctx->dev;
	const struct base_kcpu_command *cmds =
		(const struct base_kcpu_command *)(uintptr_t)enq->addr;

	pthread_mutex_lock(&dev->lock);
	dev->stats.kcpu_enqueues++;
	pthread_mutex_unlock(&dev->lock);

	for (uint32_t i = 0; i < enq->nr_commands; i++) {
		const struct base_kcpu_command *c = &cmds[i];
		switch (c->type) {
		case BASE_KCPU_COMMAND_TYPE_CQS_SET: {
			const struct base_cqs_set *objs =
				(const struct base_cqs_set *)(uintptr_t)c->info.cqs_set.objs;
			for (uint32_t j = 0; j < c->info.cqs_set.nr_objs; j++) {
				void *hp = dev->abi.mmu.va_to_host(dev->abi.ctx, kctx->as_handle,
								   objs[j].addr, 4U);
				if (hp) {
					uint32_t before = __atomic_fetch_add((uint32_t *)hp, 1U, __ATOMIC_RELEASE);
					if (mali_emu_watch_va_match(objs[j].addr)) {
						mali_emu_watch_va_log(MALI_EMU_CAT_KCPU, "KCPU_CQS_SET",
							objs[j].addr, "before=%u after=%u kcpu_id=%u",
							before, before + 1U, enq->id);
					}
				}
			}
			pthread_mutex_lock(&dev->lock);
			dev->stats.kcpu_cqs_ops += c->info.cqs_set.nr_objs;
			pthread_mutex_unlock(&dev->lock);
			drain_runnable_cs_queues_unlocked(kctx);
			break;
		}
		case BASE_KCPU_COMMAND_TYPE_CQS_SET_OPERATION: {
			const struct base_kcpu_command_cqs_set_operation_info *info = &c->info.cqs_set_operation;
			const struct base_cqs_set_operation_info *objs =
				(const struct base_cqs_set_operation_info *)(uintptr_t)info->objs;
			for (uint32_t j = 0; j < info->nr_objs; j++) {
				bool is64 = (objs[j].data_type == BASEP_CQS_DATA_TYPE_U64);
				bool is_add = (objs[j].operation == BASEP_CQS_SET_OPERATION_ADD);
				void *hp = dev->abi.mmu.va_to_host(dev->abi.ctx, kctx->as_handle,
								   objs[j].addr, is64 ? 8U : 4U);
				if (!hp)
					continue;
				uint64_t before = 0, after = 0;
				if (is64) {
					before = is_add
						? __atomic_fetch_add((uint64_t *)hp, objs[j].val, __ATOMIC_RELEASE)
						: __atomic_exchange_n((uint64_t *)hp, objs[j].val, __ATOMIC_RELEASE);
					after = is_add ? (before + objs[j].val) : objs[j].val;
				} else {
					uint32_t v32 = (uint32_t)objs[j].val;
					uint32_t b32 = is_add
						? __atomic_fetch_add((uint32_t *)hp, v32, __ATOMIC_RELEASE)
						: __atomic_exchange_n((uint32_t *)hp, v32, __ATOMIC_RELEASE);
					before = b32;
					after = is_add ? (uint64_t)(b32 + v32) : (uint64_t)v32;
				}
				if (mali_emu_watch_va_match(objs[j].addr)) {
					const char *opname = is64
						? (is_add ? "KCPU_CQS_ADD64" : "KCPU_CQS_SET64")
						: (is_add ? "KCPU_CQS_ADD32" : "KCPU_CQS_SET32");
					mali_emu_watch_va_log(MALI_EMU_CAT_KCPU, opname, objs[j].addr,
						"before=%llu val=%llu after=%llu kcpu_id=%u",
						(unsigned long long)before, (unsigned long long)objs[j].val,
						(unsigned long long)after, enq->id);
				}
			}
			pthread_mutex_lock(&dev->lock);
			dev->stats.kcpu_cqs_ops += info->nr_objs;
			pthread_mutex_unlock(&dev->lock);
			drain_runnable_cs_queues_unlocked(kctx);
			break;
		}
		case BASE_KCPU_COMMAND_TYPE_CQS_WAIT: {
			const struct base_cqs_wait_info *objs =
				(const struct base_cqs_wait_info *)(uintptr_t)c->info.cqs_wait.objs;
			drain_runnable_cs_queues_unlocked(kctx);
			for (uint32_t j = 0; objs && j < c->info.cqs_wait.nr_objs; j++) {
				void *hp = dev->abi.mmu.va_to_host(dev->abi.ctx, kctx->as_handle,
								   objs[j].addr, 4U);
				if (!hp) continue;
				uint32_t cur = 0;
				bool ok = false;
				int tries = 0;
				for (; tries < 32; tries++) {
					cur = __atomic_load_n((const uint32_t *)hp, __ATOMIC_ACQUIRE);
					if (cur >= objs[j].val) {
						ok = true;
						break;
					}
					drain_runnable_cs_queues_unlocked(kctx);
				}
				if (mali_emu_watch_va_match(objs[j].addr)) {
					mali_emu_watch_va_log(MALI_EMU_CAT_KCPU, "KCPU_CQS_WAIT",
						objs[j].addr, "cur=%u ref=%u result=%s tries=%d kcpu_id=%u",
						cur, objs[j].val, ok ? "SATISFIED" : "TIMEOUT", tries, enq->id);
				}
			}
			break;
		}
		case BASE_KCPU_COMMAND_TYPE_CQS_WAIT_OPERATION: {
			const struct base_kcpu_command_cqs_wait_operation_info *info = &c->info.cqs_wait_operation;
			const struct base_cqs_wait_operation_info *objs =
				(const struct base_cqs_wait_operation_info *)(uintptr_t)info->objs;
			drain_runnable_cs_queues_unlocked(kctx);
			for (uint32_t j = 0; objs && j < info->nr_objs; j++) {
				bool is64 = (objs[j].data_type == BASEP_CQS_DATA_TYPE_U64);
				bool is_gt = (objs[j].operation == BASEP_CQS_WAIT_OPERATION_GT);
				void *hp = dev->abi.mmu.va_to_host(dev->abi.ctx, kctx->as_handle,
								   objs[j].addr, is64 ? 8U : 4U);
				if (!hp) continue;
				uint64_t cur = 0;
				bool ok = false;
				int tries = 0;
				for (; tries < 32; tries++) {
					cur = is64
						? __atomic_load_n((const uint64_t *)hp, __ATOMIC_ACQUIRE)
						: (uint64_t)__atomic_load_n((const uint32_t *)hp, __ATOMIC_ACQUIRE);
					ok = is_gt ? (cur > objs[j].val) : (cur <= objs[j].val);
					if (ok)
						break;
					drain_runnable_cs_queues_unlocked(kctx);
				}
				if (mali_emu_watch_va_match(objs[j].addr)) {
					const char *opname = is64
						? (is_gt ? "KCPU_CQS_WAIT_GT64" : "KCPU_CQS_WAIT_LE64")
						: (is_gt ? "KCPU_CQS_WAIT_GT32" : "KCPU_CQS_WAIT_LE32");
					mali_emu_watch_va_log(MALI_EMU_CAT_KCPU, opname, objs[j].addr,
						"cur=%llu ref=%llu result=%s tries=%d kcpu_id=%u",
						(unsigned long long)cur, (unsigned long long)objs[j].val,
						ok ? "SATISFIED" : "TIMEOUT", tries, enq->id);
				}
			}
			break;
		}
		case BASE_KCPU_COMMAND_TYPE_FENCE_SIGNAL: {
			const struct base_fence *f =
				(const struct base_fence *)(uintptr_t)c->info.fence.fence;
			drain_runnable_cs_queues_unlocked(kctx);
			if (f && f->basep.fd >= 0) {
				uint64_t one = 1ULL;
				(void)write(f->basep.fd, &one, sizeof(one));
			}
			break;
		}
		case BASE_KCPU_COMMAND_TYPE_FENCE_WAIT: {
			const struct base_fence *f =
				(const struct base_fence *)(uintptr_t)c->info.fence.fence;
			drain_runnable_cs_queues_unlocked(kctx);
			if (f && f->basep.fd >= 0) {
				struct pollfd pfd = { .fd = f->basep.fd, .events = POLLIN, .revents = 0 };
				(void)poll(&pfd, 1, 50);
			}
			break;
		}
		case BASE_KCPU_COMMAND_TYPE_MAP_IMPORT:
		case BASE_KCPU_COMMAND_TYPE_UNMAP_IMPORT:
		case BASE_KCPU_COMMAND_TYPE_UNMAP_IMPORT_FORCE: {
			uint64_t handle = c->info.import.handle;
			if (handle == 0)
				return -EINVAL;
			break;
		}
		case BASE_KCPU_COMMAND_TYPE_JIT_ALLOC:
		case BASE_KCPU_COMMAND_TYPE_JIT_FREE:
			drain_runnable_cs_queues_unlocked(kctx);
			break;
		case BASE_KCPU_COMMAND_TYPE_GROUP_SUSPEND:
			drain_runnable_cs_queues_unlocked(kctx);
			break;
		case BASE_KCPU_COMMAND_TYPE_ERROR_BARRIER:
			drain_runnable_cs_queues_unlocked(kctx);
			break;
		default:
			return -EINVAL;
		}
	}
	if (kctx->event_fd >= 0 && dev->abi.os.signal_event_fd)
		dev->abi.os.signal_event_fd(dev->abi.ctx, kctx->event_fd);
	return 0;
}


static enum mali_emu_log_cat classify_kbase_ioctl_cat(unsigned int nr)
{
	switch (nr) {
	case KBASE_IOCTL_NR_MEM_ALLOC:
	case KBASE_IOCTL_NR_MEM_QUERY:
	case KBASE_IOCTL_NR_MEM_FREE:
	case KBASE_IOCTL_NR_MEM_JIT_INIT:
	case KBASE_IOCTL_NR_MEM_SYNC:
	case KBASE_IOCTL_NR_MEM_FIND_CPU_OFFSET:
	case KBASE_IOCTL_NR_MEM_COMMIT:
	case KBASE_IOCTL_NR_MEM_ALIAS:
	case KBASE_IOCTL_NR_MEM_IMPORT:
	case KBASE_IOCTL_NR_MEM_FLAGS_CHANGE:
	case KBASE_IOCTL_NR_MEM_PROFILE_ADD:
	case KBASE_IOCTL_NR_STICKY_RESOURCE_MAP:
	case KBASE_IOCTL_NR_STICKY_RESOURCE_UNMAP:
	case KBASE_IOCTL_NR_MEM_FIND_GPU_START_AND_OFFSET:
	case KBASE_IOCTL_NR_MEM_EXEC_INIT:
	case KBASE_IOCTL_NR_MEM_ALLOC_EX:
	case KBASE_IOCTL_NR_CS_TILER_HEAP_SIZE:
		return MALI_EMU_CAT_BO;
	case KBASE_IOCTL_NR_CS_QUEUE_REGISTER:
	case KBASE_IOCTL_NR_CS_QUEUE_KICK:
	case KBASE_IOCTL_NR_CS_QUEUE_BIND:
	case KBASE_IOCTL_NR_CS_QUEUE_REGISTER_EX:
	case KBASE_IOCTL_NR_CS_QUEUE_TERMINATE:
	case KBASE_IOCTL_NR_CS_QUEUE_GROUP_CREATE_1_6:
	case KBASE_IOCTL_NR_CS_QUEUE_GROUP_TERMINATE:
	case KBASE_IOCTL_NR_CS_EVENT_SIGNAL:
	case KBASE_IOCTL_NR_CS_TILER_HEAP_INIT:
	case KBASE_IOCTL_NR_CS_TILER_HEAP_TERM:
	case KBASE_IOCTL_NR_CS_GET_GLB_IFACE:
	case KBASE_IOCTL_NR_CS_QUEUE_GROUP_CREATE_1_18:
	case KBASE_IOCTL_NR_QUEUE_GROUP_CLEAR_FAULTS:
	case KBASE_IOCTL_NR_CS_QUEUE_GROUP_CREATE:
		return MALI_EMU_CAT_CSF;
	case KBASE_IOCTL_NR_KCPU_QUEUE_CREATE:
	case KBASE_IOCTL_NR_KCPU_QUEUE_DELETE:
	case KBASE_IOCTL_NR_KCPU_QUEUE_ENQUEUE:
		return MALI_EMU_CAT_KCPU;
	case KBASE_IOCTL_NR_FENCE_VALIDATE:
		return MALI_EMU_CAT_SYNCOBJ;
	default:
		return MALI_EMU_CAT_KBASE;
	}
}

static void format_kbase_ioctl_params(unsigned int nr, const void *arg, char *buf, size_t cap)
{
	buf[0] = '\0';
	if (!arg)
		return;
	switch (nr) {
	case KBASE_IOCTL_NR_SET_FLAGS: {
		const struct kbase_ioctl_set_flags *sf = (const struct kbase_ioctl_set_flags *)arg;
		snprintf(buf, cap, "create_flags=0x%x", sf->create_flags);
		break;
	}
	case KBASE_IOCTL_NR_GET_GPUPROPS: {
		const struct kbase_ioctl_get_gpuprops *gp = (const struct kbase_ioctl_get_gpuprops *)arg;
		snprintf(buf, cap, "size=%u buf=0x%llx", gp->size, (unsigned long long)gp->buffer);
		break;
	}
	case KBASE_IOCTL_NR_MEM_ALLOC: {
		const union kbase_ioctl_mem_alloc *ma = (const union kbase_ioctl_mem_alloc *)arg;
		snprintf(buf, cap, "va_pages=%llu commit=%llu flags=0x%llx",
			 (unsigned long long)ma->in.va_pages, (unsigned long long)ma->in.commit_pages,
			 (unsigned long long)ma->in.flags);
		break;
	}
	case KBASE_IOCTL_NR_MEM_FREE: {
		const struct kbase_ioctl_mem_free *mf = (const struct kbase_ioctl_mem_free *)arg;
		snprintf(buf, cap, "gpu_addr=0x%llx", (unsigned long long)mf->gpu_addr);
		break;
	}
	case KBASE_IOCTL_NR_CS_QUEUE_REGISTER: case KBASE_IOCTL_NR_CS_QUEUE_REGISTER_EX: {
		const struct kbase_ioctl_cs_queue_register *qr = (const struct kbase_ioctl_cs_queue_register *)arg;
		snprintf(buf, cap, "buf_va=0x%llx size=%u prio=%u", (unsigned long long)qr->buffer_gpu_addr, qr->buffer_size, qr->priority);
		break;
	}
	case KBASE_IOCTL_NR_CS_QUEUE_KICK: {
		const struct kbase_ioctl_cs_queue_kick *qk = (const struct kbase_ioctl_cs_queue_kick *)arg;
		snprintf(buf, cap, "buf_va=0x%llx", (unsigned long long)qk->buffer_gpu_addr);
		break;
	}
	case KBASE_IOCTL_NR_CS_QUEUE_BIND: {
		const union kbase_ioctl_cs_queue_bind *qb = (const union kbase_ioctl_cs_queue_bind *)arg;
		snprintf(buf, cap, "buf_va=0x%llx group=%u csi=%u", (unsigned long long)qb->in.buffer_gpu_addr, qb->in.group_handle, qb->in.csi_index);
		break;
	}
	case KBASE_IOCTL_NR_KCPU_QUEUE_ENQUEUE: {
		const struct kbase_ioctl_kcpu_queue_enqueue *ke = (const struct kbase_ioctl_kcpu_queue_enqueue *)arg;
		snprintf(buf, cap, "id=%u nr_cmds=%u addr=0x%llx", ke->id, ke->nr_commands, (unsigned long long)ke->addr);
		break;
	}
	default:
		break;
	}
}

static int kbase_ko_ioctl_impl(struct kbase_ko_context *kctx, unsigned long req, void *arg);

int kbase_ko_ioctl(struct kbase_ko_context *kctx, unsigned long req, void *arg)
{
	unsigned int nr = _IOC_NR(req);
	enum mali_emu_log_cat cat = classify_kbase_ioctl_cat(nr);
	const char *iname = mali_emu_kbase_ioctl_name(nr);
	char pbuf[256];
	pbuf[0] = '\0';
	if (mali_emu_log_get_level() >= MALI_EMU_LOG_DEBUG)
		format_kbase_ioctl_params(nr, arg, pbuf, sizeof(pbuf));
	int ctx_id = kctx ? (int)kctx->id : -1;
	mali_emu_log_ioctl_enter(cat, ctx_id, nr, iname, "%s", pbuf);
	int ret = kbase_ko_ioctl_impl(kctx, req, arg);
	mali_emu_log_ioctl_exit(cat, ctx_id, nr, iname, ret, ret < 0 ? -ret : 0, NULL);
	mali_uapi_recorder_record_ioctl(MALI_UAPI_BACKEND_KBASE, ctx_id, req, arg, ret, ret < 0 ? -ret : 0);
	return ret;
}

static int kbase_ko_ioctl_impl(struct kbase_ko_context *kctx, unsigned long req, void *arg)
{
	if (!kctx || !kctx->dev)
		return -EBADF;
	struct kbase_ko_device *dev = kctx->dev;
	unsigned int type = _IOC_TYPE(req);
	unsigned int nr = _IOC_NR(req);
	if (type != KBASE_IOCTL_TYPE)
		return -ENOTTY;

	pthread_mutex_lock(&dev->lock);
	dev->stats.ioctl_calls++;
	pthread_mutex_unlock(&dev->lock);

	pthread_mutex_lock(&kctx->lock);
	int ret = 0;

	switch (nr) {
	case _IOC_NR(KBASE_IOCTL_VERSION_CHECK_RESERVED): {
		struct kbase_ioctl_version_check *vc = (struct kbase_ioctl_version_check *)arg;
		if (!vc) { ret = -EINVAL; break; }
		/* CSF kbase returns 0.0 on reserved nr=0 so DDK probes CSF nr=52. */
		vc->major = 0;
		vc->minor = 0;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_VERSION_CHECK): {
		struct kbase_ioctl_version_check *vc = (struct kbase_ioctl_version_check *)arg;
		if (!vc) { ret = -EINVAL; break; }
		if (vc->major == KBASE_UK_VER_MAJOR) {
			if (vc->minor > KBASE_UK_VER_MINOR)
				vc->minor = KBASE_UK_VER_MINOR;
		} else {
			vc->major = KBASE_UK_VER_MAJOR;
			vc->minor = KBASE_UK_VER_MINOR;
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_SET_FLAGS): {
		struct kbase_ioctl_set_flags *sf = (struct kbase_ioctl_set_flags *)arg;
		if (!sf || kctx->flags_set) { ret = -EINVAL; break; }
		if (sf->create_flags != (sf->create_flags & BASEP_CONTEXT_CREATE_KERNEL_FLAGS)) {
			ret = -EINVAL;
			break;
		}
		kctx->create_flags = sf->create_flags;
		kctx->flags_set = true;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_GET_GPUPROPS): {
		struct kbase_ioctl_get_gpuprops *gp = (struct kbase_ioctl_get_gpuprops *)arg;
		if (!gp || gp->flags != 0) { ret = -EINVAL; break; }
		size_t prop_sz = 0;
		const void *prop_buf = kbase_ko_kbdev_get_gpuprops_buf(dev->kbdev, &prop_sz);
		if (!prop_buf || prop_sz == 0) { ret = -ENODEV; break; }
		if (gp->size == 0) {
			ret = (int)prop_sz;
		} else if (gp->size < prop_sz) {
			ret = -EINVAL;
		} else if (!gp->buffer) {
			ret = -EFAULT;
		} else {
			memcpy((void *)(uintptr_t)gp->buffer, prop_buf, prop_sz);
			ret = (int)prop_sz;
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_GET_CONTEXT_ID): {
		struct kbase_ioctl_get_context_id *cid = (struct kbase_ioctl_get_context_id *)arg;
		if (!cid) { ret = -EINVAL; break; }
		cid->id = kctx->id;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_GET_CPU_GPU_TIMEINFO): {
		union kbase_ioctl_get_cpu_gpu_timeinfo *ti =
			(union kbase_ioctl_get_cpu_gpu_timeinfo *)arg;
		if (!ti) { ret = -EINVAL; break; }
		const uint32_t valid_flags = BASE_TIMEINFO_TIMESTAMP_FLAG |
					     BASE_TIMEINFO_CYCLE_COUNTER_FLAG |
					     BASE_TIMEINFO_MONOTONIC_FLAG;
		uint32_t req = ti->in.request_flags;
		if ((req & ~valid_flags) != 0) {
			ret = -EINVAL;
			break;
		}
		uint64_t cc = 0, ts_gpu = 0, sec = 0;
		uint32_t nsec = 0;
		kbase_ko_get_cpu_gpu_timeinfo_from_upstream(dev->kbdev, &cc, &ts_gpu, &sec, &nsec);
		memset(&ti->out, 0, sizeof(ti->out));
		if (req == 0 || (req & BASE_TIMEINFO_MONOTONIC_FLAG)) {
			ti->out.sec = sec;
			ti->out.nsec = nsec;
		}
		if (req == 0 || (req & BASE_TIMEINFO_TIMESTAMP_FLAG))
			ti->out.timestamp = ts_gpu;
		if (req == 0 || (req & BASE_TIMEINFO_CYCLE_COUNTER_FLAG))
			ti->out.cycle_counter = cc;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_ALLOC): {
		union kbase_ioctl_mem_alloc *ma = (union kbase_ioctl_mem_alloc *)arg;
		if (!ma) { ret = -EINVAL; break; }
		uint64_t out_va = 0, out_flags = 0;
		ret = do_mem_alloc_unlocked(kctx, ma->in.va_pages, ma->in.commit_pages,
					    ma->in.flags, 0, &out_va, &out_flags);
		if (ret == 0) {
			ma->out.gpu_va = out_va;
			ma->out.flags = out_flags;
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_ALLOC_EX): {
		union kbase_ioctl_mem_alloc_ex *ma = (union kbase_ioctl_mem_alloc_ex *)arg;
		if (!ma) { ret = -EINVAL; break; }
		/* Match r54p3 kbase_api_mem_alloc_ex() validation:
		 * 1) extra[0..2] reserved extension slots must be zero.
		 * 2) BASE_MEM_FIXED and BASE_MEM_FIXABLE are mutually exclusive per context.
		 * 3) fixed_address must be non-zero & page-aligned iff BASE_MEM_FIXED is set.
		 * 4) BASE_MEM_CSF_EVENT cannot be combined with FIXED/FIXABLE/PROT_GPU_EX.
		 */
		if (ma->in.extra[0] != 0 || ma->in.extra[1] != 0 || ma->in.extra[2] != 0) {
			ret = -EINVAL;
			break;
		}
		if ((ma->in.flags & BASE_MEM_FIXED) && (ma->in.flags & BASE_MEM_FIXABLE)) {
			ret = -EINVAL;
			break;
		}
		if ((ma->in.flags & BASE_MEM_FIXED) && kctx->num_fixable_allocs > 0) {
			ret = -EINVAL;
			break;
		}
		if ((ma->in.flags & BASE_MEM_FIXABLE) && kctx->num_fixed_allocs > 0) {
			ret = -EINVAL;
			break;
		}
		if (ma->in.flags & BASE_MEM_FIXED) {
			if (ma->in.fixed_address == 0 ||
			    (ma->in.fixed_address & (LOCAL_PAGE_SIZE - 1ULL)) != 0) {
				ret = -EINVAL;
				break;
			}
		} else if (ma->in.fixed_address != 0) {
			ret = -EINVAL;
			break;
		}
		if ((ma->in.flags & BASE_MEM_CSF_EVENT) &&
		    (ma->in.flags & (BASE_MEM_FIXED | BASE_MEM_FIXABLE | BASE_MEM_PROT_GPU_EX))) {
			ret = -ENOMEM;
			break;
		}
		uint64_t out_va = 0, out_flags = 0;
		ret = do_mem_alloc_unlocked(kctx, ma->in.va_pages, ma->in.commit_pages,
					    ma->in.flags, ma->in.fixed_address,
					    &out_va, &out_flags);
		mali_emu_log_printf(MALI_EMU_LOG_DEBUG, MALI_EMU_CAT_BO,
			"MEM_ALLOC_EX va_pages=%llu commit=%llu flags=0x%llx fixed=0x%llx -> out_va=0x%llx ret=%d",
			(unsigned long long)ma->in.va_pages, (unsigned long long)ma->in.commit_pages,
			(unsigned long long)ma->in.flags, (unsigned long long)ma->in.fixed_address,
			(unsigned long long)out_va, ret);
		if (ret == 0) {
			ma->out.gpu_va = out_va;
			ma->out.flags = out_flags;
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_FREE): {
		struct kbase_ioctl_mem_free *mf = (struct kbase_ioctl_mem_free *)arg;
		if (!mf) { ret = -EINVAL; break; }
		struct kbase_mem_region *r = find_alloc_by_va_unlocked(kctx, mf->gpu_addr);
		if (!r) { ret = -EINVAL; break; }
		dev->abi.mmu.unmap(dev->abi.ctx, kctx->as_handle, r->gpu_va, r->va_pages);
		if (r->is_external_mmap) {
			munmap(r->host_va, r->va_pages * LOCAL_PAGE_SIZE);
			if (r->imported_fd >= 0) {
				close(r->imported_fd);
				r->imported_fd = -1;
			}
			r->is_external_mmap = false;
		} else {
			dev->abi.os.free_pages(dev->abi.ctx, r->host_va, r->va_pages);
		}
		if (kctx->regtrack_ctx)
			kbase_ko_regtrack_unregister_region(kctx->regtrack_ctx, r->gpu_va);
		if ((r->flags & BASE_MEM_FIXED) && kctx->num_fixed_allocs > 0)
			kctx->num_fixed_allocs--;
		if ((r->flags & BASE_MEM_FIXABLE) && kctx->num_fixable_allocs > 0)
			kctx->num_fixable_allocs--;
		r->sticky_refcount = 0;
		r->active = false;
		pthread_mutex_lock(&dev->lock);
		dev->stats.mem_frees++;
		pthread_mutex_unlock(&dev->lock);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_QUERY): {
		union kbase_ioctl_mem_query *mq = (union kbase_ioctl_mem_query *)arg;
		if (!mq) { ret = -EINVAL; break; }
		struct kbase_mem_region *r = find_alloc_by_va_unlocked(kctx, mq->in.gpu_addr);
		if (!r) { ret = -EINVAL; break; }
		if (mq->in.query == KBASE_MEM_QUERY_COMMIT_SIZE)
			mq->out.value = r->commit_pages;
		else if (mq->in.query == KBASE_MEM_QUERY_VA_SIZE)
			mq->out.value = r->va_pages;
		else if (mq->in.query == KBASE_MEM_QUERY_FLAGS)
			mq->out.value = r->flags;
		else
			ret = -EINVAL;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_COMMIT): {
		struct kbase_ioctl_mem_commit *mc = (struct kbase_ioctl_mem_commit *)arg;
		if (!mc) { ret = -EINVAL; break; }
		struct kbase_mem_region *r = find_alloc_by_va_unlocked(kctx, mc->gpu_addr);
		if (!r || mc->pages > r->va_pages) { ret = -EINVAL; break; }
		r->commit_pages = (size_t)mc->pages;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_FLAGS_CHANGE): {
		struct kbase_ioctl_mem_flags_change *fc = (struct kbase_ioctl_mem_flags_change *)arg;
		if (!fc || !fc->gpu_va || (fc->gpu_va & (LOCAL_PAGE_SIZE - 1ULL)) != 0 || fc->mask == 0) {
			ret = -EINVAL;
			break;
		}
		const uint64_t immutable = BASE_MEM_SAME_VA | BASE_MEM_COHERENT_SYSTEM_REQUIRED;
		if ((fc->mask & immutable) != 0) { ret = -EINVAL; break; }
		struct kbase_mem_region *r = find_alloc_by_va_unlocked(kctx, fc->gpu_va);
		if (!r) { ret = -EINVAL; break; }
		r->flags = (r->flags & ~fc->mask) | (fc->flags & fc->mask);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_SYNC): {
		const struct kbase_ioctl_mem_sync *ms = (const struct kbase_ioctl_mem_sync *)arg;
		if (!ms || !find_alloc_by_va_unlocked(kctx, ms->gpu_va)) { ret = -EINVAL; break; }
		break;
	}
	case KBASE_IOCTL_NR_MEM_JIT_INIT: {
		if (!arg) { ret = -EINVAL; break; }
		break;
	}
	case KBASE_IOCTL_NR_STREAM_CREATE: {
		const struct kbase_ioctl_stream_create *sc =
			(const struct kbase_ioctl_stream_create *)arg;
		if (!sc) { ret = -EINVAL; break; }
		int sfd = -1;
		int err = kbase_sync_fence_stream_create(sc->name[0] ? sc->name : "mali_stream", &sfd);
		ret = (err == 0) ? sfd : err;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_EVENT_SIGNAL): {
		/* Matches r54p3 kbase_csf_event_signal(): ring GPU doorbell so blocked
		 * SYNC_WAIT streams re-evaluate userspace CQS updates, then wake event_fd.
		 */
		if (dev->abi.csf.ring_doorbell)
			dev->abi.csf.ring_doorbell(dev->abi.ctx, 1U);
		drain_runnable_cs_queues_unlocked(kctx);
		if (kctx->event_fd >= 0 && dev->abi.os.signal_event_fd)
			dev->abi.os.signal_event_fd(dev->abi.ctx, kctx->event_fd);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_EXEC_INIT): {
		const struct kbase_ioctl_mem_exec_init *ei =
			(const struct kbase_ioctl_mem_exec_init *)arg;
		if (!ei || ei->va_pages == 0) { ret = -EINVAL; break; }
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_CPU_QUEUE_DUMP): {
		const struct kbase_ioctl_cs_cpu_queue_info *ci =
			(const struct kbase_ioctl_cs_cpu_queue_info *)arg;
		if (!ci) { ret = 0; break; }
		char dump_fmt[512];
		dump_fmt[0] = '\0';
		ret = kbase_ko_cpu_queue_dump(kctx->regtrack_ctx, ci->buffer, ci->size,
					      dump_fmt, sizeof(dump_fmt));
		if (ret == 0) {
			mali_emu_log_printf(MALI_EMU_LOG_DEBUG, MALI_EMU_CAT_CSF,
				"CS_CPU_QUEUE_DUMP ctx=%u size=%llu %s",
				kctx->id, (unsigned long long)ci->size, dump_fmt);
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_FENCE_VALIDATE): {
		const struct kbase_ioctl_fence_validate *fv =
			(const struct kbase_ioctl_fence_validate *)arg;
		if (!fv) { ret = -EINVAL; break; }
		ret = kbase_sync_fence_validate(fv->fd);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_DISJOINT_QUERY): {
		struct kbase_ioctl_disjoint_query *dq = (struct kbase_ioctl_disjoint_query *)arg;
		if (dq) dq->counter = kbase_ko_kbdev_get_disjoint_count(dev->kbdev);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CONTEXT_PRIORITY_CHECK): {
		struct kbase_ioctl_context_priority_check *pc =
			(struct kbase_ioctl_context_priority_check *)arg;
		if (pc) pc->priority = 0;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_GET_GLB_IFACE): {
		union kbase_ioctl_cs_get_glb_iface *gi =
			(union kbase_ioctl_cs_get_glb_iface *)arg;
		if (!gi) { ret = -EINVAL; break; }
		uint32_t max_g = gi->in.max_group_num;
		if (getenv("KBASE_EMU_DEBUG")) fprintf(stderr, "[glb_iface] max_g=%u max_s=%u gptr=0x%llx sptr=0x%llx\n", gi->in.max_group_num, gi->in.max_total_stream_num, (unsigned long long)gi->in.groups_ptr, (unsigned long long)gi->in.streams_ptr);
		uint32_t max_s = gi->in.max_total_stream_num;
		uint64_t gptr = gi->in.groups_ptr;
		uint64_t sptr = gi->in.streams_ptr;
		if (max_g > 0 && gptr) {
			struct basep_cs_group_control *gs =
				(struct basep_cs_group_control *)(uintptr_t)gptr;
			uint32_t ng = max_g < 4U ? max_g : 4U;
			for (uint32_t i = 0; i < ng; i++) {
				gs[i].features = 0;
				gs[i].stream_num = 8U;
				gs[i].suspend_size = 4096U;
			}
		}
		if (max_s > 0 && sptr) {
			struct basep_cs_stream_control *ss =
				(struct basep_cs_stream_control *)(uintptr_t)sptr;
			uint32_t ns = max_s < 32U ? max_s : 32U;
			for (uint32_t i = 0; i < ns; i++) {
				/* 96 work registers, 8 scoreboards */
				ss[i].features = (96U) | (8U << 8);
			}
		}
		gi->out.glb_version = (1U << 16) | (1U << 8);
		gi->out.features = 0;
		gi->out.group_num = 4U;
		gi->out.prfcnt_size = 0;
		gi->out.total_stream_num = 32U;
		gi->out.instr_features = 0;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6):
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_18):
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE): {
		/* All group_create variants (1_6, 1_18, 1_35) share the same in prefix & out layout. */
		union kbase_ioctl_cs_queue_group_create_1_6 *gc =
			(union kbase_ioctl_cs_queue_group_create_1_6 *)arg;
		if (!gc || gc->in.cs_min == 0 || gc->in.cs_min > 8U) { ret = -EINVAL; break; }
		int slot = -1;
		for (uint32_t i = 0; i < KBASE_MAX_GROUPS; i++) {
			if (!kctx->groups[i].active) { slot = (int)i; break; }
		}
		if (slot < 0) { ret = -ENOMEM; break; }
		kctx->groups[slot].active = true;
		kctx->groups[slot].handle = (uint8_t)slot;
		kctx->groups[slot].uid = kctx->next_group_uid++;
		kctx->groups[slot].cs_min = gc->in.cs_min;
		kctx->groups[slot].priority = gc->in.priority;
		gc->out.group_handle = kctx->groups[slot].handle;
		gc->out.group_uid = kctx->groups[slot].uid;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE): {
		struct kbase_ioctl_cs_queue_group_term *gt =
			(struct kbase_ioctl_cs_queue_group_term *)arg;
		if (!gt || gt->group_handle >= KBASE_MAX_GROUPS ||
		    !kctx->groups[gt->group_handle].active) { ret = -EINVAL; break; }
		kctx->groups[gt->group_handle].active = false;
		for (uint32_t i = 0; i < KBASE_MAX_QUEUES; i++) {
			if (kctx->queues[i].active && kctx->queues[i].bound &&
			    kctx->queues[i].group_handle == gt->group_handle) {
				kctx->queues[i].bound = false;
			}
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_REGISTER):
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_REGISTER_EX): {
		struct kbase_ioctl_cs_queue_register *qr =
			(struct kbase_ioctl_cs_queue_register *)arg;
		if (!qr || !qr->buffer_gpu_addr ||
		    (qr->buffer_gpu_addr & (LOCAL_PAGE_SIZE - 1ULL)) != 0 ||
		    qr->buffer_size < LOCAL_PAGE_SIZE ||
		    (qr->buffer_size & (qr->buffer_size - 1U)) != 0) { ret = -EINVAL; break; }
		int slot = -1;
		for (uint32_t i = 0; i < KBASE_MAX_QUEUES; i++) {
			if (!kctx->queues[i].active) { slot = (int)i; break; }
		}
		if (slot < 0) { ret = -ENOMEM; break; }
		struct kbase_cs_queue *q = &kctx->queues[slot];
		memset(q, 0, sizeof(*q));
		q->active = true;
		q->buffer_gpu_va = qr->buffer_gpu_addr;
		q->buffer_size = qr->buffer_size;
		q->priority = qr->priority;
		q->cs_state = dev->abi.csf.create_cs_state ?
			dev->abi.csf.create_cs_state(dev->abi.ctx) : NULL;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_BIND): {
		union kbase_ioctl_cs_queue_bind *qb = (union kbase_ioctl_cs_queue_bind *)arg;
		if (!qb) { ret = -EINVAL; break; }
		struct kbase_cs_queue *q = NULL;
		for (uint32_t i = 0; i < KBASE_MAX_QUEUES; i++) {
			if (kctx->queues[i].active &&
			    kctx->queues[i].buffer_gpu_va == qb->in.buffer_gpu_addr) {
				q = &kctx->queues[i];
				break;
			}
		}
		if (!q || q->bound || qb->in.group_handle >= KBASE_MAX_GROUPS ||
		    !kctx->groups[qb->in.group_handle].active) { ret = -EINVAL; break; }
		uint64_t phys = 0;
		q->user_io_pages = dev->abi.os.alloc_pages(dev->abi.ctx, 3, &phys);
		if (!q->user_io_pages) { ret = -ENOMEM; break; }
		q->group_handle = qb->in.group_handle;
		q->csi_index = qb->in.csi_index;
		q->bound = true;
		q->user_io_pgoff = kctx->next_user_io_pfn;
		kctx->next_user_io_pfn += 0x10ULL;
		qb->out.mmap_handle = q->user_io_pgoff << LOCAL_PAGE_SHIFT;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_KICK): {
		struct kbase_ioctl_cs_queue_kick *qk = (struct kbase_ioctl_cs_queue_kick *)arg;
		if (!qk) { ret = -EINVAL; break; }
		pthread_mutex_lock(&dev->lock);
		dev->stats.csf_kicks++;
		pthread_mutex_unlock(&dev->lock);
		mali_emu_log_printf(MALI_EMU_LOG_VERBOSE, MALI_EMU_CAT_CSF,
			"csf_kick kicker=kbase_ko ctx=%u buf_va=0x%llx",
			kctx->id, (unsigned long long)qk->buffer_gpu_addr);
		if (dev->abi.csf.ring_doorbell)
			dev->abi.csf.ring_doorbell(dev->abi.ctx, 1U);
		drain_runnable_cs_queues_unlocked(kctx);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_TERMINATE): {
		struct kbase_ioctl_cs_queue_terminate *qt =
			(struct kbase_ioctl_cs_queue_terminate *)arg;
		if (!qt) { ret = -EINVAL; break; }
		for (uint32_t i = 0; i < KBASE_MAX_QUEUES; i++) {
			if (kctx->queues[i].active &&
			    kctx->queues[i].buffer_gpu_va == qt->buffer_gpu_addr) {
				if (kctx->queues[i].cs_state && dev->abi.csf.destroy_cs_state)
					dev->abi.csf.destroy_cs_state(dev->abi.ctx, kctx->queues[i].cs_state);
				if (kctx->queues[i].user_io_pages)
					dev->abi.os.free_pages(dev->abi.ctx, kctx->queues[i].user_io_pages, 3);
				kctx->queues[i].active = false;
				break;
			}
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_TILER_HEAP_INIT): {
		union kbase_ioctl_cs_tiler_heap_init *hi =
			(union kbase_ioctl_cs_tiler_heap_init *)arg;
		if (hi)
			mali_emu_log_printf(MALI_EMU_LOG_DEBUG, MALI_EMU_CAT_CSF,
				"  CS_TILER_HEAP_INIT chunk_size=%u initial=%u max=%u target=%u",
				hi->in.chunk_size, hi->in.initial_chunks, hi->in.max_chunks, hi->in.target_in_flight);
		if (!hi || hi->in.chunk_size < LOCAL_PAGE_SIZE ||
		    hi->in.initial_chunks == 0 ||
		    (hi->in.max_chunks != 0 && hi->in.max_chunks < hi->in.initial_chunks)) { ret = -EINVAL; break; }
		int hslot = -1;
		for (uint32_t i = 0; i < KBASE_MAX_HEAPS; i++) {
			if (!kctx->heaps[i].active) { hslot = (int)i; break; }
		}
		if (hslot < 0) { ret = -ENOMEM; break; }
		uint64_t ctx_va = 0, chunk_va = 0, f = 0;
		size_t chunk_pages = (hi->in.chunk_size + LOCAL_PAGE_SIZE - 1ULL) / LOCAL_PAGE_SIZE;
		ret = do_mem_alloc_unlocked(kctx, 1, 1, BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR,
					    0, &ctx_va, &f);
		if (ret == 0)
			ret = do_mem_alloc_unlocked(kctx, chunk_pages, chunk_pages,
						    BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR,
						    0, &chunk_va, &f);
		if (ret == 0) {
			kctx->heaps[hslot].active = true;
			kctx->heaps[hslot].gpu_heap_va = ctx_va;
			kctx->heaps[hslot].first_chunk_va = chunk_va;
			kctx->heaps[hslot].chunk_size = hi->in.chunk_size;
			kctx->heaps[hslot].initial_chunks = hi->in.initial_chunks;
			kctx->heaps[hslot].max_chunks = hi->in.max_chunks;
			hi->out.gpu_heap_va = ctx_va;
			hi->out.first_chunk_va = chunk_va;
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_TILER_HEAP_TERM): {
		struct kbase_ioctl_cs_tiler_heap_term *ht =
			(struct kbase_ioctl_cs_tiler_heap_term *)arg;
		if (!ht || !ht->gpu_heap_va) { ret = -EINVAL; break; }
		struct kbase_tiler_heap *h = NULL;
		for (uint32_t i = 0; i < KBASE_MAX_HEAPS; i++) {
			if (kctx->heaps[i].active && kctx->heaps[i].gpu_heap_va == ht->gpu_heap_va) {
				h = &kctx->heaps[i];
				break;
			}
		}
		if (!h) { ret = -EINVAL; break; }
		uint64_t vas[2] = { h->gpu_heap_va, h->first_chunk_va };
		for (int k = 0; k < 2; k++) {
			struct kbase_mem_region *r = find_alloc_by_va_unlocked(kctx, vas[k]);
			if (r) {
				dev->abi.mmu.unmap(dev->abi.ctx, kctx->as_handle, r->gpu_va, r->va_pages);
				dev->abi.os.free_pages(dev->abi.ctx, r->host_va, r->va_pages);
				r->active = false;
				pthread_mutex_lock(&dev->lock);
				dev->stats.mem_frees++;
				pthread_mutex_unlock(&dev->lock);
			}
		}
		h->active = false;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_KCPU_QUEUE_CREATE): {
		struct kbase_ioctl_kcpu_queue_new *kn = (struct kbase_ioctl_kcpu_queue_new *)arg;
		if (!kn) { ret = -EINVAL; break; }
		ret = kbase_ko_kcpu_queue_new(kctx->regtrack_ctx, kn);
		if (ret == 0 && kn->id < KBASE_MAX_KCPU) {
			kctx->kcpu[kn->id].active = true;
			kctx->kcpu[kn->id].id = kn->id;
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_KCPU_QUEUE_DELETE): {
		struct kbase_ioctl_kcpu_queue_delete *kd =
			(struct kbase_ioctl_kcpu_queue_delete *)arg;
		if (!kd) { ret = -EINVAL; break; }
		ret = kbase_ko_kcpu_queue_delete(kctx->regtrack_ctx, kd);
		if (ret == 0 && kd->id < KBASE_MAX_KCPU)
			kctx->kcpu[kd->id].active = false;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE): {
		struct kbase_ioctl_kcpu_queue_enqueue *ke =
			(struct kbase_ioctl_kcpu_queue_enqueue *)arg;
		ret = kbase_ko_kcpu_queue_validate_enqueue(kctx->regtrack_ctx, ke);
		if (ret == 0)
			ret = handle_kcpu_enqueue_unlocked(kctx, ke);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_READ_USER_PAGE): {
		union kbase_ioctl_read_user_page *rp = (union kbase_ioctl_read_user_page *)arg;
		if (!rp) { ret = -EINVAL; break; }
		uint64_t ns = dev->abi.os.monotonic_ns ? dev->abi.os.monotonic_ns(dev->abi.ctx) : 0;
		rp->out.val_lo = (uint32_t)(ns & 0xFFFFFFFFULL);
		rp->out.val_hi = (uint32_t)(ns >> 32);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_GET_DDK_VERSION): {
		struct kbase_ioctl_get_ddk_version *dv = (struct kbase_ioctl_get_ddk_version *)arg;
		if (!dv) { ret = -EINVAL; break; }
		static const char ver[] = "r54p3-00eac0";
		int ver_len = (int)sizeof(ver);
		if (dv->version_buffer == 0) {
			ret = ver_len;
			break;
		}
		if (dv->size < (uint32_t)ver_len) {
			ret = -EOVERFLOW;
			break;
		}
		memcpy((void *)(uintptr_t)dv->version_buffer, ver, sizeof(ver));
		ret = ver_len;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_FIND_CPU_OFFSET): {
		union kbase_ioctl_mem_find_cpu_offset *fc =
			(union kbase_ioctl_mem_find_cpu_offset *)arg;
		if (!fc) { ret = -EINVAL; break; }
		uint64_t req_gpu = fc->in.gpu_addr;
		uint64_t req_cpu = fc->in.cpu_addr;
		uint64_t req_sz  = fc->in.size;
		struct kbase_mem_region *r = find_alloc_by_va_unlocked(kctx, req_gpu);
		if (!r) { ret = -EINVAL; break; }
		uint64_t h_start = (uint64_t)(uintptr_t)r->host_va;
		uint64_t h_end   = h_start + (uint64_t)r->va_pages * LOCAL_PAGE_SIZE;
		if (req_cpu < h_start || req_cpu >= h_end ||
		    req_sz > (h_end - req_cpu)) {
			ret = -EINVAL;
			break;
		}
		fc->out.offset = req_cpu - h_start;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_PROFILE_ADD): {
		const struct kbase_ioctl_mem_profile_add *mp =
			(const struct kbase_ioctl_mem_profile_add *)arg;
		if (!mp) { ret = -EINVAL; break; }
		if (mp->len == 0) { ret = -ENOMEM; break; }
		if (mp->len > 65536U) { ret = -EINVAL; break; }
		if (!mp->buffer) { ret = -EFAULT; break; }
		void *copy = malloc(mp->len);
		if (!copy) { ret = -ENOMEM; break; }
		memcpy(copy, (const void *)(uintptr_t)mp->buffer, mp->len);
		free(kctx->mem_profile_buf);
		kctx->mem_profile_buf = copy;
		kctx->mem_profile_len = mp->len;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_STICKY_RESOURCE_MAP): {
		const struct kbase_ioctl_sticky_resource_map *sm =
			(const struct kbase_ioctl_sticky_resource_map *)arg;
		if (!sm || sm->count == 0 || sm->count > BASE_EXT_RES_COUNT_MAX) {
			ret = -EOVERFLOW;
			break;
		}
		if (!sm->address) { ret = -EFAULT; break; }
		const uint64_t *vas = (const uint64_t *)(uintptr_t)sm->address;
		struct kbase_mem_region *pinned[BASE_EXT_RES_COUNT_MAX];
		uint64_t i = 0;
		for (i = 0; i < sm->count; i++) {
			struct kbase_mem_region *r = find_alloc_by_va_unlocked(kctx, vas[i]);
			if (!r) { ret = -EINVAL; break; }
			r->sticky_refcount++;
			pinned[i] = r;
		}
		if (ret != 0) {
			while (i > 0) {
				i--;
				if (pinned[i]->sticky_refcount > 0)
					pinned[i]->sticky_refcount--;
			}
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_STICKY_RESOURCE_UNMAP): {
		const struct kbase_ioctl_sticky_resource_unmap *su =
			(const struct kbase_ioctl_sticky_resource_unmap *)arg;
		if (!su || su->count == 0 || su->count > BASE_EXT_RES_COUNT_MAX) {
			ret = -EOVERFLOW;
			break;
		}
		if (!su->address) { ret = -EFAULT; break; }
		const uint64_t *vas = (const uint64_t *)(uintptr_t)su->address;
		for (uint64_t i = 0; i < su->count; i++) {
			struct kbase_mem_region *r = find_alloc_by_va_unlocked(kctx, vas[i]);
			if (!r || r->sticky_refcount == 0)
				ret = -EINVAL;
			else
				r->sticky_refcount--;
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_TLSTREAM_FLUSH):
		break;
	case _IOC_NR(KBASE_IOCTL_KINSTR_PRFCNT_ENUM_INFO): {
		struct kbase_ioctl_kinstr_prfcnt_enum_info *ei =
			(struct kbase_ioctl_kinstr_prfcnt_enum_info *)arg;
		if (!ei) { ret = -EINVAL; break; }
		ei->info_item_size = 0;
		ei->info_item_count = 0;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_ALIAS): {
		union kbase_ioctl_mem_alias *ma = (union kbase_ioctl_mem_alias *)arg;
		if (!ma || ma->in.nents == 0 || ma->in.stride == 0 || !ma->in.aliasing_info) {
			ret = -EINVAL;
			break;
		}
		uint64_t nents = ma->in.nents;
		uint64_t stride = ma->in.stride;
		uint64_t req_flags = ma->in.flags;
		const struct base_mem_aliasing_info *ai =
			(const struct base_mem_aliasing_info *)(uintptr_t)ma->in.aliasing_info;
		for (uint64_t i = 0; i < nents; i++) {
			if (ai[i].length > stride) { ret = -EINVAL; break; }
			if (ai[i].gpu_va == BASEP_MEM_WRITE_ALLOC_PAGES_HANDLE) continue;
			struct kbase_mem_region *src = find_alloc_by_va_unlocked(kctx, ai[i].gpu_va);
			if (!src || ai[i].offset + ai[i].length > src->va_pages) {
				ret = -EINVAL;
				break;
			}
		}
		if (ret != 0) break;
		uint64_t total_pages = stride * nents;
		uint64_t out_va = 0, out_flags = 0;
		ret = do_mem_alloc_unlocked(kctx, total_pages, total_pages,
					    req_flags | BASE_MEM_SAME_VA, 0, &out_va, &out_flags);
		if (ret == 0) {
			struct kbase_mem_region *dst = find_alloc_by_va_unlocked(kctx, out_va);
			if (dst && dst->host_va) {
				for (uint64_t i = 0; i < nents; i++) {
					if (ai[i].gpu_va == BASEP_MEM_WRITE_ALLOC_PAGES_HANDLE || ai[i].length == 0)
						continue;
					struct kbase_mem_region *src = find_alloc_by_va_unlocked(kctx, ai[i].gpu_va);
					if (src && src->host_va) {
						memcpy((uint8_t *)dst->host_va + i * stride * LOCAL_PAGE_SIZE,
						       (const uint8_t *)src->host_va + ai[i].offset * LOCAL_PAGE_SIZE,
						       ai[i].length * LOCAL_PAGE_SIZE);
					}
				}
			}
			ma->out.gpu_va = out_va;
			ma->out.va_pages = total_pages;
			ma->out.flags = out_flags;
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_IMPORT): {
		union kbase_ioctl_mem_import *mi = (union kbase_ioctl_mem_import *)arg;
		if (!mi || !mi->in.phandle) { ret = -EINVAL; break; }
		uint32_t itype = mi->in.type;
		uint64_t iflags = mi->in.flags | BASE_MEM_SAME_VA;
		uint64_t phandle = mi->in.phandle;
		if (itype == BASE_MEM_IMPORT_TYPE_UMM) {
			int dmabuf_fd = *(const int *)(uintptr_t)phandle;
			struct stat st;
			if (dmabuf_fd < 0 || fstat(dmabuf_fd, &st) != 0) { ret = -EINVAL; break; }
			size_t va_pages = ((size_t)st.st_size + LOCAL_PAGE_SIZE - 1U) / LOCAL_PAGE_SIZE;
			if (va_pages == 0) va_pages = 1;
			int slot = -1;
			for (uint32_t i = 0; i < KBASE_MAX_ALLOCS; i++) {
				if (!kctx->allocs[i].active) { slot = (int)i; break; }
			}
			if (slot < 0) { ret = -ENOMEM; break; }
			int dup_fd = fcntl(dmabuf_fd, F_DUPFD_CLOEXEC, 0);
			void *mapped = (dup_fd >= 0) ?
				mmap(NULL, va_pages * LOCAL_PAGE_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, dup_fd, 0) :
				MAP_FAILED;
			if (mapped != MAP_FAILED) {
				uint64_t cookie_pgoff = kctx->next_cookie_pfn++;
				uint64_t gpu_va = (uint64_t)(uintptr_t)mapped;
				uint64_t phys = gpu_va;
				int mrc = dev->abi.mmu.map(dev->abi.ctx, kctx->as_handle,
							   gpu_va, phys, mapped, va_pages, iflags);
				if (mrc < 0) {
					munmap(mapped, va_pages * LOCAL_PAGE_SIZE);
					close(dup_fd);
					ret = mrc;
					break;
				}
				struct kbase_mem_region *r = &kctx->allocs[slot];
				memset(r, 0, sizeof(*r));
				r->active = true;
				r->gpu_va = gpu_va;
				r->phys = phys;
				r->host_va = mapped;
				r->va_pages = va_pages;
				r->commit_pages = va_pages;
				r->flags = iflags;
				r->cookie_pgoff = cookie_pgoff;
				r->same_va = true;
				r->is_external_mmap = true;
				r->imported_fd = dup_fd;
				pthread_mutex_lock(&dev->lock);
				dev->stats.mem_allocs++;
				pthread_mutex_unlock(&dev->lock);
				mi->out.gpu_va = cookie_pgoff << LOCAL_PAGE_SHIFT;
				mi->out.va_pages = va_pages;
				mi->out.flags = iflags;
			} else {
				if (dup_fd >= 0) close(dup_fd);
				uint64_t out_va = 0, out_flags = 0;
				ret = do_mem_alloc_unlocked(kctx, va_pages, va_pages, iflags, 0, &out_va, &out_flags);
				if (ret == 0) {
					mi->out.gpu_va = out_va;
					mi->out.va_pages = va_pages;
					mi->out.flags = out_flags;
				}
			}
		} else if (itype == BASE_MEM_IMPORT_TYPE_USER_BUFFER) {
			const struct base_mem_import_user_buffer *ub =
				(const struct base_mem_import_user_buffer *)(uintptr_t)phandle;
			if (!ub->ptr || ub->length == 0) { ret = -EINVAL; break; }
			size_t va_pages = ((size_t)ub->length + LOCAL_PAGE_SIZE - 1U) / LOCAL_PAGE_SIZE;
			uint64_t out_va = 0, out_flags = 0;
			ret = do_mem_alloc_unlocked(kctx, va_pages, va_pages, iflags, 0, &out_va, &out_flags);
			if (ret == 0) {
				struct kbase_mem_region *r = find_alloc_by_va_unlocked(kctx, out_va);
				if (r && r->host_va)
					memcpy(r->host_va, (const void *)(uintptr_t)ub->ptr, (size_t)ub->length);
				mi->out.gpu_va = out_va;
				mi->out.va_pages = va_pages;
				mi->out.flags = out_flags;
			}
		} else {
			ret = -EINVAL;
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET): {
		union kbase_ioctl_mem_find_gpu_start_and_offset *fo =
			(union kbase_ioctl_mem_find_gpu_start_and_offset *)arg;
		if (!fo) { ret = -EINVAL; break; }
		struct kbase_mem_region *found = NULL;
		for (uint32_t i = 0; i < KBASE_MAX_ALLOCS; i++) {
			struct kbase_mem_region *r = &kctx->allocs[i];
			if (!r->active) continue;
			uint64_t r_end = r->gpu_va + (uint64_t)r->va_pages * LOCAL_PAGE_SIZE;
			if (fo->in.gpu_addr >= r->gpu_va && fo->in.gpu_addr < r_end) {
				found = r;
				break;
			}
		}
		if (!found) { ret = -EINVAL; break; }
		uint64_t req_addr = fo->in.gpu_addr;
		uint64_t req_size = fo->in.size;
		uint64_t r_end = found->gpu_va + (uint64_t)found->va_pages * LOCAL_PAGE_SIZE;
		if (req_size > r_end - req_addr) { ret = -EINVAL; break; }
		fo->out.start = found->gpu_va;
		fo->out.offset = req_addr - found->gpu_va;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_SET_LIMITED_CORE_COUNT): {
		const struct kbase_ioctl_set_limited_core_count *lc =
			(const struct kbase_ioctl_set_limited_core_count *)arg;
		if (!lc || lc->max_core_count == 0) { ret = -EINVAL; break; }
		break;
	}
	case _IOC_NR(KBASE_IOCTL_QUEUE_GROUP_CLEAR_FAULTS): {
		const struct kbase_ioctl_queue_group_clear_faults *cf =
			(const struct kbase_ioctl_queue_group_clear_faults *)arg;
		if (!cf) { ret = -EINVAL; break; }
		kbase_ko_mmio_clear_mmu_fault(dev->kbdev, 0U);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_TILER_HEAP_SIZE): {
		union kbase_ioctl_cs_tiler_heap_size *hs =
			(union kbase_ioctl_cs_tiler_heap_size *)arg;
		if (!hs) { ret = -EINVAL; break; }
		struct kbase_tiler_heap *h = NULL;
		for (uint32_t i = 0; i < KBASE_MAX_HEAPS; i++) {
			if (kctx->heaps[i].active && kctx->heaps[i].gpu_heap_va == hs->in.heap_ptr) {
				h = &kctx->heaps[i];
				break;
			}
		}
		if (!h) { ret = -EINVAL; break; }
		uint64_t total_sz = (uint64_t)h->chunk_size *
			(h->initial_chunks ? h->initial_chunks : 1U);
		hs->out.size = total_sz;
		hs->out.peak_size = total_sz;
		break;
	}
	default:
		if (getenv("KBASE_EMU_DEBUG")) {
			fprintf(stderr, "[mali_kbase_ko] unhandled ioctl nr=%u (0x%lx)\n", nr, req);
		}
		ret = -ENOTTY;
		break;
	}

	pthread_mutex_unlock(&kctx->lock);
	return ret;
}

void *kbase_ko_mmap(struct kbase_ko_context *kctx, void *addr, size_t length,
		    int prot, int flags, off_t offset)
{
	(void)addr;
	(void)prot;
	(void)flags;
	if (!kctx || length == 0) {
		errno = EINVAL;
		return MAP_FAILED;
	}
	pthread_mutex_lock(&kctx->lock);
	uint64_t off = (uint64_t)offset;

	if (off == BASE_MEM_MAP_TRACKING_HANDLE) {
		void *p = kctx->tracking_page;
		pthread_mutex_unlock(&kctx->lock);
		return p ? p : MAP_FAILED;
	}
	if (off == BASEP_MEM_CSF_USER_REG_PAGE_HANDLE) {
		void *p = kctx->user_reg_page;
		pthread_mutex_unlock(&kctx->lock);
		return p ? p : MAP_FAILED;
	}

	/* Check CSF queue user-IO handles */
	for (uint32_t i = 0; i < KBASE_MAX_QUEUES; i++) {
		if (kctx->queues[i].active && kctx->queues[i].bound &&
		    (kctx->queues[i].user_io_pgoff << LOCAL_PAGE_SHIFT) == off) {
			void *p = kctx->queues[i].user_io_pages;
			pthread_mutex_unlock(&kctx->lock);
			return p ? p : MAP_FAILED;
		}
	}

	/* Check SAME_VA cookie handles or direct GPU VA mappings */
	for (uint32_t i = 0; i < KBASE_MAX_ALLOCS; i++) {
		struct kbase_mem_region *r = &kctx->allocs[i];
		if (!r->active)
			continue;
		if ((r->same_va && (r->cookie_pgoff << LOCAL_PAGE_SHIFT) == off) ||
		    r->gpu_va == off) {
			r->cpu_mapped = true;
			void *p = r->host_va;
			pthread_mutex_unlock(&kctx->lock);
			return p;
		}
	}

	pthread_mutex_unlock(&kctx->lock);
	errno = EINVAL;
	return MAP_FAILED;
}

int kbase_ko_munmap(struct kbase_ko_context *kctx, void *addr, size_t length)
{
	(void)length;
	if (!kctx || !addr)
		return -EINVAL;
	pthread_mutex_lock(&kctx->lock);
	if (addr == kctx->tracking_page || addr == kctx->user_reg_page) {
		pthread_mutex_unlock(&kctx->lock);
		return 0;
	}
	for (uint32_t i = 0; i < KBASE_MAX_QUEUES; i++) {
		if (kctx->queues[i].active && kctx->queues[i].user_io_pages == addr) {
			pthread_mutex_unlock(&kctx->lock);
			return 0;
		}
	}
	for (uint32_t i = 0; i < KBASE_MAX_ALLOCS; i++) {
		if (kctx->allocs[i].active && kctx->allocs[i].host_va == addr) {
			kctx->allocs[i].cpu_mapped = false;
			pthread_mutex_unlock(&kctx->lock);
			return 0;
		}
	}
	pthread_mutex_unlock(&kctx->lock);
	return -ENOENT;
}

int kbase_ko_poll_events(struct kbase_ko_context *kctx, int timeout_ms)
{
	if (!kctx || !kctx->dev || kctx->event_fd < 0 || !kctx->dev->abi.os.wait_event_fd)
		return 0;
	return kctx->dev->abi.os.wait_event_fd(kctx->dev->abi.ctx, kctx->event_fd, timeout_ms);
}

int kbase_ko_get_event_fd(struct kbase_ko_context *kctx)
{
	return kctx ? kctx->event_fd : -1;
}

ssize_t kbase_ko_read_event(struct kbase_ko_context *kctx, void *buf, size_t count)
{
	if (!kctx || !buf || count == 0)
		return 0;
	if (kctx->event_fd >= 0) {
		uint64_t val = 0;
		ssize_t dr = read(kctx->event_fd, &val, sizeof(val));
		if (dr < 0 && errno == EAGAIN) {
			errno = EAGAIN;
			return -1;
		}
	}
	/* Return BASE_CSF_NOTIFICATION_EVENT (type=0, 64-byte struct base_csf_notification). */
	size_t n = count < 64 ? count : 64;
	memset(buf, 0, n);
	return (ssize_t)n;
}

void kbase_ko_device_signal_disjoint(struct kbase_ko_device *dev)
{
	if (!dev || !dev->kbdev)
		return;
	kbase_ko_kbdev_signal_disjoint(dev->kbdev);
}

void kbase_ko_device_get_hw_mask_counts(struct kbase_ko_device *dev,
					uint32_t *out_feature_bits,
					uint32_t *out_issue_bits)
{
	if (!dev || !dev->kbdev) {
		if (out_feature_bits) *out_feature_bits = 0;
		if (out_issue_bits) *out_issue_bits = 0;
		return;
	}
	kbase_ko_kbdev_get_hw_mask_counts(dev->kbdev, out_feature_bits, out_issue_bits);
}

int kbase_ko_device_verify_mem_pool_group(struct kbase_ko_device *dev,
					  uint32_t *out_small_inited,
					  uint32_t *out_large_inited)
{
	if (!dev || !dev->kbdev)
		return -EINVAL;
	return kbase_ko_kbdev_verify_mem_pool_group(dev->kbdev, out_small_inited, out_large_inited);
}

int kbase_ko_device_verify_fence_and_csf_sync(struct kbase_ko_device *dev,
					      char *kcpu_dump_out, size_t kcpu_dump_cap,
					      char *gpu_dump_out, size_t gpu_dump_cap)
{
	if (!dev || !dev->kbdev)
		return -EINVAL;
	return kbase_ko_kbdev_verify_fence_and_csf_sync(dev->kbdev,
							kcpu_dump_out, kcpu_dump_cap,
							gpu_dump_out, gpu_dump_cap);
}

void *kbase_ko_device_get_kbdev(struct kbase_ko_device *dev)
{
	return dev ? dev->kbdev : NULL;
}

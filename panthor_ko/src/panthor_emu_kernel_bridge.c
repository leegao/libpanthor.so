/* SPDX-License-Identifier: MIT */
/*
 * Kernel-side bridge for `libpanthor_emu.so`.
 *
 * Boots the real unmodified Linux Panthor driver (`panthor_init` ->
 * `panthor_probe` -> `panthor_device_init`) on top of `panthor_vgpu` and
 * routes `/dev/dri/renderD128` open/close/ioctl/mmap/poll operations directly
 * into unmodified `panthor_drv.c`, `panthor_mmu.c`, `panthor_fw.c`,
 * `panthor_heap.c`, `panthor_sched.c`, and `ukshim_drm_syncobj.c`.
 */
#define _GNU_SOURCE
#include "panthor_emu.h"
#include "panthor_vgpu.h"
#include "panthor_host_abi.h"
#include "mali_emu_log.h"
#include "generated/panthor_uapi_ioctls_gen.h"
#include "mali_uapi_recorder.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <linux/udmabuf.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include "drm/ukshim_drm_base.h"
#include "drm/drm_syncobj.h"
#include <linux/dma-fence-unwrap.h>
#include <uapi/drm/drm.h>
#include <uapi/drm/panthor_drm.h>
#include "panthor_device.h"
#include "panthor_gem.h"
#include "panthor_mmu.h"
#include "panthor_fw.h"
#include "panthor_sched.h"

#define EMU_FD_BASE   9000
#define EMU_MAX_FDS   64
#define EMU_MAX_MMAPS 1024

struct emu_file_slot {
	bool in_use;
	int fd;
	int refcount;
	u64 user_mmio_offset;
	struct drm_file drm_file;
};

struct emu_mmap_rec {
	bool in_use;
	void *addr;
	size_t len;
};

struct emu_state {
	pthread_mutex_t lock;
	bool booted;
	char fw_dir[512];
	char trace_path[512];
	struct panthor_vgpu *vgpu;
	struct mali_equiv_recorder *rec;
	struct platform_device pdev;
	struct panthor_device *ptdev;
	void *flush_id_page;
	void *dummy_mmio_page;
	uint64_t next_client_id;
	struct emu_file_slot files[EMU_MAX_FDS];
	struct emu_mmap_rec mmaps[EMU_MAX_MMAPS];
	struct panthor_emu_stats stats;
	panthor_emu_shader_hook_fn shader_hook;
	void *shader_hook_ud;
};

static pthread_mutex_t g_mmaps_lock = PTHREAD_MUTEX_INITIALIZER;

/* Phase 6D + 8D: Per-BO CPU-write generation tracking (with global fallback)
 * bumped on BO_SYNC, VM_BIND, and GEM BO mmap so vulkend validates NO_MMAP /
 * sync-guarded resident surfaces in O(1) without cross-BO false invalidation. */
static uint64_t g_panthor_bo_write_gen = 1;

#define PANTHOR_BO_GEN_SLOTS 1024
struct panthor_bo_gen_entry {
	bool in_use;
	uint32_t handle;
	uint64_t va_start;
	uint64_t va_end;
	uint64_t write_gen;
	bool no_mmap;
	bool ever_mmapped;
	bool is_prime_exported;
};
static pthread_mutex_t g_bo_gen_lock = PTHREAD_MUTEX_INITIALIZER;
static struct panthor_bo_gen_entry g_bo_gen_slots[PANTHOR_BO_GEN_SLOTS];
static uint32_t g_prime_exported_count = 0;
static uint64_t g_last_vm_bind_va = 0;
static uint64_t g_prime_export_gen = 0;
static uint64_t g_last_prime_flushed_tl = 0;
static uint64_t g_last_prime_flushed_export_gen = 0;

extern void nterp_csf_bridge_flush_pending(void) __attribute__((weak));
extern void nterp_csf_bridge_flush_va_range(uint64_t guest_va, size_t size_bytes) __attribute__((weak));
extern void nterp_csf_bridge_flush_va_range_up_to_tl(uint64_t guest_va, size_t size_bytes, uint64_t max_tl_cap) __attribute__((weak));
extern void nterp_csf_bridge_notify_va_map(uint32_t as_nr, uint64_t guest_va, void *host_ptr,
                                           size_t size_bytes, uint32_t perm_flags) __attribute__((weak));
extern void nterp_csf_bridge_notify_va_unmap(uint32_t as_nr, uint64_t guest_va, size_t size_bytes) __attribute__((weak));
extern int nterp_csf_bridge_export_wsi_dmabuf(uint64_t guest_va, int *out_dmabuf_fd,
                                              int *out_sync_fd, uint64_t *out_modifier,
                                              uint32_t *out_stride) __attribute__((weak));
extern uint64_t nterp_csf_bridge_get_timeline_value(void) __attribute__((weak));
extern int nterp_csf_bridge_wait_timeline_value(uint64_t val, uint64_t timeout_ns) __attribute__((weak));
extern int nterp_csf_bridge_submit_async_timeline_fence(uint64_t *out_val) __attribute__((weak));
extern uint64_t nterp_csf_bridge_get_submitted_timeline_value(void) __attribute__((weak));
extern void nterp_csf_bridge_report_mmu_stats(uint64_t tlb_hits, uint64_t tlb_misses, uint64_t lpae_walks) __attribute__((weak));
extern uint64_t nterp_csf_bridge_reserve_pending_timeline(void) __attribute__((weak));
extern uint64_t nterp_csf_bridge_trace_now_us(void) __attribute__((weak));
extern void nterp_csf_bridge_trace_slice(const char *name, const char *cat, uint32_t tid,
                                         uint64_t ts_us, uint64_t dur_us,
                                         const char *k0, uint64_t v0,
                                         const char *k1, uint64_t v1) __attribute__((weak));

#define PANTHOR_TRACE_TID_KERNEL 3u

static inline uint64_t panthor_trace_begin(void) {
	return nterp_csf_bridge_trace_now_us ? nterp_csf_bridge_trace_now_us() : 0ULL;
}

static inline void panthor_trace_end(uint64_t t0, const char *name,
                                     const char *k0, uint64_t v0,
                                     const char *k1, uint64_t v1) {
	if (!t0 || !nterp_csf_bridge_trace_now_us || !nterp_csf_bridge_trace_slice)
		return;
	uint64_t t1 = nterp_csf_bridge_trace_now_us();
	nterp_csf_bridge_trace_slice(name, "kernel.ioctl", PANTHOR_TRACE_TID_KERNEL,
	                             t0, (t1 >= t0) ? (t1 - t0) : 0ULL, k0, v0, k1, v1);
}

/* Phase 9B / v130 + v148 P2.4: Per-handle bucketed ring mapping guest drm_syncobj handles to host VkSemaphore timeline values. */
#define PANTHOR_SYNCOBJ_TL_BUCKETS 128u
#define PANTHOR_SYNCOBJ_TL_PER_BUCKET 8u
struct panthor_syncobj_tl_entry {
	uint32_t handle;
	uint64_t guest_point;
	uint64_t host_tl_val;
};
struct panthor_syncobj_tl_bucket {
	struct panthor_syncobj_tl_entry entries[PANTHOR_SYNCOBJ_TL_PER_BUCKET];
	uint32_t cursor;
};
static pthread_mutex_t g_syncobj_tl_lock = PTHREAD_MUTEX_INITIALIZER;
static struct panthor_syncobj_tl_bucket g_syncobj_tl_buckets[PANTHOR_SYNCOBJ_TL_BUCKETS];
static bool g_syncobj_tl_active = false;

static inline uint32_t panthor_syncobj_tl_bucket_idx(uint32_t handle)
{
	return (handle * 2654435761u) & (PANTHOR_SYNCOBJ_TL_BUCKETS - 1u);
}

static void panthor_syncobj_tl_record(uint32_t handle, uint64_t guest_point, uint64_t host_val)
{
	if (handle == 0 || host_val == 0)
		return;
	__atomic_store_n(&g_syncobj_tl_active, true, __ATOMIC_RELEASE);
	pthread_mutex_lock(&g_syncobj_tl_lock);
	struct panthor_syncobj_tl_bucket *b = &g_syncobj_tl_buckets[panthor_syncobj_tl_bucket_idx(handle)];
	for (uint32_t i = 0; i < PANTHOR_SYNCOBJ_TL_PER_BUCKET; i++) {
		if (b->entries[i].handle == handle && b->entries[i].guest_point == guest_point) {
			if (host_val > b->entries[i].host_tl_val)
				b->entries[i].host_tl_val = host_val;
			pthread_mutex_unlock(&g_syncobj_tl_lock);
			return;
		}
	}
	uint32_t idx = b->cursor++ & (PANTHOR_SYNCOBJ_TL_PER_BUCKET - 1u);
	b->entries[idx].handle = handle;
	b->entries[idx].guest_point = guest_point;
	b->entries[idx].host_tl_val = host_val;
	pthread_mutex_unlock(&g_syncobj_tl_lock);
}

/** Replaces any unresolved UINT64_MAX sentinel for (handle, guest_point) with resolved_val. */
static void panthor_syncobj_tl_resolve(uint32_t handle, uint64_t guest_point, uint64_t resolved_val)
{
	if (handle == 0 || resolved_val == 0 || resolved_val == UINT64_MAX)
		return;
	pthread_mutex_lock(&g_syncobj_tl_lock);
	struct panthor_syncobj_tl_bucket *b = &g_syncobj_tl_buckets[panthor_syncobj_tl_bucket_idx(handle)];
	for (uint32_t i = 0; i < PANTHOR_SYNCOBJ_TL_PER_BUCKET; i++) {
		if (b->entries[i].handle == handle &&
		    (guest_point == 0 || b->entries[i].guest_point <= guest_point) &&
		    b->entries[i].host_tl_val == UINT64_MAX) {
			b->entries[i].host_tl_val = resolved_val;
		}
	}
	pthread_mutex_unlock(&g_syncobj_tl_lock);
}

static void panthor_syncobj_tl_clear(uint32_t handle)
{
	if (handle == 0)
		return;
	pthread_mutex_lock(&g_syncobj_tl_lock);
	struct panthor_syncobj_tl_bucket *b = &g_syncobj_tl_buckets[panthor_syncobj_tl_bucket_idx(handle)];
	for (uint32_t i = 0; i < PANTHOR_SYNCOBJ_TL_PER_BUCKET; i++) {
		if (b->entries[i].handle == handle) {
			b->entries[i].handle = 0;
			b->entries[i].guest_point = 0;
			b->entries[i].host_tl_val = 0;
		}
	}
	pthread_mutex_unlock(&g_syncobj_tl_lock);
}

static uint64_t panthor_syncobj_tl_lookup(uint32_t handle, uint64_t guest_point)
{
	if (handle == 0)
		return 0;
	uint64_t best = 0;
	pthread_mutex_lock(&g_syncobj_tl_lock);
	struct panthor_syncobj_tl_bucket *b = &g_syncobj_tl_buckets[panthor_syncobj_tl_bucket_idx(handle)];
	for (uint32_t i = 0; i < PANTHOR_SYNCOBJ_TL_PER_BUCKET; i++) {
		if (b->entries[i].handle == handle &&
		    (guest_point == 0 || b->entries[i].guest_point <= guest_point) &&
		    b->entries[i].host_tl_val > best) {
			best = b->entries[i].host_tl_val;
		}
	}
	pthread_mutex_unlock(&g_syncobj_tl_lock);
	return best;
}

#define PANTHOR_MAX_PENDING_DRAIN_FENCES 32u

struct panthor_pending_drain_fence {
	struct drm_file *filp;
	struct dma_fence *fence;
	u64 submit_gen;
};
static struct panthor_pending_drain_fence g_pending_drain_fences[PANTHOR_MAX_PENDING_DRAIN_FENCES];
static u32 g_pending_drain_fence_count = 0u;
static u64 g_pending_drain_submit_gen_next = 1u;

/* Takes ownership of caller's dma_fence reference. */
static void panthor_pending_drain_fence_record(struct drm_file *filp, struct dma_fence *fence,
					       u64 submit_gen)
{
	if (!fence)
		return;
	if (!filp || dma_fence_is_signaled(fence)) {
		dma_fence_put(fence);
		return;
	}
	struct dma_fence *to_put[PANTHOR_MAX_PENDING_DRAIN_FENCES + 1u];
	u32 n_put = 0u;
	pthread_mutex_lock(&g_syncobj_tl_lock);
	/* Compact out already-signaled fences and deduplicate identical fence pointers. */
	u32 out = 0u;
	bool dup = false;
	for (u32 i = 0; i < g_pending_drain_fence_count; ++i) {
		struct dma_fence *cur = g_pending_drain_fences[i].fence;
		if (!cur || dma_fence_is_signaled(cur)) {
			if (cur)
				to_put[n_put++] = cur;
			continue;
		}
		if (cur == fence)
			dup = true;
		g_pending_drain_fences[out++] = g_pending_drain_fences[i];
	}
	g_pending_drain_fence_count = out;
	if (dup) {
		to_put[n_put++] = fence;
	} else {
		if (g_pending_drain_fence_count >= PANTHOR_MAX_PENDING_DRAIN_FENCES) {
			to_put[n_put++] = g_pending_drain_fences[0].fence;
			memmove(&g_pending_drain_fences[0], &g_pending_drain_fences[1],
				(PANTHOR_MAX_PENDING_DRAIN_FENCES - 1u) * sizeof(g_pending_drain_fences[0]));
			g_pending_drain_fence_count = PANTHOR_MAX_PENDING_DRAIN_FENCES - 1u;
		}
		g_pending_drain_fences[g_pending_drain_fence_count].filp = filp;
		g_pending_drain_fences[g_pending_drain_fence_count].fence = fence;
		g_pending_drain_fences[g_pending_drain_fence_count].submit_gen = submit_gen;
		g_pending_drain_fence_count++;
	}
	pthread_mutex_unlock(&g_syncobj_tl_lock);
	for (u32 i = 0; i < n_put; ++i) {
		dma_fence_put(to_put[i]);
	}
}

static void panthor_pending_drain_fence_clear_filp(struct drm_file *filp)
{
	if (!filp)
		return;
	struct dma_fence *to_put[PANTHOR_MAX_PENDING_DRAIN_FENCES];
	u32 n_put = 0u;
	pthread_mutex_lock(&g_syncobj_tl_lock);
	u32 out = 0u;
	for (u32 i = 0; i < g_pending_drain_fence_count; ++i) {
		if (g_pending_drain_fences[i].filp == filp) {
			if (g_pending_drain_fences[i].fence)
				to_put[n_put++] = g_pending_drain_fences[i].fence;
		} else {
			g_pending_drain_fences[out++] = g_pending_drain_fences[i];
		}
	}
	g_pending_drain_fence_count = out;
	pthread_mutex_unlock(&g_syncobj_tl_lock);
	for (u32 i = 0; i < n_put; ++i) {
		dma_fence_put(to_put[i]);
	}
}

/*
 * Drains CPU-side CSF execution for all pending DRM_PANTHOR_GROUP_SUBMIT jobs
 * by waiting directly on their refcounted dma_fence objects WITHOUT waiting on
 * the host Vulkan GPU timeline. Holding dma_fence references directly (instead
 * of drm_syncobj handles) makes the drain immune to PanVK's per-submit staging
 * timeline syncobj transfer + immediate DRM_IOCTL_SYNCOBJ_RESET pattern and to
 * binary semaphore resets during WSI present.
 */
static void panthor_pending_drain_compact_locked(struct dma_fence **to_put, u32 *n_put)
{
	u32 out = 0u;
	for (u32 i = 0; i < g_pending_drain_fence_count; ++i) {
		struct dma_fence *cur = g_pending_drain_fences[i].fence;
		if (!cur || dma_fence_is_signaled(cur)) {
			if (cur && to_put && n_put)
				to_put[(*n_put)++] = cur;
			continue;
		}
		g_pending_drain_fences[out++] = g_pending_drain_fences[i];
	}
	g_pending_drain_fence_count = out;
}

/*
 * Returns the number of distinct unsignaled CS-bearing DRM_PANTHOR_GROUP_SUBMIT
 * generations currently in flight. Used by vulkend's P9.1g single-submit present
 * piggyback to guarantee no subsequent CS submit in the same frame will render
 * into the swapchain image after PRESENT_SRC_KHR + present_sem are emitted.
 */
__attribute__((visibility("default")))
uint32_t panthor_emu_pending_csf_submit_count(void)
{
	struct dma_fence *to_put[PANTHOR_MAX_PENDING_DRAIN_FENCES];
	u32 n_put = 0u;
	u64 gens[PANTHOR_MAX_PENDING_DRAIN_FENCES];
	u32 n_gens = 0u;
	pthread_mutex_lock(&g_syncobj_tl_lock);
	panthor_pending_drain_compact_locked(to_put, &n_put);
	for (u32 i = 0; i < g_pending_drain_fence_count; ++i) {
		const u64 g = g_pending_drain_fences[i].submit_gen;
		bool seen = false;
		for (u32 j = 0; j < n_gens; ++j) {
			if (gens[j] == g) {
				seen = true;
				break;
			}
		}
		if (!seen && n_gens < PANTHOR_MAX_PENDING_DRAIN_FENCES)
			gens[n_gens++] = g;
	}
	pthread_mutex_unlock(&g_syncobj_tl_lock);
	for (u32 i = 0; i < n_put; ++i)
		dma_fence_put(to_put[i]);
	return (uint32_t)n_gens;
}

__attribute__((visibility("default")))
int panthor_emu_drain_csf_cpu(uint64_t timeout_ns)
{
	const uint64_t t_trace0 = nterp_csf_bridge_trace_now_us ? nterp_csf_bridge_trace_now_us() : 0ULL;
	struct dma_fence *snap[PANTHOR_MAX_PENDING_DRAIN_FENCES];
	struct dma_fence *to_put[PANTHOR_MAX_PENDING_DRAIN_FENCES];
	u32 n = 0u;
	u32 n_put = 0u;
	pthread_mutex_lock(&g_syncobj_tl_lock);
	panthor_pending_drain_compact_locked(to_put, &n_put);
	for (u32 i = 0; i < g_pending_drain_fence_count; ++i) {
		struct dma_fence *f = g_pending_drain_fences[i].fence;
		if (f) {
			dma_fence_get(f);
			snap[n++] = f;
		}
	}
	pthread_mutex_unlock(&g_syncobj_tl_lock);
	for (u32 i = 0; i < n_put; ++i)
		dma_fence_put(to_put[i]);

	int overall_rc = 0;
	if (n > 0u) {
		const u64 now_ns = ukshim_ktime_get_ns();
		const u64 deadline_ns =
			(timeout_ns >= (UINT64_MAX - now_ns)) ? UINT64_MAX : (now_ns + timeout_ns);
		const u64 ns_per_jiffy = 1000000000ULL / (u64)HZ;

		for (u32 i = 0; i < n; ++i) {
			struct dma_fence *f = snap[i];
			if (!f || dma_fence_is_signaled(f))
				continue;
			const u64 cur_ns = ukshim_ktime_get_ns();
			if (cur_ns >= deadline_ns) {
				overall_rc = -ETIME;
				break;
			}
			const u64 rem_ns = deadline_ns - cur_ns;
			u64 jiff_u = (rem_ns + ns_per_jiffy - 1ULL) / ns_per_jiffy;
			signed long jiff = (jiff_u >= (u64)MAX_SCHEDULE_TIMEOUT)
						   ? (MAX_SCHEDULE_TIMEOUT - 1L)
						   : (signed long)(jiff_u ? jiff_u : 1ULL);
			signed long wrc = dma_fence_wait_timeout(f, false, jiff);
			if (wrc == 0 && !dma_fence_is_signaled(f)) {
				overall_rc = -ETIME;
				break;
			}
			if (wrc < 0 && overall_rc == 0)
				overall_rc = (int)wrc;
		}

		for (u32 i = 0; i < n; ++i)
			dma_fence_put(snap[i]);

		n_put = 0u;
		pthread_mutex_lock(&g_syncobj_tl_lock);
		panthor_pending_drain_compact_locked(to_put, &n_put);
		pthread_mutex_unlock(&g_syncobj_tl_lock);
		for (u32 i = 0; i < n_put; ++i)
			dma_fence_put(to_put[i]);
	}

	if (t_trace0 && nterp_csf_bridge_trace_slice) {
		const uint64_t t_trace1 = nterp_csf_bridge_trace_now_us();
		if (t_trace1 >= t_trace0) {
			nterp_csf_bridge_trace_slice("drain_csf_cpu", "vgpu.csf", 3u,
						     t_trace0, t_trace1 - t_trace0,
						     "handles", (uint64_t)n,
						     "rc", (uint64_t)(int64_t)overall_rc);
		}
	}
	return overall_rc;
}

static void panthor_syncobj_tl_record_group_submit(struct drm_file *filp,
						   const struct drm_panthor_group_submit *gs)
{
	if (!gs || gs->queue_submits.count == 0 || !gs->queue_submits.array)
		return;
	const bool has_tl_bridge = (nterp_csf_bridge_reserve_pending_timeline != NULL ||
				    nterp_csf_bridge_get_submitted_timeline_value != NULL ||
				    nterp_csf_bridge_submit_async_timeline_fence != NULL);
	size_t q_stride = gs->queue_submits.stride
		? (size_t)gs->queue_submits.stride
		: sizeof(struct drm_panthor_queue_submit);
	const uint8_t *q_base = (const uint8_t *)(uintptr_t)gs->queue_submits.array;
	/* v156 P0 fix (d3d11 flicker): Always record UINT64_MAX at GROUP_SUBMIT ioctl time
	 * so timeline resolution is deferred to panthor_syncobj_wait_host_timeline() AFTER
	 * ukshim_syncobj_wait() confirms async drm_sched/csf_emu finished executing this job.
	 * Eagerly calling reserve_pending_timeline() here raced with async csf_emu, returning
	 * Frame N-1's already-signaled timeline value (causing premature present & flickering).
	 * Deferring to UINT64_MAX also preserves P8.3 VULKEND_LAZY_FLUSH batch coalescing. */
	/* Skip timeline and pending-drain tracking on pure signal-only synchronization
	 * submits (zero CSF instructions across all queues and zero wait syncops, e.g.,
	 * WSI acquire semaphore/fence signaling) so waiting on them never triggers a
	 * spurious vulkend batch flush or pollutes g_pending_drain_syncs[]. */
	bool has_cs_work = false;
	bool has_wait_sync = false;
	for (uint32_t qi = 0; qi < gs->queue_submits.count && (!has_cs_work || !has_wait_sync); qi++) {
		const struct drm_panthor_queue_submit *qs =
			(const struct drm_panthor_queue_submit *)(q_base + (size_t)qi * q_stride);
		if (qs->stream_size > 0u)
			has_cs_work = true;
		if (qs->syncs.count == 0 || !qs->syncs.array || has_wait_sync)
			continue;
		size_t s_stride = qs->syncs.stride
			? (size_t)qs->syncs.stride
			: sizeof(struct drm_panthor_sync_op);
		const uint8_t *s_base = (const uint8_t *)(uintptr_t)qs->syncs.array;
		for (uint32_t si = 0; si < qs->syncs.count; si++) {
			const struct drm_panthor_sync_op *op =
				(const struct drm_panthor_sync_op *)(s_base + (size_t)si * s_stride);
			if ((op->flags & (uint32_t)DRM_PANTHOR_SYNC_OP_SIGNAL) == 0 && op->handle != 0) {
				has_wait_sync = true;
				break;
			}
		}
	}
	if (!has_cs_work && !has_wait_sync)
		return;

	uint64_t host_val = UINT64_MAX;
	bool queried = true;
	u64 submit_gen = 0u;
	if (filp && has_cs_work) {
		pthread_mutex_lock(&g_syncobj_tl_lock);
		submit_gen = g_pending_drain_submit_gen_next++;
		pthread_mutex_unlock(&g_syncobj_tl_lock);
	}
	for (uint32_t qi = 0; qi < gs->queue_submits.count; qi++) {
		const struct drm_panthor_queue_submit *qs =
			(const struct drm_panthor_queue_submit *)(q_base + (size_t)qi * q_stride);
		if (qs->syncs.count == 0 || !qs->syncs.array)
			continue;
		size_t s_stride = qs->syncs.stride
			? (size_t)qs->syncs.stride
			: sizeof(struct drm_panthor_sync_op);
		const uint8_t *s_base = (const uint8_t *)(uintptr_t)qs->syncs.array;
		for (uint32_t si = 0; si < qs->syncs.count; si++) {
			const struct drm_panthor_sync_op *op =
				(const struct drm_panthor_sync_op *)(s_base + (size_t)si * s_stride);
			if ((op->flags & (uint32_t)DRM_PANTHOR_SYNC_OP_SIGNAL) == 0 || op->handle == 0)
				continue;
			(void)queried;
			if (host_val == 0)
				return;
			const bool is_tl = ((op->flags & DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_MASK) ==
					    DRM_PANTHOR_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ);
			uint64_t pt = is_tl ? op->timeline_value : 0ULL;
			if (has_tl_bridge) {
				panthor_syncobj_tl_record(op->handle, pt, host_val);
			}
			/* P9.1g-3: Only CS-bearing GROUP_SUBMITs (has_cs_work) can execute
			 * graphics/compute passes in vulkend; skip !has_cs_work wait-only
			 * submits (e.g. WSI present render_sem barrier submits) so drain_csf_cpu
			 * never stalls waiting for an extra empty vgpu scheduler round-trip. */
			if (filp && has_cs_work) {
				struct dma_fence *drain_f = NULL;
				if (drm_syncobj_find_fence(filp, op->handle, pt, 0u, &drain_f) == 0 && drain_f) {
					panthor_pending_drain_fence_record(filp, drain_f, submit_gen);
				}
			}
		}
	}
}

static int panthor_syncobj_wait_host_timeline(const u32 *handles, const u64 *points,
					      u32 count, s64 timeout_nsec, u32 flags,
					      uint64_t *out_target_tl)
{
	if (out_target_tl) *out_target_tl = 0;
	if (!nterp_csf_bridge_wait_timeline_value || !handles || count == 0)
		return 0;
#ifdef DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE
	if ((flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE) != 0u)
		return 0;
#endif
	const bool wait_all = (count == 1u) || ((flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL) != 0u);
	uint64_t target_host_val = 0;
	if (wait_all) {
		for (u32 i = 0; i < count; i++) {
			uint64_t hv = panthor_syncobj_tl_lookup(handles[i], points ? points[i] : 0ULL);
			if (hv > target_host_val)
				target_host_val = hv;
		}
	} else {
		uint64_t min_hv = UINT64_MAX;
		bool any_unresolved = false;
		for (u32 i = 0; i < count; i++) {
			uint64_t hv = panthor_syncobj_tl_lookup(handles[i], points ? points[i] : 0ULL);
			if (hv == 0) {
				min_hv = 0;
				any_unresolved = false;
				break;
			}
			if (hv == UINT64_MAX) {
				any_unresolved = true;
			} else if (hv < min_hv) {
				min_hv = hv;
			}
		}
		target_host_val = (min_hv == UINT64_MAX) ? (any_unresolved ? UINT64_MAX : 0ULL) : min_hv;
	}
	if (target_host_val == UINT64_MAX) {
		uint64_t resolved_val = 0;
		if (nterp_csf_bridge_submit_async_timeline_fence &&
		    nterp_csf_bridge_submit_async_timeline_fence(&resolved_val) == 0) {
			target_host_val = resolved_val;
		} else if (nterp_csf_bridge_get_submitted_timeline_value) {
			target_host_val = nterp_csf_bridge_get_submitted_timeline_value();
		} else {
			target_host_val = 0;
		}
		if (target_host_val > 0 && target_host_val != UINT64_MAX) {
			for (u32 i = 0; i < count; i++) {
				panthor_syncobj_tl_resolve(handles[i], points ? points[i] : 0ULL, target_host_val);
			}
		}
	}
	if (out_target_tl) *out_target_tl = target_host_val;
	if (target_host_val == 0)
		return 0;

	uint64_t rel_ns = 0;
	if (timeout_nsec <= 0) {
		rel_ns = 0;
	} else if (timeout_nsec >= INT64_MAX - 1000000LL) {
		rel_ns = UINT64_MAX;
	} else {
		struct timespec ts;
		if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
			uint64_t now_ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
			rel_ns = ((uint64_t)timeout_nsec > now_ns) ? ((uint64_t)timeout_nsec - now_ns) : 0ULL;
		} else {
			rel_ns = UINT64_MAX;
		}
	}
	int wrc = nterp_csf_bridge_wait_timeline_value(target_host_val, rel_ns);
	if (wrc == 1)
		return -ETIME;
	return 0;
}

static uint64_t panthor_bo_gen_lookup_va_by_handle(uint32_t handle)
{
	uint64_t va = 0;
	pthread_mutex_lock(&g_bo_gen_lock);
	for (int i = 0; i < PANTHOR_BO_GEN_SLOTS; i++) {
		if (g_bo_gen_slots[i].in_use && g_bo_gen_slots[i].handle == handle && g_bo_gen_slots[i].va_start != 0) {
			va = g_bo_gen_slots[i].va_start;
			break;
		}
	}
	pthread_mutex_unlock(&g_bo_gen_lock);
	return va;
}

extern int panthor_get_mmu_mode(void) __attribute__((weak));

static void panthor_bo_gen_mark_prime_exported(uint32_t handle)
{
	if (handle == 0)
		return;
	uint64_t flush_va0 = 0, flush_va1 = 0;
	pthread_mutex_lock(&g_bo_gen_lock);
	int free_idx = -1;
	for (int i = 0; i < PANTHOR_BO_GEN_SLOTS; i++) {
		if (g_bo_gen_slots[i].in_use && g_bo_gen_slots[i].handle == handle) {
			if (!g_bo_gen_slots[i].is_prime_exported) {
				g_bo_gen_slots[i].is_prime_exported = true;
				__atomic_fetch_add(&g_prime_export_gen, 1, __ATOMIC_RELEASE);
				__atomic_fetch_add(&g_prime_exported_count, 1, __ATOMIC_RELEASE);
				if (g_bo_gen_slots[i].va_end > g_bo_gen_slots[i].va_start) {
					flush_va0 = g_bo_gen_slots[i].va_start;
					flush_va1 = g_bo_gen_slots[i].va_end;
				}
			}
			pthread_mutex_unlock(&g_bo_gen_lock);
			if (flush_va1 > flush_va0 && nterp_csf_bridge_flush_va_range)
				nterp_csf_bridge_flush_va_range(flush_va0, (size_t)(flush_va1 - flush_va0));
			return;
		}
		if (!g_bo_gen_slots[i].in_use && free_idx < 0)
			free_idx = i;
	}
	if (free_idx >= 0) {
		g_bo_gen_slots[free_idx].in_use = true;
		g_bo_gen_slots[free_idx].handle = handle;
		g_bo_gen_slots[free_idx].va_start = 0;
		g_bo_gen_slots[free_idx].va_end = 0;
		g_bo_gen_slots[free_idx].write_gen = 1;
		g_bo_gen_slots[free_idx].no_mmap = false;
		g_bo_gen_slots[free_idx].ever_mmapped = true;
		g_bo_gen_slots[free_idx].is_prime_exported = true;
		__atomic_fetch_add(&g_prime_export_gen, 1, __ATOMIC_RELEASE);
				__atomic_fetch_add(&g_prime_exported_count, 1, __ATOMIC_RELEASE);
	}
	pthread_mutex_unlock(&g_bo_gen_lock);
}

static int panthor_resolve_vm_as_locked(struct drm_file *filp, uint32_t vm_id)
{
	if (!filp || !filp->driver_priv || vm_id == 0)
		return -1;
	struct panthor_file *pfile = (struct panthor_file *)filp->driver_priv;
	if (!pfile->vms)
		return -1;
	struct panthor_vm *vm = panthor_vm_pool_get_vm(pfile->vms, vm_id);
	if (!vm)
		return -1;
	int as_nr = panthor_vm_as(vm);
	panthor_vm_put(vm);
	return as_nr;
}

static void panthor_bo_gen_flush_vm_bind_unmaps(struct drm_file *filp,
						const struct drm_panthor_vm_bind *vb)
{
	if (!vb || vb->ops.count == 0 || !vb->ops.array)
		return;
	if (!nterp_csf_bridge_flush_va_range && !nterp_csf_bridge_notify_va_unmap)
		return;
	const int as_nr = panthor_resolve_vm_as_locked(filp, vb->vm_id);
	size_t stride = vb->ops.stride ? (size_t)vb->ops.stride : sizeof(struct drm_panthor_vm_bind_op);
	const uint8_t *base = (const uint8_t *)(uintptr_t)vb->ops.array;
	/* v232 S4B.2: In PANTHOR_MMU_MODE=relaxed (1), skip the synchronous pre-unmap
	 * flush_va_range() GPU drain + D2H readback so notify_va_unmap() can execute
	 * its Sprint 2 S2.4/S2.5 zero-wait discard-on-unmap + epoch-deferred retirement. */
	const bool relaxed_mmu = (panthor_get_mmu_mode != NULL && panthor_get_mmu_mode() == 1);
	for (uint32_t k = 0; k < vb->ops.count; k++) {
		const struct drm_panthor_vm_bind_op *op =
			(const struct drm_panthor_vm_bind_op *)(base + (size_t)k * stride);
		if (op->bo_handle == 0 && op->size > 0) {
			if (!relaxed_mmu && nterp_csf_bridge_flush_va_range)
				nterp_csf_bridge_flush_va_range(op->va, (size_t)op->size);
			if (nterp_csf_bridge_notify_va_unmap)
				nterp_csf_bridge_notify_va_unmap((as_nr >= 0) ? (uint32_t)as_nr : UINT32_MAX,
								 op->va, (size_t)op->size);
		}
	}
}

static void panthor_bo_gen_flush_bo_sync(const struct drm_panthor_bo_sync *bs)
{
	if (!bs || bs->ops.count == 0 || !bs->ops.array) {
		if (nterp_csf_bridge_flush_pending) nterp_csf_bridge_flush_pending();
		return;
	}
	if (!nterp_csf_bridge_flush_va_range) {
		if (nterp_csf_bridge_flush_pending) nterp_csf_bridge_flush_pending();
		return;
	}
	size_t stride = bs->ops.stride ? (size_t)bs->ops.stride : sizeof(struct drm_panthor_bo_sync_op);
	const uint8_t *base = (const uint8_t *)(uintptr_t)bs->ops.array;
	for (uint32_t k = 0; k < bs->ops.count; k++) {
		const struct drm_panthor_bo_sync_op *op =
			(const struct drm_panthor_bo_sync_op *)(base + (size_t)k * stride);
		uint64_t va0 = 0, va1 = 0;
		bool found = false;
		pthread_mutex_lock(&g_bo_gen_lock);
		for (int i = 0; i < PANTHOR_BO_GEN_SLOTS; i++) {
			if (g_bo_gen_slots[i].in_use && g_bo_gen_slots[i].handle == op->handle) {
				va0 = g_bo_gen_slots[i].va_start;
				va1 = g_bo_gen_slots[i].va_end;
				found = (va1 > va0);
				break;
			}
		}
		pthread_mutex_unlock(&g_bo_gen_lock);
		if (found) {
			uint64_t flush_va = va0 + op->offset;
			size_t flush_sz = (op->size > 0) ? (size_t)op->size : (size_t)(va1 - va0);
			nterp_csf_bridge_flush_va_range(flush_va, flush_sz);
		} else if (nterp_csf_bridge_flush_pending) {
			nterp_csf_bridge_flush_pending();
		}
	}
}

static int panthor_bo_gen_flush_prime_exported(uint64_t waited_tl)
{
	if (!nterp_csf_bridge_flush_va_range && !nterp_csf_bridge_flush_va_range_up_to_tl)
		return 0;
	if (__atomic_load_n(&g_prime_exported_count, __ATOMIC_ACQUIRE) == 0)
		return 0;
	{
		const char *wn = getenv("WSI_NOOP_EXPORT_DMABUF");
		if (wn && wn[0] == '1')
			return 0;
	}
	const uint64_t cur_export_gen = __atomic_load_n(&g_prime_export_gen, __ATOMIC_ACQUIRE);
	if (waited_tl > 0 &&
	    cur_export_gen == __atomic_load_n(&g_last_prime_flushed_export_gen, __ATOMIC_ACQUIRE) &&
	    waited_tl <= __atomic_load_n(&g_last_prime_flushed_tl, __ATOMIC_ACQUIRE)) {
		return 0;
	}
	uint64_t vas[64];
	size_t sizes[64];
	int n = 0;
	pthread_mutex_lock(&g_bo_gen_lock);
	for (int i = 0; i < PANTHOR_BO_GEN_SLOTS && n < 64; i++) {
		if (g_bo_gen_slots[i].in_use && g_bo_gen_slots[i].is_prime_exported &&
		    g_bo_gen_slots[i].va_end > g_bo_gen_slots[i].va_start) {
			vas[n] = g_bo_gen_slots[i].va_start;
			sizes[n] = (size_t)(g_bo_gen_slots[i].va_end - g_bo_gen_slots[i].va_start);
			n++;
		}
	}
	pthread_mutex_unlock(&g_bo_gen_lock);
	for (int i = 0; i < n; i++) {
		if (waited_tl > 0 && nterp_csf_bridge_flush_va_range_up_to_tl)
			nterp_csf_bridge_flush_va_range_up_to_tl(vas[i], sizes[i], waited_tl);
		else if (nterp_csf_bridge_flush_va_range)
			nterp_csf_bridge_flush_va_range(vas[i], sizes[i]);
	}
	if (waited_tl > 0 && n > 0) {
		uint64_t prev_tl = __atomic_load_n(&g_last_prime_flushed_tl, __ATOMIC_RELAXED);
		while (waited_tl > prev_tl &&
		       !__atomic_compare_exchange_n(&g_last_prime_flushed_tl, &prev_tl, waited_tl,
						    true, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
		}
		__atomic_store_n(&g_last_prime_flushed_export_gen, cur_export_gen, __ATOMIC_RELEASE);
	}
	return n;
}

static void panthor_bo_gen_register_create(uint32_t handle, bool no_mmap)
{
	if (handle == 0)
		return;
	pthread_mutex_lock(&g_bo_gen_lock);
	int free_idx = -1;
	for (int i = 0; i < PANTHOR_BO_GEN_SLOTS; i++) {
		if (g_bo_gen_slots[i].in_use && g_bo_gen_slots[i].handle == handle) {
			g_bo_gen_slots[i].no_mmap = no_mmap;
			g_bo_gen_slots[i].ever_mmapped = false;
			g_bo_gen_slots[i].write_gen++;
			pthread_mutex_unlock(&g_bo_gen_lock);
			return;
		}
		if (!g_bo_gen_slots[i].in_use && free_idx < 0)
			free_idx = i;
	}
	if (free_idx >= 0) {
		g_bo_gen_slots[free_idx].in_use = true;
		g_bo_gen_slots[free_idx].handle = handle;
		g_bo_gen_slots[free_idx].va_start = 0;
		g_bo_gen_slots[free_idx].va_end = 0;
		g_bo_gen_slots[free_idx].write_gen = 1;
		g_bo_gen_slots[free_idx].no_mmap = no_mmap;
		g_bo_gen_slots[free_idx].ever_mmapped = false;
		g_bo_gen_slots[free_idx].is_prime_exported = false;
	}
	pthread_mutex_unlock(&g_bo_gen_lock);
}

static void panthor_bo_gen_mark_mmapped(uint32_t handle)
{
	if (handle == 0)
		return;
	uint64_t flush_va0 = 0, flush_va1 = 0;
	pthread_mutex_lock(&g_bo_gen_lock);
	for (int i = 0; i < PANTHOR_BO_GEN_SLOTS; i++) {
		if (g_bo_gen_slots[i].in_use && g_bo_gen_slots[i].handle == handle) {
			if (!g_bo_gen_slots[i].ever_mmapped &&
			    g_bo_gen_slots[i].va_end > g_bo_gen_slots[i].va_start) {
				flush_va0 = g_bo_gen_slots[i].va_start;
				flush_va1 = g_bo_gen_slots[i].va_end;
			}
			g_bo_gen_slots[i].ever_mmapped = true;
			g_bo_gen_slots[i].write_gen++;
			break;
		}
	}
	pthread_mutex_unlock(&g_bo_gen_lock);
	/* v232 S4B.1: Materialize any lazily-skipped D2H surface writeback before CPU mmap reads it. */
	if (flush_va1 > flush_va0 && nterp_csf_bridge_flush_va_range)
		nterp_csf_bridge_flush_va_range(flush_va0, (size_t)(flush_va1 - flush_va0));
}

static void panthor_bo_gen_on_vm_bind(const struct drm_panthor_vm_bind *vb)
{
	if (!vb || vb->ops.count == 0 || !vb->ops.array) {
		__atomic_fetch_add(&g_panthor_bo_write_gen, 1, __ATOMIC_RELEASE);
		return;
	}
	size_t stride = vb->ops.stride ? (size_t)vb->ops.stride : sizeof(struct drm_panthor_vm_bind_op);
	const uint8_t *base = (const uint8_t *)(uintptr_t)vb->ops.array;
	pthread_mutex_lock(&g_bo_gen_lock);
	for (uint32_t k = 0; k < vb->ops.count; k++) {
		const struct drm_panthor_vm_bind_op *op =
			(const struct drm_panthor_vm_bind_op *)(base + (size_t)k * stride);
		if (op->size == 0)
			continue;
		uint64_t va0 = op->va;
		uint64_t va1 = op->va + op->size;
		if (op->bo_handle != 0) {
			int found = -1, free_idx = -1;
			for (int i = 0; i < PANTHOR_BO_GEN_SLOTS; i++) {
				if (g_bo_gen_slots[i].in_use && g_bo_gen_slots[i].handle == op->bo_handle) {
					found = i;
					break;
				}
				if (!g_bo_gen_slots[i].in_use && free_idx < 0)
					free_idx = i;
			}
			int idx = (found >= 0) ? found : free_idx;
			if (idx >= 0) {
				g_bo_gen_slots[idx].in_use = true;
				g_bo_gen_slots[idx].handle = op->bo_handle;
				g_bo_gen_slots[idx].va_start = va0;
				g_bo_gen_slots[idx].va_end = va1;
				g_bo_gen_slots[idx].write_gen++;
			}
			__atomic_store_n(&g_last_vm_bind_va, va0, __ATOMIC_RELEASE);
		} else {
			/* UNMAP: bump & clear overlapping entries */
			for (int i = 0; i < PANTHOR_BO_GEN_SLOTS; i++) {
				if (!g_bo_gen_slots[i].in_use || g_bo_gen_slots[i].va_end == 0)
					continue;
				if (va0 < g_bo_gen_slots[i].va_end && va1 > g_bo_gen_slots[i].va_start) {
					g_bo_gen_slots[i].write_gen++;
					g_bo_gen_slots[i].va_start = 0;
					g_bo_gen_slots[i].va_end = 0;
					if (g_bo_gen_slots[i].is_prime_exported) {
						g_bo_gen_slots[i].is_prime_exported = false;
						__atomic_fetch_sub(&g_prime_exported_count, 1, __ATOMIC_RELEASE);
					}
				}
			}
		}
	}
	pthread_mutex_unlock(&g_bo_gen_lock);
}

static void panthor_bo_gen_on_gem_close(uint32_t handle)
{
	if (handle == 0)
		return;
	uint64_t va0 = 0, va1 = 0;
	pthread_mutex_lock(&g_bo_gen_lock);
	for (int i = 0; i < PANTHOR_BO_GEN_SLOTS; i++) {
		if (g_bo_gen_slots[i].in_use && g_bo_gen_slots[i].handle == handle) {
			if (g_bo_gen_slots[i].va_end > g_bo_gen_slots[i].va_start) {
				va0 = g_bo_gen_slots[i].va_start;
				va1 = g_bo_gen_slots[i].va_end;
			}
			if (g_bo_gen_slots[i].is_prime_exported) {
				g_bo_gen_slots[i].is_prime_exported = false;
				__atomic_fetch_sub(&g_prime_exported_count, 1, __ATOMIC_RELEASE);
			}
			g_bo_gen_slots[i].in_use = false;
			g_bo_gen_slots[i].handle = 0;
			g_bo_gen_slots[i].va_start = 0;
			g_bo_gen_slots[i].va_end = 0;
			g_bo_gen_slots[i].write_gen++;
			break;
		}
	}
	pthread_mutex_unlock(&g_bo_gen_lock);
	if (va1 > va0 && nterp_csf_bridge_notify_va_unmap) {
		nterp_csf_bridge_notify_va_unmap(UINT32_MAX, va0, (size_t)(va1 - va0));
	}
}

__attribute__((visibility("default")))
uint64_t panthor_emu_get_last_vm_bind_va(void)
{
	return __atomic_load_n(&g_last_vm_bind_va, __ATOMIC_ACQUIRE);
}

__attribute__((visibility("default")))
int panthor_emu_va_is_prime_exported(uint64_t guest_va)
{
	if (guest_va == 0 || __atomic_load_n(&g_prime_exported_count, __ATOMIC_ACQUIRE) == 0)
		return 0;
	int found = 0;
	pthread_mutex_lock(&g_bo_gen_lock);
	for (int i = 0; i < PANTHOR_BO_GEN_SLOTS; i++) {
		if (g_bo_gen_slots[i].in_use && g_bo_gen_slots[i].is_prime_exported &&
		    guest_va >= g_bo_gen_slots[i].va_start && guest_va < g_bo_gen_slots[i].va_end) {
			found = 1;
			break;
		}
	}
	pthread_mutex_unlock(&g_bo_gen_lock);
	return found;
}

static void panthor_bo_gen_on_bo_sync(const struct drm_panthor_bo_sync *bs)
{
	if (!bs || bs->ops.count == 0 || !bs->ops.array) {
		__atomic_fetch_add(&g_panthor_bo_write_gen, 1, __ATOMIC_RELEASE);
		return;
	}
	size_t stride = bs->ops.stride ? (size_t)bs->ops.stride : sizeof(struct drm_panthor_bo_sync_op);
	const uint8_t *base = (const uint8_t *)(uintptr_t)bs->ops.array;
	pthread_mutex_lock(&g_bo_gen_lock);
	for (uint32_t k = 0; k < bs->ops.count; k++) {
		const struct drm_panthor_bo_sync_op *op =
			(const struct drm_panthor_bo_sync_op *)(base + (size_t)k * stride);
		for (int i = 0; i < PANTHOR_BO_GEN_SLOTS; i++) {
			if (g_bo_gen_slots[i].in_use && g_bo_gen_slots[i].handle == op->handle) {
				g_bo_gen_slots[i].write_gen++;
				break;
			}
		}
	}
	pthread_mutex_unlock(&g_bo_gen_lock);
}

uint64_t panthor_emu_get_bo_write_gen(void)
{
	return __atomic_load_n(&g_panthor_bo_write_gen, __ATOMIC_ACQUIRE);
}

bool panthor_emu_lookup_bo_gen(uint64_t gpu_va, size_t len, uint64_t *out_gen, bool *out_no_mmap)
{
	if (!out_gen || len == 0)
		return false;
	uint64_t va_end = gpu_va + (uint64_t)len;
	pthread_mutex_lock(&g_bo_gen_lock);
	for (int i = 0; i < PANTHOR_BO_GEN_SLOTS; i++) {
		if (!g_bo_gen_slots[i].in_use || g_bo_gen_slots[i].va_end == 0)
			continue;
		if (gpu_va >= g_bo_gen_slots[i].va_start && va_end <= g_bo_gen_slots[i].va_end) {
			uint64_t g = g_bo_gen_slots[i].write_gen;
			bool nm = !g_bo_gen_slots[i].is_prime_exported &&
				  (g_bo_gen_slots[i].no_mmap || !g_bo_gen_slots[i].ever_mmapped);
			pthread_mutex_unlock(&g_bo_gen_lock);
			if (!nm)
				g ^= (__atomic_load_n(&g_panthor_bo_write_gen, __ATOMIC_ACQUIRE) << 32);
			*out_gen = g ? g : 1ULL;
			if (out_no_mmap) *out_no_mmap = nm;
			return true;
		}
	}
	pthread_mutex_unlock(&g_bo_gen_lock);
	uint64_t fallback = __atomic_load_n(&g_panthor_bo_write_gen, __ATOMIC_ACQUIRE);
	*out_gen = fallback;
	if (out_no_mmap) *out_no_mmap = false;
	return (fallback != 0);
}
static struct emu_state g_emu = {
	.lock = PTHREAD_MUTEX_INITIALIZER,
	.next_client_id = 1,
};

static void panthor_gpu_pt_sync_vm_bind_maps(struct drm_file *filp,
                                             const struct drm_panthor_vm_bind *vb)
{
	if (!filp || !vb || vb->ops.count == 0 || !vb->ops.array || !nterp_csf_bridge_notify_va_map)
		return;
	pthread_mutex_lock(&g_emu.lock);
	const int as_nr = panthor_resolve_vm_as_locked(filp, vb->vm_id);
	pthread_mutex_unlock(&g_emu.lock);
	/* Pre-GROUP_CREATE VM_BIND (vm->as.id == -1): skip direct gpu_pts_ map here;
	 * panthor_vgpu replays the VM's LPAE page tables into gpu_pts_[as_nr] on
	 * AS_COMMAND_UPDATE when panthor_vm_active() binds this VM to an AS slot. */
	if (as_nr < 0)
		return;
	size_t stride = vb->ops.stride ? (size_t)vb->ops.stride : sizeof(struct drm_panthor_vm_bind_op);
	const uint8_t *base = (const uint8_t *)(uintptr_t)vb->ops.array;
	for (uint32_t k = 0; k < vb->ops.count; k++) {
		const struct drm_panthor_vm_bind_op *op =
			(const struct drm_panthor_vm_bind_op *)(base + (size_t)k * stride);
		if (op->bo_handle == 0 || op->size == 0)
			continue;
		void *host_va = NULL;
		size_t bo_sz = 0;
		int got_backing = -1;
		pthread_mutex_lock(&g_emu.lock);
		struct drm_gem_object *obj = drm_gem_object_lookup(filp, op->bo_handle);
		if (obj) {
			got_backing = ukshim_drm_gem_get_backing(obj, NULL, &host_va, NULL, &bo_sz);
			drm_gem_object_put(obj);
		}
		pthread_mutex_unlock(&g_emu.lock);
		if (got_backing == 0 && host_va && op->bo_offset <= bo_sz &&
		    op->size <= (uint64_t)(bo_sz - (size_t)op->bo_offset)) {
			uint32_t perm = 1u; /* VULKEND_ACCESS_READ */
			if ((op->flags & DRM_PANTHOR_VM_BIND_OP_MAP_READONLY) == 0u)
				perm |= 2u; /* VULKEND_ACCESS_WRITE */
			if ((op->flags & DRM_PANTHOR_VM_BIND_OP_MAP_NOEXEC) == 0u)
				perm |= 4u; /* VULKEND_ACCESS_EXEC */
			nterp_csf_bridge_notify_va_map((uint32_t)as_nr, op->va,
			                               (uint8_t *)host_va + (size_t)op->bo_offset,
			                               (size_t)op->size, perm);
		}
	}
}

static void emu_shader_exec_cb(const struct valhall_shader_desc *spd)
{
	if (!spd)
		return;
	panthor_emu_shader_hook_fn fn = g_emu.shader_hook;
	void *ud = g_emu.shader_hook_ud;
	if (fn) {
		struct panthor_emu_shader_event ev;
		memset(&ev, 0, sizeof(ev));
		ev.opcode = spd->flags;
		ev.shader_va = spd->shader_va;
		ev.resources_va = spd->resources_va;
		ev.workgroup_x = spd->workgroup_x;
		ev.workgroup_y = spd->workgroup_y;
		ev.workgroup_z = spd->workgroup_z;
		fn(&ev, ud);
	}
}

static int emu_ensure_booted_locked(void)
{
	if (g_emu.booted)
		return 0;

	const char *fw_dir = g_emu.fw_dir[0] ? g_emu.fw_dir : getenv("PANTHOR_EMU_FW_DIR");
#ifdef PANTHOR_DEFAULT_FW_DIR
	if (!fw_dir || !fw_dir[0])
		fw_dir = PANTHOR_DEFAULT_FW_DIR;
#endif
	if (!fw_dir || !fw_dir[0])
		fw_dir = "./firmware";

	const char *trace_path = g_emu.trace_path[0] ? g_emu.trace_path : getenv("PANTHOR_EMU_TRACE_JSONL");
	if (trace_path && trace_path[0])
		g_emu.rec = mali_equiv_recorder_create(trace_path);

	enum panthor_hw_profile prof = PANTHOR_PROFILE_HUSKY_G715;
	const char *env_arch = getenv("PANTHOR_GPU_ARCH");
	if (!env_arch || !env_arch[0])
		env_arch = getenv("PANTHOR_EMU_PROFILE");
	if (env_arch && env_arch[0]) {
		if (strcasecmp(env_arch, "g610") == 0 || strcasecmp(env_arch, "v10") == 0)
			prof = PANTHOR_PROFILE_RK3588_G610;
		else if (strcasecmp(env_arch, "g715") == 0 || strcasecmp(env_arch, "v11") == 0)
			prof = PANTHOR_PROFILE_HUSKY_G715;
		else if (strcasecmp(env_arch, "g720") == 0 || strcasecmp(env_arch, "v12") == 0)
			prof = PANTHOR_PROFILE_G720_V12;
		else if (strcasecmp(env_arch, "g725") == 0 || strcasecmp(env_arch, "v13") == 0)
			prof = PANTHOR_PROFILE_G725_V13;
	}

	g_emu.vgpu = panthor_vgpu_create(prof, fw_dir,
					 g_emu.rec ? mali_equiv_recorder_sink(g_emu.rec) : NULL);
	if (!g_emu.vgpu)
		return -ENOMEM;

	panthor_vgpu_set_shader_executor(g_emu.vgpu, emu_shader_exec_cb);
	panthor_host_abi_set(panthor_vgpu_get_abi(g_emu.vgpu));

	extern struct workqueue_struct *panthor_cleanup_wq;
	(void)panthor_cleanup_wq;
	int ret = ukshim_run_panthor_module_init();
	if (ret != 0)
		return ret;

	struct platform_driver *pdrv = ukshim_get_registered_platform_driver();
	if (!pdrv || !pdrv->probe)
		return -ENODEV;

	memset(&g_emu.pdev, 0, sizeof(g_emu.pdev));
	g_emu.pdev.name = "panthor-emu";
	g_emu.pdev.dev.name = "panthor-emu";

	ret = pdrv->probe(&g_emu.pdev);
	if (ret != 0)
		return ret;

	g_emu.ptdev = (struct panthor_device *)platform_get_drvdata(&g_emu.pdev);
	if (!g_emu.ptdev || !g_emu.ptdev->base.driver)
		return -ENODEV;

	/* Shared 4 KiB page for DRM_PANTHOR_USER_FLUSH_ID_MMIO_OFFSET */
	g_emu.flush_id_page = mmap(NULL, PAGE_SIZE, PROT_READ | PROT_WRITE,
				   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (g_emu.flush_id_page != MAP_FAILED)
		*(uint32_t *)g_emu.flush_id_page = 1U;
	else
		g_emu.flush_id_page = NULL;

	g_emu.dummy_mmio_page = mmap(NULL, PAGE_SIZE, PROT_READ | PROT_WRITE,
				     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (g_emu.dummy_mmio_page == MAP_FAILED)
		g_emu.dummy_mmio_page = NULL;

	g_emu.booted = true;
	return 0;
}

static struct emu_file_slot *find_fd_locked(int fd)
{
	if (fd < EMU_FD_BASE || fd >= EMU_FD_BASE + EMU_MAX_FDS)
		return NULL;
	struct emu_file_slot *s = &g_emu.files[fd - EMU_FD_BASE];
	return s->in_use ? s : NULL;
}

void panthor_emu_set_firmware_dir(const char *dir)
{
	pthread_mutex_lock(&g_emu.lock);
	if (dir)
		snprintf(g_emu.fw_dir, sizeof(g_emu.fw_dir), "%s", dir);
	else
		g_emu.fw_dir[0] = '\0';
	pthread_mutex_unlock(&g_emu.lock);
}

void panthor_emu_set_trace_path(const char *jsonl_path)
{
	pthread_mutex_lock(&g_emu.lock);
	if (jsonl_path)
		snprintf(g_emu.trace_path, sizeof(g_emu.trace_path), "%s", jsonl_path);
	else
		g_emu.trace_path[0] = '\0';
	pthread_mutex_unlock(&g_emu.lock);
}

void panthor_emu_set_shader_hook(panthor_emu_shader_hook_fn fn, void *user_data)
{
	pthread_mutex_lock(&g_emu.lock);
	g_emu.shader_hook = fn;
	g_emu.shader_hook_ud = user_data;
	pthread_mutex_unlock(&g_emu.lock);
}

int panthor_emu_is_panthor_fd(int fd)
{
	/* Lock-free fast reject for non-Panthor FDs to avoid re-entrancy during boot/memfd mmap. */
	if (fd < EMU_FD_BASE || fd >= EMU_FD_BASE + EMU_MAX_FDS)
		return 0;
	return __atomic_load_n(&g_emu.files[fd - EMU_FD_BASE].in_use, __ATOMIC_ACQUIRE) ? 1 : 0;
}

int panthor_emu_open_drm(const char *path, int flags, unsigned int mode)
{
	(void)path; (void)flags; (void)mode;
	pthread_mutex_lock(&g_emu.lock);
	g_emu.stats.open_calls++;

	int ret = emu_ensure_booted_locked();
	if (ret != 0) {
		pthread_mutex_unlock(&g_emu.lock);
		errno = -ret;
		return -1;
	}

	int slot_idx = -1;
	for (int i = 0; i < EMU_MAX_FDS; i++) {
		if (!g_emu.files[i].in_use) {
			slot_idx = i;
			break;
		}
	}
	if (slot_idx < 0) {
		pthread_mutex_unlock(&g_emu.lock);
		errno = EMFILE;
		return -1;
	}

	struct emu_file_slot *slot = &g_emu.files[slot_idx];
	memset(slot, 0, sizeof(*slot));
	slot->in_use = true;
	slot->fd = EMU_FD_BASE + slot_idx;
	slot->refcount = 1;
	slot->user_mmio_offset = DRM_PANTHOR_USER_MMIO_OFFSET_64BIT;
	ukshim_drm_file_init(&slot->drm_file, &g_emu.ptdev->base, g_emu.next_client_id++);

	ret = g_emu.ptdev->base.driver->open(&g_emu.ptdev->base, &slot->drm_file);
	if (ret != 0) {
		ukshim_drm_file_fini(&slot->drm_file);
		slot->in_use = false;
		pthread_mutex_unlock(&g_emu.lock);
		errno = -ret;
		return -1;
	}

	int fd = slot->fd;
	pthread_mutex_unlock(&g_emu.lock);
	return fd;
}

int panthor_emu_dup_drm(int fd)
{
	pthread_mutex_lock(&g_emu.lock);
	struct emu_file_slot *slot = find_fd_locked(fd);
	if (!slot) {
		pthread_mutex_unlock(&g_emu.lock);
		errno = EBADF;
		return -1;
	}
	slot->refcount++;
	g_emu.stats.dup_calls++;
	pthread_mutex_unlock(&g_emu.lock);
	return fd;
}

int panthor_emu_close_drm(int fd)
{
	pthread_mutex_lock(&g_emu.lock);
	struct emu_file_slot *slot = find_fd_locked(fd);
	if (!slot) {
		pthread_mutex_unlock(&g_emu.lock);
		errno = EBADF;
		return -1;
	}
	g_emu.stats.close_calls++;
	slot->refcount--;
	if (slot->refcount <= 0) {
		panthor_pending_drain_fence_clear_filp(&slot->drm_file);
		if (g_emu.ptdev && g_emu.ptdev->base.driver && g_emu.ptdev->base.driver->postclose)
			g_emu.ptdev->base.driver->postclose(&g_emu.ptdev->base, &slot->drm_file);
		ukshim_drm_file_fini(&slot->drm_file);
		slot->in_use = false;
	}
	pthread_mutex_unlock(&g_emu.lock);
	return 0;
}

int panthor_emu_fstat_drm(int fd, void *statbuf)
{
	pthread_mutex_lock(&g_emu.lock);
	struct emu_file_slot *slot = find_fd_locked(fd);
	pthread_mutex_unlock(&g_emu.lock);
	if (!slot || !statbuf) {
		errno = EBADF;
		return -1;
	}
	struct stat *st = (struct stat *)statbuf;
	memset(st, 0, sizeof(*st));
	st->st_mode = S_IFCHR | 0666;
	st->st_rdev = makedev(226, 128);
	st->st_dev = makedev(0, 5);
	st->st_ino = 128;
	return 0;
}

static int handle_drm_version(struct drm_version *v)
{
	const char *name = "panthor";
	const char *date = "20260101";
	const char *desc = "Panthor DRM (Lifted Upstream Kernel)";
	v->version_major = 1;
	v->version_minor = 9;
	v->version_patchlevel = 0;
	if (v->name && v->name_len > 0)
		strncpy(v->name, name, v->name_len);
	v->name_len = strlen(name);
	if (v->date && v->date_len > 0)
		strncpy(v->date, date, v->date_len);
	v->date_len = strlen(date);
	if (v->desc && v->desc_len > 0)
		strncpy(v->desc, desc, v->desc_len);
	v->desc_len = strlen(desc);
	return 0;
}

static int handle_drm_get_cap(struct drm_get_cap *c)
{
	switch (c->capability) {
	case DRM_CAP_PRIME:
		c->value = getenv("PANTHOR_EMU_DISABLE_PRIME") ? 0 : (DRM_PRIME_CAP_IMPORT | DRM_PRIME_CAP_EXPORT);
		return 0;
	case DRM_CAP_SYNCOBJ:
	case DRM_CAP_SYNCOBJ_TIMELINE:
	case DRM_CAP_DUMB_BUFFER:
	case DRM_CAP_TIMESTAMP_MONOTONIC:
		c->value = 1;
		return 0;
	default:
		c->value = 0;
		return 0;
	}
}


static enum mali_emu_log_cat classify_drm_ioctl_cat(unsigned int nr)
{
	switch (nr) {
	case DRM_CORE_IOCTL_NR_SYNCOBJ_CREATE:
	case DRM_CORE_IOCTL_NR_SYNCOBJ_DESTROY:
	case DRM_CORE_IOCTL_NR_SYNCOBJ_HANDLE_TO_FD:
	case DRM_CORE_IOCTL_NR_SYNCOBJ_FD_TO_HANDLE:
	case DRM_CORE_IOCTL_NR_SYNCOBJ_WAIT:
	case DRM_CORE_IOCTL_NR_SYNCOBJ_RESET:
	case DRM_CORE_IOCTL_NR_SYNCOBJ_SIGNAL:
	case DRM_CORE_IOCTL_NR_SYNCOBJ_TIMELINE_WAIT:
	case DRM_CORE_IOCTL_NR_SYNCOBJ_QUERY:
	case DRM_CORE_IOCTL_NR_SYNCOBJ_TRANSFER:
	case DRM_CORE_IOCTL_NR_SYNCOBJ_TIMELINE_SIGNAL:
	case DRM_CORE_IOCTL_NR_SYNCOBJ_EVENTFD:
		return MALI_EMU_CAT_SYNCOBJ;
	case DRM_CORE_IOCTL_NR_GEM_CLOSE:
	case DRM_CORE_IOCTL_NR_PRIME_HANDLE_TO_FD:
	case DRM_CORE_IOCTL_NR_PRIME_FD_TO_HANDLE:
	case PANTHOR_IOCTL_NR_BO_CREATE:
	case PANTHOR_IOCTL_NR_BO_MMAP_OFFSET:
	case PANTHOR_IOCTL_NR_BO_SET_LABEL:
	case PANTHOR_IOCTL_NR_BO_SYNC:
	case PANTHOR_IOCTL_NR_BO_QUERY_INFO:
		return MALI_EMU_CAT_BO;
	case PANTHOR_IOCTL_NR_VM_CREATE:
	case PANTHOR_IOCTL_NR_VM_DESTROY:
	case PANTHOR_IOCTL_NR_VM_BIND:
	case PANTHOR_IOCTL_NR_VM_GET_STATE:
		return MALI_EMU_CAT_MMU;
	case PANTHOR_IOCTL_NR_DEV_QUERY:
	case PANTHOR_IOCTL_NR_GROUP_CREATE:
	case PANTHOR_IOCTL_NR_GROUP_DESTROY:
	case PANTHOR_IOCTL_NR_GROUP_SUBMIT:
	case PANTHOR_IOCTL_NR_GROUP_GET_STATE:
	case PANTHOR_IOCTL_NR_TILER_HEAP_CREATE:
	case PANTHOR_IOCTL_NR_TILER_HEAP_DESTROY:
	case PANTHOR_IOCTL_NR_SET_USER_MMIO_OFFSET:
		return MALI_EMU_CAT_PANTHOR;
	default:
		return MALI_EMU_CAT_DRM;
	}
}

static void format_drm_ioctl_params(unsigned int nr, const void *arg, char *buf, size_t cap)
{
	buf[0] = '\0';
	if (!arg)
		return;
	switch (nr) {
	case DRM_CORE_IOCTL_NR_GET_CAP: {
		const struct drm_get_cap *c = (const struct drm_get_cap *)arg;
		snprintf(buf, cap, "cap=%llu", (unsigned long long)c->capability);
		break;
	}
	case DRM_CORE_IOCTL_NR_GEM_CLOSE: {
		const struct drm_gem_close *g = (const struct drm_gem_close *)arg;
		snprintf(buf, cap, "handle=%u", g->handle);
		break;
	}
	case DRM_CORE_IOCTL_NR_PRIME_HANDLE_TO_FD: case DRM_CORE_IOCTL_NR_PRIME_FD_TO_HANDLE: {
		const struct drm_prime_handle *ph = (const struct drm_prime_handle *)arg;
		snprintf(buf, cap, "handle=%u flags=0x%x fd=%d", ph->handle, ph->flags, ph->fd);
		break;
	}
	case PANTHOR_IOCTL_NR_DEV_QUERY: {
		const struct drm_panthor_dev_query *dq = (const struct drm_panthor_dev_query *)arg;
		snprintf(buf, cap, "type=%u size=%u ptr=0x%llx", dq->type, dq->size, (unsigned long long)dq->pointer);
		break;
	}
	case PANTHOR_IOCTL_NR_VM_BIND: {
		const struct drm_panthor_vm_bind *vb = (const struct drm_panthor_vm_bind *)arg;
		if (vb->ops.count > 0 && vb->ops.array) {
			const struct drm_panthor_vm_bind_op *op0 =
				(const struct drm_panthor_vm_bind_op *)(uintptr_t)vb->ops.array;
			snprintf(buf, cap, "vm_id=%u flags=0x%x ops=%u op0=(flags=0x%x bo=%u va=0x%llx sz=0x%llx)",
				 vb->vm_id, vb->flags, vb->ops.count, op0->flags, op0->bo_handle,
				 (unsigned long long)op0->va, (unsigned long long)op0->size);
		} else {
			snprintf(buf, cap, "vm_id=%u flags=0x%x ops=%u", vb->vm_id, vb->flags, vb->ops.count);
		}
		break;
	}
	case PANTHOR_IOCTL_NR_BO_CREATE: {
		const struct drm_panthor_bo_create *bc = (const struct drm_panthor_bo_create *)arg;
		snprintf(buf, cap, "size=%llu flags=0x%x excl_vm=%u", (unsigned long long)bc->size, bc->flags, bc->exclusive_vm_id);
		break;
	}
	case PANTHOR_IOCTL_NR_BO_MMAP_OFFSET: {
		const struct drm_panthor_bo_mmap_offset *bm = (const struct drm_panthor_bo_mmap_offset *)arg;
		snprintf(buf, cap, "handle=%u", bm->handle);
		break;
	}
	case PANTHOR_IOCTL_NR_GROUP_SUBMIT: {
		const struct drm_panthor_group_submit *gs = (const struct drm_panthor_group_submit *)arg;
		snprintf(buf, cap, "group=%u queues=%u", gs->group_handle, gs->queue_submits.count);
		if (mali_emu_log_get_level() >= MALI_EMU_LOG_VERBOSE && gs->queue_submits.array) {
			size_t q_stride = gs->queue_submits.stride ? (size_t)gs->queue_submits.stride
			                                           : sizeof(struct drm_panthor_queue_submit);
			const uint8_t *q_base = (const uint8_t *)(uintptr_t)gs->queue_submits.array;
			for (u32 qi = 0; qi < gs->queue_submits.count; qi++) {
				const struct drm_panthor_queue_submit *qs =
					(const struct drm_panthor_queue_submit *)(q_base + (size_t)qi * q_stride);
				char sbuf[256];
				size_t spos = 0;
				sbuf[0] = '\0';
				if (qs->syncs.array && qs->syncs.count > 0) {
					size_t s_stride = qs->syncs.stride ? (size_t)qs->syncs.stride
					                                   : sizeof(struct drm_panthor_sync_op);
					const uint8_t *s_base = (const uint8_t *)(uintptr_t)qs->syncs.array;
					for (u32 si = 0; si < qs->syncs.count && spos + 32 < sizeof(sbuf); si++) {
						const struct drm_panthor_sync_op *op =
							(const struct drm_panthor_sync_op *)(s_base + (size_t)si * s_stride);
						int n = snprintf(sbuf + spos, sizeof(sbuf) - spos, "%s%c(h=%u,pt=%llu,f=0x%x)",
						                 si ? "," : "",
						                 (op->flags & DRM_PANTHOR_SYNC_OP_SIGNAL) ? 'S' : 'W',
						                 op->handle, (unsigned long long)op->timeline_value, op->flags);
						if (n > 0) spos += (size_t)n;
					}
				}
				mali_emu_log_printf(MALI_EMU_LOG_VERBOSE, MALI_EMU_CAT_PANTHOR,
				                    "  qs[%u]: q=%u sz=%u va=0x%llx syncs=[%s]",
				                    qi, qs->queue_index, qs->stream_size,
				                    (unsigned long long)qs->stream_addr, sbuf);
			}
		}
		break;
	}
	case PANTHOR_IOCTL_NR_SET_USER_MMIO_OFFSET: {
		const struct drm_panthor_set_user_mmio_offset *su = (const struct drm_panthor_set_user_mmio_offset *)arg;
		snprintf(buf, cap, "offset=0x%llx", (unsigned long long)su->offset);
		break;
	}
	case DRM_CORE_IOCTL_NR_SYNCOBJ_CREATE: {
		const struct drm_syncobj_create *sc = (const struct drm_syncobj_create *)arg;
		snprintf(buf, cap, "flags=0x%x", sc->flags);
		break;
	}
	case DRM_CORE_IOCTL_NR_SYNCOBJ_DESTROY: {
		const struct drm_syncobj_destroy *sd = (const struct drm_syncobj_destroy *)arg;
		snprintf(buf, cap, "handle=%u", sd->handle);
		break;
	}
	case DRM_CORE_IOCTL_NR_SYNCOBJ_HANDLE_TO_FD: case DRM_CORE_IOCTL_NR_SYNCOBJ_FD_TO_HANDLE: {
		const struct drm_syncobj_handle *sh = (const struct drm_syncobj_handle *)arg;
		snprintf(buf, cap, "handle=%u flags=0x%x fd=%d", sh->handle, sh->flags, sh->fd);
		break;
	}
	case DRM_CORE_IOCTL_NR_SYNCOBJ_WAIT: {
		const struct drm_syncobj_wait *sw = (const struct drm_syncobj_wait *)arg;
		u32 h0 = (sw->handles && sw->count_handles > 0) ? ((const u32 *)(uintptr_t)sw->handles)[0] : 0;
		snprintf(buf, cap, "count=%u h0=%u flags=0x%x timeout=%lld", sw->count_handles, h0, sw->flags, (long long)sw->timeout_nsec);
		break;
	}
	case DRM_CORE_IOCTL_NR_SYNCOBJ_TIMELINE_WAIT: {
		const struct drm_syncobj_timeline_wait *tw = (const struct drm_syncobj_timeline_wait *)arg;
		u32 h0 = (tw->handles && tw->count_handles > 0) ? ((const u32 *)(uintptr_t)tw->handles)[0] : 0;
		u64 p0 = (tw->points && tw->count_handles > 0) ? ((const u64 *)(uintptr_t)tw->points)[0] : 0;
		snprintf(buf, cap, "count=%u h0=%u pt0=%llu flags=0x%x timeout=%lld", tw->count_handles, h0, (unsigned long long)p0, tw->flags, (long long)tw->timeout_nsec);
		break;
	}
	case DRM_CORE_IOCTL_NR_SYNCOBJ_RESET: case DRM_CORE_IOCTL_NR_SYNCOBJ_SIGNAL: {
		const struct drm_syncobj_array *sa = (const struct drm_syncobj_array *)arg;
		u32 h0 = (sa->handles && sa->count_handles > 0) ? ((const u32 *)(uintptr_t)sa->handles)[0] : 0;
		snprintf(buf, cap, "count=%u h0=%u", sa->count_handles, h0);
		break;
	}
	case DRM_CORE_IOCTL_NR_SYNCOBJ_QUERY: case DRM_CORE_IOCTL_NR_SYNCOBJ_TIMELINE_SIGNAL: {
		const struct drm_syncobj_timeline_array *ta = (const struct drm_syncobj_timeline_array *)arg;
		u32 h0 = (ta->handles && ta->count_handles > 0) ? ((const u32 *)(uintptr_t)ta->handles)[0] : 0;
		snprintf(buf, cap, "count=%u h0=%u flags=0x%x", ta->count_handles, h0, ta->flags);
		break;
	}
	case DRM_CORE_IOCTL_NR_SYNCOBJ_TRANSFER: {
		const struct drm_syncobj_transfer *tr = (const struct drm_syncobj_transfer *)arg;
		snprintf(buf, cap, "src=%u@%llu dst=%u@%llu flags=0x%x", tr->src_handle, (unsigned long long)tr->src_point, tr->dst_handle, (unsigned long long)tr->dst_point, tr->flags);
		break;
	}
	case DRM_CORE_IOCTL_NR_SYNCOBJ_EVENTFD: {
		const struct { __u32 handle; __u32 flags; __u64 point; __s32 fd; __u32 pad; } *ev = (const void *)arg;
		snprintf(buf, cap, "handle=%u pt=%llu fd=%d flags=0x%x pad=%u", ev->handle, (unsigned long long)ev->point, ev->fd, ev->flags, ev->pad);
		break;
	}
	default:
		break;
	}
}

static int panthor_emu_ioctl_drm_impl(int fd, unsigned long req, void *arg);


#define PANTHOR_MAX_DMABUF_RESV 256
struct panthor_dmabuf_resv_slot {
	bool active;
	int fd;
	bool has_stat;
	dev_t st_dev;
	ino_t st_ino;
	struct drm_gem_object *obj;
};
static struct panthor_dmabuf_resv_slot g_dmabuf_resv[PANTHOR_MAX_DMABUF_RESV];
static pthread_mutex_t g_dmabuf_resv_lock = PTHREAD_MUTEX_INITIALIZER;

static void panthor_dmabuf_resv_register(int fd, struct drm_gem_object *obj)
{
	if (fd < 0 || !obj)
		return;
	struct stat st;
	bool has_stat = (fstat(fd, &st) == 0);
	pthread_mutex_lock(&g_dmabuf_resv_lock);
	for (int i = 0; i < PANTHOR_MAX_DMABUF_RESV; i++) {
		if (g_dmabuf_resv[i].active && g_dmabuf_resv[i].fd == fd) {
			drm_gem_object_put(g_dmabuf_resv[i].obj);
			drm_gem_object_get(obj);
			g_dmabuf_resv[i].obj = obj;
			g_dmabuf_resv[i].has_stat = has_stat;
			g_dmabuf_resv[i].st_dev = has_stat ? st.st_dev : 0;
			g_dmabuf_resv[i].st_ino = has_stat ? st.st_ino : 0;
			pthread_mutex_unlock(&g_dmabuf_resv_lock);
			return;
		}
	}
	for (int i = 0; i < PANTHOR_MAX_DMABUF_RESV; i++) {
		if (!g_dmabuf_resv[i].active) {
			g_dmabuf_resv[i].active = true;
			g_dmabuf_resv[i].fd = fd;
			g_dmabuf_resv[i].has_stat = has_stat;
			g_dmabuf_resv[i].st_dev = has_stat ? st.st_dev : 0;
			g_dmabuf_resv[i].st_ino = has_stat ? st.st_ino : 0;
			drm_gem_object_get(obj);
			g_dmabuf_resv[i].obj = obj;
			break;
		}
	}
	pthread_mutex_unlock(&g_dmabuf_resv_lock);
}

static struct drm_gem_object *panthor_dmabuf_resv_lookup(int fd)
{
	if (fd < 0)
		return NULL;
	struct stat st;
	bool has_stat = (fstat(fd, &st) == 0);
	struct drm_gem_object *obj = NULL;
	pthread_mutex_lock(&g_dmabuf_resv_lock);
	for (int i = 0; i < PANTHOR_MAX_DMABUF_RESV; i++) {
		if (!g_dmabuf_resv[i].active)
			continue;
		if (g_dmabuf_resv[i].fd == fd ||
		    (has_stat && g_dmabuf_resv[i].has_stat &&
		     g_dmabuf_resv[i].st_dev == st.st_dev &&
		     g_dmabuf_resv[i].st_ino == st.st_ino)) {
			obj = g_dmabuf_resv[i].obj;
			drm_gem_object_get(obj);
			break;
		}
	}
	pthread_mutex_unlock(&g_dmabuf_resv_lock);
	return obj;
}

int panthor_emu_dmabuf_export_sync_file(int dmabuf_fd, uint32_t flags, int *out_sync_fd)
{
	if (!out_sync_fd || (flags & ~3U) != 0 || (flags & 3U) == 0)
		return -EINVAL;
	struct drm_gem_object *obj = panthor_dmabuf_resv_lookup(dmabuf_fd);
	struct dma_fence *fence = NULL;
	if (obj && obj->resv) {
		enum dma_resv_usage usage = dma_resv_usage_rw((flags & 2U) != 0);
		int rc = dma_resv_get_singleton(obj->resv, usage, &fence);
		drm_gem_object_put(obj);
		if (rc < 0)
			return rc;
	} else if (obj) {
		drm_gem_object_put(obj);
	}
	int sfd = ukshim_syncfd_create_from_fence(fence);
	if (fence)
		dma_fence_put(fence);
	if (sfd < 0)
		return sfd;
	*out_sync_fd = sfd;
	return 0;
}

int panthor_emu_dmabuf_import_sync_file(int dmabuf_fd, uint32_t flags, int sync_fd)
{
	if (sync_fd < 0 || (flags & ~3U) != 0 || (flags & 3U) == 0)
		return -EINVAL;
	struct drm_gem_object *obj = panthor_dmabuf_resv_lookup(dmabuf_fd);
	if (!obj || !obj->resv) {
		if (obj) drm_gem_object_put(obj);
		return 0;
	}
	struct dma_fence *fence = ukshim_syncfd_get_fence(sync_fd);
	if (!fence)
		fence = dma_fence_get_stub();
	enum dma_resv_usage usage = (flags & 2U) ? DMA_RESV_USAGE_WRITE : DMA_RESV_USAGE_READ;
	unsigned int num_fences = 0;
	struct dma_fence_unwrap iter;
	struct dma_fence *f;
	dma_fence_unwrap_for_each(f, &iter, fence)
		num_fences++;
	if (num_fences == 0)
		num_fences = 1;
	dma_resv_lock(obj->resv, NULL);
	int rc = dma_resv_reserve_fences(obj->resv, num_fences);
	if (rc == 0) {
		unsigned int added = 0;
		dma_fence_unwrap_for_each(f, &iter, fence) {
			dma_resv_add_fence(obj->resv, f, usage);
			added++;
		}
		if (added == 0)
			dma_resv_add_fence(obj->resv, dma_fence_get_stub(), usage);
	}
	dma_resv_unlock(obj->resv);
	dma_fence_put(fence);
	drm_gem_object_put(obj);
	return rc;
}

int panthor_emu_sync_file_ioctl(int fd, unsigned long request, void *arg)
{
	return ukshim_sync_file_ioctl(fd, request, arg);
}

int panthor_emu_ioctl_drm(int fd, unsigned long req, void *arg)
{
	unsigned int nr = _IOC_NR(req);
	enum mali_emu_log_cat cat = classify_drm_ioctl_cat(nr);
	const char *iname = mali_emu_drm_ioctl_name(nr);
	char pbuf[256];
	pbuf[0] = '\0';
	if (mali_emu_log_get_level() >= MALI_EMU_LOG_DEBUG)
		format_drm_ioctl_params(nr, arg, pbuf, sizeof(pbuf));
	mali_emu_log_ioctl_enter(cat, fd, nr, iname, "%s", pbuf);
	int rc = panthor_emu_ioctl_drm_impl(fd, req, arg);
	int saved_errno = (rc < 0) ? errno : 0;
	mali_emu_log_ioctl_exit(cat, fd, nr, iname, rc, saved_errno, NULL);
	mali_uapi_recorder_record_ioctl(MALI_UAPI_BACKEND_PANTHOR, fd, req, arg, rc, saved_errno);
	if (rc < 0)
		errno = saved_errno;
	return rc;
}

static int panthor_emu_ioctl_drm_impl(int fd, unsigned long req, void *arg)
{
	pthread_mutex_lock(&g_emu.lock);
	struct emu_file_slot *slot = find_fd_locked(fd);
	if (!slot || !g_emu.ptdev) {
		pthread_mutex_unlock(&g_emu.lock);
		errno = EBADF;
		return -1;
	}
	g_emu.stats.ioctl_calls++;

	unsigned int nr = _IOC_NR(req);
	struct drm_file *filp = &slot->drm_file;
	struct drm_device *ddev = &g_emu.ptdev->base;
	int ret = 0;

	/* Standard DRM core IOCTLs */
	if (nr == _IOC_NR(DRM_IOCTL_VERSION)) {
		ret = handle_drm_version((struct drm_version *)arg);
		pthread_mutex_unlock(&g_emu.lock);
		return ret;
	}
	if (nr == _IOC_NR(DRM_IOCTL_GET_CAP)) {
		ret = handle_drm_get_cap((struct drm_get_cap *)arg);
		pthread_mutex_unlock(&g_emu.lock);
		return ret;
	}
	if (nr == _IOC_NR(DRM_IOCTL_GEM_CLOSE)) {
		struct drm_gem_close *gc = (struct drm_gem_close *)arg;
		uint32_t close_handle = gc->handle;
		pthread_mutex_unlock(&g_emu.lock);
		panthor_bo_gen_on_gem_close(close_handle);
		ret = drm_gem_handle_delete(filp, close_handle);
		if (ret < 0) { errno = -ret; return -1; }
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_CREATE)) {
		struct drm_syncobj_create *sc = (struct drm_syncobj_create *)arg;
		struct drm_syncobj *so = NULL;
		ret = drm_syncobj_create(&so, sc->flags, NULL);
		if (ret == 0) {
			ret = drm_syncobj_get_handle(filp, so, &sc->handle);
			drm_syncobj_put(so);
		}
		pthread_mutex_unlock(&g_emu.lock);
		if (ret < 0) { errno = -ret; return -1; }
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_DESTROY)) {
		struct drm_syncobj_destroy *sd = (struct drm_syncobj_destroy *)arg;
		ret = drm_syncobj_destroy_handle(filp, sd->handle);
		pthread_mutex_unlock(&g_emu.lock);
		if (ret < 0) { errno = -ret; return -1; }
		panthor_syncobj_tl_clear(sd->handle);
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_WAIT)) {
		struct drm_syncobj_wait *sw = (struct drm_syncobj_wait *)arg;
		const uint64_t t0 = panthor_trace_begin();
		s64 eff_timeout_ns = sw->timeout_nsec;
		if (eff_timeout_ns > 0) {
			static int s_grace_ms = -1;
			if (s_grace_ms < 0) {
				const char *gm = getenv("PANTHOR_SYNCOBJ_WAIT_GRACE_MS");
				if (gm && *gm) {
					s_grace_ms = atoi(gm);
				} else {
					const char *ls1 = getenv("PANTHOR_VULKEND_LOCKSTEP");
					const char *ls2 = getenv("PANTHOR_LOCKSTEP");
					s_grace_ms = ((ls1 && strcmp(ls1, "1") == 0) || (ls2 && strcmp(ls2, "1") == 0)) ? 60000 : 0;
				}
			}
			if (s_grace_ms > 0) {
				struct timespec ts_now;
				if (clock_gettime(CLOCK_MONOTONIC, &ts_now) == 0) {
					s64 min_deadline = (s64)ts_now.tv_sec * 1000000000LL + (s64)ts_now.tv_nsec +
							   (s64)s_grace_ms * 1000000LL;
					if (eff_timeout_ns < min_deadline) eff_timeout_ns = min_deadline;
				}
			}
		}
		g_emu.stats.syncobj_waits++;
		pthread_mutex_unlock(&g_emu.lock);
		ret = ukshim_syncobj_wait(filp, (const u32 *)(uintptr_t)sw->handles, NULL,
					  sw->count_handles, eff_timeout_ns, sw->flags,
					  &sw->first_signaled);
		if (ret < 0) {
			panthor_trace_end(t0, "ioctl_syncobj_wait", "handles", sw->count_handles, "rc", (uint64_t)(int64_t)ret);
			errno = -ret;
			return -1;
		}
		const uint64_t t1 = panthor_trace_begin();
		uint64_t waited_tl = 0;
		ret = panthor_syncobj_wait_host_timeline((const u32 *)(uintptr_t)sw->handles, NULL,
							 sw->count_handles, sw->timeout_nsec, sw->flags, &waited_tl);
		if (ret < 0) {
			panthor_trace_end(t0, "ioctl_syncobj_wait", "handles", sw->count_handles, "rc", (uint64_t)(int64_t)ret);
			errno = -ret;
			return -1;
		}
		const uint64_t t2 = panthor_trace_begin();
		const bool skip_prime_flush = (waited_tl == 0 && __atomic_load_n(&g_syncobj_tl_active, __ATOMIC_ACQUIRE));
		const int prime_n = skip_prime_flush ? 0 : panthor_bo_gen_flush_prime_exported(waited_tl);
		const uint64_t t3 = panthor_trace_begin();
		if (prime_n > 0 && t2 && t3 >= t2) {
			panthor_trace_end(t2, "syncobj_prime_flush",
					  "prime_bos", (uint64_t)prime_n,
					  "waited_tl", waited_tl);
		}
		panthor_trace_end(t0, "ioctl_syncobj_wait",
				  "uk_us", (t0 && t1 >= t0) ? (t1 - t0) : 0ULL,
				  "tl_us", (t1 && t2 >= t1) ? (t2 - t1) : 0ULL);
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT)) {
		struct drm_syncobj_timeline_wait *sw = (struct drm_syncobj_timeline_wait *)arg;
		const uint64_t t0 = panthor_trace_begin();
		s64 eff_timeout_ns = sw->timeout_nsec;
		if (eff_timeout_ns > 0) {
			static int s_tl_grace_ms = -1;
			if (s_tl_grace_ms < 0) {
				const char *gm = getenv("PANTHOR_SYNCOBJ_WAIT_GRACE_MS");
				if (gm && *gm) {
					s_tl_grace_ms = atoi(gm);
				} else {
					const char *ls1 = getenv("PANTHOR_VULKEND_LOCKSTEP");
					const char *ls2 = getenv("PANTHOR_LOCKSTEP");
					s_tl_grace_ms = ((ls1 && strcmp(ls1, "1") == 0) || (ls2 && strcmp(ls2, "1") == 0)) ? 60000 : 0;
				}
			}
			if (s_tl_grace_ms > 0) {
				struct timespec ts_now;
				if (clock_gettime(CLOCK_MONOTONIC, &ts_now) == 0) {
					s64 min_deadline = (s64)ts_now.tv_sec * 1000000000LL + (s64)ts_now.tv_nsec +
							   (s64)s_tl_grace_ms * 1000000LL;
					if (eff_timeout_ns < min_deadline) eff_timeout_ns = min_deadline;
				}
			}
		}
		g_emu.stats.syncobj_waits++;
		pthread_mutex_unlock(&g_emu.lock);
		ret = ukshim_syncobj_wait(filp, (const u32 *)(uintptr_t)sw->handles,
					  (const u64 *)(uintptr_t)sw->points,
					  sw->count_handles, eff_timeout_ns, sw->flags,
					  &sw->first_signaled);
		if (ret < 0) {
			panthor_trace_end(t0, "ioctl_syncobj_timeline_wait", "handles", sw->count_handles, "rc", (uint64_t)(int64_t)ret);
			errno = -ret;
			return -1;
		}
		const uint64_t t1 = panthor_trace_begin();
		uint64_t waited_tl = 0;
		ret = panthor_syncobj_wait_host_timeline((const u32 *)(uintptr_t)sw->handles,
							 (const u64 *)(uintptr_t)sw->points,
							 sw->count_handles, sw->timeout_nsec, sw->flags, &waited_tl);
		if (ret < 0) {
			panthor_trace_end(t0, "ioctl_syncobj_timeline_wait", "handles", sw->count_handles, "rc", (uint64_t)(int64_t)ret);
			errno = -ret;
			return -1;
		}
		const uint64_t t2 = panthor_trace_begin();
		const bool skip_prime_flush = (waited_tl == 0 && __atomic_load_n(&g_syncobj_tl_active, __ATOMIC_ACQUIRE));
		const int prime_n = skip_prime_flush ? 0 : panthor_bo_gen_flush_prime_exported(waited_tl);
		const uint64_t t3 = panthor_trace_begin();
		if (prime_n > 0 && t2 && t3 >= t2) {
			panthor_trace_end(t2, "syncobj_prime_flush",
					  "prime_bos", (uint64_t)prime_n,
					  "waited_tl", waited_tl);
		}
		panthor_trace_end(t0, "ioctl_syncobj_timeline_wait",
				  "uk_us", (t0 && t1 >= t0) ? (t1 - t0) : 0ULL,
				  "tl_us", (t1 && t2 >= t1) ? (t2 - t1) : 0ULL);
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_RESET)) {
		struct drm_syncobj_array *sa = (struct drm_syncobj_array *)arg;
		ret = ukshim_syncobj_reset(filp, (const u32 *)(uintptr_t)sa->handles, sa->count_handles);
		pthread_mutex_unlock(&g_emu.lock);
		if (ret < 0) { errno = -ret; return -1; }
		if (sa->handles && sa->count_handles > 0) {
			const u32 *hs = (const u32 *)(uintptr_t)sa->handles;
			for (u32 i = 0; i < sa->count_handles; i++) {
				panthor_syncobj_tl_clear(hs[i]);
			}
		}
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_SIGNAL)) {
		struct drm_syncobj_array *sa = (struct drm_syncobj_array *)arg;
		g_emu.stats.syncobj_signals++;
		ret = ukshim_syncobj_signal(filp, (const u32 *)(uintptr_t)sa->handles, NULL, sa->count_handles);
		pthread_mutex_unlock(&g_emu.lock);
		if (ret < 0) { errno = -ret; return -1; }
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL)) {
		struct drm_syncobj_timeline_array *ta = (struct drm_syncobj_timeline_array *)arg;
		g_emu.stats.syncobj_signals++;
		ret = ukshim_syncobj_signal(filp, (const u32 *)(uintptr_t)ta->handles,
					    (const u64 *)(uintptr_t)ta->points, ta->count_handles);
		pthread_mutex_unlock(&g_emu.lock);
		if (ret < 0) { errno = -ret; return -1; }
		if (nterp_csf_bridge_submit_async_timeline_fence && ta->handles && ta->count_handles > 0) {
			uint64_t host_val = 0;
			if (nterp_csf_bridge_submit_async_timeline_fence(&host_val) == 0 && host_val > 0) {
				const u32 *hs = (const u32 *)(uintptr_t)ta->handles;
				const u64 *pts = (const u64 *)(uintptr_t)ta->points;
				for (u32 i = 0; i < ta->count_handles; i++) {
					panthor_syncobj_tl_record(hs[i], pts ? pts[i] : 0, host_val);
				}
			}
		}
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_QUERY)) {
		struct drm_syncobj_timeline_array *ta = (struct drm_syncobj_timeline_array *)arg;
		ret = ukshim_syncobj_query(filp, (const u32 *)(uintptr_t)ta->handles,
					   (u64 *)(uintptr_t)ta->points, ta->count_handles, ta->flags);
		pthread_mutex_unlock(&g_emu.lock);
		if (ret < 0) { errno = -ret; return -1; }
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_TRANSFER)) {
		struct drm_syncobj_transfer *tr = (struct drm_syncobj_transfer *)arg;
		ret = ukshim_syncobj_transfer(filp, tr->dst_handle, tr->dst_point,
					      tr->src_handle, tr->src_point, tr->flags);
		pthread_mutex_unlock(&g_emu.lock);
		if (ret < 0) { errno = -ret; return -1; }
		{
			uint64_t hv = panthor_syncobj_tl_lookup(tr->src_handle, tr->src_point);
			if (hv > 0)
				panthor_syncobj_tl_record(tr->dst_handle, tr->dst_point, hv);
		}
		return 0;
	}
	if (nr == 0xCF /* DRM_IOCTL_SYNCOBJ_EVENTFD */) {
		struct { __u32 handle; __u32 flags; __u64 point; __s32 fd; __u32 pad; } *ev = (void *)arg;
		if (!ev || ev->pad != 0 || (ev->flags & ~DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE) != 0) {
			pthread_mutex_unlock(&g_emu.lock);
			errno = EINVAL;
			return -1;
		}
		ret = ukshim_syncobj_eventfd(filp, ev->handle, ev->point, ev->fd, ev->flags);
		pthread_mutex_unlock(&g_emu.lock);
		if (ret < 0) { errno = -ret; return -1; }
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD)) {
		struct drm_syncobj_handle *sh = (struct drm_syncobj_handle *)arg;
		ret = ukshim_syncobj_handle_to_fd(filp, sh->handle, sh->flags, &sh->fd);
		pthread_mutex_unlock(&g_emu.lock);
		if (ret < 0) { errno = -ret; return -1; }
		if (panthor_syncobj_tl_lookup(sh->handle, 0ULL) == UINT64_MAX &&
		    nterp_csf_bridge_submit_async_timeline_fence) {
			uint64_t flushed_val = 0;
			if (nterp_csf_bridge_submit_async_timeline_fence(&flushed_val) == 0 && flushed_val > 0) {
				panthor_syncobj_tl_resolve(sh->handle, 0ULL, flushed_val);
			}
		}
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE)) {
		struct drm_syncobj_handle *sh = (struct drm_syncobj_handle *)arg;
		ret = ukshim_syncobj_fd_to_handle(filp, sh->fd, sh->flags, &sh->handle);
		pthread_mutex_unlock(&g_emu.lock);
		if (ret < 0) { errno = -ret; return -1; }
		return 0;
	}
	if (nr == _IOC_NR(DRM_IOCTL_PRIME_HANDLE_TO_FD)) {
		struct drm_prime_handle *ph = (struct drm_prime_handle *)arg;
		struct drm_gem_object *obj = drm_gem_object_lookup(filp, ph->handle);
		if (!obj) {
			pthread_mutex_unlock(&g_emu.lock);
			errno = ENOENT;
			return -1;
		}
		int memfd = -1;
		uint64_t bo_gpa = 0;
		size_t bo_sz = 0;
		ret = ukshim_drm_gem_get_backing(obj, &memfd, NULL, &bo_gpa, &bo_sz);
		ph->fd = -1;
		if (ret == 0 && nterp_csf_bridge_export_wsi_dmabuf) {
			const char *zc_env = getenv("VULKEND_WSI_ZEROCOPY");
			if (!zc_env || zc_env[0] != '0') {
				uint64_t bo_va = panthor_bo_gen_lookup_va_by_handle(ph->handle);
				if (bo_va != 0) {
					int exp_fd = -1, sync_fd = -1;
					uint64_t mod = 0;
					uint32_t stride = 0;
					if (nterp_csf_bridge_export_wsi_dmabuf(bo_va, &exp_fd, &sync_fd, &mod, &stride) == 0 &&
					    exp_fd >= 0) {
						ph->fd = exp_fd;
						if (sync_fd >= 0) close(sync_fd);
					}
				}
			}
		}
		if (ret == 0 && ph->fd < 0) {
			int src_fd = memfd;
			off_t src_off = 0;
			if (src_fd < 0 && bo_gpa)
				src_fd = ukshim_phys_arena_get_slab_fd(bo_gpa, &src_off);
			if (src_fd >= 0) {
				/* Prefer real kernel dma_buf via /dev/udmabuf so X11 DRI3 and Wayland
				 * zwp_linux_dmabuf_v1 accept the exported FD on headed Linux hosts. */
				int ufd = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
				if (ufd >= 0) {
					struct udmabuf_create uc;
					memset(&uc, 0, sizeof(uc));
					uc.memfd = (uint32_t)src_fd;
					uc.flags = (ph->flags & DRM_CLOEXEC) ? UDMABUF_FLAGS_CLOEXEC : 0;
					uc.offset = (uint64_t)src_off;
					uc.size = bo_sz ? (uint64_t)bo_sz : PAGE_SIZE;
					int dmabuf_fd = ioctl(ufd, UDMABUF_CREATE, &uc);
					close(ufd);
					if (dmabuf_fd >= 0)
						ph->fd = dmabuf_fd;
				}
			}
			if (ph->fd < 0 && memfd >= 0) {
				ph->fd = (ph->flags & DRM_CLOEXEC) ? fcntl(memfd, F_DUPFD_CLOEXEC, 0) : dup(memfd);
			} else if (ph->fd < 0) {
				/* Slab-backed BO in headless/sandbox without /dev/udmabuf: create a
				 * lightweight sized placeholder memfd keyed by (st_dev, st_ino) for
				 * zero-copy PRIME_FD_TO_HANDLE re-import. */
				int pfd = memfd_create("panthor_prime", (ph->flags & DRM_CLOEXEC) ? MFD_CLOEXEC : 0);
				if (pfd >= 0) {
					if (ftruncate(pfd, (off_t)(bo_sz ? bo_sz : PAGE_SIZE)) == 0)
						ph->fd = pfd;
					else
						close(pfd);
				}
			}
		}
		if (ph->fd >= 0) {
			if (nterp_csf_bridge_submit_async_timeline_fence) {
				uint64_t prime_tl = 0;
				(void)nterp_csf_bridge_submit_async_timeline_fence(&prime_tl);
			}
			panthor_dmabuf_resv_register(ph->fd, obj);
			panthor_bo_gen_mark_prime_exported(ph->handle);
		}
		drm_gem_object_put(obj);
		pthread_mutex_unlock(&g_emu.lock);
		return ph->fd >= 0 ? 0 : -1;
	}
	if (nr == _IOC_NR(DRM_IOCTL_PRIME_FD_TO_HANDLE)) {
		struct drm_prime_handle *ph = (struct drm_prime_handle *)arg;
		struct stat st;
		if (!ph || ph->fd < 0 || fstat(ph->fd, &st) != 0) {
			pthread_mutex_unlock(&g_emu.lock);
			errno = EBADF;
			return -1;
		}
		u64 sz = (st.st_size > 0) ? (u64)st.st_size : PAGE_SIZE;
		u32 handle = 0;
		ret = panthor_gem_create_with_handle(filp, ddev, NULL, &sz, 0, &handle);
		if (ret == 0) {
			struct drm_gem_object *obj = drm_gem_object_lookup(filp, handle);
			if (obj) {
				int arc = -EINVAL;
				struct drm_gem_object *src_obj = panthor_dmabuf_resv_lookup(ph->fd);
				if (src_obj) {
					arc = ukshim_drm_gem_share_backing(obj, src_obj);
					drm_gem_object_put(src_obj);
				}
				int dup_fd = (arc == 0) ? -1 : fcntl(ph->fd, F_DUPFD_CLOEXEC, 0);
				if (dup_fd >= 0) {
					size_t aligned_sz = (size_t)((sz + PAGE_SIZE - 1ULL) & ~(u64)(PAGE_SIZE - 1ULL));
					void *va = mmap(NULL, aligned_sz, PROT_READ | PROT_WRITE, MAP_SHARED, dup_fd, 0);
					if (va != MAP_FAILED) {
						uint64_t gpa = ukshim_phys_register_external(va, aligned_sz);
						if (gpa)
							arc = ukshim_drm_gem_attach_backing(obj, dup_fd, va, gpa, aligned_sz);
						if (arc != 0) {
							if (gpa) ukshim_phys_unregister_external(gpa, aligned_sz);
							munmap(va, aligned_sz);
							close(dup_fd);
						}
					} else {
						close(dup_fd);
					}
				}
				drm_gem_object_put(obj);
				static int s_emu_dbg_ioctl = -1;
				if (s_emu_dbg_ioctl < 0) s_emu_dbg_ioctl = (getenv("PANTHOR_EMU_DEBUG") != NULL) ? 1 : 0;
				if (arc != 0 && s_emu_dbg_ioctl)
					fprintf(stderr, "[panthor_emu] prime_fd_to_handle attach fallback rc=%d\n", arc);
			}
			ph->handle = handle;
		}
		pthread_mutex_unlock(&g_emu.lock);
		if (ret < 0) { errno = -ret; return -1; }
		return 0;
	}

	/* Panthor driver-specific IOCTLs -> dispatch into UNMODIFIED panthor_drv.c! */
	if (nr >= DRM_COMMAND_BASE) {
		int panthor_id = (int)(nr - DRM_COMMAND_BASE);
		if (panthor_id >= 0 && panthor_id < ddev->driver->num_ioctls &&
		    ddev->driver->ioctls[panthor_id].func) {
			switch (panthor_id) {
			case DRM_PANTHOR_VM_CREATE: g_emu.stats.vm_creates++; break;
			case DRM_PANTHOR_VM_BIND:
				panthor_bo_gen_flush_vm_bind_unmaps(filp, (const struct drm_panthor_vm_bind *)arg);
				panthor_bo_gen_on_vm_bind((const struct drm_panthor_vm_bind *)arg);
				g_emu.stats.vm_binds++;
				ukshim_syncobj_mirror_push_all_local();
				break;
			case DRM_PANTHOR_BO_SYNC:
				panthor_bo_gen_flush_bo_sync((const struct drm_panthor_bo_sync *)arg);
				panthor_bo_gen_on_bo_sync((const struct drm_panthor_bo_sync *)arg);
				break;
			case DRM_PANTHOR_BO_CREATE: g_emu.stats.bo_creates++; break;
			case DRM_PANTHOR_TILER_HEAP_CREATE: g_emu.stats.tiler_heap_creates++; break;
			case DRM_PANTHOR_GROUP_CREATE: g_emu.stats.group_creates++; break;
			case DRM_PANTHOR_GROUP_SUBMIT: g_emu.stats.group_submits++; ukshim_syncobj_mirror_push_all_local(); break;
			default: break;
			}

			drm_ioctl_t *fn = ddev->driver->ioctls[panthor_id].func;
			const bool trace_ioctl =
				(panthor_id == DRM_PANTHOR_GROUP_SUBMIT ||
				 panthor_id == DRM_PANTHOR_VM_BIND ||
				 panthor_id == DRM_PANTHOR_BO_CREATE);
			const uint64_t t0 = trace_ioctl ? panthor_trace_begin() : 0ULL;
			pthread_mutex_unlock(&g_emu.lock);
			ret = fn(ddev, arg, filp);
			if (ret == 0 && panthor_id == DRM_PANTHOR_GROUP_SUBMIT && arg) {
				panthor_syncobj_tl_record_group_submit(filp, (const struct drm_panthor_group_submit *)arg);
			}
			if (ret == 0 && panthor_id == DRM_PANTHOR_VM_BIND && arg) {
				panthor_gpu_pt_sync_vm_bind_maps(filp, (const struct drm_panthor_vm_bind *)arg);
			}
			if (ret == 0 && panthor_id == DRM_PANTHOR_BO_CREATE && arg) {
				const struct drm_panthor_bo_create *bc =
					(const struct drm_panthor_bo_create *)arg;
				panthor_bo_gen_register_create(bc->handle,
					(bc->flags & DRM_PANTHOR_BO_NO_MMAP) != 0);
			}
			if (t0) {
				if (panthor_id == DRM_PANTHOR_GROUP_SUBMIT && arg) {
					const struct drm_panthor_group_submit *gs =
						(const struct drm_panthor_group_submit *)arg;
					panthor_trace_end(t0, "ioctl_group_submit",
					                  "group", gs->group_handle,
					                  "queues", gs->queue_submits.count);
				} else if (panthor_id == DRM_PANTHOR_VM_BIND && arg) {
					const struct drm_panthor_vm_bind *vb =
						(const struct drm_panthor_vm_bind *)arg;
					panthor_trace_end(t0, "ioctl_vm_bind",
					                  "vm", vb->vm_id,
					                  "ops", vb->ops.count);
				} else if (panthor_id == DRM_PANTHOR_BO_CREATE && arg) {
					const struct drm_panthor_bo_create *bc =
						(const struct drm_panthor_bo_create *)arg;
					panthor_trace_end(t0, "ioctl_bo_create",
					                  "size", bc->size,
					                  "flags", bc->flags);
				}
			}
			if (ret == 0 && panthor_id == DRM_PANTHOR_BO_MMAP_OFFSET && arg) {
				const struct drm_panthor_bo_mmap_offset *mo =
					(const struct drm_panthor_bo_mmap_offset *)arg;
				panthor_bo_gen_mark_mmapped(mo->handle);
			}
			if (ret == 0 && panthor_id == DRM_PANTHOR_SET_USER_MMIO_OFFSET && arg) {
				struct drm_panthor_set_user_mmio_offset *su =
					(struct drm_panthor_set_user_mmio_offset *)arg;
				pthread_mutex_lock(&g_emu.lock);
				slot->user_mmio_offset = su->offset;
				pthread_mutex_unlock(&g_emu.lock);
			}
			static int s_emu_dbg_panthor = -1;
			if (s_emu_dbg_panthor < 0) s_emu_dbg_panthor = (getenv("PANTHOR_EMU_DEBUG") != NULL) ? 1 : 0;
			if (s_emu_dbg_panthor) {
				fprintf(stderr, "[panthor_emu] panthor_ioctl nr=%d (%s) -> %d", panthor_id, ddev->driver->ioctls[panthor_id].name ? ddev->driver->ioctls[panthor_id].name : "?", ret);
				if (panthor_id == 0 && arg) {
					struct drm_panthor_dev_query *dq = (struct drm_panthor_dev_query *)arg;
					fprintf(stderr, " (type=%u size=%u ptr=0x%llx)", dq->type, dq->size, (unsigned long long)dq->pointer);
					if (dq->type == 1 && dq->pointer) {
						struct drm_panthor_csif_info *ci = (struct drm_panthor_csif_info *)(uintptr_t)dq->pointer;
						fprintf(stderr, " [csgs=%u cs=%u regs=%u sb=%u unpres=%u]", ci->csg_slot_count, ci->cs_slot_count, ci->cs_reg_count, ci->scoreboard_slot_count, ci->unpreserved_cs_reg_count);
					} else if (dq->type == 2 && dq->pointer) {
						struct drm_panthor_timestamp_info *ti = (struct drm_panthor_timestamp_info *)(uintptr_t)dq->pointer;
						fprintf(stderr, " [freq=%llu ts=%llu]", (unsigned long long)ti->timestamp_frequency, (unsigned long long)ti->current_timestamp);
					} else if (dq->type == 3 && dq->pointer) {
						struct drm_panthor_group_priorities_info *pi = (struct drm_panthor_group_priorities_info *)(uintptr_t)dq->pointer;
						fprintf(stderr, " [allowed_mask=0x%x]", pi->allowed_mask);
					}
				}
				fprintf(stderr, "\n");
			}
			if (ret < 0) {
				errno = -ret;
				return -1;
			}
			return 0;
		}
	}

	pthread_mutex_unlock(&g_emu.lock);
	errno = EINVAL;
	return -1;
}

void *panthor_emu_mmap_drm(void *addr, size_t len, int prot, int flags, int fd, int64_t off)
{
	pthread_mutex_lock(&g_emu.lock);
	struct emu_file_slot *slot = find_fd_locked(fd);
	if (!slot) {
		pthread_mutex_unlock(&g_emu.lock);
		errno = EBADF;
		return MAP_FAILED;
	}
	g_emu.stats.mmap_calls++;
	static int s_emu_dbg_mmap = -1;
	if (s_emu_dbg_mmap < 0) s_emu_dbg_mmap = (getenv("PANTHOR_EMU_DEBUG") != NULL) ? 1 : 0;
	if (s_emu_dbg_mmap) fprintf(stderr, "[panthor_emu] mmap fd=%d len=%zu off=0x%llx (user_mmio=0x%llx)\n", fd, len, (unsigned long long)off, (unsigned long long)slot->user_mmio_offset);

	uint64_t uoff = (uint64_t)off;
	/* 1. User MMIO flush_id page (offset == user_mmio_offset + 0 or DRM_PANTHOR_USER_FLUSH_ID_MMIO_OFFSET) */
	if (uoff == slot->user_mmio_offset ||
	    uoff == DRM_PANTHOR_USER_FLUSH_ID_MMIO_OFFSET ||
	    uoff == DRM_PANTHOR_USER_MMIO_OFFSET_64BIT ||
	    uoff == DRM_PANTHOR_USER_MMIO_OFFSET_32BIT) {
		void *p = mmap(addr, len ? len : PAGE_SIZE, PROT_READ | PROT_WRITE,
			       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (p != MAP_FAILED) {
			*(uint32_t *)p = 1U;
			pthread_mutex_lock(&g_mmaps_lock);
			for (int i = 0; i < EMU_MAX_MMAPS; i++) {
				if (!g_emu.mmaps[i].in_use) {
					g_emu.mmaps[i].in_use = true;
					g_emu.mmaps[i].addr = p;
					g_emu.mmaps[i].len = len ? len : PAGE_SIZE;
					break;
				}
			}
			pthread_mutex_unlock(&g_mmaps_lock);
		}
		pthread_mutex_unlock(&g_emu.lock);
		return p;
	}

	/* 2. GEM BO mmap_offset -> map the real memfd backing! */
	struct drm_gem_object *obj = ukshim_drm_gem_lookup_by_mmap_offset(&slot->drm_file, uoff);
	if (obj) {
		int memfd = -1;
		void *host_va = NULL;
		uint64_t bo_gpa = 0;
		size_t bo_sz = 0;
		int ret = ukshim_drm_gem_get_backing(obj, &memfd, &host_va, &bo_gpa, &bo_sz);
		drm_gem_object_put(obj);
		int map_fd = memfd;
		off_t map_off = 0;
		if (ret == 0 && map_fd < 0 && bo_gpa)
			map_fd = ukshim_phys_arena_get_slab_fd(bo_gpa, &map_off);
		if (ret == 0 && map_fd >= 0) {
			void *p = mmap(addr, len, prot, (flags & ~MAP_ANONYMOUS) | MAP_SHARED, map_fd, map_off);
			if (p != MAP_FAILED) {
				pthread_mutex_lock(&g_mmaps_lock);
				for (int i = 0; i < EMU_MAX_MMAPS; i++) {
					if (!g_emu.mmaps[i].in_use) {
						g_emu.mmaps[i].in_use = true;
						g_emu.mmaps[i].addr = p;
						g_emu.mmaps[i].len = len;
					__atomic_fetch_add(&g_panthor_bo_write_gen, 1, __ATOMIC_RELEASE);
						break;
					}
				}
				pthread_mutex_unlock(&g_mmaps_lock);
			}
			pthread_mutex_unlock(&g_emu.lock);
			return p;
		}
	}

	pthread_mutex_unlock(&g_emu.lock);
	errno = EINVAL;
	return MAP_FAILED;
}

int panthor_emu_munmap_drm(void *addr, size_t len)
{
	pthread_mutex_lock(&g_mmaps_lock);
	for (int i = 0; i < EMU_MAX_MMAPS; i++) {
		if (g_emu.mmaps[i].in_use && g_emu.mmaps[i].addr == addr) {
			g_emu.mmaps[i].in_use = false;
			__atomic_fetch_add(&g_emu.stats.munmap_calls, 1, __ATOMIC_RELAXED);
			pthread_mutex_unlock(&g_mmaps_lock);
			return munmap(addr, len);
		}
	}
	pthread_mutex_unlock(&g_mmaps_lock);
	return -1;
}

int panthor_emu_poll_drm(void *fds_ptr, unsigned long nfds, int timeout_ms)
{
	(void)timeout_ms;
	struct pollfd *fds = (struct pollfd *)fds_ptr;
	int ready = 0;
	for (unsigned long i = 0; i < nfds; i++) {
		if (panthor_emu_is_panthor_fd(fds[i].fd)) {
			fds[i].revents = fds[i].events & (POLLIN | POLLOUT);
			ready++;
		}
	}
	return ready;
}

void panthor_emu_get_stats(struct panthor_emu_stats *out_stats)
{
	if (!out_stats)
		return;
	pthread_mutex_lock(&g_emu.lock);
	*out_stats = g_emu.stats;
	if (g_emu.vgpu) {
		struct panthor_vgpu_stats vs;
		panthor_vgpu_get_stats(g_emu.vgpu, &vs);
		out_stats->csf_rings_executed = vs.csf_rings_executed;
		out_stats->shaders_executed = vs.shaders_executed;
		out_stats->csf_sync_ops = vs.csf_sync_ops;
		if (nterp_csf_bridge_report_mmu_stats)
			nterp_csf_bridge_report_mmu_stats(vs.tlb_hits, vs.tlb_misses, vs.lpae_walks);
	}
	pthread_mutex_unlock(&g_emu.lock);
}

void panthor_emu_reset_stats(void)
{
	pthread_mutex_lock(&g_emu.lock);
	memset(&g_emu.stats, 0, sizeof(g_emu.stats));
	pthread_mutex_unlock(&g_emu.lock);
}

void panthor_emu_reset_all(void)
{
	pthread_mutex_lock(&g_emu.lock);
	for (int i = 0; i < EMU_MAX_FDS; i++) {
		if (g_emu.files[i].in_use) {
			if (g_emu.ptdev && g_emu.ptdev->base.driver && g_emu.ptdev->base.driver->postclose)
				g_emu.ptdev->base.driver->postclose(&g_emu.ptdev->base, &g_emu.files[i].drm_file);
			ukshim_drm_file_fini(&g_emu.files[i].drm_file);
			g_emu.files[i].in_use = false;
		}
	}
	memset(&g_emu.stats, 0, sizeof(g_emu.stats));
	pthread_mutex_unlock(&g_emu.lock);
}

void panthor_emu_notify_fd_closed(int fd)
{
	ukshim_syncobj_notify_fd_closed(fd);
}

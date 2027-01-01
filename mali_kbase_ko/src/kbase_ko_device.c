#define _GNU_SOURCE
#include "kbase_ko_host_abi.h"
#include "kbase_ko_lifted_bridge.h"
#include "mali_emu_log.h"
#include "generated/kbase_uapi_ioctls_gen.h"
#include "mali_uapi_recorder.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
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

#define KBASE_MAX_EVENTS 64U

#define KBASE_KO_MAX_ACTIVE_CTXS 64U

struct kbase_ko_context;

struct kbase_ko_device {
	struct kbase_ko_host_abi abi;
	pthread_mutex_t lock;
	uint32_t next_ctx_id;
	struct kbase_ko_stats stats;
	void *kbdev;
	pthread_mutex_t csf_worker_lock;
	pthread_cond_t csf_worker_cv;
	pthread_cond_t csf_worker_idle_cv;
	pthread_t csf_worker_thread;
	bool csf_worker_started;
	bool csf_worker_stop;
	bool csf_worker_running;
	uint64_t csf_worker_pending_gen;
	uint64_t csf_worker_done_gen;
	uint64_t csf_worker_async_drains;
	pthread_t csf_worker_tid;
	struct kbase_ko_context *active_ctxs[KBASE_KO_MAX_ACTIVE_CTXS];
};

struct kbase_ko_context {
	struct kbase_ko_device *dev;
	pthread_mutex_t lock;
	uint32_t id;
	void *as_handle;
	int event_fd;
	pthread_mutex_t event_lock;
	void *user_reg_page;
	void *lifted_ctx;
	bool closing;
};

extern void kbase_ko_register_user_doorbell_hook(void (*fn)(void *kbdev, int doorbell_nr));
extern void nterp_csf_bridge_flush_pending(void) __attribute__((weak));
extern void nterp_csf_bridge_flush_va_range(uint64_t guest_va, size_t size_bytes) __attribute__((weak));
extern void nterp_csf_bridge_notify_va_unmap(uint32_t as_nr, uint64_t guest_va, size_t size_bytes) __attribute__((weak));
static pthread_mutex_t g_ko_dev_registry_lock = PTHREAD_MUTEX_INITIALIZER;

/**
 * Leaf-locked registry of Mali `/dev/mali0` VMAs returned by `kbase_ko_mmap()`.
 * `g_kbase_vma_lock` is strictly a leaf lock (never held across `kctx->lock`,
 * CSF execution, `vulkend`, or any syscall/allocator call) so `LD_PRELOAD`
 * `munmap()` can filter out non-Mali host unmaps in O(1) without touching
 * `kctx->lock`.
 */
#define KBASE_KO_MAX_TRACKED_VMAS 8192U
struct kbase_ko_tracked_vma {
	const void *addr;
	size_t len;
	struct kbase_ko_context *kctx;
};
static pthread_mutex_t g_kbase_vma_lock = PTHREAD_MUTEX_INITIALIZER;

/* Phase 8D: Per-BO CPU-write generation tracking for Mali DDK (kbase). */
#define KBASE_BO_GEN_SLOTS 4096
struct kbase_bo_gen_entry {
	_Atomic uint32_t in_use;
	uint64_t cookie;
	uint64_t va_start;
	uint64_t va_end;
	uint64_t size_bytes;
	uint64_t write_gen;
	bool no_mmap;
	_Atomic uint32_t cpu_touched;
};
static pthread_mutex_t g_kbase_bo_gen_lock = PTHREAD_MUTEX_INITIALIZER;
static struct kbase_bo_gen_entry g_kbase_bo_gen_slots[KBASE_BO_GEN_SLOTS];
static _Atomic uint64_t g_kbase_bo_write_gen = 1;

static void kbase_bo_gen_register(uint64_t gpu_va_or_cookie, uint64_t size_bytes, bool no_mmap, bool is_same_va)
{
	if (gpu_va_or_cookie == 0 || size_bytes == 0)
		return;
	uint64_t va_start = is_same_va ? 0ULL : gpu_va_or_cookie;
	uint64_t va_end = is_same_va ? 0ULL : (gpu_va_or_cookie + size_bytes);
	uint64_t cookie = is_same_va ? gpu_va_or_cookie : 0ULL;
	pthread_mutex_lock(&g_kbase_bo_gen_lock);
	int free_idx = -1;
	for (int i = 0; i < KBASE_BO_GEN_SLOTS; i++) {
		if (atomic_load_explicit(&g_kbase_bo_gen_slots[i].in_use, memory_order_relaxed) &&
		    ((!is_same_va && g_kbase_bo_gen_slots[i].va_start == va_start) ||
		     (is_same_va && g_kbase_bo_gen_slots[i].cookie == cookie))) {
			atomic_store_explicit(&g_kbase_bo_gen_slots[i].in_use, 0, memory_order_release);
			g_kbase_bo_gen_slots[i].va_start = va_start;
			g_kbase_bo_gen_slots[i].va_end = va_end;
			g_kbase_bo_gen_slots[i].size_bytes = size_bytes;
			g_kbase_bo_gen_slots[i].no_mmap = no_mmap;
			atomic_store_explicit(&g_kbase_bo_gen_slots[i].cpu_touched, 0, memory_order_relaxed);
			g_kbase_bo_gen_slots[i].write_gen++;
			atomic_store_explicit(&g_kbase_bo_gen_slots[i].in_use, 1, memory_order_release);
			pthread_mutex_unlock(&g_kbase_bo_gen_lock);
			return;
		}
		if (!atomic_load_explicit(&g_kbase_bo_gen_slots[i].in_use, memory_order_relaxed) && free_idx < 0)
			free_idx = i;
	}
	if (free_idx >= 0) {
		g_kbase_bo_gen_slots[free_idx].cookie = cookie;
		g_kbase_bo_gen_slots[free_idx].va_start = va_start;
		g_kbase_bo_gen_slots[free_idx].va_end = va_end;
		g_kbase_bo_gen_slots[free_idx].size_bytes = size_bytes;
		g_kbase_bo_gen_slots[free_idx].write_gen = 1;
		g_kbase_bo_gen_slots[free_idx].no_mmap = no_mmap;
		atomic_store_explicit(&g_kbase_bo_gen_slots[free_idx].cpu_touched, 0, memory_order_relaxed);
		atomic_store_explicit(&g_kbase_bo_gen_slots[free_idx].in_use, 1, memory_order_release);
	}
	pthread_mutex_unlock(&g_kbase_bo_gen_lock);
}

/* Async-signal-safe: called from kbase_ko_handle_cpu_fault() on first CPU touch
 * of a writable VMA (and from kbase_ko_lifted_mmap for pre-mapped UMM/USER_BUF). */
void kbase_bo_gen_notify_cpu_touch(uint64_t va)
{
	if (va == 0)
		return;
	for (int i = 0; i < KBASE_BO_GEN_SLOTS; i++) {
		if (!atomic_load_explicit(&g_kbase_bo_gen_slots[i].in_use, memory_order_acquire))
			continue;
		uint64_t s = g_kbase_bo_gen_slots[i].va_start;
		uint64_t e = g_kbase_bo_gen_slots[i].va_end;
		if (e != 0 && va >= s && va < e) {
			atomic_store_explicit(&g_kbase_bo_gen_slots[i].cpu_touched, 1, memory_order_release);
			atomic_fetch_add_explicit(&g_kbase_bo_write_gen, 1, memory_order_release);
			return;
		}
	}
}

/* Bind SAME_VA cookie to its assigned GPU/CPU VA. Normal kbase VMAs start
 * PROT_NONE until demand-faulted in kbase_ko_handle_cpu_fault(), so cpu_touched
 * remains 0 until an actual CPU access occurs (or eager_cpu_mapped is true). */
static void kbase_bo_gen_bind_mmap(uint64_t mmap_off, uint64_t mapped_va, size_t length, bool eager_cpu_mapped)
{
	if (mapped_va == 0 || length == 0)
		return;
	pthread_mutex_lock(&g_kbase_bo_gen_lock);
	int free_idx = -1;
	bool matched = false;
	for (int i = 0; i < KBASE_BO_GEN_SLOTS; i++) {
		if (!atomic_load_explicit(&g_kbase_bo_gen_slots[i].in_use, memory_order_relaxed)) {
			if (free_idx < 0) free_idx = i;
			continue;
		}
		if (mmap_off != 0 && g_kbase_bo_gen_slots[i].cookie == mmap_off) {
			uint64_t sz = g_kbase_bo_gen_slots[i].size_bytes ? g_kbase_bo_gen_slots[i].size_bytes : (uint64_t)length;
			atomic_store_explicit(&g_kbase_bo_gen_slots[i].in_use, 0, memory_order_release);
			g_kbase_bo_gen_slots[i].va_start = mapped_va;
			g_kbase_bo_gen_slots[i].va_end = mapped_va + sz;
			g_kbase_bo_gen_slots[i].cookie = 0;
			if (eager_cpu_mapped)
				atomic_store_explicit(&g_kbase_bo_gen_slots[i].cpu_touched, 1, memory_order_relaxed);
			g_kbase_bo_gen_slots[i].write_gen++;
			atomic_store_explicit(&g_kbase_bo_gen_slots[i].in_use, 1, memory_order_release);
			matched = true;
			break;
		}
	}
	if (!matched) {
		for (int i = 0; i < KBASE_BO_GEN_SLOTS; i++) {
			if (!atomic_load_explicit(&g_kbase_bo_gen_slots[i].in_use, memory_order_relaxed))
				continue;
			if (g_kbase_bo_gen_slots[i].va_end != 0 &&
			    mmap_off >= g_kbase_bo_gen_slots[i].va_start &&
			    mmap_off < g_kbase_bo_gen_slots[i].va_end) {
				if (eager_cpu_mapped)
					atomic_store_explicit(&g_kbase_bo_gen_slots[i].cpu_touched, 1, memory_order_release);
				g_kbase_bo_gen_slots[i].write_gen++;
				matched = true;
				break;
			}
		}
	}
	if (!matched && free_idx >= 0) {
		g_kbase_bo_gen_slots[free_idx].cookie = 0;
		g_kbase_bo_gen_slots[free_idx].va_start = mapped_va;
		g_kbase_bo_gen_slots[free_idx].va_end = mapped_va + (uint64_t)length;
		g_kbase_bo_gen_slots[free_idx].size_bytes = (uint64_t)length;
		g_kbase_bo_gen_slots[free_idx].write_gen = 1;
		g_kbase_bo_gen_slots[free_idx].no_mmap = false;
		/* Unmatched mmaps (e.g. MEM_IMPORT UMM/USER_BUF) are eagerly CPU-mapped. */
		atomic_store_explicit(&g_kbase_bo_gen_slots[free_idx].cpu_touched, 1, memory_order_relaxed);
		atomic_store_explicit(&g_kbase_bo_gen_slots[free_idx].in_use, 1, memory_order_release);
	}
	pthread_mutex_unlock(&g_kbase_bo_gen_lock);
}

static bool kbase_bo_gen_lookup_range(uint64_t gpu_va, uint64_t *out_va_start, size_t *out_size)
{
	if (gpu_va == 0)
		return false;
	bool found = false;
	pthread_mutex_lock(&g_kbase_bo_gen_lock);
	for (int i = 0; i < KBASE_BO_GEN_SLOTS; i++) {
		if (!atomic_load_explicit(&g_kbase_bo_gen_slots[i].in_use, memory_order_relaxed))
			continue;
		if (gpu_va >= g_kbase_bo_gen_slots[i].va_start && gpu_va < g_kbase_bo_gen_slots[i].va_end) {
			if (out_va_start)
				*out_va_start = g_kbase_bo_gen_slots[i].va_start;
			if (out_size)
				*out_size = (size_t)(g_kbase_bo_gen_slots[i].va_end - g_kbase_bo_gen_slots[i].va_start);
			found = true;
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_bo_gen_lock);
	return found;
}

static void kbase_bo_gen_bump_va(uint64_t gpu_va, bool remove_entry)
{
	if (gpu_va == 0) {
		atomic_fetch_add_explicit(&g_kbase_bo_write_gen, 1, memory_order_release);
		return;
	}
	pthread_mutex_lock(&g_kbase_bo_gen_lock);
	for (int i = 0; i < KBASE_BO_GEN_SLOTS; i++) {
		if (!atomic_load_explicit(&g_kbase_bo_gen_slots[i].in_use, memory_order_relaxed))
			continue;
		if (gpu_va >= g_kbase_bo_gen_slots[i].va_start && gpu_va < g_kbase_bo_gen_slots[i].va_end) {
			g_kbase_bo_gen_slots[i].write_gen++;
			if (remove_entry)
				atomic_store_explicit(&g_kbase_bo_gen_slots[i].in_use, 0, memory_order_release);
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_bo_gen_lock);
}

/* Flush pending GPU-resident surfaces and clear BDA/AFBC caches before a kbase VA
 * range is unmapped or freed so recycled VAs never alias stale GPU state. */
static void kbase_ko_flush_and_unmap_va(uint64_t gpu_va, size_t size_bytes)
{
	if (gpu_va == 0 || size_bytes == 0)
		return;
	if (nterp_csf_bridge_flush_va_range)
		nterp_csf_bridge_flush_va_range(gpu_va, size_bytes);
	if (nterp_csf_bridge_notify_va_unmap)
		nterp_csf_bridge_notify_va_unmap(UINT32_MAX, gpu_va, size_bytes);
}

/* Flush dirty GPU-resident surfaces covering a KBASE_IOCTL_MEM_SYNC range before
 * CPU access, matching panthor_bo_gen_flush_bo_sync(). */
static void kbase_ko_flush_mem_sync(const struct kbase_ioctl_mem_sync *ms)
{
	if (!ms)
		return;
	if (ms->gpu_va != 0 && ms->size > 0 && nterp_csf_bridge_flush_va_range) {
		nterp_csf_bridge_flush_va_range(ms->gpu_va, (size_t)ms->size);
		return;
	}
	uint64_t va0 = 0;
	size_t sz0 = 0;
	if (ms->gpu_va != 0 && kbase_bo_gen_lookup_range(ms->gpu_va, &va0, &sz0) &&
	    sz0 > 0 && nterp_csf_bridge_flush_va_range) {
		nterp_csf_bridge_flush_va_range(va0, sz0);
		return;
	}
	if (nterp_csf_bridge_flush_pending)
		nterp_csf_bridge_flush_pending();
}

bool kbase_emu_lookup_bo_gen(uint64_t gpu_va, size_t len, uint64_t *out_gen, bool *out_no_mmap)
{
	if (!out_gen || len == 0)
		return false;
	uint64_t va_end = gpu_va + (uint64_t)len;
	pthread_mutex_lock(&g_kbase_bo_gen_lock);
	for (int i = 0; i < KBASE_BO_GEN_SLOTS; i++) {
		if (!atomic_load_explicit(&g_kbase_bo_gen_slots[i].in_use, memory_order_relaxed))
			continue;
		if (g_kbase_bo_gen_slots[i].va_end != 0 &&
		    gpu_va >= g_kbase_bo_gen_slots[i].va_start && va_end <= g_kbase_bo_gen_slots[i].va_end) {
			uint64_t g = g_kbase_bo_gen_slots[i].write_gen;
			bool nm = g_kbase_bo_gen_slots[i].no_mmap || (atomic_load_explicit(&g_kbase_bo_gen_slots[i].cpu_touched, memory_order_acquire) == 0);
			pthread_mutex_unlock(&g_kbase_bo_gen_lock);
			if (!nm)
				g ^= (atomic_load_explicit(&g_kbase_bo_write_gen, memory_order_acquire) << 32);
			*out_gen = g ? g : 1ULL;
			if (out_no_mmap) *out_no_mmap = nm;
			return true;
		}
	}
	pthread_mutex_unlock(&g_kbase_bo_gen_lock);
	uint64_t fallback = atomic_load_explicit(&g_kbase_bo_write_gen, memory_order_acquire);
	*out_gen = fallback;
	if (out_no_mmap) *out_no_mmap = false;
	return (fallback != 0);
}
static struct kbase_ko_tracked_vma g_kbase_vmas[KBASE_KO_MAX_TRACKED_VMAS];
static size_t g_kbase_vma_count = 0;
static bool g_kbase_vma_overflow = false;

static __thread struct kbase_ko_context *t_kbase_locked_kctx = NULL;

static inline void kctx_lock(struct kbase_ko_context *kctx)
{
	pthread_mutex_lock(&kctx->lock);
	t_kbase_locked_kctx = kctx;
}

static inline void kctx_unlock(struct kbase_ko_context *kctx)
{
	if (t_kbase_locked_kctx == kctx)
		t_kbase_locked_kctx = NULL;
	pthread_mutex_unlock(&kctx->lock);
}

static void kbase_ko_vma_register(const void *addr, size_t len, struct kbase_ko_context *kctx)
{
	if (!addr || addr == MAP_FAILED || !kctx)
		return;
	pthread_mutex_lock(&g_kbase_vma_lock);
	for (size_t i = 0; i < g_kbase_vma_count; i++) {
		if (g_kbase_vmas[i].addr == addr && g_kbase_vmas[i].kctx == kctx) {
			if (len > g_kbase_vmas[i].len)
				g_kbase_vmas[i].len = len;
			pthread_mutex_unlock(&g_kbase_vma_lock);
			return;
		}
	}
	if (g_kbase_vma_count < KBASE_KO_MAX_TRACKED_VMAS) {
		g_kbase_vmas[g_kbase_vma_count].addr = addr;
		g_kbase_vmas[g_kbase_vma_count].len = len;
		g_kbase_vmas[g_kbase_vma_count].kctx = kctx;
		g_kbase_vma_count++;
	} else {
		g_kbase_vma_overflow = true;
	}
	pthread_mutex_unlock(&g_kbase_vma_lock);
}

static void kbase_ko_vma_unregister(const void *addr, struct kbase_ko_context *kctx)
{
	if (!addr)
		return;
	pthread_mutex_lock(&g_kbase_vma_lock);
	for (size_t i = 0; i < g_kbase_vma_count; i++) {
		if (g_kbase_vmas[i].addr == addr && (!kctx || g_kbase_vmas[i].kctx == kctx)) {
			g_kbase_vma_count--;
			g_kbase_vmas[i] = g_kbase_vmas[g_kbase_vma_count];
			break;
		}
	}
	pthread_mutex_unlock(&g_kbase_vma_lock);
}

static void kbase_ko_vma_purge_ctx(struct kbase_ko_context *kctx)
{
	if (!kctx)
		return;
	pthread_mutex_lock(&g_kbase_vma_lock);
	size_t i = 0;
	while (i < g_kbase_vma_count) {
		if (g_kbase_vmas[i].kctx == kctx) {
			g_kbase_vma_count--;
			g_kbase_vmas[i] = g_kbase_vmas[g_kbase_vma_count];
		} else {
			i++;
		}
	}
	pthread_mutex_unlock(&g_kbase_vma_lock);
}

bool kbase_ko_is_tracked_vma(const void *addr, struct kbase_ko_context **out_ctx)
{
	if (out_ctx)
		*out_ctx = NULL;
	if (!addr || addr == MAP_FAILED)
		return false;
	uintptr_t target = (uintptr_t)addr;
	pthread_mutex_lock(&g_kbase_vma_lock);
	for (size_t i = 0; i < g_kbase_vma_count; i++) {
		uintptr_t base = (uintptr_t)g_kbase_vmas[i].addr;
		if (target >= base && target < base + g_kbase_vmas[i].len) {
			if (out_ctx)
				*out_ctx = g_kbase_vmas[i].kctx;
			pthread_mutex_unlock(&g_kbase_vma_lock);
			return true;
		}
	}
	bool overflow = g_kbase_vma_overflow;
	pthread_mutex_unlock(&g_kbase_vma_lock);
	/* If the fixed table ever overflowed, only fall back to scanning contexts
	 * when the calling thread does not already hold a kctx->lock. */
	return overflow && (t_kbase_locked_kctx == NULL);
}
static struct kbase_ko_device *g_ko_active_devs[16];

static void drain_runnable_cs_queues_unlocked(struct kbase_ko_context *kctx);

static void kbase_ko_csf_worker_wake(struct kbase_ko_device *dev)
{
	if (!dev || !dev->csf_worker_started)
		return;
	pthread_mutex_lock(&dev->csf_worker_lock);
	dev->csf_worker_pending_gen++;
	pthread_cond_signal(&dev->csf_worker_cv);
	pthread_mutex_unlock(&dev->csf_worker_lock);
}

void kbase_ko_csf_worker_flush(struct kbase_ko_device *dev)
{
	if (!dev || !dev->csf_worker_started)
		return;
	pthread_mutex_lock(&dev->csf_worker_lock);
	if (pthread_equal(pthread_self(), dev->csf_worker_tid)) {
		pthread_mutex_unlock(&dev->csf_worker_lock);
		return;
	}
	uint64_t target = dev->csf_worker_pending_gen;
	while (!dev->csf_worker_stop &&
	       (dev->csf_worker_done_gen < target || dev->csf_worker_running)) {
		pthread_cond_wait(&dev->csf_worker_idle_cv, &dev->csf_worker_lock);
	}
	pthread_mutex_unlock(&dev->csf_worker_lock);
}

uint64_t kbase_ko_csf_worker_get_async_drains(struct kbase_ko_device *dev)
{
	if (!dev)
		return 0;
	pthread_mutex_lock(&dev->csf_worker_lock);
	uint64_t n = dev->csf_worker_async_drains;
	pthread_mutex_unlock(&dev->csf_worker_lock);
	return n;
}

static void kbase_ko_on_user_doorbell_mmio(void *kbdev, int doorbell_nr)
{
	(void)doorbell_nr;
	struct kbase_ko_device *targets[16];
	size_t n_targets = 0;
	pthread_mutex_lock(&g_ko_dev_registry_lock);
	for (size_t i = 0; i < 16; i++) {
		if (g_ko_active_devs[i] && (!kbdev || g_ko_active_devs[i]->kbdev == kbdev)) {
			targets[n_targets++] = g_ko_active_devs[i];
			if (kbdev)
				break;
		}
	}
	/* If kbdev was a non-matching model pointer (e.g. no_mali doorbell 0), wake all active devs. */
	if (n_targets == 0 && kbdev) {
		for (size_t i = 0; i < 16; i++) {
			if (g_ko_active_devs[i])
				targets[n_targets++] = g_ko_active_devs[i];
		}
	}
	pthread_mutex_unlock(&g_ko_dev_registry_lock);
	for (size_t i = 0; i < n_targets; i++)
		kbase_ko_csf_worker_wake(targets[i]);
}

static void *kbase_ko_csf_worker_main(void *arg)
{
	struct kbase_ko_device *dev = (struct kbase_ko_device *)arg;
	pthread_mutex_lock(&dev->csf_worker_lock);
	dev->csf_worker_tid = pthread_self();
	for (;;) {
		while (!dev->csf_worker_stop &&
		       dev->csf_worker_done_gen == dev->csf_worker_pending_gen) {
			pthread_cond_wait(&dev->csf_worker_cv, &dev->csf_worker_lock);
		}
		if (dev->csf_worker_stop)
			break;
		uint64_t target_gen = dev->csf_worker_pending_gen;
		struct kbase_ko_context *ctxs[KBASE_KO_MAX_ACTIVE_CTXS];
		size_t n_ctxs = 0;
		for (size_t i = 0; i < KBASE_KO_MAX_ACTIVE_CTXS; i++) {
			if (dev->active_ctxs[i] && !dev->active_ctxs[i]->closing)
				ctxs[n_ctxs++] = dev->active_ctxs[i];
		}
		dev->csf_worker_running = true;
		pthread_mutex_unlock(&dev->csf_worker_lock);

		if (dev->abi.csf.ring_doorbell)
			dev->abi.csf.ring_doorbell(dev->abi.ctx, 1U);
		for (size_t i = 0; i < n_ctxs; i++) {
			struct kbase_ko_context *kctx = ctxs[i];
			kctx_lock(kctx);
			if (!kctx->closing && kctx->lifted_ctx)
				drain_runnable_cs_queues_unlocked(kctx);
			kctx_unlock(kctx);
		}

		pthread_mutex_lock(&dev->csf_worker_lock);
		dev->csf_worker_done_gen = target_gen;
		dev->csf_worker_async_drains++;
		dev->csf_worker_running = false;
		pthread_cond_broadcast(&dev->csf_worker_idle_cv);
	}
	dev->csf_worker_running = false;
	pthread_cond_broadcast(&dev->csf_worker_idle_cv);
	pthread_mutex_unlock(&dev->csf_worker_lock);
	return NULL;
}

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
	pthread_mutex_init(&dev->csf_worker_lock, NULL);
	pthread_cond_init(&dev->csf_worker_cv, NULL);
	pthread_cond_init(&dev->csf_worker_idle_cv, NULL);
	pthread_mutex_lock(&g_ko_dev_registry_lock);
	for (size_t i = 0; i < 16; i++) {
		if (!g_ko_active_devs[i]) {
			g_ko_active_devs[i] = dev;
			break;
		}
	}
	pthread_mutex_unlock(&g_ko_dev_registry_lock);
	kbase_ko_register_user_doorbell_hook(kbase_ko_on_user_doorbell_mmio);
	if (pthread_create(&dev->csf_worker_thread, NULL, kbase_ko_csf_worker_main, dev) == 0)
		dev->csf_worker_started = true;
	return dev;
}

void kbase_ko_device_destroy(struct kbase_ko_device *dev)
{
	if (!dev)
		return;
	pthread_mutex_lock(&g_ko_dev_registry_lock);
	for (size_t i = 0; i < 16; i++) {
		if (g_ko_active_devs[i] == dev) {
			g_ko_active_devs[i] = NULL;
			break;
		}
	}
	pthread_mutex_unlock(&g_ko_dev_registry_lock);
	if (dev->csf_worker_started) {
		pthread_mutex_lock(&dev->csf_worker_lock);
		dev->csf_worker_stop = true;
		pthread_cond_broadcast(&dev->csf_worker_cv);
		pthread_mutex_unlock(&dev->csf_worker_lock);
		pthread_join(dev->csf_worker_thread, NULL);
		dev->csf_worker_started = false;
	}
	pthread_cond_destroy(&dev->csf_worker_idle_cv);
	pthread_cond_destroy(&dev->csf_worker_cv);
	pthread_mutex_destroy(&dev->csf_worker_lock);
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

static void kctx_signal_cpu_event_and_fd(struct kbase_ko_context *kctx)
{
	if (!kctx || !kctx->dev)
		return;
	struct kbase_ko_device *dev = kctx->dev;
	pthread_mutex_lock(&kctx->event_lock);
	if (kctx->lifted_ctx)
		kbase_ko_lifted_signal_cpu_event(kctx->lifted_ctx);
	if (kctx->event_fd >= 0 && dev->abi.os.signal_event_fd &&
	    (!kctx->lifted_ctx || kbase_ko_lifted_poll(kctx->lifted_ctx) > 0)) {
		dev->abi.os.signal_event_fd(dev->abi.ctx, kctx->event_fd);
	}
	pthread_mutex_unlock(&kctx->event_lock);
}

static void csf_drain_bridge_cb(void *owner_ctx)
{
	struct kbase_ko_context *kctx = (struct kbase_ko_context *)owner_ctx;
	if (!kctx || !kctx->dev)
		return;
	if (kctx->dev->abi.csf.ring_doorbell)
		kctx->dev->abi.csf.ring_doorbell(kctx->dev->abi.ctx, 1U);
	drain_runnable_cs_queues_unlocked(kctx);
}

static void csf_release_queue_bridge_cb(void *owner_ctx, void *user_io_pages, void *cs_state)
{
	struct kbase_ko_context *kctx = (struct kbase_ko_context *)owner_ctx;
	if (!kctx || !kctx->dev)
		return;
	struct kbase_ko_device *dev = kctx->dev;
	if (cs_state && dev->abi.csf.destroy_cs_state)
		dev->abi.csf.destroy_cs_state(dev->abi.ctx, cs_state);
	if (user_io_pages)
		dev->abi.os.free_pages(dev->abi.ctx, user_io_pages, 3);
}

static void *csf_alloc_user_io_cb(void *owner_ctx)
{
	struct kbase_ko_context *kctx = (struct kbase_ko_context *)owner_ctx;
	if (!kctx || !kctx->dev)
		return NULL;
	uint64_t phys = 0;
	return kctx->dev->abi.os.alloc_pages(kctx->dev->abi.ctx, 3, &phys);
}

static void *csf_create_cs_state_cb(void *owner_ctx)
{
	struct kbase_ko_context *kctx = (struct kbase_ko_context *)owner_ctx;
	if (!kctx || !kctx->dev || !kctx->dev->abi.csf.create_cs_state)
		return NULL;
	return kctx->dev->abi.csf.create_cs_state(kctx->dev->abi.ctx);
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
	pthread_mutex_init(&kctx->event_lock, NULL);
	kctx->event_fd = dev->abi.os.alloc_event_fd ? dev->abi.os.alloc_event_fd(dev->abi.ctx) : -1;
	kctx->lifted_ctx = kbase_ko_lifted_open(dev->kbdev, kctx,
						csf_drain_bridge_cb,
						csf_release_queue_bridge_cb,
						NULL,
						NULL);
	if (kctx->lifted_ctx && kctx->event_fd >= 0)
		kbase_ko_lifted_bind_event_fd(kctx->lifted_ctx, kctx->event_fd);
	if (kctx->as_handle && kctx->lifted_ctx)
		kbase_ko_default_as_bind_lifted(kctx->as_handle, kctx->lifted_ctx, dev->kbdev);

	uint64_t phys = 0;
	kctx->user_reg_page = dev->abi.os.alloc_pages(dev->abi.ctx, 1, &phys);
	if (kctx->user_reg_page) {
		/* Upstream mali_kbase_csf.c initializes USER_REG_PAGE[LATEST_FLUSH] to
		 * POWER_DOWN_LATEST_FLUSH_VALUE (1). */
		*(uint32_t *)kctx->user_reg_page = 1u;
	}
	pthread_mutex_lock(&dev->csf_worker_lock);
	for (size_t i = 0; i < KBASE_KO_MAX_ACTIVE_CTXS; i++) {
		if (!dev->active_ctxs[i]) {
			dev->active_ctxs[i] = kctx;
			break;
		}
	}
	pthread_mutex_unlock(&dev->csf_worker_lock);
	return kctx;
}

void kbase_ko_close(struct kbase_ko_context *kctx)
{
	if (!kctx)
		return;
	struct kbase_ko_device *dev = kctx->dev;
	if (dev && dev->csf_worker_started) {
		pthread_mutex_lock(&dev->csf_worker_lock);
		kctx->closing = true;
		for (size_t i = 0; i < KBASE_KO_MAX_ACTIVE_CTXS; i++) {
			if (dev->active_ctxs[i] == kctx) {
				dev->active_ctxs[i] = NULL;
				break;
			}
		}
		while (dev->csf_worker_running)
			pthread_cond_wait(&dev->csf_worker_idle_cv, &dev->csf_worker_lock);
		pthread_mutex_unlock(&dev->csf_worker_lock);
	}
	kbase_ko_vma_purge_ctx(kctx);
	if (kctx->as_handle)
		kbase_ko_default_as_bind_lifted(kctx->as_handle, NULL, NULL);
	if (kctx->lifted_ctx) {
		kbase_ko_lifted_close(kctx->lifted_ctx);
		kctx->lifted_ctx = NULL;
	}
	if (kctx->user_reg_page)
		dev->abi.os.free_pages(dev->abi.ctx, kctx->user_reg_page, 1);
	if (kctx->as_handle)
		dev->abi.mmu.destroy_as(dev->abi.ctx, kctx->as_handle);
	if (kctx->event_fd >= 0 && dev->abi.os.close_event_fd)
		dev->abi.os.close_event_fd(dev->abi.ctx, kctx->event_fd);
	pthread_mutex_destroy(&kctx->event_lock);
	pthread_mutex_destroy(&kctx->lock);
	free(kctx);
}

struct kbase_drain_pass_ctx {
	struct kbase_ko_context *kctx;
	bool progress;
};

static void drain_one_lifted_queue_cb(void *user,
				      uint32_t slot_idx,
				      uint64_t buffer_gpu_va,
				      uint32_t buffer_size,
				      uint8_t group_handle,
				      uint8_t csi_index,
				      void *user_io_pages,
				      void *cs_state,
				      bool *blocked,
				      uint64_t *pending_extract,
				      int doorbell_nr)
{
	(void)doorbell_nr;
	struct kbase_drain_pass_ctx *pctx = (struct kbase_drain_pass_ctx *)user;
	struct kbase_ko_context *kctx = pctx->kctx;
	struct kbase_ko_device *dev = kctx->dev;
	if (!user_io_pages || !cs_state)
		return;

	size_t csi_slot_off = (size_t)csi_index * 16U;
	volatile uint64_t *p_insert =
		(volatile uint64_t *)((uint8_t *)user_io_pages + LOCAL_PAGE_SIZE + csi_slot_off);
	volatile uint64_t *p_extract =
		(volatile uint64_t *)((uint8_t *)user_io_pages + 2ULL * LOCAL_PAGE_SIZE + csi_slot_off);
	if (csi_slot_off != 0 && *p_insert == 0 &&
	    *(volatile uint64_t *)((uint8_t *)user_io_pages + LOCAL_PAGE_SIZE) != 0) {
		p_insert = (volatile uint64_t *)((uint8_t *)user_io_pages + LOCAL_PAGE_SIZE);
		p_extract = (volatile uint64_t *)((uint8_t *)user_io_pages + 2ULL * LOCAL_PAGE_SIZE);
	}
	uint64_t ins = *p_insert;
	uint64_t ext = *p_extract;
	if (!(*blocked) && ins <= ext)
		return;

	struct kbase_ko_csf_queue_desc desc = {
		.buffer_gpu_va = buffer_gpu_va,
		.buffer_size = buffer_size,
		.insert_offset = ins,
		.extract_offset = ext,
		.group_handle = group_handle,
		.csi_index = csi_index,
		.exec_ops = &dev->abi.exec,
	};
	MaliCsfExecStats delta;
	memset(&delta, 0, sizeof(delta));
	bool still_blocked = false;
	uint64_t cur = (*blocked) ? (*pending_extract) : ext;

	if ((*blocked) && dev->abi.csf.resume_queue) {
		dev->abi.csf.resume_queue(dev->abi.ctx, kctx->as_handle,
					  cs_state, &desc, &cur,
					  &still_blocked, &delta);
		if (!still_blocked)
			*p_extract = cur;
	}
	if (!still_blocked && cur < ins && dev->abi.csf.exec_queue) {
		dev->abi.csf.exec_queue(dev->abi.ctx, kctx->as_handle,
					cs_state, &desc, &cur,
					&still_blocked, &delta);
		if (!still_blocked)
			*p_extract = cur;
	}

	*blocked = still_blocked;
	*pending_extract = cur;
	mali_emu_log_printf(MALI_EMU_LOG_VERBOSE, MALI_EMU_CAT_CSF,
		"csf_drain q=%u ins=%llu ext=%llu->%llu syncs=%llu faults=%llu blocked=%d",
		slot_idx, (unsigned long long)ins, (unsigned long long)ext, (unsigned long long)cur,
		(unsigned long long)delta.sync_ops, (unsigned long long)delta.fault_ops, (int)still_blocked);
	if (!still_blocked || delta.sync_ops > 0) {
		pctx->progress = true;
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

static void drain_runnable_cs_queues_unlocked(struct kbase_ko_context *kctx)
{
	const int max_passes = 1024;
	for (int pass = 0; pass < max_passes; pass++) {
		struct kbase_drain_pass_ctx pctx = { .kctx = kctx, .progress = false };
		kbase_ko_lifted_csf_foreach_bound_queue(kctx->lifted_ctx,
							drain_one_lifted_queue_cb, &pctx);
		if (pctx.progress)
			kctx_signal_cpu_event_and_fd(kctx);
		if (!pctx.progress)
			break;
		if (pass + 1 == max_passes) {
			mali_emu_log_printf(MALI_EMU_LOG_ERROR, MALI_EMU_CAT_CSF,
				"[EMU_FAIL_LOUD] csf_drain hit max_passes=%d while queues still making progress",
				max_passes);
		}
	}
}

struct kcpu_wva_snap {
	uint64_t before[64];
	uint32_t count;
};

static void kcpu_pre_enqueue_snapshot_unlocked(struct kbase_ko_context *kctx,
					       const struct kbase_ioctl_kcpu_queue_enqueue *enq,
					       struct kcpu_wva_snap *snap)
{
	snap->count = 0;
	if (!kctx || !kctx->dev || !enq || !enq->addr || enq->nr_commands != 1)
		return;
	struct kbase_ko_device *dev = kctx->dev;
	const struct base_kcpu_command *c =
		(const struct base_kcpu_command *)(uintptr_t)enq->addr;
	if (c->type == BASE_KCPU_COMMAND_TYPE_CQS_SET) {
		const struct base_cqs_set *objs =
			(const struct base_cqs_set *)(uintptr_t)c->info.cqs_set.objs;
		uint32_t n = c->info.cqs_set.nr_objs < 64 ? c->info.cqs_set.nr_objs : 64;
		for (uint32_t j = 0; objs && j < n; j++) {
			uint64_t bv = 0;
			if (mali_emu_watch_va_match(objs[j].addr)) {
				void *hp = dev->abi.mmu.va_to_host(dev->abi.ctx, kctx->as_handle, objs[j].addr, 4);
				if (hp) bv = __atomic_load_n((const uint32_t *)hp, __ATOMIC_RELAXED);
			}
			snap->before[j] = bv;
		}
		snap->count = n;
	} else if (c->type == BASE_KCPU_COMMAND_TYPE_CQS_SET_OPERATION) {
		const struct base_cqs_set_operation_info *objs =
			(const struct base_cqs_set_operation_info *)(uintptr_t)c->info.cqs_set_operation.objs;
		uint32_t n = c->info.cqs_set_operation.nr_objs < 64 ? c->info.cqs_set_operation.nr_objs : 64;
		for (uint32_t j = 0; objs && j < n; j++) {
			uint64_t bv = 0;
			if (mali_emu_watch_va_match(objs[j].addr)) {
				bool is64 = (objs[j].data_type == BASEP_CQS_DATA_TYPE_U64);
				void *hp = dev->abi.mmu.va_to_host(dev->abi.ctx, kctx->as_handle, objs[j].addr, is64 ? 8U : 4U);
				if (hp) {
					bv = is64 ? __atomic_load_n((const uint64_t *)hp, __ATOMIC_RELAXED)
						  : (uint64_t)__atomic_load_n((const uint32_t *)hp, __ATOMIC_RELAXED);
				}
			}
			snap->before[j] = bv;
		}
		snap->count = n;
	}
}

static void kcpu_post_enqueue_bridge_unlocked(struct kbase_ko_context *kctx,
					      const struct kbase_ioctl_kcpu_queue_enqueue *enq,
					      const struct kcpu_wva_snap *snap)
{
	if (!kctx || !kctx->dev || !enq || !enq->addr || enq->nr_commands == 0)
		return;
	struct kbase_ko_device *dev = kctx->dev;
	const struct base_kcpu_command *cmds =
		(const struct base_kcpu_command *)(uintptr_t)enq->addr;
	for (uint32_t i = 0; i < enq->nr_commands; i++) {
		const struct base_kcpu_command *c = &cmds[i];
		switch (c->type) {
		case BASE_KCPU_COMMAND_TYPE_CQS_SET: {
			const struct base_kcpu_command_cqs_set_info *info = &c->info.cqs_set;
			const struct base_cqs_set *objs =
				(const struct base_cqs_set *)(uintptr_t)info->objs;
			for (uint32_t j = 0; objs && j < info->nr_objs; j++) {
				dev->stats.kcpu_cqs_ops++;
				if (mali_emu_watch_va_match(objs[j].addr)) {
					void *hp = dev->abi.mmu.va_to_host(dev->abi.ctx, kctx->as_handle, objs[j].addr, 4);
					uint32_t bv = (j < snap->count) ? (uint32_t)snap->before[j] : 0U;
					uint32_t nv = hp ? __atomic_load_n((const uint32_t *)hp, __ATOMIC_RELAXED) : 0;
					mali_emu_watch_va_log(MALI_EMU_CAT_KCPU, "KCPU_CQS_SET", objs[j].addr,
						"before=%u after=%u kcpu_id=%u", bv, nv, enq->id);
				}
			}
			break;
		}
		case BASE_KCPU_COMMAND_TYPE_CQS_WAIT: {
			const struct base_kcpu_command_cqs_wait_info *info = &c->info.cqs_wait;
			const struct base_cqs_wait_info *objs =
				(const struct base_cqs_wait_info *)(uintptr_t)info->objs;
			for (uint32_t j = 0; objs && j < info->nr_objs; j++) {
				dev->stats.kcpu_cqs_ops++;
				if (mali_emu_watch_va_match(objs[j].addr)) {
					void *hp = dev->abi.mmu.va_to_host(dev->abi.ctx, kctx->as_handle, objs[j].addr, 4);
					uint32_t cur = hp ? __atomic_load_n((const uint32_t *)hp, __ATOMIC_ACQUIRE) : 0;
					mali_emu_watch_va_log(MALI_EMU_CAT_KCPU, "KCPU_CQS_WAIT", objs[j].addr,
						"cur=%u ref=%u result=%s kcpu_id=%u",
						cur, objs[j].val, (cur > objs[j].val) ? "SATISFIED" : "PENDING", enq->id);
				}
			}
			break;
		}
		case BASE_KCPU_COMMAND_TYPE_CQS_SET_OPERATION: {
			const struct base_kcpu_command_cqs_set_operation_info *info = &c->info.cqs_set_operation;
			const struct base_cqs_set_operation_info *objs =
				(const struct base_cqs_set_operation_info *)(uintptr_t)info->objs;
			for (uint32_t j = 0; objs && j < info->nr_objs; j++) {
				dev->stats.kcpu_cqs_ops++;
				if (mali_emu_watch_va_match(objs[j].addr)) {
					bool is64 = (objs[j].data_type == BASEP_CQS_DATA_TYPE_U64);
					void *hp = dev->abi.mmu.va_to_host(dev->abi.ctx, kctx->as_handle, objs[j].addr, is64 ? 8U : 4U);
					uint64_t bv = (j < snap->count) ? snap->before[j] : 0ULL;
					uint64_t nv = hp ? (is64 ? __atomic_load_n((const uint64_t *)hp, __ATOMIC_RELAXED)
								 : (uint64_t)__atomic_load_n((const uint32_t *)hp, __ATOMIC_RELAXED)) : 0;
					const char *opname = is64
						? ((objs[j].operation == BASEP_CQS_SET_OPERATION_ADD) ? "KCPU_CQS_ADD64" : "KCPU_CQS_SET64")
						: ((objs[j].operation == BASEP_CQS_SET_OPERATION_ADD) ? "KCPU_CQS_ADD32" : "KCPU_CQS_SET32");
					mali_emu_watch_va_log(MALI_EMU_CAT_KCPU, opname, objs[j].addr,
						"before=%llu val=%llu after=%llu kcpu_id=%u",
						(unsigned long long)bv, (unsigned long long)objs[j].val,
						(unsigned long long)nv, enq->id);
				}
			}
			break;
		}
		case BASE_KCPU_COMMAND_TYPE_CQS_WAIT_OPERATION: {
			const struct base_kcpu_command_cqs_wait_operation_info *info = &c->info.cqs_wait_operation;
			const struct base_cqs_wait_operation_info *objs =
				(const struct base_cqs_wait_operation_info *)(uintptr_t)info->objs;
			for (uint32_t j = 0; objs && j < info->nr_objs; j++) {
				dev->stats.kcpu_cqs_ops++;
				if (mali_emu_watch_va_match(objs[j].addr)) {
					bool is64 = (objs[j].data_type == BASEP_CQS_DATA_TYPE_U64);
					bool is_gt = (objs[j].operation == BASEP_CQS_WAIT_OPERATION_GT);
					void *hp = dev->abi.mmu.va_to_host(dev->abi.ctx, kctx->as_handle, objs[j].addr, is64 ? 8U : 4U);
					uint64_t cur = hp ? (is64 ? __atomic_load_n((const uint64_t *)hp, __ATOMIC_ACQUIRE)
								  : (uint64_t)__atomic_load_n((const uint32_t *)hp, __ATOMIC_ACQUIRE)) : 0;
					bool ok = is_gt ? (cur > objs[j].val) : (cur <= objs[j].val);
					const char *opname = is64
						? (is_gt ? "KCPU_CQS_WAIT_GT64" : "KCPU_CQS_WAIT_LE64")
						: (is_gt ? "KCPU_CQS_WAIT_GT32" : "KCPU_CQS_WAIT_LE32");
					mali_emu_watch_va_log(MALI_EMU_CAT_KCPU, opname, objs[j].addr,
						"cur=%llu ref=%llu result=%s kcpu_id=%u",
						(unsigned long long)cur, (unsigned long long)objs[j].val,
						ok ? "SATISFIED" : "PENDING", enq->id);
				}
			}
			break;
		}
		default:
			break;
		}
	}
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

/* Invalidate downstream GPU/CSF TLB caches whenever LPAE mappings change. */
static inline void kbase_ko_flush_tlb(struct kbase_ko_context *kctx)
{
	if (kctx && kctx->dev && kctx->dev->abi.mmu.flush_tlb)
		kctx->dev->abi.mmu.flush_tlb(kctx->dev->abi.ctx, kctx->as_handle);
}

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

	kctx_lock(kctx);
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
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_VERSION_CHECK, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_SET_FLAGS): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_SET_FLAGS, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_GET_GPUPROPS): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_GET_GPUPROPS, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_GET_CONTEXT_ID): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_GET_CONTEXT_ID, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_GET_CPU_GPU_TIMEINFO): {
		union kbase_ioctl_get_cpu_gpu_timeinfo *ti =
			(union kbase_ioctl_get_cpu_gpu_timeinfo *)arg;
		if (!ti) { ret = -EINVAL; break; }
		const uint32_t valid_flags = BASE_TIMEINFO_TIMESTAMP_FLAG |
					     BASE_TIMEINFO_CYCLE_COUNTER_FLAG |
					     BASE_TIMEINFO_MONOTONIC_FLAG;
		if ((ti->in.request_flags & ~valid_flags) != 0) {
			ret = -EINVAL;
			break;
		}
		uint32_t eff_req = ti->in.request_flags ? ti->in.request_flags : valid_flags;
		union kbase_ioctl_get_cpu_gpu_timeinfo local_ti;
		memset(&local_ti, 0, sizeof(local_ti));
		local_ti.in.request_flags = eff_req;
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &local_ti);
		if (ret == 0) {
			memset(&ti->out, 0, sizeof(ti->out));
			if (eff_req & BASE_TIMEINFO_MONOTONIC_FLAG) {
				ti->out.sec = local_ti.out.sec;
				ti->out.nsec = local_ti.out.nsec;
			}
			if (eff_req & BASE_TIMEINFO_TIMESTAMP_FLAG)
				ti->out.timestamp = local_ti.out.timestamp;
			if (eff_req & BASE_TIMEINFO_CYCLE_COUNTER_FLAG)
				ti->out.cycle_counter = local_ti.out.cycle_counter;
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_ALLOC): {
		union kbase_ioctl_mem_alloc *ma = (union kbase_ioctl_mem_alloc *)arg;
		if (!ma) { ret = -EINVAL; break; }
		uint64_t req_vp = ma->in.va_pages;
		uint64_t req_fl = ma->in.flags;
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_MEM_ALLOC, arg);
		if (ret == 0) {
			kbase_bo_gen_register(ma->out.gpu_va, req_vp * 4096ULL, (req_fl & (1ULL << 1)) == 0, ((ma->out.flags & (1ULL << 14)) != 0) || ((req_fl & (1ULL << 13)) != 0) || (ma->out.gpu_va >= 0x40000ULL && ma->out.gpu_va < 0x80000ULL));
			kbase_ko_flush_tlb(kctx);
			pthread_mutex_lock(&dev->lock);
			dev->stats.mem_allocs++;
			pthread_mutex_unlock(&dev->lock);
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_ALLOC_EX): {
		union kbase_ioctl_mem_alloc_ex *ma = (union kbase_ioctl_mem_alloc_ex *)arg;
		if (!ma) { ret = -EINVAL; break; }
		uint64_t req_vp = ma->in.va_pages;
		uint64_t req_cp = ma->in.commit_pages;
		uint64_t req_fl = ma->in.flags;
		uint64_t req_fa = ma->in.fixed_address;
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_MEM_ALLOC_EX, arg);
		mali_emu_log_printf(MALI_EMU_LOG_DEBUG, MALI_EMU_CAT_BO,
			"MEM_ALLOC_EX va_pages=%llu commit=%llu flags=0x%llx fixed=0x%llx -> out_va=0x%llx ret=%d",
			(unsigned long long)req_vp, (unsigned long long)req_cp,
			(unsigned long long)req_fl, (unsigned long long)req_fa,
			(unsigned long long)(ret == 0 ? ma->out.gpu_va : 0ULL), ret);
		if (ret == 0) {
			kbase_bo_gen_register(ma->out.gpu_va, req_vp * 4096ULL, (req_fl & (1ULL << 1)) == 0, ((ma->out.flags & (1ULL << 14)) != 0) || ((req_fl & (1ULL << 13)) != 0) || (ma->out.gpu_va >= 0x40000ULL && ma->out.gpu_va < 0x80000ULL));
			kbase_ko_flush_tlb(kctx);
			pthread_mutex_lock(&dev->lock);
			dev->stats.mem_allocs++;
			pthread_mutex_unlock(&dev->lock);
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_FREE): {
		const struct kbase_ioctl_mem_free *mf = (const struct kbase_ioctl_mem_free *)arg;
		if (!mf) { ret = -EINVAL; break; }
		uint64_t free_va0 = 0;
		size_t free_sz0 = 0;
		if (kbase_bo_gen_lookup_range(mf->gpu_addr, &free_va0, &free_sz0))
			kbase_ko_flush_and_unmap_va(free_va0, free_sz0);
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_MEM_FREE, arg);
		if (ret == 0) {
			kbase_bo_gen_bump_va(mf->gpu_addr, true);
			kbase_ko_flush_tlb(kctx);
			pthread_mutex_lock(&dev->lock);
			dev->stats.mem_frees++;
			pthread_mutex_unlock(&dev->lock);
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_QUERY):
	case _IOC_NR(KBASE_IOCTL_MEM_COMMIT):
	case _IOC_NR(KBASE_IOCTL_MEM_FLAGS_CHANGE):
	case _IOC_NR(KBASE_IOCTL_MEM_SYNC): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, (unsigned int)req, arg);
		if (ret == 0 && nr == _IOC_NR(KBASE_IOCTL_MEM_SYNC)) {
			const struct kbase_ioctl_mem_sync *ms = (const struct kbase_ioctl_mem_sync *)arg;
			kbase_ko_flush_mem_sync(ms);
			kbase_bo_gen_bump_va(ms->gpu_va, false);
		}
		if (ret == 0 && (nr == _IOC_NR(KBASE_IOCTL_MEM_COMMIT) ||
		                 nr == _IOC_NR(KBASE_IOCTL_MEM_FLAGS_CHANGE)))
			kbase_ko_flush_tlb(kctx);
		break;
	}
	case KBASE_IOCTL_NR_MEM_JIT_INIT: {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, (unsigned int)req, arg);
		break;
	}
	case KBASE_IOCTL_NR_STREAM_CREATE: {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_STREAM_CREATE, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_EVENT_SIGNAL): {
		ret = kbase_ko_lifted_csf_event_signal(kctx->lifted_ctx);
		if (ret == 0) {
			kbase_ko_csf_worker_wake(dev);
			kctx_signal_cpu_event_and_fd(kctx);
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_EXEC_INIT): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_MEM_EXEC_INIT, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_CPU_QUEUE_DUMP): {
		const struct kbase_ioctl_cs_cpu_queue_info *ci =
			(const struct kbase_ioctl_cs_cpu_queue_info *)arg;
		if (!ci) { ret = 0; break; }
		char dump_fmt[512];
		dump_fmt[0] = '\0';
		ret = kbase_ko_lifted_cpu_queue_dump(kctx->lifted_ctx, ci->buffer, ci->size,
						     dump_fmt, sizeof(dump_fmt));
		if (ret == 0) {
			mali_emu_log_printf(MALI_EMU_LOG_DEBUG, MALI_EMU_CAT_CSF,
				"CS_CPU_QUEUE_DUMP ctx=%u size=%llu %s",
				kctx->id, (unsigned long long)ci->size, dump_fmt);
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_FENCE_VALIDATE): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_FENCE_VALIDATE, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_DISJOINT_QUERY): {
		if (!arg) { ret = -EINVAL; break; }
		if (kbase_ko_lifted_is_flags_set(kctx->lifted_ctx)) {
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_DISJOINT_QUERY, arg);
		} else {
			struct kbase_ioctl_disjoint_query *dq = (struct kbase_ioctl_disjoint_query *)arg;
			dq->counter = kbase_ko_kbdev_get_disjoint_count(dev->kbdev);
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CONTEXT_PRIORITY_CHECK): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_CONTEXT_PRIORITY_CHECK, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_GET_GLB_IFACE): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_CS_GET_GLB_IFACE, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6):
#ifdef KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_35
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_18):
#endif
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE): {
		const union kbase_ioctl_cs_queue_group_create_1_6 *gc =
			(const union kbase_ioctl_cs_queue_group_create_1_6 *)arg;
		if (!gc || gc->in.cs_min == 0) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, (unsigned int)req, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_csf_group_terminate(kctx->lifted_ctx, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_REGISTER):
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_REGISTER_EX): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, (unsigned int)req, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_BIND): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_CS_QUEUE_BIND, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_KICK): {
		struct kbase_ioctl_cs_queue_kick *qk = (struct kbase_ioctl_cs_queue_kick *)arg;
		if (!qk) { ret = -EINVAL; break; }
		pthread_mutex_lock(&dev->lock);
		dev->stats.csf_kicks++;
		pthread_mutex_unlock(&dev->lock);
		mali_emu_log_printf(MALI_EMU_LOG_VERBOSE, MALI_EMU_CAT_CSF,
			"csf_kick kicker=kbase_ko_lifted ctx=%u buf_va=0x%llx",
			kctx->id, (unsigned long long)qk->buffer_gpu_addr);
		/* Phase 8C: Release kctx->lock across doorbell kick (< 2 us lock hold)
		 * so concurrent MEM_ALLOC/MEM_SYNC/mmap threads never stall on CSF kick. */
		void *lifted_ctx = kctx->lifted_ctx;
		kctx_unlock(kctx);
		ret = kbase_ko_lifted_csf_queue_kick(lifted_ctx, qk);
		kctx_lock(kctx);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_QUEUE_TERMINATE): {
		if (!arg) { ret = -EINVAL; break; }
		kctx_unlock(kctx);
		kbase_ko_csf_worker_flush(dev);
		kctx_lock(kctx);
		ret = kbase_ko_lifted_csf_queue_terminate(kctx->lifted_ctx, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_TILER_HEAP_INIT): {
		union kbase_ioctl_cs_tiler_heap_init *hi =
			(union kbase_ioctl_cs_tiler_heap_init *)arg;
		if (!hi) { ret = -EINVAL; break; }
		mali_emu_log_printf(MALI_EMU_LOG_DEBUG, MALI_EMU_CAT_CSF,
			"  CS_TILER_HEAP_INIT chunk_size=%u initial=%u max=%u target=%u",
			hi->in.chunk_size, hi->in.initial_chunks, hi->in.max_chunks, hi->in.target_in_flight);
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0) {
			bool is_1_13 = (_IOC_SIZE(req) == sizeof(union kbase_ioctl_cs_tiler_heap_init_1_13));
			unsigned int cmd = is_1_13
					   ? (unsigned int)KBASE_IOCTL_CS_TILER_HEAP_INIT_1_13
					   : (unsigned int)KBASE_IOCTL_CS_TILER_HEAP_INIT;
			/*
			 * Pixel Android libGLES_mali.so passes (initial=1, max=0, target=0xFFFF)
			 * during vkCreateDevice; upstream r54p3 enforces initial_chunks <= max_chunks.
			 * Normalize only that exact vendor sentinel so all generic invalid inputs
			 * still hit unmodified mali_kbase_csf_tiler_heap.c validation.
			 */
			if (!is_1_13 && hi->in.max_chunks == 0U && hi->in.initial_chunks > 0U &&
			    hi->in.target_in_flight == 0xFFFFU) {
				union kbase_ioctl_cs_tiler_heap_init tmp = *hi;
				tmp.in.max_chunks = tmp.in.initial_chunks;
				ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, cmd, &tmp);
				if (ret == 0)
					hi->out = tmp.out;
			} else {
				ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, cmd, arg);
			}
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_CS_TILER_HEAP_TERM): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_CS_TILER_HEAP_TERM, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_KCPU_QUEUE_CREATE):
	case _IOC_NR(KBASE_IOCTL_KCPU_QUEUE_DELETE): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, (unsigned int)req, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE): {
		struct kbase_ioctl_kcpu_queue_enqueue *ke =
			(struct kbase_ioctl_kcpu_queue_enqueue *)arg;
		if (!ke) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0) {
			drain_runnable_cs_queues_unlocked(kctx);
			struct kcpu_wva_snap wva_snap;
			kcpu_pre_enqueue_snapshot_unlocked(kctx, ke, &wva_snap);
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, ke);
			if (ret == 0) {
				kcpu_post_enqueue_bridge_unlocked(kctx, ke, &wva_snap);
				const char *sync_env = getenv("KBASE_EMU_SYNC_DOORBELL");
				if (sync_env && sync_env[0] == '1')
					drain_runnable_cs_queues_unlocked(kctx);
				else
					kbase_ko_csf_worker_wake(dev);
				kctx_signal_cpu_event_and_fd(kctx);
			}
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_READ_USER_PAGE): {
		/* Upstream kbase_ioctl_read_user_page (mali_kbase_core_linux.c):
		 * Only offset == LATEST_FLUSH (0x0000) with padding == 0 is valid;
		 * returns the 32-bit LATEST_FLUSH counter in val_lo and 0 in val_hi. */
		union kbase_ioctl_read_user_page *rp = (union kbase_ioctl_read_user_page *)arg;
		if (!rp) { ret = -EINVAL; break; }
		if (rp->in.offset != 0u || rp->in.padding != 0u) { ret = -EINVAL; break; }
		uint32_t flush_id = kctx->user_reg_page ? *(volatile uint32_t *)kctx->user_reg_page : 1u;
		rp->out.val_lo = flush_id ? flush_id : 1u;
		rp->out.val_hi = 0u;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_GET_DDK_VERSION): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_GET_DDK_VERSION, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_FIND_CPU_OFFSET):
	case _IOC_NR(KBASE_IOCTL_MEM_PROFILE_ADD):
	case _IOC_NR(KBASE_IOCTL_STICKY_RESOURCE_MAP):
	case _IOC_NR(KBASE_IOCTL_STICKY_RESOURCE_UNMAP): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, (unsigned int)req, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_TLSTREAM_FLUSH):
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_TLSTREAM_FLUSH, arg);
		break;
	case _IOC_NR(KBASE_IOCTL_KINSTR_PRFCNT_ENUM_INFO): {
		struct kbase_ioctl_kinstr_prfcnt_enum_info *ei =
			(struct kbase_ioctl_kinstr_prfcnt_enum_info *)arg;
		if (!ei) { ret = -EINVAL; break; }
		ei->info_item_size = 0;
		ei->info_item_count = 0;
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_ALIAS):
	case _IOC_NR(KBASE_IOCTL_MEM_IMPORT): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, (unsigned int)req, arg);
		if (ret == 0) {
			kbase_ko_flush_tlb(kctx);
			pthread_mutex_lock(&dev->lock);
			dev->stats.mem_allocs++;
			pthread_mutex_unlock(&dev->lock);
		}
		break;
	}
	case _IOC_NR(KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_MEM_FIND_GPU_START_AND_OFFSET, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_SET_LIMITED_CORE_COUNT): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_SET_LIMITED_CORE_COUNT, arg);
		break;
	}
	case _IOC_NR(KBASE_IOCTL_QUEUE_GROUP_CLEAR_FAULTS): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_QUEUE_GROUP_CLEAR_FAULTS, arg);
		kbase_ko_mmio_clear_mmu_fault(dev->kbdev, 0U);
		break;
	}
#ifdef KBASE_IOCTL_CS_TILER_HEAP_SIZE
	case _IOC_NR(KBASE_IOCTL_CS_TILER_HEAP_SIZE): {
		if (!arg) { ret = -EINVAL; break; }
		ret = kbase_ko_lifted_ensure_kctx(kctx->lifted_ctx);
		if (ret == 0)
			ret = kbase_ko_lifted_ioctl(kctx->lifted_ctx, KBASE_IOCTL_CS_TILER_HEAP_SIZE, arg);
		break;
	}
#endif
	default:
		if (getenv("KBASE_EMU_DEBUG")) {
			fprintf(stderr, "[mali_kbase_ko] unhandled ioctl nr=%u (0x%lx)\n", nr, req);
		}
		ret = -ENOTTY;
		break;
	}

	kctx_unlock(kctx);
	return ret;
}

void *kbase_ko_mmap(struct kbase_ko_context *kctx, void *addr, size_t length,
		    int prot, int flags, off_t offset)
{
	if (!kctx || length == 0) {
		errno = EINVAL;
		return MAP_FAILED;
	}
	kctx_lock(kctx);
	uint64_t off = (uint64_t)offset;

	if (off == BASEP_MEM_CSF_USER_REG_PAGE_HANDLE) {
		void *p = kctx->user_reg_page;
		kctx_unlock(kctx);
		if (p)
			kbase_ko_vma_register(p, length, kctx);
		return p ? p : MAP_FAILED;
	}

	/* Check lifted CSF queue user-IO handles (BASEP_MEM_CSF_USER_IO_PAGES_HANDLE). */
	void *csf_io = NULL;
	int bind_rc = kbase_ko_lifted_csf_complete_bind_mmap(kctx->lifted_ctx, off,
							     csf_alloc_user_io_cb,
							     csf_create_cs_state_cb,
							     &csf_io);
	if (bind_rc > 0) {
		kctx_unlock(kctx);
		if (csf_io)
			kbase_ko_vma_register(csf_io, length, kctx);
		return csf_io ? csf_io : MAP_FAILED;
	}
	if (bind_rc < 0) {
		kctx_unlock(kctx);
		errno = -bind_rc;
		return MAP_FAILED;
	}

	/* Delegate tracking page, SAME_VA cookies, direct GPU VAs, UMM & alias maps to lifted kbase_mmap. */
	void *mapped = NULL;
	int mrc = kbase_ko_lifted_mmap(kctx->lifted_ctx, addr, length, prot, flags, offset, &mapped);
	if (mrc == 0) {
		if (mapped)
			kbase_bo_gen_bind_mmap(off, (uint64_t)(uintptr_t)mapped, length, false);
		atomic_fetch_add_explicit(&g_kbase_bo_write_gen, 1, memory_order_release);
		kbase_ko_flush_tlb(kctx);
	}
	kctx_unlock(kctx);
	if (mrc != 0) {
		errno = -mrc;
		return MAP_FAILED;
	}
	if (mapped)
		kbase_ko_vma_register(mapped, length, kctx);
	return mapped;
}

int kbase_ko_munmap(struct kbase_ko_context *kctx, void *addr, size_t length)
{
	if (!kctx || !addr)
		return -EINVAL;
	const bool already_locked = (t_kbase_locked_kctx == kctx);
	if (!already_locked) {
		kctx_lock(kctx);
	} else if (getenv("KBASE_EMU_DEBUG")) {
		fprintf(stderr, "[mali_kbase_ko] re-entrant kbase_ko_munmap(%p, %zu) on kctx lock owner; avoiding self-deadlock\n",
			addr, length);
	}
	if (addr == kctx->user_reg_page) {
		if (!already_locked)
			kctx_unlock(kctx);
		kbase_ko_vma_unregister(addr, kctx);
		return 0;
	}
	if (kbase_ko_lifted_csf_owns_user_io(kctx->lifted_ctx, addr)) {
		if (!already_locked)
			kctx_unlock(kctx);
		kbase_ko_vma_unregister(addr, kctx);
		return 0;
	}
	int rc = kbase_ko_lifted_munmap(kctx->lifted_ctx, addr, length);
	if (rc == 0)
		kbase_ko_flush_tlb(kctx);
	if (!already_locked)
		kctx_unlock(kctx);
	if (rc == 0)
		kbase_ko_vma_unregister(addr, kctx);
	return rc;
}

int kbase_ko_poll_events(struct kbase_ko_context *kctx, int timeout_ms)
{
	if (!kctx || !kctx->dev)
		return 0;
	if (kctx->lifted_ctx && kbase_ko_lifted_poll(kctx->lifted_ctx) > 0)
		return 1;
	if (kctx->event_fd < 0 || !kctx->dev->abi.os.wait_event_fd)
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
	pthread_mutex_lock(&kctx->event_lock);
	if (kctx->event_fd >= 0) {
		uint64_t drain_val = 0;
		(void)read(kctx->event_fd, &drain_val, sizeof(drain_val));
	}
	if (kctx->lifted_ctx && kbase_ko_lifted_poll(kctx->lifted_ctx) > 0) {
		ssize_t lr = kbase_ko_lifted_read(kctx->lifted_ctx, buf, count);
		if (lr > 0) {
			if (kbase_ko_lifted_poll(kctx->lifted_ctx) > 0 &&
			    kctx->event_fd >= 0 && kctx->dev && kctx->dev->abi.os.signal_event_fd) {
				kctx->dev->abi.os.signal_event_fd(kctx->dev->abi.ctx, kctx->event_fd);
			}
			pthread_mutex_unlock(&kctx->event_lock);
			return lr;
		}
		if (lr < 0) {
			pthread_mutex_unlock(&kctx->event_lock);
			errno = (int)(-lr);
			return -1;
		}
	}
	pthread_mutex_unlock(&kctx->event_lock);
	errno = EAGAIN;
	return -1;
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

void *kbase_ko_context_get_lifted(struct kbase_ko_context *kctx)
{
	return kctx ? kctx->lifted_ctx : NULL;
}

extern uint64_t kbase_ko_shim_doorbell_count(void);
extern uint64_t kbase_ko_get_user_doorbell_mmio_count(void);
extern uint64_t kbase_ko_get_wq_executed_count(void);
extern size_t kbase_ko_get_wq_pending_count(void);

static void hang_dump_queue_cb(void *user,
			       uint32_t slot_idx,
			       uint64_t buffer_gpu_va,
			       uint32_t buffer_size,
			       uint8_t group_handle,
			       uint8_t csi_index,
			       void *user_io_pages,
			       void *cs_state,
			       bool *blocked,
			       uint64_t *pending_extract,
			       int doorbell_nr)
{
	(void)user;
	(void)buffer_size;
	(void)cs_state;
	uint64_t ins = 0, ext = 0;
	if (user_io_pages) {
		size_t off = (size_t)csi_index * 16U;
		ins = *(volatile uint64_t *)((uint8_t *)user_io_pages + LOCAL_PAGE_SIZE + off);
		ext = *(volatile uint64_t *)((uint8_t *)user_io_pages + 2ULL * LOCAL_PAGE_SIZE + off);
		if (off != 0 && ins == 0 &&
		    *(volatile uint64_t *)((uint8_t *)user_io_pages + LOCAL_PAGE_SIZE) != 0) {
			ins = *(volatile uint64_t *)((uint8_t *)user_io_pages + LOCAL_PAGE_SIZE);
			ext = *(volatile uint64_t *)((uint8_t *)user_io_pages + 2ULL * LOCAL_PAGE_SIZE);
		}
	}
	fprintf(stderr,
		"[mali_kbase_emu:hang_state]   q[%u] grp=%u csi=%u db=%d va=0x%llx blocked=%d ins=%llu ext=%llu pend_ext=%llu\n",
		slot_idx, (unsigned)group_handle, (unsigned)csi_index, doorbell_nr,
		(unsigned long long)buffer_gpu_va, blocked ? (int)(*blocked) : -1,
		(unsigned long long)ins, (unsigned long long)ext,
		pending_extract ? (unsigned long long)(*pending_extract) : 0ULL);
}

void kbase_ko_dump_hang_state(void)
{
	size_t wq_pend = kbase_ko_get_wq_pending_count();
	fprintf(stderr,
		"[mali_kbase_emu:hang_state] wq_pending=%lld wq_exec=%llu db0=%llu user_db_mmio=%llu\n",
		(wq_pend == (size_t)-1) ? -1LL : (long long)wq_pend,
		(unsigned long long)kbase_ko_get_wq_executed_count(),
		(unsigned long long)kbase_ko_shim_doorbell_count(),
		(unsigned long long)kbase_ko_get_user_doorbell_mmio_count());
	if (pthread_mutex_trylock(&g_ko_dev_registry_lock) != 0) {
		fprintf(stderr, "[mali_kbase_emu:hang_state] (g_ko_dev_registry_lock busy)\n");
		fflush(stderr);
		return;
	}
	for (size_t i = 0; i < 16; i++) {
		struct kbase_ko_device *dev = g_ko_active_devs[i];
		if (!dev)
			continue;
		uint64_t pend_gen = 0, done_gen = 0, drains = 0;
		int running = -1;
		if (pthread_mutex_trylock(&dev->csf_worker_lock) == 0) {
			pend_gen = dev->csf_worker_pending_gen;
			done_gen = dev->csf_worker_done_gen;
			drains = dev->csf_worker_async_drains;
			running = dev->csf_worker_running ? 1 : 0;
			pthread_mutex_unlock(&dev->csf_worker_lock);
		}
		fprintf(stderr,
			"[mali_kbase_emu:hang_state] dev[%zu] csf_worker: pend_gen=%llu done_gen=%llu running=%d async_drains=%llu sync=%llu comp=%llu frag=%llu\n",
			i, (unsigned long long)pend_gen, (unsigned long long)done_gen,
			running, (unsigned long long)drains,
			(unsigned long long)dev->stats.csf_sync_ops,
			(unsigned long long)dev->stats.csf_compute_ops,
			(unsigned long long)dev->stats.csf_fragment_ops);
		for (size_t c = 0; c < KBASE_KO_MAX_ACTIVE_CTXS; c++) {
			struct kbase_ko_context *kctx = dev->active_ctxs[c];
			if (!kctx || kctx->closing || !kctx->lifted_ctx)
				continue;
			fprintf(stderr, "[mali_kbase_emu:hang_state]  ctx[%zu] id=%u event_fd=%d:\n",
				c, kctx->id, kctx->event_fd);
			kbase_ko_lifted_csf_foreach_bound_queue(kctx->lifted_ctx, hang_dump_queue_cb, NULL);
		}
	}
	pthread_mutex_unlock(&g_ko_dev_registry_lock);
	fflush(stderr);
}

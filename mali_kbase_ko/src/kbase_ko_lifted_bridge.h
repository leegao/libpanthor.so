#ifndef KBASE_KO_LIFTED_BRIDGE_H
#define KBASE_KO_LIFTED_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#include <sys/types.h>

typedef void (*kbase_ko_csf_drain_fn)(void *owner_ctx);
typedef void (*kbase_ko_csf_queue_release_fn)(void *owner_ctx, void *user_io_pages, void *cs_state);
typedef int (*kbase_ko_mmu_map_fn)(void *owner_ctx, uint64_t gpu_va, uint64_t phys,
				   void *host_va, size_t nr_pages, uint64_t flags);
typedef void (*kbase_ko_mmu_unmap_fn)(void *owner_ctx, uint64_t gpu_va, size_t nr_pages);

/* Opens a lifted struct kbase_file via kbdev->mdev.fops->open (mali_kbase_core_linux.c). */
void *kbase_ko_lifted_open(void *kbdev_opaque,
			   void *owner_ctx,
			   kbase_ko_csf_drain_fn drain_cb,
			   kbase_ko_csf_queue_release_fn release_cb,
			   kbase_ko_mmu_map_fn mmu_map_cb,
			   kbase_ko_mmu_unmap_fn mmu_unmap_cb);

/* Closes the lifted struct kbase_file via kbdev->mdev.fops->release. */
void kbase_ko_lifted_close(void *lctx_opaque);

/*
 * Dispatches an IOCTL directly through kbdev->mdev.fops->unlocked_ioctl
 * (unmodified mali_kbase_core_linux.c:kbase_ioctl).
 */
int kbase_ko_lifted_ioctl(void *lctx_opaque, unsigned int cmd, void *arg);

/*
 * Ensures the underlying struct kbase_file has completed VERSION_CHECK + SET_FLAGS
 * so that kfile->kctx is populated (used for legacy tests that skip handshake).
 */
int kbase_ko_lifted_ensure_kctx(void *lctx_opaque);

bool kbase_ko_lifted_is_flags_set(void *lctx_opaque);
uint32_t kbase_ko_lifted_get_ctx_id(void *lctx_opaque);

/*
 * Routes non-CSF BO and tracking-page mmap/munmap through kbdev->mdev.fops->mmap
 * (unmodified mali_kbase_mem_linux.c:kbase_context_mmap) with zero-copy memfd
 * slab aliasing and 44-bit-compatible SAME_VA hints.
 */
int kbase_ko_lifted_mmap(void *lctx_opaque, void *addr, size_t length,
			 int prot, int flags, off_t offset, void **out_ptr);
int kbase_ko_lifted_munmap(void *lctx_opaque, void *addr, size_t length);

/*
 * Completes a lifted CS_QUEUE_BIND when userspace mmap()s the returned
 * BASEP_MEM_CSF_USER_IO_PAGES_HANDLE offset. Attaches the host 3-page user_io
 * mapping and csf_emu cs_state to the lifted struct kbase_queue and transitions
 * it to KBASE_CSF_QUEUE_BOUND with a valid user doorbell number.
 * Returns 1 if offset matched a pending/bound CSF queue handle, 0 if not a CSF
 * queue handle, or < 0 on error.
 */
int kbase_ko_lifted_csf_complete_bind_mmap(void *lctx_opaque,
					   uint64_t mmap_offset,
					   void *(*alloc_user_io)(void *owner_ctx),
					   void *(*create_cs_state)(void *owner_ctx),
					   void **out_user_io_pages);

/* Returns true if addr matches a bound lifted CSF queue's user_io_pages. */
bool kbase_ko_lifted_csf_owns_user_io(void *lctx_opaque, void *addr);

/*
 * Delegates CS_QUEUE_KICK through lifted mali_kbase_core_linux.c ->
 * csf/mali_kbase_csf.c:kbase_csf_queue_kick(), then drains pending kicks via
 * lifted kbase_csf_ring_cs_user_doorbell() into csf_emu.
 */
int kbase_ko_lifted_csf_queue_kick(void *lctx_opaque, void *kick_ioctl);

/*
 * Delegates CS_QUEUE_TERMINATE through lifted kbase_csf_queue_terminate()
 * after detaching the csf_emu sidecar for that queue.
 */
int kbase_ko_lifted_csf_queue_terminate(void *lctx_opaque, void *term_ioctl);

/*
 * Delegates CS_QUEUE_GROUP_TERMINATE through lifted kbase_csf_queue_group_terminate()
 * after detaching csf_emu sidecars for queues bound to that group.
 */
int kbase_ko_lifted_csf_group_terminate(void *lctx_opaque, void *term_ioctl);

/*
 * Delegates CS_EVENT_SIGNAL through lifted mali_kbase_core_linux.c ->
 * csf/mali_kbase_csf_event.c:kbase_csf_event_signal() -> kernel doorbell -> csf_emu.
 */
int kbase_ko_lifted_csf_event_signal(void *lctx_opaque);
void kbase_ko_lifted_signal_cpu_event(void *lctx_opaque);

/* Binds the context's host eventfd to &kctx->event_queue for async wakeups. */
void kbase_ko_lifted_bind_event_fd(void *lctx_opaque, int event_fd);

/* Iterates all bound lifted CSF queues that have a live csf_emu sidecar. */
typedef void (*kbase_ko_bound_queue_iter_fn)(void *user,
					     uint32_t slot_idx,
					     uint64_t buffer_gpu_va,
					     uint32_t buffer_size,
					     uint8_t group_handle,
					     uint8_t csi_index,
					     void *user_io_pages,
					     void *cs_state,
					     bool *blocked,
					     uint64_t *pending_extract,
					     int doorbell_nr);

void kbase_ko_lifted_csf_foreach_bound_queue(void *lctx_opaque,
					     kbase_ko_bound_queue_iter_fn fn,
					     void *user);


int kbase_ko_lifted_poll(void *lctx_opaque);
ssize_t kbase_ko_lifted_read(void *lctx_opaque, void *buf, size_t count);
int kbase_ko_lifted_cpu_queue_dump(void *lctx_opaque, uint64_t buffer, uint64_t size,
				   char *formatted_out, size_t formatted_cap);

/* Telemetry counters for verification tests (M5.5a/b/c). */
uint64_t kbase_ko_lifted_get_user_doorbell_count(void);
uint64_t kbase_ko_lifted_get_ioctl_delegated_count(void);

/* AArch64 4-level LPAE page-table walk result (Phase G2). */
enum kbase_ko_lpae_fault_kind {
	KBASE_KO_LPAE_OK = 0,
	KBASE_KO_LPAE_TRANSLATION_FAULT = 1,
	KBASE_KO_LPAE_PERMISSION_FAULT = 2,
};

struct kbase_ko_lpae_result {
	enum kbase_ko_lpae_fault_kind status;
	uint64_t phys_addr;
	void *host_ptr;
	uint64_t raw_ate;
	int fault_level;
	bool writable;
	bool executable;
};

/*
 * Walks the lifted context's real AArch64 LPAE page tables (kctx->mmu.pgd)
 * populated by mali_kbase_mmu.c + mali_kbase_mmu_mode_aarch64.c.
 * Returns 0 on valid translation, -EFAULT on translation fault, -EACCES on permission fault.
 */
int kbase_ko_lpae_translate(void *lctx_opaque, uint64_t gpu_va, bool is_write,
			    struct kbase_ko_lpae_result *out);

/* Sprint 5 S5.1: Per-context MMU translation telemetry (strict LPAE vs relaxed flat VMA). */
struct kbase_ko_mmu_stats {
	uint64_t lpae_walks;
	uint64_t flat_mmu_hits;
	uint64_t flat_mmu_misses;
	uint32_t flat_vma_count;
};
void kbase_ko_lifted_get_mmu_stats(void *lctx_opaque, struct kbase_ko_mmu_stats *out);
void *kbase_ko_lifted_find_same_va_host(void *lctx_opaque, uint64_t gpu_va, size_t access_bytes);
void kbase_ko_default_as_bind_lifted(void *as_handle, void *lifted_ctx, void *kbdev);


struct kbase_ko_context;
void *kbase_ko_context_get_lifted(struct kbase_ko_context *kctx);

#ifdef __cplusplus
}
#endif

#endif /* KBASE_KO_LIFTED_BRIDGE_H */

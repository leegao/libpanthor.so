#ifndef KBASE_KO_HOST_ABI_H
#define KBASE_KO_HOST_ABI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "lifted_csffw.h"
#include "panthor_host_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Host ABI version for mali_kbase_ko.
 * Bump whenever any domain table layout changes.
 */
#define KBASE_KO_HOST_ABI_VERSION 1U

/* Domain 1: OS primitives (backed by ukshim_phys_arena + POSIX sync/eventfd) */
struct kbase_ko_os_ops {
	void *(*alloc_pages)(void *ctx, size_t num_pages, uint64_t *out_phys);
	void (*free_pages)(void *ctx, void *host_va, size_t num_pages);
	uint64_t (*host_to_phys)(void *ctx, void *host_va);
	void *(*phys_to_host)(void *ctx, uint64_t phys);
	void *(*ioremap)(void *ctx, uint64_t phys, size_t size);
	void (*iounmap)(void *ctx, void *addr);
	int (*alloc_event_fd)(void *ctx);
	void (*signal_event_fd)(void *ctx, int fd);
	int (*wait_event_fd)(void *ctx, int fd, int timeout_ms);
	void (*close_event_fd)(void *ctx, int fd);
	uint64_t (*monotonic_ns)(void *ctx);
};

/* Domain 2: /dev/mali0 MMU/VM backend (per-context GPU VA -> host/phys table) */
struct kbase_ko_mmu_ops {
	void *(*create_as)(void *ctx, uint32_t va_bits);
	void (*destroy_as)(void *ctx, void *as_handle);
	int (*map)(void *ctx, void *as_handle, uint64_t gpu_va, uint64_t phys,
		   void *host_va, size_t num_pages, uint64_t flags);
	int (*unmap)(void *ctx, void *as_handle, uint64_t gpu_va, size_t num_pages);
	void (*flush_tlb)(void *ctx, void *as_handle);
	void *(*va_to_host)(void *ctx, void *as_handle, uint64_t gpu_va, size_t access_bytes);
	uint64_t (*va_to_phys)(void *ctx, void *as_handle, uint64_t gpu_va);
};

/* Domain 3: CSF firmware & scheduler backend (shared with third_party/csf_emu) */
struct kbase_ko_csf_queue_desc {
	uint64_t buffer_gpu_va;
	uint32_t buffer_size;
	uint64_t insert_offset;
	uint64_t extract_offset;
	uint8_t group_handle;
	uint8_t csi_index;
	const struct kbase_ko_exec_ops *exec_ops;
};

struct kbase_ko_csf_ops {
	void *(*create_cs_state)(void *ctx);
	void (*destroy_cs_state)(void *ctx, void *cs_state);
	int (*exec_queue)(void *ctx, void *as_handle, void *cs_state,
			  const struct kbase_ko_csf_queue_desc *desc,
			  uint64_t *io_extract,
			  bool *out_blocked,
			  MaliCsfExecStats *out_delta);
	int (*resume_queue)(void *ctx, void *as_handle, void *cs_state,
			    const struct kbase_ko_csf_queue_desc *desc,
			    uint64_t *io_extract,
			    bool *out_blocked,
			    MaliCsfExecStats *out_delta);
	void (*ring_doorbell)(void *ctx, uint32_t doorbell_id);
};

/* Domain 4: Valhall ISA-to-SPIR-V / GPU workload executor hooks */
struct kbase_ko_exec_ops {
	void (*on_compute)(void *ctx, const MaliCsfGpuRunInfo *info);
	void (*on_fragment)(void *ctx, const MaliCsfGpuRunInfo *info);
	void (*on_tiler)(void *ctx, const MaliCsfGpuRunInfo *info);
};

/**
 * Unified 4-domain host ABI boundary for mali_kbase_ko.
 *
 * Isolates the ARM r54p3 /dev/mali0 UAPI & context state machine from host OS,
 * MMU/LPAE, CSF firmware execution, and Valhall shader execution backends so
 * panthor_ko and mali_kbase_ko share one physical arena and one CSF interpreter.
 */
struct kbase_ko_host_abi {
	uint32_t abi_version;
	void *ctx;
	struct kbase_ko_os_ops os;
	struct kbase_ko_mmu_ops mmu;
	struct kbase_ko_csf_ops csf;
	struct kbase_ko_exec_ops exec;
	const struct mali_equiv_sink *equiv;
};

/* Default host ABI backed by shared ukshim_phys_arena + third_party/csf_emu. */
struct kbase_ko_host_abi kbase_ko_host_abi_default(void);

/* Opaque /dev/mali0 device and context handles */
struct kbase_ko_device;
struct kbase_ko_context;

struct kbase_ko_stats {
	uint64_t ioctl_calls;
	uint64_t mem_allocs;
	uint64_t mem_frees;
	uint64_t csf_kicks;
	uint64_t csf_sync_ops;
	uint64_t csf_compute_ops;
	uint64_t csf_tiler_ops;
	uint64_t csf_fragment_ops;
	uint64_t kcpu_enqueues;
	uint64_t kcpu_cqs_ops;
};

struct kbase_ko_device *kbase_ko_device_create(const struct kbase_ko_host_abi *abi);
void kbase_ko_device_destroy(struct kbase_ko_device *dev);
int kbase_ko_device_verify_mem_pool_group(struct kbase_ko_device *dev, uint32_t *out_small_inited, uint32_t *out_large_inited);
int kbase_ko_device_verify_fence_and_csf_sync(struct kbase_ko_device *dev, char *kcpu_dump_out, size_t kcpu_dump_cap, char *gpu_dump_out, size_t gpu_dump_cap);
void kbase_ko_device_get_hw_mask_counts(struct kbase_ko_device *dev, uint32_t *out_feature_bits, uint32_t *out_issue_bits);
void kbase_ko_device_signal_disjoint(struct kbase_ko_device *dev);
void kbase_ko_device_get_stats(struct kbase_ko_device *dev, struct kbase_ko_stats *out);

struct kbase_ko_context *kbase_ko_open(struct kbase_ko_device *dev);
void kbase_ko_close(struct kbase_ko_context *kctx);
int kbase_ko_ioctl(struct kbase_ko_context *kctx, unsigned long req, void *arg);
void *kbase_ko_mmap(struct kbase_ko_context *kctx, void *addr, size_t length,
		    int prot, int flags, off_t offset);
int kbase_ko_munmap(struct kbase_ko_context *kctx, void *addr, size_t length);
/**
 * Lock-free-of-kctx check whether `addr` is a Mali `/dev/mali0` VMA tracked by
 * `kbase_ko_mmap()`. Used by the `LD_PRELOAD` `munmap()` hook so unrelated host
 * unmaps (glibc `free()`, Lavapipe/RADV/LLVM worker threads, WSI) never acquire
 * `kctx->lock` and cannot self-deadlock or AB-BA deadlock against CSF drains.
 */
bool kbase_ko_is_tracked_vma(const void *addr, struct kbase_ko_context **out_ctx);
int kbase_ko_poll_events(struct kbase_ko_context *kctx, int timeout_ms);
int kbase_ko_get_event_fd(struct kbase_ko_context *kctx);
ssize_t kbase_ko_read_event(struct kbase_ko_context *kctx, void *buf, size_t count);


/* Exported sync_file ioctl & fd lifecycle hooks (SYNC_IOC_FILE_INFO, SYNC_IOC_MERGE). */
int kbase_ko_sync_file_ioctl(int fd, unsigned long request, void *arg);
int kbase_ko_dmabuf_ioctl(int fd, unsigned long request, void *arg);
void kbase_ko_dmabuf_notify_close(int fd);
int kbase_ko_vma_mprotect(void *addr, size_t len, int prot);
void kbase_ko_sync_file_notify_close(int fd);
void kbase_ko_sync_file_notify_dup(int oldfd, int newfd);

#ifdef __cplusplus
}
#endif

#endif /* KBASE_KO_HOST_ABI_H */

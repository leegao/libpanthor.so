#ifndef VULKEND_H
#define VULKEND_H

#include "vulkend_faults.h"
#include "vulkend_graphics.h"
#include "vulkend_mem.h"
#include "vulkend_shader_provider.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum vulkend_exec_mode {
    VULKEND_MODE_VULKAN_ONLY   = 0,
    VULKEND_MODE_NTERP_ONLY    = 1,
    VULKEND_MODE_LOCKSTEP_DIFF = 2,
    VULKEND_MODE_DET_NOISE     = 3,
} vulkend_exec_mode_t;

typedef struct vulkend_config {
    uint32_t gpu_arch;              /* 10, 11, 12, 13, or 14 */
    uint32_t gpu_id;                /* Mali GPU_ID */
    vulkend_exec_mode_t mode;
    const char *host_icd_path;      /* NULL -> auto-discover libvulkan_lvp.so */
    bool force_sync_per_kick;
    bool enable_async_batching;
    bool force_legacy_renderpass;   /* Force cached VkRenderPass fallback even if dynamicRendering exists */
    bool disable_gfx_lockstep;      /* Keep compute lockstep on unified device while routing gfx lockstep externally */
    size_t transient_arena_bytes;   /* 0 -> default 16 MiB */
    vulkend_mem_ops_t mem_ops;
    void *mem_ctx;
    vulkend_fault_cb_t on_fault;
    void *on_fault_user;
} vulkend_config_t;

typedef struct vulkend_stats {
    uint64_t compute_dispatches;
    uint64_t compute_indirect_dispatches;
    uint64_t graphics_draws;
    uint64_t pso_cache_hits;
    uint64_t pso_cache_misses;
    uint64_t shader_module_hits;
    uint64_t shader_module_misses;
    uint64_t arena_alloc_bytes;
    uint64_t arena_reclaimed_batches;
    uint64_t faults_raised;
    uint64_t cmd_batches_submitted;
    uint64_t cache_flushes;
    uint64_t sync_signals;
    uint64_t lockstep_checks;
    uint64_t lockstep_diffs;
    uint64_t ext_mem_host_imports;
    uint64_t coalesced_render_passes;
    uint64_t legacy_renderpass_draws;
    uint64_t pilot_shader_runs;
    uint64_t resident_rt_hits;
    uint64_t resident_tex_hits;
    uint64_t static_buf_hits;
    uint64_t d2h_readbacks_skipped;
    uint64_t batched_graphics_passes;
    uint64_t gpu_tile_dispatches;
    uint64_t demand_d2h_faults;
    uint64_t sync_async_submits;
    uint64_t uma_vb_ib_hits;
    /* Phase 8: EDS, async pre-lifting, push descriptors, bindless sets */
    uint64_t desc_set_allocs;
    uint64_t push_desc_hits;
    uint64_t bindless_tex_hits;
    uint64_t eds_pso_reuses;
    uint64_t async_prelift_hits;
    /* Phase 9: MT secondary recording, UMA indirect passthrough, timeline sync, spirv-opt */
    uint64_t mt_secondary_passes;
    uint64_t mt_secondary_draws;
    uint64_t uma_indirect_draws;
    uint64_t timeline_sync_waits;
    uint64_t spirv_opt_passes;
    uint64_t spirv_opt_words_before;
    uint64_t spirv_opt_words_after;
} vulkend_stats_t;

/** Context passed to direct software shader providers (e.g. src/nterp) or compute runner. */
typedef struct vulkend_dispatch_ctx {
    uint32_t as_nr;
    uint32_t gpu_arch;
    uint32_t wg_count[3];
    uint32_t wg_size[3];
    const uint8_t *code;
    size_t code_bytes;
    uint64_t code_hash;
    uint64_t shader_va;             /* Guest VA of shader binary for PC-relative FAU (0xFE/0xFF) */
    uint32_t spd_stage;             /* Shader Program Descriptor stage (1=Compute, 3=Vertex) */
    uint32_t spd_preload_mask;      /* 16-bit SPD Preload mask (bits [0:15] = R48..R63) */
    uint8_t spd_ftz_mode;           /* 2-bit SPD flush_to_zero_mode (0=Preserve,1=DX11,2=Always,3=Abrupt) */
    bool spd_suppress_nan;          /* SPD suppress_nan bit */
    bool spd_suppress_inf;          /* SPD suppress_inf bit */
    const uint32_t *fau_words;      /* Up to 256 words (Pages 0..3) */
    uint32_t fau_word_count;
    uint32_t wls_size_bytes;
    uint32_t tls_size_bytes;
    uint64_t wls_base_va;           /* Guest VA of Workgroup Local Storage from TSD */
    uint64_t tls_base_va;           /* Guest VA of Thread Local Storage from TSD */
    uint64_t srt_va;
    uint32_t srt_count;
    uint32_t ssbo_count;
    uint64_t ssbo_vas[16];
    uint32_t ssbo_sizes[16];
    struct vulkend_mem *mem;
} vulkend_dispatch_ctx_t;

struct vulkend_device;

struct vulkend_device *vulkend_device_create(const vulkend_config_t *cfg);
void vulkend_device_destroy(struct vulkend_device *dev);

int vulkend_register_shader_provider(struct vulkend_device *dev,
                                     const vulkend_shader_provider_ops_t *ops,
                                     void *ctx,
                                     int priority);

/**
 * Convenience helper for tests and overrides: registers an exact SPIR-V binary
 * for a given 64-bit Valhall shader `code_hash` without needing any translator.
 */
int vulkend_register_spirv_override(struct vulkend_device *dev,
                                    uint64_t code_hash,
                                    const uint32_t *spirv_words,
                                    size_t spirv_word_count);

/**
 * Executes a CSF RUN_COMPUTE (0x04) or RUN_COMPUTE_INDIRECT (0x2C) command
 * given the 96-word CSF staging register file and address space number.
 */
int vulkend_exec_cs_compute(struct vulkend_device *dev,
                            uint32_t as_nr,
                            uint8_t opcode,
                            const uint32_t *regs,
                            uint32_t reg_count);

/** Emits a pipeline barrier on FLUSH_CACHE2 (in-band when batching is active). */
int vulkend_on_flush_cache2(struct vulkend_device *dev, uint32_t flush_flags);

/** Flushes any pending async batch, reclaims timeline arena batches, and writes SYNC_SET32/64. */
int vulkend_on_sync_signal(struct vulkend_device *dev, uint32_t as_nr,
                           uint64_t sync_va, uint64_t value, bool is_64bit);

/** Flushes any pending async batch, reclaims timeline arena batches, and atomically adds SYNC_ADD32/64. */
/**
 * Unified CSF GPU endpoint dispatch entrypoint for RUN_COMPUTE (0x04),
 * RUN_TILING (0x05), RUN_IDVS (0x06), RUN_FRAGMENT (0x07),
 * RUN_FULLSCREEN (0x08), and RUN_COMPUTE_INDIRECT (0x2C).
 */
/** Decodes a live Mali v10 FBD + RTD[0..7] and executes clear/writeback via vulkend_mem. */
bool vulkend_exec_csf_fragment_pass(struct vulkend_mem *mem, uint32_t as_nr, uint64_t fbd_va);

int vulkend_on_csf_gpu_run(struct vulkend_device *dev,
                           uint32_t as_nr,
                           uint8_t opcode,
                           const uint32_t *regs,
                           uint32_t reg_count);

/**
 * Evaluates a CSF SYNC_WAIT32/64 condition after flushing pending async batches.
 * Returns 0 if satisfied, 1 if still blocked, or -1 on MMU fault / error.
 */
int vulkend_on_sync_wait(struct vulkend_device *dev, uint32_t as_nr,
                         uint64_t sync_va, uint64_t ref_val,
                         uint32_t cond, bool is_64bit);

int vulkend_on_sync_add(struct vulkend_device *dev, uint32_t as_nr,
                        uint64_t sync_va, uint64_t delta, bool is_64bit);

/** Phase 7B: Explicit flush granularity for async SYNC_ADD and demand-paged D2H. */
typedef enum vulkend_flush_mode {
    VULKEND_FLUSH_SUBMIT_ASYNC    = 0, /* Submit pending cmd buffer asynchronously (no wait, no D2H) */
    VULKEND_FLUSH_WAIT_ONLY       = 1, /* Submit and wait for GPU completion, skip dirty surface D2H */
    VULKEND_FLUSH_FULL_D2H        = 2, /* Submit, wait, and write all dirty resident surfaces to guest RAM */
    VULKEND_FLUSH_SYNC_LAZY_MSAA  = 3, /* Submit, wait, and D2H 1x surfaces while leaving internal MSAA RTs GPU-resident */
} vulkend_flush_mode_t;

/** Flushes any pending async compute/graphics batch using the requested flush mode. */
int vulkend_flush_pending_ex(struct vulkend_device *dev, vulkend_flush_mode_t mode);

/** Flushes any pending async compute/graphics batch and writes dirty resident surfaces to guest RAM. */
int vulkend_flush_pending(struct vulkend_device *dev);

/**
 * Targeted VA-range flush: flushes pending GPU work and dirty resident surfaces
 * ONLY if at least one dirty_on_gpu resident surface overlaps [guest_va, guest_va + size_bytes).
 * Pass as_nr == UINT32_MAX to match across all address spaces; size_bytes == 0 matches any dirty surface.
 */
int vulkend_flush_va_range(struct vulkend_device *dev, uint32_t as_nr,
                           uint64_t guest_va, size_t size_bytes);

/**
 * Targeted VA-range flush capped to host timeline <= max_tl_cap (0 = uncapped).
 * When max_tl_cap > 0, in-flight UMA slots with timeline_value > max_tl_cap and
 * uncommitted open batches are skipped because they belong to later submissions.
 */
int vulkend_flush_va_range_up_to_tl(struct vulkend_device *dev, uint32_t as_nr,
                                    uint64_t guest_va, size_t size_bytes,
                                    uint64_t max_tl_cap);

/**
 * Lock-free probe for flush_va_range_up_to_tl(). Returns 0 if no dirty resident
 * surface overlaps [guest_va, guest_va + size_bytes) and all overlapping UMA
 * writes (up to max_tl_cap) have already completed on the host timeline; returns
 * 1 if the caller must fall back to the locked vulkend_flush_va_range_up_to_tl().
 */
int vulkend_try_flush_va_range_lockfree(struct vulkend_device *dev, uint32_t as_nr,
                                        uint64_t guest_va, size_t size_bytes,
                                        uint64_t max_tl_cap);

typedef struct vulkend_guest_range {
    uint64_t va_start;
    uint64_t va_end; /* exclusive */
} vulkend_guest_range_t;

/**
 * Invalidates cached resident-surface, host-buffer, and SRDT metadata for guest
 * VA ranges modified directly in guest RAM outside vulkend (e.g. by software
 * nterp compute dispatches). Passing ranges == NULL or count == 0 invalidates
 * all cached entries for as_nr (or all address spaces when as_nr == UINT32_MAX).
 */
void vulkend_invalidate_guest_ranges(struct vulkend_device *dev,
                                     uint32_t as_nr,
                                     const vulkend_guest_range_t *ranges,
                                     size_t count);

/**
 * Registers a contiguous host-virtual physical memory slab (e.g. ukshim_phys_arena)
 * for persistent UMA zero-copy BDA via VK_EXT_external_memory_host.
 * Returns 0 if imported and active, 1 if unsupported or disabled by VULKEND_UMA_ZEROCOPY=0,
 * or -1 on invalid arguments.
 */
/**
 * Phase 6F (Workstream P5): Zero-copy dma-buf WSI export for a resident color
 * surface. When the host ICD supports VK_KHR_external_memory_fd +
 * VK_EXT_external_memory_dma_buf (and VULKEND_WSI_ZEROCOPY != 0), returns a
 * freshly exported dma-buf FD (caller owns and closes) plus modifier/stride.
 * Returns 0 on success, -1 if unavailable or surface is not dma-buf backed.
 */
int vulkend_export_surface_dmabuf(struct vulkend_device *dev,
                                  uint32_t as_nr,
                                  uint64_t guest_va,
                                  int *out_fd,
                                  uint64_t *out_modifier,
                                  uint32_t *out_stride);

/**
 * Phase 7D: Zero-copy WSI present export returning both a dma-buf FD and an
 * optional host sync_file FD (via VK_KHR_external_semaphore_fd). When guest_va
 * is 0, exports the most recently rendered color surface. Marks the exported
 * surface clean so final swapchain D2H readback is skipped (rb_bytes = 0).
 */
int vulkend_export_surface_dmabuf_sync(struct vulkend_device *dev,
                                       uint32_t as_nr,
                                       uint64_t guest_va,
                                       int *out_dmabuf_fd,
                                       int *out_sync_fd,
                                       uint64_t *out_modifier,
                                       uint32_t *out_stride);

int vulkend_register_phys_slab(struct vulkend_device *dev,
                               void *host_base,
                               size_t size_bytes,
                               uint64_t phys_base);

int vulkend_register_phys_slab_fd(struct vulkend_device *dev,
                                  void *host_base,
                                  size_t size_bytes,
                                  uint64_t phys_base,
                                  int memfd);

/** Snapshot of persistent VM_BIND-synchronized GPU radix page table state. */
typedef struct vulkend_gpu_pt_info {
    uint64_t l1_bda;
    uint64_t scratch_page_bda;
    uint32_t l1_slots;
    uint32_t enabled;
    uint64_t mapped_pages;
    uint64_t l2_leaves_allocated;
    uint64_t generation;
    uint64_t ssbo_hits;
} vulkend_gpu_pt_info_t;

/**
 * Synchronizes a guest VA mapping into the persistent 2-level GPU radix page table
 * (when VULKEND_PERSISTENT_GPU_PT=1 or VULKEND_FAST_UMA_DESC=1). Resolves host_ptr
 * to its persistent UMA BDA; no-op when disabled or host_ptr is outside UMA slabs.
 * Returns 0 on success (or no-op), -1 on error.
 */
int vulkend_notify_va_map(struct vulkend_device *dev,
                          uint32_t as_nr,
                          uint64_t guest_va,
                          void *host_ptr,
                          size_t size_bytes,
                          uint32_t perm_flags);

/**
 * Synchronizes a guest VA unmap into the persistent 2-level GPU radix page table.
 * Waits for any in-flight async FrameSlots before clearing PTEs so active GPU shaders
 * cannot experience use-after-free. Returns 0 on success (or no-op), -1 on error.
 */
int vulkend_notify_va_unmap(struct vulkend_device *dev,
                            uint32_t as_nr,
                            uint64_t guest_va,
                            size_t size_bytes);

/** Queries persistent GPU page table BDA and telemetry for as_nr. */
int vulkend_get_gpu_pt_info(const struct vulkend_device *dev,
                            uint32_t as_nr,
                            vulkend_gpu_pt_info_t *out_info);

/**
 * Translates guest_va through the persistent GPU page table for as_nr.
 * Returns scratch_page_bda + page_offset (never 0 when enabled) and sets
 * *out_faulted = 1 if unmapped or lacking required_perm.
 */
uint64_t vulkend_translate_gpu_pt(const struct vulkend_device *dev,
                                  uint32_t as_nr,
                                  uint64_t guest_va,
                                  uint32_t required_perm,
                                  int *out_faulted);


/** Per-BO allocation descriptor returned by vulkend_flat_bo_alloc() (Sprint 2). */
typedef struct vulkend_flat_bo_info {
    uint64_t bo_id;
    void *host_ptr;
    uint64_t vk_bda;
    uint64_t slab_offset;
    size_t size_bytes;
    int memfd;
    size_t memfd_offset;
} vulkend_flat_bo_info_t;

/** Telemetry snapshot for Relaxed MMU slab pool & deferred epoch reclamation. */
typedef struct vulkend_relaxed_mmu_stats {
    uint64_t relaxed_mode_active;
    uint64_t gpu_pt_maps;
    uint64_t gpu_pt_unmaps;
    uint64_t gpu_pt_l2_allocs;
    uint64_t gpu_pt_unmap_waits;
    uint64_t relaxed_va_maps;
    uint64_t relaxed_deferred_unmaps;
    uint64_t relaxed_reclaimed;
    uint64_t relaxed_discard_on_unmap;
    uint64_t relaxed_backpressure_waits;
    uint64_t flat_slabs_allocated;
    uint64_t flat_active_bo_count;
    uint64_t flat_retired_queue_depth;
    uint64_t flat_retired_bytes;
    uint64_t flat_max_retired_bytes;
    /* Sprint 3 (S3.1-S3.5) API-directed flat descriptor & surface telemetry */
    uint64_t relaxed_flat_desc_hits;
    uint64_t relaxed_bo_alias_hits;
    uint64_t relaxed_srdt_gen_hits;
    uint64_t relaxed_desc_bind_hits;
    uint64_t relaxed_host_span_hits;
} vulkend_relaxed_mmu_stats_t;

/** Allocate a page-aligned BO from the 64 MiB memfd + Vulkan FlatSlabPool. */
int vulkend_flat_bo_alloc(struct vulkend_device *dev,
                          size_t size_bytes,
                          vulkend_flat_bo_info_t *out_bo);

/** Retire a FlatSlabPool BO using FIFO timeline-epoch deferred reclamation. */
int vulkend_flat_bo_retire(struct vulkend_device *dev, uint64_t bo_id);

/** Poll host timeline semaphore and drain completed retired BOs/ranges. */
int vulkend_poll_reclaim_retired(struct vulkend_device *dev, size_t *out_reclaimed);

/** Override the deferred-retirement backpressure watermark (default 256 MiB). */
int vulkend_set_retired_bo_watermark(struct vulkend_device *dev, size_t max_bytes);

/** Snapshot Relaxed MMU and gpu_pt counters for diagnostics and exit-gate tests. */
int vulkend_get_relaxed_mmu_stats(const struct vulkend_device *dev,
                                  vulkend_relaxed_mmu_stats_t *out_stats);

void vulkend_get_stats(const struct vulkend_device *dev, vulkend_stats_t *out_stats);
struct vulkend_mem *vulkend_device_mem(struct vulkend_device *dev);

/**
 * Phase 8B: Enqueues a Valhall shader request onto the background async
 * pre-lifting pool so Valhall->SPIR-V translation completes off the draw
 * critical path (and populates the on-disk SPIR-V cache when enabled).
 */
int vulkend_prelift_shader_async(struct vulkend_device *dev,
                                 const vulkend_shader_request_t *req);

/**
 * Phase 9B: Cross-queue VK_KHR_timeline_semaphore sync bridge (for guest drm_syncobj).
 * - vulkend_get_timeline_value: non-blocking query of the host GPU's completed timeline counter.
 * - vulkend_wait_timeline_value: waits directly on host VkSemaphore until value is reached.
 * - vulkend_submit_async_timeline_fence: submits any open batch asynchronously and returns
 *   its host timeline semaphore signal value in *out_value.
 */
uint64_t vulkend_get_timeline_value(const struct vulkend_device *dev);
uint64_t vulkend_get_submitted_timeline_value(const struct vulkend_device *dev);
int vulkend_wait_timeline_value(struct vulkend_device *dev, uint64_t value, uint64_t timeout_ns);
int vulkend_submit_async_timeline_fence(struct vulkend_device *dev, uint64_t *out_value);
uint64_t vulkend_reserve_pending_timeline(struct vulkend_device *dev);

/**
 * v156 P6.1: Direct host-swapchain present API (for VK_LAYER_PANTHOR_wsi_host_present).
 * Allows vulkend's existing host VkDevice + VkQueue to create a real host VkSwapchainKHR
 * bound to the app's native window and present directly from resident color RTs via
 * vkCmdCopyImage/vkCmdBlitImage inside the active GFX command buffer (zero PRIME DMA-BUF,
 * zero comp_g2g_bda, and full OPTIMAL/DCC render target tiling via P7.1).
 */
typedef enum vulkend_host_surface_kind {
    VULKEND_HOST_SURFACE_NONE = 0,
    VULKEND_HOST_SURFACE_XCB = 1,
    VULKEND_HOST_SURFACE_XLIB = 2,
    VULKEND_HOST_SURFACE_WAYLAND = 3,
} vulkend_host_surface_kind_t;

typedef struct vulkend_host_surface_desc {
    uint32_t kind;          /* vulkend_host_surface_kind_t */
    uint32_t width;
    uint32_t height;
    uint32_t vk_format;     /* guest VkFormat */
    uint32_t present_mode;  /* guest VkPresentModeKHR */
    uint32_t min_image_count;
    void *native_display;   /* xcb_connection_t*, Display*, or wl_display* */
    uint64_t native_window; /* xcb_window_t, Window, or (uintptr_t)wl_surface* */
} vulkend_host_surface_desc_t;

uint64_t vulkend_host_present_create(struct vulkend_device *dev,
                                     const vulkend_host_surface_desc_t *desc,
                                     uint32_t *out_image_count);
int vulkend_host_present_register_image(struct vulkend_device *dev,
                                        uint64_t swapchain_handle,
                                        uint32_t img_idx,
                                        uint64_t guest_va,
                                        uint32_t width,
                                        uint32_t height,
                                        uint32_t vk_format);
int vulkend_host_present_acquire(struct vulkend_device *dev,
                                 uint64_t swapchain_handle,
                                 uint64_t timeout_ns,
                                 uint32_t *out_host_idx);
void vulkend_host_present_arm(struct vulkend_device *dev,
                              uint64_t swapchain_handle,
                              uint32_t guest_img_idx);
int vulkend_host_present_submit(struct vulkend_device *dev,
                                uint64_t swapchain_handle,
                                uint32_t guest_img_idx);
void vulkend_host_present_destroy(struct vulkend_device *dev,
                                  uint64_t swapchain_handle);

/**
 * Perfetto external trace instrumentation (gated on VULKEND_TRACE_JSON).
 * - vulkend_trace_now_us: returns current trace-relative timestamp in microseconds,
 *   or 0 when tracing is disabled (zero overhead in non-traced runs).
 * - vulkend_record_external_trace_slice: appends a duration ('X') slice on the given
 *   track (e.g. tid=3 for kernel ioctls) when tracing is enabled.
 */
uint64_t vulkend_trace_now_us(const struct vulkend_device *dev);
void vulkend_record_external_trace_slice(struct vulkend_device *dev,
                                         const char *name,
                                         const char *cat,
                                         uint32_t tid,
                                         uint64_t ts_us,
                                         uint64_t dur_us,
                                         const char *k0,
                                         uint64_t v0,
                                         const char *k1,
                                         uint64_t v1);
void vulkend_record_external_trace_counter(struct vulkend_device *dev,
                                           const char *name,
                                           const char *key,
                                           uint64_t val);
void vulkend_set_external_mmu_stats(struct vulkend_device *dev,
                                    uint64_t tlb_hits,
                                    uint64_t tlb_misses,
                                    uint64_t lpae_walks);
void vulkend_record_frame_rusage_counters(struct vulkend_device *dev);

/** Exclusive per-phase profiling breakdown (WS-0.3 verification & telemetry). */
typedef struct vulkend_prof_breakdown {
    double exec_gfx_total_ms;
    double desc_parse_net_ms;
    double rt_setup_ms;
    double tex_upload_ms;
    double rt_preload_ms;
    double srdt_parse_ms;
    double vb_ib_ms;
    double shader_lift_ms;
    double pso_lookup_ms;
    double h2d_upload_ms;
    double cmd_record_ms;
    uint64_t ext_tlb_hits;
    uint64_t ext_tlb_misses;
    uint64_t ext_lpae_walks;
    uint64_t flush_sync_wait;
    uint64_t tex_comp_flush_skips;
    uint64_t vb_comp_flush_skips;
    uint64_t tex_slice_uma_skips;
} vulkend_prof_breakdown_t;
void vulkend_get_prof_breakdown(const struct vulkend_device *dev, vulkend_prof_breakdown_t *out);

/** Computes 64-bit FNV-1a hash of a Valhall shader binary. */
uint64_t vulkend_hash_code(const void *data, size_t len);

/**
 * Returns bytes-per-pixel for a Valhall RT writeback color_fmt paired with internal_fmt.
 * Float internal formats (16..20: R16F..RGBA16F, RG11F_B10F) disambiguate color_fmt=16..20
 * from normalized 8-bit/16-bit formats (e.g. color_fmt=20 is 4 Bpp RG11F_B10F vs 2 Bpp R4G4B4A4).
 */
uint32_t vulkend_color_format_bpp(uint32_t color_fmt, uint32_t internal_fmt);

/**
 * Packs a Valhall RTD clear color (clr[0..3]) into guest memory pixel bytes (out_px)
 * according to internal_fmt, writeback wb_fmt, and 12-bit component swizzle.
 */
void vulkend_pack_rt_clear_pixel(uint32_t internal_fmt, uint32_t wb_fmt, uint32_t swizzle,
                                 const uint32_t clr[4], uint8_t out_px[16], uint32_t *out_bpp);

#ifdef __cplusplus
}
#endif

#endif /* VULKEND_H */

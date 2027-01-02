#ifndef VULKEND_MEM_H
#define VULKEND_MEM_H

#include "vulkend_faults.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Page-level access intent checked against guest LPAE permissions. */
typedef enum vulkend_mem_access {
    VULKEND_ACCESS_READ  = 1u << 0,
    VULKEND_ACCESS_WRITE = 1u << 1,
    VULKEND_ACCESS_EXEC  = 1u << 2,
} vulkend_mem_access_t;

/**
 * Minimal page descriptor returned by the host driver's opaque LPAE lookup.
 * Keeps kbase_context, panthor_vm, and ukshim_phys_arena completely hidden
 * from src/vulkend.
 */
typedef struct vulkend_page_info {
    void *host_ptr;        /* Host CPU mapping for this 4 KiB page (NULL if unmapped) */
    uint64_t phys_addr;    /* Guest physical address (4 KiB aligned) */
    uint32_t perm_flags;   /* Bitmask of vulkend_mem_access_t */
    uint32_t cache_attr;   /* 0=uncached/device, 1=coherent, 2=non-coherent GPU */
    bool valid;            /* True iff LPAE PTE is valid */
    uint8_t fault_level;   /* LPAE level (0..3) if valid==false or perm denied */
} vulkend_page_info_t;

/**
 * Opaque page-table query interface implemented by libpanthor / libmali_kbase
 * (or unit test mocks).
 */
typedef struct vulkend_mem_ops {
    bool (*lookup_page)(void *ctx,
                        uint32_t as_nr,
                        uint64_t vpn,
                        vulkend_page_info_t *out_page);
    /* Optional fast path: returns true if [gpu_va, gpu_va + len) is backed by a
     * single contiguous host pointer with uniform perm_flags. */
    bool (*lookup_range)(void *ctx,
                         uint32_t as_nr,
                         uint64_t gpu_va,
                         size_t len,
                         void **out_host_ptr,
                         uint32_t *out_perm_flags);
    /* Optional Phase 6D fast path: returns monotonic BO CPU-write generation
     * and whether the backing BO was created with NO_MMAP (CPU-inaccessible). */
    bool (*lookup_bo_gen)(void *ctx,
                          uint32_t as_nr,
                          uint64_t gpu_va,
                          size_t len,
                          uint64_t *out_gen,
                          bool *out_no_mmap);
} vulkend_mem_ops_t;

typedef struct vulkend_mem_status {
    bool ok;
    vulkend_fault_kind_t fault_kind;
    uint32_t mali_fault_status;
    uint64_t fault_va;
} vulkend_mem_status_t;

struct vulkend_mem;

struct vulkend_mem *vulkend_mem_create(const vulkend_mem_ops_t *ops, void *ops_ctx);
void vulkend_mem_destroy(struct vulkend_mem *mem);

/** Registers a fault callback invoked immediately when any access fails LPAE checks. */
void vulkend_mem_set_fault_cb(struct vulkend_mem *mem,
                              vulkend_fault_cb_t cb,
                              void *user_data);

/** Page-granular LPAE-validated read across arbitrary 4 KiB page boundaries. */
vulkend_mem_status_t vulkend_mem_read(struct vulkend_mem *mem,
                                      uint32_t as_nr,
                                      uint64_t gpu_va,
                                      void *dst,
                                      size_t len,
                                      vulkend_mem_access_t access);

/** Page-granular LPAE-validated write across arbitrary 4 KiB page boundaries. */
vulkend_mem_status_t vulkend_mem_write(struct vulkend_mem *mem,
                                       uint32_t as_nr,
                                       uint64_t gpu_va,
                                       const void *src,
                                       size_t len);

/**
 * Checks whether a single 4 KiB page is mapped with `required_access` without
 * copying data. Used by BDA radix-table construction and fault diagnostics.
 */
vulkend_mem_status_t vulkend_mem_check_page(struct vulkend_mem *mem,
                                            uint32_t as_nr,
                                            uint64_t gpu_va,
                                            vulkend_mem_access_t required_access,
                                            vulkend_page_info_t *out_info);

/**
 * Silent LPAE page probe for speculative staging (e.g., FAU pointer discovery).
 * Returns true iff the 4 KiB page containing `gpu_va` is valid and mapped,
 * without ever invoking the fault callback on unmapped pages.
 */
bool vulkend_mem_probe_page(struct vulkend_mem *mem,
                            uint32_t as_nr,
                            uint64_t gpu_va,
                            vulkend_page_info_t *out_info);

/** Phase 6D: O(1) BO generation lookup (returns false if mem_ops.lookup_bo_gen is unset). */
bool vulkend_mem_lookup_bo_gen(struct vulkend_mem *mem,
                               uint32_t as_nr,
                               uint64_t gpu_va,
                               size_t len,
                               uint64_t *out_gen,
                               bool *out_no_mmap);

/** Phase 6D: Returns contiguous host CPU pointer for [gpu_va, gpu_va + len) if available. */
bool vulkend_mem_lookup_host_range(struct vulkend_mem *mem,
                                   uint32_t as_nr,
                                   uint64_t gpu_va,
                                   size_t len,
                                   void **out_host_ptr);

/**
 * Updates/populates a CPU-accessible 2-level Guest-VA-to-Host-BDA radix table
 * entry for `[guest_va, guest_va + size)` pointing at `host_bda` with `perm_flags`.
 * Used by the runtime to map guest BDA buffers into Vulkan PhysicalStorageBuffer64
 * shaders and verify RO/unmapped fault generation in unit tests.
 */
typedef struct vulkend_bda_radix_entry {
    uint64_t guest_vpn;
    uint64_t host_bda;
    uint32_t perm_flags;
    uint32_t valid;
} vulkend_bda_radix_entry_t;

bool vulkend_mem_bda_register(struct vulkend_mem *mem,
                              uint32_t as_nr,
                              uint64_t guest_va,
                              size_t len,
                              uint64_t host_bda,
                              uint32_t perm_flags);

/**
 * Silently probes the per-AS BDA radix table for `guest_va` without invoking
 * any fault callback on miss or permission mismatch.
 */
bool vulkend_mem_bda_probe(struct vulkend_mem *mem,
                           uint32_t as_nr,
                           uint64_t guest_va,
                           vulkend_mem_access_t access,
                           uint64_t *out_host_bda);

/**
 * v234 S4C.2: Range-based BDA radix probe. Returns the number of consecutive
 * 4 KiB-aligned bytes starting at `start_va` (up to `max_bytes`) that are
 * already registered in `mem->bda_radix` for `as_nr` with at least `access`
 * permissions (and optionally excluding pages whose host BDA falls inside
 * `[exclude_bda_lo, exclude_bda_hi)` when `exclude_bda_hi > exclude_bda_lo`).
 * Uses O(1) per-4 MiB L2 summary counts when whole L2 tables qualify.
 */
size_t vulkend_mem_bda_probe_run(struct vulkend_mem *mem,
                                 uint32_t as_nr,
                                 uint64_t start_va,
                                 size_t max_bytes,
                                 vulkend_mem_access_t access,
                                 uint64_t exclude_bda_lo,
                                 uint64_t exclude_bda_hi,
                                 uint64_t *out_first_bda);

/**
 * v234 S4C.2: Returns true if the entire 4 KiB-aligned range
 * `[start_va, start_va + len)` is already registered in `mem->bda_radix`
 * with contiguous host BDAs starting at `expected_host_bda` and at least
 * `required_perms` permissions.
 */
bool vulkend_mem_bda_is_contig_registered(struct vulkend_mem *mem,
                                          uint32_t as_nr,
                                          uint64_t start_va,
                                          size_t len,
                                          uint64_t expected_host_bda,
                                          uint32_t required_perms);

/** Returns true if any page in [guest_va, guest_va + len) is registered with
 *  VULKEND_ACCESS_WRITE in mem's BDA radix map for as_nr (or any AS if UINT32_MAX). */
bool vulkend_mem_bda_has_writable_overlap(struct vulkend_mem *mem,
                                          uint32_t as_nr,
                                          uint64_t guest_va,
                                          size_t len);

bool vulkend_mem_bda_translate(struct vulkend_mem *mem,
                               uint32_t as_nr,
                               uint64_t guest_va,
                               vulkend_mem_access_t access,
                               uint64_t *out_host_bda,
                               vulkend_mem_status_t *out_status);

void vulkend_mem_bda_clear_as(struct vulkend_mem *mem, uint32_t as_nr);
void vulkend_mem_bda_clear_range(struct vulkend_mem *mem, uint32_t as_nr,
                                 uint64_t bda_lo, uint64_t bda_hi);

/**
 * Erases guest VA mappings in [guest_va, guest_va + size_bytes) from `mem->bda_radix`
 * for `as_nr` (or all address spaces when `as_nr == UINT32_MAX`). Passing
 * `guest_va == 0 && size_bytes == SIZE_MAX` clears the entire address space map.
 */
void vulkend_mem_bda_clear_va_range(struct vulkend_mem *mem, uint32_t as_nr,
                                    uint64_t guest_va, size_t size_bytes);

/**
 * GPU-side open-addressed 48-bit Guest-VA -> Host-BDA hash table slot
 * bound at Set 0 Binding 14 (16,384 slots x 16 bytes = 256 KiB, 64 MiB VA span),
 * followed by three 256-slot per-stage SRT directories (Fragment/Compute, Vertex
 * Position, and Vertex Varying) and optional Texture/Sampler directories.
 * A slot with host_bda == 0 is empty / unmapped.
 */
#define VULKEND_BDA_HASH_SLOTS 16384U
#define VULKEND_BDA_HASH_SHIFT 50U
#define VULKEND_SRT_DIR_OFFSET VULKEND_BDA_HASH_SLOTS
#define VULKEND_SRT_DIR_SLOTS 256U
#define VULKEND_VS_SRT_DIR_OFFSET (VULKEND_SRT_DIR_OFFSET + VULKEND_SRT_DIR_SLOTS)
#define VULKEND_VARY_SRT_DIR_OFFSET (VULKEND_VS_SRT_DIR_OFFSET + VULKEND_SRT_DIR_SLOTS)
#define VULKEND_BDA_BASE_SLOTS (VULKEND_VARY_SRT_DIR_OFFSET + VULKEND_SRT_DIR_SLOTS)
#define VULKEND_TEX_DIR_OFFSET VULKEND_BDA_BASE_SLOTS
#define VULKEND_TEX_DIR_MAX_ENTRIES 8192u
#define VULKEND_TEX_DIR_HASH_MASK (VULKEND_TEX_DIR_MAX_ENTRIES - 1u)
#define VULKEND_TEX_DIR_HASH_SHIFT 19u
#define VULKEND_TEX_DIR_PROBE_STEPS 16u
#define VULKEND_TEX_DIR_SLOTS_PER_ENTRY 3u
#define VULKEND_TEX_DIR_SLOTS  (VULKEND_TEX_DIR_MAX_ENTRIES * VULKEND_TEX_DIR_SLOTS_PER_ENTRY)
#define VULKEND_SAMP_DIR_OFFSET (VULKEND_TEX_DIR_OFFSET + VULKEND_TEX_DIR_SLOTS)
#define VULKEND_SAMP_DIR_MAX_ENTRIES 8192u
#define VULKEND_SAMP_DIR_HASH_MASK (VULKEND_SAMP_DIR_MAX_ENTRIES - 1u)
#define VULKEND_SAMP_DIR_HASH_SHIFT 19u
#define VULKEND_SAMP_DIR_PROBE_STEPS 16u
#define VULKEND_SAMP_DIR_SLOTS VULKEND_SAMP_DIR_MAX_ENTRIES
#define VULKEND_DIR_FIB_HASH_MULT 2654435769u
#define VULKEND_BDA_TOTAL_SLOTS (VULKEND_BDA_BASE_SLOTS + VULKEND_TEX_DIR_SLOTS + VULKEND_SAMP_DIR_SLOTS)
/* Compact Tex/Samp directory layout used when persistent GPU PT (bda_mode == 2) is active:
 * slot 0 is reserved as the NOT-FOUND sentinel for fn_tex_dir_lookup, followed immediately
 * by the Texture and Sampler directories (skipping the unused 259 KiB legacy BDA+SRT prefix). */
#define VULKEND_COMPACT_TEX_DIR_OFFSET 1u
#define VULKEND_COMPACT_SAMP_DIR_OFFSET (VULKEND_COMPACT_TEX_DIR_OFFSET + VULKEND_TEX_DIR_SLOTS)
#define VULKEND_COMPACT_TEX_SAMP_SLOTS (VULKEND_COMPACT_SAMP_DIR_OFFSET + VULKEND_SAMP_DIR_SLOTS)
#define VULKEND_BDA_HASH_MULT  0x9E3779B97F4A7C15ULL

/* 2-level GPU radix page table constants (L1 chunk directory -> 8 KiB L2 leaf pages).
 * Each L2 leaf covers 1,024 x 4 KiB pages = 4 MiB, so 16,384 L1 slots span up to 64 GiB. */
#define VULKEND_BDA_RADIX_L2_BITS     10U
#define VULKEND_BDA_RADIX_L2_ENTRIES  (1U << VULKEND_BDA_RADIX_L2_BITS)
#define VULKEND_BDA_RADIX_L2_MASK     (VULKEND_BDA_RADIX_L2_ENTRIES - 1U)
#define VULKEND_BDA_RADIX_L2_BYTES    (VULKEND_BDA_RADIX_L2_ENTRIES * sizeof(uint64_t))
#define VULKEND_BDA_RADIX_L1_TAG_BIT  (1ULL << 63)
#define VULKEND_BDA_RADIX_L1_PTR_BIT  1ULL

typedef struct vulkend_bda_hash_slot {
    uint64_t guest_vpn;  /* 36-bit VPN: (guest_va & 0x0000FFFFFFFFFFFFULL) >> 12 */
    uint64_t host_bda;   /* 4 KiB-aligned Host VkDeviceAddress (0 = empty) */
} vulkend_bda_hash_slot_t;

/**
 * Populates a 64 KiB open-addressed GPU hash table from the per-AS bda_radix
 * map using linear probing. Returns the number of mapped 4 KiB pages inserted.
 */
uint32_t vulkend_mem_bda_fill_hash_table(struct vulkend_mem *mem,
                                         uint32_t as_nr,
                                         vulkend_bda_hash_slot_t *slots,
                                         uint32_t slot_count);

/**
 * Same as vulkend_mem_bda_fill_hash_table, additionally reporting the number of
 * dropped pages via out_overflowed (if non-NULL) so callers can fail loudly.
 */
uint32_t vulkend_mem_bda_fill_hash_table_ex(struct vulkend_mem *mem,
                                            uint32_t as_nr,
                                            vulkend_bda_hash_slot_t *slots,
                                            uint32_t slot_count,
                                            uint32_t *out_overflowed);

/**
 * Returns the monotonically increasing generation counter incremented whenever
 * any BDA page mapping is registered, updated, or cleared.
 */
uint64_t vulkend_mem_bda_get_gen(const struct vulkend_mem *mem);

/**
 * Counts valid mapped 4 KiB pages registered for `as_nr`, stopping early once
 * `total >= stop_after` (when `stop_after > 0`).
 */
uint32_t vulkend_mem_bda_count_pages(const struct vulkend_mem *mem,
                                     uint32_t as_nr,
                                     uint32_t stop_after);

/**
 * CPU reference lookup matching the GPU %fn_bda_translate linear-probe hash
 * algorithm. Returns the translated host BDA (page_base + page_off), or 0 if
 * the 48-bit guest VA is unmapped.
 */
uint64_t vulkend_mem_bda_lookup_hash_table(const vulkend_bda_hash_slot_t *slots,
                                           uint32_t slot_count,
                                           uint64_t guest_va);

/** Allocator callback for 8 KiB GPU-resident L2 radix leaf tables. */
typedef bool (*vulkend_bda_l2_alloc_fn_t)(void *user,
                                          size_t bytes,
                                          void **out_cpu_ptr,
                                          uint64_t *out_host_bda);

/** Reader callback mapping an L2 leaf host_bda back to a host uint64_t[1024] pointer (for CPU verification). */
typedef const uint64_t *(*vulkend_bda_l2_resolve_fn_t)(void *user, uint64_t l2_host_bda);

/**
 * Populates a 2-level GPU radix page table: L1 chunk entries `(vpn >> 10) | (1<<63)`
 * in `l1_slots` pointing to 8 KiB L2 leaf arrays allocated via `alloc_l2_cb`.
 * Supports up to `l1_slot_count * 4 MiB` (64 GiB for 16,384 slots) of scattered guest pages.
 * Returns total 4 KiB pages inserted.
 */
uint32_t vulkend_mem_bda_fill_radix_l1(struct vulkend_mem *mem,
                                       uint32_t as_nr,
                                       vulkend_bda_hash_slot_t *l1_slots,
                                       uint32_t l1_slot_count,
                                       vulkend_bda_l2_alloc_fn_t alloc_l2_cb,
                                       void *alloc_l2_user,
                                       uint32_t *out_l2_tables,
                                       uint32_t *out_overflowed);

/**
 * CPU reference lookup matching the GPU 2-level radix + 1-level fallback %fn_bda_translate.
 */
uint64_t vulkend_mem_bda_lookup_radix_l1(const vulkend_bda_hash_slot_t *l1_slots,
                                         uint32_t l1_slot_count,
                                         vulkend_bda_l2_resolve_fn_t resolve_l2_cb,
                                         void *resolve_l2_user,
                                         uint64_t guest_va);
void vulkend_mem_invalidate_tlb(struct vulkend_mem *mem);
void vulkend_mem_invalidate_bo_gen_tlb(struct vulkend_mem *mem);

/**
 * Checks whether `[gpu_va, gpu_va + size)` is LPAE-mapped with `required_perms`
 * across contiguous host virtual memory. On success writes the base host pointer
 * to `*out_host_ptr` and returns true (enabling VK_EXT_external_memory_host Path A).
 */
bool vulkend_mem_try_contiguous_host_ptr(struct vulkend_mem *mem,
                                         uint32_t as_nr,
                                         uint64_t gpu_va,
                                         size_t size,
                                         uint32_t required_perms,
                                         void **out_host_ptr);

#ifdef __cplusplus
}
#endif

#endif /* VULKEND_MEM_H */

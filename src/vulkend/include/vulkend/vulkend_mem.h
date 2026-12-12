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

bool vulkend_mem_bda_translate(struct vulkend_mem *mem,
                               uint32_t as_nr,
                               uint64_t guest_va,
                               vulkend_mem_access_t access,
                               uint64_t *out_host_bda,
                               vulkend_mem_status_t *out_status);

void vulkend_mem_bda_clear_as(struct vulkend_mem *mem, uint32_t as_nr);
void vulkend_mem_invalidate_tlb(struct vulkend_mem *mem);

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

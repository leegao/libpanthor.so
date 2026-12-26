#pragma once
#include "nterp/nterp_warp.h"
#include <cstddef>
#include <cstdint>

namespace nterp {

/** Page-level access permission flags (mirrors Mali LPAE PTE permissions). */
enum NterpMemPerm : uint32_t {
    NTERP_PERM_READ  = 1u << 0,
    NTERP_PERM_WRITE = 1u << 1,
    NTERP_PERM_EXEC  = 1u << 2,
};

/** Page descriptor returned by the host LPAE page-table callback. */
struct NterpPageInfo {
    void*    host_ptr = nullptr; // Host backing for this 4 KiB page
    uint64_t phys_addr = 0;      // Guest PA (4 KiB aligned)
    uint32_t perm_flags = 0;     // Bitmask of NterpMemPerm
    bool     valid = false;
    uint8_t  fault_level = 3;    // LPAE level (0..3) on fault
};

/** Opaque LPAE page-table callback interface (decoupled from kernel drivers). */
struct NterpMemOps {
    bool (*lookup_page)(void* ctx, uint32_t as_nr, uint64_t vpn, NterpPageInfo* out_page);
    void* ctx = nullptr;
};

/** Detailed MMU fault record (matches Mali AS_FAULTSTATUS encoding). */
struct NterpMemFaultInfo {
    NterpFault fault = NTERP_FAULT_NONE;
    uint32_t   as_nr = 0;
    uint32_t   as_faultstatus = 0; // [7:0]=0xC0|lvl (trans) or 0xC8|lvl (perm), [9:8]=access
    uint64_t   fault_va = 0;
};

/** Valhall LOAD/STORE access width in bytes. */
enum class NterpMemWidth : uint8_t {
    I8   = 1,
    I16  = 2,
    I24  = 3,
    I32  = 4,
    I48  = 6,
    I64  = 8,
    I96  = 12,
    I128 = 16,
};

/** Valhall ATOM / ACMPXCHG operation kind. */
enum class NterpAtomOp : uint8_t {
    ADD = 0,
    MIN_S = 1,
    MAX_S = 2,
    MIN_U = 3,
    MAX_U = 4,
    AND = 5,
    OR = 6,
    XOR = 7,
    XCHG = 8,
    CMPXCHG = 9, // ACMPXCHG (BUG-007): compares against cmp_val, swaps with op_val, returns old
};

/** Encodes Mali LPAE AS_FAULTSTATUS word. */
uint32_t nterp_encode_as_faultstatus(NterpFault fault,
                                     uint8_t lpae_level,
                                     NterpMemPerm access) noexcept;

/** Page-granular LPAE-validated read across arbitrary 4 KiB page boundaries. */
NterpFault nterp_mem_read(const NterpMemOps& ops,
                          uint32_t as_nr,
                          uint64_t gpu_va,
                          void* dst,
                          size_t len,
                          NterpMemFaultInfo* out_fault = nullptr) noexcept;

/** Page-granular LPAE-validated write across arbitrary 4 KiB page boundaries. */
NterpFault nterp_mem_write(const NterpMemOps& ops,
                           uint32_t as_nr,
                           uint64_t gpu_va,
                           const void* src,
                           size_t len,
                           NterpMemFaultInfo* out_fault = nullptr) noexcept;

/**
 * Executes Valhall LOAD (i8..i128) across active lanes.
 *
 * - `base_vas`: per-lane 64-bit base GPU VA.
 * - `byte_offset`: signed immediate offset added to each lane's base VA.
 * - `sext`: sign-extend i8/i16/i24 into 32-bit GPR (ignored for >= i32 or sub-register lane).
 * - `sub_lane`: if >= 0 (NEW-3), writes i8 into byte lane 0..3 or i16 into half lane 0..1
 *   of `dst_reg`, preserving untouched bits of `dst_reg`. Pass -1 for full register write.
 */
NterpFault nterp_exec_load(NterpWarpState& warp,
                           const NterpMemOps& ops,
                           uint32_t as_nr,
                           uint8_t dst_reg,
                           NterpMemWidth width,
                           bool sext,
                           int8_t sub_lane,
                           const uint64_t* base_vas,
                           int32_t byte_offset,
                           NterpMemFaultInfo* out_fault = nullptr) noexcept;

/**
 * Executes Valhall STORE (i8..i128) across active, non-helper lanes.
 * Helper lanes (set in `warp.discard_mask`) are silently suppressed.
 *
 * - `sub_lane`: if >= 0 (NEW-3), extracts i8 from byte lane 0..3 or i16 from half lane 0..1
 *   of `src_reg`. Pass -1 for standard LSB extraction.
 */
NterpFault nterp_exec_store(const NterpWarpState& warp,
                            const NterpMemOps& ops,
                            uint32_t as_nr,
                            uint8_t src_reg,
                            NterpMemWidth width,
                            int8_t sub_lane,
                            const uint64_t* base_vas,
                            int32_t byte_offset,
                            NterpMemFaultInfo* out_fault = nullptr) noexcept;

/**
 * Executes Valhall LD_CHECKED (NEW-2 robustBufferAccess).
 * Out-of-bounds lanes (`offset < 0` or `offset + width > buf_size`) return 0 without faulting.
 */
NterpFault nterp_exec_ld_checked(NterpWarpState& warp,
                                 const NterpMemOps& ops,
                                 uint32_t as_nr,
                                 uint8_t dst_reg,
                                 NterpMemWidth width,
                                 bool sext,
                                 uint64_t buf_base_va,
                                 uint64_t buf_size_bytes,
                                 const int64_t* lane_offsets,
                                 NterpMemFaultInfo* out_fault = nullptr) noexcept;

/**
 * Executes Valhall ST_CHECKED (NEW-2 robustBufferAccess).
 * Out-of-bounds lanes and helper lanes are silently dropped without faulting.
 */
NterpFault nterp_exec_st_checked(const NterpWarpState& warp,
                                 const NterpMemOps& ops,
                                 uint32_t as_nr,
                                 uint8_t src_reg,
                                 NterpMemWidth width,
                                 uint64_t buf_base_va,
                                 uint64_t buf_size_bytes,
                                 const int64_t* lane_offsets,
                                 NterpMemFaultInfo* out_fault = nullptr) noexcept;

/**
 * Executes 32-bit or 64-bit Valhall ATOM / ACMPXCHG (BUG-007) across active, non-helper lanes.
 * Requires both READ and WRITE LPAE permissions on target pages.
 *
 * - `is_64bit`: false = 32-bit atomic, true = 64-bit atomic.
 * - `return_old`: if true, writes previous memory value to `dst_reg` (or `dst_reg:dst_reg+1`).
 * - `cmp_vals`: per-lane expected value (used only when `op == NterpAtomOp::CMPXCHG`).
 * - `op_vals`: per-lane operand / desired swap value.
 */
NterpFault nterp_exec_atomic(NterpWarpState& warp,
                             const NterpMemOps& ops,
                             uint32_t as_nr,
                             NterpAtomOp op,
                             bool is_64bit,
                             bool return_old,
                             uint8_t dst_reg,
                             const uint64_t* addr_vas,
                             const uint64_t* op_vals,
                             const uint64_t* cmp_vals = nullptr,
                             NterpMemFaultInfo* out_fault = nullptr) noexcept;

/**
 * Binds Workgroup Local Storage (WLS) and per-lane Thread Local Storage (TLS)
 * base pointers into `warp.specials` (FAU Page 1).
 */
void nterp_bind_wls_tls(NterpWarpState& warp,
                        uint64_t wls_base_va,
                        uint64_t tls_base_va) noexcept;

/** Computes the per-lane TLS address `tls_base_va + lane * tls_stride_bytes + offset`. */
inline uint64_t nterp_tls_lane_va(const NterpWarpState& warp,
                                  uint8_t lane,
                                  uint32_t tls_stride_bytes,
                                  uint32_t offset = 0) noexcept {
    return warp.specials.thread_local_pointer +
           static_cast<uint64_t>(lane) * tls_stride_bytes + offset;
}

/**
 * Decodes a Mali Valhall (v10+) Local Storage (TSD) descriptor (8 x u32).
 *
 * Word 0 [4:0]   : TLS Size (0 => disabled, N > 0 => 16 << N bytes per thread).
 * Word 2..3 [47:0]: TLS Base Pointer; shifted left by 8 when TLS Address Mode
 *                   (Word 3 [31:28]) is Packed (1), raw when Flat (0), and 0
 *                   when Out of bounds (8).
 * Word 4..5      : 64-bit WLS Base Pointer.
 */
inline void nterp_decode_tsd_local_storage(const uint32_t tsd[8],
                                           uint64_t* out_tls_base,
                                           uint32_t* out_tls_stride,
                                           uint64_t* out_wls_base) noexcept {
    const uint32_t tls_size = tsd[0] & 0x1Fu;
    const uint32_t tls_mode = (tsd[3] >> 28) & 0xFu;
    const uint64_t raw_tls = (static_cast<uint64_t>(tsd[3] & 0xFFFFu) << 32) | tsd[2];
    uint64_t tls_va = 0;
    if (tls_mode == 1u) {
        tls_va = raw_tls << 8;
    } else if (tls_mode == 0u) {
        tls_va = raw_tls;
    }
    const uint32_t tls_stride = (tls_size > 0u && tls_size < 27u) ? (16u << tls_size) : 0u;
    if (out_tls_base) *out_tls_base = tls_va;
    if (out_tls_stride) *out_tls_stride = tls_stride;
    if (out_wls_base) *out_wls_base = (static_cast<uint64_t>(tsd[5]) << 32) | tsd[4];
}

} // namespace nterp

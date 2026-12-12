#include "nterp/nterp_mem.h"
#include "nterp/nterp_control_flow.h"
#include <algorithm>
#include <cstring>

namespace nterp {

namespace {

inline constexpr uint64_t kPageSize = 4096ull;
inline constexpr uint64_t kPageMask = kPageSize - 1ull;

NterpFault record_fault(NterpMemFaultInfo* out,
                        NterpFault fault,
                        uint32_t as_nr,
                        uint8_t level,
                        NterpMemPerm access,
                        uint64_t va) noexcept {
    if (out) {
        out->fault = fault;
        out->as_nr = as_nr;
        out->as_faultstatus = nterp_encode_as_faultstatus(fault, level, access);
        out->fault_va = va;
    }
    return fault;
}

uint32_t sign_extend_u32(uint32_t val, uint32_t bits) noexcept {
    const uint32_t shift = 32u - bits;
    return static_cast<uint32_t>(static_cast<int32_t>(val << shift) >> shift);
}

void store_loaded_bytes(NterpWarpState& warp,
                        uint8_t lane,
                        uint8_t dst_reg,
                        NterpMemWidth width,
                        bool sext,
                        int8_t sub_lane,
                        const uint8_t* buf) noexcept {
    const uint32_t n = static_cast<uint32_t>(width);
    if (n <= 4u) {
        uint32_t v = 0;
        std::memcpy(&v, buf, n);
        if (sub_lane >= 0) {
            if (width == NterpMemWidth::I8 && sub_lane < 4) {
                uint32_t sh = static_cast<uint32_t>(sub_lane) * 8u;
                warp.gpr[lane][dst_reg] =
                    (warp.gpr[lane][dst_reg] & ~(0xFFu << sh)) | ((v & 0xFFu) << sh);
                return;
            }
            if (width == NterpMemWidth::I16 && sub_lane < 2) {
                uint32_t sh = static_cast<uint32_t>(sub_lane) * 16u;
                warp.gpr[lane][dst_reg] =
                    (warp.gpr[lane][dst_reg] & ~(0xFFFFu << sh)) | ((v & 0xFFFFu) << sh);
                return;
            }
        }
        if (sext && n < 4u) {
            v = sign_extend_u32(v, n * 8u);
        }
        warp.gpr[lane][dst_reg] = v;
        return;
    }

    const uint32_t num_regs = (n + 3u) / 4u;
    for (uint32_t r = 0; r < num_regs && (dst_reg + r) < kNterpNumGprs; ++r) {
        uint32_t word = 0;
        uint32_t rem = n - r * 4u;
        uint32_t copy_n = std::min(rem, 4u);
        std::memcpy(&word, buf + r * 4u, copy_n);
        warp.gpr[lane][dst_reg + r] = word;
    }
}

void extract_store_bytes(const NterpWarpState& warp,
                         uint8_t lane,
                         uint8_t src_reg,
                         NterpMemWidth width,
                         int8_t sub_lane,
                         uint8_t* buf) noexcept {
    const uint32_t n = static_cast<uint32_t>(width);
    std::memset(buf, 0, 16);
    if (n <= 4u) {
        uint32_t v = warp.gpr[lane][src_reg];
        if (sub_lane >= 0) {
            if (width == NterpMemWidth::I8 && sub_lane < 4) {
                v = (v >> (static_cast<uint32_t>(sub_lane) * 8u)) & 0xFFu;
            } else if (width == NterpMemWidth::I16 && sub_lane < 2) {
                v = (v >> (static_cast<uint32_t>(sub_lane) * 16u)) & 0xFFFFu;
            }
        }
        std::memcpy(buf, &v, n);
        return;
    }

    const uint32_t num_regs = (n + 3u) / 4u;
    for (uint32_t r = 0; r < num_regs && (src_reg + r) < kNterpNumGprs; ++r) {
        uint32_t word = warp.gpr[lane][src_reg + r];
        uint32_t rem = n - r * 4u;
        uint32_t copy_n = std::min(rem, 4u);
        std::memcpy(buf + r * 4u, &word, copy_n);
    }
}

} // namespace

uint32_t nterp_encode_as_faultstatus(NterpFault fault,
                                     uint8_t lpae_level,
                                     NterpMemPerm access) noexcept {
    uint32_t exc = 0;
    if (fault == NTERP_FAULT_MMU_TRANSLATION) {
        exc = 0xC0u | (static_cast<uint32_t>(lpae_level) & 3u);
    } else if (fault == NTERP_FAULT_MMU_PERMISSION) {
        exc = 0xC8u | (static_cast<uint32_t>(lpae_level) & 3u);
    }
    uint32_t acc = 1u;
    if (access == NTERP_PERM_WRITE) acc = 2u;
    else if (access == NTERP_PERM_EXEC) acc = 3u;
    return exc | (acc << 8);
}

NterpFault nterp_mem_read(const NterpMemOps& ops,
                          uint32_t as_nr,
                          uint64_t gpu_va,
                          void* dst,
                          size_t len,
                          NterpMemFaultInfo* out_fault) noexcept {
    if (out_fault) *out_fault = {};
    if (len == 0) return NTERP_FAULT_NONE;
    if (!ops.lookup_page || !dst) {
        return record_fault(out_fault, NTERP_FAULT_MMU_TRANSLATION, as_nr, 0,
                            NTERP_PERM_READ, gpu_va);
    }

    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const uint64_t cur_va = gpu_va + done;
        const uint64_t vpn = cur_va >> 12;
        const size_t page_off = static_cast<size_t>(cur_va & kPageMask);
        const size_t chunk = std::min(len - done, static_cast<size_t>(kPageSize) - page_off);

        NterpPageInfo pg{};
        if (!ops.lookup_page(ops.ctx, as_nr, vpn, &pg) || !pg.valid || !pg.host_ptr) {
            return record_fault(out_fault, NTERP_FAULT_MMU_TRANSLATION, as_nr,
                                pg.fault_level, NTERP_PERM_READ, cur_va);
        }
        if ((pg.perm_flags & NTERP_PERM_READ) == 0) {
            return record_fault(out_fault, NTERP_FAULT_MMU_PERMISSION, as_nr,
                                pg.fault_level, NTERP_PERM_READ, cur_va);
        }
        std::memcpy(out + done, static_cast<const uint8_t*>(pg.host_ptr) + page_off, chunk);
        done += chunk;
    }
    return NTERP_FAULT_NONE;
}

NterpFault nterp_mem_write(const NterpMemOps& ops,
                           uint32_t as_nr,
                           uint64_t gpu_va,
                           const void* src,
                           size_t len,
                           NterpMemFaultInfo* out_fault) noexcept {
    if (out_fault) *out_fault = {};
    if (len == 0) return NTERP_FAULT_NONE;
    if (!ops.lookup_page || !src) {
        return record_fault(out_fault, NTERP_FAULT_MMU_TRANSLATION, as_nr, 0,
                            NTERP_PERM_WRITE, gpu_va);
    }

    const auto* in = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        const uint64_t cur_va = gpu_va + done;
        const uint64_t vpn = cur_va >> 12;
        const size_t page_off = static_cast<size_t>(cur_va & kPageMask);
        const size_t chunk = std::min(len - done, static_cast<size_t>(kPageSize) - page_off);

        NterpPageInfo pg{};
        if (!ops.lookup_page(ops.ctx, as_nr, vpn, &pg) || !pg.valid || !pg.host_ptr) {
            return record_fault(out_fault, NTERP_FAULT_MMU_TRANSLATION, as_nr,
                                pg.fault_level, NTERP_PERM_WRITE, cur_va);
        }
        if ((pg.perm_flags & NTERP_PERM_WRITE) == 0) {
            return record_fault(out_fault, NTERP_FAULT_MMU_PERMISSION, as_nr,
                                pg.fault_level, NTERP_PERM_WRITE, cur_va);
        }
        std::memcpy(static_cast<uint8_t*>(pg.host_ptr) + page_off, in + done, chunk);
        done += chunk;
    }
    return NTERP_FAULT_NONE;
}

NterpFault nterp_exec_load(NterpWarpState& warp,
                           const NterpMemOps& ops,
                           uint32_t as_nr,
                           uint8_t dst_reg,
                           NterpMemWidth width,
                           bool sext,
                           int8_t sub_lane,
                           const uint64_t* base_vas,
                           int32_t byte_offset,
                           NterpMemFaultInfo* out_fault) noexcept {
    if (dst_reg >= kNterpNumGprs) return NTERP_FAULT_DATA_INVALID;
    const size_t nbytes = static_cast<size_t>(width);
    uint8_t buf[16] = {};

    for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
        if (!(warp.active_mask & (1u << lane))) continue;
        const uint64_t addr = static_cast<uint64_t>(
            static_cast<int64_t>(base_vas[lane]) + static_cast<int64_t>(byte_offset));
        NterpFault f = nterp_mem_read(ops, as_nr, addr, buf, nbytes, out_fault);
        if (f != NTERP_FAULT_NONE) return f;
        store_loaded_bytes(warp, lane, dst_reg, width, sext, sub_lane, buf);
    }
    return NTERP_FAULT_NONE;
}

NterpFault nterp_exec_store(const NterpWarpState& warp,
                            const NterpMemOps& ops,
                            uint32_t as_nr,
                            uint8_t src_reg,
                            NterpMemWidth width,
                            int8_t sub_lane,
                            const uint64_t* base_vas,
                            int32_t byte_offset,
                            NterpMemFaultInfo* out_fault) noexcept {
    if (src_reg >= kNterpNumGprs) return NTERP_FAULT_DATA_INVALID;
    const uint32_t live = nterp_non_helper_mask(warp);
    const size_t nbytes = static_cast<size_t>(width);
    uint8_t buf[16] = {};

    for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
        if (!(live & (1u << lane))) continue;
        const uint64_t addr = static_cast<uint64_t>(
            static_cast<int64_t>(base_vas[lane]) + static_cast<int64_t>(byte_offset));
        extract_store_bytes(warp, lane, src_reg, width, sub_lane, buf);
        NterpFault f = nterp_mem_write(ops, as_nr, addr, buf, nbytes, out_fault);
        if (f != NTERP_FAULT_NONE) return f;
    }
    return NTERP_FAULT_NONE;
}

NterpFault nterp_exec_ld_checked(NterpWarpState& warp,
                                 const NterpMemOps& ops,
                                 uint32_t as_nr,
                                 uint8_t dst_reg,
                                 NterpMemWidth width,
                                 bool sext,
                                 uint64_t buf_base_va,
                                 uint64_t buf_size_bytes,
                                 const int64_t* lane_offsets,
                                 NterpMemFaultInfo* out_fault) noexcept {
    if (dst_reg >= kNterpNumGprs) return NTERP_FAULT_DATA_INVALID;
    const size_t nbytes = static_cast<size_t>(width);
    uint8_t buf[16] = {};

    for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
        if (!(warp.active_mask & (1u << lane))) continue;
        const int64_t off = lane_offsets[lane];
        const bool in_bounds = (off >= 0) &&
                               (static_cast<uint64_t>(off) <= buf_size_bytes) &&
                               (buf_size_bytes - static_cast<uint64_t>(off) >= nbytes);
        if (!in_bounds) {
            std::memset(buf, 0, sizeof(buf));
            store_loaded_bytes(warp, lane, dst_reg, width, false, -1, buf);
            continue;
        }
        const uint64_t addr = buf_base_va + static_cast<uint64_t>(off);
        NterpFault f = nterp_mem_read(ops, as_nr, addr, buf, nbytes, out_fault);
        if (f != NTERP_FAULT_NONE) return f;
        store_loaded_bytes(warp, lane, dst_reg, width, sext, -1, buf);
    }
    return NTERP_FAULT_NONE;
}

NterpFault nterp_exec_st_checked(const NterpWarpState& warp,
                                 const NterpMemOps& ops,
                                 uint32_t as_nr,
                                 uint8_t src_reg,
                                 NterpMemWidth width,
                                 uint64_t buf_base_va,
                                 uint64_t buf_size_bytes,
                                 const int64_t* lane_offsets,
                                 NterpMemFaultInfo* out_fault) noexcept {
    if (src_reg >= kNterpNumGprs) return NTERP_FAULT_DATA_INVALID;
    const uint32_t live = nterp_non_helper_mask(warp);
    const size_t nbytes = static_cast<size_t>(width);
    uint8_t buf[16] = {};

    for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
        if (!(live & (1u << lane))) continue;
        const int64_t off = lane_offsets[lane];
        const bool in_bounds = (off >= 0) &&
                               (static_cast<uint64_t>(off) <= buf_size_bytes) &&
                               (buf_size_bytes - static_cast<uint64_t>(off) >= nbytes);
        if (!in_bounds) continue;
        const uint64_t addr = buf_base_va + static_cast<uint64_t>(off);
        extract_store_bytes(warp, lane, src_reg, width, -1, buf);
        NterpFault f = nterp_mem_write(ops, as_nr, addr, buf, nbytes, out_fault);
        if (f != NTERP_FAULT_NONE) return f;
    }
    return NTERP_FAULT_NONE;
}

NterpFault nterp_exec_atomic(NterpWarpState& warp,
                             const NterpMemOps& ops,
                             uint32_t as_nr,
                             NterpAtomOp op,
                             bool is_64bit,
                             bool return_old,
                             uint8_t dst_reg,
                             const uint64_t* addr_vas,
                             const uint64_t* op_vals,
                             const uint64_t* cmp_vals,
                             NterpMemFaultInfo* out_fault) noexcept {
    const uint32_t live = nterp_non_helper_mask(warp);
    const size_t nbytes = is_64bit ? 8u : 4u;

    for (uint8_t lane = 0; lane < warp.num_lanes; ++lane) {
        if (!(live & (1u << lane))) continue;
        const uint64_t addr = addr_vas[lane];

        uint64_t old_val = 0;
        NterpFault f = nterp_mem_read(ops, as_nr, addr, &old_val, nbytes, out_fault);
        if (f != NTERP_FAULT_NONE) return f;

        uint64_t new_val = old_val;
        const uint64_t arg = op_vals[lane];
        if (!is_64bit) {
            const uint32_t o32 = static_cast<uint32_t>(old_val);
            const uint32_t a32 = static_cast<uint32_t>(arg);
            uint32_t r32 = o32;
            switch (op) {
                case NterpAtomOp::ADD:   r32 = o32 + a32; break;
                case NterpAtomOp::MIN_S: r32 = static_cast<uint32_t>(std::min(static_cast<int32_t>(o32), static_cast<int32_t>(a32))); break;
                case NterpAtomOp::MAX_S: r32 = static_cast<uint32_t>(std::max(static_cast<int32_t>(o32), static_cast<int32_t>(a32))); break;
                case NterpAtomOp::MIN_U: r32 = std::min(o32, a32); break;
                case NterpAtomOp::MAX_U: r32 = std::max(o32, a32); break;
                case NterpAtomOp::AND:   r32 = o32 & a32; break;
                case NterpAtomOp::OR:    r32 = o32 | a32; break;
                case NterpAtomOp::XOR:   r32 = o32 ^ a32; break;
                case NterpAtomOp::XCHG:  r32 = a32; break;
                case NterpAtomOp::CMPXCHG: {
                    const uint32_t c32 = cmp_vals ? static_cast<uint32_t>(cmp_vals[lane]) : 0u;
                    r32 = (o32 == c32) ? a32 : o32;
                    break;
                }
            }
            new_val = r32;
        } else {
            switch (op) {
                case NterpAtomOp::ADD:   new_val = old_val + arg; break;
                case NterpAtomOp::MIN_S: new_val = static_cast<uint64_t>(std::min(static_cast<int64_t>(old_val), static_cast<int64_t>(arg))); break;
                case NterpAtomOp::MAX_S: new_val = static_cast<uint64_t>(std::max(static_cast<int64_t>(old_val), static_cast<int64_t>(arg))); break;
                case NterpAtomOp::MIN_U: new_val = std::min(old_val, arg); break;
                case NterpAtomOp::MAX_U: new_val = std::max(old_val, arg); break;
                case NterpAtomOp::AND:   new_val = old_val & arg; break;
                case NterpAtomOp::OR:    new_val = old_val | arg; break;
                case NterpAtomOp::XOR:   new_val = old_val ^ arg; break;
                case NterpAtomOp::XCHG:  new_val = arg; break;
                case NterpAtomOp::CMPXCHG: {
                    const uint64_t c64 = cmp_vals ? cmp_vals[lane] : 0ull;
                    new_val = (old_val == c64) ? arg : old_val;
                    break;
                }
            }
        }

        f = nterp_mem_write(ops, as_nr, addr, &new_val, nbytes, out_fault);
        if (f != NTERP_FAULT_NONE) return f;

        if (return_old && dst_reg < kNterpNumGprs) {
            if (!is_64bit) {
                warp.gpr[lane][dst_reg] = static_cast<uint32_t>(old_val);
            } else {
                nterp_stage_c_write64(warp, lane, dst_reg, old_val);
            }
        }
    }
    return NTERP_FAULT_NONE;
}

void nterp_bind_wls_tls(NterpWarpState& warp,
                        uint64_t wls_base_va,
                        uint64_t tls_base_va) noexcept {
    warp.specials.workgroup_local_pointer = wls_base_va;
    warp.specials.thread_local_pointer = tls_base_va;
}

} // namespace nterp

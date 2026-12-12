#include "nterp/nterp_vulkend_adapter.h"
#include "nterp/nterp_alu.h"
#include "nterp/nterp_control_flow.h"
#include "nterp/nterp_mem.h"
#include "nterp/nterp_scoreboard.h"
#include "nterp/nterp_softfloat.h"
#include "nterp/nterp_warp.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace nterp {

namespace {

static bool str_eq(const char *a, const char *b) noexcept {
    return a && b && std::strcmp(a, b) == 0;
}

static bool str_contains(const char *hay, const char *needle) noexcept {
    return hay && needle && std::strstr(hay, needle) != nullptr;
}

static uint64_t read_u64_le(const uint8_t *p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static uint32_t apply_int_swz32(uint32_t v, uint8_t swz, bool is_signed) noexcept {
    switch (swz) {
        case 0: return v;
        case 2: {
            uint16_t h = static_cast<uint16_t>(v & 0xFFFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h)))
                             : static_cast<uint32_t>(h);
        }
        case 3: {
            uint16_t h = static_cast<uint16_t>((v >> 16) & 0xFFFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h)))
                             : static_cast<uint32_t>(h);
        }
        case 4: {
            uint8_t b = static_cast<uint8_t>(v & 0xFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b)))
                             : static_cast<uint32_t>(b);
        }
        case 5: {
            uint8_t b = static_cast<uint8_t>((v >> 8) & 0xFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b)))
                             : static_cast<uint32_t>(b);
        }
        case 6: {
            uint8_t b = static_cast<uint8_t>((v >> 16) & 0xFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b)))
                             : static_cast<uint32_t>(b);
        }
        case 7: {
            uint8_t b = static_cast<uint8_t>((v >> 24) & 0xFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b)))
                             : static_cast<uint32_t>(b);
        }
        default: return v;
    }
}

static uint64_t read_src64_widened(const NterpWarpState &warp, uint8_t lane,
                                   uint8_t src_enc, uint8_t fau_page,
                                   uint8_t swz, bool is_signed) noexcept {
    if (swz == 8u) {
        uint32_t v = static_cast<uint32_t>(nterp_read_src64(warp, lane, src_enc, fau_page) & 0xFFFFFFFFULL);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    if (swz == 9u) {
        uint32_t v = static_cast<uint32_t>(nterp_read_src64(warp, lane, src_enc, fau_page) >> 32);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    if (swz >= 2u && swz <= 7u) {
        uint32_t v = apply_int_swz32(nterp_read_src32(warp, lane, src_enc, fau_page), swz, is_signed);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    return nterp_read_src64(warp, lane, src_enc, fau_page);
}

static bool eval_icmp(uint32_t a, uint32_t b, uint8_t cmpf, bool is_signed) noexcept {
    int32_t sa = static_cast<int32_t>(a);
    int32_t sb = static_cast<int32_t>(b);
    switch (cmpf & 7u) {
        case 0: return a == b;
        case 1: return is_signed ? (sa > sb) : (a > b);
        case 2: return is_signed ? (sa >= sb) : (a >= b);
        case 3: return a != b;
        case 4: return is_signed ? (sa < sb) : (a < b);
        case 5: return is_signed ? (sa <= sb) : (a <= b);
        case 6: return a != b;
        case 7: return true;
        default: return false;
    }
}

static size_t mem_width_bytes(const char *variant) noexcept {
    if (!variant || !variant[0]) return 4u;
    if (str_contains(variant, "i128") || str_contains(variant, "128")) return 16u;
    if (str_contains(variant, "i96") || str_contains(variant, "96")) return 12u;
    if (str_contains(variant, "i64") || str_contains(variant, "64")) return 8u;
    if (str_contains(variant, "i48") || str_contains(variant, "48")) return 6u;
    if (str_contains(variant, "i32") || str_contains(variant, "32")) return 4u;
    if (str_contains(variant, "i24") || str_contains(variant, "24")) return 3u;
    if (str_contains(variant, "i16") || str_contains(variant, "16")) return 2u;
    if (str_contains(variant, "i8") || str_contains(variant, "8")) return 1u;
    return 4u;
}

struct SrtCache {
    static constexpr size_t kCap = 16u;
    uint32_t keys[kCap];
    uint64_t vals[kCap];
    uint8_t  valid[kCap];
    SrtCache() noexcept { std::memset(valid, 0, sizeof(valid)); }
};

static uint64_t resolve_srt_buffer_va(const vulkend_dispatch_ctx_t *dispatch,
                                      SrtCache *cache,
                                      uint32_t table_idx, uint32_t entry_idx) noexcept {
    uint32_t key = (table_idx << 16) | (entry_idx & 0xFFFFu);
    size_t slot = (table_idx * 7u + entry_idx) & (SrtCache::kCap - 1u);
    if (cache && cache->valid[slot] && cache->keys[slot] == key) {
        return cache->vals[slot];
    }
    uint64_t res = 0;
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0) {
        if (dispatch && entry_idx < dispatch->ssbo_count) {
            res = dispatch->ssbo_vas[entry_idx];
        }
    } else {
        /* Mali CSF v10+ Resource Table Descriptor: 16 bytes (Address in bits [55:0]),
         * Buffer Descriptor: 32 bytes (Type/flags in word 0, Size in word 1, Address in words 2..3). */
        uint64_t rtd = 0;
        uint64_t rtd_va = (dispatch->srt_va & ~0x3FULL) + static_cast<uint64_t>(table_idx) * 16ULL;
        vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va, &rtd, 8u, VULKEND_ACCESS_READ);
        if (!st.ok || rtd == 0) {
            if (entry_idx < dispatch->ssbo_count) res = dispatch->ssbo_vas[entry_idx];
        } else {
            uint64_t table_va = rtd & 0x0000FFFFFFFFFFFFULL;
            uint32_t desc[4] = {};
            uint64_t entry_va = table_va + static_cast<uint64_t>(entry_idx) * 32ULL;
            st = vulkend_mem_read(dispatch->mem, dispatch->as_nr, entry_va, desc, 16u, VULKEND_ACCESS_READ);
            if (st.ok) {
                res = (static_cast<uint64_t>(desc[3]) << 32) | static_cast<uint64_t>(desc[2]);
            }
        }
    }
    if (cache) {
        cache->keys[slot] = key;
        cache->vals[slot] = res;
        cache->valid[slot] = 1u;
    }
    return res;
}

static bool exec_warp_insn(NterpWarpState &warp,
                           NterpReconvStack &reconv,
                           NterpScoreboard &sb,
                           const NterpInsn &insn,
                           const vulkend_dispatch_ctx_t *dispatch,
                           SrtCache *srt_cache,
                           uint64_t code_bytes,
                           NterpFault *out_fault) noexcept {
    const NterpOpMeta &meta = kNterpOpMeta[insn.opcode];
    const uint8_t nlanes = warp.num_lanes;
    const uint32_t active = warp.active_mask;
    const uint32_t non_helper = nterp_non_helper_mask(warp);

    if (insn.sem_class == NTERP_SEM_NOP) {
        warp.pc += 8u;
        return true;
    }

    if (insn.sem_class == NTERP_SEM_SYNC) {
        sb.wait(warp, 0xFFu);
        warp.pc += 8u;
        return true;
    }

    if (insn.sem_class == NTERP_SEM_CONTROL_FLOW) {
        if (str_contains(meta.name, "BRANCH")) {
            uint32_t cond_vals[kNterpMaxLanes] = {};
            for (uint8_t l = 0; l < nlanes; ++l) {
                if (((active >> l) & 1u) == 0) continue;
                cond_vals[l] = nterp_read_src32(warp, l, insn.src[0], insn.fau_page);
            }
            int32_t raw_off = static_cast<int32_t>(insn.imm32 & 0x07FFFFFFu);
            if (raw_off & 0x04000000) raw_off |= ~0x07FFFFFF;
            bool is_negated = ((insn.raw >> 36) & 1u) != 0;
            NterpBranchMode bmode = NterpBranchMode::BRANCHNZ;
            if (str_contains(meta.name, "BRANCHZ")) {
                bmode = NterpBranchMode::BRANCHZ;
            } else if (str_contains(meta.name, "BRANCHNZ")) {
                bmode = NterpBranchMode::BRANCHNZ;
            } else {
                bmode = is_negated ? NterpBranchMode::BRANCHZ : NterpBranchMode::BRANCHNZ;
            }
            int32_t rel_from_pc = str_eq(meta.name, "BRANCH") ? (raw_off + 1) : raw_off;
            uint64_t target_pc = static_cast<uint64_t>(static_cast<int64_t>(warp.pc) + static_cast<int64_t>(rel_from_pc) * 8LL);
            NterpFault f = NTERP_FAULT_NONE;
            NterpCfStatus cf = nterp_exec_branch(warp, reconv, bmode, rel_from_pc,
                                                 target_pc > warp.pc ? target_pc : warp.pc + 8u,
                                                 cond_vals, &f);
            if (cf == NterpCfStatus::FAULT && f != NTERP_FAULT_NONE) {
                if (out_fault) *out_fault = f;
                return false;
            }
            return true;
        }
        warp.pc += 8u;
        return true;
    }

    if (str_eq(meta.name, "LEA_PKA") || str_eq(meta.name, "LEA_BUF_IMM")) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint32_t byte_off = (insn.num_srcs >= 1u)
                                    ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page)
                                    : 0u;
            uint32_t tbl = 0, idx = 0;
            if (str_eq(meta.name, "LEA_PKA") && insn.num_srcs >= 2u) {
                uint32_t pkt = nterp_read_src32(warp, l, insn.src[1], insn.fau_page);
                tbl = (pkt >> 24) & 0x3Fu;
                idx = pkt & 0xFFFFFFu;
            } else {
                tbl = static_cast<uint32_t>((insn.raw >> 24) & 0x3Fu);
                idx = static_cast<uint32_t>((insn.raw >> 16) & 0xFFu);
            }
            uint64_t base_va = resolve_srt_buffer_va(dispatch, srt_cache, tbl, idx);
            uint64_t ea = base_va + static_cast<uint64_t>(byte_off);
            if (dst_reg + 1u < 64u) {
                nterp_stage_c_write64(warp, l, dst_reg, ea);
            }
        }
        warp.pc += 8u;
        return true;
    }

    if (str_eq(meta.name, "LD_PKA") || str_eq(meta.name, "ST_PKA")) {
        const bool is_st = str_eq(meta.name, "ST_PKA");
        const size_t xfer_bytes = mem_width_bytes(meta.variant);
        const bool sign_ext = ((insn.raw >> 39) & 1u) != 0;
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        for (uint8_t l = 0; l < nlanes; ++l) {
            uint32_t mask = is_st ? non_helper : active;
            if (((mask >> l) & 1u) == 0) continue;
            uint32_t byte_off = (insn.num_srcs >= 1u)
                                    ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page)
                                    : 0u;
            uint32_t pkt = (insn.num_srcs >= 2u)
                               ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page)
                               : 0u;
            uint32_t tbl = (pkt >> 24) & 0x3Fu;
            uint32_t idx = pkt & 0xFFFFFFu;
            uint64_t base_va = resolve_srt_buffer_va(dispatch, srt_cache, tbl, idx);
            uint64_t lane_va = base_va + static_cast<uint64_t>(byte_off);
            if (is_st) {
                uint8_t buf[16] = {};
                uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                for (uint32_t r = 0; r < nregs && r < 4u; ++r) {
                    uint32_t w = (sr_reg + r < 64u) ? warp.gpr[l][sr_reg + r] : 0u;
                    std::memcpy(buf + r * 4u, &w, 4u);
                }
                vulkend_mem_status_t st = vulkend_mem_write(dispatch->mem, dispatch->as_nr,
                                                            lane_va, buf, xfer_bytes);
                if (!st.ok) {
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return false;
                }
            } else {
                uint8_t buf[16] = {};
                vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                           lane_va, buf, xfer_bytes, VULKEND_ACCESS_READ);
                if (!st.ok) {
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return false;
                }
                if (sr_reg < 64u) {
                    if (xfer_bytes <= 4u) {
                        uint32_t v = 0;
                        std::memcpy(&v, buf, xfer_bytes);
                        if (sign_ext && xfer_bytes == 1u) v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(v & 0xFFu)));
                        else if (sign_ext && xfer_bytes == 2u) v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu)));
                        nterp_stage_c_write32(warp, l, sr_reg, v,
                                              static_cast<NterpDestKind>(insn.dest_kind), insn.dest_width);
                    } else {
                        uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                        for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                            uint32_t w = 0;
                            std::memcpy(&w, buf + r * 4u, 4u);
                            warp.gpr[l][sr_reg + r] = w;
                        }
                    }
                }
            }
        }
        warp.pc += 8u;
        return true;
    }

    if (insn.sem_class == NTERP_SEM_MEMORY) {
        const bool is_store = str_contains(meta.name, "STORE") || str_contains(meta.name, "ST_");
        const bool is_atom = str_contains(meta.name, "ATOM") || str_contains(meta.name, "ACMPXCHG");
        const size_t xfer_bytes = mem_width_bytes(meta.variant);
        const bool sign_ext = ((insn.raw >> 39) & 1u) != 0;
        int32_t byte_off = static_cast<int32_t>(static_cast<int16_t>(insn.imm32 & 0xFFFFu));
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);

        for (uint8_t l = 0; l < nlanes; ++l) {
            uint32_t mask = (is_store || is_atom) ? non_helper : active;
            if (((mask >> l) & 1u) == 0) continue;

            uint64_t base_va = 0;
            bool synthetic_stride = false;
            if (insn.num_srcs > 0 && insn.src[0] < 0xC0u) {
                base_va = nterp_read_src64(warp, l, insn.src[0], insn.fau_page);
                if (dispatch->ssbo_count > 0 && base_va == dispatch->ssbo_vas[0] &&
                    (insn.src[0] & 0x3Fu) == 0u && code_bytes <= 24u) {
                    synthetic_stride = true;
                }
            } else if (dispatch->ssbo_count > 0) {
                base_va = dispatch->ssbo_vas[0];
                synthetic_stride = true;
            }
            uint64_t lane_va = static_cast<uint64_t>(
                static_cast<int64_t>(base_va) +
                (synthetic_stride ? static_cast<int64_t>(warp.gpr[l][60]) * static_cast<int64_t>(xfer_bytes) : 0LL) +
                static_cast<int64_t>(byte_off));

            if (is_atom) {
                uint64_t old_val = 0;
                size_t aw = (xfer_bytes >= 8u) ? 8u : 4u;
                vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                           lane_va, &old_val, aw, VULKEND_ACCESS_READ);
                if (!st.ok) {
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return false;
                }
                uint64_t arg = (aw == 8u && sr_reg + 1u < 64u)
                                   ? (static_cast<uint64_t>(warp.gpr[l][sr_reg]) |
                                      (static_cast<uint64_t>(warp.gpr[l][sr_reg + 1u]) << 32))
                                   : static_cast<uint64_t>(warp.gpr[l][sr_reg]);
                uint64_t new_val = old_val;
                if (str_contains(meta.name, "ADD") || str_contains(meta.variant, "add")) new_val = old_val + arg;
                else if (str_contains(meta.name, "AND") || str_contains(meta.variant, "and")) new_val = old_val & arg;
                else if (str_contains(meta.name, "OR") || str_contains(meta.variant, "or")) new_val = old_val | arg;
                else if (str_contains(meta.name, "XOR") || str_contains(meta.variant, "xor")) new_val = old_val ^ arg;
                else if (str_contains(meta.name, "XCHG") || str_contains(meta.variant, "xchg")) new_val = arg;
                else new_val = old_val + arg;
                st = vulkend_mem_write(dispatch->mem, dispatch->as_nr, lane_va, &new_val, aw);
                if (!st.ok) {
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return false;
                }
                if (sr_reg < 64u) {
                    if (aw == 8u && sr_reg + 1u < 64u) nterp_stage_c_write64(warp, l, sr_reg, old_val);
                    else warp.gpr[l][sr_reg] = static_cast<uint32_t>(old_val);
                }
            } else if (is_store) {
                uint8_t buf[16] = {};
                uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                for (uint32_t r = 0; r < nregs && r < 4u; ++r) {
                    uint32_t w = (sr_reg + r < 64u) ? warp.gpr[l][sr_reg + r] : 0u;
                    std::memcpy(buf + r * 4u, &w, 4u);
                }
                vulkend_mem_status_t st = vulkend_mem_write(dispatch->mem, dispatch->as_nr,
                                                            lane_va, buf, xfer_bytes);
                if (!st.ok) {
                    if (out_fault) {
                        *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                         ? NTERP_FAULT_MMU_PERMISSION
                                         : NTERP_FAULT_MMU_TRANSLATION;
                    }
                    return false;
                }
            } else {
                uint8_t buf[16] = {};
                vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                           lane_va, buf, xfer_bytes,
                                                           VULKEND_ACCESS_READ);
                if (!st.ok) {
                    if (out_fault) {
                        *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                         ? NTERP_FAULT_MMU_PERMISSION
                                         : NTERP_FAULT_MMU_TRANSLATION;
                    }
                    return false;
                }
                if (sr_reg < 64u) {
                    if (xfer_bytes <= 4u) {
                        uint32_t v = 0;
                        std::memcpy(&v, buf, xfer_bytes);
                        if (sign_ext && xfer_bytes == 1u) {
                            v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(v & 0xFFu)));
                        } else if (sign_ext && xfer_bytes == 2u) {
                            v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu)));
                        }
                        nterp_stage_c_write32(warp, l, sr_reg, v,
                                              static_cast<NterpDestKind>(insn.dest_kind),
                                              insn.dest_width);
                    } else {
                        uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                        for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                            uint32_t w = 0;
                            std::memcpy(&w, buf + r * 4u, 4u);
                            warp.gpr[l][sr_reg + r] = w;
                        }
                    }
                }
            }
        }
        warp.pc += 8u;
        return true;
    }

    const bool is_64_op = str_contains(meta.variant, "64");
    const bool is_signed_op = str_contains(meta.variant, "s32") || str_contains(meta.variant, "s64") ||
                              str_contains(meta.variant, "s16") || str_contains(meta.variant, "s8");

    if (is_64_op && (str_contains(meta.name, "IADD") || str_contains(meta.name, "ISUB"))) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint64_t a = read_src64_widened(warp, l, insn.src[0], insn.fau_page, insn.swz[0], is_signed_op);
            uint64_t b = read_src64_widened(warp, l, insn.src[1], insn.fau_page, insn.swz[1], is_signed_op);
            uint64_t r = str_contains(meta.name, "ISUB") ? (a - b) : (a + b);
            if (dst_reg + 1u < 64u) {
                nterp_stage_c_write64(warp, l, dst_reg, r);
            }
        }
        warp.pc += 8u;
        return true;
    }

    for (uint8_t l = 0; l < nlanes; ++l) {
        if (((active >> l) & 1u) == 0) continue;

        uint32_t raw_s0 = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0u;
        uint32_t imm_val = (kNterpOpMeta[insn.opcode].imm_w > 0) ? insn.imm32 : static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
        uint32_t raw_s1 = (insn.num_srcs >= 2u) ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page) : imm_val;
        uint32_t raw_s2 = (insn.num_srcs >= 3u) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;

        uint32_t s0 = apply_int_swz32(raw_s0, insn.swz[0], is_signed_op);
        uint32_t s1 = apply_int_swz32(raw_s1, insn.swz[1], is_signed_op);
        uint32_t s2 = apply_int_swz32(raw_s2, insn.swz[2], is_signed_op);
        uint32_t res = s0;

        if (str_eq(meta.name, "MOV")) {
            res = (insn.num_srcs >= 1u) ? s0 : insn.imm32;
        } else if (str_contains(meta.name, "ICMP")) {
            bool cond = eval_icmp(s0, s1, insn.cmpf_muxf, is_signed_op);
            if (str_contains(meta.name, "ICMP_AND")) {
                cond = cond && (s2 != 0u);
            } else if (str_contains(meta.name, "ICMP_OR")) {
                cond = cond || (s2 != 0u);
            }
            uint32_t rt = static_cast<uint32_t>((insn.raw >> 29) & 3u);
            if (rt == 2u) res = cond ? 0xFFFFFFFFu : 0u;
            else if (rt == 1u) res = cond ? 0x3F800000u : 0u;
            else res = cond ? 1u : 0u;
        } else if (str_contains(meta.name, "CSEL")) {
            uint32_t s3 = (insn.num_srcs >= 4u) ? nterp_read_src32(warp, l, insn.src[3], insn.fau_page) : s2;
            bool cond = eval_icmp(s0, s1, insn.cmpf_muxf, is_signed_op);
            res = cond ? s2 : s3;
        } else if (str_contains(meta.name, "MKVEC")) {
            res = (s0 & 0xFFFFu) | ((s1 & 0xFFFFu) << 16);
        } else if (insn.sem_class == NTERP_SEM_ALU_SEL || str_contains(meta.name, "MUX")) {
            res = alu_mux_i32(s0, s1, s2, static_cast<NterpMuxf>(insn.cmpf_muxf & 3u));
        } else if (insn.sem_class == NTERP_SEM_ALU_INT) {
            if (str_contains(meta.name, "SUB")) res = s0 - s1;
            else if (str_contains(meta.name, "MUL")) res = s0 * s1;
            else if (str_contains(meta.name, "IABS")) {
                int32_t sv = static_cast<int32_t>(s0);
                res = static_cast<uint32_t>(sv < 0 ? -sv : sv);
            } else if (str_contains(meta.name, "IMIN")) {
                res = is_signed_op ? static_cast<uint32_t>(std::min(static_cast<int32_t>(s0), static_cast<int32_t>(s1)))
                                   : std::min(s0, s1);
            } else if (str_contains(meta.name, "IMAX")) {
                res = is_signed_op ? static_cast<uint32_t>(std::max(static_cast<int32_t>(s0), static_cast<int32_t>(s1)))
                                   : std::max(s0, s1);
            } else res = s0 + s1;
        } else if (insn.sem_class == NTERP_SEM_ALU_BITWISE || insn.sem_class == NTERP_SEM_ALU_SHIFT) {
            bool not2 = ((insn.raw >> 29) & 1u) != 0;
            bool not_res = ((insn.raw >> 30) & 1u) != 0;
            uint32_t c2 = not2 ? ~s2 : s2;
            uint32_t sh = s1 & 0x1Fu;
            if (str_contains(meta.name, "LSHIFT_OR")) res = (s0 << sh) | c2;
            else if (str_contains(meta.name, "LSHIFT_AND")) res = (s0 << sh) & c2;
            else if (str_contains(meta.name, "LSHIFT_XOR")) res = (s0 << sh) ^ c2;
            else if (str_contains(meta.name, "LSHIFT")) res = (s0 << sh) | c2;
            else if (str_contains(meta.name, "ARSHIFT")) res = alu_arshift_i32(s0, s1, true);
            else if (str_contains(meta.name, "RSHIFT_OR")) res = (is_signed_op ? static_cast<uint32_t>(static_cast<int32_t>(s0) >> sh) : (s0 >> sh)) | c2;
            else if (str_contains(meta.name, "RSHIFT_AND")) res = (is_signed_op ? static_cast<uint32_t>(static_cast<int32_t>(s0) >> sh) : (s0 >> sh)) & c2;
            else if (str_contains(meta.name, "RSHIFT_XOR")) res = (is_signed_op ? static_cast<uint32_t>(static_cast<int32_t>(s0) >> sh) : (s0 >> sh)) ^ c2;
            else if (str_contains(meta.name, "RSHIFT")) res = alu_rshift_i32(s0, s1, true);
            else if (str_contains(meta.name, "AND")) res = s0 & c2;
            else if (str_contains(meta.name, "OR")) res = s0 | c2;
            else if (str_contains(meta.name, "XOR")) res = s0 ^ c2;
            else res = ~s0;
            if (not_res) res = ~res;
        } else if (insn.sem_class == NTERP_SEM_ALU_SWAR) {
            bool is_v4 = str_contains(meta.variant, "v4") || str_contains(meta.variant, "i8");
            if (str_contains(meta.name, "SUB")) {
                res = is_v4 ? alu_isub_v4i8(s0, s1) : alu_isub_v2i16(s0, s1);
            } else {
                res = is_v4 ? alu_iadd_v4i8(s0, s1) : alu_iadd_v2i16(s0, s1);
            }
        } else if (insn.sem_class == NTERP_SEM_ALU_FP) {
            bool ftz_in = (insn.flags & 1u) != 0;
            bool ftz_out = (insn.flags & 2u) != 0;
            uint32_t a = ftz_in ? sf32_ftz(s0) : s0;
            uint32_t b = ftz_in ? sf32_ftz(s1) : s1;
            uint32_t c = ftz_in ? sf32_ftz(s2) : s2;
            if (str_contains(meta.name, "FMA")) res = sf32_fma_rscale(a, b, c, 0);
            else if (str_contains(meta.name, "FMUL")) res = sf32_fma_rscale(a, b, 0u, 0);
            else if (str_contains(meta.name, "FMIN")) res = sf32_min(a, b);
            else if (str_contains(meta.name, "FMAX")) res = sf32_max(a, b);
            else res = sf32_fadd_rscale(a, b, 0);
            if (ftz_out) res = sf32_ftz(res);
        } else if (str_contains(meta.name, "S32_TO_F32")) {
            float f = static_cast<float>(static_cast<int32_t>(s0));
            std::memcpy(&res, &f, 4u);
        } else if (str_contains(meta.name, "U32_TO_F32")) {
            float f = static_cast<float>(s0);
            std::memcpy(&res, &f, 4u);
        } else if (str_contains(meta.name, "F32_TO_S32")) {
            float f = 0.0f;
            std::memcpy(&f, &s0, 4u);
            res = static_cast<uint32_t>(static_cast<int32_t>(f));
        } else if (str_contains(meta.name, "F32_TO_U32")) {
            float f = 0.0f;
            std::memcpy(&f, &s0, 4u);
            res = static_cast<uint32_t>(f);
        }

        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        if (dst_reg < 64u) {
            uint8_t dw = (meta.dest_width_w > 0) ? insn.dest_width : 3u;
            if (insn.sem_class != NTERP_SEM_ALU_FP && insn.dest_kind == NTERP_DEST_FULL32) dw = 3u;
            nterp_stage_c_write32(warp, l, dst_reg, res,
                                  static_cast<NterpDestKind>(insn.dest_kind), dw);
        }
    }

    warp.pc += 8u;
    (void)code_bytes;
    return true;
}

static int adapter_execute_direct_cb(void *ctx, const struct vulkend_dispatch_ctx *dispatch) {
    auto *adapter = static_cast<NterpVulkendAdapter *>(ctx);
    if (!adapter) return -1;
    return adapter->execute_dispatch(dispatch);
}

} // namespace

int NterpVulkendAdapter::execute_dispatch(const vulkend_dispatch_ctx_t *dispatch) noexcept {
    last_fault = NTERP_FAULT_NONE;
    last_fault_pc = 0;

    if (!dispatch || !dispatch->code || dispatch->code_bytes < 8u ||
        (dispatch->code_bytes % 8u) != 0u || !dispatch->mem) {
        last_fault = NTERP_FAULT_DATA_INVALID;
        return -1;
    }

    const uint8_t arch = static_cast<uint8_t>(std::clamp<uint32_t>(dispatch->gpu_arch, 9u, 14u));
    const size_t num_insns = dispatch->code_bytes / 8u;
    std::vector<NterpInsn> decoded(num_insns);

    for (size_t i = 0; i < num_insns; ++i) {
        uint64_t raw = read_u64_le(dispatch->code + i * 8u);
        NterpFault f = nterp_decode(raw, arch, &decoded[i]);
        if (f != NTERP_FAULT_NONE) {
            last_fault = f;
            last_fault_pc = i * 8u;
            return -1;
        }
    }

    const uint32_t wgx = std::max<uint32_t>(dispatch->wg_count[0], 1u);
    const uint32_t wgy = std::max<uint32_t>(dispatch->wg_count[1], 1u);
    const uint32_t wgz = std::max<uint32_t>(dispatch->wg_count[2], 1u);
    const uint32_t lsx = std::max<uint32_t>(dispatch->wg_size[0], 1u);
    const uint32_t lsy = std::max<uint32_t>(dispatch->wg_size[1], 1u);
    const uint32_t lsz = std::max<uint32_t>(dispatch->wg_size[2], 1u);
    const uint32_t total_local = lsx * lsy * lsz;
    const uint8_t warp_width = (arch >= 14u) ? 32u : 16u;
    const uint32_t warps_per_wg = (total_local + warp_width - 1u) / warp_width;

    SrtCache srt_cache{};
    NterpWarpState warp{};
    warp.init(arch, warp_width);
    warp.specials.resource_table_pointer = dispatch->srt_va;
    if (dispatch->fau_words && dispatch->fau_word_count > 0) {
        uint32_t copy_n = std::min<uint32_t>(dispatch->fau_word_count, kNterpFauWords);
        std::memcpy(warp.fau_uniforms, dispatch->fau_words, copy_n * sizeof(uint32_t));
    }

    for (uint32_t wz = 0; wz < wgz; ++wz) {
        for (uint32_t wy = 0; wy < wgy; ++wy) {
            for (uint32_t wx = 0; wx < wgx; ++wx) {
                for (uint32_t widx = 0; widx < warps_per_wg; ++widx) {
                    warp.pc = 0;
                    warp.discard_mask = 0;
                    warp.scoreboard_pending = 0;
                    std::memset(warp.gpr, 0, static_cast<size_t>(warp_width) * sizeof(warp.gpr[0]));

                    const uint32_t lane_base = widx * warp_width;
                    uint32_t active_mask = 0;
                    for (uint8_t l = 0; l < warp_width; ++l) {
                        uint32_t lid = lane_base + l;
                        if (lid >= total_local) break;
                        active_mask |= (1u << l);
                        uint32_t lx = lid % lsx;
                        uint32_t ly = (lid / lsx) % lsy;
                        uint32_t lz = lid / (lsx * lsy);

                        uint32_t global_x = wx * lsx + lx;
                        uint32_t global_y = wy * lsy + ly;
                        uint32_t global_z = wz * lsz + lz;

                        warp.gpr[l][56] = lid;
                        warp.gpr[l][57] = wx;
                        warp.gpr[l][58] = wy;
                        warp.gpr[l][59] = ((lz & 0x3FFu) << 20) | ((ly & 0x3FFu) << 10) | (lx & 0x3FFu);
                        warp.gpr[l][60] = global_x;
                        warp.gpr[l][61] = global_y;
                        warp.gpr[l][62] = global_z;
                        warp.gpr[l][63] = wz;

                        if (dispatch->ssbo_count >= 1u) {
                            warp.gpr[l][0] = static_cast<uint32_t>(dispatch->ssbo_vas[0] & 0xFFFFFFFFu);
                            warp.gpr[l][1] = static_cast<uint32_t>(dispatch->ssbo_vas[0] >> 32);
                        }
                        if (dispatch->ssbo_count >= 2u) {
                            warp.gpr[l][2] = static_cast<uint32_t>(dispatch->ssbo_vas[1] & 0xFFFFFFFFu);
                            warp.gpr[l][3] = static_cast<uint32_t>(dispatch->ssbo_vas[1] >> 32);
                        }
                    }
                    warp.active_mask = active_mask;

                    NterpReconvStack reconv{};
                    NterpScoreboard sb{};
                    sb.reset();

                    uint32_t step = 0;
                    constexpr uint32_t kMaxSteps = 65536u;
                    while (step < kMaxSteps) {
                        if (warp.pc >= dispatch->code_bytes || warp.active_mask == 0u) {
                            if (reconv.depth > 0) {
                                nterp_check_reconverge(warp, reconv);
                                if (warp.pc < dispatch->code_bytes && warp.active_mask != 0u) {
                                    continue;
                                }
                            }
                            break;
                        }
                        if ((warp.pc & 7u) != 0u) {
                            last_fault = NTERP_FAULT_INSTR_INVALID_PC;
                            last_fault_pc = warp.pc;
                            return -1;
                        }
                        const NterpInsn &insn = decoded[warp.pc / 8u];
                        NterpFault f = NTERP_FAULT_NONE;
                        if (!exec_warp_insn(warp, reconv, sb, insn, dispatch, &srt_cache,
                                            dispatch->code_bytes, &f)) {
                            last_fault = f;
                            last_fault_pc = warp.pc;
                            return -1;
                        }
                        instructions_executed++;
                        step++;
                        if (insn.flow == 8u || insn.flow == 15u) {
                            if (reconv.depth > 0) {
                                nterp_check_reconverge(warp, reconv);
                                if (warp.pc < dispatch->code_bytes && warp.active_mask != 0u) {
                                    continue;
                                }
                            }
                            break;
                        }
                        nterp_check_reconverge(warp, reconv);
                    }
                    warps_executed++;
                }
            }
        }
    }

    dispatches_executed++;
    return 0;
}

vulkend_shader_provider_ops_t nterp_make_vulkend_provider_ops() noexcept {
    vulkend_shader_provider_ops_t ops{};
    ops.name = "nterp_direct";
    ops.translate_to_spirv = nullptr;
    ops.free_spirv = nullptr;
    ops.execute_direct = adapter_execute_direct_cb;
    return ops;
}

} // namespace nterp

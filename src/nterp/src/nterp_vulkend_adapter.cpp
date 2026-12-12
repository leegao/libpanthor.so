#include "nterp/nterp_vulkend_adapter.h"
#include "nterp/nterp_alu.h"
#include "nterp/nterp_control_flow.h"
#include "nterp/nterp_mem.h"
#include "nterp/nterp_scoreboard.h"
#include "nterp/nterp_softfloat.h"
#include "nterp/nterp_warp.h"
#include "vulkend/vulkend_format_tile.h"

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
        /* Valhall table 62 (0x3E) is a 1-level direct RTD lookup: entry_idx indexes
         * the 16-byte Resource Table Descriptor array directly and returns rtd[entry_idx].Address.
         * Tables 0..59 perform 2-level lookup: rtd[table_idx].Address -> 32-byte Buffer[entry_idx]. */
        uint64_t rtd = 0;
        uint32_t rtd_idx = (table_idx == 62u) ? entry_idx : table_idx;
        uint64_t rtd_va = (dispatch->srt_va & ~0x3FULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
        vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va, &rtd, 8u, VULKEND_ACCESS_READ);
        if (!st.ok || rtd == 0) {
            if (entry_idx < dispatch->ssbo_count) res = dispatch->ssbo_vas[entry_idx];
        } else if (table_idx == 62u) {
            res = rtd & 0x0000FFFFFFFFFFFFULL;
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

static uint32_t clump_format_bpp(uint32_t clump_fmt) noexcept {
    switch (clump_fmt) {
        case 0: return 1u;  /* RAW8 */
        case 1: return 2u;  /* RAW16 */
        case 2: return 4u;  /* RAW32 */
        case 3: return 8u;  /* RAW64 */
        case 4: return 16u; /* RAW128 */
        case 8: return 3u;  /* RAW24 */
        case 9: return 6u;  /* RAW48 */
        case 10: return 12u; /* RAW96 */
        default: return 4u;
    }
}

static uint32_t morton_16x16_idx(uint32_t lx, uint32_t ly) noexcept {
    lx &= 15u;
    ly &= 15u;
    uint32_t yx = ly ^ lx;
    return ((ly & 1u) << 0) | ((yx & 1u) << 1) |
           ((ly & 2u) << 1) | ((yx & 2u) << 2) |
           ((ly & 4u) << 2) | ((yx & 4u) << 3) |
           ((ly & 8u) << 3) | ((yx & 8u) << 4);
}

static uint32_t apply_v2i16_swz(uint32_t v, uint8_t swz) noexcept {
    uint16_t h0 = static_cast<uint16_t>(v & 0xFFFFu);
    uint16_t h1 = static_cast<uint16_t>((v >> 16) & 0xFFFFu);
    switch (swz & 3u) {
        case 0: return v; /* h01 */
        case 1: return (static_cast<uint32_t>(h0) << 16) | h1; /* h10 */
        case 2: return (static_cast<uint32_t>(h0) << 16) | h0; /* h00 */
        case 3: return (static_cast<uint32_t>(h1) << 16) | h1; /* h11 */
        default: return v;
    }
}

static uint32_t clper_inactive_val(uint8_t mode) noexcept {
    switch (mode & 0xFu) {
        case 0: return 0u;
        case 1: return 0xFFFFFFFFu;
        case 2: return 1u;
        case 3: return 0x00010001u;
        case 4: return 0x80000000u;
        case 5: return 0x7FFFFFFFu;
        case 10: return 0x3F800000u;
        case 12: return 0xFF800000u;
        case 13: return 0x7F800000u;
        default: return 0u;
    }
}

static uint8_t f32_to_unorm8(uint32_t bits) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    if (!(f > 0.0f)) return 0u;
    if (f >= 1.0f) return 255u;
    return static_cast<uint8_t>(f * 255.0f + 0.5f);
}

static uint8_t f32_to_snorm8(uint32_t bits) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    if (f <= -1.0f) return static_cast<uint8_t>(static_cast<int8_t>(-127));
    if (f >= 1.0f) return static_cast<uint8_t>(static_cast<int8_t>(127));
    int32_t v = static_cast<int32_t>(f * 127.0f + (f >= 0.0f ? 0.5f : -0.5f));
    return static_cast<uint8_t>(static_cast<int8_t>(v));
}

static uint32_t unorm8_to_f32(uint8_t v) noexcept {
    float f = static_cast<float>(v) / 255.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4u);
    return bits;
}

static bool resolve_lea_tex_addr(const vulkend_dispatch_ctx_t *dispatch,
                                 uint32_t tbl, uint32_t idx,
                                 uint32_t x, uint32_t y, uint32_t z,
                                 uint64_t *out_va, uint32_t *out_cvt) noexcept {
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0) return false;
    uint64_t rtd = 0;
    uint32_t rtd_idx = (tbl == 62u) ? idx : tbl;
    uint64_t rtd_va = (dispatch->srt_va & ~0x3FULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va, &rtd, 8u, VULKEND_ACCESS_READ).ok || rtd == 0) {
        return false;
    }
    uint64_t table_va = rtd & 0x0000FFFFFFFFFFFFULL;
    uint64_t tex_va = (tbl == 62u) ? table_va : (table_va + static_cast<uint64_t>(idx) * 32ULL);
    uint32_t tex[8] = {};
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, tex_va, tex, 32u, VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint32_t fmt22 = (tex[0] >> 10) & 0x3FFFFFu;
    uint32_t width = (tex[1] & 0xFFFFu) + 1u;
    uint32_t height = ((tex[1] >> 16) & 0xFFFFu) + 1u;
    uint64_t surfaces_va = (static_cast<uint64_t>(tex[5]) << 32) | static_cast<uint64_t>(tex[4]);
    uint32_t array_size = (tex[6] & 0xFFFFu) + 1u;
    uint32_t depth = (tex[7] & 0xFFFFu) + 1u;
    uint32_t max_z = std::max(array_size, depth);

    uint32_t plane[8] = {};
    if (surfaces_va == 0 ||
        !vulkend_mem_read(dispatch->mem, dispatch->as_nr, surfaces_va, plane, 32u, VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint32_t clump_ord = (plane[0] >> 8) & 0xFu;
    uint32_t clump_fmt = (plane[0] >> 24) & 0xFFu;
    uint32_t bpp = clump_format_bpp(clump_fmt);
    uint64_t plane_ptr = (static_cast<uint64_t>(plane[3]) << 32) | static_cast<uint64_t>(plane[2]);
    uint32_t row_stride = plane[4];
    uint32_t slice_stride = plane[6];

    if (out_cvt) *out_cvt = fmt22 | ((bpp & 0xFFu) << 24);
    if (plane_ptr == 0 || x >= width || y >= height || z >= max_z) {
        if (out_va) *out_va = 0;
        return true;
    }
    uint64_t addr = 0;
    if (clump_ord == 1u) {
        uint32_t tx = x >> 4;
        uint32_t ty = y >> 4;
        uint32_t u_idx = morton_16x16_idx(x & 15u, y & 15u);
        uint32_t t_stride = (row_stride > 0u) ? row_stride : ((width + 15u) / 16u) * 256u * bpp;
        addr = plane_ptr + static_cast<uint64_t>(z) * slice_stride +
               static_cast<uint64_t>(ty) * t_stride +
               static_cast<uint64_t>(tx) * 256ULL * bpp +
               static_cast<uint64_t>(u_idx) * bpp;
    } else {
        uint32_t r_stride = (row_stride > 0u) ? row_stride : width * bpp;
        addr = plane_ptr + static_cast<uint64_t>(z) * slice_stride +
               static_cast<uint64_t>(y) * r_stride +
               static_cast<uint64_t>(x) * bpp;
    }
    if (out_va) *out_va = addr;
    return true;
}

static uint32_t mali_pixel_fmt_bpp(uint32_t fmt22, uint32_t fallback_stride) noexcept {
    uint32_t code = (fmt22 >> 12) & 0xFFu;
    if (code <= 4u) return 1u << code; /* RAW8..RAW128 */
    vulkend_format_info_t fi{};
    if (vulkend_lookup_mali_format(static_cast<uint16_t>(code), false, &fi) == VULKEND_FAULT_NONE &&
        fi.bytes_per_block >= 1u && fi.bytes_per_block <= 16u) {
        return fi.bytes_per_block;
    }
    if (fallback_stride >= 1u && fallback_stride <= 16u) return fallback_stride;
    return 4u;
}

static bool resolve_attr_addr(const vulkend_dispatch_ctx_t *dispatch,
                              SrtCache *srt_cache,
                              uint32_t attr_tbl, uint32_t attr_idx,
                              uint32_t elem_idx,
                              uint64_t *out_va, uint32_t *out_cvt,
                              uint32_t *out_bpp) noexcept {
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0) return false;
    uint64_t rtd = 0;
    uint32_t rtd_idx = (attr_tbl == 62u) ? attr_idx : attr_tbl;
    uint64_t rtd_va = (dispatch->srt_va & ~0x3FULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va, &rtd, 8u, VULKEND_ACCESS_READ).ok || rtd == 0) {
        return false;
    }
    uint64_t table_va = rtd & 0x0000FFFFFFFFFFFFULL;
    uint64_t attr_va = (attr_tbl == 62u) ? table_va : (table_va + static_cast<uint64_t>(attr_idx) * 32ULL);
    uint32_t attr[8] = {};
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, attr_va, attr, 32u, VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint32_t fmt22 = (attr[0] >> 10) & 0x3FFFFFu;
    uint32_t buf_tbl = attr[1] & 0x3Fu;
    int32_t offset = static_cast<int32_t>(attr[2]);
    uint32_t buf_idx = attr[3];
    uint32_t stride = attr[4];
    uint64_t buf_va = resolve_srt_buffer_va(dispatch, srt_cache, buf_tbl, buf_idx);
    if (buf_va == 0) return false;
    uint64_t elem_va = static_cast<uint64_t>(
        static_cast<int64_t>(buf_va) + static_cast<int64_t>(offset) +
        static_cast<int64_t>(elem_idx) * static_cast<int64_t>(stride));
    uint32_t bpp = mali_pixel_fmt_bpp(fmt22, stride);
    if (out_va) *out_va = elem_va;
    if (out_cvt) *out_cvt = fmt22 | ((bpp & 0xFFu) << 24);
    if (out_bpp) *out_bpp = bpp;
    return true;
}

static bool exec_warp_insn(NterpWarpState &warp,
                           NterpReconvStack &reconv,
                           NterpScoreboard &sb,
                           const NterpInsn &insn,
                           const vulkend_dispatch_ctx_t *dispatch,
                           SrtCache *srt_cache,
                           uint64_t code_bytes,
                           NterpFault *out_fault,
                           uint64_t *out_fault_va) noexcept {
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
                    if (out_fault_va) *out_fault_va = lane_va;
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
                    if (out_fault_va) *out_fault_va = lane_va;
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

    if (str_eq(meta.name, "WMASK")) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint8_t sg_enc = static_cast<uint8_t>((insn.raw >> 36) & 0xFu);
        uint32_t sg_size = 2u << (sg_enc & 3u);
        if (sg_size > nlanes) sg_size = nlanes;
        uint32_t preds[kNterpMaxLanes] = {};
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            preds[l] = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 1u;
        }
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint32_t sg_base = l & ~(sg_size - 1u);
            uint32_t ballot = 0;
            for (uint32_t k = 0; k < sg_size && (sg_base + k) < nlanes; ++k) {
                uint32_t sl = sg_base + k;
                if (((active >> sl) & 1u) != 0 && preds[sl] != 0u) {
                    ballot |= (1u << k);
                }
            }
            if (dst_reg < 64u) {
                nterp_stage_c_write32(warp, l, dst_reg, ballot,
                                      static_cast<NterpDestKind>(insn.dest_kind), 3u);
            }
        }
        warp.pc += 8u;
        return true;
    }

    if (str_eq(meta.name, "CLPER") || str_eq(meta.name, "CLPER_OR")) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint8_t inactive_mode = static_cast<uint8_t>((insn.raw >> 22) & 0xFu);
        uint8_t lanes1 = static_cast<uint8_t>((insn.raw >> 26) & 0xFu);
        uint8_t lane_op = static_cast<uint8_t>((insn.raw >> 32) & 0xFu);
        uint8_t sg_enc = static_cast<uint8_t>((insn.raw >> 36) & 0xFu);
        uint32_t sg_size = 2u << (sg_enc & 3u);
        if (sg_size > nlanes) sg_size = nlanes;
        uint32_t inactive_v = clper_inactive_val(inactive_mode);

        uint32_t s0_all[kNterpMaxLanes] = {};
        uint32_t s1_all[kNterpMaxLanes] = {};
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            s0_all[l] = nterp_read_src32(warp, l, insn.src[0], insn.fau_page);
            uint32_t raw_s1 = (insn.num_srcs >= 2u) ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page) : 0u;
            uint32_t byte_idx = (lanes1 >= 4u && lanes1 <= 7u) ? (lanes1 - 4u) : (lanes1 & 3u);
            s1_all[l] = (raw_s1 >> (byte_idx * 8u)) & 0xFFu;
        }
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint32_t sg_base = l & ~(sg_size - 1u);
            uint32_t sg_off = l - sg_base;
            uint32_t arg = s1_all[l];
            int32_t src_off = 0;
            bool oob = false;
            switch (lane_op) {
                case 0: /* none (direct) */
                    src_off = static_cast<int32_t>(arg & (sg_size - 1u));
                    if (arg >= sg_size) oob = true;
                    break;
                case 1: /* xor */
                    src_off = static_cast<int32_t>(sg_off ^ (arg & (sg_size - 1u)));
                    break;
                case 2: /* accumulate (down) */
                    src_off = static_cast<int32_t>(sg_off) + static_cast<int32_t>(arg);
                    if (src_off < 0 || static_cast<uint32_t>(src_off) >= sg_size) oob = true;
                    break;
                case 3: /* shift (up) */
                    src_off = static_cast<int32_t>(sg_off) - static_cast<int32_t>(arg);
                    if (src_off < 0 || static_cast<uint32_t>(src_off) >= sg_size) oob = true;
                    break;
                case 4: /* rotate */
                    src_off = static_cast<int32_t>((sg_off + arg) & (sg_size - 1u));
                    break;
                default:
                    src_off = static_cast<int32_t>(arg & (sg_size - 1u));
                    break;
            }
            uint32_t src_lane = sg_base + static_cast<uint32_t>(src_off);
            uint32_t out_v = (!oob && src_lane < nlanes && ((active >> src_lane) & 1u) != 0)
                                 ? s0_all[src_lane]
                                 : inactive_v;
            if (dst_reg < 64u) {
                nterp_stage_c_write32(warp, l, dst_reg, out_v,
                                      static_cast<NterpDestKind>(insn.dest_kind), 3u);
            }
        }
        warp.pc += 8u;
        return true;
    }

    if (str_eq(meta.name, "LEA_ATTR_IMM") || str_eq(meta.name, "LEA_ATTR") ||
        str_eq(meta.name, "LD_ATTR_IMM") || str_eq(meta.name, "LD_ATTR")) {
        const bool is_lea = str_eq(meta.name, "LEA_ATTR_IMM") || str_eq(meta.name, "LEA_ATTR");
        const bool is_imm = str_eq(meta.name, "LEA_ATTR_IMM") || str_eq(meta.name, "LD_ATTR_IMM");
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
        uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint32_t elem_idx = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0u;
            uint32_t tbl = 0, idx = 0;
            if (is_imm) {
                tbl = static_cast<uint32_t>((insn.raw >> 16) & 0xFu);
                if ((tbl & 12u) == 12u) tbl |= 60u;
                idx = static_cast<uint32_t>((insn.raw >> 20) & 0xFu);
            } else {
                uint32_t pkt = (insn.num_srcs >= 3u) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
                tbl = (pkt >> 24) & 0x3Fu;
                idx = pkt & 0xFFFFFFu;
            }
            uint64_t elem_va = 0;
            uint32_t cvt_desc = 0;
            uint32_t bpp = 4u;
            if (!resolve_attr_addr(dispatch, srt_cache, tbl, idx, elem_idx, &elem_va, &cvt_desc, &bpp)) {
                if (out_fault_va) *out_fault_va = dispatch->srt_va;
                if (out_fault) *out_fault = NTERP_FAULT_MMU_TRANSLATION;
                return false;
            }
            if (is_lea) {
                if (sr_reg + 2u < 64u) {
                    warp.gpr[l][sr_reg + 0u] = static_cast<uint32_t>(elem_va & 0xFFFFFFFFULL);
                    warp.gpr[l][sr_reg + 1u] = static_cast<uint32_t>(elem_va >> 32);
                    warp.gpr[l][sr_reg + 2u] = cvt_desc;
                }
            } else {
                uint8_t in_buf[16] = {};
                if (bpp > 16u) bpp = 16u;
                vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                           elem_va, in_buf, bpp, VULKEND_ACCESS_READ);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = elem_va;
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return false;
                }
                if (bpp == 4u && vecsize == 4u && reg_fmt != 0u) {
                    for (uint32_t c = 0; c < 4u && sr_reg + c < 64u; ++c) {
                        warp.gpr[l][sr_reg + c] = (reg_fmt == 2u) ? unorm8_to_f32(in_buf[c])
                                                                  : static_cast<uint32_t>(in_buf[c]);
                    }
                } else {
                    uint32_t nregs = (bpp + 3u) / 4u;
                    for (uint32_t r = 0; r < nregs && r < 4u && sr_reg + r < 64u; ++r) {
                        uint32_t w = 0;
                        size_t chunk = std::min<size_t>(4u, bpp - r * 4u);
                        std::memcpy(&w, in_buf + r * 4u, chunk);
                        warp.gpr[l][sr_reg + r] = w;
                    }
                }
            }
        }
        warp.pc += 8u;
        return true;
    }

    if (str_eq(meta.name, "LEA_TEX") || str_eq(meta.name, "LEA_TEX_IMM")) {
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        const bool is_imm = str_eq(meta.name, "LEA_TEX_IMM");
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint32_t xy = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0u;
            uint32_t zw = (insn.num_srcs >= 2u) ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page) : 0u;
            uint32_t x = xy & 0xFFFFu;
            uint32_t y = (xy >> 16) & 0xFFFFu;
            uint32_t z = zw & 0xFFFFu;
            uint32_t tbl = 0, idx = 0;
            if (is_imm) {
                tbl = static_cast<uint32_t>((insn.raw >> 16) & 0xFu);
                if ((tbl & 12u) == 12u) tbl |= 60u;
                idx = static_cast<uint32_t>((insn.raw >> 20) & 0xFu);
            } else {
                uint32_t pkt = (insn.num_srcs >= 3u) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
                tbl = (pkt >> 24) & 0x3Fu;
                idx = pkt & 0xFFFFFFu;
            }
            uint64_t texel_va = 0;
            uint32_t cvt_desc = 0;
            if (!resolve_lea_tex_addr(dispatch, tbl, idx, x, y, z, &texel_va, &cvt_desc)) {
                if (out_fault_va) *out_fault_va = dispatch->srt_va;
                if (out_fault) *out_fault = NTERP_FAULT_MMU_TRANSLATION;
                return false;
            }
            if (sr_reg + 2u < 64u) {
                warp.gpr[l][sr_reg + 0u] = static_cast<uint32_t>(texel_va & 0xFFFFFFFFULL);
                warp.gpr[l][sr_reg + 1u] = static_cast<uint32_t>(texel_va >> 32);
                warp.gpr[l][sr_reg + 2u] = cvt_desc;
            }
        }
        warp.pc += 8u;
        return true;
    }

    if (str_eq(meta.name, "ST_CVT") || str_eq(meta.name, "LD_CVT")) {
        const bool is_st = str_eq(meta.name, "ST_CVT");
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint32_t byte_off = static_cast<uint32_t>((insn.raw >> 8) & 0xFFu);
        uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
        uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
        for (uint8_t l = 0; l < nlanes; ++l) {
            uint32_t mask = is_st ? non_helper : active;
            if (((mask >> l) & 1u) == 0) continue;
            uint64_t base_va = nterp_read_src64(warp, l, insn.src[0], insn.fau_page);
            uint32_t cvt = (insn.num_srcs >= 3u) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
            if (base_va == 0) {
                if (!is_st && sr_reg < 64u) {
                    for (uint32_t c = 0; c < vecsize && sr_reg + c < 64u; ++c) warp.gpr[l][sr_reg + c] = 0u;
                }
                continue;
            }
            uint64_t lane_va = base_va + byte_off;
            uint32_t bpp = (cvt >> 24) & 0xFFu;
            uint32_t mali_fmt = (cvt >> 12) & 0xFFu;
            bool raw_bit = ((cvt >> 22) & 1u) != 0;
            if (bpp == 0 || bpp > 16u) {
                bpp = vecsize * ((reg_fmt & 1u) ? 2u : 4u);
                if (mali_fmt == 187u || mali_fmt == 155u || mali_fmt == 219u || mali_fmt == 123u) bpp = 4u;
            }
            if (is_st) {
                uint8_t out_buf[16] = {};
                if (reg_fmt == 0u || raw_bit || mali_fmt < 16u) {
                    uint32_t nregs = (bpp + 3u) / 4u;
                    for (uint32_t r = 0; r < nregs && r < 4u && sr_reg + r < 64u; ++r) {
                        std::memcpy(out_buf + r * 4u, &warp.gpr[l][sr_reg + r], 4u);
                    }
                } else if (bpp == 4u && vecsize == 4u) {
                    for (uint32_t c = 0; c < 4u && sr_reg + c < 64u; ++c) {
                        uint32_t v = warp.gpr[l][sr_reg + c];
                        if (reg_fmt == 2u) {
                            out_buf[c] = (mali_fmt == 123u) ? f32_to_snorm8(v) : f32_to_unorm8(v);
                        } else {
                            out_buf[c] = static_cast<uint8_t>(v & 0xFFu);
                        }
                    }
                } else if (bpp == 2u && vecsize == 1u && sr_reg < 64u) {
                    uint16_t h = static_cast<uint16_t>(warp.gpr[l][sr_reg] & 0xFFFFu);
                    std::memcpy(out_buf, &h, 2u);
                } else {
                    uint32_t nregs = (bpp + 3u) / 4u;
                    for (uint32_t r = 0; r < nregs && r < 4u && sr_reg + r < 64u; ++r) {
                        std::memcpy(out_buf + r * 4u, &warp.gpr[l][sr_reg + r], 4u);
                    }
                }
                vulkend_mem_status_t st = vulkend_mem_write(dispatch->mem, dispatch->as_nr, lane_va, out_buf, bpp);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = lane_va;
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return false;
                }
            } else {
                uint8_t in_buf[16] = {};
                vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr, lane_va, in_buf, bpp, VULKEND_ACCESS_READ);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = lane_va;
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return false;
                }
                if (reg_fmt == 0u || raw_bit || mali_fmt < 16u) {
                    uint32_t nregs = (bpp + 3u) / 4u;
                    for (uint32_t r = 0; r < nregs && r < 4u && sr_reg + r < 64u; ++r) {
                        uint32_t w = 0;
                        size_t chunk = std::min<size_t>(4u, bpp - r * 4u);
                        std::memcpy(&w, in_buf + r * 4u, chunk);
                        warp.gpr[l][sr_reg + r] = w;
                    }
                } else if (bpp == 4u && vecsize == 4u) {
                    for (uint32_t c = 0; c < 4u && sr_reg + c < 64u; ++c) {
                        if (reg_fmt == 2u) {
                            warp.gpr[l][sr_reg + c] = unorm8_to_f32(in_buf[c]);
                        } else if (reg_fmt == 4u) {
                            warp.gpr[l][sr_reg + c] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(in_buf[c])));
                        } else {
                            warp.gpr[l][sr_reg + c] = static_cast<uint32_t>(in_buf[c]);
                        }
                    }
                } else {
                    uint32_t nregs = (bpp + 3u) / 4u;
                    for (uint32_t r = 0; r < nregs && r < 4u && sr_reg + r < 64u; ++r) {
                        uint32_t w = 0;
                        size_t chunk = std::min<size_t>(4u, bpp - r * 4u);
                        std::memcpy(&w, in_buf + r * 4u, chunk);
                        warp.gpr[l][sr_reg + r] = w;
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
                    if (out_fault_va) *out_fault_va = lane_va;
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
                uint32_t atom_opc = static_cast<uint32_t>((insn.raw >> 22) & 0xFu);
                if (str_eq(meta.name, "ATOM") || str_eq(meta.name, "ATOM_RETURN")) {
                    switch (atom_opc) {
                        case 0: case 1: case 2: new_val = old_val + arg; break; /* aaddu/aadds/aadd */
                        case 8: /* asmin */
                            new_val = (aw == 8u)
                                ? static_cast<uint64_t>(std::min<int64_t>(static_cast<int64_t>(old_val), static_cast<int64_t>(arg)))
                                : static_cast<uint64_t>(static_cast<uint32_t>(std::min<int32_t>(static_cast<int32_t>(old_val), static_cast<int32_t>(arg))));
                            break;
                        case 9: /* asmax */
                            new_val = (aw == 8u)
                                ? static_cast<uint64_t>(std::max<int64_t>(static_cast<int64_t>(old_val), static_cast<int64_t>(arg)))
                                : static_cast<uint64_t>(static_cast<uint32_t>(std::max<int32_t>(static_cast<int32_t>(old_val), static_cast<int32_t>(arg))));
                            break;
                        case 10: new_val = std::min(old_val, arg); break; /* aumin */
                        case 11: new_val = std::max(old_val, arg); break; /* aumax */
                        case 12: new_val = old_val & arg; break; /* aand */
                        case 13: new_val = old_val | arg; break; /* aor */
                        case 14: new_val = old_val ^ arg; break; /* axor */
                        case 15: new_val = arg; break; /* axchg */
                        default: new_val = old_val + arg; break;
                    }
                } else if (str_contains(meta.name, "ADD") || str_contains(meta.variant, "add")) new_val = old_val + arg;
                else if (str_contains(meta.name, "AND") || str_contains(meta.variant, "and")) new_val = old_val & arg;
                else if (str_contains(meta.name, "OR") || str_contains(meta.variant, "or")) new_val = old_val | arg;
                else if (str_contains(meta.name, "XOR") || str_contains(meta.variant, "xor")) new_val = old_val ^ arg;
                else if (str_contains(meta.name, "XCHG") || str_contains(meta.variant, "xchg")) new_val = arg;
                else new_val = old_val + arg;
                st = vulkend_mem_write(dispatch->mem, dispatch->as_nr, lane_va, &new_val, aw);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = lane_va;
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return false;
                }
                if (sr_reg < 64u && (str_contains(meta.name, "RETURN") || str_contains(meta.name, "ACMPXCHG"))) {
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
                    if (out_fault_va) *out_fault_va = lane_va;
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
                    if (out_fault_va) *out_fault_va = lane_va;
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

    if (is_64_op && (str_contains(meta.name, "IADD") || str_contains(meta.name, "ISUB") || str_eq(meta.name, "SHADD"))) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint32_t sh = str_eq(meta.name, "SHADD") ? static_cast<uint32_t>((insn.raw >> 20) & 7u) : 0u;
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint64_t a = read_src64_widened(warp, l, insn.src[0], insn.fau_page, insn.swz[0], is_signed_op);
            uint64_t b = read_src64_widened(warp, l, insn.src[1], insn.fau_page, insn.swz[1], is_signed_op);
            uint64_t r = str_contains(meta.name, "ISUB") ? (a - b) : (a + (b << sh));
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

        auto apply_fp32_mod = [](uint32_t bits, bool do_abs, bool do_neg) noexcept -> uint32_t {
            if (do_abs) bits &= 0x7FFFFFFFu;
            if (do_neg) bits ^= 0x80000000u;
            return bits;
        };
        if (str_eq(meta.name, "FADD") || str_eq(meta.name, "FMUL") ||
            str_eq(meta.name, "FMIN") || str_eq(meta.name, "FMAX")) {
            uint32_t a = apply_fp32_mod(raw_s0, ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
            uint32_t b = apply_fp32_mod(raw_s1, ((insn.raw >> 37) & 1u) != 0, ((insn.raw >> 36) & 1u) != 0);
            if (str_eq(meta.name, "FADD")) res = sf32_fadd_rscale(a, b, 0);
            else if (str_eq(meta.name, "FMUL")) res = sf32_fmul_rscale(a, b, 0);
            else if (str_eq(meta.name, "FMIN")) res = sf32_min(a, b);
            else res = sf32_max(a, b);
            uint8_t cl = static_cast<uint8_t>((insn.raw >> 32) & 3u);
            if (cl != 0) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
        } else if (str_eq(meta.name, "FMA")) {
            res = sf32_fma_rscale(raw_s0, raw_s1, raw_s2, 0);
        } else if (str_contains(meta.name, "F32_TO_S32")) {
            res = static_cast<uint32_t>(sf32_to_s32(raw_s0, NTERP_ROUND_RTZ));
        } else if (str_contains(meta.name, "F32_TO_U32")) {
            res = sf32_to_u32(raw_s0, NTERP_ROUND_RTZ);
        } else if (str_contains(meta.name, "S32_TO_F32")) {
            float out = static_cast<float>(static_cast<int32_t>(s0));
            std::memcpy(&res, &out, 4u);
        } else if (str_contains(meta.name, "U32_TO_F32")) {
            float out = static_cast<float>(s0);
            std::memcpy(&res, &out, 4u);
        } else if (str_eq(meta.name, "MOV_IMM")) {
            res = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
        } else if (str_eq(meta.name, "MOV")) {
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
        } else if (str_eq(meta.name, "SHADD")) {
            uint32_t sh = static_cast<uint32_t>((insn.raw >> 20) & 7u);
            res = s0 + (s1 << sh);
        } else if (str_eq(meta.name, "CLZ")) {
            res = (s0 == 0u) ? 32u : static_cast<uint32_t>(__builtin_clz(s0));
        } else if (str_eq(meta.name, "POPCOUNT") || str_eq(meta.name, "POPCNT")) {
            res = static_cast<uint32_t>(__builtin_popcount(s0));
        } else if (str_eq(meta.name, "BITREV")) {
            uint32_t x = s0;
            x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
            x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
            x = ((x & 0x0F0F0F0Fu) << 4) | ((x >> 4) & 0x0F0F0F0Fu);
            x = ((x & 0x00FF00FFu) << 8) | ((x >> 8) & 0x00FF00FFu);
            res = (x << 16) | (x >> 16);
        } else if (str_eq(meta.name, "AND_IMM")) {
            uint32_t imm = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFULL);
            res = s0 & imm;
        } else if (str_eq(meta.name, "OR_IMM")) {
            uint32_t imm = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFULL);
            res = s0 | imm;
        } else if (str_eq(meta.name, "XOR_IMM")) {
            uint32_t imm = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFULL);
            res = s0 ^ imm;
        } else if (str_eq(meta.name, "IADD_IMM")) {
            uint32_t imm = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFULL);
            if (str_contains(meta.variant, "v2")) {
                res = alu_iadd_v2i16(s0, imm);
            } else {
                res = s0 + imm;
            }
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
            if (is_v4) {
                res = str_contains(meta.name, "SUB") ? alu_isub_v4i8(s0, s1) : alu_iadd_v4i8(s0, s1);
            } else {
                uint32_t a = apply_v2i16_swz(nterp_read_src32(warp, l, insn.src[0], insn.fau_page), insn.swz[0]);
                uint32_t b = (insn.num_srcs >= 2u)
                                 ? apply_v2i16_swz(nterp_read_src32(warp, l, insn.src[1], insn.fau_page), insn.swz[1])
                                 : 0u;
                res = str_contains(meta.name, "SUB") ? alu_isub_v2i16(a, b) : alu_iadd_v2i16(a, b);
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
    warp.specials.workgroup_local_pointer = wls_base_va;
    warp.specials.thread_local_pointer = tls_base_va;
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

                        warp.gpr[l][55] = ((ly & 0xFFFFu) << 16) | (lx & 0xFFFFu);
                        warp.gpr[l][56] = lz & 0xFFFFu;
                        warp.gpr[l][57] = wx;
                        warp.gpr[l][58] = wy;
                        warp.gpr[l][59] = wz;
                        warp.gpr[l][60] = global_x;
                        warp.gpr[l][61] = global_y;
                        warp.gpr[l][62] = global_z;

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
                        uint64_t fva = 0;
                        if (!exec_warp_insn(warp, reconv, sb, insn, dispatch, &srt_cache,
                                            dispatch->code_bytes, &f, &fva)) {
                            last_fault = f;
                            last_fault_pc = warp.pc;
                            last_fault_va = fva;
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

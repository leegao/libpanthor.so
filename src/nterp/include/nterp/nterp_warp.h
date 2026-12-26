#pragma once
#include "nterp/nterp.h"
#include <cstdint>

namespace nterp {

inline constexpr uint32_t kNterpMaxLanes = 32u;
inline constexpr uint32_t kNterpNumGprs = 64u;
inline constexpr uint32_t kNterpFauWords = 256u; // 4 pages x 64 words

struct NterpFauSpecials {
    // Page 0
    uint64_t warp_id = 0;
    uint64_t framebuffer_size = 0;
    uint64_t atest_datum = 0;
    uint64_t sample = 0;
    uint64_t blend_descriptor[8] = {};
    // Page 1
    uint64_t thread_local_pointer = 0;
    // Per-lane byte stride for thread_local_pointer (16 << tls_size from Local Storage TSD).
    uint32_t tls_stride_bytes = 0;
    uint64_t workgroup_local_pointer = 0;
    uint64_t resource_table_pointer = 0;
    // Page 3
    uint32_t core_id = 0;
    uint64_t shader_output = 0;    // v12+
    uint64_t prepass_state = 0;    // v13+
    uint64_t shader_base_va = 0;
};

struct NterpWarpState {
    uint8_t  gpu_arch = 10;        // 9..14
    uint8_t  num_lanes = 16;       // 16 (v9-v13) or 16/32 (v14)
    uint32_t active_mask = 0xFFFFu;
    uint32_t discard_mask = 0;
    uint32_t scoreboard_pending = 0;
    uint64_t pc = 0;
    uint32_t gpr[kNterpMaxLanes][kNterpNumGprs] = {};
    uint32_t fau_uniforms[kNterpFauWords] = {};
    NterpFauSpecials specials = {};

    void init(uint8_t arch, uint8_t lanes = 16) noexcept;
};

// Lookup the 32-entry Valhall Small Constant LUT (v9-v10 k_SPARE vs v11-v14 kvgf at idx 21).
uint32_t nterp_small_constant(uint8_t idx, uint8_t gpu_arch) noexcept;

// Stage A: Raw 32-bit and 64-bit Valhall source encoding resolution (GPR / FAU uniform / LUT / FAU special).
uint32_t nterp_read_src32(const NterpWarpState& warp, uint8_t lane,
                          uint8_t src_enc, uint8_t fau_page,
                          NterpFault* fault = nullptr) noexcept;
uint64_t nterp_read_src64(const NterpWarpState& warp, uint8_t lane,
                          uint8_t src_enc, uint8_t fau_page,
                          NterpFault* fault = nullptr) noexcept;

// IEEE-754 binary16 <-> binary32 bit-exact helpers (used by Stage A widen & Stage C narrow).
float    nterp_f16_to_f32(uint16_t h) noexcept;
uint16_t nterp_f32_to_f16_rte(float f) noexcept;

// Stage A modifiers:
//  - FP32 widen (widen_m: 0=none, 1=h0, 2=h1) + abs + neg
uint32_t nterp_stage_a_f32(uint32_t raw, uint8_t widen, bool do_abs, bool do_neg) noexcept;
//  - v2f16 swizzle (swiz_m: 0=h00, 1=h10, 2=h01, 3=h11) + abs + neg
uint32_t nterp_stage_a_v2f16(uint32_t raw, uint8_t swz, bool do_abs, bool do_neg) noexcept;
//  - Int32 widen (widen_int_m: 0=none, 2=h0, 3=h1, 4..7=b0..b3, 8=w0, 9=w1) + bitwise not
uint32_t nterp_stage_a_i32(uint32_t raw, uint8_t widen, bool is_signed, bool do_not = false) noexcept;
//  - v2i16 swizzle/widen (swiz_int_m: 0..3=h00..h11, 4..13=b00..b23) + bitwise not
uint32_t nterp_stage_a_v2i16(uint32_t raw, uint8_t swz, bool is_signed, bool do_not = false) noexcept;
//  - v4i8 swizzle (lanes_int_m: 0..11) + bitwise not
uint32_t nterp_stage_a_v4i8(uint32_t raw, uint8_t swz, bool do_not = false) noexcept;
//  - 8-bit 2-lane half-swizzle (swiz8_2_full_m: 0..15, D-18 MKVEC.v2i8 b01/b02)
uint16_t nterp_stage_a_swiz8_2(uint32_t raw, uint8_t swz) noexcept;

// Stage C destination write-masking:
//  - Honors NEW-1: NTERP_DEST_PACKED_V2_MASK (h1 writes res[31:16] to dst[31:16])
//    vs NTERP_DEST_SCALAR_H1 (h1 shifts scalar res[15:0] into dst[31:16], h01 replicates).
void nterp_stage_c_write32(NterpWarpState& warp, uint8_t lane, uint8_t dst_reg,
                           uint32_t result, NterpDestKind dest_kind,
                           uint8_t dest_width) noexcept;
void nterp_stage_c_write64(NterpWarpState& warp, uint8_t lane, uint8_t dst_reg,
                           uint64_t result) noexcept;
void nterp_stage_c_write_byte(NterpWarpState& warp, uint8_t lane, uint8_t dst_reg,
                              uint8_t byte_val, uint8_t byte_lane) noexcept;

} // namespace nterp

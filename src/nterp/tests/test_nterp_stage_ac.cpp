#include "nterp/nterp_warp.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

static inline uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

int main() {
    using namespace nterp;

    // 1. 16-lane (v10) and 32-lane (v14) warp initialization
    {
        NterpWarpState w10;
        w10.init(10, 32); // v10 clamps to 16 lanes
        assert(w10.num_lanes == 16);
        assert(w10.active_mask == 0xFFFFu);

        NterpWarpState w14;
        w14.init(14, 32); // v14 supports 32 lanes
        assert(w14.num_lanes == 32);
        assert(w14.active_mask == 0xFFFFFFFFu);
        w14.gpr[31][63] = 0xCAFEBABEu;
        assert(nterp_read_src32(w14, 31, 63, 0) == 0xCAFEBABEu);
        // Discard hint (0x40 | 63) reads same register
        assert(nterp_read_src32(w14, 31, 0x40 | 63, 0) == 0xCAFEBABEu);
    }

    // 2. Small Constant LUT (32 entries + v10 k_SPARE vs v11 kvgf arch split)
    {
        assert(nterp_small_constant(0, 10) == 0x00000000u);  // k0
        assert(nterp_small_constant(1, 10) == 0xFFFFFFFFu);  // k1n
        assert(nterp_small_constant(8, 10) == 0x03020100u);  // k03020100
        assert(nterp_small_constant(16, 10) == 0x3F800000u); // k1f
        assert(nterp_small_constant(20, 10) == 0x40490FDBu); // kpif
        assert(nterp_small_constant(21, 10) == 0x00000000u); // k_SPARE on v10
        assert(nterp_small_constant(21, 11) == 0x272428E0u); // kvgf on v11+
        assert(nterp_small_constant(27, 10) == 0x3C000000u); // k0f1f (hi16=1.0h)
        assert(nterp_small_constant(31, 10) == 0x42480000u); // k0fpif (hi16=pi_h)
    }

    // 3. FAU Pages 0-3 uniforms & all FauSpecial registers
    {
        NterpWarpState w;
        w.init(13, 16);
        w.fau_uniforms[0 * 64 + 5] = 0x11111111u;
        w.fau_uniforms[1 * 64 + 5] = 0x22222222u;
        w.fau_uniforms[2 * 64 + 5] = 0x33333333u;
        w.fau_uniforms[3 * 64 + 5] = 0x44444444u;
        assert(nterp_read_src32(w, 0, 0x80 + 5, 0) == 0x11111111u);
        assert(nterp_read_src32(w, 0, 0x80 + 5, 1) == 0x22222222u);
        assert(nterp_read_src32(w, 0, 0x80 + 5, 2) == 0x33333333u);
        assert(nterp_read_src32(w, 0, 0x80 + 5, 3) == 0x44444444u);

        w.specials.warp_id = 0x0000000F00000007ULL;
        w.specials.framebuffer_size = 0x04380780ULL;
        w.specials.atest_datum = 0x123456789ABCDEF0ULL;
        w.specials.sample = 0x0000000400000001ULL;
        w.specials.blend_descriptor[0] = 0xAAAA0000BBBB0000ULL;
        w.specials.blend_descriptor[7] = 0x7777000088880000ULL;
        w.specials.thread_local_pointer = 0x0000100020003000ULL;
        w.specials.workgroup_local_pointer = 0x0000400050006000ULL;
        w.specials.resource_table_pointer = 0x0000700080009000ULL;
        w.specials.core_id = 0x00000003u;
        w.specials.shader_output = 0xDEADBEEFCAFE0001ULL;
        w.specials.prepass_state = 0x0102030405060708ULL;
        w.pc = 0x0000000100000400ULL;

        NterpFault f = NTERP_FAULT_NONE;
        // Page 0 specials
        assert(nterp_read_src64(w, 0, 0xE0 + 2 * 2, 0, &f) == w.specials.warp_id && f == NTERP_FAULT_NONE);
        assert(nterp_read_src64(w, 0, 0xE0 + 4 * 2, 0, &f) == w.specials.framebuffer_size);
        assert(nterp_read_src64(w, 0, 0xE0 + 5 * 2, 0, &f) == w.specials.atest_datum);
        assert(nterp_read_src64(w, 0, 0xE0 + 6 * 2, 0, &f) == w.specials.sample);
        assert(nterp_read_src64(w, 0, 0xE0 + 8 * 2, 0, &f) == w.specials.blend_descriptor[0]);
        assert(nterp_read_src64(w, 0, 0xE0 + 15 * 2, 0, &f) == w.specials.blend_descriptor[7]);
        // Page 1 specials
        assert(nterp_read_src64(w, 0, 0xE0 + 1 * 2, 1, &f) == w.specials.thread_local_pointer);
        assert(nterp_read_src64(w, 0, 0xE0 + 3 * 2, 1, &f) == w.specials.workgroup_local_pointer);
        assert(nterp_read_src64(w, 0, 0xE0 + 7 * 2, 1, &f) == w.specials.resource_table_pointer);
        // Page 3 specials
        assert(nterp_read_src32(w, 9, 0xE0 + 1 * 2, 3, &f) == 9u && f == NTERP_FAULT_NONE); // lane_id
        assert(nterp_read_src32(w, 0, 0xE0 + 3 * 2, 3, &f) == 3u); // core_id
        assert(nterp_read_src64(w, 0, 0xE0 + 4 * 2, 3, &f) == w.specials.shader_output);
        assert(nterp_read_src64(w, 0, 0xE0 + 5 * 2, 3, &f) == w.specials.prepass_state);
        assert(nterp_read_src64(w, 0, 0xE0 + 15 * 2, 3, &f) == w.pc);
        // Invalid special index on v10 (prepass_state is v13+)
        w.gpu_arch = 10;
        (void)nterp_read_src64(w, 0, 0xE0 + 5 * 2, 3, &f);
        assert(f == NTERP_FAULT_INSTR_INVALID_ENC);
    }

    // 4. Stage A: FP32 widen (k0f1f.h1 = 1.0f), abs+neg ordering, v2f16 swizzle
    {
        uint32_t k0f1f = nterp_small_constant(27, 10); // 0x3C000000 (hi16 = 1.0h, lo16 = 0.0h)
        assert(nterp_stage_a_f32(k0f1f, 2 /*h1*/, false, false) == f2u(1.0f));
        assert(nterp_stage_a_f32(k0f1f, 1 /*h0*/, false, false) == f2u(0.0f));
        // abs then neg: -|(-2.0f)| == -2.0f (NOT +2.0f!)
        assert(nterp_stage_a_f32(f2u(-2.0f), 0, true, true) == f2u(-2.0f));
        assert(nterp_stage_a_f32(f2u(+2.0f), 0, true, true) == f2u(-2.0f));

        // v2f16 swizzle: raw = {lo=1.0h (0x3C00), hi=-2.0h (0xC000)}
        uint32_t v2 = 0xC0003C00u;
        assert(nterp_stage_a_v2f16(v2, 0 /*h00*/, false, false) == 0x3C003C00u);
        assert(nterp_stage_a_v2f16(v2, 1 /*h10*/, false, false) == 0x3C00C000u);
        assert(nterp_stage_a_v2f16(v2, 2 /*h01*/, false, false) == 0xC0003C00u);
        assert(nterp_stage_a_v2f16(v2, 3 /*h11*/, false, false) == 0xC000C000u);
        assert(nterp_stage_a_v2f16(v2, 2 /*h01*/, true, false)  == 0x40003C00u);
        assert(nterp_stage_a_v2f16(v2, 2 /*h01*/, false, true)  == 0x4000BC00u);
    }

    // 5. Stage A: D-06/D-07 integer swizzle/widen & D-18 MKVEC.v2i8 b01/b02
    {
        uint32_t raw = 0xFE807F01u; // b0=0x01, b1=0x7F, b2=0x80 (-128), b3=0xFE (-2)
        // widen_int_m: b2 signed = -128 (0xFFFFFF80), unsigned = 0x00000080
        assert(nterp_stage_a_i32(raw, 6 /*b2*/, true)  == 0xFFFFFF80u);
        assert(nterp_stage_a_i32(raw, 6 /*b2*/, false) == 0x00000080u);
        // widen_int_m: h1 signed = 0xFFFFFE80, unsigned = 0x0000FE80
        assert(nterp_stage_a_i32(raw, 3 /*h1*/, true)  == 0xFFFFFE80u);
        assert(nterp_stage_a_i32(raw, 3 /*h1*/, false) == 0x0000FE80u);
        // swiz_int_m: b23 (13) signed -> lo=0xFF80, hi=0xFFFE
        assert(nterp_stage_a_v2i16(raw, 13 /*b23*/, true)  == 0xFFFEFF80u);
        assert(nterp_stage_a_v2i16(raw, 13 /*b23*/, false) == 0x00FE0080u);
        // lanes_int_m: b3210 (1) reverses bytes
        assert(nterp_stage_a_v4i8(raw, 1 /*b3210*/) == 0x017F80FEu);
        // D-18: swiz8_2_full_m for MKVEC.v2i8: b01 (4) = {b0, b1}, b02 (8) = {b0, b2}, b31 (7) = {b3, b1}
        assert(nterp_stage_a_swiz8_2(raw, 4 /*b01*/) == 0x7F01u);
        assert(nterp_stage_a_swiz8_2(raw, 8 /*b02*/) == 0x8001u);
        assert(nterp_stage_a_swiz8_2(raw, 7 /*b31*/) == 0x7FFEu);
    }

    // 6. Stage C: NEW-1 (dest_width="h1" packed lane-mask vs sh1 scalar)
    {
        NterpWarpState w;
        w.init(10, 16);
        w.gpr[0][5] = 0xAAAA1111u;
        // Packed v2f16/v2i16 result = {lo=0x2222, hi=0xBBBB}
        // With NTERP_DEST_PACKED_V2_MASK + h1 (2): writes lane 1 (0xBBBB) into dst[31:16], preserves dst[15:0] (0x1111)!
        nterp_stage_c_write32(w, 0, 5, 0xBBBB2222u, NTERP_DEST_PACKED_V2_MASK, 2 /*h1*/);
        assert(w.gpr[0][5] == 0xBBBB1111u);
        // With NTERP_DEST_PACKED_V2_MASK + h0 (1): writes lane 0 (0x3333) into dst[15:0], preserves dst[31:16] (0xBBBB)!
        nterp_stage_c_write32(w, 0, 5, 0xCCCC3333u, NTERP_DEST_PACKED_V2_MASK, 1 /*h0*/);
        assert(w.gpr[0][5] == 0xBBBB3333u);

        // Contrast with NTERP_DEST_SCALAR_H1 + h1 (2): shifts scalar result[15:0] (0x4444) into dst[31:16]!
        w.gpr[0][6] = 0xAAAA1111u;
        nterp_stage_c_write32(w, 0, 6, 0x00004444u, NTERP_DEST_SCALAR_H1, 2 /*h1*/);
        assert(w.gpr[0][6] == 0x44441111u);
        // With NTERP_DEST_SCALAR_H1 + h01 (0): replicates 0x5555 into both halves!
        nterp_stage_c_write32(w, 0, 6, 0x00005555u, NTERP_DEST_SCALAR_H1, 0 /*h01*/);
        assert(w.gpr[0][6] == 0x55555555u);

        // FULL32 with narrowing dest_width=h1 (2): narrows 2.0f -> 0x4000 into high 16 bits, preserves low 16 bits
        w.gpr[0][7] = 0xDEAD3C00u;
        nterp_stage_c_write32(w, 0, 7, f2u(2.0f), NTERP_DEST_FULL32, 2 /*h1*/);
        assert(w.gpr[0][7] == 0x40003C00u);

        // Byte write-mask
        w.gpr[0][8] = 0x11223344u;
        nterp_stage_c_write_byte(w, 0, 8, 0xFFu, 2);
        assert(w.gpr[0][8] == 0x11FF3344u);
    }

    std::printf("[PASS] test_nterp_stage_ac: 16/32L warp, 32 LUTs, FAU Pg0-3 specials, Stage A (D-06/D-07/D-18), Stage C (NEW-1 h1 vs sh1)\n");
    return 0;
}

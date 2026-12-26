#include "nterp/nterp_warp.h"
#include <cstring>

namespace nterp {

static inline uint32_t f32_to_bits(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float bits_to_f32(uint32_t u) noexcept {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void NterpWarpState::init(uint8_t arch, uint8_t lanes) noexcept {
    *this = NterpWarpState{};
    gpu_arch = arch;
    if (arch < 14) {
        num_lanes = 16;
    } else {
        num_lanes = (lanes == 32) ? 32 : 16;
    }
    active_mask = (num_lanes == 32) ? 0xFFFFFFFFu : ((1u << num_lanes) - 1u);
}

uint32_t nterp_small_constant(uint8_t idx, uint8_t gpu_arch) noexcept {
    static constexpr uint32_t kLut[32] = {
        0x00000000u, //  0: k0
        0xFFFFFFFFu, //  1: k1n
        0x7FFFFFFFu, //  2: k7FFFFFFF
        0xFAFCFDFEu, //  3: kFAFCFDFE
        0x01000000u, //  4: k01000000
        0x80002000u, //  5: k80002000
        0x70605030u, //  6: k70605030
        0xC0B0A090u, //  7: kC0B0A090
        0x03020100u, //  8: k03020100
        0x07060504u, //  9: k07060504
        0x0B0A0908u, // 10: k0B0A0908
        0x0F0E0D0Cu, // 11: k0F0E0D0C
        0x13121110u, // 12: k13121110
        0x17161514u, // 13: k17161514
        0x1B1A1918u, // 14: k1B1A1918
        0x1F1E1D1Cu, // 15: k1F1E1D1C
        0x3F800000u, // 16: k1f (1.0f)
        0x3DCCCCCDu, // 17: kr10f (0.1f)
        0x3EA2F983u, // 18: krpif (1/pi)
        0x3F317218u, // 19: kln2 (ln 2)
        0x40490FDBu, // 20: kpif (pi)
        0x00000000u, // 21: k_SPARE (v9-v10) / kvgf=0x272428E0 (v11-v14)
        0x477FFF00u, // 22: k65535f (65535.0f)
        0x5C005BF8u, // 23: k255f256f (half 255.0, 256.0)
        0x2E660000u, // 24: k0fr10f (hi16 half 0.1)
        0x34000000u, // 25: k0fr4f  (hi16 half 0.25)
        0x38000000u, // 26: k0fr2f  (hi16 half 0.5)
        0x3C000000u, // 27: k0f1f   (hi16 half 1.0)
        0x40000000u, // 28: k0f2f   (hi16 half 2.0)
        0x44000000u, // 29: k0f4f   (hi16 half 4.0)
        0x48000000u, // 30: k0f8f   (hi16 half 8.0)
        0x42480000u, // 31: k0fpif  (hi16 half pi)
    };
    idx &= 0x1Fu;
    if (idx == 21u && gpu_arch >= 11u) {
        return 0x272428E0u; // kvgf on v11-v14
    }
    return kLut[idx];
}

static uint64_t read_fau_special64(const NterpWarpState& warp, uint8_t lane,
                                   uint8_t fau_page, uint8_t spec_idx,
                                   NterpFault* fault) noexcept {
    if (fau_page == 0) {
        switch (spec_idx) {
            case 2:  return warp.specials.warp_id;
            case 4:  return warp.specials.framebuffer_size;
            case 5:  return warp.specials.atest_datum;
            case 6:  return warp.specials.sample;
            case 8:  return warp.specials.blend_descriptor[0];
            case 9:  return warp.specials.blend_descriptor[1];
            case 10: return warp.specials.blend_descriptor[2];
            case 11: return warp.specials.blend_descriptor[3];
            case 12: return warp.specials.blend_descriptor[4];
            case 13: return warp.specials.blend_descriptor[5];
            case 14: return warp.specials.blend_descriptor[6];
            case 15: return warp.specials.blend_descriptor[7];
            default: break;
        }
    } else if (fau_page == 1) {
        switch (spec_idx) {
            case 1: return warp.specials.thread_local_pointer +
                           static_cast<uint64_t>(lane) * warp.specials.tls_stride_bytes;
            case 3: return warp.specials.workgroup_local_pointer;
            case 7: return warp.specials.resource_table_pointer;
            default: break;
        }
    } else if (fau_page == 3) {
        switch (spec_idx) {
            case 1:  return static_cast<uint64_t>(lane);
            case 3:  return static_cast<uint64_t>(warp.specials.core_id);
            case 4:
                if (warp.gpu_arch >= 12) return warp.specials.shader_output;
                break;
            case 5:
                if (warp.gpu_arch >= 13) return warp.specials.prepass_state;
                break;
            case 15: return (warp.specials.shader_base_va != 0ULL) ? (warp.specials.shader_base_va + warp.pc + 8ULL) : warp.pc;
            default: break;
        }
    }
    if (fault) *fault = NTERP_FAULT_INSTR_INVALID_ENC;
    return 0;
}

uint32_t nterp_read_src32(const NterpWarpState& warp, uint8_t lane,
                          uint8_t src_enc, uint8_t fau_page,
                          NterpFault* fault) noexcept {
    if (fault) *fault = NTERP_FAULT_NONE;
    if (lane >= warp.num_lanes) {
        if (fault) *fault = NTERP_FAULT_DATA_INVALID;
        return 0;
    }
    if (src_enc < 0x80u) {
        // 0x00..0x3F: r0..r63; 0x40..0x7F: r0..r63^ (discard hint)
        return warp.gpr[lane][src_enc & 0x3Fu];
    }
    if (src_enc < 0xC0u) {
        // 0x80..0xBF: FAU uniform word on fau_page (0..3)
        uint32_t idx = (static_cast<uint32_t>(fau_page & 3u) << 6) | (src_enc & 0x3Fu);
        return warp.fau_uniforms[idx];
    }
    if (src_enc < 0xE0u) {
        // 0xC0..0xDF: 32-entry small constant LUT
        return nterp_small_constant(src_enc & 0x1Fu, warp.gpu_arch);
    }
    // 0xE0..0xFF: FAU special 64-bit register (even=lo32, odd=hi32)
    uint8_t spec_idx = static_cast<uint8_t>((src_enc - 0xE0u) >> 1);
    bool hi = (src_enc & 1u) != 0;
    uint64_t val = read_fau_special64(warp, lane, fau_page & 3u, spec_idx, fault);
    return hi ? static_cast<uint32_t>(val >> 32) : static_cast<uint32_t>(val & 0xFFFFFFFFu);
}

uint64_t nterp_read_src64(const NterpWarpState& warp, uint8_t lane,
                          uint8_t src_enc, uint8_t fau_page,
                          NterpFault* fault) noexcept {
    if (fault) *fault = NTERP_FAULT_NONE;
    if (lane >= warp.num_lanes) {
        if (fault) *fault = NTERP_FAULT_DATA_INVALID;
        return 0;
    }
    if (src_enc < 0x80u) {
        uint8_t r = src_enc & 0x3Fu;
        uint32_t lo = warp.gpr[lane][r];
        uint32_t hi = (r + 1u < kNterpNumGprs) ? warp.gpr[lane][r + 1u] : 0u;
        return (static_cast<uint64_t>(hi) << 32) | lo;
    }
    if (src_enc < 0xC0u) {
        uint32_t idx = (static_cast<uint32_t>(fau_page & 3u) << 6) | (src_enc & 0x3Eu);
        uint32_t lo = warp.fau_uniforms[idx];
        uint32_t hi = warp.fau_uniforms[idx + 1u];
        return (static_cast<uint64_t>(hi) << 32) | lo;
    }
    if (src_enc < 0xE0u) {
        uint32_t lo = nterp_small_constant(src_enc & 0x1Fu, warp.gpu_arch);
        return static_cast<uint64_t>(lo);
    }
    uint8_t spec_idx = static_cast<uint8_t>((src_enc - 0xE0u) >> 1);
    return read_fau_special64(warp, lane, fau_page & 3u, spec_idx, fault);
}

float nterp_f16_to_f32(uint16_t h) noexcept {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Subnormal fp16 -> normalized fp32
            int e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0) {
            out = sign | 0x7F800000u; // +/-Inf
        } else {
            // Quiet NaN preserving payload
            out = sign | 0x7FC00000u | (mant << 13);
        }
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return bits_to_f32(out);
}

uint16_t nterp_f32_to_f16_rte(float f) noexcept {
    uint32_t bits = f32_to_bits(f);
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u); // Inf
        uint16_t qmant = static_cast<uint16_t>((mant >> 13) | 0x0200u);
        return static_cast<uint16_t>(sign | 0x7C00u | qmant);
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return sign; // Underflow -> signed zero
        uint32_t full_mant = mant | 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t rounded = full_mant >> shift;
        uint32_t rem = full_mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (rounded & 1u))) {
            rounded++;
        }
        return static_cast<uint16_t>(sign | rounded);
    }
    uint32_t rounded = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (rounded & 1u))) {
        rounded++;
        if (rounded == 0x0400u) {
            rounded = 0;
            new_exp++;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | rounded);
}

uint32_t nterp_stage_a_f32(uint32_t raw, uint8_t widen, bool do_abs, bool do_neg) noexcept {
    uint32_t bits = raw;
    if (widen == 1u) {
        bits = f32_to_bits(nterp_f16_to_f32(static_cast<uint16_t>(raw & 0xFFFFu)));
    } else if (widen == 2u) {
        bits = f32_to_bits(nterp_f16_to_f32(static_cast<uint16_t>((raw >> 16) & 0xFFFFu)));
    }
    if (do_abs) bits &= 0x7FFFFFFFu;
    if (do_neg) bits ^= 0x80000000u;
    return bits;
}

uint32_t nterp_stage_a_v2f16(uint32_t raw, uint8_t swz, bool do_abs, bool do_neg) noexcept {
    uint16_t h0 = static_cast<uint16_t>(raw & 0xFFFFu);
    uint16_t h1 = static_cast<uint16_t>((raw >> 16) & 0xFFFFu);
    uint16_t lo = h0, hi = h1;
    switch (swz & 3u) {
        case 0: lo = h0; hi = h0; break; // h00
        case 1: lo = h1; hi = h0; break; // h10
        case 2: lo = h0; hi = h1; break; // h01 (identity)
        case 3: lo = h1; hi = h1; break; // h11
    }
    if (do_abs) { lo &= 0x7FFFu; hi &= 0x7FFFu; }
    if (do_neg) { lo ^= 0x8000u; hi ^= 0x8000u; }
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

uint32_t nterp_stage_a_i32(uint32_t raw, uint8_t widen, bool is_signed, bool do_not) noexcept {
    uint32_t v = raw;
    switch (widen) {
        case 0: // none
        case 8: // w0
        case 9: // w1 (32-bit word identity)
            v = raw;
            break;
        case 2: { // h0
            uint16_t h = static_cast<uint16_t>(raw & 0xFFFFu);
            v = is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h)))
                          : static_cast<uint32_t>(h);
            break;
        }
        case 3: { // h1
            uint16_t h = static_cast<uint16_t>((raw >> 16) & 0xFFFFu);
            v = is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h)))
                          : static_cast<uint32_t>(h);
            break;
        }
        case 4: case 5: case 6: case 7: { // b0..b3
            uint8_t b = static_cast<uint8_t>((raw >> ((widen - 4u) * 8u)) & 0xFFu);
            v = is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b)))
                          : static_cast<uint32_t>(b);
            break;
        }
        default:
            v = raw;
            break;
    }
    return do_not ? ~v : v;
}

static inline uint16_t widen_byte_to_16(uint8_t b, bool is_signed) noexcept {
    return is_signed ? static_cast<uint16_t>(static_cast<int16_t>(static_cast<int8_t>(b)))
                     : static_cast<uint16_t>(b);
}

uint32_t nterp_stage_a_v2i16(uint32_t raw, uint8_t swz, bool is_signed, bool do_not) noexcept {
    uint16_t h0 = static_cast<uint16_t>(raw & 0xFFFFu);
    uint16_t h1 = static_cast<uint16_t>((raw >> 16) & 0xFFFFu);
    uint8_t b[4] = {
        static_cast<uint8_t>(raw & 0xFFu),
        static_cast<uint8_t>((raw >> 8) & 0xFFu),
        static_cast<uint8_t>((raw >> 16) & 0xFFu),
        static_cast<uint8_t>((raw >> 24) & 0xFFu),
    };
    uint16_t lo = h0, hi = h1;
    switch (swz) {
        case 0:  lo = h0; hi = h0; break; // h00
        case 1:  lo = h1; hi = h0; break; // h10
        case 2:  lo = h0; hi = h1; break; // h01
        case 3:  lo = h1; hi = h1; break; // h11
        case 4:  lo = widen_byte_to_16(b[0], is_signed); hi = widen_byte_to_16(b[0], is_signed); break; // b00
        case 5:  lo = widen_byte_to_16(b[2], is_signed); hi = widen_byte_to_16(b[0], is_signed); break; // b20
        case 6:  lo = widen_byte_to_16(b[0], is_signed); hi = widen_byte_to_16(b[2], is_signed); break; // b02
        case 7:  lo = widen_byte_to_16(b[2], is_signed); hi = widen_byte_to_16(b[2], is_signed); break; // b22
        case 8:  lo = widen_byte_to_16(b[1], is_signed); hi = widen_byte_to_16(b[1], is_signed); break; // b11
        case 9:  lo = widen_byte_to_16(b[3], is_signed); hi = widen_byte_to_16(b[1], is_signed); break; // b31
        case 10: lo = widen_byte_to_16(b[1], is_signed); hi = widen_byte_to_16(b[3], is_signed); break; // b13
        case 11: lo = widen_byte_to_16(b[3], is_signed); hi = widen_byte_to_16(b[3], is_signed); break; // b33
        case 12: lo = widen_byte_to_16(b[0], is_signed); hi = widen_byte_to_16(b[1], is_signed); break; // b01
        case 13: lo = widen_byte_to_16(b[2], is_signed); hi = widen_byte_to_16(b[3], is_signed); break; // b23
        default: break;
    }
    uint32_t out = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    return do_not ? ~out : out;
}

uint32_t nterp_stage_a_v4i8(uint32_t raw, uint8_t swz, bool do_not) noexcept {
    static constexpr uint8_t kPerm[12][4] = {
        {0, 1, 2, 3}, //  0: b0123
        {3, 2, 1, 0}, //  1: b3210
        {0, 1, 0, 1}, //  2: b0101
        {2, 3, 2, 3}, //  3: b2323
        {0, 0, 0, 0}, //  4: b0000
        {1, 1, 1, 1}, //  5: b1111
        {2, 2, 2, 2}, //  6: b2222
        {3, 3, 3, 3}, //  7: b3333
        {2, 3, 0, 1}, //  8: b2301
        {1, 0, 3, 2}, //  9: b1032
        {0, 0, 1, 1}, // 10: b0011
        {2, 2, 3, 3}, // 11: b2233
    };
    uint8_t idx = (swz < 12u) ? swz : 0u;
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t b = (raw >> (kPerm[idx][i] * 8u)) & 0xFFu;
        out |= (b << (i * 8));
    }
    return do_not ? ~out : out;
}

uint16_t nterp_stage_a_swiz8_2(uint32_t raw, uint8_t swz) noexcept {
    // swiz8_2_full_m: 0=b00, 1=b10, 2=b20, 3=b30, 4=b01, ..., 8=b02, ..., 15=b33
    // low byte = b[swz & 3], high byte = b[(swz >> 2) & 3]
    uint8_t lo = static_cast<uint8_t>((raw >> ((swz & 3u) * 8u)) & 0xFFu);
    uint8_t hi = static_cast<uint8_t>((raw >> (((swz >> 2) & 3u) * 8u)) & 0xFFu);
    return static_cast<uint16_t>(lo | (static_cast<uint16_t>(hi) << 8));
}

void nterp_stage_c_write32(NterpWarpState& warp, uint8_t lane, uint8_t dst_reg,
                           uint32_t result, NterpDestKind dest_kind,
                           uint8_t dest_width) noexcept {
    if (lane >= warp.num_lanes || dst_reg >= kNterpNumGprs) return;
    if (dest_kind == NTERP_DEST_NONE) return;

    uint32_t& dst = warp.gpr[lane][dst_reg];
    if (dest_kind == NTERP_DEST_PACKED_V2_MASK) {
        // NEW-1: Packed 2x16-bit vector lane write-mask.
        // dest_width: 1=h0 (write lane 0, preserve lane 1),
        //             2=h1 (write lane 1 from result[31:16], preserve lane 0),
        //             3=none (write both lanes).
        if (dest_width == 1u) {
            dst = (dst & 0xFFFF0000u) | (result & 0x0000FFFFu);
        } else if (dest_width == 2u) {
            dst = (dst & 0x0000FFFFu) | (result & 0xFFFF0000u);
        } else {
            dst = result;
        }
        return;
    }

    if (dest_kind == NTERP_DEST_SCALAR_H1) {
        // NEW-1 contrast: Scalar 16-bit / narrowed destination.
        // dest_width: 0=h01 (replicate result[15:0] to both halves),
        //             1=h0  (write result[15:0] to dst[15:0], preserve dst[31:16]),
        //             2=h1  (shift result[15:0] into dst[31:16], preserve dst[15:0]),
        //             3=none (write full 32-bit result).
        uint32_t lo16 = result & 0xFFFFu;
        if (dest_width == 0u) {
            dst = lo16 | (lo16 << 16);
        } else if (dest_width == 1u) {
            dst = (dst & 0xFFFF0000u) | lo16;
        } else if (dest_width == 2u) {
            dst = (dst & 0x0000FFFFu) | (lo16 << 16);
        } else {
            dst = result;
        }
        return;
    }

    if (dest_kind == NTERP_DEST_STAGING) {
        dst = result;
        return;
    }

    // NTERP_DEST_FULL32 (with optional dest_width_narrow_m for f32->f16 narrowing):
    // dest_width == 3 (none) writes full 32 bits; 0/1/2 narrow f32 result to fp16.
    if (dest_width == 3u) {
        dst = result;
    } else {
        uint16_t h = nterp_f32_to_f16_rte(bits_to_f32(result));
        uint32_t hu = static_cast<uint32_t>(h);
        if (dest_width == 0u) {
            dst = hu | (hu << 16); // h01
        } else if (dest_width == 1u) {
            dst = (dst & 0xFFFF0000u) | hu; // h0
        } else if (dest_width == 2u) {
            dst = (dst & 0x0000FFFFu) | (hu << 16); // h1
        }
    }
}

void nterp_stage_c_write64(NterpWarpState& warp, uint8_t lane, uint8_t dst_reg,
                           uint64_t result) noexcept {
    if (lane >= warp.num_lanes || dst_reg >= kNterpNumGprs) return;
    warp.gpr[lane][dst_reg] = static_cast<uint32_t>(result & 0xFFFFFFFFu);
    if (dst_reg + 1u < kNterpNumGprs) {
        warp.gpr[lane][dst_reg + 1u] = static_cast<uint32_t>(result >> 32);
    }
}

void nterp_stage_c_write_byte(NterpWarpState& warp, uint8_t lane, uint8_t dst_reg,
                              uint8_t byte_val, uint8_t byte_lane) noexcept {
    if (lane >= warp.num_lanes || dst_reg >= kNterpNumGprs) return;
    uint32_t shift = (byte_lane & 3u) * 8u;
    uint32_t mask = ~(0xFFu << shift);
    warp.gpr[lane][dst_reg] = (warp.gpr[lane][dst_reg] & mask) | (static_cast<uint32_t>(byte_val) << shift);
}

} // namespace nterp

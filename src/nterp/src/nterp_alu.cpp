#include "nterp/nterp_alu.h"
#include "nterp/nterp_warp.h"

#include <algorithm>
#include <cstring>

namespace nterp {

static inline float u2f(uint32_t u) noexcept {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint32_t alu_iadd_v2i16(uint32_t a, uint32_t b, bool saturate, bool is_signed) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 2; ++i) {
        uint16_t la = static_cast<uint16_t>((a >> (i * 16)) & 0xFFFFu);
        uint16_t lb = static_cast<uint16_t>((b >> (i * 16)) & 0xFFFFu);
        uint16_t res = 0;
        if (!saturate) {
            res = static_cast<uint16_t>(la + lb);
        } else if (is_signed) {
            int32_t s = static_cast<int32_t>(static_cast<int16_t>(la)) +
                        static_cast<int32_t>(static_cast<int16_t>(lb));
            res = static_cast<uint16_t>(static_cast<int16_t>(std::clamp(s, -32768, 32767)));
        } else {
            uint32_t u = static_cast<uint32_t>(la) + static_cast<uint32_t>(lb);
            res = static_cast<uint16_t>(u > 0xFFFFu ? 0xFFFFu : u);
        }
        out |= static_cast<uint32_t>(res) << (i * 16);
    }
    return out;
}

uint32_t alu_iadd_v4i8(uint32_t a, uint32_t b, bool saturate, bool is_signed) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint8_t la = static_cast<uint8_t>((a >> (i * 8)) & 0xFFu);
        uint8_t lb = static_cast<uint8_t>((b >> (i * 8)) & 0xFFu);
        uint8_t res = 0;
        if (!saturate) {
            res = static_cast<uint8_t>(la + lb);
        } else if (is_signed) {
            int32_t s = static_cast<int32_t>(static_cast<int8_t>(la)) +
                        static_cast<int32_t>(static_cast<int8_t>(lb));
            res = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(s, -128, 127)));
        } else {
            uint32_t u = static_cast<uint32_t>(la) + static_cast<uint32_t>(lb);
            res = static_cast<uint8_t>(u > 0xFFu ? 0xFFu : u);
        }
        out |= static_cast<uint32_t>(res) << (i * 8);
    }
    return out;
}

uint32_t alu_isub_v2i16(uint32_t a, uint32_t b, bool saturate, bool is_signed) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 2; ++i) {
        uint16_t la = static_cast<uint16_t>((a >> (i * 16)) & 0xFFFFu);
        uint16_t lb = static_cast<uint16_t>((b >> (i * 16)) & 0xFFFFu);
        uint16_t res = 0;
        if (!saturate) {
            res = static_cast<uint16_t>(la - lb);
        } else if (is_signed) {
            int32_t s = static_cast<int32_t>(static_cast<int16_t>(la)) -
                        static_cast<int32_t>(static_cast<int16_t>(lb));
            res = static_cast<uint16_t>(static_cast<int16_t>(std::clamp(s, -32768, 32767)));
        } else {
            res = (la >= lb) ? static_cast<uint16_t>(la - lb) : 0u;
        }
        out |= static_cast<uint32_t>(res) << (i * 16);
    }
    return out;
}

uint32_t alu_isub_v4i8(uint32_t a, uint32_t b, bool saturate, bool is_signed) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint8_t la = static_cast<uint8_t>((a >> (i * 8)) & 0xFFu);
        uint8_t lb = static_cast<uint8_t>((b >> (i * 8)) & 0xFFu);
        uint8_t res = 0;
        if (!saturate) {
            res = static_cast<uint8_t>(la - lb);
        } else if (is_signed) {
            int32_t s = static_cast<int32_t>(static_cast<int8_t>(la)) -
                        static_cast<int32_t>(static_cast<int8_t>(lb));
            res = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(s, -128, 127)));
        } else {
            res = (la >= lb) ? static_cast<uint8_t>(la - lb) : 0u;
        }
        out |= static_cast<uint32_t>(res) << (i * 8);
    }
    return out;
}

uint32_t alu_hadd_v2i16(uint32_t a, uint32_t b, bool is_signed, bool round_up) noexcept {
    uint32_t out = 0;
    int32_t bias = round_up ? 1 : 0;
    for (int i = 0; i < 2; ++i) {
        uint16_t la = static_cast<uint16_t>((a >> (i * 16)) & 0xFFFFu);
        uint16_t lb = static_cast<uint16_t>((b >> (i * 16)) & 0xFFFFu);
        uint16_t res = 0;
        if (is_signed) {
            int32_t s = static_cast<int32_t>(static_cast<int16_t>(la)) +
                        static_cast<int32_t>(static_cast<int16_t>(lb)) + bias;
            res = static_cast<uint16_t>(static_cast<int16_t>(s >> 1));
        } else {
            uint32_t u = static_cast<uint32_t>(la) + static_cast<uint32_t>(lb) + static_cast<uint32_t>(bias);
            res = static_cast<uint16_t>(u >> 1);
        }
        out |= static_cast<uint32_t>(res) << (i * 16);
    }
    return out;
}

uint32_t alu_hadd_v4i8(uint32_t a, uint32_t b, bool is_signed, bool round_up) noexcept {
    uint32_t out = 0;
    int32_t bias = round_up ? 1 : 0;
    for (int i = 0; i < 4; ++i) {
        uint8_t la = static_cast<uint8_t>((a >> (i * 8)) & 0xFFu);
        uint8_t lb = static_cast<uint8_t>((b >> (i * 8)) & 0xFFu);
        uint8_t res = 0;
        if (is_signed) {
            int32_t s = static_cast<int32_t>(static_cast<int8_t>(la)) +
                        static_cast<int32_t>(static_cast<int8_t>(lb)) + bias;
            res = static_cast<uint8_t>(static_cast<int8_t>(s >> 1));
        } else {
            uint32_t u = static_cast<uint32_t>(la) + static_cast<uint32_t>(lb) + static_cast<uint32_t>(bias);
            res = static_cast<uint8_t>(u >> 1);
        }
        out |= static_cast<uint32_t>(res) << (i * 8);
    }
    return out;
}

uint32_t alu_iabs_i32(uint32_t a) noexcept {
    int32_t s = static_cast<int32_t>(a);
    return (s < 0) ? static_cast<uint32_t>(0u - a) : a;
}

uint32_t alu_iabs_v2i16(uint32_t a) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 2; ++i) {
        uint16_t u = static_cast<uint16_t>((a >> (i * 16)) & 0xFFFFu);
        int16_t s = static_cast<int16_t>(u);
        uint16_t r = (s < 0) ? static_cast<uint16_t>(0u - u) : u;
        out |= static_cast<uint32_t>(r) << (i * 16);
    }
    return out;
}

uint32_t alu_iabs_v4i8(uint32_t a) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint8_t u = static_cast<uint8_t>((a >> (i * 8)) & 0xFFu);
        int8_t s = static_cast<int8_t>(u);
        uint8_t r = (s < 0) ? static_cast<uint8_t>(0u - u) : u;
        out |= static_cast<uint32_t>(r) << (i * 8);
    }
    return out;
}

uint32_t alu_clz_u32(uint32_t a) noexcept {
    return (a == 0u) ? 32u : static_cast<uint32_t>(__builtin_clz(a));
}

uint32_t alu_clz_v2u16(uint32_t a) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 2; ++i) {
        uint16_t u = static_cast<uint16_t>((a >> (i * 16)) & 0xFFFFu);
        uint16_t c = (u == 0u) ? 16u : static_cast<uint16_t>(__builtin_clz(static_cast<uint32_t>(u)) - 16);
        out |= static_cast<uint32_t>(c) << (i * 16);
    }
    return out;
}

uint32_t alu_clz_v4u8(uint32_t a) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint8_t u = static_cast<uint8_t>((a >> (i * 8)) & 0xFFu);
        uint8_t c = (u == 0u) ? 8u : static_cast<uint8_t>(__builtin_clz(static_cast<uint32_t>(u)) - 24);
        out |= static_cast<uint32_t>(c) << (i * 8);
    }
    return out;
}

uint32_t alu_lshift_i32(uint32_t a, uint32_t amt, bool modulo) noexcept {
    if (modulo) return a << (amt & 31u);
    return (amt >= 32u) ? 0u : (a << amt);
}

uint32_t alu_rshift_i32(uint32_t a, uint32_t amt, bool modulo) noexcept {
    if (modulo) return a >> (amt & 31u);
    return (amt >= 32u) ? 0u : (a >> amt);
}

uint32_t alu_arshift_i32(uint32_t a, uint32_t amt, bool modulo) noexcept {
    int32_t s = static_cast<int32_t>(a);
    if (modulo) return static_cast<uint32_t>(s >> (amt & 31u));
    return (amt >= 32u) ? (s < 0 ? 0xFFFFFFFFu : 0u) : static_cast<uint32_t>(s >> amt);
}

uint32_t alu_lshift_v2i16(uint32_t a, uint32_t amt, bool modulo) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 2; ++i) {
        uint16_t la = static_cast<uint16_t>((a >> (i * 16)) & 0xFFFFu);
        uint32_t sh = (amt >> (i * 16)) & 0xFFu;
        uint16_t r = modulo ? static_cast<uint16_t>(la << (sh & 15u))
                            : (sh >= 16u ? 0u : static_cast<uint16_t>(la << sh));
        out |= static_cast<uint32_t>(r) << (i * 16);
    }
    return out;
}

uint32_t alu_rshift_v2i16(uint32_t a, uint32_t amt, bool modulo) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 2; ++i) {
        uint16_t la = static_cast<uint16_t>((a >> (i * 16)) & 0xFFFFu);
        uint32_t sh = (amt >> (i * 16)) & 0xFFu;
        uint16_t r = modulo ? static_cast<uint16_t>(la >> (sh & 15u))
                            : (sh >= 16u ? 0u : static_cast<uint16_t>(la >> sh));
        out |= static_cast<uint32_t>(r) << (i * 16);
    }
    return out;
}

uint32_t alu_arshift_v2i16(uint32_t a, uint32_t amt, bool modulo) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 2; ++i) {
        int16_t la = static_cast<int16_t>((a >> (i * 16)) & 0xFFFFu);
        uint32_t sh = (amt >> (i * 16)) & 0xFFu;
        uint16_t r = modulo ? static_cast<uint16_t>(la >> (sh & 15u))
                            : (sh >= 16u ? (la < 0 ? 0xFFFFu : 0u) : static_cast<uint16_t>(la >> sh));
        out |= static_cast<uint32_t>(r) << (i * 16);
    }
    return out;
}

uint32_t alu_lshift_v4i8(uint32_t a, uint32_t amt, bool modulo) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint8_t la = static_cast<uint8_t>((a >> (i * 8)) & 0xFFu);
        uint32_t sh = (amt >> (i * 8)) & 0xFFu;
        uint8_t r = modulo ? static_cast<uint8_t>(la << (sh & 7u))
                           : (sh >= 8u ? 0u : static_cast<uint8_t>(la << sh));
        out |= static_cast<uint32_t>(r) << (i * 8);
    }
    return out;
}

uint32_t alu_rshift_v4i8(uint32_t a, uint32_t amt, bool modulo) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint8_t la = static_cast<uint8_t>((a >> (i * 8)) & 0xFFu);
        uint32_t sh = (amt >> (i * 8)) & 0xFFu;
        uint8_t r = modulo ? static_cast<uint8_t>(la >> (sh & 7u))
                           : (sh >= 8u ? 0u : static_cast<uint8_t>(la >> sh));
        out |= static_cast<uint32_t>(r) << (i * 8);
    }
    return out;
}

uint32_t alu_arshift_v4i8(uint32_t a, uint32_t amt, bool modulo) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        int8_t la = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
        uint32_t sh = (amt >> (i * 8)) & 0xFFu;
        uint8_t r = modulo ? static_cast<uint8_t>(la >> (sh & 7u))
                           : (sh >= 8u ? (la < 0 ? 0xFFu : 0u) : static_cast<uint8_t>(la >> sh));
        out |= static_cast<uint32_t>(r) << (i * 8);
    }
    return out;
}

uint32_t alu_idpadd(uint32_t a, uint32_t b, uint32_t acc, bool a_signed, bool b_signed) noexcept {
    int32_t sum = static_cast<int32_t>(acc);
    for (int i = 0; i < 4; ++i) {
        uint8_t ba = static_cast<uint8_t>((a >> (i * 8)) & 0xFFu);
        uint8_t bb = static_cast<uint8_t>((b >> (i * 8)) & 0xFFu);
        int32_t va = a_signed ? static_cast<int32_t>(static_cast<int8_t>(ba)) : static_cast<int32_t>(ba);
        int32_t vb = b_signed ? static_cast<int32_t>(static_cast<int8_t>(bb)) : static_cast<int32_t>(bb);
        sum += va * vb;
    }
    return static_cast<uint32_t>(sum);
}

uint32_t alu_mux_i32(uint32_t a, uint32_t b, uint32_t sel, NterpMuxf muxf) noexcept {
    // Valhall MUX(a, b, sel): selects 'a' when condition on 'sel' is TRUE, else 'b'.
    switch (muxf) {
        case NTERP_MUX_NEG:      return (sel & 0x80000000u) ? a : b;
        case NTERP_MUX_INT_ZERO: return (sel == 0u) ? a : b;
        case NTERP_MUX_FP_ZERO:  return ((sel & 0x7FFFFFFFu) == 0u) ? a : b;
        case NTERP_MUX_BIT:      return (a & sel) | (b & ~sel);
    }
    return b;
}

uint32_t alu_mux_v2i16(uint32_t a, uint32_t b, uint32_t sel, NterpMuxf muxf) noexcept {
    if (muxf == NTERP_MUX_BIT) return (a & sel) | (b & ~sel);
    uint32_t out = 0;
    for (int i = 0; i < 2; ++i) {
        uint16_t la = static_cast<uint16_t>((a >> (i * 16)) & 0xFFFFu);
        uint16_t lb = static_cast<uint16_t>((b >> (i * 16)) & 0xFFFFu);
        uint16_t ls = static_cast<uint16_t>((sel >> (i * 16)) & 0xFFFFu);
        bool cond = false;
        if (muxf == NTERP_MUX_NEG)      cond = (ls & 0x8000u) != 0;
        if (muxf == NTERP_MUX_INT_ZERO) cond = (ls == 0u);
        if (muxf == NTERP_MUX_FP_ZERO)  cond = ((ls & 0x7FFFu) == 0u);
        out |= static_cast<uint32_t>(cond ? la : lb) << (i * 16);
    }
    return out;
}

bool alu_icmp_i32(uint32_t a, uint32_t b, NterpCmpf cmpf, bool is_signed) noexcept {
    if (is_signed) {
        int32_t sa = static_cast<int32_t>(a);
        int32_t sb = static_cast<int32_t>(b);
        switch (cmpf) {
            case NTERP_CMP_EQ: return sa == sb;
            case NTERP_CMP_GT: return sa > sb;
            case NTERP_CMP_GE: return sa >= sb;
            case NTERP_CMP_NE: return sa != sb;
            case NTERP_CMP_LT: return sa < sb;
            case NTERP_CMP_LE: return sa <= sb;
            case NTERP_CMP_GTLT: return sa != sb;
            case NTERP_CMP_TOTAL: return true;
        }
    } else {
        switch (cmpf) {
            case NTERP_CMP_EQ: return a == b;
            case NTERP_CMP_GT: return a > b;
            case NTERP_CMP_GE: return a >= b;
            case NTERP_CMP_NE: return a != b;
            case NTERP_CMP_LT: return a < b;
            case NTERP_CMP_LE: return a <= b;
            case NTERP_CMP_GTLT: return a != b;
            case NTERP_CMP_TOTAL: return true;
        }
    }
    return false;
}

bool alu_fcmp_f32(uint32_t a, uint32_t b, NterpCmpf cmpf) noexcept {
    bool na = (a & 0x7FFFFFFFu) > 0x7F800000u;
    bool nb = (b & 0x7FFFFFFFu) > 0x7F800000u;
    if (cmpf == NTERP_CMP_TOTAL) {
        uint32_t ka = (a & 0x80000000u) ? ~a : (a ^ 0x80000000u);
        uint32_t kb = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
        return ka <= kb;
    }
    if (na || nb) {
        return cmpf == NTERP_CMP_NE;
    }
    float fa = u2f(a), fb = u2f(b);
    switch (cmpf) {
        case NTERP_CMP_EQ:   return fa == fb;
        case NTERP_CMP_GT:   return fa > fb;
        case NTERP_CMP_GE:   return fa >= fb;
        case NTERP_CMP_NE:   return fa != fb;
        case NTERP_CMP_LT:   return fa < fb;
        case NTERP_CMP_LE:   return fa <= fb;
        case NTERP_CMP_GTLT: return (fa > fb) || (fa < fb);
        case NTERP_CMP_TOTAL: return true;
    }
    return false;
}

uint32_t alu_csel_i32(uint32_t a, uint32_t b, uint32_t t_val, uint32_t f_val,
                      NterpCmpf cmpf, bool is_signed) noexcept {
    return alu_icmp_i32(a, b, cmpf, is_signed) ? t_val : f_val;
}

uint32_t alu_mkvec_v2i8(uint32_t src0, uint8_t swz0, uint32_t src1, uint8_t swz1) noexcept {
    // D-18: Each source selects 2 bytes via swiz8_2_full_m (e.g. b01=4, b02=8)
    uint16_t lo = nterp_stage_a_swiz8_2(src0, swz0);
    uint16_t hi = nterp_stage_a_swiz8_2(src1, swz1);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

} // namespace nterp

#pragma once
#include <cstdint>

namespace nterp {

// Valhall comparison condition codes (cmpf_m)
enum NterpCmpf : uint8_t {
    NTERP_CMP_EQ    = 0,
    NTERP_CMP_GT    = 1,
    NTERP_CMP_GE    = 2,
    NTERP_CMP_NE    = 3,
    NTERP_CMP_LT    = 4,
    NTERP_CMP_LE    = 5,
    NTERP_CMP_GTLT  = 6,
    NTERP_CMP_TOTAL = 7,
};

// Valhall MUX condition codes (mux_cmpf_m; default = int_zero = 1)
enum NterpMuxf : uint8_t {
    NTERP_MUX_NEG      = 0,
    NTERP_MUX_INT_ZERO = 1,
    NTERP_MUX_FP_ZERO  = 2,
    NTERP_MUX_BIT      = 3,
};

// Lane-isolated SWAR arithmetic (zero cross-lane carry/borrow)
uint32_t alu_iadd_v2i16(uint32_t a, uint32_t b, bool saturate = false, bool is_signed = false) noexcept;
uint32_t alu_iadd_v4i8(uint32_t a, uint32_t b, bool saturate = false, bool is_signed = false) noexcept;
uint32_t alu_isub_v2i16(uint32_t a, uint32_t b, bool saturate = false, bool is_signed = false) noexcept;
uint32_t alu_isub_v4i8(uint32_t a, uint32_t b, bool saturate = false, bool is_signed = false) noexcept;
uint32_t alu_hadd_v2i16(uint32_t a, uint32_t b, bool is_signed, bool round_up) noexcept;
uint32_t alu_hadd_v4i8(uint32_t a, uint32_t b, bool is_signed, bool round_up) noexcept;
uint32_t alu_iabs_i32(uint32_t a) noexcept;
uint32_t alu_iabs_v2i16(uint32_t a) noexcept;
uint32_t alu_iabs_v4i8(uint32_t a) noexcept;
uint32_t alu_clz_u32(uint32_t a) noexcept;
uint32_t alu_clz_v2u16(uint32_t a) noexcept;
uint32_t alu_clz_v4u8(uint32_t a) noexcept;

// Modulo vs saturating shifts (i32, v2i16, v4i8)
uint32_t alu_lshift_i32(uint32_t a, uint32_t amt, bool modulo = false) noexcept;
uint32_t alu_rshift_i32(uint32_t a, uint32_t amt, bool modulo = false) noexcept;
uint32_t alu_arshift_i32(uint32_t a, uint32_t amt, bool modulo = false) noexcept;
uint32_t alu_lshift_v2i16(uint32_t a, uint32_t amt, bool modulo = false) noexcept;
uint32_t alu_rshift_v2i16(uint32_t a, uint32_t amt, bool modulo = false) noexcept;
uint32_t alu_arshift_v2i16(uint32_t a, uint32_t amt, bool modulo = false) noexcept;
uint32_t alu_lshift_v4i8(uint32_t a, uint32_t amt, bool modulo = false) noexcept;
uint32_t alu_rshift_v4i8(uint32_t a, uint32_t amt, bool modulo = false) noexcept;
uint32_t alu_arshift_v4i8(uint32_t a, uint32_t amt, bool modulo = false) noexcept;

// IDPADD (4x8-bit dot product accumulate)
uint32_t alu_idpadd(uint32_t a, uint32_t b, uint32_t acc, bool a_signed, bool b_signed) noexcept;

// MUX (default muxf = NTERP_MUX_INT_ZERO)
uint32_t alu_mux_i32(uint32_t a, uint32_t b, uint32_t sel, NterpMuxf muxf = NTERP_MUX_INT_ZERO) noexcept;
uint32_t alu_mux_v2i16(uint32_t a, uint32_t b, uint32_t sel, NterpMuxf muxf = NTERP_MUX_INT_ZERO) noexcept;

// ICMP / FCMP / CSEL / MKVEC.v2i8
bool     alu_icmp_i32(uint32_t a, uint32_t b, NterpCmpf cmpf, bool is_signed) noexcept;
bool     alu_fcmp_f32(uint32_t a, uint32_t b, NterpCmpf cmpf) noexcept;
uint32_t alu_csel_i32(uint32_t a, uint32_t b, uint32_t t_val, uint32_t f_val,
                      NterpCmpf cmpf, bool is_signed) noexcept;
uint32_t alu_mkvec_v2i8(uint32_t src0, uint8_t swz0, uint32_t src1, uint8_t swz1) noexcept;

} // namespace nterp

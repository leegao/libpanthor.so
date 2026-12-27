#pragma once
#include <cstdint>

namespace nterp {

// Rounding modes matching Valhall round_extended_m:
// 0=rte (none), 1=rtp (round_up), 2=rtn (round_down), 3=rtz (round_zero), 4=rna (round_na)
enum NterpRoundMode : uint8_t {
    NTERP_ROUND_RTE = 0,
    NTERP_ROUND_RTP = 1,
    NTERP_ROUND_RTN = 2,
    NTERP_ROUND_RTZ = 3,
    NTERP_ROUND_RNA = 4,
};

// Clamp modes matching Valhall clamp_m:
enum NterpClampMode : uint8_t {
    NTERP_CLAMP_NONE  = 0,
    NTERP_CLAMP_0_INF = 1,
    NTERP_CLAMP_M1_1  = 2,
    NTERP_CLAMP_0_1   = 3,
};

// RSCALE special modes matching fma_rscale_special_32_m:
enum NterpRscaleSpecial : uint8_t {
    NTERP_RSCALE_NONE  = 0,
    NTERP_RSCALE_N     = 1,
    NTERP_RSCALE_LEFT  = 2,
    NTERP_RSCALE_N_ADD = 3,
};

// FREXP special modes matching frexp_special_m:
enum NterpFrexpSpecial : uint8_t {
    NTERP_FREXP_NONE = 0,
    NTERP_FREXP_SQRT = 1,
    NTERP_FREXP_LOG  = 2,
};

// LDEXP inf modes matching ldexp_inf_m:
enum NterpLdexpInf : uint8_t {
    NTERP_LDEXP_NONE = 0,
    NTERP_LDEXP_INF  = 1,
    NTERP_LDEXP_INF0 = 2,
};

// Flush subnormals to signed zero
uint32_t sf32_ftz(uint32_t x) noexcept;
uint16_t sf16_ftz(uint16_t x) noexcept;

// Arm DDK _mali_min_sf32 / _mali_max_sf32 / nan_propagate (total order: -0.0 < +0.0)
uint32_t sf32_min(uint32_t a, uint32_t b, bool nan_propagate = false) noexcept;
uint32_t sf32_max(uint32_t a, uint32_t b, bool nan_propagate = false) noexcept;
uint16_t sf16_min(uint16_t a, uint16_t b, bool nan_propagate = false) noexcept;
uint16_t sf16_max(uint16_t a, uint16_t b, bool nan_propagate = false) noexcept;

// Arm DDK clamps (_mali_clamp1_sf32, clamp_0_inf, clamp_0_1)
uint32_t sf32_clamp(uint32_t x, NterpClampMode mode) noexcept;
uint16_t sf16_clamp(uint16_t x, NterpClampMode mode) noexcept;
uint16_t sf16_add(uint16_t a, uint16_t b) noexcept;
uint16_t sf16_mul(uint16_t a, uint16_t b) noexcept;
uint16_t sf16_fma(uint16_t a, uint16_t b, uint16_t c) noexcept;

// Arm DDK _mali_fma*_po2_scale_sf32 / FADD_RSCALE / FMUL_RSCALE / FADD_LSCALE
uint32_t sf32_fma_rscale(uint32_t a, uint32_t b, uint32_t c, int32_t exp,
                         NterpRscaleSpecial special = NTERP_RSCALE_NONE,
                         NterpRoundMode rmode = NTERP_ROUND_RTE) noexcept;
uint32_t sf32_fadd_rscale(uint32_t a, uint32_t b, int32_t exp,
                          NterpRscaleSpecial special = NTERP_RSCALE_NONE,
                          NterpRoundMode rmode = NTERP_ROUND_RTE) noexcept;
uint32_t sf32_fmul_rscale(uint32_t a, uint32_t b, int32_t exp,
                          NterpRscaleSpecial special = NTERP_RSCALE_NONE,
                          NterpRoundMode rmode = NTERP_ROUND_RTE) noexcept;
uint32_t sf32_fadd_lscale(uint32_t a, uint32_t b, int32_t exp,
                          NterpRoundMode rmode = NTERP_ROUND_RTE) noexcept;
uint32_t sf32_fadd_lscale_log(uint32_t a, uint32_t b,
                              NterpRoundMode rmode = NTERP_ROUND_RTE) noexcept;

// Arm DDK _mali_frexpe_* / _mali_frexpm_* (none, .sqrt, .log)
int32_t  sf32_frexpe(uint32_t x, NterpFrexpSpecial special = NTERP_FREXP_NONE) noexcept;
uint32_t sf32_frexpm(uint32_t x, NterpFrexpSpecial special = NTERP_FREXP_NONE) noexcept;
int16_t  sf16_frexpe(uint16_t x, NterpFrexpSpecial special = NTERP_FREXP_NONE) noexcept;
uint16_t sf16_frexpm(uint16_t x, NterpFrexpSpecial special = NTERP_FREXP_NONE) noexcept;

// Arm DDK _mali_ldexp_sf32 / _mali_ldexp_inf_sf32 / _mali_ldexp_inf0_sf32 / sf16
uint32_t sf32_ldexp(uint32_t x, int32_t exp,
                    NterpLdexpInf inf_mode = NTERP_LDEXP_NONE,
                    NterpRoundMode rmode = NTERP_ROUND_RTE) noexcept;
uint16_t sf16_ldexp(uint16_t x, int32_t exp,
                    NterpLdexpInf inf_mode = NTERP_LDEXP_NONE) noexcept;

// FROUND / FLUSH / FPCLASS / F32<->S32/U32
uint32_t sf32_fround(uint32_t x, NterpRoundMode rmode) noexcept;
uint32_t sf32_flush(uint32_t x, bool ftz, bool flush_inf, uint8_t flush_nan_mode) noexcept;
uint32_t sf32_fpclass(uint32_t x) noexcept;
int32_t  sf32_to_s32(uint32_t x, NterpRoundMode rmode = NTERP_ROUND_RTZ) noexcept;
uint32_t sf32_to_u32(uint32_t x, NterpRoundMode rmode = NTERP_ROUND_RTZ) noexcept;

// SFU (FRCP/FRSQ flush subnormals on both input and output)
uint32_t sf32_frcp(uint32_t x) noexcept;
uint32_t sf32_frsq(uint32_t x) noexcept;
uint32_t sf32_frsq_approx(uint32_t x) noexcept;
uint32_t sf32_fexp(uint32_t x) noexcept;
uint32_t sf32_fexp_q824(uint32_t q824_bits) noexcept;
uint32_t sf32_flogd(uint32_t x) noexcept;
uint32_t sf32_fsin_table(uint32_t x, bool offset = false) noexcept;
uint32_t sf32_fcos_table(uint32_t x, bool offset = false) noexcept;
uint32_t sf32_fsincos(uint32_t x, bool is_sin) noexcept;
uint32_t sf32_fsincos_offset(uint32_t x) noexcept;

// Cube map helpers
uint32_t sf32_cubeface1(uint32_t x, uint32_t y, uint32_t z) noexcept;
uint32_t sf32_cubeface2(uint32_t x, uint32_t y, uint32_t z) noexcept;
uint32_t sf32_cube_ssel(uint32_t x, uint32_t y, uint32_t face) noexcept;
uint32_t sf32_cube_tsel(uint32_t x, uint32_t y, uint32_t face) noexcept;

} // namespace nterp

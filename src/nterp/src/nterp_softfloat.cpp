#include "nterp/nterp_softfloat.h"
#include "nterp/nterp_warp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace nterp {

static inline float u2f(uint32_t u) noexcept {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t f2u(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline bool f32_is_nan(uint32_t u) noexcept {
    return (u & 0x7FFFFFFFu) > 0x7F800000u;
}

static inline bool f32_is_inf(uint32_t u) noexcept {
    return (u & 0x7FFFFFFFu) == 0x7F800000u;
}

static inline bool f32_is_zero(uint32_t u) noexcept {
    return (u & 0x7FFFFFFFu) == 0u;
}

static inline bool f32_is_subnormal(uint32_t u) noexcept {
    return ((u & 0x7F800000u) == 0u) && ((u & 0x007FFFFFu) != 0u);
}

static inline bool f16_is_nan(uint16_t h) noexcept {
    return (h & 0x7FFFu) > 0x7C00u;
}

// Total-order key: maps IEEE-754 sign-magnitude to strictly monotonic uint32_t
// so -Inf < -1.0 < -0.0 (0x7FFFFFFF) < +0.0 (0x80000000) < +1.0 < +Inf.
static inline uint32_t f32_total_order_key(uint32_t u) noexcept {
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static inline uint16_t f16_total_order_key(uint16_t h) noexcept {
    return static_cast<uint16_t>((h & 0x8000u) ? static_cast<uint16_t>(~h) : static_cast<uint16_t>(h ^ 0x8000u));
}

static inline uint32_t f64_to_f32_round(double d, NterpRoundMode rmode) noexcept {
    if (std::isnan(d)) return 0x7FC00000u;
    if (std::isinf(d)) return std::signbit(d) ? 0xFF800000u : 0x7F800000u;
    if (d == 0.0) return std::signbit(d) ? 0x80000000u : 0x00000000u;

    if (rmode == NTERP_ROUND_RTE) {
        return f2u(static_cast<float>(d));
    }
    // Software directional rounding from exact double to float
    float f = static_cast<float>(d);
    double back = static_cast<double>(f);
    if (back == d) return f2u(f);
    uint32_t bits = f2u(f);
    bool neg = (bits & 0x80000000u) != 0;
    if (rmode == NTERP_ROUND_RTZ) {
        if ((!neg && back > d) || (neg && back < d)) {
            bits = (bits == 0x00000000u || bits == 0x80000000u) ? bits : (bits - 1u);
        }
    } else if (rmode == NTERP_ROUND_RTP) {
        if (back < d) {
            if (neg) bits--;
            else bits++;
        }
    } else if (rmode == NTERP_ROUND_RTN) {
        if (back > d) {
            if (neg) bits++;
            else bits--;
        }
    }
    return bits;
}

uint32_t sf32_ftz(uint32_t x) noexcept {
    if (f32_is_subnormal(x)) return x & 0x80000000u;
    return x;
}

uint16_t sf16_ftz(uint16_t x) noexcept {
    if (((x & 0x7C00u) == 0u) && ((x & 0x03FFu) != 0u)) {
        return static_cast<uint16_t>(x & 0x8000u);
    }
    return x;
}

uint32_t sf32_min(uint32_t a, uint32_t b, bool nan_propagate) noexcept {
    bool na = f32_is_nan(a);
    bool nb = f32_is_nan(b);
    if (na || nb) {
        if (nan_propagate) {
            if (na && nb) {
                uint32_t w = (f32_total_order_key(a) <= f32_total_order_key(b)) ? a : b;
                return w | 0x00400000u;
            }
            return (na ? a : b) | 0x00400000u;
        }
        if (na && nb) return 0x7FC00000u;
        return na ? b : a;
    }
    return (f32_total_order_key(a) <= f32_total_order_key(b)) ? a : b;
}

uint32_t sf32_max(uint32_t a, uint32_t b, bool nan_propagate) noexcept {
    bool na = f32_is_nan(a);
    bool nb = f32_is_nan(b);
    if (na || nb) {
        if (nan_propagate) {
            if (na && nb) {
                uint32_t w = (f32_total_order_key(a) >= f32_total_order_key(b)) ? a : b;
                return w | 0x00400000u;
            }
            return (na ? a : b) | 0x00400000u;
        }
        if (na && nb) return 0x7FC00000u;
        return na ? b : a;
    }
    return (f32_total_order_key(a) >= f32_total_order_key(b)) ? a : b;
}

uint16_t sf16_min(uint16_t a, uint16_t b, bool nan_propagate) noexcept {
    bool na = f16_is_nan(a);
    bool nb = f16_is_nan(b);
    if (na || nb) {
        if (nan_propagate) {
            if (na && nb) {
                uint16_t w = (f16_total_order_key(a) <= f16_total_order_key(b)) ? a : b;
                return static_cast<uint16_t>(w | 0x0200u);
            }
            return static_cast<uint16_t>((na ? a : b) | 0x0200u);
        }
        if (na && nb) return 0x7E00u;
        return na ? b : a;
    }
    return (f16_total_order_key(a) <= f16_total_order_key(b)) ? a : b;
}

uint16_t sf16_max(uint16_t a, uint16_t b, bool nan_propagate) noexcept {
    bool na = f16_is_nan(a);
    bool nb = f16_is_nan(b);
    if (na || nb) {
        if (nan_propagate) {
            if (na && nb) {
                uint16_t w = (f16_total_order_key(a) >= f16_total_order_key(b)) ? a : b;
                return static_cast<uint16_t>(w | 0x0200u);
            }
            return static_cast<uint16_t>((na ? a : b) | 0x0200u);
        }
        if (na && nb) return 0x7E00u;
        return na ? b : a;
    }
    return (f16_total_order_key(a) >= f16_total_order_key(b)) ? a : b;
}

uint32_t sf32_clamp(uint32_t x, NterpClampMode mode) noexcept {
    switch (mode) {
        case NTERP_CLAMP_NONE:
            return x;
        case NTERP_CLAMP_0_INF:
            // DDK 0x2e24f90: unsigned(x) > 0x7f800000 -> +0.0 (maps -0.0, negatives, and NaN to +0.0)
            return (x > 0x7F800000u) ? 0x00000000u : x;
        case NTERP_CLAMP_M1_1:
            // DDK _mali_clamp1_sf32 0x2e28be0: NaN -> -1.0f
            if (f32_is_nan(x)) return 0xBF800000u;
            if (u2f(x) < -1.0f) return 0xBF800000u;
            if (u2f(x) > 1.0f)  return 0x3F800000u;
            return x;
        case NTERP_CLAMP_0_1:
            if (x > 0x7F800000u) return 0x00000000u;
            if (u2f(x) > 1.0f)   return 0x3F800000u;
            return x;
    }
    return x;
}

uint16_t sf16_clamp(uint16_t x, NterpClampMode mode) noexcept {
    switch (mode) {
        case NTERP_CLAMP_NONE:
            return x;
        case NTERP_CLAMP_0_INF:
            return (x > 0x7C00u) ? 0x0000u : x;
        case NTERP_CLAMP_M1_1: {
            if (f16_is_nan(x)) return 0xBC00u; // -1.0h
            float f = nterp_f16_to_f32(x);
            if (f < -1.0f) return 0xBC00u;
            if (f > 1.0f)  return 0x3C00u;
            return x;
        }
        case NTERP_CLAMP_0_1: {
            if (x > 0x7C00u) return 0x0000u;
            float f = nterp_f16_to_f32(x);
            if (f > 1.0f) return 0x3C00u;
            return x;
        }
    }
    return x;
}

static inline uint16_t f64_to_f16_rne(double d) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000u);
    const int32_t raw_exp = static_cast<int32_t>((bits >> 52) & 0x7FFu);
    const uint64_t mant = bits & 0x000FFFFFFFFFFFFFULL;
    if (raw_exp == 0x7FF) {
        return (mant == 0u) ? static_cast<uint16_t>(sign | 0x7C00u) : 0x7E00u;
    }
    if (raw_exp == 0 && mant == 0u) {
        return sign;
    }
    const int32_t exp = raw_exp - 1023;
    const uint64_t sig = (1ULL << 52) | mant;
    if (exp >= -14) {
        constexpr int shift = 42;
        uint64_t q = sig >> shift;
        const uint64_t rem = sig & ((1ULL << shift) - 1u);
        const uint64_t half = 1ULL << (shift - 1);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        int32_t out_exp = exp;
        if (q == 0x800u) {
            q >>= 1;
            ++out_exp;
        }
        if (out_exp > 15) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>((out_exp + 15) << 10) |
                                     static_cast<uint16_t>(q & 0x3FFu));
    }
    const int32_t shift = 28 - exp;
    if (shift > 54) {
        return sign;
    }
    uint64_t q = (shift < 64) ? (sig >> shift) : 0u;
    const uint64_t rem = (shift < 64) ? (sig & ((1ULL << shift) - 1u)) : sig;
    const uint64_t half = 1ULL << (shift - 1);
    if (rem > half || (rem == half && (q & 1u) != 0u)) {
        ++q;
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(q));
}

uint16_t sf16_add(uint16_t a, uint16_t b) noexcept {
    if (f16_is_nan(a) || f16_is_nan(b)) return 0x7E00u;
    const double da = static_cast<double>(nterp_f16_to_f32(a));
    const double db = static_cast<double>(nterp_f16_to_f32(b));
    return f64_to_f16_rne(da + db);
}

uint16_t sf16_mul(uint16_t a, uint16_t b) noexcept {
    if (f16_is_nan(a) || f16_is_nan(b)) return 0x7E00u;
    const double da = static_cast<double>(nterp_f16_to_f32(a));
    const double db = static_cast<double>(nterp_f16_to_f32(b));
    return f64_to_f16_rne(da * db);
}

uint16_t sf16_fma(uint16_t a, uint16_t b, uint16_t c) noexcept {
    if (f16_is_nan(a) || f16_is_nan(b) || f16_is_nan(c)) return 0x7E00u;
    const double da = static_cast<double>(nterp_f16_to_f32(a));
    const double db = static_cast<double>(nterp_f16_to_f32(b));
    const double dc = static_cast<double>(nterp_f16_to_f32(c));
    return f64_to_f16_rne(std::fma(da, db, dc));
}

uint32_t sf32_fma_rscale(uint32_t a, uint32_t b, uint32_t c, int32_t exp,
                         NterpRscaleSpecial special,
                         NterpRoundMode rmode) noexcept {
    // Clamp exponent to [-512, +512] per Arm DDK _mali_fma*_po2_scale_sf32
    int32_t e = std::clamp(exp, -512, 512);

    if (special == NTERP_RSCALE_LEFT) {
        // _mali_mul_left_po2_scale_sf32: 0 * Inf or Inf * 0 returns src0 (a)
        if ((f32_is_zero(a) && f32_is_inf(b)) || (f32_is_inf(a) && f32_is_zero(b))) {
            return a;
        }
    }

    double prod;
    if ((special == NTERP_RSCALE_N || special == NTERP_RSCALE_N_ADD) &&
        (f32_is_zero(a) || f32_is_zero(b))) {
        // _mali_fma_n_po2_scale_sf32: 0 * anything (including Inf/NaN) -> +/-0.0 with sign(a)^sign(b)
        uint32_t s = (a ^ b) & 0x80000000u;
        prod = static_cast<double>(u2f(s));
    } else {
        if (f32_is_nan(a) || f32_is_nan(b)) return 0x7FC00000u;
        prod = static_cast<double>(u2f(a)) * static_cast<double>(u2f(b));
    }

    if (f32_is_nan(c)) return 0x7FC00000u;
    double sum = prod + static_cast<double>(u2f(c));
    double scaled = std::ldexp(sum, e);
    return f64_to_f32_round(scaled, rmode);
}

uint32_t sf32_fadd_rscale(uint32_t a, uint32_t b, int32_t exp,
                          NterpRscaleSpecial special,
                          NterpRoundMode rmode) noexcept {
    return sf32_fma_rscale(a, 0x3F800000u /*1.0f*/, b, exp, special, rmode);
}

uint32_t sf32_fmul_rscale(uint32_t a, uint32_t b, int32_t exp,
                          NterpRscaleSpecial special,
                          NterpRoundMode rmode) noexcept {
    // Match the product sign on the additive zero so (-0.0) + (-0.0) preserves
    // -0.0 and (+0.0) + (+0.0) preserves +0.0 across all IEEE-754 rounding modes.
    uint32_t signed_zero = (a ^ b) & 0x80000000u;
    return sf32_fma_rscale(a, b, signed_zero, exp, special, rmode);
}

uint32_t sf32_fadd_lscale(uint32_t a, uint32_t b, int32_t exp,
                          NterpRoundMode rmode) noexcept {
    int32_t e = std::clamp(exp, -512, 512);
    if (f32_is_nan(a) || f32_is_nan(b)) return 0x7FC00000u;
    double scaled_a = std::ldexp(static_cast<double>(u2f(a)), e);
    double sum = scaled_a + static_cast<double>(u2f(b));
    return f64_to_f32_round(sum, rmode);
}

uint32_t sf32_fadd_lscale_log(uint32_t a, uint32_t b,
                              NterpRoundMode rmode) noexcept {
    if (f32_is_nan(a) || f32_is_nan(b)) return 0x7FC00000u;
    uint32_t exp_b = (b >> 23) & 0xFFu;
    uint32_t b_scaled = (exp_b != 0u && exp_b != 255u) ? ((b & 0x807FFFFFu) | 0x3F800000u) : b;
    return f64_to_f32_round(static_cast<double>(u2f(a)) + static_cast<double>(u2f(b_scaled)), rmode);
}

int32_t sf32_frexpe(uint32_t x, NterpFrexpSpecial special) noexcept {
    uint32_t absx = x & 0x7FFFFFFFu;
    if (absx == 0u || absx >= 0x7F800000u) return 0;
    int32_t e = static_cast<int32_t>((absx >> 23) & 0xFFu);
    if (e == 0) {
        // Subnormal: normalize
        uint32_t m = absx & 0x007FFFFFu;
        e = 1;
        while ((m & 0x00800000u) == 0u) {
            m <<= 1;
            e--;
        }
    }
    switch (special) {
        case NTERP_FREXP_NONE:
            return e - 126; // 1.0f (e=127) -> 1, mantissa in [0.5, 1.0)
        case NTERP_FREXP_SQRT:
            return (e - 125) >> 1; // Arithmetic shift: exact match to DDK _mali_frexpe_sqrt_sf32
        case NTERP_FREXP_LOG:
            return e - 127; // 1.0f -> 0, 2.0f -> 1
    }
    return 0;
}

uint32_t sf32_frexpm(uint32_t x, NterpFrexpSpecial special) noexcept {
    uint32_t sign = x & 0x80000000u;
    uint32_t absx = x & 0x7FFFFFFFu;
    if (absx == 0u) return x;
    if (absx > 0x7F800000u) return x | 0x00400000u; // NaN
    if (absx == 0x7F800000u) {
        // DDK _mali_frexpm_log_sf32: FREXPM.log(+/-Inf) = +/-1.0f
        if (special == NTERP_FREXP_LOG) return sign | 0x3F800000u;
        return x;
    }
    int32_t e = static_cast<int32_t>((absx >> 23) & 0xFFu);
    uint32_t m = absx & 0x007FFFFFu;
    if (e == 0) {
        e = 1;
        while ((m & 0x00800000u) == 0u) {
            m <<= 1;
            e--;
        }
        m &= 0x007FFFFFu;
    }
    switch (special) {
        case NTERP_FREXP_NONE:
            return sign | (126u << 23) | m; // [0.5, 1.0)
        case NTERP_FREXP_SQRT: {
            // Parity of e: odd e -> biased exp 125 ([0.25, 0.5)), even e -> biased exp 126 ([0.5, 1.0))
            // Guarantees FREXPM.sqrt(x) * 2^(2 * FREXPE.sqrt(x)) == x!
            uint32_t new_e = (e & 1) ? 125u : 126u;
            return sign | (new_e << 23) | m;
        }
        case NTERP_FREXP_LOG:
            return sign | (127u << 23) | m; // [1.0, 2.0)
    }
    return x;
}

int16_t sf16_frexpe(uint16_t x, NterpFrexpSpecial special) noexcept {
    return static_cast<int16_t>(sf32_frexpe(f2u(nterp_f16_to_f32(x)), special));
}

uint16_t sf16_frexpm(uint16_t x, NterpFrexpSpecial special) noexcept {
    uint32_t m32 = sf32_frexpm(f2u(nterp_f16_to_f32(x)), special);
    return nterp_f32_to_f16_rte(u2f(m32));
}

uint32_t sf32_ldexp(uint32_t x, int32_t exp,
                    NterpLdexpInf inf_mode,
                    NterpRoundMode rmode) noexcept {
    if (f32_is_nan(x)) return x | 0x00400000u;
    if (inf_mode == NTERP_LDEXP_INF && f32_is_inf(x) && exp < -16384) {
        // DDK _mali_ldexp_inf_sf32 (0x2e28b10): +/-Inf with exp < -16384 -> +/-1.0f
        return (x & 0x80000000u) | 0x3F800000u;
    }
    if (inf_mode == NTERP_LDEXP_INF0 && f32_is_zero(x) && exp >= 16384) {
        // DDK _mali_ldexp_inf0_sf32 (0x2e28b60): +/-0.0 with exp >= 16384 -> +/-1.0f
        return (x & 0x80000000u) | 0x3F800000u;
    }
    if (f32_is_zero(x) || f32_is_inf(x)) return x;
    int32_t e = std::clamp(exp, -1024, 1024);
    double scaled = std::ldexp(static_cast<double>(u2f(x)), e);
    return f64_to_f32_round(scaled, rmode);
}

uint16_t sf16_ldexp(uint16_t x, int32_t exp, NterpLdexpInf inf_mode) noexcept {
    uint32_t r32 = sf32_ldexp(f2u(nterp_f16_to_f32(x)), exp, inf_mode, NTERP_ROUND_RTE);
    return nterp_f32_to_f16_rte(u2f(r32));
}

uint32_t sf32_fround(uint32_t x, NterpRoundMode rmode) noexcept {
    if (f32_is_nan(x)) return x | 0x00400000u;
    float f = u2f(x);
    if (std::isinf(f) || f == 0.0f) return x;
    float r = f;
    switch (rmode) {
        case NTERP_ROUND_RTE: r = std::nearbyint(f); break;
        case NTERP_ROUND_RTP: r = std::ceil(f); break;
        case NTERP_ROUND_RTN: r = std::floor(f); break;
        case NTERP_ROUND_RTZ: r = std::trunc(f); break;
        case NTERP_ROUND_RNA: r = std::round(f); break;
    }
    // Preserve sign of zero
    if (r == 0.0f) return x & 0x80000000u;
    return f2u(r);
}

uint32_t sf32_flush(uint32_t x, bool ftz, bool flush_inf, uint8_t flush_nan_mode) noexcept {
    if (f32_is_nan(x)) {
        if (flush_nan_mode == 1u) return 0x00000000u; // flush_nan -> +0.0
        if (flush_nan_mode == 2u) return x | 0x00400000u; // quiet_nan
        return x;
    }
    if (flush_inf && f32_is_inf(x)) return x & 0x80000000u;
    if (ftz && f32_is_subnormal(x)) return x & 0x80000000u;
    return x;
}

uint32_t sf32_fpclass(uint32_t x) noexcept {
    // Returns IEEE class bitmask:
    // bit0=sNaN, bit1=qNaN, bit2=-Inf, bit3=-norm, bit4=-subnorm, bit5=-0,
    // bit6=+0, bit7=+subnorm, bit8=+norm, bit9=+Inf
    bool neg = (x & 0x80000000u) != 0;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0) return neg ? (1u << 2) : (1u << 9);
        return (mant & 0x00400000u) ? (1u << 1) : (1u << 0);
    }
    if (exp == 0u) {
        if (mant == 0) return neg ? (1u << 5) : (1u << 6);
        return neg ? (1u << 4) : (1u << 7);
    }
    return neg ? (1u << 3) : (1u << 8);
}

int32_t sf32_to_s32(uint32_t x, NterpRoundMode rmode) noexcept {
    if (f32_is_nan(x)) return 0;
    uint32_t r = sf32_fround(x, rmode);
    float f = u2f(r);
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return static_cast<int32_t>(f);
}

uint32_t sf32_to_u32(uint32_t x, NterpRoundMode rmode) noexcept {
    if (f32_is_nan(x)) return 0u;
    uint32_t r = sf32_fround(x, rmode);
    float f = u2f(r);
    if (f <= 0.0f) return 0u;
    if (f >= 4294967296.0f) return UINT32_MAX;
    return static_cast<uint32_t>(f);
}

uint32_t sf32_frcp(uint32_t x) noexcept {
    // Valhall FRCP.f32 flushes subnormals on BOTH input and output
    x = sf32_ftz(x);
    if (f32_is_nan(x)) return x | 0x00400000u;
    float f = u2f(x);
    float r = 1.0f / f;
    return sf32_ftz(f2u(r));
}

uint32_t sf32_frsq(uint32_t x) noexcept {
    // Valhall FRSQ.f32 flushes subnormals on BOTH input and output
    x = sf32_ftz(x);
    if (f32_is_nan(x)) return x | 0x00400000u;
    float f = u2f(x);
    if (f == 0.0f) return (x & 0x80000000u) | 0x7F800000u; // +/-Inf
    if (f < 0.0f)  return 0x7FC00000u; // NaN
    float r = 1.0f / std::sqrt(f);
    return sf32_ftz(f2u(r));
}

uint32_t sf32_frsq_approx(uint32_t x) noexcept {
    // Valhall FRSQ_APPROX.f32 computes 1.0 / sqrt(FREXPM.sqrt(x)) (mantissa-only
    // reciprocal square root paired with FREXPM.sqrt + FREXPE.sqrt + FMUL/FMA_RSCALE).
    const uint32_t sign = x & 0x80000000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx > 0x7F800000u) return 0x7FC00000u; // NaN -> qNaN
    if (absx == 0u) return sign | 0x7F800000u;  // +/-0 -> +/-Inf
    if (sign != 0u) return 0x7FC00000u;         // negative finite/Inf -> qNaN
    if (absx == 0x7F800000u) return 0u;         // +Inf -> +0.0
    const uint32_t m_sqrt = sf32_frexpm(absx, NTERP_FREXP_SQRT);
    return f2u(static_cast<float>(1.0 / std::sqrt(static_cast<double>(u2f(m_sqrt)))));
}

uint32_t sf32_fexp(uint32_t x) noexcept {
    if (f32_is_nan(x)) return x | 0x00400000u;
    return f2u(static_cast<float>(std::exp2(static_cast<double>(u2f(x)))));
}

uint32_t sf32_fexp_q824(uint32_t q824_bits) noexcept {
    float x = static_cast<float>(static_cast<int32_t>(q824_bits)) * (1.0f / 16777216.0f);
    return f2u(static_cast<float>(std::exp2(static_cast<double>(x))));
}

uint32_t sf32_flogd(uint32_t x) noexcept {
    if (f32_is_nan(x)) return x | 0x00400000u;
    uint32_t exp_x = (x >> 23) & 0xFFu;
    uint32_t m_u = (exp_x != 0u && exp_x != 255u) ? ((x & 0x807FFFFFu) | 0x3F800000u) : x;
    if (m_u == 0x3F800000u) return 0x3FB8AA3Bu; // 1 / ln(2)
    float m = u2f(m_u);
    if (m < 0.0f) return 0x7FC00000u;
    if (m == 0.0f) return 0x7F800000u; // log2(0) / (0 - 1) = (-Inf) / (-1) = +Inf
    double lg = std::log2(static_cast<double>(m));
    return f2u(static_cast<float>(lg / (static_cast<double>(m) - 1.0)));
}

uint32_t sf32_fsin_table(uint32_t x, bool offset) noexcept {
    // Valhall FSIN_TABLE.u6: low 6 bits index a 64-entry full-circle sine table
    // at pi/32 rad steps (16 steps per pi/2 quadrant). Bit 30 (.offset) adds +0.5 step.
    const uint32_t idx = x & 0x3Fu;
    constexpr double kPiOver32 = 3.14159265358979323846 / 32.0;
    const double theta = (static_cast<double>(idx) + (offset ? 0.5 : 0.0)) * kPiOver32;
    return f2u(static_cast<float>(std::sin(theta)));
}

uint32_t sf32_fcos_table(uint32_t x, bool offset) noexcept {
    // Valhall FCOS_TABLE.u6: low 6 bits index a 64-entry full-circle cosine table
    // at pi/32 rad steps (16 steps per pi/2 quadrant). Bit 30 (.offset) adds +0.5 step.
    const uint32_t idx = x & 0x3Fu;
    constexpr double kPiOver32 = 3.14159265358979323846 / 32.0;
    const double theta = (static_cast<double>(idx) + (offset ? 0.5 : 0.0)) * kPiOver32;
    return f2u(static_cast<float>(std::cos(theta)));
}

uint32_t sf32_fsincos(uint32_t x, bool is_sin) noexcept {
    // Valhall v14 FSINCOS.f32: bit 30 selects 0=cos, 1=sin on IEEE-754 f32 input.
    if (f32_is_nan(x)) return x | 0x00400000u;
    const double d = static_cast<double>(u2f(x));
    return f2u(static_cast<float>(is_sin ? std::sin(d) : std::cos(d)));
}

uint32_t sf32_fsincos_offset(uint32_t x) noexcept {
    // Reduces x modulo pi/2 to [-pi/4, +pi/4]
    if (f32_is_nan(x) || f32_is_inf(x)) return 0x7FC00000u;
    double d = static_cast<double>(u2f(x));
    constexpr double kInvHalfPi = 0.63661977236758134308;
    constexpr double kHalfPi    = 1.57079632679489661923;
    double q = std::round(d * kInvHalfPi);
    return f2u(static_cast<float>(d - q * kHalfPi));
}

uint32_t sf32_cubeface1(uint32_t x, uint32_t y, uint32_t z) noexcept {
    float fx = std::fabs(u2f(x));
    float fy = std::fabs(u2f(y));
    float fz = std::fabs(u2f(z));
    float ma = std::max({fx, fy, fz});
    return f2u(ma);
}

uint32_t sf32_cubeface2(uint32_t x, uint32_t y, uint32_t z) noexcept {
    float vx = u2f(x), vy = u2f(y), vz = u2f(z);
    float ax = std::fabs(vx), ay = std::fabs(vy), az = std::fabs(vz);
    // Mali face index: 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z
    if (ax >= ay && ax >= az) return (vx >= 0.0f) ? 0u : 1u;
    if (ay >= ax && ay >= az) return (vy >= 0.0f) ? 2u : 3u;
    return (vz >= 0.0f) ? 4u : 5u;
}

uint32_t sf32_cube_ssel(uint32_t x, uint32_t y, uint32_t face) noexcept {
    // Selects S coordinate numerator for Mali cube face
    switch (face) {
        case 0: return y ^ 0x80000000u; // +X: -z (passed in y)
        case 1: return y;               // -X: +z
        case 2: return x;               // +Y: +x
        case 3: return x;               // -Y: +x
        case 4: return x;               // +Z: +x
        case 5: return x ^ 0x80000000u; // -Z: -x
        default: return x;
    }
}

uint32_t sf32_cube_tsel(uint32_t x, uint32_t y, uint32_t face) noexcept {
    // Selects T coordinate numerator for Mali cube face
    switch (face) {
        case 0: return y ^ 0x80000000u; // +X: -y
        case 1: return y ^ 0x80000000u; // -X: -y
        case 2: return x;               // +Y: +z
        case 3: return x ^ 0x80000000u; // -Y: -z
        case 4: return y ^ 0x80000000u; // +Z: -y
        case 5: return y ^ 0x80000000u; // -Z: -y
        default: return y;
    }
}

} // namespace nterp

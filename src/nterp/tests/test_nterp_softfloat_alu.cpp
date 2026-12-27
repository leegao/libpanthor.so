#include "nterp/nterp_softfloat.h"
#include "nterp/nterp_alu.h"
#include "nterp/nterp_warp.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <cstdlib>
#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,      \
                         #cond);                                                              \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }


static void test_flogd_zero_pos_inf() {
    // Valhall FLOGD(m) = log2(m) / (m - 1). At m = 0.0, (-Inf)/(-1.0) = +Inf.
    // DDK r54p3 computes log2(0.0) via FMA(FLOGD(0.0), 0.0 - 1.0, exp) -> -Inf -> FEXP(-Inf) = 0.0.
    // Returning -Inf for FLOGD(0.0) caused (-Inf)*(-1.0) = +Inf -> FEXP(+Inf) = +Inf (solid white).
    uint32_t flogd_pos0 = nterp::sf32_flogd(0x00000000u);
    uint32_t flogd_neg0 = nterp::sf32_flogd(0x80000000u);
    assert(flogd_pos0 == 0x7F800000u);
    assert(flogd_neg0 == 0x7F800000u);
    // Simulate DDK log2(0.0) -> FMA(FLOGD(0), -1.0, 0.0) = -Inf -> FEXP(-Inf) = +0.0
    uint32_t log2_0 = nterp::sf32_fma_rscale(flogd_pos0, 0xBF800000u, 0x00000000u, 0);
    assert(log2_0 == 0xFF800000u);
    uint32_t exp_res = nterp::sf32_fexp(log2_0);
    assert(exp_res == 0x00000000u);
}

static void test_fround_modes_and_sign_mods() {
    // Verify all 5 round_integer_m modes on sf32_fround: 0=RTE, 1=RTP(Ceil), 2=RTN(Floor), 3=RTZ(Trunc), 4=RNA(Round)
    const uint32_t pos_1_5 = 0x3FC00000u; // +1.5f
    const uint32_t neg_1_5 = 0xBFC00000u; // -1.5f
    const uint32_t pos_2_5 = 0x40200000u; // +2.5f
    assert(nterp::sf32_fround(pos_1_5, nterp::NTERP_ROUND_RTE) == 0x40000000u); // 2.0f
    assert(nterp::sf32_fround(pos_2_5, nterp::NTERP_ROUND_RTE) == 0x40000000u); // 2.0f (ties to even)
    assert(nterp::sf32_fround(pos_1_5, nterp::NTERP_ROUND_RTP) == 0x40000000u); // ceil(1.5) = 2.0f
    assert(nterp::sf32_fround(neg_1_5, nterp::NTERP_ROUND_RTP) == 0xBF800000u); // ceil(-1.5) = -1.0f
    assert(nterp::sf32_fround(pos_1_5, nterp::NTERP_ROUND_RTN) == 0x3F800000u); // floor(1.5) = 1.0f
    assert(nterp::sf32_fround(neg_1_5, nterp::NTERP_ROUND_RTN) == 0xC0000000u); // floor(-1.5) = -2.0f
    assert(nterp::sf32_fround(pos_1_5, nterp::NTERP_ROUND_RTZ) == 0x3F800000u); // trunc(1.5) = 1.0f
    assert(nterp::sf32_fround(neg_1_5, nterp::NTERP_ROUND_RTZ) == 0xBF800000u); // trunc(-1.5) = -1.0f
    assert(nterp::sf32_fround(pos_2_5, nterp::NTERP_ROUND_RNA) == 0x40400000u); // round(2.5) = 3.0f (ties away)
    assert(nterp::sf32_fround(neg_1_5, nterp::NTERP_ROUND_RNA) == 0xC0000000u); // round(-1.5) = -2.0f
}

int main() {
    using namespace nterp;

    constexpr uint32_t kPosZero = 0x00000000u;
    constexpr uint32_t kNegZero = 0x80000000u;
    constexpr uint32_t kPosOne  = 0x3F800000u;
    constexpr uint32_t kNegOne  = 0xBF800000u;
    constexpr uint32_t kPosInf  = 0x7F800000u;
    constexpr uint32_t kNegInf  = 0xFF800000u;
    constexpr uint32_t kSNaN1   = 0x7F800005u; // sNaN payload 5
    constexpr uint32_t kNegNaN2 = 0xFF800009u; // -sNaN payload 9
    constexpr uint32_t kSubnorm = 0x00000001u; // smallest +subnormal

    // 1. FMIN / FMAX: -0.0 < +0.0 & NaN payload preservation
    {
        assert(sf32_min(kNegZero, kPosZero, false) == kNegZero);
        assert(sf32_min(kPosZero, kNegZero, false) == kNegZero);
        assert(sf32_max(kNegZero, kPosZero, false) == kPosZero);
        assert(sf32_max(kPosZero, kNegZero, false) == kPosZero);

        // Non-propagate: returns finite operand
        assert(sf32_min(kSNaN1, kPosOne, false) == kPosOne);
        assert(sf32_max(kPosOne, kSNaN1, false) == kPosOne);
        // nan_propagate: preserves NaN sign & payload with quiet bit set
        assert(sf32_min(kSNaN1, kPosOne, true) == (kSNaN1 | 0x00400000u));
        assert(sf32_max(kNegNaN2, kPosOne, true) == (kNegNaN2 | 0x00400000u));
        // Two NaNs with nan_propagate: total-order tie-break
        assert(sf32_min(kSNaN1, kNegNaN2, true) == (kNegNaN2 | 0x00400000u));
        assert(sf32_max(kSNaN1, kNegNaN2, true) == (kSNaN1 | 0x00400000u));

        // FP16 -0.0 < +0.0 & NaN propagate
        assert(sf16_min(0x8000u, 0x0000u, false) == 0x8000u);
        assert(sf16_max(0x8000u, 0x0000u, false) == 0x0000u);
        assert(sf16_max(0x7C05u, 0x3C00u, true)  == 0x7E05u);
    }

    // 2. Clamps: clamp_0_inf (-0.0 & NaN -> +0.0), clamp_m1_1 (NaN -> -1.0f), clamp_0_1
    {
        assert(sf32_clamp(kNegZero, NTERP_CLAMP_0_INF) == kPosZero);
        assert(sf32_clamp(kSNaN1,   NTERP_CLAMP_0_INF) == kPosZero);
        assert(sf32_clamp(kPosInf,  NTERP_CLAMP_0_INF) == kPosInf);
        assert(sf32_clamp(kSNaN1,   NTERP_CLAMP_M1_1)  == kNegOne);
        assert(sf32_clamp(f2u(2.5f), NTERP_CLAMP_M1_1) == kPosOne);
        assert(sf32_clamp(f2u(-2.5f), NTERP_CLAMP_M1_1) == kNegOne);
        assert(sf32_clamp(kSNaN1,   NTERP_CLAMP_0_1)   == kPosZero);
        assert(sf32_clamp(f2u(2.0f), NTERP_CLAMP_0_1)  == kPosOne);
    }

    // 3. FMA_RSCALE / FMUL_RSCALE / FADD_RSCALE / FADD_LSCALE
    {
        // Basic power-of-2 scale: (1.5 * 2.0 + 1.0) * 2^3 = 32.0
        assert(sf32_fma_rscale(f2u(1.5f), f2u(2.0f), f2u(1.0f), 3) == f2u(32.0f));
        // .special=n: 0 * Inf + 2.0 -> (+0.0 + 2.0) * 2^1 = 4.0 (NOT NaN!)
        assert(sf32_fma_rscale(kPosZero, kPosInf, f2u(2.0f), 1, NTERP_RSCALE_N) == f2u(4.0f));
        // .special=n sign preservation: -0.0 * +Inf + -0.0 = -0.0
        assert(sf32_fma_rscale(kNegZero, kPosInf, kNegZero, 0, NTERP_RSCALE_N) == kNegZero);
        // .special=left: 0 * Inf returns src0 (+0.0), Inf * 0 returns src0 (+Inf)
        assert(sf32_fmul_rscale(kPosZero, kPosInf, 0, NTERP_RSCALE_LEFT) == kPosZero);
        assert(sf32_fmul_rscale(kPosInf, kPosZero, 0, NTERP_RSCALE_LEFT) == kPosInf);
        // .special=n_add: 0 * NaN + 3.0 -> 3.0 * 2^2 = 12.0
        assert(sf32_fma_rscale(kPosZero, kSNaN1, f2u(3.0f), 2, NTERP_RSCALE_N_ADD) == f2u(12.0f));
        // FADD_LSCALE: 1.5 * 2^2 + 0.5 = 6.5
        assert(sf32_fadd_lscale(f2u(1.5f), f2u(0.5f), 2) == f2u(6.5f));
    }

    // 4. FREXPE / FREXPM (none, .sqrt, .log) + self-verifying sqrt identity
    {
        assert(sf32_frexpe(f2u(1.0f), NTERP_FREXP_NONE) == 1);
        assert(sf32_frexpm(f2u(1.0f), NTERP_FREXP_NONE) == f2u(0.5f));
        // FREXPE.sqrt / FREXPM.sqrt exact identity: m * 2^(2*e) == x for both even & odd biased exponents
        const float vals[] = {0.25f, 0.5f, 1.0f, 2.0f, 3.5f, 4.0f, 12.75f, 1024.0f};
        for (float v : vals) {
            int32_t e = sf32_frexpe(f2u(v), NTERP_FREXP_SQRT);
            float m = u2f(sf32_frexpm(f2u(v), NTERP_FREXP_SQRT));
            float recon = std::ldexp(m, 2 * e);
            assert(recon == v);
        }
        // FREXPM.log(+/-Inf) = +/-1.0f
        assert(sf32_frexpm(kPosInf, NTERP_FREXP_LOG) == kPosOne);
        assert(sf32_frexpm(kNegInf, NTERP_FREXP_LOG) == kNegOne);
        assert(sf32_frexpe(f2u(1.0f), NTERP_FREXP_LOG) == 0);
        assert(sf32_frexpe(f2u(8.0f), NTERP_FREXP_LOG) == 3);
    }

    // 5. LDEXP (.none, .inf, .inf0)
    {
        assert(sf32_ldexp(f2u(1.5f), 4) == f2u(24.0f));
        assert(sf32_ldexp(kPosInf, -16385, NTERP_LDEXP_INF) == kPosOne);
        assert(sf32_ldexp(kNegInf, -20000, NTERP_LDEXP_INF) == kNegOne);
        assert(sf32_ldexp(kPosInf, -100,   NTERP_LDEXP_INF) == kPosInf);
        assert(sf32_ldexp(kPosZero, 16384, NTERP_LDEXP_INF0) == kPosOne);
        assert(sf32_ldexp(kNegZero, 20000, NTERP_LDEXP_INF0) == kNegOne);
        assert(sf32_ldexp(kPosZero, 100,   NTERP_LDEXP_INF0) == kPosZero);
    }

    // 6. FRCP / FRSQ dual-side FTZ + Cube
    {
        // Input subnormal flushes to +0.0 -> 1.0 / +0.0 = +Inf
        assert(sf32_frcp(kSubnorm) == kPosInf);
        assert(sf32_frsq(kSubnorm) == kPosInf);
        // Output subnormal flushes to +0.0: 1.0 / 2^127 = 2^-127 (subnormal -> +0.0)
        assert(sf32_frcp(f2u(std::ldexp(1.0f, 127))) == kPosZero);
        assert(sf32_frcp(f2u(4.0f)) == f2u(0.25f));
        assert(sf32_frsq(f2u(4.0f)) == f2u(0.5f));
        // Cube face
        assert(sf32_cubeface2(f2u(-5.0f), f2u(1.0f), f2u(2.0f)) == 1u); // -X
        assert(sf32_cubeface1(f2u(-5.0f), f2u(1.0f), f2u(2.0f)) == f2u(5.0f));
    }

    // 7. Lane-isolated SWAR, modulo/saturating shifts, IDPADD, MUX, ICMP/FCMP, MKVEC
    {
        // v2i16 wraparound without carry into upper 16 bits!
        assert(alu_iadd_v2i16(0x0001FFFFu, 0x00010001u, false, false) == 0x00020000u);
        // v4i8 wraparound without carry across byte boundaries!
        assert(alu_iadd_v4i8(0x00FF00FFu, 0x00010001u, false, false) == 0x00000000u);
        // Signed saturating v4i8
        assert(alu_iadd_v4i8(0x807F0000u, 0xFF010000u, true, true) == 0x807F0000u);
        // Halving add (HADD) with round_up
        assert(alu_hadd_v4i8(0x03020100u, 0x02020202u, false, true) == 0x03020201u);
        // IABS & CLZ lane-isolated
        assert(alu_iabs_v2i16(0xFFFE0003u) == 0x00020003u);
        assert(alu_clz_v4u8(0x00010F80u) == 0x08070400u);
        // Modulo vs saturating shift
        assert(alu_lshift_i32(1u, 33u, true)  == 2u); // modulo 33 & 31 = 1
        assert(alu_lshift_i32(1u, 33u, false) == 0u); // saturating -> 0
        assert(alu_arshift_i32(0x80000000u, 40u, false) == 0xFFFFFFFFu);
        // IDPADD: dot([-1, 2, -3, 4], [10, 20, 30, 40]) + 100 = -10+40-90+160+100 = 200
        assert(alu_idpadd(0x04FD02FFu, 0x281E140Au, 100u, true, true) == 200u);
        // MUX default int_zero vs fp_zero (-0.0 is fp_zero but NOT int_zero!)
        assert(alu_mux_i32(0xAAAAu, 0xBBBBu, kNegZero, NTERP_MUX_INT_ZERO) == 0xBBBBu);
        assert(alu_mux_i32(0xAAAAu, 0xBBBBu, kNegZero, NTERP_MUX_FP_ZERO)  == 0xAAAAu);
        // MKVEC.v2i8 with D-18 b01 (4) and b02 (8)
        assert(alu_mkvec_v2i8(0xDDCCBBAAu, 4 /*b01*/, 0x44332211u, 8 /*b02*/) == 0x3311BBAAu);
    }

    // 8. Valhall hardware sRGB pow(x, 1/2.4) chain: FADD_LSCALE.log, FLOGD, FMUL_RSCALE(src3=24), FEXP(Q8.24)
    {
        // FADD_LSCALE.log: a + frexpm_log(b) where normal b has biased exp forced to 127 ([1.0, 2.0))
        CHECK(sf32_fadd_lscale_log(f2u(-1.0f), f2u(0.2f)) == f2u(-1.0f + 1.6f));
        CHECK(sf32_fadd_lscale_log(f2u(-1.0f), f2u(1.0f)) == f2u(0.0f));
        // FLOGD: log2(m) / (m - 1) with removable singularity 1/ln(2) at m = 1.0
        CHECK(std::fabs(u2f(sf32_flogd(f2u(1.0f))) - (1.0f / std::log(2.0f))) < 1e-5f);
        CHECK(std::fabs(u2f(sf32_flogd(f2u(0.2f))) - (std::log2(1.6f) / 0.6f)) < 1e-5f);
        // FEXP(Q8.24): exp2(int32_t(s0) * 2^-24)
        CHECK(std::fabs(u2f(sf32_fexp_q824(static_cast<uint32_t>(1 << 24))) - 2.0f) < 1e-5f);
        CHECK(std::fabs(u2f(sf32_fexp_q824(static_cast<uint32_t>(-1 * (1 << 24)))) - 0.5f) < 1e-5f);

        // Full 9-op Valhall sRGB power chain across representative linear inputs
        const float xs[] = {0.01f, 0.05f, 0.2f, 0.5f, 0.75f, 1.0f};
        for (float x : xs) {
            uint32_t xu = f2u(x);
            int32_t e = sf32_frexpe(xu, NTERP_FREXP_LOG);
            uint32_t m_minus_1 = sf32_fadd_lscale_log(f2u(-1.0f), xu);
            uint32_t logd = sf32_flogd(xu);
            float log2_x = u2f(m_minus_1) * u2f(logd) + static_cast<float>(e);
            uint32_t scaled = sf32_fmul_rscale(f2u(log2_x), f2u(1.0f / 2.4f), 24);
            int32_t q824 = static_cast<int32_t>(std::lrintf(u2f(scaled)));
            float got = u2f(sf32_fexp_q824(static_cast<uint32_t>(q824)));
            float ref = std::pow(x, 1.0f / 2.4f);
            CHECK(std::fabs(got - ref) < 1e-4f);
        }
    }

    std::printf("[PASS] test_nterp_softfloat_alu: FMIN/FMAX, clamps, RSCALE, FREXPE/M, LDEXP, FRCP/FRSQ FTZ, SWAR, shifts, IDPADD, MUX, MKVEC, Valhall sRGB chain\n");
    
    // Checkpoint v84: FRSQ.f32 float 1.0f/sqrtf(f) bit-exact parity check (0x703cf6eb -> 0x2714fbeb)
    {
        const uint32_t got = sf32_frsq(0x703cf6ebu);
        if (got != 0x2714fbebu) {
            std::fprintf(stderr, "FAIL v84 sf32_frsq(0x703cf6eb) = 0x%08x, want 0x2714fbeb\n", got);
            return 1;
        }
    }

    // Checkpoint v175: FRSQ_APPROX.f32 mantissa-only lookup + DDK IEEE-754 sqrt(x) sequence
    // (Valhall FRSQ_APPROX.f32 computes 1/sqrt(FREXPM.sqrt(x)) where FREXPM.sqrt(x) in [0.25, 1.0),
    // paired with FREXPM.sqrt + FMUL_RSCALE.left + FMA_RSCALE.n + FREXPE.sqrt in ARM DDK r54p3.)
    {
        CHECK(sf32_frsq_approx(f2u(0.0f)) == 0x7F800000u);   // +0 -> +Inf
        CHECK(sf32_frsq_approx(0x80000000u) == 0xFF800000u); // -0 -> -Inf
        CHECK(sf32_frsq_approx(f2u(-1.0f)) == 0x7FC00000u);  // negative -> qNaN
        CHECK(sf32_frsq_approx(0x7F800000u) == 0x00000000u); // +Inf -> +0.0
        CHECK(sf32_frsq_approx(0x7FC00001u) == 0x7FC00000u); // NaN -> qNaN

        // Mantissa-only invariant: x = 1.0 (e=127 odd -> FREXPM.sqrt=0.25 -> 1/sqrt(0.25)=2.0)
        // and x = 4.0 (e=129 odd -> FREXPM.sqrt=0.25 -> 1/sqrt(0.25)=2.0)
        CHECK(std::fabs(u2f(sf32_frsq_approx(f2u(1.0f))) - 2.0f) < 1e-5f);
        CHECK(std::fabs(u2f(sf32_frsq_approx(f2u(4.0f))) - 2.0f) < 1e-5f);
        // x = 2.0 (e=128 even -> FREXPM.sqrt=0.5 -> 1/sqrt(0.5)=sqrt(2)=1.4142135)
        CHECK(std::fabs(u2f(sf32_frsq_approx(f2u(2.0f))) - 1.41421356f) < 1e-5f);
        // x = 0.25 (e=125 odd -> FREXPM.sqrt=0.25 -> 1/sqrt(0.25)=2.0)
        CHECK(std::fabs(u2f(sf32_frsq_approx(f2u(0.25f))) - 2.0f) < 1e-5f);

        // Full DDK r54p3 IEEE-754 sqrt(x) sequence:
        // y0 = FRSQ_APPROX(x); m = FREXPM.sqrt(x); e = FREXPE.sqrt(x);
        // sqrt(x) = LDEXP(m * y0, e)
        const float sqrt_cases[] = {0.25f, 1.0f, 2.0f, 4.0f, 9.0f, 100.0f};
        for (float x : sqrt_cases) {
            const uint32_t xu = f2u(x);
            const uint32_t y0 = sf32_frsq_approx(xu);
            const uint32_t m = sf32_frexpm(xu, NTERP_FREXP_SQRT);
            const int32_t e = sf32_frexpe(xu, NTERP_FREXP_SQRT);
            const uint32_t approx_sqrt = sf32_fmul_rscale(m, y0, e);
            CHECK(std::fabs(u2f(approx_sqrt) - std::sqrt(x)) < 1e-4f);
        }
        std::printf("[PASS] v175: sf32_frsq_approx mantissa-only lookup & DDK sqrt sequence verified\n");
    }
        test_flogd_zero_pos_inf();
    test_fround_modes_and_sign_mods();

    // Checkpoint v178: FSIN_TABLE.u6 / FCOS_TABLE.u6 64-entry u6 table semantics
    // + DDK r54p3 range-reduction & 2nd-order Taylor reconstruction of sin(x) / cos(x).
    {
        constexpr double kPi = 3.14159265358979323846;
        for (uint32_t idx = 0u; idx < 64u; ++idx) {
            // Upper bits from DDK fma(x, 2/pi, 1.5*2^19) = 0x49400000 must be ignored.
            const uint32_t raw_ddk = 0x49400000u | idx;
            const float s_got = u2f(sf32_fsin_table(raw_ddk, false));
            const float c_got = u2f(sf32_fcos_table(raw_ddk, false));
            const float s_ref = static_cast<float>(std::sin(static_cast<double>(idx) * (kPi / 32.0)));
            const float c_ref = static_cast<float>(std::cos(static_cast<double>(idx) * (kPi / 32.0)));
            CHECK(std::fabs(s_got - s_ref) < 1e-6f);
            CHECK(std::fabs(c_got - c_ref) < 1e-6f);

            // Bit 30 (.offset) adds +0.5 step (pi/64 rad).
            const float so_got = u2f(sf32_fsin_table(raw_ddk, true));
            const float co_got = u2f(sf32_fcos_table(raw_ddk, true));
            const float so_ref = static_cast<float>(std::sin((static_cast<double>(idx) + 0.5) * (kPi / 32.0)));
            const float co_ref = static_cast<float>(std::cos((static_cast<double>(idx) + 0.5) * (kPi / 32.0)));
            CHECK(std::fabs(so_got - so_ref) < 1e-6f);
            CHECK(std::fabs(co_got - co_ref) < 1e-6f);
        }

        // Exact DDK r54p3 Taylor sequence (from aio_dx11_planet sky shader):
        //   t = fma(x, 2/pi, 786432.0f)        // 1.5 * 2^19 -> 1 ULP = 1/16 quadrant
        //   k = t - 786432.0f
        //   r = fma(k, -pi/2, x)
        //   S = FSIN_TABLE.u6(bits(t)), C = FCOS_TABLE.u6(bits(t))
        //   sin(x) ~= S + r*C - 0.5*r*r*S
        //   cos(x) ~= C - r*S - 0.5*r*r*C
        const float angles[] = {-5.0f, -2.5f, -1.0f, -0.25f, 0.0f, 0.37f, 1.0f, 1.5707963f, 2.71828f, 3.1415926f, 6.0f, 12.34f};
        for (float x : angles) {
            const float t = std::fmaf(x, 0.636619747f, 786432.0f);
            const float k = t - 786432.0f;
            const float r = std::fmaf(k, -1.57079637f, x);
            const uint32_t tb = f2u(t);
            const float S = u2f(sf32_fsin_table(tb, false));
            const float C = u2f(sf32_fcos_table(tb, false));
            const float half_r2 = 0.5f * r * r;
            const float sin_est = S + r * C - half_r2 * S;
            const float cos_est = C - r * S - half_r2 * C;
            CHECK(std::fabs(sin_est - std::sin(x)) < 1e-4f);
            CHECK(std::fabs(cos_est - std::cos(x)) < 1e-4f);
        }
        std::printf("[PASS] v178: FSIN_TABLE.u6 / FCOS_TABLE.u6 64-entry table, .offset, & DDK Taylor trig verified\n");
    }
    return 0;
}

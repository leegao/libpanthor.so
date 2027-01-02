#include "lower/vh_combinators.h"

#include <cstring>

namespace v2s {

namespace {

/** Extract a 16-bit lane (lane=0 -> [15:0], lane=1 -> [31:16]) as u32 (zero- or sign-extended). */
SpvId extract_lane16(VhLowerCtx &ctx, SpvId v_u32, uint32_t lane, bool is_signed) {
    SpvModule &m = ctx.mod();
    const SpvId off = m.const_u32(lane * 16u);
    const SpvId cnt = m.const_u32(16u);
    return is_signed ? m.emit_bit_field_s_extract(ctx.t_u32(), v_u32, off, cnt)
                     : m.emit_bit_field_u_extract(ctx.t_u32(), v_u32, off, cnt);
}

/** Extract an 8-bit lane (lane=0..3) as u32 (zero- or sign-extended). */
SpvId extract_lane8(VhLowerCtx &ctx, SpvId v_u32, uint32_t lane, bool is_signed) {
    SpvModule &m = ctx.mod();
    const SpvId off = m.const_u32(lane * 8u);
    const SpvId cnt = m.const_u32(8u);
    return is_signed ? m.emit_bit_field_s_extract(ctx.t_u32(), v_u32, off, cnt)
                     : m.emit_bit_field_u_extract(ctx.t_u32(), v_u32, off, cnt);
}

/** Pack two 16-bit results (each in low 16 bits of a u32) into a single u32 without carry bleed. */
SpvId pack_v2i16(VhLowerCtx &ctx, SpvId lo_u32, SpvId hi_u32) {
    SpvModule &m = ctx.mod();
    const SpvId mask16 = m.const_u32(0xFFFFu);
    const SpvId sh16 = m.const_u32(16u);
    const SpvId lo = m.emit_bitwise_and(ctx.t_u32(), lo_u32, mask16);
    const SpvId hi = m.emit_shift_left_logical(ctx.t_u32(), m.emit_bitwise_and(ctx.t_u32(), hi_u32, mask16), sh16);
    return m.emit_bitwise_or(ctx.t_u32(), lo, hi);
}

/** Pack four 8-bit results (each in low 8 bits of a u32) into a single u32 without carry bleed. */
SpvId pack_v4i8(VhLowerCtx &ctx, const SpvId lanes[4]) {
    SpvModule &m = ctx.mod();
    const SpvId mask8 = m.const_u32(0xFFu);
    SpvId acc = m.emit_bitwise_and(ctx.t_u32(), lanes[0], mask8);
    for (uint32_t i = 1u; i < 4u; ++i) {
        const SpvId b = m.emit_bitwise_and(ctx.t_u32(), lanes[i], mask8);
        const SpvId shifted = m.emit_shift_left_logical(ctx.t_u32(), b, m.const_u32(i * 8u));
        acc = m.emit_bitwise_or(ctx.t_u32(), acc, shifted);
    }
    return acc;
}

SpvId emit_rotl32(VhLowerCtx &ctx, SpvId v_u32, SpvId sh_u32) {
    SpvModule &m = ctx.mod();
    const SpvId c0 = m.const_u32(0u);
    const SpvId c31 = m.const_u32(31u);
    const SpvId c32 = m.const_u32(32u);
    const SpvId s = m.emit_bitwise_and(ctx.t_u32(), sh_u32, c31);
    const SpvId is_zero = m.emit_i_equal(ctx.t_bool(), s, c0);
    const SpvId inv_s = m.emit_i_sub(ctx.t_u32(), c32, s);
    const SpvId rot = m.emit_bitwise_or(
        ctx.t_u32(),
        m.emit_shift_left_logical(ctx.t_u32(), v_u32, s),
        m.emit_shift_right_logical(ctx.t_u32(), v_u32, inv_s));
    return m.emit_select(ctx.t_u32(), is_zero, v_u32, rot);
}

SpvId emit_rotr32(VhLowerCtx &ctx, SpvId v_u32, SpvId sh_u32) {
    SpvModule &m = ctx.mod();
    const SpvId c0 = m.const_u32(0u);
    const SpvId c31 = m.const_u32(31u);
    const SpvId c32 = m.const_u32(32u);
    const SpvId s = m.emit_bitwise_and(ctx.t_u32(), sh_u32, c31);
    const SpvId is_zero = m.emit_i_equal(ctx.t_bool(), s, c0);
    const SpvId inv_s = m.emit_i_sub(ctx.t_u32(), c32, s);
    const SpvId rot = m.emit_bitwise_or(
        ctx.t_u32(),
        m.emit_shift_right_logical(ctx.t_u32(), v_u32, s),
        m.emit_shift_left_logical(ctx.t_u32(), v_u32, inv_s));
    return m.emit_select(ctx.t_u32(), is_zero, v_u32, rot);
}

SpvId emit_rotl64(VhLowerCtx &ctx, SpvId v_u64, SpvId sh_u64) {
    SpvModule &m = ctx.mod();
    const SpvTypeId t64 = ctx.t_u64();
    const SpvId c0 = m.const_u64(0ULL);
    const SpvId c63 = m.const_u64(63ULL);
    const SpvId c64 = m.const_u64(64ULL);
    const SpvId s = m.emit_bitwise_and(t64, sh_u64, c63);
    const SpvId is_zero = m.emit_i_equal(ctx.t_bool(), s, c0);
    const SpvId inv_s = m.emit_i_sub(t64, c64, s);
    const SpvId rot = m.emit_bitwise_or(
        t64,
        m.emit_shift_left_logical(t64, v_u64, s),
        m.emit_shift_right_logical(t64, v_u64, inv_s));
    return m.emit_select(t64, is_zero, v_u64, rot);
}

SpvId emit_rotr64(VhLowerCtx &ctx, SpvId v_u64, SpvId sh_u64) {
    SpvModule &m = ctx.mod();
    const SpvTypeId t64 = ctx.t_u64();
    const SpvId c0 = m.const_u64(0ULL);
    const SpvId c63 = m.const_u64(63ULL);
    const SpvId c64 = m.const_u64(64ULL);
    const SpvId s = m.emit_bitwise_and(t64, sh_u64, c63);
    const SpvId is_zero = m.emit_i_equal(ctx.t_bool(), s, c0);
    const SpvId inv_s = m.emit_i_sub(t64, c64, s);
    const SpvId rot = m.emit_bitwise_or(
        t64,
        m.emit_shift_right_logical(t64, v_u64, s),
        m.emit_shift_left_logical(t64, v_u64, inv_s));
    return m.emit_select(t64, is_zero, v_u64, rot);
}

/** Probe register file mapping r0..r7 -> in_buf[0..7] and FAU -> in_buf[8..11]. */
class ProbeRegFile final : public VhRegFile {
public:
    ProbeRegFile(SpvModule &mod, SpvId in_buf, SpvTypeId t_u32, SpvTypeId t_ptr_u32)
        : mod_(mod), in_buf_(in_buf), t_u32_(t_u32), t_ptr_u32_(t_ptr_u32) {
        for (uint32_t i = 0u; i < 64u; ++i) {
            gpr_[i] = SpvId{0u};
        }
    }

    SpvId read_gpr32(uint8_t reg) override {
        const uint8_t r = reg & 0x3Fu;
        if (gpr_[r].valid()) return gpr_[r];
        const SpvId loaded = load_in(r & 7u);
        gpr_[r] = loaded;
        return loaded;
    }

    void write_gpr32(uint8_t reg, SpvId val_u32) override {
        const uint8_t r = reg & 0x3Fu;
        gpr_[r] = val_u32;
        if (!has_written_) {
            first_written_reg_ = r;
            has_written_ = true;
        }
    }

    SpvId read_fau32(uint8_t fau_page, uint8_t index) override {
        (void)fau_page;
        return load_in(8u + (index & 3u));
    }

    SpvId read_special64(uint8_t fau_page, uint8_t spec_idx) override {
        (void)fau_page;
        (void)spec_idx;
        return mod_.const_u64(0ULL);
    }

    bool has_written() const noexcept { return has_written_; }
    uint8_t first_written_reg() const noexcept { return first_written_reg_; }

private:
    SpvId load_in(uint32_t idx) {
        const SpvId idxs[2] = {mod_.const_u32(0u), mod_.const_u32(idx)};
        const SpvId ptr = mod_.emit_access_chain(t_ptr_u32_, in_buf_, idxs);
        return mod_.emit_load(t_u32_, ptr);
    }

    SpvModule &mod_;
    SpvId in_buf_;
    SpvTypeId t_u32_;
    SpvTypeId t_ptr_u32_;
    SpvId gpr_[64];
    bool has_written_ = false;
    uint8_t first_written_reg_ = 0u;
};

}  // namespace

VhLowerCtx::VhLowerCtx(SpvModule &mod, VhRegFile &regs, uint8_t gpu_arch)
    : mod_(mod), regs_(regs), gpu_arch_(gpu_arch) {
    t_bool_ = mod_.type_bool();
    t_u32_ = mod_.type_int(32u, false);
    t_i32_ = mod_.type_int(32u, true);
    t_f32_ = mod_.type_float(32u);
}

SpvTypeId VhLowerCtx::t_u64() {
    if (!t_u64_.valid()) {
        mod_.require_capability(spv::Capability::Int64);
        t_u64_ = mod_.type_int(64u, false);
    }
    return t_u64_;
}

SpvTypeId VhLowerCtx::t_f16() {
    if (!t_f16_.valid()) {
        mod_.require_capability(spv::Capability::Float16);
        t_f16_ = mod_.type_float(16u);
    }
    return t_f16_;
}

SpvTypeId VhLowerCtx::t_v2f16() {
    if (!t_v2f16_.valid()) {
        t_v2f16_ = mod_.type_vector(t_f16(), 2u);
    }
    return t_v2f16_;
}

SpvTypeId VhLowerCtx::t_v2f32() {
    if (!t_v2f32_.valid()) {
        t_v2f32_ = mod_.type_vector(t_f32_, 2u);
    }
    return t_v2f32_;
}

uint32_t VhLowerCtx::small_constant_bits(uint8_t idx, uint8_t gpu_arch) noexcept {
    static constexpr uint32_t kLut[32] = {
        0x00000000u, 0xFFFFFFFFu, 0x7FFFFFFFu, 0xFAFCFDFEu,
        0x01000000u, 0x80002000u, 0x70605030u, 0xC0B0A090u,
        0x03020100u, 0x07060504u, 0x0B0A0908u, 0x0F0E0D0Cu,
        0x13121110u, 0x17161514u, 0x1B1A1918u, 0x1F1E1D1Cu,
        0x3F800000u, 0x3DCCCCCDu, 0x3EA2F983u, 0x3F317218u,
        0x40490FDBu, 0x00000000u, 0x477FFF00u, 0x5C005BF8u,
        0x2E660000u, 0x34000000u, 0x38000000u, 0x3C000000u,
        0x40000000u, 0x44000000u, 0x48000000u, 0x42480000u,
    };
    idx &= 0x1Fu;
    if (idx == 21u && gpu_arch >= 11u) {
        return 0x272428E0u;
    }
    return kLut[idx];
}

SpvId VhLowerCtx::decode_src32(uint8_t src_enc, uint8_t fau_page) {
    if (src_enc < 0x80u) {
        return regs_.read_gpr32(src_enc & 0x3Fu);
    }
    if (src_enc < 0xC0u) {
        return regs_.read_fau32(fau_page & 3u, src_enc & 0x3Fu);
    }
    if (src_enc < 0xE0u) {
        return mod_.const_u32(small_constant_bits(src_enc & 0x1Fu, gpu_arch_));
    }
    const uint8_t spec_idx = static_cast<uint8_t>((src_enc - 0xE0u) >> 1);
    const bool hi = (src_enc & 1u) != 0u;
    const SpvId val64 = regs_.read_special64(fau_page & 3u, spec_idx);
    const SpvId shifted = hi ? mod_.emit_shift_right_logical(t_u64(), val64, mod_.const_u64(32ULL)) : val64;
    return mod_.emit_u_convert(t_u32_, shifted);
}

SpvId VhLowerCtx::decode_src64_widened(uint8_t src_enc, uint8_t fau_page, uint8_t swz, bool is_signed) {
    const SpvTypeId t64 = t_u64();
    auto widen32 = [&](SpvId v32) -> SpvId {
        if (is_signed) {
            const SpvId s32 = mod_.emit_bitcast(t_i32_, v32);
            const SpvTypeId t_i64 = mod_.type_int(64u, true);
            const SpvId s64 = mod_.emit_s_convert(t_i64, s32);
            return mod_.emit_bitcast(t64, s64);
        }
        return mod_.emit_u_convert(t64, v32);
    };

    if (swz >= 2u && swz <= 7u) {
        return widen32(apply_int_widen32(decode_src32(src_enc, fau_page), swz, is_signed));
    }

    SpvId lo32{0u};
    SpvId hi32{0u};
    if (src_enc < 0x80u) {
        const uint8_t r = src_enc & 0x3Fu;
        lo32 = regs_.read_gpr32(r);
        hi32 = (r + 1u < 64u) ? regs_.read_gpr32(static_cast<uint8_t>(r + 1u)) : mod_.const_u32(0u);
    } else if (src_enc < 0xC0u) {
        const uint8_t idx = src_enc & 0x3Eu;
        lo32 = regs_.read_fau32(fau_page & 3u, idx);
        hi32 = regs_.read_fau32(fau_page & 3u, static_cast<uint8_t>(idx + 1u));
    } else if (src_enc < 0xE0u) {
        lo32 = mod_.const_u32(small_constant_bits(src_enc & 0x1Fu, gpu_arch_));
        hi32 = mod_.const_u32(0u);
    } else {
        const uint8_t spec_idx = static_cast<uint8_t>((src_enc - 0xE0u) >> 1);
        const SpvId raw64 = regs_.read_special64(fau_page & 3u, spec_idx);
        if (swz == 8u) {
            return widen32(mod_.emit_u_convert(t_u32_, raw64));
        }
        if (swz == 9u) {
            const SpvId h = mod_.emit_shift_right_logical(t64, raw64, mod_.const_u64(32ULL));
            return widen32(mod_.emit_u_convert(t_u32_, h));
        }
        return raw64;
    }

    if (swz == 8u) return widen32(lo32);
    if (swz == 9u) return widen32(hi32);
    const SpvId lo64 = mod_.emit_u_convert(t64, lo32);
    const SpvId hi64 = mod_.emit_shift_left_logical(t64, mod_.emit_u_convert(t64, hi32), mod_.const_u64(32ULL));
    return mod_.emit_bitwise_or(t64, lo64, hi64);
}

SpvId VhLowerCtx::apply_int_widen32(SpvId raw_u32, uint8_t swz, bool is_signed) {
    if (swz == 0u || swz == 8u || swz == 9u) return raw_u32;
    if (swz == 2u) return extract_lane16(*this, raw_u32, 0u, is_signed);
    if (swz == 3u) return extract_lane16(*this, raw_u32, 1u, is_signed);
    if (swz >= 4u && swz <= 7u) return extract_lane8(*this, raw_u32, swz - 4u, is_signed);
    return raw_u32;
}

SpvId VhLowerCtx::apply_v2i16_swz(SpvId raw_u32, uint8_t swz, bool is_signed) {
    if (swz == 2u) return raw_u32;
    if (swz <= 3u) {
        const SpvId h0 = extract_lane16(*this, raw_u32, 0u, false);
        const SpvId h1 = extract_lane16(*this, raw_u32, 1u, false);
        switch (swz) {
            case 0u: return pack_v2i16(*this, h0, h0);
            case 1u: return pack_v2i16(*this, h1, h0);
            case 3u: return pack_v2i16(*this, h1, h1);
            default: return raw_u32;
        }
    }
    static constexpr uint8_t kBytePairs[10][2] = {
        {0u, 0u},  //  4: b00
        {2u, 0u},  //  5: b20
        {0u, 2u},  //  6: b02
        {2u, 2u},  //  7: b22
        {1u, 1u},  //  8: b11
        {3u, 1u},  //  9: b31
        {1u, 3u},  // 10: b13
        {3u, 3u},  // 11: b33
        {0u, 1u},  // 12: b01
        {2u, 3u},  // 13: b23
    };
    if (swz >= 4u && swz <= 13u) {
        const uint8_t b_lo = kBytePairs[swz - 4u][0];
        const uint8_t b_hi = kBytePairs[swz - 4u][1];
        const SpvId lo = extract_lane8(*this, raw_u32, b_lo, is_signed);
        const SpvId hi = extract_lane8(*this, raw_u32, b_hi, is_signed);
        return pack_v2i16(*this, lo, hi);
    }
    return raw_u32;
}

static bool strict_fp_enabled() {
    static const bool enabled = []() {
        const char *e = std::getenv("VALHALL2SPIRV_STRICT_FP");
        return e && e[0] == '1';
    }();
    return enabled;
}

static uint32_t fold_f16_to_f32_bits(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return sign;
        uint32_t m = mant;
        uint32_t e = 113u;
        while ((m & 0x0400u) == 0u) {
            m <<= 1u;
            --e;
        }
        return sign | (e << 23u) | ((m & 0x03FFu) << 13u);
    }
    if (exp == 31u) {
        return (mant == 0u) ? (sign | 0x7F800000u) : (sign | 0x7FC00000u | (mant << 13u));
    }
    return sign | ((exp + 112u) << 23u) | (mant << 13u);
}

SpvId VhLowerCtx::emit_f16_bits_to_f32_bits(SpvId f16_in_low16_u32) {
    uint32_t raw_const = 0u;
    if (mod_.try_get_const_u32(f16_in_low16_u32, &raw_const)) {
        return mod_.const_u32(fold_f16_to_f32_bits(static_cast<uint16_t>(raw_const & 0xFFFFu)));
    }
    if (!strict_fp_enabled()) {
        const SpvId packed_args[1] = {f16_in_low16_u32};
        const SpvId v2f = mod_.emit_glsl_ext(t_v2f32(), spv::GLSLstd450::UnpackHalf2x16, packed_args);
        const uint32_t idx0[1] = {0u};
        return mod_.emit_bitcast(t_u32_, mod_.emit_composite_extract(t_f32_, v2f, idx0));
    }
    // Pure-integer IEEE-754 binary16 -> binary32 conversion so host backends that
    // flush fp16 subnormals to zero during OpFConvert (e.g. Mesa 22.3.6 Lavapipe)
    // still preserve subnormals and match nterp_f16_to_f32 bit-for-bit.
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c10 = mod_.const_u32(10u);
    const SpvId c13 = mod_.const_u32(13u);
    const SpvId c16 = mod_.const_u32(16u);
    const SpvId c23 = mod_.const_u32(23u);
    const SpvId h = mod_.emit_bitwise_and(t_u32_, f16_in_low16_u32, mod_.const_u32(0xFFFFu));
    const SpvId sign = mod_.emit_shift_left_logical(
        t_u32_, mod_.emit_bitwise_and(t_u32_, h, mod_.const_u32(0x8000u)), c16);
    const SpvId exp = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_shift_right_logical(t_u32_, h, c10), mod_.const_u32(0x1Fu));
    const SpvId mant = mod_.emit_bitwise_and(t_u32_, h, mod_.const_u32(0x03FFu));

    const SpvId exp_is_0 = mod_.emit_i_equal(t_bool_, exp, c0);
    const SpvId exp_is_31 = mod_.emit_i_equal(t_bool_, exp, mod_.const_u32(31u));
    const SpvId mant_is_0 = mod_.emit_i_equal(t_bool_, mant, c0);

    // Normal: sign | ((exp + 112) << 23) | (mant << 13)
    const SpvId norm_exp = mod_.emit_shift_left_logical(
        t_u32_, mod_.emit_i_add(t_u32_, exp, mod_.const_u32(112u)), c23);
    const SpvId norm_mant = mod_.emit_shift_left_logical(t_u32_, mant, c13);
    const SpvId norm_res = mod_.emit_bitwise_or(t_u32_, sign, mod_.emit_bitwise_or(t_u32_, norm_exp, norm_mant));

    // Inf / NaN: Inf -> sign | 0x7F800000; NaN -> sign | 0x7FC00000 | (mant << 13)
    const SpvId inf_res = mod_.emit_bitwise_or(t_u32_, sign, mod_.const_u32(0x7F800000u));
    const SpvId nan_res = mod_.emit_bitwise_or(
        t_u32_, mod_.emit_bitwise_or(t_u32_, sign, mod_.const_u32(0x7FC00000u)), norm_mant);
    const SpvId spec_res = mod_.emit_select(t_u32_, mant_is_0, inf_res, nan_res);

    // Subnormal (exp == 0, mant != 0): msb in [0..9], f32_exp = 103 + msb,
    // f32_mant = (mant << (23 - msb)) & 0x7FFFFF.
    const SpvId safe_mant = mod_.emit_select(t_u32_, mant_is_0, mod_.const_u32(1u), mant);
    const SpvId msb_args[1] = {safe_mant};
    const SpvId msb = mod_.emit_glsl_ext(t_u32_, spv::GLSLstd450::FindUMsb, msb_args);
    const SpvId sub_exp = mod_.emit_shift_left_logical(
        t_u32_, mod_.emit_i_add(t_u32_, mod_.const_u32(103u), msb), c23);
    const SpvId sub_shift = mod_.emit_i_sub(t_u32_, c23, msb);
    const SpvId sub_mant = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_shift_left_logical(t_u32_, safe_mant, sub_shift), mod_.const_u32(0x7FFFFFu));
    const SpvId sub_val = mod_.emit_bitwise_or(t_u32_, sign, mod_.emit_bitwise_or(t_u32_, sub_exp, sub_mant));
    const SpvId zero_or_sub = mod_.emit_select(t_u32_, mant_is_0, sign, sub_val);

    const SpvId non_spec = mod_.emit_select(t_u32_, exp_is_0, zero_or_sub, norm_res);
    return mod_.emit_select(t_u32_, exp_is_31, spec_res, non_spec);
}

SpvId VhLowerCtx::emit_f32_bits_to_f16_bits(SpvId f32_bits_u32, bool preserve_nan_sign) {
    if (!strict_fp_enabled()) {
        const SpvId f0 = mod_.emit_bitcast(t_f32_, f32_bits_u32);
        const SpvId v2f = mod_.emit_composite_construct(t_v2f32(), std::array<SpvId, 2>{f0, mod_.const_f32(0.0f)});
        const SpvId packed_args[1] = {v2f};
        const SpvId packed = mod_.emit_glsl_ext(t_u32_, spv::GLSLstd450::PackHalf2x16, packed_args);
        return mod_.emit_bitwise_and(t_u32_, packed, mod_.const_u32(0xFFFFu));
    }
    // Pure-integer IEEE-754 binary32 -> binary16 RNE conversion preserving subnormals
    // and canonicalizing all NaNs to 0x7E00 (immune to Lavapipe OpFConvert FTZ).
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId c13 = mod_.const_u32(13u);
    const SpvId sign = mod_.emit_bitwise_and(
        t_u32_, mod_.emit_shift_right_logical(t_u32_, f32_bits_u32, mod_.const_u32(16u)),
        mod_.const_u32(0x8000u));
    const SpvId abs_x = mod_.emit_bitwise_and(t_u32_, f32_bits_u32, mod_.const_u32(0x7FFFFFFFu));

    const SpvId is_nan = mod_.emit_u_greater_than(t_bool_, abs_x, mod_.const_u32(0x7F800000u));
    const SpvId is_ovf = mod_.emit_u_greater_than_equal(t_bool_, abs_x, mod_.const_u32(0x477FF000u));
    const SpvId is_norm = mod_.emit_u_greater_than_equal(t_bool_, abs_x, mod_.const_u32(0x38800000u));
    const SpvId is_tiny = mod_.emit_u_less_than_equal(t_bool_, abs_x, mod_.const_u32(0x33000000u));

    // Normal range: abs_x in [0x38800000, 0x477FF000) -> RNE via round_bias = 0x0FFF + ((raw >> 13) & 1).
    const SpvId raw = mod_.emit_i_sub(t_u32_, abs_x, mod_.const_u32(0x38000000u));
    const SpvId norm_lsb = mod_.emit_bitwise_and(t_u32_, mod_.emit_shift_right_logical(t_u32_, raw, c13), c1);
    const SpvId norm_bias = mod_.emit_i_add(t_u32_, mod_.const_u32(0x0FFFu), norm_lsb);
    const SpvId norm_mag = mod_.emit_shift_right_logical(t_u32_, mod_.emit_i_add(t_u32_, raw, norm_bias), c13);

    // Subnormal range: abs_x in (0x33000000, 0x38800000) -> exp in [102..112], shift = 126 - exp in [14..24].
    const SpvId exp32 = mod_.emit_shift_right_logical(t_u32_, abs_x, mod_.const_u32(23u));
    const SpvId safe_exp = mod_.emit_select(
        t_u32_, mod_.emit_logical_or(t_bool_, is_norm, is_tiny), mod_.const_u32(112u), exp32);
    const SpvId shift = mod_.emit_i_sub(t_u32_, mod_.const_u32(126u), safe_exp);
    const SpvId sig = mod_.emit_bitwise_or(
        t_u32_, mod_.const_u32(0x00800000u), mod_.emit_bitwise_and(t_u32_, abs_x, mod_.const_u32(0x007FFFFFu)));
    const SpvId q = mod_.emit_shift_right_logical(t_u32_, sig, shift);
    const SpvId rem_mask = mod_.emit_i_sub(t_u32_, mod_.emit_shift_left_logical(t_u32_, c1, shift), c1);
    const SpvId rem = mod_.emit_bitwise_and(t_u32_, sig, rem_mask);
    const SpvId half = mod_.emit_shift_left_logical(t_u32_, c1, mod_.emit_i_sub(t_u32_, shift, c1));
    const SpvId gt_half = mod_.emit_u_greater_than(t_bool_, rem, half);
    const SpvId eq_half_odd = mod_.emit_logical_and(
        t_bool_, mod_.emit_i_equal(t_bool_, rem, half),
        mod_.emit_i_not_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, q, c1), c0));
    const SpvId round_up = mod_.emit_select(t_u32_, mod_.emit_logical_or(t_bool_, gt_half, eq_half_odd), c1, c0);
    const SpvId sub_mag = mod_.emit_select(t_u32_, is_tiny, c0, mod_.emit_i_add(t_u32_, q, round_up));

    const SpvId fin_mag = mod_.emit_select(t_u32_, is_norm, norm_mag, sub_mag);
    const SpvId mag = mod_.emit_select(t_u32_, is_ovf, mod_.const_u32(0x7C00u), fin_mag);
    const SpvId signed_res = mod_.emit_bitwise_or(t_u32_, sign, mag);
    const SpvId qnan = preserve_nan_sign
                           ? mod_.emit_bitwise_or(t_u32_, sign, mod_.const_u32(0x7E00u))
                           : mod_.const_u32(0x7E00u);
    return mod_.emit_select(t_u32_, is_nan, qnan, signed_res);
}

SpvId VhLowerCtx::emit_canon_nan_f32_bits(SpvId f32_bits_u32) {
    if (!strict_fp_enabled()) return f32_bits_u32;
    const SpvId abs_b = mod_.emit_bitwise_and(t_u32_, f32_bits_u32, mod_.const_u32(0x7FFFFFFFu));
    const SpvId is_nan = mod_.emit_u_greater_than(t_bool_, abs_b, mod_.const_u32(0x7F800000u));
    return mod_.emit_select(t_u32_, is_nan, mod_.const_u32(0x7FC00000u), f32_bits_u32);
}

SpvId VhLowerCtx::emit_canon_nan_v2f16_bits(SpvId v2f16_bits_u32) {
    if (!strict_fp_enabled()) return v2f16_bits_u32;
    const SpvId mask_lo = mod_.const_u32(0xFFFFu);
    const SpvId mask_abs = mod_.const_u32(0x7FFFu);
    const SpvId c_inf = mod_.const_u32(0x7C00u);
    const SpvId c_qnan = mod_.const_u32(0x7E00u);
    const SpvId lo = mod_.emit_bitwise_and(t_u32_, v2f16_bits_u32, mask_lo);
    const SpvId lo_nan = mod_.emit_u_greater_than(
        t_bool_, mod_.emit_bitwise_and(t_u32_, lo, mask_abs), c_inf);
    const SpvId lo_c = mod_.emit_select(t_u32_, lo_nan, c_qnan, lo);
    const SpvId hi = mod_.emit_shift_right_logical(t_u32_, v2f16_bits_u32, mod_.const_u32(16u));
    const SpvId hi_nan = mod_.emit_u_greater_than(
        t_bool_, mod_.emit_bitwise_and(t_u32_, hi, mask_abs), c_inf);
    const SpvId hi_c = mod_.emit_select(t_u32_, hi_nan, c_qnan, hi);
    return mod_.emit_bitwise_or(
        t_u32_, lo_c, mod_.emit_shift_left_logical(t_u32_, hi_c, mod_.const_u32(16u)));
}

SpvId VhLowerCtx::emit_ftz_f32_bits(SpvId f32_bits_u32) {
    if (!strict_fp_enabled()) return f32_bits_u32;
    const SpvId exp_mask = mod_.const_u32(0x7F800000u);
    const SpvId sign_mask = mod_.const_u32(0x80000000u);
    const SpvId exp_bits = mod_.emit_bitwise_and(t_u32_, f32_bits_u32, exp_mask);
    const SpvId is_sub = mod_.emit_i_equal(t_bool_, exp_bits, mod_.const_u32(0u));
    const SpvId signed_zero = mod_.emit_bitwise_and(t_u32_, f32_bits_u32, sign_mask);
    return mod_.emit_select(t_u32_, is_sub, signed_zero, f32_bits_u32);
}

SpvId VhLowerCtx::apply_fp32_mod(SpvId raw_u32, uint8_t swz, bool do_abs, bool do_neg, bool ftz_in) {
    SpvId bits = raw_u32;
    if (swz == 1u) {
        bits = emit_f16_bits_to_f32_bits(bits);
    } else if (swz == 2u) {
        const SpvId hi = mod_.emit_shift_right_logical(t_u32_, bits, mod_.const_u32(16u));
        bits = emit_f16_bits_to_f32_bits(hi);
    }
    // Valhall invariant: .abs is applied strictly BEFORE .neg so -|x| is always non-positive.
    uint32_t cval = 0u;
    if ((do_abs || do_neg) && mod_.try_get_const_u32(bits, &cval)) {
        if (do_abs) cval &= 0x7FFFFFFFu;
        if (do_neg) cval ^= 0x80000000u;
        bits = mod_.const_u32(cval);
    } else if ((do_abs || do_neg) && !strict_fp_enabled()) {
        SpvId f = mod_.emit_bitcast(t_f32_, bits);
        if (do_abs) {
            const SpvId args[1] = {f};
            f = mod_.emit_glsl_ext(t_f32_, spv::GLSLstd450::FAbs, args);
        }
        if (do_neg) {
            f = mod_.emit_f_negate(t_f32_, f);
        }
        bits = mod_.emit_bitcast(t_u32_, f);
    } else {
        if (do_abs) {
            bits = mod_.emit_bitwise_and(t_u32_, bits, mod_.const_u32(0x7FFFFFFFu));
        }
        if (do_neg) {
            bits = mod_.emit_bitwise_xor(t_u32_, bits, mod_.const_u32(0x80000000u));
        }
    }
    if (ftz_in) {
        bits = emit_ftz_f32_bits(bits);
    }
    return bits;
}

SpvId VhLowerCtx::apply_v2f16_mod(SpvId raw_u32, uint8_t swz, bool do_abs, bool do_neg) {
    SpvId v = apply_v2i16_swz(raw_u32, swz & 3u, false);
    if (do_abs) {
        v = mod_.emit_bitwise_and(t_u32_, v, mod_.const_u32(0x7FFF7FFFu));
    }
    if (do_neg) {
        v = mod_.emit_bitwise_xor(t_u32_, v, mod_.const_u32(0x80008000u));
    }
    return v;
}

SpvId VhLowerCtx::emit_shift_sat_lsl32(SpvId val_u32, SpvId amt_u32) {
    /* On Mali Valhall, 32-bit SHIFT_BITWISE_I32 wraps the shift amount modulo 32 (low 5 bits). */
    const SpvId safe_amt = mod_.emit_bitwise_and(t_u32_, amt_u32, mod_.const_u32(31u));
    return mod_.emit_shift_left_logical(t_u32_, val_u32, safe_amt);
}

SpvId VhLowerCtx::emit_shift_sat_lsr32(SpvId val_u32, SpvId amt_u32) {
    const SpvId safe_amt = mod_.emit_bitwise_and(t_u32_, amt_u32, mod_.const_u32(31u));
    return mod_.emit_shift_right_logical(t_u32_, val_u32, safe_amt);
}

SpvId VhLowerCtx::emit_shift_sat_asr32(SpvId val_u32, SpvId amt_u32) {
    const SpvId safe_amt = mod_.emit_bitwise_and(t_u32_, amt_u32, mod_.const_u32(31u));
    return mod_.emit_shift_right_arithmetic(t_u32_, val_u32, safe_amt);
}

SpvId VhLowerCtx::emit_f32_to_s32_sat(SpvId f32_bits_u32) {
    // Guard against NaN (-> 0) and out-of-range saturation at exact float boundary 2147483520.0f.
    const SpvId f = mod_.emit_bitcast(t_f32_, f32_bits_u32);
    const SpvId is_nan = mod_.emit_f_unord_not_equal(t_bool_, f, f);
    const SpvId f_min = mod_.const_f32_bits(0xCF000000u);  // -2147483648.0f
    const SpvId f_max = mod_.const_f32_bits(0x4EFFFFFFu);  // +2147483520.0f (largest float < 2^31)
    const SpvId too_low = mod_.emit_f_ord_less_than_equal(t_bool_, f, f_min);
    const SpvId too_high = mod_.emit_f_ord_greater_than(t_bool_, f, f_max);

    const SpvId clamped_lo = mod_.emit_select(t_f32_, too_low, mod_.const_f32_bits(0u), f);
    const SpvId clamped_hi = mod_.emit_select(t_f32_, too_high, mod_.const_f32_bits(0u), clamped_lo);
    const SpvId safe_f = mod_.emit_select(t_f32_, is_nan, mod_.const_f32_bits(0u), clamped_hi);
    const SpvId converted = mod_.emit_bitcast(t_u32_, mod_.emit_convert_f_to_s(t_i32_, safe_f));

    const SpvId r1 = mod_.emit_select(t_u32_, too_high, mod_.const_u32(0x7FFFFFFFu), converted);
    const SpvId r2 = mod_.emit_select(t_u32_, too_low, mod_.const_u32(0x80000000u), r1);
    return mod_.emit_select(t_u32_, is_nan, mod_.const_u32(0u), r2);
}

SpvId VhLowerCtx::emit_f32_to_u32_sat(SpvId f32_bits_u32) {
    // Guard against NaN / negative (-> 0) and saturation at exact float boundary 4294967040.0f.
    const SpvId f = mod_.emit_bitcast(t_f32_, f32_bits_u32);
    const SpvId is_nan = mod_.emit_f_unord_not_equal(t_bool_, f, f);
    const SpvId f_zero = mod_.const_f32_bits(0u);
    const SpvId f_max = mod_.const_f32_bits(0x4F7FFFFFu);  // 4294967040.0f (largest float < 2^32)
    const SpvId too_low = mod_.emit_f_ord_less_than_equal(t_bool_, f, f_zero);
    const SpvId too_high = mod_.emit_f_ord_greater_than(t_bool_, f, f_max);

    const SpvId bad_or_zero = mod_.emit_logical_or(t_bool_, is_nan, too_low);
    const SpvId safe_f = mod_.emit_select(
        t_f32_, mod_.emit_logical_or(t_bool_, bad_or_zero, too_high), f_zero, f);
    const SpvId converted = mod_.emit_convert_f_to_u(t_u32_, safe_f);
    const SpvId r1 = mod_.emit_select(t_u32_, too_high, mod_.const_u32(0xFFFFFFFFu), converted);
    return mod_.emit_select(t_u32_, bad_or_zero, mod_.const_u32(0u), r1);
}

SpvId VhLowerCtx::emit_safe_sdiv32(SpvId num_u32, SpvId den_u32) {
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId c_neg1 = mod_.const_u32(0xFFFFFFFFu);
    const SpvId c_intmin = mod_.const_u32(0x80000000u);
    const SpvId is_zero = mod_.emit_i_equal(t_bool_, den_u32, c0);
    const SpvId is_ovf = mod_.emit_logical_and(
        t_bool_,
        mod_.emit_i_equal(t_bool_, num_u32, c_intmin),
        mod_.emit_i_equal(t_bool_, den_u32, c_neg1));
    const SpvId unsafe = mod_.emit_logical_or(t_bool_, is_zero, is_ovf);
    const SpvId safe_den = mod_.emit_select(t_u32_, unsafe, c1, den_u32);
    const SpvId q = mod_.emit_bitcast(
        t_u32_,
        mod_.emit_s_div(t_i32_, mod_.emit_bitcast(t_i32_, num_u32), mod_.emit_bitcast(t_i32_, safe_den)));
    const SpvId r1 = mod_.emit_select(t_u32_, is_ovf, c_intmin, q);
    return mod_.emit_select(t_u32_, is_zero, c0, r1);
}

SpvId VhLowerCtx::emit_safe_udiv32(SpvId num_u32, SpvId den_u32) {
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId is_zero = mod_.emit_i_equal(t_bool_, den_u32, c0);
    const SpvId safe_den = mod_.emit_select(t_u32_, is_zero, c1, den_u32);
    const SpvId q = mod_.emit_u_div(t_u32_, num_u32, safe_den);
    return mod_.emit_select(t_u32_, is_zero, c0, q);
}

SpvId VhLowerCtx::emit_safe_srem32(SpvId num_u32, SpvId den_u32) {
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId c_neg1 = mod_.const_u32(0xFFFFFFFFu);
    const SpvId c_intmin = mod_.const_u32(0x80000000u);
    const SpvId is_zero = mod_.emit_i_equal(t_bool_, den_u32, c0);
    const SpvId is_ovf = mod_.emit_logical_and(
        t_bool_,
        mod_.emit_i_equal(t_bool_, num_u32, c_intmin),
        mod_.emit_i_equal(t_bool_, den_u32, c_neg1));
    const SpvId unsafe = mod_.emit_logical_or(t_bool_, is_zero, is_ovf);
    const SpvId safe_den = mod_.emit_select(t_u32_, unsafe, c1, den_u32);
    const SpvId rem = mod_.emit_bitcast(
        t_u32_,
        mod_.emit_s_rem(t_i32_, mod_.emit_bitcast(t_i32_, num_u32), mod_.emit_bitcast(t_i32_, safe_den)));
    return mod_.emit_select(t_u32_, unsafe, c0, rem);
}

SpvId VhLowerCtx::emit_safe_urem32(SpvId num_u32, SpvId den_u32) {
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId c1 = mod_.const_u32(1u);
    const SpvId is_zero = mod_.emit_i_equal(t_bool_, den_u32, c0);
    const SpvId safe_den = mod_.emit_select(t_u32_, is_zero, c1, den_u32);
    const SpvId rem = mod_.emit_u_mod(t_u32_, num_u32, safe_den);
    return mod_.emit_select(t_u32_, is_zero, c0, rem);
}

SpvId VhLowerCtx::emit_fmin_ieee32(SpvId a_bits_u32, SpvId b_bits_u32) {
    const SpvId fa = mod_.emit_bitcast(t_f32_, a_bits_u32);
    const SpvId fb = mod_.emit_bitcast(t_f32_, b_bits_u32);
    const SpvId args[2] = {fa, fb};
    const SpvId nmin_bits = mod_.emit_bitcast(t_u32_, mod_.emit_glsl_ext(t_f32_, spv::GLSLstd450::NMin, args));
    // IEEE-754-2008 signed-zero tie: min(-0.0, +0.0) == -0.0.
    const SpvId abs_mask = mod_.const_u32(0x7FFFFFFFu);
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId both_zero = mod_.emit_logical_and(
        t_bool_,
        mod_.emit_i_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, a_bits_u32, abs_mask), c0),
        mod_.emit_i_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, b_bits_u32, abs_mask), c0));
    const SpvId zero_min = mod_.emit_bitwise_or(t_u32_, a_bits_u32, b_bits_u32);
    return emit_canon_nan_f32_bits(mod_.emit_select(t_u32_, both_zero, zero_min, nmin_bits));
}

SpvId VhLowerCtx::emit_fmax_ieee32(SpvId a_bits_u32, SpvId b_bits_u32) {
    const SpvId fa = mod_.emit_bitcast(t_f32_, a_bits_u32);
    const SpvId fb = mod_.emit_bitcast(t_f32_, b_bits_u32);
    const SpvId args[2] = {fa, fb};
    const SpvId nmax_bits = mod_.emit_bitcast(t_u32_, mod_.emit_glsl_ext(t_f32_, spv::GLSLstd450::NMax, args));
    // IEEE-754-2008 signed-zero tie: max(-0.0, +0.0) == +0.0.
    const SpvId abs_mask = mod_.const_u32(0x7FFFFFFFu);
    const SpvId c0 = mod_.const_u32(0u);
    const SpvId both_zero = mod_.emit_logical_and(
        t_bool_,
        mod_.emit_i_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, a_bits_u32, abs_mask), c0),
        mod_.emit_i_equal(t_bool_, mod_.emit_bitwise_and(t_u32_, b_bits_u32, abs_mask), c0));
    const SpvId zero_max = mod_.emit_bitwise_and(t_u32_, a_bits_u32, b_bits_u32);
    return emit_canon_nan_f32_bits(mod_.emit_select(t_u32_, both_zero, zero_max, nmax_bits));
}

SpvId VhLowerCtx::emit_fclamp_f32_bits(SpvId f32_bits_u32, uint8_t clamp_mode) {
    if (clamp_mode == 0u) return f32_bits_u32;
    const SpvId f = mod_.emit_bitcast(t_f32_, f32_bits_u32);
    const SpvId f0 = mod_.const_f32_bits(0x00000000u);
    const SpvId f1 = mod_.const_f32_bits(0x3F800000u);
    const SpvId fm1 = mod_.const_f32_bits(0xBF800000u);
    if (clamp_mode == 1u) {
        // clamp_0_inf: max(0.0, x) with NaN -> 0.0
        const SpvId is_nan = mod_.emit_f_unord_not_equal(t_bool_, f, f);
        const SpvId args[2] = {f, f0};
        const SpvId mx = mod_.emit_glsl_ext(t_f32_, spv::GLSLstd450::NMax, args);
        return mod_.emit_bitcast(t_u32_, mod_.emit_select(t_f32_, is_nan, f0, mx));
    }
    if (clamp_mode == 2u) {
        // clamp_m1_1: clamp(x, -1.0, 1.0) with NaN -> -1.0f (matches DDK _mali_clamp1_sf32)
        const SpvId is_nan = mod_.emit_f_unord_not_equal(t_bool_, f, f);
        const SpvId args[3] = {f, fm1, f1};
        const SpvId cl = mod_.emit_glsl_ext(t_f32_, spv::GLSLstd450::NClamp, args);
        return mod_.emit_bitcast(t_u32_, mod_.emit_select(t_f32_, is_nan, fm1, cl));
    }
    // clamp_0_1: clamp(x, 0.0, 1.0) with NaN -> 0.0
    const SpvId is_nan = mod_.emit_f_unord_not_equal(t_bool_, f, f);
    const SpvId args[3] = {f, f0, f1};
    const SpvId cl = mod_.emit_glsl_ext(t_f32_, spv::GLSLstd450::NClamp, args);
    return mod_.emit_bitcast(t_u32_, mod_.emit_select(t_f32_, is_nan, f0, cl));
}

SpvId VhLowerCtx::emit_fmin_ieee_v2f16(SpvId va_bits_u32, SpvId vb_bits_u32) {
    // Widen each fp16 lane via exact integer f16->f32 so Lavapipe preserves subnormals
    // and canonicalizes fp16 NaNs to 0x7E00.
    SpvId lanes[2];
    for (uint32_t h = 0u; h < 2u; ++h) {
        const SpvId la = emit_f16_bits_to_f32_bits(extract_lane16(*this, va_bits_u32, h, false));
        const SpvId lb = emit_f16_bits_to_f32_bits(extract_lane16(*this, vb_bits_u32, h, false));
        lanes[h] = emit_f32_bits_to_f16_bits(emit_fmin_ieee32(la, lb));
    }
    return pack_v2i16(*this, lanes[0], lanes[1]);
}

SpvId VhLowerCtx::emit_fmax_ieee_v2f16(SpvId va_bits_u32, SpvId vb_bits_u32) {
    SpvId lanes[2];
    for (uint32_t h = 0u; h < 2u; ++h) {
        const SpvId la = emit_f16_bits_to_f32_bits(extract_lane16(*this, va_bits_u32, h, false));
        const SpvId lb = emit_f16_bits_to_f32_bits(extract_lane16(*this, vb_bits_u32, h, false));
        lanes[h] = emit_f32_bits_to_f16_bits(emit_fmax_ieee32(la, lb));
    }
    return pack_v2i16(*this, lanes[0], lanes[1]);
}

SpvId VhLowerCtx::emit_fclamp_v2f16_bits(SpvId v2f16_bits_u32, uint8_t clamp_mode) {
    if (clamp_mode == 0u) return v2f16_bits_u32;
    if (clamp_mode == 1u) {
        const SpvId c_inf = mod_.const_u32(0x7C00u);
        const SpvId c0 = mod_.const_u32(0u);
        SpvId lanes[2];
        for (uint32_t h = 0u; h < 2u; ++h) {
            const SpvId lx = extract_lane16(*this, v2f16_bits_u32, h, false);
            const SpvId gt_inf = mod_.emit_u_greater_than(t_bool_, lx, c_inf);
            lanes[h] = mod_.emit_select(t_u32_, gt_inf, c0, lx);
        }
        return pack_v2i16(*this, lanes[0], lanes[1]);
    }
    SpvId lanes[2];
    for (uint32_t h = 0u; h < 2u; ++h) {
        const SpvId f32_b = emit_f16_bits_to_f32_bits(extract_lane16(*this, v2f16_bits_u32, h, false));
        lanes[h] = emit_f32_bits_to_f16_bits(emit_fclamp_f32_bits(f32_b, clamp_mode));
    }
    return pack_v2i16(*this, lanes[0], lanes[1]);
}

SpvId VhLowerCtx::emit_icmp32_bool(SpvId a_u32, SpvId b_u32, uint8_t cmpf, bool is_signed) {
    switch (cmpf & 7u) {
        case 0u: return mod_.emit_i_equal(t_bool_, a_u32, b_u32);
        case 1u: return is_signed ? mod_.emit_s_greater_than(t_bool_, a_u32, b_u32)
                                  : mod_.emit_u_greater_than(t_bool_, a_u32, b_u32);
        case 2u: return is_signed ? mod_.emit_s_greater_than_equal(t_bool_, a_u32, b_u32)
                                  : mod_.emit_u_greater_than_equal(t_bool_, a_u32, b_u32);
        case 3u: return mod_.emit_i_not_equal(t_bool_, a_u32, b_u32);
        case 4u: return is_signed ? mod_.emit_s_less_than(t_bool_, a_u32, b_u32)
                                  : mod_.emit_u_less_than(t_bool_, a_u32, b_u32);
        case 5u: return is_signed ? mod_.emit_s_less_than_equal(t_bool_, a_u32, b_u32)
                                  : mod_.emit_u_less_than_equal(t_bool_, a_u32, b_u32);
        case 6u: return mod_.emit_i_not_equal(t_bool_, a_u32, b_u32);
        case 7u: return mod_.const_bool(true);
        default: return mod_.const_bool(false);
    }
}

SpvId VhLowerCtx::emit_fcmp32_bool(SpvId a_bits_u32, SpvId b_bits_u32, uint8_t cmpf) {
    const SpvId fa = mod_.emit_bitcast(t_f32_, a_bits_u32);
    const SpvId fb = mod_.emit_bitcast(t_f32_, b_bits_u32);
    switch (cmpf & 7u) {
        case 0u: return mod_.emit_f_ord_equal(t_bool_, fa, fb);
        case 1u: return mod_.emit_f_ord_greater_than(t_bool_, fa, fb);
        case 2u: return mod_.emit_f_ord_greater_than_equal(t_bool_, fa, fb);
        case 3u: return mod_.emit_f_unord_not_equal(t_bool_, fa, fb);
        case 4u: return mod_.emit_f_ord_less_than(t_bool_, fa, fb);
        case 5u: return mod_.emit_f_ord_less_than_equal(t_bool_, fa, fb);
        case 6u: {
            const SpvId oa = mod_.emit_f_ord_equal(t_bool_, fa, fa);
            const SpvId ob = mod_.emit_f_ord_equal(t_bool_, fb, fb);
            return mod_.emit_logical_and(t_bool_, oa, ob);
        }
        case 7u: {
            const SpvId na = mod_.emit_f_unord_not_equal(t_bool_, fa, fa);
            const SpvId nb = mod_.emit_f_unord_not_equal(t_bool_, fb, fb);
            return mod_.emit_logical_or(t_bool_, na, nb);
        }
        default: return mod_.const_bool(false);
    }
}

SpvId VhLowerCtx::emit_fcmp16_bool(SpvId fa_f16, SpvId fb_f16, uint8_t cmpf) {
    switch (cmpf & 7u) {
        case 0u: return mod_.emit_f_ord_equal(t_bool_, fa_f16, fb_f16);
        case 1u: return mod_.emit_f_ord_greater_than(t_bool_, fa_f16, fb_f16);
        case 2u: return mod_.emit_f_ord_greater_than_equal(t_bool_, fa_f16, fb_f16);
        case 3u: return mod_.emit_f_unord_not_equal(t_bool_, fa_f16, fb_f16);
        case 4u: return mod_.emit_f_ord_less_than(t_bool_, fa_f16, fb_f16);
        case 5u: return mod_.emit_f_ord_less_than_equal(t_bool_, fa_f16, fb_f16);
        case 6u: {
            const SpvId oa = mod_.emit_f_ord_equal(t_bool_, fa_f16, fa_f16);
            const SpvId ob = mod_.emit_f_ord_equal(t_bool_, fb_f16, fb_f16);
            return mod_.emit_logical_and(t_bool_, oa, ob);
        }
        case 7u: {
            const SpvId na = mod_.emit_f_unord_not_equal(t_bool_, fa_f16, fa_f16);
            const SpvId nb = mod_.emit_f_unord_not_equal(t_bool_, fb_f16, fb_f16);
            return mod_.emit_logical_or(t_bool_, na, nb);
        }
        default: return mod_.const_bool(false);
    }
}

SpvId VhLowerCtx::emit_pack_cmp_result32(SpvId cond_bool, uint32_t rt) {
    const SpvId t_val = (rt == 2u) ? mod_.const_u32(0xFFFFFFFFu)
                                   : (rt == 1u ? mod_.const_u32(0x3F800000u) : mod_.const_u32(1u));
    return mod_.emit_select(t_u32_, cond_bool, t_val, mod_.const_u32(0u));
}

SpvId VhLowerCtx::emit_pack_cmp_result16(SpvId cond_bool, uint32_t rt) {
    const SpvId t_val = (rt == 2u) ? mod_.const_u32(0xFFFFu)
                                   : (rt == 1u ? mod_.const_u32(0x3C00u) : mod_.const_u32(1u));
    return mod_.emit_select(t_u32_, cond_bool, t_val, mod_.const_u32(0u));
}

SpvId VhLowerCtx::emit_clz32(SpvId val_u32) {
    const SpvId args[1] = {val_u32};
    const SpvId msb = mod_.emit_glsl_ext(t_u32_, spv::GLSLstd450::FindUMsb, args);
    const SpvId is_zero = mod_.emit_i_equal(t_bool_, val_u32, mod_.const_u32(0u));
    const SpvId clz = mod_.emit_i_sub(t_u32_, mod_.const_u32(31u), msb);
    return mod_.emit_select(t_u32_, is_zero, mod_.const_u32(32u), clz);
}

SpvId VhLowerCtx::emit_stage_c32(SpvId prev_u32, SpvId core_u32, uint8_t dest_kind, uint8_t dest_width) {
    if (dest_kind == VH_DEST_STAGING) {
        return core_u32;
    }
    const SpvId mask_lo = mod_.const_u32(0x0000FFFFu);
    const SpvId mask_hi = mod_.const_u32(0xFFFF0000u);
    const SpvId sh16 = mod_.const_u32(16u);

    if (dest_kind == VH_DEST_FULL32) {
        if (dest_width == 3u) {
            return core_u32;
        }
        // Mirror nterp_stage_c_write32: FULL32 with dest_width 0/1/2 narrows f32 -> fp16 into h01/h0/h1.
        const SpvId hu = mod_.emit_bitwise_and(t_u32_, emit_f32_bits_to_f16_bits(core_u32, true), mask_lo);
        if (dest_width == 0u) {
            return mod_.emit_bitwise_or(t_u32_, hu, mod_.emit_shift_left_logical(t_u32_, hu, sh16));
        }
        if (dest_width == 1u) {
            return mod_.emit_bitwise_or(t_u32_, mod_.emit_bitwise_and(t_u32_, prev_u32, mask_hi), hu);
        }
        if (dest_width == 2u) {
            return mod_.emit_bitwise_or(
                t_u32_,
                mod_.emit_bitwise_and(t_u32_, prev_u32, mask_lo),
                mod_.emit_shift_left_logical(t_u32_, hu, sh16));
        }
        return core_u32;
    }

    if (dest_kind == VH_DEST_PACKED_V2_MASK) {
        if (dest_width == 1u) {
            // h0: preserve prev[31:16], write core[15:0]
            return mod_.emit_bitwise_or(
                t_u32_,
                mod_.emit_bitwise_and(t_u32_, prev_u32, mask_hi),
                mod_.emit_bitwise_and(t_u32_, core_u32, mask_lo));
        }
        if (dest_width == 2u) {
            // h1 (NEW-1): preserve prev[15:0], write core[31:16] in-place
            return mod_.emit_bitwise_or(
                t_u32_,
                mod_.emit_bitwise_and(t_u32_, prev_u32, mask_lo),
                mod_.emit_bitwise_and(t_u32_, core_u32, mask_hi));
        }
        return core_u32;
    }
    if (dest_kind == VH_DEST_SCALAR_H1) {
        if (dest_width == 0u) {
            // h01: replicate core[15:0] into both halves
            const SpvId lo = mod_.emit_bitwise_and(t_u32_, core_u32, mask_lo);
            const SpvId hi = mod_.emit_shift_left_logical(t_u32_, lo, sh16);
            return mod_.emit_bitwise_or(t_u32_, hi, lo);
        }
        if (dest_width == 1u) {
            // h0: preserve prev[31:16], write core[15:0]
            return mod_.emit_bitwise_or(
                t_u32_,
                mod_.emit_bitwise_and(t_u32_, prev_u32, mask_hi),
                mod_.emit_bitwise_and(t_u32_, core_u32, mask_lo));
        }
        if (dest_width == 2u) {
            // scalar_h1 (NEW-1): preserve prev[15:0], shift core[15:0] into [31:16]
            const SpvId shifted = mod_.emit_shift_left_logical(
                t_u32_, mod_.emit_bitwise_and(t_u32_, core_u32, mask_lo), sh16);
            return mod_.emit_bitwise_or(
                t_u32_, mod_.emit_bitwise_and(t_u32_, prev_u32, mask_lo), shifted);
        }
        // dest_width == 3 (none): write full 32-bit result (matches nterp_stage_c_write32)
        return core_u32;
    }
    return core_u32;
}

void VhLowerCtx::commit_stage_c32(const VhInsn &insn, const VhLowerRule &rule, SpvId core_u32) {
    const VhOpMeta &meta = kVhOpMeta[insn.opcode];
    const uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    if (dst_reg >= 64u) return;
    uint8_t dw = (meta.dest_width_w > 0u) ? insn.dest_width : 3u;
    uint8_t dk = insn.dest_kind;
    if (rule.dw_policy == VH_DWPOL_MOV_IMM_V2 && meta.dest_width_w > 0u && dw != 3u) {
        dk = VH_DEST_PACKED_V2_MASK;
    } else if (rule.dw_policy == VH_DWPOL_FORCE_FULL32 && dk == VH_DEST_FULL32) {
        dw = 3u;
    }
    if ((dk == VH_DEST_FULL32 && dw == 3u) || dk == VH_DEST_STAGING) {
        regs_.write_gpr32(dst_reg, core_u32);
        return;
    }
    const SpvId prev = regs_.read_gpr32(dst_reg);
    regs_.write_gpr32(dst_reg, emit_stage_c32(prev, core_u32, dk, dw));
}

void VhLowerCtx::commit_stage_c64(const VhInsn &insn, SpvId val_u64) {
    const uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    if (dst_reg + 1u >= 64u) return;
    const SpvId lo = mod_.emit_u_convert(t_u32_, val_u64);
    const SpvId hi = mod_.emit_u_convert(
        t_u32_, mod_.emit_shift_right_logical(t_u64(), val_u64, mod_.const_u64(32ULL)));
    regs_.write_gpr32(dst_reg, lo);
    regs_.write_gpr32(static_cast<uint8_t>(dst_reg + 1u), hi);
}

bool vh_lower_alu64_dispatch(VhLowerCtx &ctx, const VhInsn &insn, const VhLowerRule &rule) {
    SpvModule &m = ctx.mod();
    const SpvTypeId t64 = ctx.t_u64();
    const bool is_signed = (rule.stage_flags & kVhRuleSigned) != 0u;
    const SpvId a = ctx.decode_src64_widened(insn.src[0], insn.fau_page, insn.swz[0], is_signed);
    const SpvId b = (insn.num_srcs >= 2u)
                        ? ctx.decode_src64_widened(insn.src[1], insn.fau_page, insn.swz[1], is_signed)
                        : m.const_u64(0ULL);
    const SpvId c = (insn.src[2] != 0xFFu)
                        ? ctx.decode_src64_widened(insn.src[2], insn.fau_page, insn.swz[2], is_signed)
                        : m.const_u64(0ULL);

    const bool not2 = (rule.stage_flags & kVhRuleNot2) && (((insn.raw >> 35) & 1u) != 0u);
    const bool not_res = (rule.stage_flags & kVhRuleNotRes) && (((insn.raw >> 30) & 1u) != 0u);
    const SpvId c2 = not2 ? m.emit_not(t64, c) : c;
    const SpvId sh = m.emit_bitwise_and(t64, b, m.const_u64(63ULL));

    SpvId r = a;
    switch (rule.op) {
        case VH_LOP_IADD: r = m.emit_i_add(t64, a, b); break;
        case VH_LOP_ISUB: r = m.emit_i_sub(t64, a, b); break;
        case VH_LOP_IMUL: r = m.emit_i_mul(t64, a, b); break;
        case VH_LOP_SHADD: {
            const uint64_t s = (insn.raw >> 20) & 7ULL;
            r = m.emit_i_add(t64, a, m.emit_shift_left_logical(t64, b, m.const_u64(s)));
            break;
        }
        case VH_LOP_AND: {
            const SpvId rhs = (insn.num_srcs >= 3u) ? c2 : (not2 ? m.emit_not(t64, b) : b);
            r = m.emit_bitwise_and(t64, a, rhs);
            break;
        }
        case VH_LOP_OR: {
            const SpvId rhs = (insn.num_srcs >= 3u) ? c2 : (not2 ? m.emit_not(t64, b) : b);
            r = m.emit_bitwise_or(t64, a, rhs);
            break;
        }
        case VH_LOP_XOR: {
            const SpvId rhs = (insn.num_srcs >= 3u) ? c2 : (not2 ? m.emit_not(t64, b) : b);
            r = m.emit_bitwise_xor(t64, a, rhs);
            break;
        }
        case VH_LOP_NOT: r = m.emit_not(t64, a); break;
        case VH_LOP_LSHIFT:
        case VH_LOP_LSHIFT_OR:  r = m.emit_bitwise_or(t64, m.emit_shift_left_logical(t64, a, sh), c2); break;
        case VH_LOP_LSHIFT_AND: r = m.emit_bitwise_and(t64, m.emit_shift_left_logical(t64, a, sh), c2); break;
        case VH_LOP_LSHIFT_XOR: r = m.emit_bitwise_xor(t64, m.emit_shift_left_logical(t64, a, sh), c2); break;
        case VH_LOP_RSHIFT:
        case VH_LOP_RSHIFT_OR:  r = m.emit_bitwise_or(t64, m.emit_shift_right_logical(t64, a, sh), c2); break;
        case VH_LOP_RSHIFT_AND: r = m.emit_bitwise_and(t64, m.emit_shift_right_logical(t64, a, sh), c2); break;
        case VH_LOP_RSHIFT_XOR: r = m.emit_bitwise_xor(t64, m.emit_shift_right_logical(t64, a, sh), c2); break;
        case VH_LOP_ARSHIFT:     r = m.emit_shift_right_arithmetic(t64, a, sh); break;
        case VH_LOP_ARSHIFT_OR:  r = m.emit_bitwise_or(t64, m.emit_shift_right_arithmetic(t64, a, sh), c2); break;
        case VH_LOP_ARSHIFT_AND: r = m.emit_bitwise_and(t64, m.emit_shift_right_arithmetic(t64, a, sh), c2); break;
        case VH_LOP_ARSHIFT_XOR: r = m.emit_bitwise_xor(t64, m.emit_shift_right_arithmetic(t64, a, sh), c2); break;
        case VH_LOP_LROT:     r = emit_rotl64(ctx, a, b); break;
        case VH_LOP_LROT_OR:  r = m.emit_bitwise_or(t64, emit_rotl64(ctx, a, b), c2); break;
        case VH_LOP_LROT_AND: r = m.emit_bitwise_and(t64, emit_rotl64(ctx, a, b), c2); break;
        case VH_LOP_LROT_XOR: r = m.emit_bitwise_xor(t64, emit_rotl64(ctx, a, b), c2); break;
        case VH_LOP_RROT:     r = emit_rotr64(ctx, a, b); break;
        case VH_LOP_RROT_OR:  r = m.emit_bitwise_or(t64, emit_rotr64(ctx, a, b), c2); break;
        case VH_LOP_RROT_AND: r = m.emit_bitwise_and(t64, emit_rotr64(ctx, a, b), c2); break;
        case VH_LOP_RROT_XOR: r = m.emit_bitwise_xor(t64, emit_rotr64(ctx, a, b), c2); break;
        default: return false;
    }
    if (not_res) {
        r = m.emit_not(t64, r);
    }
    ctx.commit_stage_c64(insn, r);
    return !m.oom();
}

bool vh_lower_alu32_dispatch(VhLowerCtx &ctx, const VhInsn &insn, const VhLowerRule &rule) {
    SpvModule &m = ctx.mod();
    const VhOpMeta &meta = kVhOpMeta[insn.opcode];
    const SpvTypeId t32 = ctx.t_u32();
    const SpvTypeId tf32 = ctx.t_f32();
    const bool is_signed = (rule.stage_flags & kVhRuleSigned) != 0u;
    const bool is_v2 = (rule.lanes == 2u);
    const bool is_v4 = (rule.lanes == 4u);

    const uint32_t imm_raw = (meta.imm_w > 0u) ? insn.imm32 : static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
    const SpvId raw_s0 = (insn.num_srcs >= 1u) ? ctx.decode_src32(insn.src[0], insn.fau_page) : m.const_u32(0u);
    const SpvId raw_s1 = (insn.num_srcs >= 2u) ? ctx.decode_src32(insn.src[1], insn.fau_page) : m.const_u32(imm_raw);
    const SpvId raw_s2 = (insn.src[2] != 0xFFu) ? ctx.decode_src32(insn.src[2], insn.fau_page) : m.const_u32(0u);

    SpvId s0 = raw_s0;
    SpvId s1 = raw_s1;
    SpvId s2 = raw_s2;

    if (rule.swz == VH_SWZ_INT_WIDEN) {
        s0 = ctx.apply_int_widen32(raw_s0, insn.swz[0], is_signed);
        s1 = ctx.apply_int_widen32(raw_s1, insn.swz[1], is_signed);
        s2 = ctx.apply_int_widen32(raw_s2, insn.swz[2], is_signed);
    } else if (rule.swz == VH_SWZ_V2I16) {
        s0 = ctx.apply_v2i16_swz(raw_s0, insn.swz[0], is_signed);
        if (insn.num_srcs >= 2u) {
            if ((rule.stage_flags & kVhRuleNot2) != 0u && insn.swz[1] >= 4u) {
                const SpvId b = m.emit_bitwise_and(t32, ctx.apply_int_widen32(raw_s1, insn.swz[1], false), m.const_u32(0xFFu));
                s1 = pack_v2i16(ctx, b, b);
            } else {
                s1 = ctx.apply_v2i16_swz(raw_s1, insn.swz[1], is_signed);
            }
        }
        s2 = ctx.apply_int_widen32(raw_s2, insn.swz[2], is_signed);
    }

    const bool not2 = (rule.stage_flags & kVhRuleNot2) && (((insn.raw >> 35) & 1u) != 0u);
    const bool not_res = (rule.stage_flags & kVhRuleNotRes) && (((insn.raw >> 30) & 1u) != 0u);
    const SpvId c2 = not2 ? m.emit_not(t32, s2) : s2;
    const uint8_t cl = (rule.stage_flags & kVhRuleClamp) ? static_cast<uint8_t>((insn.raw >> 32) & 3u) : 0u;
    const bool ftz_in = ((rule.stage_flags & kVhRuleFtzIn) != 0u) || ((insn.flags & 1u) != 0u);
    const bool ftz_out = ((rule.stage_flags & kVhRuleFtzOut) != 0u) || ((insn.flags & 2u) != 0u);

    auto prep_f32 = [&](SpvId raw, uint8_t sw, uint32_t abs_bit, uint32_t neg_bit) -> SpvId {
        const bool do_abs = (rule.stage_flags & kVhRuleAbsNeg) && (((insn.raw >> abs_bit) & 1u) != 0u);
        const bool do_neg = (rule.stage_flags & kVhRuleAbsNeg) && (((insn.raw >> neg_bit) & 1u) != 0u);
        return ctx.apply_fp32_mod(raw, sw, do_abs, do_neg, ftz_in);
    };

    auto prep_v2f16 = [&](SpvId raw, uint8_t sw, uint32_t abs_bit, uint32_t neg_bit) -> SpvId {
        const bool do_abs = (rule.stage_flags & kVhRuleAbsNeg) && (((insn.raw >> abs_bit) & 1u) != 0u);
        const bool do_neg = (rule.stage_flags & kVhRuleAbsNeg) && (((insn.raw >> neg_bit) & 1u) != 0u);
        return ctx.apply_v2f16_mod(raw, sw, do_abs, do_neg);
    };

    SpvId res = s0;

    switch (rule.op) {
        case VH_LOP_MOV:
            res = (insn.num_srcs >= 1u) ? s0 : m.const_u32(insn.imm32);
            break;
        case VH_LOP_MOV_IMM:
            res = m.const_u32(static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu));
            break;
        case VH_LOP_ADR:
            res = m.emit_i_add(t32, s0, m.const_u32(static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu)));
            break;
        case VH_LOP_SWZ:
            res = s0;
            break;
        case VH_LOP_AND_IMM:
            res = m.emit_bitwise_and(t32, s0, m.const_u32(static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu)));
            break;
        case VH_LOP_OR_IMM:
            res = m.emit_bitwise_or(t32, s0, m.const_u32(static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu)));
            break;
        case VH_LOP_XOR_IMM:
            res = m.emit_bitwise_xor(t32, s0, m.const_u32(static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu)));
            break;
        case VH_LOP_IADD_IMM:
        case VH_LOP_IADD: {
            const SpvId rhs = (rule.op == VH_LOP_IADD_IMM)
                                  ? m.const_u32(static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu))
                                  : s1;
            if (is_v4) {
                SpvId lanes[4];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    lanes[k] = m.emit_i_add(t32, extract_lane8(ctx, s0, k, false), extract_lane8(ctx, rhs, k, false));
                }
                res = pack_v4i8(ctx, lanes);
            } else if (is_v2) {
                const SpvId lo = m.emit_i_add(t32, extract_lane16(ctx, s0, 0u, false), extract_lane16(ctx, rhs, 0u, false));
                const SpvId hi = m.emit_i_add(t32, extract_lane16(ctx, s0, 1u, false), extract_lane16(ctx, rhs, 1u, false));
                res = pack_v2i16(ctx, lo, hi);
            } else {
                res = m.emit_i_add(t32, s0, rhs);
            }
            break;
        }
        case VH_LOP_ISUB:
            if (is_v4) {
                SpvId lanes[4];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    lanes[k] = m.emit_i_sub(t32, extract_lane8(ctx, s0, k, false), extract_lane8(ctx, s1, k, false));
                }
                res = pack_v4i8(ctx, lanes);
            } else if (is_v2) {
                const SpvId lo = m.emit_i_sub(t32, extract_lane16(ctx, s0, 0u, false), extract_lane16(ctx, s1, 0u, false));
                const SpvId hi = m.emit_i_sub(t32, extract_lane16(ctx, s0, 1u, false), extract_lane16(ctx, s1, 1u, false));
                res = pack_v2i16(ctx, lo, hi);
            } else {
                res = m.emit_i_sub(t32, s0, s1);
            }
            break;
        case VH_LOP_IMUL:
            if (is_v4) {
                SpvId lanes[4];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    lanes[k] = m.emit_i_mul(t32, extract_lane8(ctx, s0, k, false), extract_lane8(ctx, s1, k, false));
                }
                res = pack_v4i8(ctx, lanes);
            } else if (is_v2) {
                const SpvId lo = m.emit_i_mul(t32, extract_lane16(ctx, s0, 0u, false), extract_lane16(ctx, s1, 0u, false));
                const SpvId hi = m.emit_i_mul(t32, extract_lane16(ctx, s0, 1u, false), extract_lane16(ctx, s1, 1u, false));
                res = pack_v2i16(ctx, lo, hi);
            } else {
                res = m.emit_i_mul(t32, s0, s1);
            }
            break;
        case VH_LOP_SHADD: {
            const uint32_t sh = static_cast<uint32_t>((insn.raw >> 20) & 7u);
            res = m.emit_i_add(t32, s0, m.emit_shift_left_logical(t32, s1, m.const_u32(sh)));
            break;
        }
        case VH_LOP_IABS: {
            auto abs_lane = [&](SpvId x_signed) -> SpvId {
                const SpvId is_neg = m.emit_s_less_than(ctx.t_bool(), x_signed, m.const_u32(0u));
                const SpvId neg = m.emit_i_sub(t32, m.const_u32(0u), x_signed);
                return m.emit_select(t32, is_neg, neg, x_signed);
            };
            if (is_v4) {
                SpvId lanes[4];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    lanes[k] = abs_lane(extract_lane8(ctx, s0, k, true));
                }
                res = pack_v4i8(ctx, lanes);
            } else if (is_v2) {
                const SpvId lo = abs_lane(extract_lane16(ctx, s0, 0u, true));
                const SpvId hi = abs_lane(extract_lane16(ctx, s0, 1u, true));
                res = pack_v2i16(ctx, lo, hi);
            } else {
                res = abs_lane(s0);
            }
            break;
        }
        case VH_LOP_HADD: {
            const uint32_t bias_val = ((insn.raw >> 30) & 1u) != 0u ? 1u : 0u;
            const SpvId bias = m.const_u32(bias_val);
            const SpvId c1 = m.const_u32(1u);
            if (is_v4) {
                SpvId lanes[4];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const SpvId a8 = extract_lane8(ctx, s0, k, is_signed);
                    const SpvId b8 = extract_lane8(ctx, s1, k, is_signed);
                    const SpvId sum = m.emit_i_add(t32, m.emit_i_add(t32, a8, b8), bias);
                    lanes[k] = is_signed ? m.emit_shift_right_arithmetic(t32, sum, c1)
                                         : m.emit_shift_right_logical(t32, sum, c1);
                }
                res = pack_v4i8(ctx, lanes);
            } else if (is_v2) {
                SpvId out_lanes[2];
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const SpvId a16 = extract_lane16(ctx, s0, k, is_signed);
                    const SpvId b16 = extract_lane16(ctx, s1, k, is_signed);
                    const SpvId sum = m.emit_i_add(t32, m.emit_i_add(t32, a16, b16), bias);
                    out_lanes[k] = is_signed ? m.emit_shift_right_arithmetic(t32, sum, c1)
                                             : m.emit_shift_right_logical(t32, sum, c1);
                }
                res = pack_v2i16(ctx, out_lanes[0], out_lanes[1]);
            } else {
                // Exact 33-bit average without 32-bit overflow:
                // round_down: (a & b) + ((a ^ b) >> 1); round_up: (a | b) - ((a ^ b) >> 1)
                const SpvId xr = m.emit_bitwise_xor(t32, s0, s1);
                const SpvId xr_half = is_signed ? m.emit_shift_right_arithmetic(t32, xr, c1)
                                                : m.emit_shift_right_logical(t32, xr, c1);
                if (bias_val) {
                    res = m.emit_i_sub(t32, m.emit_bitwise_or(t32, s0, s1), xr_half);
                } else {
                    res = m.emit_i_add(t32, m.emit_bitwise_and(t32, s0, s1), xr_half);
                }
            }
            break;
        }
        case VH_LOP_IDPADD: {
            SpvId acc = s2;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const SpvId a8 = extract_lane8(ctx, s0, k, is_signed);
                const SpvId b8 = extract_lane8(ctx, s1, k, is_signed);
                acc = m.emit_i_add(t32, acc, m.emit_i_mul(t32, a8, b8));
            }
            res = acc;
            break;
        }
        case VH_LOP_CLZ:
            if (is_v4) {
                SpvId lanes[4];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const SpvId u8 = extract_lane8(ctx, s0, k, false);
                    lanes[k] = m.emit_i_sub(t32, ctx.emit_clz32(u8), m.const_u32(24u));
                }
                res = pack_v4i8(ctx, lanes);
            } else if (is_v2) {
                const SpvId lo = m.emit_i_sub(t32, ctx.emit_clz32(extract_lane16(ctx, s0, 0u, false)), m.const_u32(16u));
                const SpvId hi = m.emit_i_sub(t32, ctx.emit_clz32(extract_lane16(ctx, s0, 1u, false)), m.const_u32(16u));
                res = pack_v2i16(ctx, lo, hi);
            } else {
                res = ctx.emit_clz32(s0);
            }
            break;
        case VH_LOP_POPCOUNT:
            res = m.emit_bit_count(t32, s0);
            break;
        case VH_LOP_BITREV:
            res = m.emit_bit_reverse(t32, s0);
            break;
        case VH_LOP_AND: {
            const SpvId rhs = (insn.num_srcs >= 3u) ? c2 : (not2 ? m.emit_not(t32, s1) : s1);
            res = m.emit_bitwise_and(t32, s0, rhs);
            if (not_res) res = m.emit_not(t32, res);
            break;
        }
        case VH_LOP_OR: {
            const SpvId rhs = (insn.num_srcs >= 3u) ? c2 : (not2 ? m.emit_not(t32, s1) : s1);
            res = m.emit_bitwise_or(t32, s0, rhs);
            if (not_res) res = m.emit_not(t32, res);
            break;
        }
        case VH_LOP_XOR: {
            const SpvId rhs = (insn.num_srcs >= 3u) ? c2 : (not2 ? m.emit_not(t32, s1) : s1);
            res = m.emit_bitwise_xor(t32, s0, rhs);
            if (not_res) res = m.emit_not(t32, res);
            break;
        }
        case VH_LOP_NOT:
            res = m.emit_not(t32, s0);
            break;
        case VH_LOP_LSHIFT:
        case VH_LOP_LSHIFT_OR:
        case VH_LOP_LSHIFT_AND:
        case VH_LOP_LSHIFT_XOR: {
            SpvId shv{0u};
            if (is_v4) {
                SpvId lanes[4];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const SpvId a8 = extract_lane8(ctx, s0, k, false);
                    const SpvId raw_sh = extract_lane8(ctx, s1, k, false);
                    const SpvId oob = m.emit_u_greater_than_equal(ctx.t_bool(), raw_sh, m.const_u32(8u));
                    const SpvId safe_sh = m.emit_bitwise_and(t32, raw_sh, m.const_u32(7u));
                    lanes[k] = m.emit_select(t32, oob, m.const_u32(0u), m.emit_shift_left_logical(t32, a8, safe_sh));
                }
                shv = pack_v4i8(ctx, lanes);
            } else if (is_v2) {
                SpvId lanes[2];
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const SpvId a16 = extract_lane16(ctx, s0, k, false);
                    const SpvId raw_sh = m.emit_bitwise_and(t32, extract_lane16(ctx, s1, k, false), m.const_u32(0xFFu));
                    const SpvId oob = m.emit_u_greater_than_equal(ctx.t_bool(), raw_sh, m.const_u32(16u));
                    const SpvId safe_sh = m.emit_bitwise_and(t32, raw_sh, m.const_u32(15u));
                    lanes[k] = m.emit_select(t32, oob, m.const_u32(0u), m.emit_shift_left_logical(t32, a16, safe_sh));
                }
                shv = pack_v2i16(ctx, lanes[0], lanes[1]);
            } else {
                const SpvId amt8 = m.emit_bitwise_and(t32, s1, m.const_u32(0xFFu));
                shv = ctx.emit_shift_sat_lsl32(s0, amt8);
            }
            if (rule.op == VH_LOP_LSHIFT_AND) res = m.emit_bitwise_and(t32, shv, c2);
            else if (rule.op == VH_LOP_LSHIFT_XOR) res = m.emit_bitwise_xor(t32, shv, c2);
            else res = m.emit_bitwise_or(t32, shv, c2);
            if (not_res) res = m.emit_not(t32, res);
            break;
        }
        case VH_LOP_RSHIFT:
        case VH_LOP_RSHIFT_OR:
        case VH_LOP_RSHIFT_AND:
        case VH_LOP_RSHIFT_XOR: {
            SpvId shv{0u};
            if (is_v4) {
                SpvId lanes[4];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const SpvId a8 = extract_lane8(ctx, s0, k, false);
                    const SpvId raw_sh = extract_lane8(ctx, s1, k, false);
                    const SpvId oob = m.emit_u_greater_than_equal(ctx.t_bool(), raw_sh, m.const_u32(8u));
                    const SpvId safe_sh = m.emit_bitwise_and(t32, raw_sh, m.const_u32(7u));
                    lanes[k] = m.emit_select(t32, oob, m.const_u32(0u), m.emit_shift_right_logical(t32, a8, safe_sh));
                }
                shv = pack_v4i8(ctx, lanes);
            } else if (is_v2) {
                SpvId lanes[2];
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const SpvId a16 = extract_lane16(ctx, s0, k, false);
                    const SpvId raw_sh = m.emit_bitwise_and(t32, extract_lane16(ctx, s1, k, false), m.const_u32(0xFFu));
                    const SpvId oob = m.emit_u_greater_than_equal(ctx.t_bool(), raw_sh, m.const_u32(16u));
                    const SpvId safe_sh = m.emit_bitwise_and(t32, raw_sh, m.const_u32(15u));
                    lanes[k] = m.emit_select(t32, oob, m.const_u32(0u), m.emit_shift_right_logical(t32, a16, safe_sh));
                }
                shv = pack_v2i16(ctx, lanes[0], lanes[1]);
            } else {
                const SpvId amt8 = m.emit_bitwise_and(t32, s1, m.const_u32(0xFFu));
                shv = is_signed ? ctx.emit_shift_sat_asr32(s0, amt8)
                                : ctx.emit_shift_sat_lsr32(s0, amt8);
            }
            if (rule.op == VH_LOP_RSHIFT_AND) res = m.emit_bitwise_and(t32, shv, c2);
            else if (rule.op == VH_LOP_RSHIFT_XOR) res = m.emit_bitwise_xor(t32, shv, c2);
            else if (rule.op == VH_LOP_RSHIFT_OR) res = m.emit_bitwise_or(t32, shv, c2);
            else res = shv;
            if (not_res) res = m.emit_not(t32, res);
            break;
        }
        case VH_LOP_ARSHIFT:
        case VH_LOP_ARSHIFT_OR:
        case VH_LOP_ARSHIFT_AND:
        case VH_LOP_ARSHIFT_XOR: {
            SpvId shv{0u};
            if (is_v4) {
                SpvId lanes[4];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const SpvId a8 = extract_lane8(ctx, s0, k, true);
                    const SpvId raw_sh = extract_lane8(ctx, s1, k, false);
                    const SpvId oob = m.emit_u_greater_than_equal(ctx.t_bool(), raw_sh, m.const_u32(8u));
                    const SpvId safe_sh = m.emit_bitwise_and(t32, raw_sh, m.const_u32(7u));
                    const SpvId sign_fill = m.emit_shift_right_arithmetic(t32, a8, m.const_u32(31u));
                    lanes[k] = m.emit_select(t32, oob, sign_fill, m.emit_shift_right_arithmetic(t32, a8, safe_sh));
                }
                shv = pack_v4i8(ctx, lanes);
            } else if (is_v2) {
                SpvId lanes[2];
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const SpvId a16 = extract_lane16(ctx, s0, k, true);
                    const SpvId raw_sh = m.emit_bitwise_and(t32, extract_lane16(ctx, s1, k, false), m.const_u32(0xFFu));
                    const SpvId oob = m.emit_u_greater_than_equal(ctx.t_bool(), raw_sh, m.const_u32(16u));
                    const SpvId safe_sh = m.emit_bitwise_and(t32, raw_sh, m.const_u32(15u));
                    const SpvId sign_fill = m.emit_shift_right_arithmetic(t32, a16, m.const_u32(31u));
                    lanes[k] = m.emit_select(t32, oob, sign_fill, m.emit_shift_right_arithmetic(t32, a16, safe_sh));
                }
                shv = pack_v2i16(ctx, lanes[0], lanes[1]);
            } else {
                const SpvId amt8 = m.emit_bitwise_and(t32, s1, m.const_u32(0xFFu));
                shv = ctx.emit_shift_sat_asr32(s0, amt8);
            }
            if (rule.op == VH_LOP_ARSHIFT_AND) res = m.emit_bitwise_and(t32, shv, c2);
            else if (rule.op == VH_LOP_ARSHIFT_XOR) res = m.emit_bitwise_xor(t32, shv, c2);
            else if (rule.op == VH_LOP_ARSHIFT_OR) res = m.emit_bitwise_or(t32, shv, c2);
            else res = shv;
            if (not_res) res = m.emit_not(t32, res);
            break;
        }
        case VH_LOP_LROT:
        case VH_LOP_LROT_OR:
        case VH_LOP_LROT_AND:
        case VH_LOP_LROT_XOR: {
            const SpvId rv = emit_rotl32(ctx, s0, s1);
            if (rule.op == VH_LOP_LROT_AND) res = m.emit_bitwise_and(t32, rv, c2);
            else if (rule.op == VH_LOP_LROT_XOR) res = m.emit_bitwise_xor(t32, rv, c2);
            else if (rule.op == VH_LOP_LROT_OR) res = m.emit_bitwise_or(t32, rv, c2);
            else res = rv;
            if (not_res) res = m.emit_not(t32, res);
            break;
        }
        case VH_LOP_RROT:
        case VH_LOP_RROT_OR:
        case VH_LOP_RROT_AND:
        case VH_LOP_RROT_XOR: {
            const SpvId rv = emit_rotr32(ctx, s0, s1);
            if (rule.op == VH_LOP_RROT_AND) res = m.emit_bitwise_and(t32, rv, c2);
            else if (rule.op == VH_LOP_RROT_XOR) res = m.emit_bitwise_xor(t32, rv, c2);
            else if (rule.op == VH_LOP_RROT_OR) res = m.emit_bitwise_or(t32, rv, c2);
            else res = rv;
            if (not_res) res = m.emit_not(t32, res);
            break;
        }
        case VH_LOP_ICMP: {
            const uint32_t rt = static_cast<uint32_t>((insn.raw >> 30) & 3u);
            if (is_v2) {
                SpvId lanes[2];
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const SpvId a16 = extract_lane16(ctx, s0, k, is_signed);
                    const SpvId b16 = extract_lane16(ctx, s1, k, is_signed);
                    SpvId cond = ctx.emit_icmp32_bool(a16, b16, insn.cmpf_muxf, is_signed);
                    if (rule.cmp_chain != VH_CMPCHAIN_NONE) {
                        const SpvId c16 = extract_lane16(ctx, s2, k, false);
                        const SpvId c_nz = m.emit_i_not_equal(ctx.t_bool(), c16, m.const_u32(0u));
                        cond = (rule.cmp_chain == VH_CMPCHAIN_AND)
                                   ? m.emit_logical_and(ctx.t_bool(), cond, c_nz)
                                   : m.emit_logical_or(ctx.t_bool(), cond, c_nz);
                    }
                    lanes[k] = ctx.emit_pack_cmp_result16(cond, rt);
                }
                res = pack_v2i16(ctx, lanes[0], lanes[1]);
                break;
            }
            SpvId cond = ctx.emit_icmp32_bool(s0, s1, insn.cmpf_muxf, is_signed);
            if (rule.cmp_chain != VH_CMPCHAIN_NONE) {
                const SpvId c_nz = m.emit_i_not_equal(ctx.t_bool(), s2, m.const_u32(0u));
                cond = (rule.cmp_chain == VH_CMPCHAIN_AND)
                           ? m.emit_logical_and(ctx.t_bool(), cond, c_nz)
                           : m.emit_logical_or(ctx.t_bool(), cond, c_nz);
            }
            res = ctx.emit_pack_cmp_result32(cond, rt);
            break;
        }
        case VH_LOP_FCMP: {
            const uint32_t rt = static_cast<uint32_t>((insn.raw >> 30) & 3u);
            if (is_v2) {
                const SpvId va = prep_v2f16(raw_s0, insn.swz[0], 39u, 38u);
                const SpvId vb = prep_v2f16(raw_s1, insn.swz[1], 37u, 36u);
                const SpvId fa_v2 = m.emit_bitcast(ctx.t_v2f16(), va);
                const SpvId fb_v2 = m.emit_bitcast(ctx.t_v2f16(), vb);
                SpvId lanes[2];
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t idx[1] = {k};
                    const SpvId fa = m.emit_composite_extract(ctx.t_f16(), fa_v2, idx);
                    const SpvId fb = m.emit_composite_extract(ctx.t_f16(), fb_v2, idx);
                    SpvId cond = ctx.emit_fcmp16_bool(fa, fb, insn.cmpf_muxf);
                    if (rule.cmp_chain != VH_CMPCHAIN_NONE) {
                        const SpvId c_nz = m.emit_i_not_equal(ctx.t_bool(), extract_lane16(ctx, s2, k, false), m.const_u32(0u));
                        cond = (rule.cmp_chain == VH_CMPCHAIN_AND)
                                   ? m.emit_logical_and(ctx.t_bool(), cond, c_nz)
                                   : m.emit_logical_or(ctx.t_bool(), cond, c_nz);
                    }
                    lanes[k] = ctx.emit_pack_cmp_result16(cond, rt);
                }
                res = pack_v2i16(ctx, lanes[0], lanes[1]);
            } else {
                const SpvId a = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
                const SpvId b = prep_f32(raw_s1, insn.swz[1], 37u, 36u);
                SpvId cond = ctx.emit_fcmp32_bool(a, b, insn.cmpf_muxf);
                if (rule.cmp_chain != VH_CMPCHAIN_NONE) {
                    const SpvId c_nz = m.emit_i_not_equal(ctx.t_bool(), s2, m.const_u32(0u));
                    cond = (rule.cmp_chain == VH_CMPCHAIN_AND)
                               ? m.emit_logical_and(ctx.t_bool(), cond, c_nz)
                               : m.emit_logical_or(ctx.t_bool(), cond, c_nz);
                }
                res = ctx.emit_pack_cmp_result32(cond, rt);
            }
            break;
        }
        case VH_LOP_CSEL: {
            const uint8_t src3_enc = static_cast<uint8_t>((insn.raw >> 24) & 0xFFu);
            const SpvId raw_s3 = ctx.decode_src32(src3_enc, insn.fau_page);
            const uint8_t cmpf = static_cast<uint8_t>((insn.raw >> 32) & 7u);
            if (rule.lane_type == VH_LTYPE_F32) {
                const SpvId cond = ctx.emit_fcmp32_bool(raw_s0, raw_s1, cmpf);
                res = m.emit_select(t32, cond, raw_s2, raw_s3);
            } else if (is_v2) {
                const bool is_f16 = (rule.lane_type == VH_LTYPE_V2F16);
                const SpvId fa_v2 = is_f16 ? m.emit_bitcast(ctx.t_v2f16(), raw_s0) : SpvId{0u};
                const SpvId fb_v2 = is_f16 ? m.emit_bitcast(ctx.t_v2f16(), raw_s1) : SpvId{0u};
                SpvId lanes[2];
                for (uint32_t k = 0u; k < 2u; ++k) {
                    SpvId cond{0u};
                    if (is_f16) {
                        const uint32_t idx[1] = {k};
                        cond = ctx.emit_fcmp16_bool(
                            m.emit_composite_extract(ctx.t_f16(), fa_v2, idx),
                            m.emit_composite_extract(ctx.t_f16(), fb_v2, idx),
                            cmpf);
                    } else {
                        const SpvId a16 = extract_lane16(ctx, raw_s0, k, is_signed);
                        const SpvId b16 = extract_lane16(ctx, raw_s1, k, is_signed);
                        cond = ctx.emit_icmp32_bool(a16, b16, cmpf, is_signed);
                    }
                    const SpvId t16 = extract_lane16(ctx, raw_s2, k, false);
                    const SpvId f16 = extract_lane16(ctx, raw_s3, k, false);
                    lanes[k] = m.emit_select(t32, cond, t16, f16);
                }
                res = pack_v2i16(ctx, lanes[0], lanes[1]);
            } else {
                const SpvId cond = ctx.emit_icmp32_bool(s0, s1, cmpf, is_signed);
                res = m.emit_select(t32, cond, raw_s2, raw_s3);
            }
            break;
        }
        case VH_LOP_MUX: {
            const uint8_t muxf = insn.cmpf_muxf & 3u;
            if (muxf == 3u) {
                // bit mux: (s0 & s2) | (s1 & ~s2)
                res = m.emit_bitwise_or(
                    t32,
                    m.emit_bitwise_and(t32, s0, s2),
                    m.emit_bitwise_and(t32, s1, m.emit_not(t32, s2)));
            } else if (is_v2) {
                SpvId lanes[2];
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const SpvId la = extract_lane16(ctx, s0, k, false);
                    const SpvId lb = extract_lane16(ctx, s1, k, false);
                    const SpvId ls = extract_lane16(ctx, s2, k, false);
                    SpvId cond{0u};
                    if (muxf == 0u) {
                        cond = m.emit_i_not_equal(ctx.t_bool(), m.emit_bitwise_and(t32, ls, m.const_u32(0x8000u)), m.const_u32(0u));
                    } else if (muxf == 1u) {
                        cond = m.emit_i_equal(ctx.t_bool(), ls, m.const_u32(0u));
                    } else {
                        cond = m.emit_i_equal(ctx.t_bool(), m.emit_bitwise_and(t32, ls, m.const_u32(0x7FFFu)), m.const_u32(0u));
                    }
                    lanes[k] = m.emit_select(t32, cond, la, lb);
                }
                res = pack_v2i16(ctx, lanes[0], lanes[1]);
            } else {
                SpvId cond{0u};
                if (muxf == 0u) {
                    cond = m.emit_i_not_equal(ctx.t_bool(), m.emit_bitwise_and(t32, s2, m.const_u32(0x80000000u)), m.const_u32(0u));
                } else if (muxf == 1u) {
                    cond = m.emit_i_equal(ctx.t_bool(), s2, m.const_u32(0u));
                } else {
                    cond = m.emit_i_equal(ctx.t_bool(), m.emit_bitwise_and(t32, s2, m.const_u32(0x7FFFFFFFu)), m.const_u32(0u));
                }
                res = m.emit_select(t32, cond, s0, s1);
            }
            break;
        }
        case VH_LOP_MKVEC:
            if (rule.op_flags & 1u) {
                const uint32_t lane0 = static_cast<uint32_t>((insn.raw >> 38) & 3u);
                const uint32_t lane1 = static_cast<uint32_t>((insn.raw >> 36) & 3u);
                const SpvId b0 = extract_lane8(ctx, raw_s0, lane0, false);
                const SpvId b1 = extract_lane8(ctx, raw_s1, lane1, false);
                const SpvId lo16 = m.emit_bitwise_or(t32, b0, m.emit_shift_left_logical(t32, b1, m.const_u32(8u)));
                res = pack_v2i16(ctx, lo16, raw_s2);
            } else {
                const uint32_t lane0 = static_cast<uint32_t>((insn.raw >> 28) & 1u);
                const uint32_t lane1 = static_cast<uint32_t>((insn.raw >> 26) & 1u);
                res = pack_v2i16(ctx, extract_lane16(ctx, raw_s0, lane0, false), extract_lane16(ctx, raw_s1, lane1, false));
            }
            break;
        case VH_LOP_FADD:
        case VH_LOP_FMUL:
        case VH_LOP_FMIN:
        case VH_LOP_FMAX: {
            if (is_v2) {
                const SpvId va = prep_v2f16(raw_s0, insn.swz[0], 39u, 38u);
                const SpvId vb = prep_v2f16(raw_s1, insn.swz[1], 37u, 36u);
                if (rule.op == VH_LOP_FADD || rule.op == VH_LOP_FMUL) {
                    // Exact binary16 add/mul via integer-widened f32 (11x11=22 <= 24 bits,
                    // zero double-rounding, preserves fp16 subnormals on Lavapipe).
                    SpvId lanes[2];
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        const SpvId fa = m.emit_bitcast(
                            tf32, ctx.emit_f16_bits_to_f32_bits(extract_lane16(ctx, va, h, false)));
                        const SpvId fb = m.emit_bitcast(
                            tf32, ctx.emit_f16_bits_to_f32_bits(extract_lane16(ctx, vb, h, false)));
                        const SpvId fr = (rule.op == VH_LOP_FADD) ? m.emit_f_add(tf32, fa, fb)
                                                                  : m.emit_f_mul(tf32, fa, fb);
                        lanes[h] = ctx.emit_f32_bits_to_f16_bits(m.emit_bitcast(t32, fr));
                    }
                    res = pack_v2i16(ctx, lanes[0], lanes[1]);
                } else if (rule.op == VH_LOP_FMIN) {
                    res = ctx.emit_fmin_ieee_v2f16(va, vb);
                } else {
                    res = ctx.emit_fmax_ieee_v2f16(va, vb);
                }
                if (cl != 0u) res = ctx.emit_fclamp_v2f16_bits(res, cl);
            } else {
                const SpvId a = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
                const SpvId b = prep_f32(raw_s1, insn.swz[1], 37u, 36u);
                if (rule.op == VH_LOP_FADD) {
                    res = ctx.emit_canon_nan_f32_bits(
                        m.emit_bitcast(t32, m.emit_f_add(tf32, m.emit_bitcast(tf32, a), m.emit_bitcast(tf32, b))));
                } else if (rule.op == VH_LOP_FMUL) {
                    res = ctx.emit_canon_nan_f32_bits(
                        m.emit_bitcast(t32, m.emit_f_mul(tf32, m.emit_bitcast(tf32, a), m.emit_bitcast(tf32, b))));
                } else if (rule.op == VH_LOP_FMIN) {
                    res = ctx.emit_fmin_ieee32(a, b);
                } else {
                    res = ctx.emit_fmax_ieee32(a, b);
                }
                if (cl != 0u) res = ctx.emit_fclamp_f32_bits(res, cl);
                if (ftz_out) res = ctx.emit_ftz_f32_bits(res);
            }
            break;
        }
        case VH_LOP_FMA: {
            if (is_v2) {
                const SpvId va = prep_v2f16(raw_s0, insn.swz[0], 39u, 38u);
                const SpvId vb = prep_v2f16(raw_s1, insn.swz[1], 37u, 36u);
                const SpvId vc = prep_v2f16(raw_s2, insn.swz[2], 35u, 34u);
                const SpvTypeId tb = ctx.t_bool();
                const SpvId c0 = m.const_u32(0u);
                const SpvId c1 = m.const_u32(1u);
                const SpvId sign_mask = m.const_u32(0x80000000u);
                const SpvId abs_mask = m.const_u32(0x7FFFFFFFu);
                const SpvId inf_bits = m.const_u32(0x7F800000u);
                // Exact single-rounded binary16 FMA: p = fa * fb is exact in f32 (22 <= 24 bits);
                // Knuth TwoSum(p, fc) recovers the exact residual e = (p + fc) - s, and nudging s
                // by +/-1 f32 ULP when e != 0 and (s_bits & 1) == 0 eliminates f32->f16 double rounding.
                SpvId lanes[2];
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const SpvId fa = m.emit_bitcast(
                        tf32, ctx.emit_f16_bits_to_f32_bits(extract_lane16(ctx, va, h, false)));
                    const SpvId fb = m.emit_bitcast(
                        tf32, ctx.emit_f16_bits_to_f32_bits(extract_lane16(ctx, vb, h, false)));
                    const SpvId fc = m.emit_bitcast(
                        tf32, ctx.emit_f16_bits_to_f32_bits(extract_lane16(ctx, vc, h, false)));
                    const SpvId p = m.emit_f_mul(tf32, fa, fb);
                    const SpvId s = m.emit_f_add(tf32, p, fc);
                    const SpvId v = m.emit_f_sub(tf32, s, p);
                    const SpvId sv = m.emit_f_sub(tf32, s, v);
                    const SpvId p_sv = m.emit_f_sub(tf32, p, sv);
                    const SpvId fc_v = m.emit_f_sub(tf32, fc, v);
                    const SpvId e = m.emit_f_add(tf32, p_sv, fc_v);
                    // Mark TwoSum ops NoContraction so Mesa NIR's algebraic optimizer
                    // does not fold (s - p) -> fc or (p - (s - v)) -> 0.
                    m.decorate(p, spv::Decoration::NoContraction);
                    m.decorate(s, spv::Decoration::NoContraction);
                    m.decorate(v, spv::Decoration::NoContraction);
                    m.decorate(sv, spv::Decoration::NoContraction);
                    m.decorate(p_sv, spv::Decoration::NoContraction);
                    m.decorate(fc_v, spv::Decoration::NoContraction);
                    m.decorate(e, spv::Decoration::NoContraction);
                    const SpvId s_bits = m.emit_bitcast(t32, s);
                    const SpvId e_bits = m.emit_bitcast(t32, e);
                    const SpvId s_abs = m.emit_bitwise_and(t32, s_bits, abs_mask);
                    const SpvId e_abs = m.emit_bitwise_and(t32, e_bits, abs_mask);
                    const SpvId s_fin_nz = m.emit_logical_and(
                        tb, m.emit_i_not_equal(tb, s_abs, c0), m.emit_u_less_than(tb, s_abs, inf_bits));
                    const SpvId e_fin_nz = m.emit_logical_and(
                        tb, m.emit_i_not_equal(tb, e_abs, c0), m.emit_u_less_than(tb, e_abs, inf_bits));
                    const SpvId lsb_zero = m.emit_i_equal(tb, m.emit_bitwise_and(t32, s_bits, c1), c0);
                    const SpvId do_nudge = m.emit_logical_and(
                        tb, m.emit_logical_and(tb, s_fin_nz, e_fin_nz), lsb_zero);
                    const SpvId same_sign = m.emit_i_equal(
                        tb, m.emit_bitwise_and(t32, s_bits, sign_mask),
                        m.emit_bitwise_and(t32, e_bits, sign_mask));
                    const SpvId nudged = m.emit_select(
                        t32, same_sign, m.emit_i_add(t32, s_bits, c1), m.emit_i_sub(t32, s_bits, c1));
                    const SpvId final_s = m.emit_select(t32, do_nudge, nudged, s_bits);
                    lanes[h] = ctx.emit_f32_bits_to_f16_bits(final_s);
                }
                res = pack_v2i16(ctx, lanes[0], lanes[1]);
                if (cl != 0u) res = ctx.emit_fclamp_v2f16_bits(res, cl);
            } else {
                const SpvId fa = m.emit_bitcast(tf32, prep_f32(raw_s0, insn.swz[0], 39u, 38u));
                const SpvId fb = m.emit_bitcast(tf32, prep_f32(raw_s1, insn.swz[1], 37u, 36u));
                const SpvId fc = m.emit_bitcast(tf32, prep_f32(raw_s2, insn.swz[2], 35u, 34u));
                const SpvId args[3] = {fa, fb, fc};
                res = ctx.emit_canon_nan_f32_bits(m.emit_bitcast(t32, m.emit_glsl_ext(tf32, spv::GLSLstd450::Fma, args)));
                if (cl != 0u) res = ctx.emit_fclamp_f32_bits(res, cl);
                if (ftz_out) res = ctx.emit_ftz_f32_bits(res);
            }
            break;
        }
        case VH_LOP_FADD_RSCALE: {
            // Valhall FADD_RSCALE.f32 is an FMA_RSCALE alias with src1 fixed to +1.0f (0xd0),
            // addend b in src2 (bits [23:16], abs2/neg2 at bits 35/34), and int32 scale in src3 (bits [31:24]).
            const uint8_t src3_enc = (insn.src[3] != 0xFFu)
                                         ? insn.src[3]
                                         : static_cast<uint8_t>((insn.raw >> 24) & 0xFFu);
            const SpvId fa = m.emit_bitcast(tf32, prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            const SpvId fb = m.emit_bitcast(tf32, prep_f32(raw_s2, insn.swz[2], 35u, 34u));
            const SpvId exp_i32 = m.emit_bitcast(ctx.t_i32(), ctx.decode_src32(src3_enc, insn.fau_page));
            const SpvId sum = m.emit_f_add(tf32, fa, fb);
            const SpvTypeId ti32 = ctx.t_i32();
            const SpvId lo = m.const_i32(-126);
            const SpvId hi = m.const_i32(128);
            const SpvId c_all[3] = {exp_i32, m.const_i32(-378), m.const_i32(384)};
            SpvId rem = m.emit_glsl_ext(ti32, spv::GLSLstd450::SClamp, c_all);
            SpvId cur = sum;
            for (int step = 0; step < 3; ++step) {
                const SpvId ca[3] = {rem, lo, hi};
                const SpvId ei = m.emit_glsl_ext(ti32, spv::GLSLstd450::SClamp, ca);
                const SpvId la[2] = {cur, ei};
                cur = m.emit_glsl_ext(tf32, spv::GLSLstd450::Ldexp, la);
                if (step < 2) rem = m.emit_i_sub(ti32, rem, ei);
            }
            res = ctx.emit_canon_nan_f32_bits(m.emit_bitcast(t32, cur));
            if (cl != 0u) res = ctx.emit_fclamp_f32_bits(res, cl);
            break;
        }
        case VH_LOP_FADD_LSCALE: {
            const SpvId fa = m.emit_bitcast(tf32, prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            const SpvId b_u = prep_f32(raw_s1, insn.swz[1], 37u, 36u);
            const SpvId b_exp = m.emit_bitwise_and(
                t32, m.emit_shift_right_logical(t32, b_u, m.const_u32(23u)), m.const_u32(0xFFu));
            const SpvId b_norm = m.emit_logical_and(
                ctx.t_bool(),
                m.emit_i_not_equal(ctx.t_bool(), b_exp, m.const_u32(0u)),
                m.emit_i_not_equal(ctx.t_bool(), b_exp, m.const_u32(255u)));
            const SpvId b_mant = m.emit_bitwise_or(
                t32, m.emit_bitwise_and(t32, b_u, m.const_u32(0x807FFFFFu)), m.const_u32(0x3F800000u));
            const SpvId b_scaled_u = m.emit_select(t32, b_norm, b_mant, b_u);
            const SpvId sum = m.emit_f_add(tf32, fa, m.emit_bitcast(tf32, b_scaled_u));
            res = ctx.emit_canon_nan_f32_bits(m.emit_bitcast(t32, sum));
            if (cl != 0u) res = ctx.emit_fclamp_f32_bits(res, cl);
            break;
        }
        case VH_LOP_FMUL_RSCALE: {
            const uint8_t src3_enc = (insn.src[3] != 0xFFu)
                                         ? insn.src[3]
                                         : static_cast<uint8_t>((insn.raw >> 24) & 0xFFu);
            const SpvId fa_u = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            const SpvId fb_u = prep_f32(raw_s1, insn.swz[1], 37u, 36u);
            const SpvId fa = m.emit_bitcast(tf32, fa_u);
            const SpvId fb = m.emit_bitcast(tf32, fb_u);
            const SpvId exp_i32 = m.emit_bitcast(ctx.t_i32(), ctx.decode_src32(src3_enc, insn.fau_page));
            const SpvId prod = m.emit_f_mul(tf32, fa, fb);
            const SpvTypeId ti32 = ctx.t_i32();
            const SpvId lo = m.const_i32(-126);
            const SpvId hi = m.const_i32(128);
            const SpvId c_all[3] = {exp_i32, m.const_i32(-378), m.const_i32(384)};
            SpvId rem = m.emit_glsl_ext(ti32, spv::GLSLstd450::SClamp, c_all);
            SpvId cur = prod;
            for (int step = 0; step < 3; ++step) {
                const SpvId ca[3] = {rem, lo, hi};
                const SpvId ei = m.emit_glsl_ext(ti32, spv::GLSLstd450::SClamp, ca);
                const SpvId la[2] = {cur, ei};
                cur = m.emit_glsl_ext(tf32, spv::GLSLstd450::Ldexp, la);
                if (step < 2) rem = m.emit_i_sub(ti32, rem, ei);
            }
            res = ctx.emit_canon_nan_f32_bits(m.emit_bitcast(t32, cur));
            const uint32_t sp = static_cast<uint32_t>((insn.raw >> 48) & 3u);
            if (sp == 2u) {
                // FMUL_RSCALE.left: 0 * Inf or Inf * 0 returns src0 (fa).
                const SpvTypeId tb = ctx.t_bool();
                const SpvId am = m.emit_bitwise_and(t32, fa_u, m.const_u32(0x7FFFFFFFu));
                const SpvId bm = m.emit_bitwise_and(t32, fb_u, m.const_u32(0x7FFFFFFFu));
                const SpvId z_inf = m.emit_logical_or(
                    tb,
                    m.emit_logical_and(tb, m.emit_i_equal(tb, am, m.const_u32(0u)),
                                       m.emit_i_equal(tb, bm, m.const_u32(0x7F800000u))),
                    m.emit_logical_and(tb, m.emit_i_equal(tb, am, m.const_u32(0x7F800000u)),
                                       m.emit_i_equal(tb, bm, m.const_u32(0u))));
                res = m.emit_select(t32, z_inf, fa_u, res);
            }
            if (cl != 0u) res = ctx.emit_fclamp_f32_bits(res, cl);
            break;
        }
        case VH_LOP_FMA_RSCALE: {
            const uint8_t src3_enc = static_cast<uint8_t>((insn.raw >> 24) & 0xFFu);
            const SpvId scale_i32 = m.emit_bitcast(ctx.t_i32(), ctx.decode_src32(src3_enc, insn.fau_page));
            const SpvId fa_u = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            const SpvId fb_u = prep_f32(raw_s1, insn.swz[1], 37u, 36u);
            const SpvId fc_u = prep_f32(raw_s2, insn.swz[2], 35u, 34u);
            const SpvId fa = m.emit_bitcast(tf32, fa_u);
            const SpvId fb = m.emit_bitcast(tf32, fb_u);
            const SpvId fc = m.emit_bitcast(tf32, fc_u);
            const SpvId fma_args[3] = {fa, fb, fc};
            SpvId fma_v = m.emit_glsl_ext(tf32, spv::GLSLstd450::Fma, fma_args);
            const uint32_t sp = static_cast<uint32_t>((insn.raw >> 48) & 3u);
            if (sp == 1u || sp == 3u) {
                // FMA_RSCALE.n: 0 * anything (including Inf/NaN) -> +/-0.0 + fc.
                const SpvTypeId tb = ctx.t_bool();
                const SpvId am = m.emit_bitwise_and(t32, fa_u, m.const_u32(0x7FFFFFFFu));
                const SpvId bm = m.emit_bitwise_and(t32, fb_u, m.const_u32(0x7FFFFFFFu));
                const SpvId any_z = m.emit_logical_or(tb, m.emit_i_equal(tb, am, m.const_u32(0u)),
                                                      m.emit_i_equal(tb, bm, m.const_u32(0u)));
                const SpvId sz = m.emit_bitcast(tf32, m.emit_bitwise_and(t32, m.emit_bitwise_xor(t32, fa_u, fb_u),
                                                                         m.const_u32(0x80000000u)));
                fma_v = m.emit_select(tf32, any_z, m.emit_f_add(tf32, sz, fc), fma_v);
            }
            const SpvTypeId ti32 = ctx.t_i32();
            const SpvId lo = m.const_i32(-126);
            const SpvId hi = m.const_i32(128);
            const SpvId c_all[3] = {scale_i32, m.const_i32(-378), m.const_i32(384)};
            SpvId rem = m.emit_glsl_ext(ti32, spv::GLSLstd450::SClamp, c_all);
            SpvId cur = fma_v;
            for (int step = 0; step < 3; ++step) {
                const SpvId ca[3] = {rem, lo, hi};
                const SpvId ei = m.emit_glsl_ext(ti32, spv::GLSLstd450::SClamp, ca);
                const SpvId la[2] = {cur, ei};
                cur = m.emit_glsl_ext(tf32, spv::GLSLstd450::Ldexp, la);
                if (step < 2) rem = m.emit_i_sub(ti32, rem, ei);
            }
            res = ctx.emit_canon_nan_f32_bits(m.emit_bitcast(t32, cur));
            if (cl != 0u) res = ctx.emit_fclamp_f32_bits(res, cl);
            break;
        }
        case VH_LOP_FNEG:
            // Pure bitwise sign-bit flip preserves sNaN payloads on both f32 and v2f16
            // when unclamped/unswizzled, while honoring FADD-alias swz and clamp modifiers
            // (e.g. DDK FADD.f32.clamp_0_inf -rN, -0.0 decoded as FNEG.f32 with cl=1).
            if (is_v2) {
                res = ctx.apply_v2f16_mod(raw_s0, insn.swz[0], false, true);
                if (cl != 0u) res = ctx.emit_fclamp_v2f16_bits(res, cl);
            } else {
                res = ctx.apply_fp32_mod(raw_s0, insn.swz[0], false, true, false);
                if (cl != 0u) res = ctx.emit_fclamp_f32_bits(res, cl);
            }
            break;
        case VH_LOP_FABS:
            // Pure bitwise sign-bit clear preserves sNaN payloads on both f32 and v2f16
            // when unclamped/unswizzled, while honoring FADD-alias swz and clamp modifiers.
            if (is_v2) {
                res = ctx.apply_v2f16_mod(raw_s0, insn.swz[0], true, false);
                if (cl != 0u) res = ctx.emit_fclamp_v2f16_bits(res, cl);
            } else {
                res = ctx.apply_fp32_mod(raw_s0, insn.swz[0], true, false, false);
                if (cl != 0u) res = ctx.emit_fclamp_f32_bits(res, cl);
            }
            break;
        case VH_LOP_FRCP: {
            // Valhall FRCP flushes subnormals on input and output (matches sf32_frcp).
            const SpvId fa_bits = ctx.emit_ftz_f32_bits(prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            const SpvId fa = m.emit_bitcast(tf32, fa_bits);
            res = ctx.emit_ftz_f32_bits(m.emit_bitcast(t32, m.emit_f_div(tf32, m.const_f32(1.0f), fa)));
            break;
        }
        case VH_LOP_FRSQ: {
            if (insn.opcode == VH_OP_FRSQ_APPROX_f32) {
                // Valhall FRSQ_APPROX.f32 computes 1.0 / sqrt(FREXPM.sqrt(x)) (mantissa-only
                // reciprocal square root paired with FREXPM.sqrt + FREXPE.sqrt + FMUL/FMA_RSCALE).
                const SpvId x = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
                const SpvTypeId tb = ctx.t_bool();
                const SpvId sgn = m.emit_bitwise_and(t32, x, m.const_u32(0x80000000u));
                const SpvId mag = m.emit_bitwise_and(t32, x, m.const_u32(0x7FFFFFFFu));
                const SpvId is_zero = m.emit_i_equal(tb, mag, m.const_u32(0u));
                const SpvId is_inf = m.emit_i_equal(tb, mag, m.const_u32(0x7F800000u));
                const SpvId is_nan = m.emit_u_greater_than(tb, mag, m.const_u32(0x7F800000u));
                const SpvId is_neg = m.emit_i_not_equal(tb, sgn, m.const_u32(0u));
                const SpvId exp_u = m.emit_shift_right_logical(t32, mag, m.const_u32(23u));
                const SpvId is_sub = m.emit_logical_and(tb, m.emit_i_equal(tb, exp_u, m.const_u32(0u)),
                                                        m.emit_logical_not(tb, is_zero));
                const SpvId f_x = m.emit_bitcast(tf32, mag);
                const SpvTypeId frexp_members[2] = {tf32, t32};
                const SpvTypeId t_frexp = m.type_struct(frexp_members);
                const SpvId fx_args[1] = {f_x};
                const SpvId fr = m.emit_glsl_ext(t_frexp, spv::GLSLstd450::FrexpStruct, fx_args);
                const uint32_t idx0[1] = {0u};
                const uint32_t idx1[1] = {1u};
                const SpvId fr_m_u = m.emit_bitcast(t32, m.emit_composite_extract(tf32, fr, idx0));
                const SpvId fr_e_u = m.emit_composite_extract(t32, fr, idx1);
                const SpvId sub_mant = m.emit_bitwise_and(t32, mag, m.const_u32(0x007FFFFFu));
                const SpvId msb_in = m.emit_select(t32, is_sub, sub_mant, m.const_u32(1u));
                const SpvId msb_args[1] = {msb_in};
                const SpvId msb = m.emit_glsl_ext(t32, spv::GLSLstd450::FindUMsb, msb_args);
                const SpvId sh = m.emit_i_sub(t32, m.const_u32(23u), msb);
                const SpvId norm_m = m.emit_bitwise_and(t32, m.emit_shift_left_logical(t32, sub_mant, sh),
                                                        m.const_u32(0x007FFFFFu));
                const SpvId sub_m_u = m.emit_bitwise_or(t32, m.const_u32(0x3F000000u), norm_m);
                const SpvId sub_e_u = m.emit_i_sub(t32, msb, m.const_u32(148u));
                const SpvId m_u = m.emit_select(t32, is_sub, sub_m_u, fr_m_u);
                const SpvId e_u = m.emit_select(t32, is_sub, sub_e_u, fr_e_u);
                const SpvId odd_e = m.emit_i_not_equal(tb, m.emit_bitwise_and(t32, e_u, m.const_u32(1u)), m.const_u32(0u));
                const SpvId sqrt_exp = m.emit_select(t32, odd_e, m.const_u32(0x3E800000u), m.const_u32(0x3F000000u));
                const SpvId m_sqrt_u = m.emit_bitwise_or(t32, m.emit_bitwise_and(t32, m_u, m.const_u32(0x007FFFFFu)), sqrt_exp);
                const SpvId m_sqrt_f = m.emit_bitcast(tf32, m_sqrt_u);
                const SpvId sq_args[1] = {m_sqrt_f};
                const SpvId rsq_u = m.emit_bitcast(t32, m.emit_f_div(tf32, m.const_f32(1.0f),
                                                                     m.emit_glsl_ext(tf32, spv::GLSLstd450::Sqrt, sq_args)));
                const SpvId signed_inf = m.emit_bitwise_or(t32, sgn, m.const_u32(0x7F800000u));
                const SpvId bad_neg = m.emit_logical_and(tb, is_neg, m.emit_logical_not(tb, is_zero));
                SpvId out = m.emit_select(t32, is_inf, m.const_u32(0u), rsq_u);
                out = m.emit_select(t32, is_zero, signed_inf, out);
                out = m.emit_select(t32, m.emit_logical_or(tb, is_nan, bad_neg), m.const_u32(0x7FC00000u), out);
                res = out;
                break;
            }
            // Valhall FRSQ flushes subnormals on input and output (matches sf32_frsq).
            // Emit 1.0f / sqrt(fa) instead of GLSLstd450::InverseSqrt to avoid low-precision
            // ~11-bit rsqrtss approximations on software Vulkan drivers.
            const SpvId fa_bits = ctx.emit_ftz_f32_bits(prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            const SpvId fa = m.emit_bitcast(tf32, fa_bits);
            const SpvId args[1] = {fa};
            const SpvId sq = m.emit_glsl_ext(tf32, spv::GLSLstd450::Sqrt, args);
            res = ctx.emit_canon_nan_f32_bits(ctx.emit_ftz_f32_bits(m.emit_bitcast(t32, m.emit_f_div(tf32, m.const_f32(1.0f), sq))));
            break;
        }
        case VH_LOP_FSQRT: {
            const SpvId fa = m.emit_bitcast(tf32, prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            const SpvId args[1] = {fa};
            res = m.emit_bitcast(t32, m.emit_glsl_ext(tf32, spv::GLSLstd450::Sqrt, args));
            break;
        }
        case VH_LOP_FEXP: {
            if (is_v2) {
                const SpvId exp_arg = m.emit_bitcast(
                    tf32, prep_f32(raw_s0, (insn.swz[0] & 1u) ? 2u : 1u, 39u, 38u));
                const SpvId args[1] = {exp_arg};
                const SpvId r_f32 = m.emit_bitcast(t32, m.emit_glsl_ext(tf32, spv::GLSLstd450::Exp2, args));
                res = ctx.emit_f32_bits_to_f16_bits(r_f32);
            } else {
                SpvId exp_arg{0u};
                if (insn.num_srcs >= 2u) {
                    const SpvId q_fp = m.emit_convert_s_to_f(tf32, m.emit_bitcast(ctx.t_i32(), raw_s0));
                    const SpvId scale = m.emit_bitcast(tf32, m.const_u32(0x33800000u));
                    exp_arg = m.emit_f_mul(tf32, q_fp, scale);
                } else {
                    exp_arg = m.emit_bitcast(tf32, prep_f32(raw_s0, insn.swz[0], 39u, 38u));
                }
                const SpvId args[1] = {exp_arg};
                res = m.emit_bitcast(t32, m.emit_glsl_ext(tf32, spv::GLSLstd450::Exp2, args));
            }
            break;
        }
        case VH_LOP_FLOGD: {
            const SpvTypeId tb = ctx.t_bool();
            const SpvId x_u = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            const SpvId mag = m.emit_bitwise_and(t32, x_u, m.const_u32(0x7FFFFFFFu));
            const SpvId is_nan = m.emit_u_greater_than(tb, mag, m.const_u32(0x7F800000u));
            const SpvId is_zero = m.emit_i_equal(tb, mag, m.const_u32(0u));
            const SpvId is_neg = m.emit_logical_and(
                tb, m.emit_i_not_equal(tb, m.emit_bitwise_and(t32, x_u, m.const_u32(0x80000000u)), m.const_u32(0u)),
                m.emit_logical_not(tb, is_zero));
            const SpvId x_exp = m.emit_bitwise_and(
                t32, m.emit_shift_right_logical(t32, x_u, m.const_u32(23u)), m.const_u32(0xFFu));
            const SpvId x_norm = m.emit_logical_and(
                tb, m.emit_i_not_equal(tb, x_exp, m.const_u32(0u)),
                m.emit_i_not_equal(tb, x_exp, m.const_u32(255u)));
            const SpvId m_mant = m.emit_bitwise_or(
                t32, m.emit_bitwise_and(t32, x_u, m.const_u32(0x807FFFFFu)), m.const_u32(0x3F800000u));
            const SpvId m_u = m.emit_select(t32, x_norm, m_mant, x_u);
            const SpvId is_special = m.emit_logical_or(tb, m.emit_logical_or(tb, is_nan, is_zero), is_neg);
            const SpvId safe_m_u = m.emit_select(t32, is_special, m.const_u32(0x3F800000u), m_u);
            const SpvId m_f = m.emit_bitcast(tf32, safe_m_u);
            const SpvId args[1] = {m_f};
            const SpvId lg_f = m.emit_glsl_ext(tf32, spv::GLSLstd450::Log2, args);
            const SpvId dm_f = m.emit_f_sub(tf32, m_f, m.emit_bitcast(tf32, m.const_u32(0x3F800000u)));
            const SpvId q_u = m.emit_bitcast(t32, m.emit_f_div(tf32, lg_f, dm_f));
            const SpvId is_one = m.emit_i_equal(tb, m_u, m.const_u32(0x3F800000u));
            SpvId out = m.emit_select(t32, is_one, m.const_u32(0x3FB8AA3Bu), q_u);
            out = m.emit_select(t32, is_zero, m.const_u32(0x7F800000u), out);
            out = m.emit_select(t32, is_neg, m.const_u32(0x7FC00000u), out);
            out = m.emit_select(t32, is_nan, m.emit_bitwise_or(t32, x_u, m.const_u32(0x00400000u)), out);
            res = out;
            break;
        }
        case VH_LOP_FSIN_TABLE: {
            if (insn.opcode == VH_OP_FSINCOS_f32) {
                const bool is_sin = ((insn.raw >> 30) & 1u) != 0u;
                const SpvId args[1] = {m.emit_bitcast(tf32, raw_s0)};
                res = m.emit_bitcast(
                    t32, m.emit_glsl_ext(tf32, is_sin ? spv::GLSLstd450::Sin : spv::GLSLstd450::Cos, args));
            } else {
                // Valhall FSIN_TABLE.u6: low 6 bits index a 64-entry full-circle sine table
                // at pi/32 rad steps (16 steps per pi/2 quadrant). Bit 30 (.offset) adds +0.5 step.
                const SpvId idx_u = m.emit_bitwise_and(t32, raw_s0, m.const_u32(0x3Fu));
                SpvId idx_f = m.emit_convert_u_to_f(tf32, idx_u);
                if (((insn.raw >> 30) & 1u) != 0u) {
                    idx_f = m.emit_f_add(tf32, idx_f, m.const_f32_bits(0x3F000000u));
                }
                const SpvId theta = m.emit_f_mul(tf32, idx_f, m.const_f32_bits(0x3DC90FDBu));  // pi / 32.0f
                const SpvId args[1] = {theta};
                res = m.emit_bitcast(t32, m.emit_glsl_ext(tf32, spv::GLSLstd450::Sin, args));
            }
            break;
        }
        case VH_LOP_FCOS_TABLE: {
            // Valhall FCOS_TABLE.u6: low 6 bits index a 64-entry full-circle cosine table
            // at pi/32 rad steps (16 steps per pi/2 quadrant). Bit 30 (.offset) adds +0.5 step.
            const SpvId idx_u = m.emit_bitwise_and(t32, raw_s0, m.const_u32(0x3Fu));
            SpvId idx_f = m.emit_convert_u_to_f(tf32, idx_u);
            if (((insn.raw >> 30) & 1u) != 0u) {
                idx_f = m.emit_f_add(tf32, idx_f, m.const_f32_bits(0x3F000000u));
            }
            const SpvId theta = m.emit_f_mul(tf32, idx_f, m.const_f32_bits(0x3DC90FDBu));  // pi / 32.0f
            const SpvId args[1] = {theta};
            res = m.emit_bitcast(t32, m.emit_glsl_ext(tf32, spv::GLSLstd450::Cos, args));
            break;
        }
        case VH_LOP_FROUND: {
            // Valhall round_integer_m (bits 32:30): 0=none(RTE), 1=round_up(Ceil),
            // 2=round_down(Floor), 3=round_zero(Trunc), 4=round_na(Round).
            // Source0 supports widen0 (29:28), neg0 (38), abs0 (39).
            const SpvId a = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            const uint32_t rm = static_cast<uint32_t>((insn.raw >> 30) & 7u);
            const spv::GLSLstd450 op = (rm == 1u)   ? spv::GLSLstd450::Ceil
                                       : (rm == 2u) ? spv::GLSLstd450::Floor
                                       : (rm == 3u) ? spv::GLSLstd450::Trunc
                                       : (rm == 4u) ? spv::GLSLstd450::Round
                                                    : spv::GLSLstd450::RoundEven;
            const SpvId args[1] = {m.emit_bitcast(tf32, a)};
            res = m.emit_bitcast(t32, m.emit_glsl_ext(tf32, op, args));
            break;
        }
        case VH_LOP_FLUSH:
            res = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            break;
        case VH_LOP_LDEXP: {
            // GLSL.std.450 Ldexp is only defined for exp in [-126, 128]. Covering the full
            // f32 subnormal-to-Inf range (2^-149 -> 2^+128 requires +277) takes 3 clamped
            // steps in [-126, 128] (total span [-378, +384]), eliminating SPIR-V UB on
            // extreme 32-bit integer exponents while matching sf32_ldexp bit-for-bit.
            const SpvTypeId ti32 = ctx.t_i32();
            const SpvId lo = m.const_i32(-126);
            const SpvId hi = m.const_i32(128);
            const SpvId c_all[3] = {m.emit_bitcast(ti32, s1), m.const_i32(-378), m.const_i32(384)};
            SpvId rem = m.emit_glsl_ext(ti32, spv::GLSLstd450::SClamp, c_all);
            SpvId cur = m.emit_bitcast(tf32, prep_f32(raw_s0, 0u, 39u, 38u));
            for (int step = 0; step < 3; ++step) {
                const SpvId ca[3] = {rem, lo, hi};
                const SpvId ei = m.emit_glsl_ext(ti32, spv::GLSLstd450::SClamp, ca);
                const SpvId la[2] = {cur, ei};
                cur = m.emit_glsl_ext(tf32, spv::GLSLstd450::Ldexp, la);
                if (step < 2) rem = m.emit_i_sub(ti32, rem, ei);
            }
            res = m.emit_bitcast(t32, cur);
            break;
        }
        case VH_LOP_F32_TO_F16: {
            SpvId a = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            if (cl != 0u) a = ctx.emit_fclamp_f32_bits(a, cl);
            res = ctx.emit_f32_bits_to_f16_bits(a, true);
            break;
        }
        case VH_LOP_F16_TO_F32: {
            const SpvId h = extract_lane16(ctx, raw_s0, insn.swz[0] == 1u ? 1u : 0u, false);
            SpvId a = ctx.emit_f16_bits_to_f32_bits(h);
            if (((insn.raw >> 39) & 1u) != 0u) a = m.emit_bitwise_and(t32, a, m.const_u32(0x7FFFFFFFu));
            if (((insn.raw >> 38) & 1u) != 0u) a = m.emit_bitwise_xor(t32, a, m.const_u32(0x80000000u));
            if (cl != 0u) a = ctx.emit_fclamp_f32_bits(a, cl);
            res = a;
            break;
        }
        case VH_LOP_F32_TO_S32:
            res = ctx.emit_f32_to_s32_sat(prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            break;
        case VH_LOP_F32_TO_U32:
            res = ctx.emit_f32_to_u32_sat(prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            break;
        case VH_LOP_F16_TO_S32: {
            const SpvId h = extract_lane16(ctx, raw_s0, insn.swz[0] == 1u ? 1u : 0u, false);
            SpvId a = ctx.emit_f16_bits_to_f32_bits(h);
            if ((rule.stage_flags & kVhRuleAbsNeg) && (((insn.raw >> 39) & 1u) != 0u)) a = m.emit_bitwise_and(t32, a, m.const_u32(0x7FFFFFFFu));
            if ((rule.stage_flags & kVhRuleAbsNeg) && (((insn.raw >> 38) & 1u) != 0u)) a = m.emit_bitwise_xor(t32, a, m.const_u32(0x80000000u));
            res = ctx.emit_f32_to_s32_sat(a);
            break;
        }
        case VH_LOP_F16_TO_U32: {
            const SpvId h = extract_lane16(ctx, raw_s0, insn.swz[0] == 1u ? 1u : 0u, false);
            SpvId a = ctx.emit_f16_bits_to_f32_bits(h);
            if ((rule.stage_flags & kVhRuleAbsNeg) && (((insn.raw >> 39) & 1u) != 0u)) a = m.emit_bitwise_and(t32, a, m.const_u32(0x7FFFFFFFu));
            if ((rule.stage_flags & kVhRuleAbsNeg) && (((insn.raw >> 38) & 1u) != 0u)) a = m.emit_bitwise_xor(t32, a, m.const_u32(0x80000000u));
            res = ctx.emit_f32_to_u32_sat(a);
            break;
        }
        case VH_LOP_S32_TO_F32:
            res = m.emit_bitcast(t32, m.emit_convert_s_to_f(tf32, m.emit_bitcast(ctx.t_i32(), s0)));
            break;
        case VH_LOP_U32_TO_F32:
            res = m.emit_bitcast(t32, m.emit_convert_u_to_f(tf32, s0));
            break;
        case VH_LOP_S16_TO_F32:
            res = m.emit_bitcast(t32, m.emit_convert_s_to_f(tf32, m.emit_bitcast(ctx.t_i32(), extract_lane16(ctx, raw_s0, insn.swz[0] & 1u, true))));
            break;
        case VH_LOP_U16_TO_F32:
            res = m.emit_bitcast(t32, m.emit_convert_u_to_f(tf32, extract_lane16(ctx, raw_s0, insn.swz[0] & 1u, false)));
            break;
        case VH_LOP_S8_TO_F32:
            res = m.emit_bitcast(t32, m.emit_convert_s_to_f(tf32, m.emit_bitcast(ctx.t_i32(), extract_lane8(ctx, raw_s0, insn.swz[0] & 3u, true))));
            break;
        case VH_LOP_U8_TO_F32:
            res = m.emit_bitcast(t32, m.emit_convert_u_to_f(tf32, extract_lane8(ctx, raw_s0, insn.swz[0] & 3u, false)));
            break;
        case VH_LOP_S16_TO_S32:
            res = extract_lane16(ctx, raw_s0, insn.swz[0] & 1u, true);
            break;
        case VH_LOP_U16_TO_U32:
            res = extract_lane16(ctx, raw_s0, insn.swz[0] & 1u, false);
            break;
        case VH_LOP_S8_TO_S32:
            res = extract_lane8(ctx, raw_s0, insn.swz[0] & 3u, true);
            break;
        case VH_LOP_U8_TO_U32:
            res = extract_lane8(ctx, raw_s0, insn.swz[0] & 3u, false);
            break;
        case VH_LOP_V2F32_TO_V2F16: {
            const SpvId a = prep_f32(raw_s0, 0u, 39u, 38u);
            const SpvId b = prep_f32(raw_s1, 0u, 37u, 36u);
            res = pack_v2i16(ctx, ctx.emit_f32_bits_to_f16_bits(a, true), ctx.emit_f32_bits_to_f16_bits(b, true));
            if (cl != 0u) res = ctx.emit_fclamp_v2f16_bits(res, cl);
            break;
        }
        case VH_LOP_V2F16_TO_V2S16: {
            const SpvId v = prep_v2f16(raw_s0, insn.swz[0], 39u, 38u);
            const SpvId c_lo = m.const_i32(-32768);
            const SpvId c_hi = m.const_i32(32767);
            SpvId lanes[2];
            for (uint32_t k = 0u; k < 2u; ++k) {
                const SpvId s32_v = m.emit_bitcast(ctx.t_i32(), ctx.emit_f32_to_s32_sat(ctx.emit_f16_bits_to_f32_bits(extract_lane16(ctx, v, k, false))));
                const SpvId args[3] = {s32_v, c_lo, c_hi};
                lanes[k] = m.emit_bitcast(t32, m.emit_glsl_ext(ctx.t_i32(), spv::GLSLstd450::SClamp, args));
            }
            res = pack_v2i16(ctx, lanes[0], lanes[1]);
            break;
        }
        case VH_LOP_V2F16_TO_V2U16: {
            const SpvId v = prep_v2f16(raw_s0, insn.swz[0], 39u, 38u);
            const SpvId c_hi = m.const_u32(65535u);
            SpvId lanes[2];
            for (uint32_t k = 0u; k < 2u; ++k) {
                const SpvId u32_v = ctx.emit_f32_to_u32_sat(ctx.emit_f16_bits_to_f32_bits(extract_lane16(ctx, v, k, false)));
                const SpvId args[2] = {u32_v, c_hi};
                lanes[k] = m.emit_glsl_ext(t32, spv::GLSLstd450::UMin, args);
            }
            res = pack_v2i16(ctx, lanes[0], lanes[1]);
            break;
        }
        case VH_LOP_V2S16_TO_V2F16: {
            const SpvId v = ctx.apply_v2i16_swz(raw_s0, insn.swz[0], true);
            const SpvId lo = ctx.emit_f32_bits_to_f16_bits(
                m.emit_bitcast(t32, m.emit_convert_s_to_f(tf32, m.emit_bitcast(ctx.t_i32(), extract_lane16(ctx, v, 0u, true)))));
            const SpvId hi = ctx.emit_f32_bits_to_f16_bits(
                m.emit_bitcast(t32, m.emit_convert_s_to_f(tf32, m.emit_bitcast(ctx.t_i32(), extract_lane16(ctx, v, 1u, true)))));
            res = pack_v2i16(ctx, lo, hi);
            break;
        }
        case VH_LOP_V2U16_TO_V2F16: {
            const SpvId v = ctx.apply_v2i16_swz(raw_s0, insn.swz[0], false);
            const SpvId lo = ctx.emit_f32_bits_to_f16_bits(
                m.emit_bitcast(t32, m.emit_convert_u_to_f(tf32, extract_lane16(ctx, v, 0u, false))));
            const SpvId hi = ctx.emit_f32_bits_to_f16_bits(
                m.emit_bitcast(t32, m.emit_convert_u_to_f(tf32, extract_lane16(ctx, v, 1u, false))));
            res = pack_v2i16(ctx, lo, hi);
            break;
        }
        case VH_LOP_V2S8_TO_V2F16: {
            const uint8_t sw = (insn.swz[0] >= 4u) ? insn.swz[0] : 12u;
            const SpvId v = ctx.apply_v2i16_swz(raw_s0, sw, true);
            const SpvId lo = ctx.emit_f32_bits_to_f16_bits(
                m.emit_bitcast(t32, m.emit_convert_s_to_f(tf32, m.emit_bitcast(ctx.t_i32(), extract_lane16(ctx, v, 0u, true)))));
            const SpvId hi = ctx.emit_f32_bits_to_f16_bits(
                m.emit_bitcast(t32, m.emit_convert_s_to_f(tf32, m.emit_bitcast(ctx.t_i32(), extract_lane16(ctx, v, 1u, true)))));
            res = pack_v2i16(ctx, lo, hi);
            break;
        }
        case VH_LOP_V2U8_TO_V2F16: {
            const uint8_t sw = (insn.swz[0] >= 4u) ? insn.swz[0] : 12u;
            const SpvId v = ctx.apply_v2i16_swz(raw_s0, sw, false);
            const SpvId lo = ctx.emit_f32_bits_to_f16_bits(
                m.emit_bitcast(t32, m.emit_convert_u_to_f(tf32, extract_lane16(ctx, v, 0u, false))));
            const SpvId hi = ctx.emit_f32_bits_to_f16_bits(
                m.emit_bitcast(t32, m.emit_convert_u_to_f(tf32, extract_lane16(ctx, v, 1u, false))));
            res = pack_v2i16(ctx, lo, hi);
            break;
        }
        case VH_LOP_V2S8_TO_V2S16: {
            const uint8_t sw = (insn.swz[0] >= 4u) ? insn.swz[0] : 12u;
            res = ctx.apply_v2i16_swz(raw_s0, sw, true);
            break;
        }
        case VH_LOP_V2U8_TO_V2U16: {
            const uint8_t sw = (insn.swz[0] >= 4u) ? insn.swz[0] : 12u;
            res = ctx.apply_v2i16_swz(raw_s0, sw, false);
            break;
        }
        case VH_LOP_CUBEFACE1: {
            const SpvId a = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            const SpvId b = prep_f32(raw_s1, insn.swz[1], 37u, 36u);
            const SpvId c = prep_f32(raw_s2, insn.swz[2], 35u, 34u);
            const SpvId fx = m.emit_glsl_ext(tf32, spv::GLSLstd450::FAbs, std::array<SpvId, 1>{m.emit_bitcast(tf32, a)});
            const SpvId fy = m.emit_glsl_ext(tf32, spv::GLSLstd450::FAbs, std::array<SpvId, 1>{m.emit_bitcast(tf32, b)});
            const SpvId fz = m.emit_glsl_ext(tf32, spv::GLSLstd450::FAbs, std::array<SpvId, 1>{m.emit_bitcast(tf32, c)});
            const SpvId mxy = m.emit_glsl_ext(tf32, spv::GLSLstd450::NMax, std::array<SpvId, 2>{fx, fy});
            const SpvId ma = m.emit_glsl_ext(tf32, spv::GLSLstd450::NMax, std::array<SpvId, 2>{mxy, fz});
            res = m.emit_bitcast(t32, ma);
            break;
        }
        case VH_LOP_CUBEFACE2: {
            const SpvTypeId tb = ctx.t_bool();
            // Mali face index: 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z
            const SpvId vx = m.emit_bitcast(tf32, prep_f32(raw_s0, insn.swz[0], 39u, 38u));
            const SpvId vy = m.emit_bitcast(tf32, prep_f32(raw_s1, insn.swz[1], 37u, 36u));
            const SpvId vz = m.emit_bitcast(tf32, prep_f32(raw_s2, insn.swz[2], 35u, 34u));
            const SpvId ax = m.emit_glsl_ext(tf32, spv::GLSLstd450::FAbs, std::array<SpvId, 1>{vx});
            const SpvId ay = m.emit_glsl_ext(tf32, spv::GLSLstd450::FAbs, std::array<SpvId, 1>{vy});
            const SpvId az = m.emit_glsl_ext(tf32, spv::GLSLstd450::FAbs, std::array<SpvId, 1>{vz});
            const SpvId f0 = m.const_f32(0.0f);
            const SpvId x_dom = m.emit_logical_and(tb, m.emit_f_ord_greater_than_equal(tb, ax, ay),
                                                   m.emit_f_ord_greater_than_equal(tb, ax, az));
            const SpvId y_dom = m.emit_logical_and(tb, m.emit_f_ord_greater_than_equal(tb, ay, ax),
                                                   m.emit_f_ord_greater_than_equal(tb, ay, az));
            const SpvId fx_face = m.emit_select(t32, m.emit_f_ord_greater_than_equal(tb, vx, f0),
                                                m.const_u32(0u), m.const_u32(1u));
            const SpvId fy_face = m.emit_select(t32, m.emit_f_ord_greater_than_equal(tb, vy, f0),
                                                m.const_u32(2u), m.const_u32(3u));
            const SpvId fz_face = m.emit_select(t32, m.emit_f_ord_greater_than_equal(tb, vz, f0),
                                                m.const_u32(4u), m.const_u32(5u));
            const SpvId yz_face = m.emit_select(t32, y_dom, fy_face, fz_face);
            res = m.emit_select(t32, x_dom, fx_face, yz_face);
            break;
        }
        case VH_LOP_CUBE_SSEL: {
            const SpvTypeId tb = ctx.t_bool();
            // face 0: -y; face 1: +y; face 5: -x; default (2,3,4): +x
            const SpvId sx = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            const SpvId sy = prep_f32(raw_s1, insn.swz[1], 37u, 36u);
            const SpvId sign = m.const_u32(0x80000000u);
            const SpvId neg_x = m.emit_bitwise_xor(t32, sx, sign);
            const SpvId neg_y = m.emit_bitwise_xor(t32, sy, sign);
            SpvId r = sx;
            r = m.emit_select(t32, m.emit_i_equal(tb, raw_s2, m.const_u32(5u)), neg_x, r);
            r = m.emit_select(t32, m.emit_i_equal(tb, raw_s2, m.const_u32(1u)), sy, r);
            r = m.emit_select(t32, m.emit_i_equal(tb, raw_s2, m.const_u32(0u)), neg_y, r);
            res = r;
            break;
        }
        case VH_LOP_CUBE_TSEL: {
            const SpvTypeId tb = ctx.t_bool();
            // face 2: +x; face 3: -x; face 0,1,4,5: -y; default: +y
            const SpvId sx = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            const SpvId sy = prep_f32(raw_s1, insn.swz[1], 37u, 36u);
            const SpvId sign = m.const_u32(0x80000000u);
            const SpvId neg_x = m.emit_bitwise_xor(t32, sx, sign);
            const SpvId neg_y = m.emit_bitwise_xor(t32, sy, sign);
            const SpvId is_0 = m.emit_i_equal(tb, raw_s2, m.const_u32(0u));
            const SpvId is_1 = m.emit_i_equal(tb, raw_s2, m.const_u32(1u));
            const SpvId is_4 = m.emit_i_equal(tb, raw_s2, m.const_u32(4u));
            const SpvId is_5 = m.emit_i_equal(tb, raw_s2, m.const_u32(5u));
            const SpvId is_neg_y = m.emit_logical_or(tb, m.emit_logical_or(tb, is_0, is_1),
                                                     m.emit_logical_or(tb, is_4, is_5));
            SpvId r = m.emit_select(t32, is_neg_y, neg_y, sy);
            r = m.emit_select(t32, m.emit_i_equal(tb, raw_s2, m.const_u32(3u)), neg_x, r);
            r = m.emit_select(t32, m.emit_i_equal(tb, raw_s2, m.const_u32(2u)), sx, r);
            res = r;
            break;
        }
        case VH_LOP_FREXPE: {
            const SpvTypeId tb = ctx.t_bool();
            const SpvId c0 = m.const_u32(0u);
            const uint32_t special = insn.special & 3u;
            const bool neg_exp = ((insn.raw >> 30) & 1u) != 0u;
            const SpvTypeId frexp_members[2] = {tf32, t32};
            const SpvTypeId t_frexp = m.type_struct(frexp_members, 0x46525850u);
            const uint32_t idx1[1] = {1u};
            auto emit_frexpe_f32 = [&](SpvId x_u) -> SpvId {
                const SpvId absx = m.emit_bitwise_and(t32, x_u, m.const_u32(0x7FFFFFFFu));
                const SpvId is_zero = m.emit_i_equal(tb, absx, c0);
                const SpvId is_inf_nan = m.emit_u_greater_than_equal(tb, absx, m.const_u32(0x7F800000u));
                const SpvId is_special = m.emit_logical_or(tb, is_zero, is_inf_nan);
                const SpvId raw_exp = m.emit_shift_right_logical(t32, absx, m.const_u32(23u));
                const SpvId is_subnorm = m.emit_logical_and(tb, m.emit_i_equal(tb, raw_exp, c0),
                                                            m.emit_logical_not(tb, is_zero));

                const SpvId fx = m.emit_bitcast(tf32, x_u);
                const SpvId fr = m.emit_glsl_ext(t_frexp, spv::GLSLstd450::FrexpStruct, std::array<SpvId, 1>{fx});
                const SpvId norm_frexp_e = m.emit_composite_extract(t32, fr, idx1);

                // Normalize subnormals explicitly via FindUMsb so drivers whose FrexpStruct
                // ignores subnormals (e.g. Mesa NIR nir_lower_frexp) still match nterp bit-for-bit.
                const SpvId mant = m.emit_bitwise_and(t32, absx, m.const_u32(0x007FFFFFu));
                const SpvId safe_mant = m.emit_select(t32, is_subnorm, mant, m.const_u32(1u));
                const SpvId msb = m.emit_glsl_ext(t32, spv::GLSLstd450::FindUMsb, std::array<SpvId, 1>{safe_mant});
                const SpvId sub_frexp_e = m.emit_i_sub(t32, msb, m.const_u32(148u));  // (msb - 22) - 126
                const SpvId frexp_e = m.emit_select(t32, is_subnorm, sub_frexp_e, norm_frexp_e);

                SpvId adj_e = c0;
                if (special == 0u) {
                    adj_e = frexp_e;
                } else if (special == 1u) {
                    const SpvId e_plus_1 = m.emit_i_add(t32, frexp_e, m.const_u32(1u));
                    adj_e = m.emit_shift_right_arithmetic(t32, e_plus_1, m.const_u32(1u));
                } else if (special == 2u) {
                    adj_e = m.emit_i_sub(t32, frexp_e, m.const_u32(1u));
                }
                if (neg_exp) {
                    adj_e = m.emit_i_sub(t32, c0, adj_e);
                }
                return m.emit_select(t32, is_special, c0, adj_e);
            };
            if (is_v2) {
                const SpvId v = ctx.apply_v2i16_swz(raw_s0, insn.swz[0] & 3u, false);
                const SpvId l0 = emit_frexpe_f32(ctx.emit_f16_bits_to_f32_bits(extract_lane16(ctx, v, 0u, false)));
                const SpvId l1 = emit_frexpe_f32(ctx.emit_f16_bits_to_f32_bits(extract_lane16(ctx, v, 1u, false)));
                res = pack_v2i16(ctx, l0, l1);
            } else {
                res = emit_frexpe_f32(ctx.apply_fp32_mod(raw_s0, insn.swz[0], false, false, false));
            }
            break;
        }
        case VH_LOP_FREXPM: {
            const SpvTypeId tb = ctx.t_bool();
            const SpvId c0 = m.const_u32(0u);
            const SpvId x_u = prep_f32(raw_s0, insn.swz[0], 39u, 38u);
            const SpvId sign = m.emit_bitwise_and(t32, x_u, m.const_u32(0x80000000u));
            const SpvId absx = m.emit_bitwise_and(t32, x_u, m.const_u32(0x7FFFFFFFu));
            const SpvId is_zero = m.emit_i_equal(tb, absx, c0);
            const SpvId is_nan = m.emit_u_greater_than(tb, absx, m.const_u32(0x7F800000u));
            const SpvId is_inf = m.emit_i_equal(tb, absx, m.const_u32(0x7F800000u));
            const SpvId raw_exp = m.emit_shift_right_logical(t32, absx, m.const_u32(23u));
            const SpvId is_subnorm = m.emit_logical_and(tb, m.emit_i_equal(tb, raw_exp, c0),
                                                        m.emit_logical_not(tb, is_zero));

            const SpvTypeId frexp_members[2] = {tf32, t32};
            const SpvTypeId t_frexp = m.type_struct(frexp_members, 0x46525850u);
            const SpvId fx = m.emit_bitcast(tf32, x_u);
            const SpvId fr = m.emit_glsl_ext(t_frexp, spv::GLSLstd450::FrexpStruct, std::array<SpvId, 1>{fx});
            const uint32_t idx0[1] = {0u};
            const uint32_t idx1[1] = {1u};
            const SpvId norm_sig_bits = m.emit_bitcast(t32, m.emit_composite_extract(tf32, fr, idx0));
            const SpvId norm_frexp_e = m.emit_composite_extract(t32, fr, idx1);

            const SpvId mant = m.emit_bitwise_and(t32, absx, m.const_u32(0x007FFFFFu));
            const SpvId safe_mant = m.emit_select(t32, is_subnorm, mant, m.const_u32(1u));
            const SpvId msb = m.emit_glsl_ext(t32, spv::GLSLstd450::FindUMsb, std::array<SpvId, 1>{safe_mant});
            const SpvId sub_sh = m.emit_i_sub(t32, m.const_u32(23u), msb);
            const SpvId sub_mant = m.emit_bitwise_and(t32, m.emit_shift_left_logical(t32, safe_mant, sub_sh),
                                                      m.const_u32(0x007FFFFFu));
            const SpvId sub_sig_bits = m.emit_bitwise_or(t32, m.emit_bitwise_or(t32, sign, m.const_u32(126u << 23)),
                                                         sub_mant);
            const SpvId sub_frexp_e = m.emit_i_sub(t32, msb, m.const_u32(148u));

            const SpvId sig_bits = m.emit_select(t32, is_subnorm, sub_sig_bits, norm_sig_bits);
            const SpvId frexp_e = m.emit_select(t32, is_subnorm, sub_frexp_e, norm_frexp_e);
            const SpvId sig_no_exp = m.emit_bitwise_and(t32, sig_bits, m.const_u32(0x807FFFFFu));

            const uint32_t special = insn.special & 3u;
            SpvId normal_res = x_u;
            if (special == 0u) {
                normal_res = sig_bits;
            } else if (special == 1u) {
                const SpvId odd = m.emit_i_not_equal(tb, m.emit_bitwise_and(t32, frexp_e, m.const_u32(1u)), c0);
                const SpvId new_e = m.emit_select(t32, odd, m.const_u32(125u << 23), m.const_u32(126u << 23));
                normal_res = m.emit_bitwise_or(t32, sig_no_exp, new_e);
            } else if (special == 2u) {
                normal_res = m.emit_bitwise_or(t32, sig_no_exp, m.const_u32(127u << 23));
            }

            const SpvId qnan_res = m.emit_bitwise_or(t32, x_u, m.const_u32(0x00400000u));
            const SpvId inf_res = (special == 2u)
                ? m.emit_bitwise_or(t32, sign, m.const_u32(0x3F800000u))
                : x_u;

            SpvId r = m.emit_select(t32, is_inf, inf_res, normal_res);
            r = m.emit_select(t32, is_nan, qnan_res, r);
            res = m.emit_select(t32, is_zero, x_u, r);
            break;
        }
        case VH_LOP_FPCLASS: {
            const SpvTypeId tb = ctx.t_bool();
            const SpvId c0 = m.const_u32(0u);
            if (insn.opcode == VH_OP_FPCLASS_f16) {
                SpvId h = extract_lane16(ctx, raw_s0, (insn.swz[0] & 1u) ? 1u : 0u, false);
                if (((insn.raw >> 39) & 1u) != 0u) {
                    h = m.emit_bitwise_and(t32, h, m.const_u32(0x7FFFu));
                }
                if (((insn.raw >> 38) & 1u) != 0u) {
                    h = m.emit_bitwise_xor(t32, h, m.const_u32(0x8000u));
                }
                const SpvId neg = m.emit_i_not_equal(tb, m.emit_bitwise_and(t32, h, m.const_u32(0x8000u)), c0);
                const SpvId exp = m.emit_bitwise_and(t32, m.emit_shift_right_logical(t32, h, m.const_u32(10u)),
                                                     m.const_u32(0x1Fu));
                const SpvId mant = m.emit_bitwise_and(t32, h, m.const_u32(0x03FFu));
                const SpvId exp_is_1f = m.emit_i_equal(tb, exp, m.const_u32(0x1Fu));
                const SpvId exp_is_0 = m.emit_i_equal(tb, exp, c0);
                const SpvId mant_is_0 = m.emit_i_equal(tb, mant, c0);
                const SpvId is_qnan = m.emit_i_not_equal(tb, m.emit_bitwise_and(t32, mant, m.const_u32(0x0200u)), c0);

                const SpvId nan_mask = m.emit_select(t32, is_qnan, m.const_u32(1u << 1), m.const_u32(1u << 0));
                const SpvId inf_mask = m.emit_select(t32, neg, m.const_u32(1u << 2), m.const_u32(1u << 9));
                const SpvId ff_mask = m.emit_select(t32, mant_is_0, inf_mask, nan_mask);

                const SpvId zero_mask = m.emit_select(t32, neg, m.const_u32(1u << 5), m.const_u32(1u << 6));
                const SpvId sub_mask = m.emit_select(t32, neg, m.const_u32(1u << 4), m.const_u32(1u << 7));
                const SpvId z_mask = m.emit_select(t32, mant_is_0, zero_mask, sub_mask);

                const SpvId norm_mask = m.emit_select(t32, neg, m.const_u32(1u << 3), m.const_u32(1u << 8));
                const SpvId fin_mask = m.emit_select(t32, exp_is_0, z_mask, norm_mask);
                res = m.emit_select(t32, exp_is_1f, ff_mask, fin_mask);
                break;
            }
            const SpvId a = prep_f32(raw_s0, 0u, 39u, 38u);
            const SpvId neg = m.emit_i_not_equal(tb, m.emit_bitwise_and(t32, a, m.const_u32(0x80000000u)), c0);
            const SpvId exp = m.emit_bitwise_and(t32, m.emit_shift_right_logical(t32, a, m.const_u32(23u)),
                                                 m.const_u32(0xFFu));
            const SpvId mant = m.emit_bitwise_and(t32, a, m.const_u32(0x007FFFFFu));
            const SpvId exp_is_ff = m.emit_i_equal(tb, exp, m.const_u32(0xFFu));
            const SpvId exp_is_0 = m.emit_i_equal(tb, exp, c0);
            const SpvId mant_is_0 = m.emit_i_equal(tb, mant, c0);
            const SpvId is_qnan = m.emit_i_not_equal(tb, m.emit_bitwise_and(t32, mant, m.const_u32(0x00400000u)), c0);

            const SpvId nan_mask = m.emit_select(t32, is_qnan, m.const_u32(1u << 1), m.const_u32(1u << 0));
            const SpvId inf_mask = m.emit_select(t32, neg, m.const_u32(1u << 2), m.const_u32(1u << 9));
            const SpvId ff_mask = m.emit_select(t32, mant_is_0, inf_mask, nan_mask);

            const SpvId zero_mask = m.emit_select(t32, neg, m.const_u32(1u << 5), m.const_u32(1u << 6));
            const SpvId sub_mask = m.emit_select(t32, neg, m.const_u32(1u << 4), m.const_u32(1u << 7));
            const SpvId z_mask = m.emit_select(t32, mant_is_0, zero_mask, sub_mask);

            const SpvId norm_mask = m.emit_select(t32, neg, m.const_u32(1u << 3), m.const_u32(1u << 8));
            const SpvId fin_mask = m.emit_select(t32, exp_is_0, z_mask, norm_mask);
            res = m.emit_select(t32, exp_is_ff, ff_mask, fin_mask);
            break;
        }
        case VH_LOP_FSINCOS_OFFSET: {
            const SpvTypeId tb = ctx.t_bool();
            const SpvId absx = m.emit_bitwise_and(t32, raw_s0, m.const_u32(0x7FFFFFFFu));
            const SpvId is_bad = m.emit_u_greater_than_equal(tb, absx, m.const_u32(0x7F800000u));

            const SpvId f = m.emit_bitcast(tf32, raw_s0);
            // 3-term Cody-Waite reduction of x modulo pi/2 to [-pi/4, +pi/4].
            const SpvId inv_half_pi = m.const_f32_bits(0x3F22F983u);  // 2 / pi
            const SpvId v = m.emit_f_mul(tf32, f, inv_half_pi);
            const SpvId abs_v = m.emit_glsl_ext(tf32, spv::GLSLstd450::FAbs, std::array<SpvId, 1>{v});
            const SpvId q_abs = m.emit_glsl_ext(
                tf32, spv::GLSLstd450::Floor,
                std::array<SpvId, 1>{m.emit_f_add(tf32, abs_v, m.const_f32(0.5f))});
            const SpvId is_neg = m.emit_f_ord_less_than(tb, v, m.const_f32(0.0f));
            const SpvId q = m.emit_select(tf32, is_neg, m.emit_f_negate(tf32, q_abs), q_abs);

            const SpvId hp_hi = m.const_f32_bits(0x3FC90000u);   // 1.5703125f
            const SpvId hp_mid = m.const_f32_bits(0x39FDA000u);  // 4.837512969970703125e-4f
            const SpvId hp_lo = m.const_f32_bits(0x33A22169u);   // 7.549789948768648e-8f
            const SpvId r1 = m.emit_f_sub(tf32, f, m.emit_f_mul(tf32, q, hp_hi));
            const SpvId r2 = m.emit_f_sub(tf32, r1, m.emit_f_mul(tf32, q, hp_mid));
            const SpvId r3 = m.emit_f_sub(tf32, r2, m.emit_f_mul(tf32, q, hp_lo));
            res = m.emit_select(t32, is_bad, m.const_u32(0x7FC00000u), m.emit_bitcast(t32, r3));
            break;
        }
        default:
            return false;
    }

    ctx.commit_stage_c32(insn, rule, res);
    return !m.oom();
}

bool build_alu_probe_module(uint64_t raw_insn,
                            uint8_t gpu_arch,
                            std::vector<uint32_t> &out_spirv,
                            uint16_t *out_opcode,
                            bool debug_symbols) {
    VhInsn insn{};
    if (vh_decode(raw_insn, gpu_arch, &insn) != VH_DEC_OK) {
        return false;
    }
    if (out_opcode) *out_opcode = insn.opcode;
    if (insn.opcode >= kVhTotalSpecs || valhall_spirv_lower_table[insn.opcode] == nullptr) {
        return false;
    }

    SpvModule mod(spv::kVersion1_6);
    mod.set_debug_symbols(debug_symbols);
    mod.require_capability(spv::Capability::Shader);
    mod.emit_memory_model(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);

    const SpvTypeId t_void = mod.type_void();
    const SpvTypeId t_fn = mod.type_function(t_void);
    const SpvTypeId t_u32 = mod.type_int(32u, false);
    const SpvTypeId t_arr = mod.type_runtime_array(t_u32);
    mod.decorate_u32(t_arr.as_id(), spv::Decoration::ArrayStride, 4u);

    const SpvTypeId members[1] = {t_arr};
    const SpvTypeId t_blk = mod.type_struct(members, 1u);
    mod.decorate(t_blk.as_id(), spv::Decoration::Block);
    mod.member_decorate_u32(t_blk, 0u, spv::Decoration::Offset, 0u);

    const SpvTypeId t_ptr_blk = mod.type_pointer(spv::StorageClass::StorageBuffer, t_blk);
    const SpvTypeId t_ptr_u32 = mod.type_pointer(spv::StorageClass::StorageBuffer, t_u32);

    const SpvId in_buf = mod.emit_global_variable(t_ptr_blk, spv::StorageClass::StorageBuffer);
    mod.decorate_u32(in_buf, spv::Decoration::DescriptorSet, 0u);
    mod.decorate_u32(in_buf, spv::Decoration::Binding, 0u);

    const SpvId out_buf = mod.emit_global_variable(t_ptr_blk, spv::StorageClass::StorageBuffer);
    mod.decorate_u32(out_buf, spv::Decoration::DescriptorSet, 0u);
    mod.decorate_u32(out_buf, spv::Decoration::Binding, 1u);

    const SpvId main_fn = mod.emit_function(t_void, spv::FunctionControlMask::None, t_fn.as_id());
    const SpvId iface[2] = {in_buf, out_buf};
    mod.emit_entry_point(spv::ExecutionModel::GLCompute, main_fn, "main", iface);
    const uint32_t ls[3] = {1u, 1u, 1u};
    mod.emit_execution_mode(main_fn, spv::ExecutionMode::LocalSize, ls);

    if (debug_symbols) {
        mod.debug_name(main_fn, "main");
        mod.debug_name(in_buf, "in_buf");
        mod.debug_name(out_buf, "out_buf");
    }

    (void)mod.emit_label();
    if (debug_symbols) {
        mod.debug_valhall_pc(0u);
    }

    ProbeRegFile regs(mod, in_buf, t_u32, t_ptr_u32);
    VhLowerCtx ctx(mod, regs, gpu_arch);
    if (!vh_lower_alu_insn(ctx, insn)) {
        return false;
    }

    const uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const SpvId c0 = mod.const_u32(0u);
    const SpvId out_idxs0[2] = {c0, c0};
    const SpvId out_ptr0 = mod.emit_access_chain(t_ptr_u32, out_buf, out_idxs0);
    mod.emit_store(out_ptr0, regs.read_gpr32(dst_reg));

    if (kVhLowerRules[insn.opcode].dispatch == VH_LDISP_ALU64 && dst_reg + 1u < 64u) {
        const SpvId out_idxs1[2] = {c0, mod.const_u32(1u)};
        const SpvId out_ptr1 = mod.emit_access_chain(t_ptr_u32, out_buf, out_idxs1);
        mod.emit_store(out_ptr1, regs.read_gpr32(static_cast<uint8_t>(dst_reg + 1u)));
    }

    mod.emit_return();
    mod.emit_function_end();
    return mod.finalize(out_spirv);
}

}  // namespace v2s

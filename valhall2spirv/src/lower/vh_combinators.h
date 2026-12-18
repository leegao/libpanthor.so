#pragma once

#include "ir/spv_module.h"
#include "valhall_spirv_lower_gen.h"

#include <cstdint>
#include <vector>

namespace v2s {

/**
 * Abstract register/FAU/BuiltIn provider used by VhLowerCtx so the Stage A/B/C
 * combinators are completely decoupled from both M2 single-instruction probes
 * and M3 full-CFG hybrid-SSA translation.
 */
class VhRegFile {
public:
    virtual ~VhRegFile() = default;

    virtual SpvId read_gpr32(uint8_t reg) = 0;
    virtual void write_gpr32(uint8_t reg, SpvId val_u32) = 0;
    virtual void begin_sub_block() noexcept {}
    virtual void flush_all() {}
    virtual SpvId read_fau32(uint8_t fau_page, uint8_t index) = 0;
    virtual SpvId read_special64(uint8_t fau_page, uint8_t spec_idx) = 0;
};

/**
 * Stateful SPIR-V lowering context for Valhall Stage A / Stage B / Stage C
 * denotational combinators over SpvModule.
 */
class VhLowerCtx {
public:
    VhLowerCtx(SpvModule &mod, VhRegFile &regs, uint8_t gpu_arch = 11u);

    SpvModule &mod() noexcept { return mod_; }
    VhRegFile &regs() noexcept { return regs_; }
    uint8_t gpu_arch() const noexcept { return gpu_arch_; }

    // Cached common SPIR-V types
    SpvTypeId t_bool() const noexcept { return t_bool_; }
    SpvTypeId t_u32() const noexcept { return t_u32_; }
    SpvTypeId t_i32() const noexcept { return t_i32_; }
    SpvTypeId t_u64();
    SpvTypeId t_f32() const noexcept { return t_f32_; }
    SpvTypeId t_f16();
    SpvTypeId t_v2f16();
    SpvTypeId t_v2f32();

    // Stage A combinators
    static uint32_t small_constant_bits(uint8_t idx, uint8_t gpu_arch) noexcept;
    SpvId decode_src32(uint8_t src_enc, uint8_t fau_page);
    SpvId decode_src64_widened(uint8_t src_enc, uint8_t fau_page, uint8_t swz, bool is_signed);
    SpvId apply_int_widen32(SpvId raw_u32, uint8_t swz, bool is_signed);
    SpvId apply_v2i16_swz(SpvId raw_u32, uint8_t swz, bool is_signed);
    SpvId apply_fp32_mod(SpvId raw_u32, uint8_t swz, bool do_abs, bool do_neg, bool ftz_in);
    SpvId apply_v2f16_mod(SpvId raw_u32, uint8_t swz, bool do_abs, bool do_neg);

    // Semantic corner-case guards (Milestone 2 Workstream 2B)
    SpvId emit_ftz_f32_bits(SpvId f32_bits_u32);
    SpvId emit_shift_sat_lsl32(SpvId val_u32, SpvId amt_u32);
    SpvId emit_shift_sat_lsr32(SpvId val_u32, SpvId amt_u32);
    SpvId emit_shift_sat_asr32(SpvId val_u32, SpvId amt_u32);
    SpvId emit_f32_to_s32_sat(SpvId f32_bits_u32);
    SpvId emit_f32_to_u32_sat(SpvId f32_bits_u32);
    SpvId emit_safe_sdiv32(SpvId num_u32, SpvId den_u32);
    SpvId emit_safe_udiv32(SpvId num_u32, SpvId den_u32);
    SpvId emit_safe_srem32(SpvId num_u32, SpvId den_u32);
    SpvId emit_safe_urem32(SpvId num_u32, SpvId den_u32);
    SpvId emit_fmin_ieee32(SpvId a_bits_u32, SpvId b_bits_u32);
    SpvId emit_fmax_ieee32(SpvId a_bits_u32, SpvId b_bits_u32);
    SpvId emit_fclamp_f32_bits(SpvId f32_bits_u32, uint8_t clamp_mode);
    SpvId emit_fmin_ieee_v2f16(SpvId va_bits_u32, SpvId vb_bits_u32);
    SpvId emit_fmax_ieee_v2f16(SpvId va_bits_u32, SpvId vb_bits_u32);
    SpvId emit_fclamp_v2f16_bits(SpvId v2f16_bits_u32, uint8_t clamp_mode);
    SpvId emit_f16_bits_to_f32_bits(SpvId f16_in_low16_u32);
    SpvId emit_f32_bits_to_f16_bits(SpvId f32_bits_u32, bool preserve_nan_sign = false);
    SpvId emit_canon_nan_f32_bits(SpvId f32_bits_u32);
    SpvId emit_canon_nan_v2f16_bits(SpvId v2f16_bits_u32);

    // Comparison & SWAR helpers
    SpvId emit_icmp32_bool(SpvId a_u32, SpvId b_u32, uint8_t cmpf, bool is_signed);
    SpvId emit_fcmp32_bool(SpvId a_bits_u32, SpvId b_bits_u32, uint8_t cmpf);
    SpvId emit_fcmp16_bool(SpvId fa_f16, SpvId fb_f16, uint8_t cmpf);
    SpvId emit_pack_cmp_result32(SpvId cond_bool, uint32_t rt);
    SpvId emit_pack_cmp_result16(SpvId cond_bool, uint32_t rt);
    SpvId emit_clz32(SpvId val_u32);

    // Stage C combinators (enforcing NEW-1 packed_v2_mask vs scalar_h1 invariant)
    SpvId emit_stage_c32(SpvId prev_u32, SpvId core_u32, uint8_t dest_kind, uint8_t dest_width);
    void commit_stage_c32(const VhInsn &insn, const VhLowerRule &rule, SpvId core_u32);
    void commit_stage_c64(const VhInsn &insn, SpvId val_u64);

private:
    SpvModule &mod_;
    VhRegFile &regs_;
    uint8_t gpu_arch_ = 11u;

    SpvTypeId t_bool_{0u};
    SpvTypeId t_u32_{0u};
    SpvTypeId t_i32_{0u};
    SpvTypeId t_u64_{0u};
    SpvTypeId t_f32_{0u};
    SpvTypeId t_f16_{0u};
    SpvTypeId t_v2f16_{0u};
    SpvTypeId t_v2f32_{0u};
};

/**
 * Decodes a single 64-bit Valhall ALU32/ALU64 instruction and emits a
 * self-contained Vulkan 1.3 compute probe shader into `out_spirv`.
 *
 * SSBO layout:
 *   Set 0 Binding 0 (in_buf, u32[]):  [0..7] = initial r0..r7, [8..11] = FAU u0..u3
 *   Set 0 Binding 1 (out_buf, u32[]): [0] = final dst_lo, [1] = final dst_hi (for alu64)
 *
 * Returns false if `raw_insn` fails `vh_decode` (e.g., illegal encoding or DDK
 * ModInfo violation) or is not an ALU32/ALU64 instruction.
 */
bool build_alu_probe_module(uint64_t raw_insn,
                            uint8_t gpu_arch,
                            std::vector<uint32_t> &out_spirv,
                            uint16_t *out_opcode = nullptr,
                            bool debug_symbols = false);

}  // namespace v2s

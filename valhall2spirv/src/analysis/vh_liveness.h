#pragma once

#include "frontend/vh_cfg.h"
#include "lower/vh_combinators.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace v2s {

/**
 * Pass 3: 64-bit bitmask register liveness dataflow results per basic block.
 */
struct VhLivenessInfo {
    std::vector<uint64_t> gen;
    std::vector<uint64_t> kill;
    std::vector<uint64_t> live_in;
    std::vector<uint64_t> live_out;
    uint64_t cross_mask = 0ULL;  // Registers live across at least one CFG edge (need OpVariable Function)
    uint64_t used_mask = 0ULL;   // All GPRs read or written anywhere in the shader
};

/**
 * Computes exact 64-bit GPR liveness bitmasks (`gen`, `kill`, `live_in`,
 * `live_out`) and `cross_mask` across all basic blocks of `cfg`.
 */
void vh_compute_liveness(const VhCfg &cfg,
                         uint64_t output_reg_mask,
                         uint64_t spd_preload_mask,
                         VhLivenessInfo &out);

/**
 * Hybrid Register-File SSA implementation of VhRegFile:
 *   - Allocates OpVariable Function %u32 ONLY for registers in `cross_mask`.
 *   - Performs intra-block SSA value forwarding via `local_val[64]`.
 *   - Flushes only `(dirty_mask & live_out[B] & cross_mask)` on block exit.
 *   - Initializes `spd_preload_mask` registers from the input SSBO in block 0.
 */
class VhHybridRegFile final : public VhRegFile {
public:
    VhHybridRegFile(SpvModule &mod,
                    SpvId in_buf,
                    SpvTypeId t_u32,
                    SpvTypeId t_ptr_ssbo_u32,
                    uint64_t cross_mask,
                    uint64_t spd_preload_mask,
                    uint32_t fau_base_word = 64u,
                    uint32_t fau_word_mask = 63u);

    /**
     * Emits OpVariable Function %u32 declarations for all `cross_mask` registers.
     * MUST be called at the very top of the function's entry block immediately
     * after its OpLabel (SPIR-V §2.16.1).
     */
    void emit_function_vars(bool debug_symbols);

    /**
     * Loads `spd_preload_mask` registers from Set 0 Binding 0 and initializes
     * all `cross_mask` OpVariable Function slots (with preloaded value or 0)
     * so no OpLoad can ever read an uninitialized variable.
     */
    void emit_entry_preload(uint64_t entry_live_in);

    /** Sets a compute built-in preload value for `reg` at function entry. */
    void set_builtin_preload(uint8_t reg, SpvId val_u32);

    /** Binds the SubgroupLocalInvocationId Input variable for special FAU 0xE2 (lane_id). */
    void set_subgroup_local_id(SpvId var_id) noexcept { gl_subgroup_local_id_ = var_id; }

    /** Binds the compute LocalInvocationIndex Input variable for architectural 16-lane warp lane_id (LocalInvocationIndex & 15). */
    void set_compute_local_idx(SpvId var_id) noexcept { gl_compute_local_idx_ = var_id; }

    /** Sets the current instruction byte PC (pc_index * 8) for special FAU 0xFE/0xFF (program_counter). */
    void set_cur_pc_bytes(uint32_t pc_bytes) noexcept { cur_pc_bytes_ = pc_bytes; }

    /** Sets the word offset in `in_buf_` where the 64-bit guest shader base VA (lo32, hi32) is stored (0 = none). */
    void set_shader_base_va_word(uint32_t word_off) noexcept { shader_base_va_word_ = word_off; }

    /** Resets intra-block local_val[64] and dirty_mask at the start of a basic block. */
    void begin_block(uint32_t bb_idx) noexcept;

    /** Flushes `(dirty_mask & live_out_mask & cross_mask)` via OpStore before block terminator. */
    void flush_block(uint64_t live_out_mask);
    void begin_sub_block() noexcept override { begin_block(UINT32_MAX); }
    void flush_all() override { flush_block(~0ULL); }

    // VhRegFile overrides
    SpvId read_gpr32(uint8_t reg) override;
    void write_gpr32(uint8_t reg, SpvId val_u32) override;
    SpvId read_fau32(uint8_t fau_page, uint8_t index) override;
    SpvId read_special64(uint8_t fau_page, uint8_t spec_idx) override;

    uint32_t num_func_vars() const noexcept { return num_func_vars_; }
    uint32_t num_ssa_forwards() const noexcept { return num_ssa_forwards_; }
    uint32_t num_loads_emitted() const noexcept { return num_loads_; }
    uint32_t num_stores_emitted() const noexcept { return num_stores_; }
    uint64_t cross_mask() const noexcept { return cross_mask_; }

private:
    SpvId load_in_buf_word(uint32_t word_index);

    SpvModule &mod_;
    SpvId in_buf_{0u};
    SpvId gl_subgroup_local_id_{0u};
    SpvId gl_compute_local_idx_{0u};
    SpvTypeId t_u32_{0u};
    SpvTypeId t_ptr_ssbo_u32_{0u};
    SpvTypeId t_ptr_fn_u32_{0u};

    uint64_t cross_mask_ = 0ULL;
    uint64_t spd_preload_mask_ = 0ULL;
    uint32_t fau_base_word_ = 64u;
    uint32_t fau_word_mask_ = 63u;
    uint32_t cur_pc_bytes_ = 0u;
    uint32_t shader_base_va_word_ = 0u;

    SpvId var_id_[64];
    SpvId preload_val_[64];
    SpvId local_val_[64];
    std::unordered_map<uint32_t, SpvId> local_fau_;
    uint64_t dirty_mask_ = 0ULL;
    uint32_t cur_bb_ = 0u;

    uint32_t num_func_vars_ = 0u;
    uint32_t num_ssa_forwards_ = 0u;
    uint32_t num_loads_ = 0u;
    uint32_t num_stores_ = 0u;
};

}  // namespace v2s

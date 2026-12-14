#pragma once

#include "vh_decode_gen.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace v2s {

inline constexpr size_t kVhMaxShaderBytes = 1024u * 1024u;
inline constexpr size_t kVhMaxShaderWords = kVhMaxShaderBytes / sizeof(uint64_t);
inline constexpr uint32_t kVhMaxBasicBlocks = 16384u;
inline constexpr uint32_t kVhMaxCfNesting = 256u;

/**
 * Valhall instruction flow-control field (bits [62:59]).
 */
enum class VhFlowCtrl : uint8_t {
    None = 0u,
    Wait0 = 1u,
    Wait1 = 2u,
    Wait2 = 3u,
    Wait3 = 4u,
    Wait4 = 5u,
    Wait5 = 6u,
    Wait6 = 7u,
    Reconverge = 8u,
    Wait0126 = 9u,
    Wait0127 = 10u,
    WaitAll = 12u,
    End = 15u,
};

enum class VhCfgStatus : uint8_t {
    Ok = 0u,
    ErrIllegalEncoding = 1u,
    ErrUnsupportedOp = 2u,
    ErrLimitExceeded = 3u,
    ErrInternal = 4u,
};

struct VhCfgDiag {
    uint32_t fault_pc = 0u;
    uint16_t fault_opcode = VH_OP_INVALID;
    std::string message;
};

enum class VhTermKind : uint8_t {
    Fallthrough = 0u,
    UncondBranch = 1u,
    CondBranch = 2u,
    End = 3u,
};

/**
 * Decoded condition parameters for a Valhall conditional BRANCH instruction.
 * Mirrors src/nterp/src/nterp_vulkend_adapter.cpp:exec_branch_insn() exactly.
 */
struct VhBranchCond {
    uint8_t src_enc = 0u;
    uint8_t fau_page = 0u;
    uint8_t combine_mode = 0u;  // raw[39:37]: 0=full32, 1=h0, 2=h1, 3=v2_and, 4=v2_lsb
    bool branch_if_zero = true; // raw[36]: 1=BRANCHZ (==0), 0=BRANCHNZ (!=0)
};

struct VhBasicBlock {
    uint32_t id = 0u;
    uint32_t start_pc = 0u;  // Inclusive Valhall instruction index (byte offset = start_pc * 8)
    uint32_t end_pc = 0u;    // Exclusive Valhall instruction index
    VhTermKind term_kind = VhTermKind::End;
    VhBranchCond cond{};
    uint32_t succ[2] = {0u, 0u};  // For CondBranch: succ[0]=taken, succ[1]=fallthrough
    uint8_t num_succs = 0u;
    bool term_is_branch_insn = false;
    bool term_has_flow_end = false;
    bool is_synthetic = false;
    std::vector<uint32_t> preds;
};

struct VhCfg {
    uint8_t gpu_arch = 11u;
    uint32_t word_count = 0u;
    bool has_discard = false;
    std::vector<VhInsn> insns;
    std::vector<uint8_t> reachable_pc;
    std::vector<int32_t> pc_to_block;
    std::vector<VhBasicBlock> blocks;
};

/**
 * Decodes a 27-bit signed PC-relative Valhall BRANCH displacement (in
 * 8-byte instruction units) relative to the branch instruction's PC.
 *
 * For VH_OP_BRANCH (op_flags bit 2 set), Valhall hardware computes target
 * relative to PC + 8, so rel_insns = sign_extend_27(imm32) + 1.
 */
int32_t vh_branch_rel_insns(const VhInsn &insn) noexcept;

/**
 * Applies Valhall's branch combine mode (bits [39:37]) to a constant 32-bit
 * condition value for compile-time constant folding of unconditional branches
 * (such as BRANCHZ 0, target).
 */
uint32_t vh_apply_branch_combine_const(uint32_t val, uint8_t combine_mode) noexcept;

/**
 * Pass 1: Decodes reachable Valhall instructions from PC 0, validates
 * encodings and PC-relative branch target bounds, extracts flow-control bits
 * ([62:59]), discovers basic-block leaders, and constructs the directed CFG.
 */
VhCfgStatus vh_build_cfg(const uint64_t *words,
                         size_t word_count,
                         uint8_t gpu_arch,
                         VhCfg &out_cfg,
                         VhCfgDiag *out_diag = nullptr);

}  // namespace v2s

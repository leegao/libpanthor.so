#include "nterp/nterp_vulkend_adapter.h"
#include "nterp/nterp_alu.h"
#include "nterp/nterp_control_flow.h"
#include "nterp/nterp_mem.h"
#include "nterp/nterp_scoreboard.h"
#include "nterp/nterp_softfloat.h"
#include "nterp/nterp_warp.h"
#include "nterp_eval_gen.h"
#include "nterp_tex_fmt.h"
#include "vulkend/vulkend_format_tile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace nterp {

namespace {

class ScopedSpdFtzMode {
public:
    explicit ScopedSpdFtzMode(uint8_t ftz_mode) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        if (ftz_mode != 0u) {
            prev_csr_ = _mm_getcsr();
            active_ = true;
            /* MXCSR bit 15 = FTZ (Flush-To-Zero), bit 6 = DAZ (Denormals-Are-Zero). */
            constexpr unsigned int kFtzDazMask = (1u << 15) | (1u << 6);
            _mm_setcsr(prev_csr_ | kFtzDazMask);
        }
#else
        (void)ftz_mode;
#endif
    }
    ~ScopedSpdFtzMode() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        if (active_) _mm_setcsr(prev_csr_);
#endif
    }
    ScopedSpdFtzMode(const ScopedSpdFtzMode &) = delete;
    ScopedSpdFtzMode &operator=(const ScopedSpdFtzMode &) = delete;
private:
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int prev_csr_ = 0u;
    bool active_ = false;
#endif
};

static uint64_t read_u64_le(const uint8_t *p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static float bits_to_f32(uint32_t bits) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
}

static uint32_t f32_to_bits(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4u);
    return bits;
}

static float f16_to_f32(uint16_t h) noexcept {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            float v = static_cast<float>(mant) / 1024.0f * (1.0f / 16384.0f);
            bits = f32_to_bits(sign ? -v : v);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return bits_to_f32(bits);
}

static uint16_t f32_to_f16(float f) noexcept {
    uint32_t bits = f32_to_bits(f);
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -14) {
        if (exp < -24) return sign;
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    return static_cast<uint16_t>(sign | ((exp + 15) << 10) | ((mant + 0x1000u) >> 13));
}

static inline uint32_t read_src32_fast(const NterpWarpState &warp, uint8_t lane,
                                       uint8_t src_enc, uint8_t fau_page) noexcept {
    if (src_enc < 0x80u) return warp.gpr[lane][src_enc & 0x3Fu];
    if (src_enc < 0xC0u) return warp.fau_uniforms[((static_cast<uint32_t>(fau_page) & 3u) << 6) | (src_enc & 0x3Fu)];
    return nterp_read_src32(warp, lane, src_enc, fau_page);
}

static inline void write_gpr32_fast(NterpWarpState &warp, uint8_t lane, uint8_t dst_reg,
                                    uint32_t val, uint8_t dest_kind, uint8_t dest_width) noexcept {
    if (dest_kind == NTERP_DEST_FULL32 && dest_width == 3u) {
        warp.gpr[lane][dst_reg] = val;
        return;
    }
    nterp_stage_c_write32(warp, lane, dst_reg, val,
                          static_cast<NterpDestKind>(dest_kind), dest_width);
}

static uint64_t resolve_scoreboard_seed(uint64_t override_seed) noexcept {
    if (override_seed != 0u) return override_seed;
    const char *env = std::getenv("NTERP_FUZZ_SCOREBOARD_SEED");
    if (!env || !env[0]) return 0u;
    return std::strtoull(env, nullptr, 0);
}

// Buffers asynchronous staging register writes so they either commit immediately
// (when scoreboard fuzzing is disabled) or enqueue onto NterpScoreboard for
// deterministic seeded retirement at Valhall flow_control_m wait points.
struct StagedWriteBatch {
    uint32_t count = 0;
    uint8_t lanes[128];
    uint8_t regs[128];
    uint32_t vals[128];
    uint64_t write_regs_mask = 0;

    void push(uint8_t lane, uint8_t reg, uint32_t val) noexcept {
        if (reg < 64u && count < 128u) {
            lanes[count] = lane;
            regs[count] = reg;
            vals[count] = val;
            write_regs_mask |= (1ULL << reg);
            ++count;
        }
    }

    void commit_or_defer(NterpWarpState &warp, NterpScoreboard &sb,
                         const NterpInsn &insn) const noexcept {
        if (count == 0u) return;
        if (sb.reorder_seed == 0u) {
            for (uint32_t i = 0; i < count; ++i) {
                warp.gpr[lanes[i]][regs[i]] = vals[i];
            }
            return;
        }
        const uint8_t slot = insn.slot & 7u;
        if (sb.counts[slot] >= kNterpMaxOpsPerSlot) {
            sb.wait(warp, static_cast<uint8_t>(1u << slot));
        }
        StagedWriteBatch copy = *this;
        NterpScoreboardOp op{};
        op.write_regs_mask = copy.write_regs_mask;
        op.producer_pc = warp.pc;
        op.on_retire = [&warp, copy]() noexcept {
            for (uint32_t i = 0; i < copy.count; ++i) {
                warp.gpr[copy.lanes[i]][copy.regs[i]] = copy.vals[i];
            }
        };
        sb.issue(warp, slot, std::move(op));
    }
};

static inline void retire_flow_wait(NterpWarpState &warp, NterpScoreboard &sb,
                                    const NterpInsn &insn) noexcept {
    if (sb.reorder_seed == 0u) return;
    uint8_t wm = nterp_flow_to_wait_mask(insn.flow);
    if (wm != 0u) {
        sb.wait(warp, wm);
    }
}

static uint32_t clper_inactive_val(uint8_t inactive_mode) noexcept {
    // Matches clper_inactive_result_m in specs/valhall_v9_v14/isa-v9-v14.xml.
    switch (inactive_mode & 0xFu) {
        case 0:  return 0x00000000u; // zero
        case 1:  return 0xFFFFFFFFu; // umax
        case 2:  return 0x00000001u; // i1
        case 3:  return 0x00010001u; // v2i1
        case 4:  return 0x80000000u; // smin
        case 5:  return 0x7FFFFFFFu; // smax
        case 6:  return 0x80008000u; // v2smin
        case 7:  return 0x7FFF7FFFu; // v2smax
        case 8:  return 0x80808080u; // v4smin
        case 9:  return 0x7F7F7F7Fu; // v4smax
        case 10: return 0x3F800000u; // f1
        case 11: return 0x3C003C00u; // v2f1
        case 12: return 0xFF800000u; // infn
        case 13: return 0x7F800000u; // inf
        case 14: return 0xFC00FC00u; // v2infn
        case 15: return 0x7C007C00u; // v2inf
        default: return 0x00000000u;
    }
}

static NterpCfStatus exec_branch_insn(NterpWarpState &warp,
                                      NterpReconvStack &reconv,
                                      const NterpInsn &insn,
                                      const NterpEvalRule &rule,
                                      NterpFault *out_fault) noexcept {
    const uint8_t nlanes = warp.num_lanes;
    const uint32_t active = warp.active_mask;
    const uint32_t am = (nlanes >= 32u) ? active : (active & ((1u << nlanes) - 1u));
    int32_t raw_off = static_cast<int32_t>(insn.imm32 & 0x07FFFFFFu);
    if (raw_off & 0x04000000) raw_off |= ~0x07FFFFFF;
    bool is_z = (rule.op_flags & 1u) ? true :
                ((rule.op_flags & 2u) ? false : (((insn.raw >> 36) & 1u) != 0));
    int32_t rel_from_pc = (rule.op_flags & 4u) ? (raw_off + 1) : raw_off;

    const auto apply_br_combine = [&](uint32_t cv) noexcept -> uint32_t {
        if ((rule.op_flags & 4u) == 0u) return cv;
        const uint8_t comb = static_cast<uint8_t>((insn.raw >> 37) & 7u);
        switch (comb) {
            case 1u: return cv & 0xFFFFu;
            case 2u: return cv >> 16;
            case 3u: return ((cv & 0xFFFFu) != 0u && (cv >> 16) != 0u) ? 1u : 0u;
            case 4u: return cv & 0x00010001u;
            default: return cv;
        }
    };

    if (am != 0u && (am & (am - 1u)) == 0u) {
        const uint8_t l = static_cast<uint8_t>(__builtin_ctz(am));
        uint32_t cv = apply_br_combine(read_src32_fast(warp, l, insn.src[0], insn.fau_page));
        bool take = is_z ? (cv == 0u) : (cv != 0u);
        if (take) {
            int64_t disp = static_cast<int64_t>(rel_from_pc) * 8LL;
            if (disp < 0 && static_cast<uint64_t>(-disp) > warp.pc) {
                if (out_fault) *out_fault = NTERP_FAULT_INSTR_INVALID_PC;
                return NterpCfStatus::FAULT;
            }
            warp.pc = static_cast<uint64_t>(static_cast<int64_t>(warp.pc) + disp);
        } else {
            warp.pc += 8u;
        }
        return NterpCfStatus::CONTINUE;
    }

    uint32_t cond_vals[kNterpMaxLanes] = {};
    for (uint32_t bm = am; bm != 0u; bm &= (bm - 1u)) {
        const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
        cond_vals[l] = apply_br_combine(read_src32_fast(warp, l, insn.src[0], insn.fau_page));
    }
    NterpFault f = NTERP_FAULT_NONE;
    NterpCfStatus cf = nterp_exec_branch(warp, reconv,
                                         is_z ? NterpBranchMode::BRANCHZ : NterpBranchMode::BRANCHNZ,
                                         rel_from_pc,
                                         0ull,
                                         cond_vals, &f);
    if (cf == NterpCfStatus::FAULT && f != NTERP_FAULT_NONE) {
        if (out_fault) *out_fault = f;
        return NterpCfStatus::FAULT;
    }
    return NterpCfStatus::CONTINUE;
}

/**
 * Per-dispatch 8-entry direct-mapped software TLB caching validated host page
 * pointers and LPAE permission masks from vulkend_mem_check_page(). Preserves
 * exact LPAE fault delivery on unmapped or permission-denied accesses.
 */
struct FastMemTlb {
    struct Entry {
        uint64_t vpn = ~0ULL;
        uint8_t *host = nullptr;
        uint32_t perms = 0;
    };
    Entry entries[8];

    inline bool read(struct vulkend_mem *mem, uint32_t as_nr, uint64_t va,
                     void *dst, size_t len, vulkend_mem_status_t *out_st) noexcept {
        uint32_t off = static_cast<uint32_t>(va & 4095u);
        if (off + len <= 4096u) {
            uint64_t vpn = va >> 12;
            Entry &e = entries[vpn & 7u];
            if (e.vpn == vpn && e.host && (e.perms & VULKEND_ACCESS_READ)) {
                std::memcpy(dst, e.host + off, len);
                out_st->ok = true;
                return true;
            }
            vulkend_page_info_t info{};
            vulkend_mem_status_t st = vulkend_mem_check_page(mem, as_nr, va, VULKEND_ACCESS_READ, &info);
            if (!st.ok) {
                *out_st = st;
                return false;
            }
            e.vpn = vpn;
            e.host = static_cast<uint8_t *>(info.host_ptr);
            e.perms = info.perm_flags;
            std::memcpy(dst, e.host + off, len);
            out_st->ok = true;
            return true;
        }
        *out_st = vulkend_mem_read(mem, as_nr, va, dst, len, VULKEND_ACCESS_READ);
        return out_st->ok;
    }

    NterpVulkendAdapter *owner = nullptr;

    inline bool write(struct vulkend_mem *mem, uint32_t as_nr, uint64_t va,
                      const void *src, size_t len, vulkend_mem_status_t *out_st) noexcept {
        uint32_t off = static_cast<uint32_t>(va & 4095u);
        if (off + len <= 4096u) {
            uint64_t vpn = va >> 12;
            Entry &e = entries[vpn & 7u];
            if (e.vpn == vpn && e.host && (e.perms & VULKEND_ACCESS_WRITE)) {
                std::memcpy(e.host + off, src, len);
                if (owner) owner->record_dirty_range(va, len);
                out_st->ok = true;
                return true;
            }
            vulkend_page_info_t info{};
            vulkend_mem_status_t st = vulkend_mem_check_page(mem, as_nr, va, VULKEND_ACCESS_WRITE, &info);
            if (!st.ok) {
                *out_st = st;
                return false;
            }
            e.vpn = vpn;
            e.host = static_cast<uint8_t *>(info.host_ptr);
            e.perms = info.perm_flags;
            std::memcpy(e.host + off, src, len);
            if (owner) owner->record_dirty_range(va, len);
            out_st->ok = true;
            return true;
        }
        *out_st = vulkend_mem_write(mem, as_nr, va, src, len);
        if (out_st->ok && owner) owner->record_dirty_range(va, len);
        return out_st->ok;
    }
};

static NterpCfStatus exec_warp_insn(NterpWarpState &warp,
                                    NterpReconvStack &reconv,
                                    NterpScoreboard &sb,
                                    const NterpInsn &insn,
                                    const vulkend_dispatch_ctx_t *dispatch,
                                    SrtCache *srt_cache,
                                    uint64_t code_bytes,
                                    NterpFault *out_fault,
                                    uint64_t *out_fault_va,
                                    NterpGfxStageCtx *gfx_ctx = nullptr,
                                    FastMemTlb *tlb = nullptr) noexcept {
    const NterpEvalRule &rule = kNterpEvalRules[insn.opcode];
    const uint8_t nlanes = warp.num_lanes;
    const uint32_t active = warp.active_mask;
    const uint32_t non_helper = nterp_non_helper_mask(warp);

    switch (rule.dispatch) {
        case NTERP_EDISP_ALU32:
        case NTERP_EDISP_ALU64:
            nterp_eval_alu_warp(warp, insn);
            warp.pc += 8u;
            retire_flow_wait(warp, sb, insn);
            return NterpCfStatus::CONTINUE;

        case NTERP_EDISP_NOP:
        case NTERP_EDISP_RT_GEOM:
            warp.pc += 8u;
            retire_flow_wait(warp, sb, insn);
            return NterpCfStatus::CONTINUE;

        case NTERP_EDISP_SYNC:
            sb.wait(warp, 0xFFu);
            warp.pc += 8u;
            if (rule.op == NTERP_EOP_BARRIER) {
                return NterpCfStatus::BARRIER_WAIT;
            }
            return NterpCfStatus::CONTINUE;

        case NTERP_EDISP_CF: {
            if (rule.op == NTERP_EOP_BRANCH) {
                NterpCfStatus cf = exec_branch_insn(warp, reconv, insn, rule, out_fault);
                if (cf == NterpCfStatus::CONTINUE) retire_flow_wait(warp, sb, insn);
                return cf;
            }
            if (rule.op == NTERP_EOP_DISCARD) {
                uint8_t cmpf = static_cast<uint8_t>((insn.raw >> 32) & 7u);
                for (uint8_t l = 0; l < nlanes; ++l) {
                    if (((active >> l) & 1u) == 0) continue;
                    uint32_t a = nterp_read_src32(warp, l, insn.src[0], insn.fau_page);
                    uint32_t b = nterp_read_src32(warp, l, insn.src[1], insn.fau_page);
                    if ((insn.abs_mask & 1u) != 0) a &= 0x7FFFFFFFu;
                    if ((insn.neg_mask & 1u) != 0) a ^= 0x80000000u;
                    if ((insn.abs_mask & 2u) != 0) b &= 0x7FFFFFFFu;
                    if ((insn.neg_mask & 2u) != 0) b ^= 0x80000000u;
                    if (nterp_eval_fcmp32(a, b, cmpf)) {
                        warp.discard_mask |= (1u << l);
                        if (gfx_ctx && l < 4u) gfx_ctx->discard_mask |= static_cast<uint8_t>(1u << l);
                    }
                }
                warp.pc += 8u;
                retire_flow_wait(warp, sb, insn);
                return NterpCfStatus::CONTINUE;
            }
            if (rule.op == NTERP_EOP_JUMP) {
                if (gfx_ctx && gfx_ctx->in_blend_shader) {
                    warp.pc = code_bytes;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }
            }
            warp.pc += 8u;
            retire_flow_wait(warp, sb, insn);
            return NterpCfStatus::CONTINUE;
        }

        case NTERP_EDISP_TEX: {
            if (rule.op == NTERP_EOP_TEX_FETCH || rule.op == NTERP_EOP_TEX_SINGLE ||
                rule.op == NTERP_EOP_TEX_GATHER) {
                if (sb.reorder_seed == 0u) {
                    exec_tex_op(warp, insn, rule.op, dispatch, gfx_ctx);
                    return NterpCfStatus::CONTINUE;
                }
                uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                uint32_t saved_regs[kNterpMaxLanes][4] = {};
                for (uint8_t l = 0; l < nlanes; ++l) {
                    if (((active >> l) & 1u) == 0) continue;
                    for (uint32_t r = 0; r < 4u && sr_reg + r < 64u; ++r) {
                        saved_regs[l][r] = warp.gpr[l][sr_reg + r];
                    }
                }
                exec_tex_op(warp, insn, rule.op, dispatch, gfx_ctx);
                StagedWriteBatch batch{};
                for (uint8_t l = 0; l < nlanes; ++l) {
                    if (((active >> l) & 1u) == 0) continue;
                    for (uint32_t r = 0; r < 4u && sr_reg + r < 64u; ++r) {
                        uint32_t nv = warp.gpr[l][sr_reg + r];
                        warp.gpr[l][sr_reg + r] = saved_regs[l][r];
                        batch.push(l, static_cast<uint8_t>(sr_reg + r), nv);
                    }
                }
                batch.commit_or_defer(warp, sb, insn);
                retire_flow_wait(warp, sb, insn);
                return NterpCfStatus::CONTINUE;
            }
            warp.pc += 8u;
            retire_flow_wait(warp, sb, insn);
            return NterpCfStatus::CONTINUE;
        }

        case NTERP_EDISP_SUBGROUP: {
            if (rule.op == NTERP_EOP_WMASK) {
                uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                uint8_t sg_enc = static_cast<uint8_t>((insn.raw >> 36) & 0xFu);
                uint32_t sg_size = 2u << (sg_enc & 3u);
                if (sg_size > nlanes) sg_size = nlanes;
                const uint32_t am = (nlanes >= 32u) ? active : (active & ((1u << nlanes) - 1u));
                if (am != 0u && (am & (am - 1u)) == 0u) {
                    const uint8_t l = static_cast<uint8_t>(__builtin_ctz(am));
                    uint32_t pred = (insn.num_srcs >= 1u) ? read_src32_fast(warp, l, insn.src[0], insn.fau_page) : 1u;
                    uint32_t ballot = (pred != 0u) ? (1u << (l & (sg_size - 1u))) : 0u;
                    if (dst_reg < 64u) write_gpr32_fast(warp, l, dst_reg, ballot, insn.dest_kind, 3u);
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }
                uint32_t preds[kNterpMaxLanes] = {};
                for (uint32_t bm = am; bm != 0u; bm &= (bm - 1u)) {
                    const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
                    preds[l] = (insn.num_srcs >= 1u) ? read_src32_fast(warp, l, insn.src[0], insn.fau_page) : 1u;
                }
                for (uint32_t bm = am; bm != 0u; bm &= (bm - 1u)) {
                    const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
                    uint32_t sg_base = l & ~(sg_size - 1u);
                    uint32_t ballot = 0;
                    for (uint32_t k = 0; k < sg_size && (sg_base + k) < nlanes; ++k) {
                        uint32_t sl = sg_base + k;
                        if (((am >> sl) & 1u) != 0 && preds[sl] != 0u) {
                            ballot |= (1u << k);
                        }
                    }
                    if (dst_reg < 64u) write_gpr32_fast(warp, l, dst_reg, ballot, insn.dest_kind, 3u);
                }
                warp.pc += 8u;
                retire_flow_wait(warp, sb, insn);
                return NterpCfStatus::CONTINUE;
            }
            if (rule.op == NTERP_EOP_CLPER) {
                uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                uint8_t inactive_mode = static_cast<uint8_t>((insn.raw >> 22) & 0xFu);
                uint8_t lanes1 = static_cast<uint8_t>((insn.raw >> 26) & 0xFu);
                uint8_t lane_op = static_cast<uint8_t>((insn.raw >> 32) & 0xFu);
                uint8_t sg_enc = static_cast<uint8_t>((insn.raw >> 36) & 0xFu);
                uint32_t sg_size = 2u << (sg_enc & 3u);
                if (sg_size > nlanes) sg_size = nlanes;
                uint32_t inactive_v = clper_inactive_val(inactive_mode);

                uint32_t s0_all[kNterpMaxLanes] = {};
                uint32_t s1_all[kNterpMaxLanes] = {};
                const uint32_t am_clp = (nlanes >= 32u) ? active : (active & ((1u << nlanes) - 1u));
                for (uint32_t bm = am_clp; bm != 0u; bm &= (bm - 1u)) {
                    const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
                    s0_all[l] = read_src32_fast(warp, l, insn.src[0], insn.fau_page);
                    uint32_t raw_s1 = (insn.num_srcs >= 2u) ? read_src32_fast(warp, l, insn.src[1], insn.fau_page) : 0u;
                    uint32_t byte_idx = (lanes1 >= 4u && lanes1 <= 7u) ? (lanes1 - 4u) : (lanes1 & 3u);
                    s1_all[l] = (raw_s1 >> (byte_idx * 8u)) & 0xFFu;
                }
                for (uint8_t l = 0; l < nlanes; ++l) {
                    if (((active >> l) & 1u) == 0) continue;
                    uint32_t sg_base = l & ~(sg_size - 1u);
                    uint32_t sg_off = l - sg_base;
                    uint32_t arg = s1_all[l];
                    int32_t src_off = 0;
                    bool oob = false;
                    switch (lane_op) {
                        case 0:
                            src_off = static_cast<int32_t>(arg & (sg_size - 1u));
                            if (arg >= sg_size) oob = true;
                            break;
                        case 1:
                            src_off = static_cast<int32_t>(sg_off ^ (arg & (sg_size - 1u)));
                            break;
                        case 2:
                            src_off = static_cast<int32_t>(sg_off) + static_cast<int32_t>(arg);
                            if (src_off < 0 || static_cast<uint32_t>(src_off) >= sg_size) oob = true;
                            break;
                        case 3:
                            src_off = static_cast<int32_t>(sg_off) - static_cast<int32_t>(arg);
                            if (src_off < 0 || static_cast<uint32_t>(src_off) >= sg_size) oob = true;
                            break;
                        case 4:
                            src_off = static_cast<int32_t>((sg_off + arg) & (sg_size - 1u));
                            break;
                        default:
                            src_off = static_cast<int32_t>(arg & (sg_size - 1u));
                            break;
                    }
                    uint32_t src_lane = sg_base + static_cast<uint32_t>(src_off);
                    uint32_t out_v = (!oob && src_lane < nlanes && ((active >> src_lane) & 1u) != 0)
                                         ? s0_all[src_lane]
                                         : inactive_v;
                    if (dst_reg < 64u) {
                        nterp_stage_c_write32(warp, l, dst_reg, out_v,
                                              static_cast<NterpDestKind>(insn.dest_kind), 3u);
                    }
                }
                warp.pc += 8u;
                retire_flow_wait(warp, sb, insn);
                return NterpCfStatus::CONTINUE;
            }
            warp.pc += 8u;
            retire_flow_wait(warp, sb, insn);
            return NterpCfStatus::CONTINUE;
        }

        case NTERP_EDISP_GFX: {
            switch (rule.op) {
                case NTERP_EOP_ATEST: {
                    uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    for (uint8_t l = 0; l < nlanes; ++l) {
                        if (((active >> l) & 1u) == 0) continue;
                        uint32_t cov = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0xFFFFu;
                        float alpha = (insn.num_srcs >= 2u) ? bits_to_f32(nterp_read_src32(warp, l, insn.src[1], insn.fau_page)) : 1.0f;
                        if ((warp.discard_mask >> l) & 1u) {
                            cov = 0u;
                        } else if (gfx_ctx) {
                            cov &= gfx_ctx->sample_mask;
                            if (gfx_ctx->alpha_to_coverage && alpha <= 0.0f) {
                                cov = 0u;
                                warp.discard_mask |= (1u << l);
                                if (l < 4u) gfx_ctx->discard_mask |= static_cast<uint8_t>(1u << l);
                            }
                        }
                        if (dst_reg < 64u) warp.gpr[l][dst_reg] = cov;
                    }
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }
                case NTERP_EOP_BLEND: {
                    uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    uint32_t rt = static_cast<uint32_t>((insn.raw >> 8) & 0x7u);
                    uint32_t sr_cnt = static_cast<uint32_t>(((insn.raw >> 33) & 0x7u));
                    if (gfx_ctx && rt < 8u) {
                        if (!gfx_ctx->in_blend_shader && gfx_ctx->rt_blend_shader[rt] != nullptr) {
                            uint32_t bs_mask = 0u;
                            for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
                                if (((non_helper >> l) & 1u) == 0) continue;
                                uint32_t cov = (insn.src[2] != 0xFFu)
                                                   ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page)
                                                   : warp.gpr[l][60];
                                if ((cov & 0xFFFFu) != 0u) bs_mask |= (1u << l);
                            }
                            if (bs_mask != 0u) {
                                NterpWarpState bs_warp = warp;
                                bs_warp.pc = 0u;
                                bs_warp.active_mask = bs_mask;
                                bs_warp.discard_mask = 0u;
                                bs_warp.specials.shader_base_va = gfx_ctx->rt_blend_shader_va[rt];
                                if (sr_reg != 0u) {
                                    for (uint8_t l = 0; l < 4u; ++l) {
                                        for (uint32_t c = 0; c < 4u && sr_reg + c < 64u; ++c) {
                                            bs_warp.gpr[l][c] = warp.gpr[l][sr_reg + c];
                                        }
                                    }
                                }
                                const NterpDecodedShader &bs = *gfx_ctx->rt_blend_shader[rt];
                                const uint64_t bs_bytes = static_cast<uint64_t>(bs.insns.size()) * 8ULL;
                                NterpReconvStack bs_reconv{};
                                NterpScoreboard bs_sb{};
                                bs_sb.reset(sb.reorder_seed);
                                gfx_ctx->in_blend_shader = true;
                                for (uint32_t bs_step = 0; bs_step < 4096u; ++bs_step) {
                                    if (bs_warp.pc >= bs_bytes || bs_warp.active_mask == 0u) {
                                        if (bs_reconv.depth > 0) {
                                            nterp_check_reconverge(bs_warp, bs_reconv);
                                            if (bs_warp.pc < bs_bytes && bs_warp.active_mask != 0u) continue;
                                        }
                                        break;
                                    }
                                    const NterpInsn &bs_insn = bs.insns[bs_warp.pc / 8u];
                                    NterpFault bf = NTERP_FAULT_NONE;
                                    uint64_t bva = 0;
                                    NterpCfStatus bcf = exec_warp_insn(bs_warp, bs_reconv, bs_sb, bs_insn,
                                                                       dispatch, srt_cache, bs_bytes,
                                                                       &bf, &bva, gfx_ctx);
                                    if (bcf == NterpCfStatus::FAULT) break;
                                    if (bs_insn.flow == 15u) {
                                        if (bs_reconv.depth > 0) {
                                            bs_warp.active_mask = 0u;
                                            nterp_check_reconverge(bs_warp, bs_reconv);
                                            if (bs_warp.pc < bs_bytes && bs_warp.active_mask != 0u) continue;
                                        }
                                        break;
                                    }
                                    nterp_check_reconverge(bs_warp, bs_reconv);
                                }
                                bs_sb.wait(bs_warp, 0xFFu);
                                sb.retired_ops += bs_sb.retired_ops;
                                gfx_ctx->in_blend_shader = false;
                            }
                            warp.pc += 8u;
                            retire_flow_wait(warp, sb, insn);
                            return NterpCfStatus::CONTINUE;
                        }
                        for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
                            if (((non_helper >> l) & 1u) == 0) continue;
                            uint32_t cov = (insn.src[2] != 0xFFu)
                                               ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page)
                                               : warp.gpr[l][60];
                            if ((cov & 0xFFFFu) == 0u) continue;
                            if (gfx_ctx->rt_is_raw[rt]) {
                                for (uint32_t c = 0; c < 4u; ++c) {
                                    gfx_ctx->rt_raw[rt][l][c] = (sr_reg + c < 64u) ? warp.gpr[l][sr_reg + c] : 0u;
                                }
                                gfx_ctx->rt_written[rt] |= static_cast<uint8_t>(1u << l);
                            } else {
                                NterpVec4 src_c{};
                                if (sr_cnt == 2u) {
                                    uint32_t w0 = (sr_reg + 0u < 64u) ? warp.gpr[l][sr_reg + 0u] : 0u;
                                    uint32_t w1 = (sr_reg + 1u < 64u) ? warp.gpr[l][sr_reg + 1u] : 0u;
                                    src_c.x = f16_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
                                    src_c.y = f16_to_f32(static_cast<uint16_t>(w0 >> 16));
                                    src_c.z = f16_to_f32(static_cast<uint16_t>(w1 & 0xFFFFu));
                                    src_c.w = f16_to_f32(static_cast<uint16_t>(w1 >> 16));
                                } else {
                                    src_c.x = (sr_reg + 0u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 0u]) : 0.0f;
                                    src_c.y = (sr_reg + 1u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 1u]) : 0.0f;
                                    src_c.z = (sr_reg + 2u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 2u]) : 0.0f;
                                    src_c.w = (sr_reg + 3u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 3u]) : 1.0f;
                                }
                                if (gfx_ctx->in_blend_shader) {
                                    gfx_ctx->rt_color[rt][l] = src_c;
                                } else {
                                    gfx_ctx->rt_color[rt][l] = nterp_blend_pixel(src_c, gfx_ctx->rt_color[rt][l], gfx_ctx->rt_blend[rt]);
                                }
                                gfx_ctx->rt_written[rt] |= static_cast<uint8_t>(1u << l);
                            }
                        }
                    }
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }
                case NTERP_EOP_LD_TILE:
                case NTERP_EOP_ST_TILE: {
                    const bool is_st = (rule.op == NTERP_EOP_ST_TILE);
                    uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
                    uint32_t rt = 0u;
                    if (insn.num_srcs >= 3u && insn.src[2] != 0xFFu) {
                        uint32_t cvt = nterp_read_src32(warp, 0u, insn.src[2], insn.fau_page);
                        rt = (cvt >> 4) & 0x7u;
                    }
                    StagedWriteBatch batch{};
                    if (gfx_ctx && rt < 8u) {
                        for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
                            uint32_t mask = is_st ? non_helper : active;
                            if (((mask >> l) & 1u) == 0) continue;
                            if (is_st) {
                                NterpVec4 c{};
                                c.x = (sr_reg + 0u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 0u]) : 0.0f;
                                c.y = (sr_reg + 1u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 1u]) : 0.0f;
                                c.z = (sr_reg + 2u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 2u]) : 0.0f;
                                c.w = (sr_reg + 3u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 3u]) : 1.0f;
                                gfx_ctx->rt_color[rt][l] = c;
                                gfx_ctx->rt_written[rt] |= static_cast<uint8_t>(1u << l);
                            } else {
                                const NterpVec4 &c = gfx_ctx->rt_color[rt][l];
                                uint32_t sr_cnt = static_cast<uint32_t>((insn.raw >> 33) & 0x7u);
                                uint32_t regfmt = static_cast<uint32_t>((insn.raw >> 24) & 0x7u);
                                if (sr_cnt == 2u || regfmt == 3u) {
                                    uint32_t w0 = static_cast<uint32_t>(f32_to_f16(c.x)) |
                                                  (static_cast<uint32_t>(f32_to_f16(c.y)) << 16);
                                    uint32_t w1 = static_cast<uint32_t>(f32_to_f16(c.z)) |
                                                  (static_cast<uint32_t>(f32_to_f16(c.w)) << 16);
                                    batch.push(l, static_cast<uint8_t>(sr_reg + 0u), w0);
                                    batch.push(l, static_cast<uint8_t>(sr_reg + 1u), w1);
                                } else {
                                    uint32_t out_w[4] = { f32_to_bits(c.x), f32_to_bits(c.y), f32_to_bits(c.z), f32_to_bits(c.w) };
                                    for (uint32_t k = 0; k < vecsize && sr_reg + k < 64u; ++k) {
                                        batch.push(l, static_cast<uint8_t>(sr_reg + k), out_w[k]);
                                    }
                                }
                            }
                        }
                    }
                    if (!is_st) batch.commit_or_defer(warp, sb, insn);
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }
                case NTERP_EOP_ZS_EMIT: {
                    if (gfx_ctx) {
                        bool emit_z = ((insn.raw >> 24) & 1u) != 0;
                        bool emit_s = ((insn.raw >> 25) & 1u) != 0;
                        for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
                            if (((non_helper >> l) & 1u) == 0) continue;
                            if (emit_z && insn.num_srcs >= 1u) {
                                gfx_ctx->frag_depth[l] = bits_to_f32(nterp_read_src32(warp, l, insn.src[0], insn.fau_page));
                            }
                            if (emit_s && insn.num_srcs >= 2u) {
                                gfx_ctx->frag_stencil[l] = static_cast<uint8_t>(nterp_read_src32(warp, l, insn.src[1], insn.fau_page) & 0xFFu);
                            }
                            gfx_ctx->frag_zs_emitted |= static_cast<uint8_t>(1u << l);
                        }
                    }
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }
                case NTERP_EOP_LD_VAR_SPECIAL: {
                    uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    uint32_t var_kind = static_cast<uint32_t>((insn.raw >> 12) & 0xFu);
                    uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
                    StagedWriteBatch batch{};
                    for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
                        if (((active >> l) & 1u) == 0) continue;
                        float vals[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                        if (gfx_ctx && gfx_ctx->quad) {
                            const NterpQuadContext &q = *gfx_ctx->quad;
                            if (var_kind == 0u || var_kind == 2u) {
                                vals[0] = static_cast<float>(q.quad_x + (l & 1u)) + 0.5f;
                                vals[1] = static_cast<float>(q.quad_y + ((l >> 1) & 1u)) + 0.5f;
                                vals[2] = q.depth[l];
                                float inv_w = (q.tri[0] && q.tri[1] && q.tri[2])
                                    ? (q.bary[l][0] * q.tri[0]->inv_w + q.bary[l][1] * q.tri[1]->inv_w + q.bary[l][2] * q.tri[2]->inv_w)
                                    : 1.0f;
                                vals[3] = inv_w;
                            } else if (var_kind == 1u) {
                                vals[0] = 0.5f; vals[1] = 0.5f;
                            } else if (var_kind == 3u) {
                                vals[0] = q.depth[l];
                            }
                        }
                        for (uint32_t c = 0; c < vecsize && sr_reg + c < 64u; ++c) {
                            batch.push(l, static_cast<uint8_t>(sr_reg + c), f32_to_bits(vals[c]));
                        }
                    }
                    batch.commit_or_defer(warp, sb, insn);
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }
                case NTERP_EOP_LD_VAR: {
                    uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    const bool is_buf = (rule.op_flags & 1u) != 0;
                    const uint32_t src_fmt = is_buf ? static_cast<uint32_t>((insn.raw >> 24) & 3u) : 2u;
                    const bool is_flat = ((rule.op_flags & 2u) != 0) || (is_buf && (src_fmt == 0u || src_fmt == 1u));
                    const bool is_f16 = (rule.op_flags & 8u) != 0;
                    const bool src_is_f16 = is_f16 || (is_buf && (src_fmt == 1u || src_fmt == 3u));
                    uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
                    uint32_t byte_off = 0u;
                    if ((rule.op_flags & 16u) != 0) {
                        byte_off = (dispatch->gpu_arch >= 11u)
                            ? static_cast<uint32_t>((insn.raw >> 8) & 0x7FFu)
                            : static_cast<uint32_t>((insn.raw >> 16) & 0xFFu);
                    } else if ((rule.op_flags & 4u) != 0) {
                        byte_off = static_cast<uint32_t>(((insn.raw >> 16) & 0xFu) * 16u);
                    } else if (insn.num_srcs >= 2u && insn.src[1] != 0xFFu) {
                        byte_off = nterp_read_src32(warp, 0u, insn.src[1], insn.fau_page);
                    }
                    const uint32_t elem_sz = src_is_f16 ? 2u : 4u;
                    StagedWriteBatch batch{};
                    for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
                        if (((active >> l) & 1u) == 0) continue;
                        uint32_t out_words[4] = {};
                        if (gfx_ctx && gfx_ctx->quad && (!gfx_ctx->vary_buf || gfx_ctx->vary_stride == 0u)) {
                            const uint32_t px = gfx_ctx->quad->quad_x + (l & 1u);
                            const uint32_t py = gfx_ctx->quad->quad_y + ((l >> 1) & 1u);
                            const float fc[4] = {
                                static_cast<float>(px) + 0.5f,
                                static_cast<float>(py) + 0.5f,
                                gfx_ctx->quad->depth[l],
                                1.0f
                            };
                            for (uint32_t c = 0; c < vecsize && c < 4u; ++c) {
                                out_words[c] = f32_to_bits(fc[c]);
                            }
                        } else if (gfx_ctx && gfx_ctx->vary_buf && gfx_ctx->quad && gfx_ctx->vary_stride > 0u) {
                            const NterpQuadContext &q = *gfx_ctx->quad;
                            auto read_v_f32 = [&](uint32_t vi, uint32_t comp) -> float {
                                size_t off = static_cast<size_t>(gfx_ctx->tri_vidx[vi]) * gfx_ctx->vary_stride +
                                             byte_off + comp * elem_sz;
                                if (off + elem_sz > gfx_ctx->vary_buf->size()) return 0.0f;
                                if (src_is_f16) {
                                    uint16_t h = 0;
                                    std::memcpy(&h, gfx_ctx->vary_buf->data() + off, 2u);
                                    return f16_to_f32(h);
                                }
                                uint32_t w = 0;
                                std::memcpy(&w, gfx_ctx->vary_buf->data() + off, 4u);
                                return bits_to_f32(w);
                            };
                            if (is_flat) {
                                for (uint32_t c = 0; c < vecsize && c < 4u; ++c) {
                                    size_t off = static_cast<size_t>(gfx_ctx->tri_vidx[0]) * gfx_ctx->vary_stride +
                                                 byte_off + c * elem_sz;
                                    if (off + elem_sz <= gfx_ctx->vary_buf->size()) {
                                        if (src_is_f16 && !is_f16) {
                                            uint16_t h = 0;
                                            std::memcpy(&h, gfx_ctx->vary_buf->data() + off, 2u);
                                            out_words[c] = f32_to_bits(f16_to_f32(h));
                                        } else if (src_is_f16) {
                                            uint16_t h = 0;
                                            std::memcpy(&h, gfx_ctx->vary_buf->data() + off, 2u);
                                            out_words[c] = h;
                                        } else {
                                            std::memcpy(&out_words[c], gfx_ctx->vary_buf->data() + off, 4u);
                                        }
                                    }
                                }
                            } else {
                                float w0 = q.tri[0] ? q.tri[0]->inv_w : 1.0f;
                                float w1 = q.tri[1] ? q.tri[1]->inv_w : 1.0f;
                                float w2 = q.tri[2] ? q.tri[2]->inv_w : 1.0f;
                                float b0 = q.bary[l][0] * w0;
                                float b1 = q.bary[l][1] * w1;
                                float b2 = q.bary[l][2] * w2;
                                float bsum = b0 + b1 + b2;
                                float inv_bsum = (std::fabs(bsum) > 1e-12f) ? (1.0f / bsum) : 0.0f;
                                for (uint32_t c = 0; c < vecsize && c < 4u; ++c) {
                                    float v = (b0 * read_v_f32(0u, c) + b1 * read_v_f32(1u, c) + b2 * read_v_f32(2u, c)) * inv_bsum;
                                    out_words[c] = f32_to_bits(v);
                                }
                            }
                        }
                        if (is_f16 && !is_flat) {
                            uint32_t nregs = (vecsize + 1u) / 2u;
                            for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                                uint16_t h0 = f32_to_f16(bits_to_f32(out_words[r * 2u]));
                                uint16_t h1 = (r * 2u + 1u < vecsize) ? f32_to_f16(bits_to_f32(out_words[r * 2u + 1u])) : 0u;
                                batch.push(l, static_cast<uint8_t>(sr_reg + r),
                                           static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16));
                            }
                        } else {
                            for (uint32_t c = 0; c < vecsize && sr_reg + c < 64u; ++c) {
                                batch.push(l, static_cast<uint8_t>(sr_reg + c), out_words[c]);
                            }
                        }
                    }
                    batch.commit_or_defer(warp, sb, insn);
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }
                default:
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
            }
        }

        case NTERP_EDISP_MEM:
        case NTERP_EDISP_ATOMIC: {
            switch (rule.op) {
                case NTERP_EOP_LEA_BUF:
                case NTERP_EOP_LEA_PKA: {
                    uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    const uint32_t am_lea = (nlanes >= 32u) ? active : (active & ((1u << nlanes) - 1u));
                    for (uint32_t bm = am_lea; bm != 0u; bm &= (bm - 1u)) {
                        const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
                        uint32_t byte_off = (insn.num_srcs >= 1u)
                                                ? read_src32_fast(warp, l, insn.src[0], insn.fau_page)
                                                : 0u;
                        uint32_t tbl = 0, idx = 0;
                        if (rule.op == NTERP_EOP_LEA_PKA && insn.num_srcs >= 2u) {
                            uint32_t pkt = nterp_read_src32(warp, l, insn.src[1], insn.fau_page);
                            tbl = (pkt >> 24) & 0x3Fu;
                            idx = pkt & 0xFFFFFFu;
                        } else {
                            tbl = static_cast<uint32_t>((insn.raw >> 8) & 0xFu);
                            if ((tbl & 12u) == 12u) tbl |= 60u;
                            idx = static_cast<uint32_t>((insn.raw >> 12) & 0xFFu);
                        }
                        uint64_t base_va = 0;
                        uint32_t stride = 1u;
                        if (gfx_ctx && tbl == 61u && idx == 0u) {
                            base_va = (gfx_ctx->stage == NterpGfxStageCtx::Stage::VARYING)
                                          ? kNterpGfxVaryBufVaBase
                                          : kNterpGfxPosBufVaBase;
                        } else if (gfx_ctx && (tbl == 60u || (tbl == 61u && idx == 1u))) {
                            base_va = kNterpGfxVaryBufVaBase;
                        } else if (tbl == 62u) {
                            base_va = warp.specials.workgroup_local_pointer;
                        } else if (tbl == 63u) {
                            base_va = warp.specials.thread_local_pointer +
                                      static_cast<uint64_t>(l) * warp.specials.tls_stride_bytes;
                        } else {
                            base_va = resolve_srt_buffer_va(dispatch, srt_cache, tbl, idx, &stride);
                        }
                        uint64_t ea = base_va + static_cast<uint64_t>(byte_off) * static_cast<uint64_t>(stride);
                        if (dst_reg + 1u < 64u) {
                            nterp_stage_c_write64(warp, l, dst_reg, ea);
                        }
                    }
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }

                case NTERP_EOP_LD_PKA: {
                    const size_t xfer_bytes = rule.mem_bytes ? rule.mem_bytes : 4u;
                    const bool sign_ext = ((insn.raw >> 39) & 1u) != 0;
                    uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    StagedWriteBatch batch{};
                    for (uint8_t l = 0; l < nlanes; ++l) {
                        if (((active >> l) & 1u) == 0) continue;
                        uint32_t byte_off = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0u;
                        uint32_t pkt = (insn.num_srcs >= 2u) ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page) : 0u;
                        uint32_t tbl = (pkt >> 24) & 0x3Fu;
                        uint32_t idx = pkt & 0xFFFFFFu;
                        uint32_t stride = 1u;
                        uint64_t base_va = resolve_srt_buffer_va(dispatch, srt_cache, tbl, idx, &stride);
                        uint64_t lane_va = base_va + static_cast<uint64_t>(byte_off) * static_cast<uint64_t>(stride);
                        uint8_t buf[16] = {};
                        vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                                   lane_va, buf, xfer_bytes, VULKEND_ACCESS_READ);
                        if (!st.ok) {
                            if (out_fault_va) *out_fault_va = lane_va;
                            if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                            ? NTERP_FAULT_MMU_PERMISSION
                                                            : NTERP_FAULT_MMU_TRANSLATION;
                            return NterpCfStatus::FAULT;
                        }
                        if (sr_reg < 64u) {
                            if (xfer_bytes <= 4u) {
                                uint32_t v = 0;
                                std::memcpy(&v, buf, xfer_bytes);
                                if (sign_ext && xfer_bytes == 1u) v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(v & 0xFFu)));
                                else if (sign_ext && xfer_bytes == 2u) v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu)));
                                if (sb.reorder_seed == 0u) {
                                    nterp_stage_c_write32(warp, l, sr_reg, v,
                                                          static_cast<NterpDestKind>(insn.dest_kind), insn.dest_width);
                                } else {
                                    batch.push(l, sr_reg, v);
                                }
                            } else {
                                uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                                for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                                    uint32_t w = 0;
                                    std::memcpy(&w, buf + r * 4u, 4u);
                                    batch.push(l, static_cast<uint8_t>(sr_reg + r), w);
                                }
                            }
                        }
                    }
                    batch.commit_or_defer(warp, sb, insn);
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }

                case NTERP_EOP_LEA_ATTR:
                case NTERP_EOP_LD_ATTR: {
                    const bool is_lea = (rule.op == NTERP_EOP_LEA_ATTR);
                    const bool is_imm = (rule.op_flags & 1u) != 0;
                    uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
                    StagedWriteBatch batch{};
                    for (uint8_t l = 0; l < nlanes; ++l) {
                        if (((active >> l) & 1u) == 0) continue;
                        uint32_t vert_idx = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0u;
                        uint32_t inst_idx = (insn.num_srcs >= 2u) ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page) : 0u;
                        uint32_t tbl = 0, idx = 0;
                        if (is_imm) {
                            tbl = static_cast<uint32_t>((insn.raw >> 16) & 0xFu);
                            if ((tbl & 12u) == 12u) tbl |= 60u;
                            idx = static_cast<uint32_t>((insn.raw >> 20) & 0xFu);
                        } else {
                            uint32_t pkt = (insn.src[2] != 0xFFu) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
                            tbl = (pkt >> 24) & 0x3Fu;
                            idx = pkt & 0xFFFFFFu;
                        }
                        uint64_t elem_va = 0;
                        uint32_t cvt_desc = 0;
                        uint32_t bpp = 4u;
                        bool is_synth = false;
                        uint32_t synth_val = 0u;
                        if (!resolve_attr_addr(dispatch, srt_cache, tbl, idx, vert_idx, inst_idx,
                                               &elem_va, &cvt_desc, &bpp, &is_synth, &synth_val)) {
                            if (out_fault_va) *out_fault_va = dispatch->srt_va;
                            if (out_fault) *out_fault = NTERP_FAULT_MMU_TRANSLATION;
                            return NterpCfStatus::FAULT;
                        }
                        if (is_lea) {
                            if (sr_reg + 2u < 64u) {
                                warp.gpr[l][sr_reg + 0u] = static_cast<uint32_t>(elem_va & 0xFFFFFFFFULL);
                                warp.gpr[l][sr_reg + 1u] = static_cast<uint32_t>(elem_va >> 32);
                                warp.gpr[l][sr_reg + 2u] = cvt_desc;
                            }
                        } else if (is_synth) {
                            for (uint32_t c = 0; c < vecsize && sr_reg + c < 64u; ++c) {
                                batch.push(l, static_cast<uint8_t>(sr_reg + c), (c == 0u) ? synth_val : 0u);
                            }
                        } else {
                            uint8_t in_buf[16] = {};
                            if (bpp > 16u) bpp = 16u;
                            vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                                       elem_va, in_buf, bpp, VULKEND_ACCESS_READ);
                            if (!st.ok) {
                                if (out_fault_va) *out_fault_va = elem_va;
                                if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                                ? NTERP_FAULT_MMU_PERMISSION
                                                                : NTERP_FAULT_MMU_TRANSLATION;
                                return NterpCfStatus::FAULT;
                            }
                            uint32_t rgba[4] = {};
                            unpack_mali_pixel(cvt_desc & 0x3FFFFFu, in_buf, bpp, rgba, nullptr);
                            for (uint32_t c = 0; c < vecsize && sr_reg + c < 64u; ++c) {
                                batch.push(l, static_cast<uint8_t>(sr_reg + c), rgba[c]);
                            }
                        }
                    }
                    if (!is_lea) batch.commit_or_defer(warp, sb, insn);
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }

                case NTERP_EOP_LD_TEX: {
                    const bool is_imm = (rule.op_flags & 1u) != 0;
                    if (sb.reorder_seed == 0u) {
                        if (!exec_ld_tex_op(warp, insn, is_imm, dispatch, out_fault, out_fault_va)) {
                            return NterpCfStatus::FAULT;
                        }
                    } else {
                        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                        uint32_t saved_regs[kNterpMaxLanes][4] = {};
                        for (uint8_t l = 0; l < nlanes; ++l) {
                            if (((active >> l) & 1u) == 0) continue;
                            for (uint32_t r = 0; r < 4u && sr_reg + r < 64u; ++r) {
                                saved_regs[l][r] = warp.gpr[l][sr_reg + r];
                            }
                        }
                        if (!exec_ld_tex_op(warp, insn, is_imm, dispatch, out_fault, out_fault_va)) {
                            return NterpCfStatus::FAULT;
                        }
                        StagedWriteBatch batch{};
                        for (uint8_t l = 0; l < nlanes; ++l) {
                            if (((active >> l) & 1u) == 0) continue;
                            for (uint32_t r = 0; r < 4u && sr_reg + r < 64u; ++r) {
                                uint32_t nv = warp.gpr[l][sr_reg + r];
                                warp.gpr[l][sr_reg + r] = saved_regs[l][r];
                                batch.push(l, static_cast<uint8_t>(sr_reg + r), nv);
                            }
                        }
                        batch.commit_or_defer(warp, sb, insn);
                    }
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }

                case NTERP_EOP_LEA_TEX: {
                    uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    const bool is_imm = (rule.op_flags & 1u) != 0;
                    for (uint8_t l = 0; l < nlanes; ++l) {
                        if (((active >> l) & 1u) == 0) continue;
                        uint32_t xy = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0u;
                        uint32_t zw = (insn.num_srcs >= 2u) ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page) : 0u;
                        uint32_t x = xy & 0xFFFFu;
                        uint32_t y = (xy >> 16) & 0xFFFFu;
                        uint32_t tbl = 0, idx = 0;
                        if (is_imm) {
                            tbl = static_cast<uint32_t>((insn.raw >> 16) & 0xFu);
                            if ((tbl & 12u) == 12u) tbl |= 60u;
                            idx = static_cast<uint32_t>((insn.raw >> 20) & 0xFu);
                        } else {
                            uint32_t pkt = (insn.src[2] != 0xFFu) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
                            tbl = (pkt >> 24) & 0x3Fu;
                            idx = pkt & 0xFFFFFFu;
                        }
                        uint64_t texel_va = 0;
                        uint32_t cvt_desc = 0;
                        if (!resolve_lea_tex_addr(dispatch, tbl, idx, x, y, zw, &texel_va, &cvt_desc)) {
                            if (out_fault_va) *out_fault_va = dispatch->srt_va;
                            if (out_fault) *out_fault = NTERP_FAULT_MMU_TRANSLATION;
                            return NterpCfStatus::FAULT;
                        }
                        if (sr_reg + 2u < 64u) {
                            warp.gpr[l][sr_reg + 0u] = static_cast<uint32_t>(texel_va & 0xFFFFFFFFULL);
                            warp.gpr[l][sr_reg + 1u] = static_cast<uint32_t>(texel_va >> 32);
                            warp.gpr[l][sr_reg + 2u] = cvt_desc;
                        }
                    }
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }

                case NTERP_EOP_ST_CVT:
                case NTERP_EOP_LD_CVT: {
                    const bool is_st = (rule.op == NTERP_EOP_ST_CVT);
                    uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    uint32_t byte_off = static_cast<uint32_t>((insn.raw >> 8) & 0xFFu);
                    uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
                    uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
                    StagedWriteBatch batch{};
                    for (uint8_t l = 0; l < nlanes; ++l) {
                        uint32_t mask = is_st ? non_helper : active;
                        if (((mask >> l) & 1u) == 0) continue;
                        uint64_t base_va = nterp_read_src64(warp, l, insn.src[0], insn.fau_page);
                        uint32_t cvt = (insn.src[2] != 0xFFu) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
                        if (base_va == 0) {
                            if (!is_st && sr_reg < 64u) {
                                for (uint32_t c = 0; c < vecsize && sr_reg + c < 64u; ++c) {
                                    batch.push(l, static_cast<uint8_t>(sr_reg + c), 0u);
                                }
                            }
                            continue;
                        }
                        uint64_t lane_va = base_va + byte_off;
                        uint32_t fmt22 = cvt & 0x3FFFFFu;
                        uint32_t bpp = (cvt >> 24) & 0xFFu;
                        uint32_t mali_fmt = (cvt >> 12) & 0xFFu;
                        bool raw_bit = ((cvt >> 22) & 1u) != 0;
                        bool is_raw = raw_bit || (mali_fmt <= 4u) || (mali_fmt == 8u) || (mali_fmt == 9u) || (mali_fmt == 10u);
                        if (bpp == 0 || bpp > 16u) {
                            bpp = mali_pixel_fmt_bpp(fmt22, vecsize * ((reg_fmt & 1u) ? 2u : 4u));
                        }
                        if (is_st) {
                            uint8_t out_buf[16] = {};
                            if (is_raw) {
                                uint32_t nregs = (bpp + 3u) / 4u;
                                for (uint32_t r = 0; r < nregs && r < 4u && sr_reg + r < 64u; ++r) {
                                    std::memcpy(out_buf + r * 4u, &warp.gpr[l][sr_reg + r], 4u);
                                }
                            } else {
                                uint32_t rgba[4] = {0u, 0u, 0u, 0x3F800000u};
                                if (reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u) {
                                    for (uint32_t c = 0; c < vecsize && c < 4u; ++c) {
                                        uint32_t r = c / 2u;
                                        uint32_t w = (sr_reg + r < 64u) ? warp.gpr[l][sr_reg + r] : 0u;
                                        uint16_t h = static_cast<uint16_t>((c & 1u) ? (w >> 16) : (w & 0xFFFFu));
                                        if (reg_fmt == 3u) rgba[c] = f32_to_bits(f16_to_f32(h));
                                        else if (reg_fmt == 5u) rgba[c] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h)));
                                        else rgba[c] = static_cast<uint32_t>(h);
                                    }
                                } else {
                                    for (uint32_t c = 0; c < vecsize && c < 4u && sr_reg + c < 64u; ++c) {
                                        rgba[c] = warp.gpr[l][sr_reg + c];
                                    }
                                }
                                pack_mali_pixel(fmt22, reg_fmt, rgba, bpp, out_buf);
                            }
                            vulkend_mem_status_t st = vulkend_mem_write(dispatch->mem, dispatch->as_nr, lane_va, out_buf, bpp);
                            if (st.ok && tlb && tlb->owner) tlb->owner->record_dirty_range(lane_va, bpp);
                            if (!st.ok) {
                                if (out_fault_va) *out_fault_va = lane_va;
                                if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                                ? NTERP_FAULT_MMU_PERMISSION
                                                                : NTERP_FAULT_MMU_TRANSLATION;
                                return NterpCfStatus::FAULT;
                            }
                        } else {
                            uint8_t in_buf[16] = {};
                            vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr, lane_va, in_buf, bpp, VULKEND_ACCESS_READ);
                            if (!st.ok) {
                                if (out_fault_va) *out_fault_va = lane_va;
                                if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                                ? NTERP_FAULT_MMU_PERMISSION
                                                                : NTERP_FAULT_MMU_TRANSLATION;
                                return NterpCfStatus::FAULT;
                            }
                            if (is_raw) {
                                uint32_t nregs = (bpp + 3u) / 4u;
                                for (uint32_t r = 0; r < nregs && r < 4u && sr_reg + r < 64u; ++r) {
                                    uint32_t w = 0;
                                    size_t chunk = std::min<size_t>(4u, bpp - r * 4u);
                                    std::memcpy(&w, in_buf + r * 4u, chunk);
                                    batch.push(l, static_cast<uint8_t>(sr_reg + r), w);
                                }
                            } else {
                                uint32_t rgba[4] = {};
                                unpack_mali_pixel(fmt22, in_buf, bpp, rgba, nullptr);
                                if (reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u) {
                                    uint32_t nregs = (vecsize + 1u) / 2u;
                                    for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                                        uint16_t lo = (reg_fmt == 3u) ? f32_to_f16(bits_to_f32(rgba[r * 2u]))
                                                                      : static_cast<uint16_t>(rgba[r * 2u] & 0xFFFFu);
                                        uint16_t hi = (r * 2u + 1u < vecsize)
                                                          ? ((reg_fmt == 3u) ? f32_to_f16(bits_to_f32(rgba[r * 2u + 1u]))
                                                                             : static_cast<uint16_t>(rgba[r * 2u + 1u] & 0xFFFFu))
                                                          : 0u;
                                        batch.push(l, static_cast<uint8_t>(sr_reg + r),
                                                   static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
                                    }
                                } else {
                                    for (uint32_t c = 0; c < vecsize && c < 4u && sr_reg + c < 64u; ++c) {
                                        batch.push(l, static_cast<uint8_t>(sr_reg + c), rgba[c]);
                                    }
                                }
                            }
                        }
                    }
                    if (!is_st) batch.commit_or_defer(warp, sb, insn);
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }

                case NTERP_EOP_MEM_NOOP:
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;

                default: {
                    const bool is_store = (rule.op == NTERP_EOP_STORE);
                    const bool is_atom = (rule.dispatch == NTERP_EDISP_ATOMIC);
                    const size_t xfer_bytes = rule.mem_bytes ? rule.mem_bytes : 4u;
                    const bool sign_ext = ((insn.raw >> 39) & 1u) != 0;
                    int32_t byte_off = is_atom
                        ? static_cast<int32_t>(static_cast<uint8_t>((insn.raw >> 8) & 0xFFu))
                        : static_cast<int32_t>(static_cast<int16_t>(insn.imm32 & 0xFFFFu));
                    uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                    StagedWriteBatch batch{};

                    for (uint8_t l = 0; l < nlanes; ++l) {
                        uint32_t mask = (is_store || is_atom) ? non_helper : active;
                        if (((mask >> l) & 1u) == 0) continue;

                        uint64_t base_va = 0;
                        bool synthetic_stride = false;
                        if (insn.num_srcs > 0 && insn.src[0] != 0xFFu) {
                            base_va = nterp_read_src64(warp, l, insn.src[0], insn.fau_page);
                            if (dispatch->ssbo_count > 0 && base_va == dispatch->ssbo_vas[0] &&
                                (insn.src[0] & 0x3Fu) == 0u && code_bytes <= 24u) {
                                synthetic_stride = true;
                            }
                        } else if (dispatch->ssbo_count > 0) {
                            base_va = dispatch->ssbo_vas[0];
                            synthetic_stride = true;
                        }
                        uint64_t lane_va = static_cast<uint64_t>(
                            static_cast<int64_t>(base_va) +
                            (synthetic_stride ? static_cast<int64_t>(warp.gpr[l][60]) * static_cast<int64_t>(xfer_bytes) : 0LL) +
                            static_cast<int64_t>(byte_off));

                        // ARM Valhall bit-63 null/discard sentinel (0x8000000000000000 + small offset):
                        // DDK binds this VA for unused XFB counter/output slots; loads return 0 and
                        // stores/atomics are dropped silently without faulting.
                        const bool is_null_discard =
                            ((lane_va & 0xFFFFFFFFFFFF0000ULL) == 0x8000000000000000ULL);
                        if (is_null_discard) {
                            if (is_atom) {
                                const bool do_return = (rule.op_flags & 1u) != 0 ||
                                                       rule.op == NTERP_EOP_ACMPXCHG ||
                                                       rule.op == NTERP_EOP_AXCHG;
                                const uint8_t ret_reg = (rule.op == NTERP_EOP_ATOM1)
                                                            ? static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu)
                                                            : static_cast<uint8_t>((insn.raw >> 16) & 0x3Fu);
                                const size_t aw = (xfer_bytes >= 8u) ? 8u : 4u;
                                if (do_return && ret_reg < 64u) {
                                    if (aw == 8u && ret_reg + 1u < 64u) nterp_stage_c_write64(warp, l, ret_reg, 0ULL);
                                    else warp.gpr[l][ret_reg] = 0u;
                                }
                            } else if (!is_store && sr_reg < 64u) {
                                if (xfer_bytes <= 4u) {
                                    if (sb.reorder_seed == 0u) {
                                        nterp_stage_c_write32(warp, l, sr_reg, 0u,
                                                              static_cast<NterpDestKind>(insn.dest_kind),
                                                              insn.dest_width);
                                    } else {
                                        batch.push(l, sr_reg, 0u);
                                    }
                                } else {
                                    uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                                    for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                                        batch.push(l, static_cast<uint8_t>(sr_reg + r), 0u);
                                    }
                                }
                            }
                            continue;
                        }

                        if (is_atom) {
                            uint64_t old_val = 0;
                            size_t aw = (xfer_bytes >= 8u) ? 8u : 4u;
                            vulkend_mem_status_t st{};
                            if (tlb) {
                                tlb->read(dispatch->mem, dispatch->as_nr, lane_va, &old_val, aw, &st);
                            } else {
                                st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                      lane_va, &old_val, aw, VULKEND_ACCESS_READ);
                            }
                            if (!st.ok) {
                                if (out_fault_va) *out_fault_va = lane_va;
                                if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                                ? NTERP_FAULT_MMU_PERMISSION
                                                                : NTERP_FAULT_MMU_TRANSLATION;
                                return NterpCfStatus::FAULT;
                            }
                            uint8_t sr_in = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                            uint8_t sr_out = static_cast<uint8_t>((insn.raw >> 16) & 0x3Fu);
                            uint64_t arg = (aw == 8u && sr_in + 1u < 64u)
                                               ? (static_cast<uint64_t>(warp.gpr[l][sr_in]) |
                                                  (static_cast<uint64_t>(warp.gpr[l][sr_in + 1u]) << 32))
                                               : static_cast<uint64_t>(warp.gpr[l][sr_in]);
                            uint64_t new_val = old_val;
                            bool do_write = true;
                            bool do_return = (rule.op_flags & 1u) != 0;
                            uint8_t ret_reg = sr_out;

                            if (rule.op == NTERP_EOP_ATOM1) {
                                uint32_t atom1_opc = static_cast<uint32_t>((insn.raw >> 22) & 0x7u);
                                switch (atom1_opc) {
                                    case 0: new_val = old_val + 1ULL; break;
                                    case 1: new_val = old_val - 1ULL; break;
                                    case 2: new_val = std::max<uint64_t>(old_val, 1ULL); break;
                                    case 3:
                                        new_val = (aw == 8u)
                                            ? static_cast<uint64_t>(std::max<int64_t>(static_cast<int64_t>(old_val), 1LL))
                                            : static_cast<uint64_t>(static_cast<uint32_t>(std::max<int32_t>(static_cast<int32_t>(old_val), 1)));
                                        break;
                                    case 4: new_val = old_val | 1ULL; break;
                                    default: new_val = old_val + 1ULL; break;
                                }
                                ret_reg = sr_in;
                            } else if (rule.op == NTERP_EOP_ACMPXCHG) {
                                // Valhall ACMPXCHG (@sw, @sr, [addr]):
                                // sr[0] (or sr[0:1] for i64) is the swap/new value;
                                // sr[1] (or sr[2:3] for i64) is the expected compare value.
                                uint64_t swap_val = arg;
                                uint64_t cmp_val = 0;
                                if (aw == 8u && sr_in + 3u < 64u) {
                                    cmp_val = static_cast<uint64_t>(warp.gpr[l][sr_in + 2u]) |
                                              (static_cast<uint64_t>(warp.gpr[l][sr_in + 3u]) << 32);
                                } else if (sr_in + 1u < 64u) {
                                    cmp_val = static_cast<uint64_t>(warp.gpr[l][sr_in + 1u]);
                                }
                                if (old_val == cmp_val) new_val = swap_val;
                                else do_write = false;
                                do_return = true;
                                ret_reg = sr_out;
                            } else if (rule.op == NTERP_EOP_AXCHG) {
                                new_val = arg;
                                do_return = true;
                                ret_reg = sr_out;
                            } else {
                                uint32_t atom_opc = static_cast<uint32_t>((insn.raw >> 22) & 0xFu);
                                switch (atom_opc) {
                                    case 0: case 1: case 2: new_val = old_val + arg; break;
                                    case 8:
                                        new_val = (aw == 8u)
                                            ? static_cast<uint64_t>(std::min<int64_t>(static_cast<int64_t>(old_val), static_cast<int64_t>(arg)))
                                            : static_cast<uint64_t>(static_cast<uint32_t>(std::min<int32_t>(static_cast<int32_t>(old_val), static_cast<int32_t>(arg))));
                                        break;
                                    case 9:
                                        new_val = (aw == 8u)
                                            ? static_cast<uint64_t>(std::max<int64_t>(static_cast<int64_t>(old_val), static_cast<int64_t>(arg)))
                                            : static_cast<uint64_t>(static_cast<uint32_t>(std::max<int32_t>(static_cast<int32_t>(old_val), static_cast<int32_t>(arg))));
                                        break;
                                    case 10: new_val = std::min(old_val, arg); break;
                                    case 11: new_val = std::max(old_val, arg); break;
                                    case 12: new_val = old_val & arg; break;
                                    case 13: new_val = old_val | arg; break;
                                    case 14: new_val = old_val ^ arg; break;
                                    case 15: new_val = arg; break;
                                    default: new_val = old_val + arg; break;
                                }
                                ret_reg = sr_out;
                            }

                            if (do_write) {
                                if (tlb) {
                                    tlb->write(dispatch->mem, dispatch->as_nr, lane_va, &new_val, aw, &st);
                                } else {
                                    st = vulkend_mem_write(dispatch->mem, dispatch->as_nr, lane_va, &new_val, aw);
                                }
                                if (!st.ok) {
                                    if (out_fault_va) *out_fault_va = lane_va;
                                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                                    : NTERP_FAULT_MMU_TRANSLATION;
                                    return NterpCfStatus::FAULT;
                                }
                            }
                            if (do_return && ret_reg < 64u) {
                                if (aw == 8u && ret_reg + 1u < 64u) nterp_stage_c_write64(warp, l, ret_reg, old_val);
                                else warp.gpr[l][ret_reg] = static_cast<uint32_t>(old_val);
                            }
                        } else if (is_store) {
                            uint8_t buf[16] = {};
                            uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                            for (uint32_t r = 0; r < nregs && r < 4u; ++r) {
                                uint32_t w = (sr_reg + r < 64u) ? warp.gpr[l][sr_reg + r] : 0u;
                                std::memcpy(buf + r * 4u, &w, 4u);
                            }
                            if (gfx_buf_try_write(gfx_ctx, lane_va, buf, xfer_bytes)) {
                                continue;
                            }
                            vulkend_mem_status_t st{};
                            if (tlb) {
                                tlb->write(dispatch->mem, dispatch->as_nr, lane_va, buf, xfer_bytes, &st);
                            } else {
                                st = vulkend_mem_write(dispatch->mem, dispatch->as_nr,
                                                       lane_va, buf, xfer_bytes);
                            }
                            if (!st.ok) {
                                if (out_fault_va) *out_fault_va = lane_va;
                                if (out_fault) {
                                    *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                     ? NTERP_FAULT_MMU_PERMISSION
                                                     : NTERP_FAULT_MMU_TRANSLATION;
                                }
                                return NterpCfStatus::FAULT;
                            }
                        } else {
                            uint8_t buf[16] = {};
                            if (!gfx_buf_try_read(gfx_ctx, lane_va, buf, xfer_bytes)) {
                                vulkend_mem_status_t st{};
                                if (tlb) {
                                    tlb->read(dispatch->mem, dispatch->as_nr, lane_va, buf, xfer_bytes, &st);
                                } else {
                                    st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                          lane_va, buf, xfer_bytes,
                                                          VULKEND_ACCESS_READ);
                                }
                                if (!st.ok) {
                                    if (out_fault_va) *out_fault_va = lane_va;
                                    if (out_fault) {
                                        *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                         ? NTERP_FAULT_MMU_PERMISSION
                                                         : NTERP_FAULT_MMU_TRANSLATION;
                                    }
                                    return NterpCfStatus::FAULT;
                                }
                            }
                            if (sr_reg < 64u) {
                                if (xfer_bytes <= 4u) {
                                    uint32_t v = 0;
                                    std::memcpy(&v, buf, xfer_bytes);
                                    if (sign_ext && xfer_bytes == 1u) {
                                        v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(v & 0xFFu)));
                                    } else if (sign_ext && xfer_bytes == 2u) {
                                        v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu)));
                                    }
                                    if (sb.reorder_seed == 0u) {
                                        nterp_stage_c_write32(warp, l, sr_reg, v,
                                                              static_cast<NterpDestKind>(insn.dest_kind),
                                                              insn.dest_width);
                                    } else {
                                        batch.push(l, sr_reg, v);
                                    }
                                } else {
                                    uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                                    for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                                        uint32_t w = 0;
                                        std::memcpy(&w, buf + r * 4u, 4u);
                                        batch.push(l, static_cast<uint8_t>(sr_reg + r), w);
                                    }
                                }
                            }
                        }
                    }
                    if (!is_store && !is_atom) batch.commit_or_defer(warp, sb, insn);
                    warp.pc += 8u;
                    retire_flow_wait(warp, sb, insn);
                    return NterpCfStatus::CONTINUE;
                }
            }
        }
    }

    warp.pc += 8u;
    retire_flow_wait(warp, sb, insn);
    return NterpCfStatus::CONTINUE;
}

static void init_compute_warp(NterpWarpState &warp,
                              const vulkend_dispatch_ctx_t *dispatch,
                              uint8_t arch, uint8_t warp_width,
                              uint64_t wls_base_va, uint64_t tls_base_va,
                              uint32_t tls_stride_bytes,
                              uint32_t wx, uint32_t wy, uint32_t wz,
                              uint32_t lsx, uint32_t lsy, uint32_t lsz,
                              uint32_t widx) noexcept {
    warp.init(arch, warp_width);
    warp.specials.resource_table_pointer = dispatch->srt_va;
    warp.specials.shader_base_va = dispatch->shader_va;
    warp.specials.workgroup_local_pointer = wls_base_va;
    warp.specials.thread_local_pointer = tls_base_va;
    warp.specials.tls_stride_bytes = tls_stride_bytes;
    if (dispatch->fau_words && dispatch->fau_word_count > 0) {
        uint32_t copy_n = std::min<uint32_t>(dispatch->fau_word_count, kNterpFauWords);
        std::memcpy(warp.fau_uniforms, dispatch->fau_words, copy_n * sizeof(uint32_t));
    }

    const uint32_t total_local = lsx * lsy * lsz;
    const uint32_t lane_base = widx * warp_width;
    uint32_t active_mask = 0;
    for (uint8_t l = 0; l < warp_width; ++l) {
        uint32_t lid = lane_base + l;
        if (lid >= total_local) break;
        active_mask |= (1u << l);
        uint32_t lx = lid % lsx;
        uint32_t ly = (lid / lsx) % lsy;
        uint32_t lz = lid / (lsx * lsy);
        uint32_t gx = wx * lsx + lx;
        uint32_t gy = wy * lsy + ly;
        uint32_t gz = wz * lsz + lz;

        const uint32_t preload_mask = dispatch->spd_preload_mask & 0xFFFFu;
        auto allow_pre = [preload_mask](uint8_t r) noexcept -> bool {
            return preload_mask == 0u || r < 48u || ((preload_mask >> (r - 48u)) & 1u) != 0u;
        };
        if (allow_pre(55u)) warp.gpr[l][55] = ((ly & 0xFFFFu) << 16) | (lx & 0xFFFFu);
        if (allow_pre(56u)) warp.gpr[l][56] = lz & 0xFFFFu;
        if (allow_pre(57u)) warp.gpr[l][57] = wx;
        if (allow_pre(58u)) warp.gpr[l][58] = wy;
        if (allow_pre(59u)) warp.gpr[l][59] = (dispatch->spd_stage == 3u) ? gx : wz;
        if (allow_pre(60u)) warp.gpr[l][60] = gx;
        if (allow_pre(61u)) warp.gpr[l][61] = gy;
        if (allow_pre(62u)) warp.gpr[l][62] = gz;
        if (allow_pre(63u)) warp.gpr[l][63] = 0u;

        for (uint32_t s = 0; s < dispatch->ssbo_count && s < 4u; ++s) {
            warp.gpr[l][s * 2u] = static_cast<uint32_t>(dispatch->ssbo_vas[s] & 0xFFFFFFFFULL);
            warp.gpr[l][s * 2u + 1u] = static_cast<uint32_t>(dispatch->ssbo_vas[s] >> 32);
        }
    }
    warp.active_mask = active_mask;
}

} // namespace

void NterpVulkendAdapter::record_dirty_range(uint64_t va, size_t len) noexcept {
    if (dirty_ranges_overflowed || len == 0u) return;
    const uint64_t lo = va & ~4095ULL;
    const uint64_t end_raw = (va <= UINT64_MAX - static_cast<uint64_t>(len))
                                 ? (va + static_cast<uint64_t>(len))
                                 : UINT64_MAX;
    const uint64_t hi = (end_raw <= UINT64_MAX - 4095ULL)
                            ? ((end_raw + 4095ULL) & ~4095ULL)
                            : UINT64_MAX;
    if (!dirty_ranges.empty()) {
        auto &back = dirty_ranges.back();
        if (lo <= back.va_end && hi >= back.va_start) {
            if (lo < back.va_start) back.va_start = lo;
            if (hi > back.va_end) back.va_end = hi;
            return;
        }
    }
    for (auto &r : dirty_ranges) {
        if (lo <= r.va_end && hi >= r.va_start) {
            if (lo < r.va_start) r.va_start = lo;
            if (hi > r.va_end) r.va_end = hi;
            return;
        }
    }
    if (dirty_ranges.size() >= 64u) {
        dirty_ranges_overflowed = true;
        return;
    }
    dirty_ranges.push_back(NterpDirtyRange{lo, hi});
}

int NterpVulkendAdapter::execute_dispatch(const vulkend_dispatch_ctx_t *dispatch) noexcept {
    last_fault = NTERP_FAULT_NONE;
    last_fault_pc = 0;
    last_fault_va = 0;
    dirty_ranges.clear();
    dirty_ranges_overflowed = false;

    if (!dispatch || !dispatch->code || dispatch->code_bytes < 8u ||
        (dispatch->code_bytes % 8u) != 0u || !dispatch->mem) {
        last_fault = NTERP_FAULT_DATA_INVALID;
        return -1;
    }

    const uint8_t arch = static_cast<uint8_t>(std::clamp<uint32_t>(dispatch->gpu_arch, 9u, 14u));
    const size_t num_insns = dispatch->code_bytes / 8u;
    const uint64_t first_word = read_u64_le(dispatch->code);
    const uint64_t last_word = read_u64_le(dispatch->code + (num_insns - 1u) * 8u);
    uint64_t sh_hash = dispatch->code_hash;
    if (sh_hash == 0u) {
        sh_hash = 14695981039346656037ULL;
        for (size_t i = 0; i < num_insns; ++i) {
            uint64_t w = read_u64_le(dispatch->code + i * 8u);
            sh_hash ^= w;
            sh_hash *= 1099511628211ULL;
        }
        if (sh_hash == 0u) sh_hash = 1ULL;
    }

    struct CachedDecodedShader {
        uint64_t hash = 0;
        uint64_t first_word = 0;
        uint64_t last_word = 0;
        size_t code_bytes = 0;
        uint8_t arch = 0;
        bool has_barrier = false;
        uint64_t used_regs_mask = ~0ULL;
        std::vector<NterpInsn> insns;
    };
    static thread_local CachedDecodedShader tl_shader_cache[16];
    CachedDecodedShader &cache_slot = tl_shader_cache[sh_hash & 15u];
    const bool cache_hit = (cache_slot.hash == sh_hash &&
                            cache_slot.code_bytes == dispatch->code_bytes &&
                            cache_slot.arch == arch &&
                            cache_slot.first_word == first_word &&
                            cache_slot.last_word == last_word &&
                            cache_slot.insns.size() == num_insns);
    if (!cache_hit) {
        std::vector<NterpInsn> tmp_decoded(num_insns);
        bool tmp_barrier = false;
        uint64_t tmp_used_mask = 0ULL;
        for (size_t i = 0; i < num_insns; ++i) {
            uint64_t raw = read_u64_le(dispatch->code + i * 8u);
            NterpFault f = nterp_decode(raw, arch, &tmp_decoded[i]);
            if (f != NTERP_FAULT_NONE) {
                last_fault = f;
                last_fault_pc = i * 8u;
                return -1;
            }
            const NterpInsn &di = tmp_decoded[i];
            const NterpEvalRule &rule = kNterpEvalRules[di.opcode];
            if (rule.op == NTERP_EOP_BARRIER) tmp_barrier = true;
            if (rule.op == NTERP_EOP_TEX_FETCH || rule.op == NTERP_EOP_TEX_GATHER ||
                rule.op == NTERP_EOP_TEX_OTHER || rule.op == NTERP_EOP_TEX_SINGLE ||
                rule.op == NTERP_EOP_LD_TEX || rule.op == NTERP_EOP_LEA_TEX ||
                rule.op == NTERP_EOP_BLEND || rule.op == NTERP_EOP_LD_VAR ||
                rule.op == NTERP_EOP_LD_VAR_SPECIAL ||
                rule.op == NTERP_EOP_ST_TILE || rule.op == NTERP_EOP_LD_TILE) {
                tmp_used_mask = ~0ULL;
            } else if (tmp_used_mask != ~0ULL) {
                auto mark_range = [&](uint8_t r) {
                    if (r < 64u) {
                        uint8_t end = static_cast<uint8_t>(std::min<uint32_t>(64u, static_cast<uint32_t>(r) + 4u));
                        for (uint8_t k = r; k < end; ++k) tmp_used_mask |= (1ULL << k);
                    }
                };
                if (di.dst < 64u) mark_range(di.dst);
                for (uint8_t s = 0; s < di.num_srcs && s < 4u; ++s) {
                    if (di.src[s] < 0x80u) mark_range(di.src[s] & 0x3Fu);
                }
                mark_range(static_cast<uint8_t>((di.raw >> 40) & 0x3Fu));
                mark_range(static_cast<uint8_t>((di.raw >> 16) & 0x3Fu));
            }
        }
        cache_slot.hash = sh_hash;
        cache_slot.first_word = first_word;
        cache_slot.last_word = last_word;
        cache_slot.code_bytes = dispatch->code_bytes;
        cache_slot.arch = arch;
        cache_slot.has_barrier = tmp_barrier;
        cache_slot.used_regs_mask = tmp_used_mask;
        cache_slot.insns = std::move(tmp_decoded);
    }
    const std::vector<NterpInsn> &decoded = cache_slot.insns;
    const bool has_barrier = cache_slot.has_barrier;
    const uint64_t used_regs_mask = cache_slot.used_regs_mask;
    const ScopedSpdFtzMode ftz_guard(dispatch->spd_ftz_mode);

    const uint32_t wgx = std::max<uint32_t>(dispatch->wg_count[0], 1u);
    const uint32_t wgy = std::max<uint32_t>(dispatch->wg_count[1], 1u);
    const uint32_t wgz = std::max<uint32_t>(dispatch->wg_count[2], 1u);
    const uint32_t lsx = std::max<uint32_t>(dispatch->wg_size[0], 1u);
    const uint32_t lsy = std::max<uint32_t>(dispatch->wg_size[1], 1u);
    const uint32_t lsz = std::max<uint32_t>(dispatch->wg_size[2], 1u);
    const uint32_t total_local = lsx * lsy * lsz;
    const uint8_t warp_width = (arch >= 14u) ? 32u : 16u;
    const uint32_t warps_per_wg = (total_local + warp_width - 1u) / warp_width;
    const uint64_t sb_seed = resolve_scoreboard_seed(scoreboard_fuzz_seed);

    const uint64_t eff_wls_va = dispatch->wls_base_va ? dispatch->wls_base_va : wls_base_va;
    const uint64_t eff_tls_va = dispatch->tls_base_va ? dispatch->tls_base_va : tls_base_va;
    const uint32_t eff_tls_stride = dispatch->tls_size_bytes ? dispatch->tls_size_bytes : tls_stride_bytes;

    invalidate_descriptor_caches();
    SrtCache srt_cache{};
    FastMemTlb mem_tlb{};
    mem_tlb.owner = this;
    constexpr uint32_t kMaxSteps = 65536u;

    if (warps_per_wg <= 1u || !has_barrier) {
        const uint32_t wg_warps = std::min<uint32_t>(warps_per_wg, kNterpMaxWorkgroupWarps);
        NterpWarpState warp{};
        warp.init(arch, warp_width);
        warp.specials.resource_table_pointer = dispatch->srt_va;
        warp.specials.shader_base_va = dispatch->shader_va;
        warp.specials.workgroup_local_pointer = eff_wls_va;
        warp.specials.thread_local_pointer = eff_tls_va;
        warp.specials.tls_stride_bytes = eff_tls_stride;
        if (dispatch->fau_words && dispatch->fau_word_count > 0) {
            uint32_t copy_n = std::min<uint32_t>(dispatch->fau_word_count, kNterpFauWords);
            std::memcpy(warp.fau_uniforms, dispatch->fau_words, copy_n * sizeof(uint32_t));
        }
        NterpReconvStack reconv{};
        static thread_local NterpScoreboard sb{};
        if (sb_seed != 0u || sb.reorder_seed != 0u) sb.reset(sb_seed);
        const bool selective_zero = (used_regs_mask != ~0ULL);
        for (uint32_t wz = 0; wz < wgz; ++wz) {
            for (uint32_t wy = 0; wy < wgy; ++wy) {
                for (uint32_t wx = 0; wx < wgx; ++wx) {
                    for (uint32_t widx = 0; widx < wg_warps; ++widx) {
                        warp.pc = 0;
                        warp.discard_mask = 0;
                        warp.scoreboard_pending = 0;
                        const uint32_t lane_base = widx * warp_width;
                        uint32_t active_mask = 0;
                        if (!selective_zero) {
                            std::memset(warp.gpr, 0, static_cast<size_t>(warp_width) * sizeof(warp.gpr[0]));
                        }
                        for (uint8_t l = 0; l < warp_width; ++l) {
                            uint32_t lid = lane_base + l;
                            if (lid >= total_local) break;
                            active_mask |= (1u << l);
                            if (selective_zero) {
                                uint64_t m = used_regs_mask;
                                while (m != 0ULL) {
                                    unsigned r = static_cast<unsigned>(__builtin_ctzll(m));
                                    warp.gpr[l][r] = 0u;
                                    m &= (m - 1ULL);
                                }
                            }
                            uint32_t lx, ly, lz;
                            if (lsy == 1u && lsz == 1u) {
                                lx = lid;
                                ly = 0u;
                                lz = 0u;
                            } else {
                                lx = lid % lsx;
                                uint32_t t = lid / lsx;
                                ly = t % lsy;
                                lz = t / lsy;
                            }
                            uint32_t *g = warp.gpr[l];
                            const uint32_t preload_mask = dispatch->spd_preload_mask & 0xFFFFu;
                            auto allow_pre = [preload_mask](uint8_t r) noexcept -> bool {
                                return preload_mask == 0u || r < 48u || ((preload_mask >> (r - 48u)) & 1u) != 0u;
                            };
                            if (allow_pre(55u)) g[55] = ((ly & 0xFFFFu) << 16) | (lx & 0xFFFFu);
                            if (allow_pre(56u)) g[56] = lz & 0xFFFFu;
                            if (allow_pre(57u)) g[57] = wx;
                            if (allow_pre(58u)) g[58] = wy;
                            if (allow_pre(59u)) g[59] = (dispatch->spd_stage == 3u) ? (wx * lsx + lx) : wz;
                            if (allow_pre(60u)) g[60] = wx * lsx + lx;
                            if (allow_pre(61u)) g[61] = wy * lsy + ly;
                            if (allow_pre(62u)) g[62] = wz * lsz + lz;
                            if (allow_pre(63u)) g[63] = 0u;
                            for (uint32_t s = 0; s < dispatch->ssbo_count && s < 4u; ++s) {
                                warp.gpr[l][s * 2u] = static_cast<uint32_t>(dispatch->ssbo_vas[s] & 0xFFFFFFFFULL);
                                warp.gpr[l][s * 2u + 1u] = static_cast<uint32_t>(dispatch->ssbo_vas[s] >> 32);
                            }
                        }
                        warp.active_mask = active_mask;
                        if (reconv.depth != 0u) reconv.reset();
                        if (sb_seed != 0u) sb.reset(sb_seed);

                        static const int kWarpTraceLvl = []() {
                            const char *e = std::getenv("PANTHOR_EXEC_DEBUG");
                            return e ? std::atoi(e) : 0;
                        }();
                        const bool trace_warp = (kWarpTraceLvl >= 4 && wx == 0 && wy == 0 && wz == 0 && widx == 0);
                        uint32_t step = 0;
                        while (step < kMaxSteps) {
                            if (warp.pc >= dispatch->code_bytes || warp.active_mask == 0u) {
                                if (reconv.depth > 0) {
                                    nterp_check_reconverge(warp, reconv);
                                    if (warp.pc < dispatch->code_bytes && warp.active_mask != 0u) {
                                        continue;
                                    }
                                }
                                break;
                            }
                            if ((warp.pc & 7u) != 0u) {
                                last_fault = NTERP_FAULT_INSTR_INVALID_PC;
                                last_fault_pc = warp.pc;
                                return -1;
                            }
                            const uint64_t insn_pc_dbg = warp.pc;
                            const uint32_t active_dbg = warp.active_mask;
                            const NterpInsn &insn = decoded[warp.pc >> 3];
                            NterpFault f = NTERP_FAULT_NONE;
                            uint64_t fva = 0;
                            NterpCfStatus cf = exec_warp_insn(warp, reconv, sb, insn, dispatch, &srt_cache,
                                                              dispatch->code_bytes, &f, &fva, nullptr, &mem_tlb);
                            if (cf == NterpCfStatus::FAULT) {
                                last_fault = f;
                                last_fault_pc = warp.pc;
                                last_fault_va = fva;
                                return -1;
                            }
                            if (trace_warp && step < 400u) {
                                uint32_t dst_v = (insn.dst < 64u) ? warp.gpr[0][insn.dst] : 0u;
                                std::fprintf(stderr, "  [w0 step=%03u pc=%03llx am=0x%x %s.%s dst=r%u->0x%x next_pc=%03llx]\n",
                                             step, static_cast<unsigned long long>(insn_pc_dbg), active_dbg,
                                             kNterpOpMeta[insn.opcode].name, kNterpOpMeta[insn.opcode].variant,
                                             insn.dst, dst_v, static_cast<unsigned long long>(warp.pc));
                            }
                            instructions_executed++;
                            step++;
                            if (insn.flow == 15u) {
                                if (reconv.depth > 0) {
                                    warp.active_mask = 0u;
                                    nterp_check_reconverge(warp, reconv);
                                    if (warp.pc < dispatch->code_bytes && warp.active_mask != 0u) {
                                        continue;
                                    }
                                }
                                break;
                            }
                            if (reconv.depth > 0) nterp_check_reconverge(warp, reconv);
                        }
                        if (sb.reorder_seed != 0u && sb.pending_mask() != 0u) {
                            sb.wait(warp, 0xFFu);
                        }
                        scoreboard_retirements += sb.retired_ops;
                        warps_executed++;
                    }
                }
            }
        }
    } else {
        const uint32_t wg_warps = std::min<uint32_t>(warps_per_wg, kNterpMaxWorkgroupWarps);
        std::vector<NterpWarpState> warps(wg_warps);
        std::vector<NterpReconvStack> reconvs(wg_warps);
        std::vector<NterpScoreboard> sbs(wg_warps);

        for (uint32_t wz = 0; wz < wgz; ++wz) {
            for (uint32_t wy = 0; wy < wgy; ++wy) {
                for (uint32_t wx = 0; wx < wgx; ++wx) {
                    for (uint32_t widx = 0; widx < wg_warps; ++widx) {
                        init_compute_warp(warps[widx], dispatch, arch, warp_width,
                                          eff_wls_va, eff_tls_va, eff_tls_stride, wx, wy, wz, lsx, lsy, lsz, widx);
                        reconvs[widx].reset();
                        sbs[widx].reset(sb_seed);
                    }

                    NterpWorkgroup wg{};
                    wg.init(wg_warps, warps.data(), reconvs.data());
                    NterpFault wg_fault = wg.run(
                        [&](uint32_t widx, NterpWarpState &w, NterpReconvStack &rc, NterpFault *out_f) -> NterpCfStatus {
                            if (w.pc >= dispatch->code_bytes || w.active_mask == 0u) {
                                if (rc.depth > 0) {
                                    nterp_check_reconverge(w, rc);
                                    if (w.pc < dispatch->code_bytes && w.active_mask != 0u) {
                                        return NterpCfStatus::CONTINUE;
                                    }
                                }
                                return NterpCfStatus::END_WARP;
                            }
                            if ((w.pc & 7u) != 0u) {
                                if (out_f) *out_f = NTERP_FAULT_INSTR_INVALID_PC;
                                last_fault_pc = w.pc;
                                return NterpCfStatus::FAULT;
                            }
                            const NterpInsn &insn = decoded[w.pc / 8u];
                            NterpFault f = NTERP_FAULT_NONE;
                            uint64_t fva = 0;
                            NterpCfStatus cf = exec_warp_insn(w, rc, sbs[widx], insn, dispatch, &srt_cache,
                                                              dispatch->code_bytes, &f, &fva, nullptr, &mem_tlb);
                            if (cf == NterpCfStatus::FAULT) {
                                if (out_f) *out_f = f;
                                last_fault_pc = w.pc;
                                last_fault_va = fva;
                                return NterpCfStatus::FAULT;
                            }
                            instructions_executed++;
                            if (insn.flow == 15u) {
                                if (rc.depth > 0) {
                                    w.active_mask = 0u;
                                    nterp_check_reconverge(w, rc);
                                    if (w.pc < dispatch->code_bytes && w.active_mask != 0u) {
                                        return NterpCfStatus::CONTINUE;
                                    }
                                }
                                return NterpCfStatus::END_WARP;
                            }
                            return cf;
                        },
                        kMaxSteps);
                    if (wg_fault != NTERP_FAULT_NONE) {
                        last_fault = wg_fault;
                        return -1;
                    }
                    for (uint32_t widx = 0; widx < wg_warps; ++widx) {
                        if (sbs[widx].reorder_seed != 0u && sbs[widx].pending_mask() != 0u) {
                            sbs[widx].wait(warps[widx], 0xFFu);
                        }
                        scoreboard_retirements += sbs[widx].retired_ops;
                    }
                    warps_executed += wg_warps;
                }
            }
        }
    }

    dispatches_executed++;
    return 0;
}

int NterpVulkendAdapter::decode_shader(const uint8_t *code, size_t code_bytes, uint8_t arch,
                                       NterpDecodedShader *out_shader) noexcept {
    last_fault = NTERP_FAULT_NONE;
    last_fault_pc = 0;
    if (!out_shader || !code || code_bytes < 8u || (code_bytes % 8u) != 0u) {
        last_fault = NTERP_FAULT_DATA_INVALID;
        return -1;
    }
    const uint8_t clamped_arch = static_cast<uint8_t>(std::clamp<uint32_t>(arch, 9u, 14u));
    const size_t num_insns = code_bytes / 8u;
    out_shader->arch = clamped_arch;
    out_shader->insns.resize(num_insns);
    for (size_t i = 0; i < num_insns; ++i) {
        uint64_t raw = read_u64_le(code + i * 8u);
        NterpFault f = nterp_decode(raw, clamped_arch, &out_shader->insns[i]);
        if (f != NTERP_FAULT_NONE) {
            last_fault = f;
            last_fault_pc = i * 8u;
            return -1;
        }
    }
    return 0;
}

void NterpVulkendAdapter::invalidate_descriptor_caches() noexcept {
    nterp_bump_desc_cache_epoch();
}

int NterpVulkendAdapter::execute_graphics_warp(const vulkend_dispatch_ctx_t *dispatch,
                                               const NterpDecodedShader &shader,
                                               NterpWarpState &warp,
                                               NterpGfxStageCtx *gfx_ctx) noexcept {
    last_fault = NTERP_FAULT_NONE;
    last_fault_pc = 0;
    last_fault_va = 0;
    if (!dispatch || !dispatch->mem || shader.insns.empty()) {
        last_fault = NTERP_FAULT_DATA_INVALID;
        return -1;
    }
    const uint64_t code_bytes = static_cast<uint64_t>(shader.insns.size()) * 8ULL;
    if (!gfx_ctx) {
        invalidate_descriptor_caches();
    }
    static thread_local uint64_t tl_srt_epoch = 0;
    static thread_local const void *tl_srt_mem = nullptr;
    static thread_local uint64_t tl_srt_va = 0;
    static thread_local SrtCache srt_cache{};
    const uint64_t cur_epoch = nterp_desc_cache_epoch();
    if (tl_srt_epoch != cur_epoch || tl_srt_mem != dispatch->mem || tl_srt_va != dispatch->srt_va) {
        std::memset(srt_cache.valid, 0, sizeof(srt_cache.valid));
        tl_srt_epoch = cur_epoch;
        tl_srt_mem = dispatch->mem;
        tl_srt_va = dispatch->srt_va;
    }
    NterpReconvStack reconv{};
    static thread_local NterpScoreboard sb{};
    const uint64_t gfx_sb_seed = resolve_scoreboard_seed(scoreboard_fuzz_seed);
    if (gfx_sb_seed != 0u || sb.reorder_seed != 0u) sb.reset(gfx_sb_seed);
    FastMemTlb mem_tlb{};

    constexpr uint32_t kMaxSteps = 524288u;
    uint32_t step = 0;
    while (step < kMaxSteps) {
        if (warp.pc >= code_bytes || warp.active_mask == 0u) {
            if (reconv.depth > 0) {
                nterp_check_reconverge(warp, reconv);
                if (warp.pc < code_bytes && warp.active_mask != 0u) {
                    continue;
                }
            }
            break;
        }
        if ((warp.pc & 7u) != 0u) {
            last_fault = NTERP_FAULT_INSTR_INVALID_PC;
            last_fault_pc = warp.pc;
            return -1;
        }
        const NterpInsn &insn = shader.insns[warp.pc >> 3];
        const NterpEvalRule &rule = kNterpEvalRules[insn.opcode];
        if (rule.dispatch == NTERP_EDISP_ALU32 || rule.dispatch == NTERP_EDISP_ALU64) {
            if ((warp.active_mask & (warp.active_mask - 1u)) == 0u) {
                nterp_eval_alu_single_lane(warp, insn, static_cast<uint8_t>(__builtin_ctz(warp.active_mask)));
            } else {
                nterp_eval_alu_warp(warp, insn);
            }
            warp.pc += 8u;
            if (sb.reorder_seed != 0u) retire_flow_wait(warp, sb, insn);
            instructions_executed++;
            ++step;
            if (insn.flow == 15u) {
                if (reconv.depth > 0) {
                    warp.active_mask = 0u;
                    nterp_check_reconverge(warp, reconv);
                    if (warp.pc < code_bytes && warp.active_mask != 0u) continue;
                }
                break;
            }
            if (reconv.depth > 0) nterp_check_reconverge(warp, reconv);
            continue;
        }
        if (rule.op == NTERP_EOP_BRANCH) {
            NterpFault bf = NTERP_FAULT_NONE;
            NterpCfStatus bcf = exec_branch_insn(warp, reconv, insn, rule, &bf);
            if (bcf == NterpCfStatus::FAULT) {
                last_fault = bf;
                last_fault_pc = warp.pc;
                return -1;
            }
            if (sb.reorder_seed != 0u) retire_flow_wait(warp, sb, insn);
            instructions_executed++;
            ++step;
            if (insn.flow == 15u) {
                if (reconv.depth > 0) {
                    warp.active_mask = 0u;
                    nterp_check_reconverge(warp, reconv);
                    if (warp.pc < code_bytes && warp.active_mask != 0u) continue;
                }
                break;
            }
            if (reconv.depth > 0) nterp_check_reconverge(warp, reconv);
            continue;
        }
        NterpFault f = NTERP_FAULT_NONE;
        uint64_t fva = 0;
        NterpCfStatus cf = exec_warp_insn(warp, reconv, sb, insn, dispatch, &srt_cache,
                                          code_bytes, &f, &fva, gfx_ctx, &mem_tlb);
        if (cf == NterpCfStatus::FAULT) {
            last_fault = f;
            last_fault_pc = warp.pc;
            last_fault_va = fva;
            return -1;
        }
        instructions_executed++;
        step++;
        if (insn.flow == 15u) {
            if (reconv.depth > 0) {
                warp.active_mask = 0u;
                nterp_check_reconverge(warp, reconv);
                if (warp.pc < code_bytes && warp.active_mask != 0u) {
                    continue;
                }
            }
            break;
        }
        if (reconv.depth > 0) nterp_check_reconverge(warp, reconv);
    }
    if (sb.reorder_seed != 0u && sb.pending_mask() != 0u) {
        sb.wait(warp, 0xFFu);
    }
    scoreboard_retirements += sb.retired_ops;
    warps_executed++;
    return 0;
}

static int adapter_execute_direct_cb(void *ctx,
                                     const vulkend_dispatch_ctx_t *dispatch) noexcept {
    auto *self = static_cast<NterpVulkendAdapter *>(ctx);
    if (!self) return -1;
    int rc = self->execute_dispatch(dispatch);
    if (rc != 0 && self->last_fault != NTERP_FAULT_NONE) {
        const char *dbg = std::getenv("VULKEND_EXEC_DEBUG");
        const char *ls = std::getenv("VULKEND_LOCKSTEP");
        if ((dbg && dbg[0] != '\0' && dbg[0] != '0') ||
            (ls && ls[0] != '\0' && ls[0] != '0')) {
            std::fprintf(stderr,
                         "[nterp_direct] FAULT kind=%d pc=0x%llx va=0x%llx insns=%zu wls_va=0x%llx tls_va=0x%llx tls_stride=%u\n",
                         static_cast<int>(self->last_fault),
                         static_cast<unsigned long long>(self->last_fault_pc),
                         static_cast<unsigned long long>(self->last_fault_va),
                         dispatch ? (dispatch->code_bytes / 8u) : 0u,
                         static_cast<unsigned long long>(dispatch ? dispatch->wls_base_va : 0ULL),
                         static_cast<unsigned long long>(dispatch ? dispatch->tls_base_va : 0ULL),
                         dispatch ? dispatch->tls_size_bytes : 0u);
        }
    }
    return rc;
}

static int adapter_execute_graphics_direct_cb(void *ctx,
                                            struct vulkend_mem *mem,
                                            const struct vulkend_graphics_pass *pass) {
    if (!ctx || !mem || !pass) return -1;
    return static_cast<NterpVulkendAdapter *>(ctx)->execute_graphics_pass(mem, pass);
}

int NterpVulkendAdapter::execute_graphics_pass(struct vulkend_mem *mem,
                                               const struct vulkend_graphics_pass *pass) noexcept {
    if (!mem || !pass || pass->width == 0 || pass->height == 0 ||
        pass->rt_count == 0 || pass->rt_count > VULKEND_MAX_COLOR_RTS) {
        return -1;
    }

    const uint32_t w = pass->width;
    const uint32_t h = pass->height;
    const size_t npix = static_cast<size_t>(w) * h;
    std::vector<NterpVec4> fb_color[VULKEND_MAX_COLOR_RTS];
    vulkend_format_info_t rt_fmts[VULKEND_MAX_COLOR_RTS] = {};

    for (uint32_t i = 0; i < pass->rt_count; ++i) {
        const vulkend_color_rt_t &rt = pass->rts[i];
        if (vulkend_lookup_mali_format(rt.mali_format, rt.srgb, &rt_fmts[i]) != VULKEND_FAULT_NONE) {
            return -1;
        }
        NterpVec4 clr{rt.clear_color[0], rt.clear_color[1], rt.clear_color[2], rt.clear_color[3]};
        fb_color[i].assign(npix, clr);
        if (rt.load_op == VK_ATTACHMENT_LOAD_OP_LOAD && rt.guest_va != 0 &&
            rt_fmts[i].bytes_per_block == 4u && rt.block_format == VULKEND_BLOCK_LINEAR) {
            const uint32_t stride = rt.row_stride ? rt.row_stride : (w * 4u);
            std::vector<uint8_t> raw(static_cast<size_t>(stride) * h, 0u);
            if (!vulkend_mem_read(mem, pass->as_nr, rt.guest_va, raw.data(), raw.size(),
                                  VULKEND_ACCESS_READ).ok) {
                return -1;
            }
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t off = static_cast<size_t>(y) * stride + static_cast<size_t>(x) * 4u;
                    fb_color[i][static_cast<size_t>(y) * w + x] = NterpVec4{
                        static_cast<float>(raw[off + 0u]) / 255.0f,
                        static_cast<float>(raw[off + 1u]) / 255.0f,
                        static_cast<float>(raw[off + 2u]) / 255.0f,
                        static_cast<float>(raw[off + 3u]) / 255.0f,
                    };
                }
            }
        }
    }

    /* Optional D32_SFLOAT depth attachment backing buffer for lockstep parity. */
    std::vector<float> fb_depth;
    if (pass->ds.enabled && pass->ds.mali_format == 76u) {
        fb_depth.assign(npix, pass->ds.clear_depth);
        if (pass->ds.depth_load_op == VK_ATTACHMENT_LOAD_OP_LOAD && pass->ds.guest_va != 0 &&
            pass->ds.block_format == VULKEND_BLOCK_LINEAR) {
            const uint32_t tight_stride = w * 4u;
            const uint32_t stride = pass->ds.row_stride ? pass->ds.row_stride : tight_stride;
            std::vector<uint8_t> raw(static_cast<size_t>(stride) * h, 0u);
            if (!vulkend_mem_read(mem, pass->as_nr, pass->ds.guest_va, raw.data(), raw.size(),
                                  VULKEND_ACCESS_READ).ok) {
                return -1;
            }
            for (uint32_t y = 0; y < h; ++y) {
                std::memcpy(&fb_depth[static_cast<size_t>(y) * w],
                            raw.data() + static_cast<size_t>(y) * stride, tight_stride);
            }
        }
    }

    /* Decode optional programmable Valhall blend shaders per RT. */
    NterpDecodedShader blend_shaders[8]{};
    bool has_blend_shader[8] = {};
    for (uint32_t i = 0; i < pass->rt_count && i < 8u; ++i) {
        if (pass->rts[i].blend_shader_code && pass->rts[i].blend_shader_bytes >= 8u &&
            (pass->rts[i].blend_shader_bytes % 8u) == 0u) {
            if (decode_shader(pass->rts[i].blend_shader_code,
                              pass->rts[i].blend_shader_bytes, 11u, &blend_shaders[i]) == 0) {
                has_blend_shader[i] = true;
            }
        }
    }

    /* Execute fragment shader quads if a Valhall fragment binary is provided. */
    if (pass->fs_code && pass->fs_code_bytes >= 8u && (pass->fs_code_bytes % 8u) == 0u) {
        NterpDecodedShader fs_shader{};
        if (decode_shader(pass->fs_code, pass->fs_code_bytes, 11u, &fs_shader) != 0) {
            return -1;
        }
        vulkend_dispatch_ctx_t fs_dctx{};
        fs_dctx.as_nr = pass->as_nr;
        fs_dctx.gpu_arch = 11u;
        fs_dctx.code = pass->fs_code;
        fs_dctx.code_bytes = pass->fs_code_bytes;
        fs_dctx.fau_words = pass->fs_fau_words;
        fs_dctx.fau_word_count = pass->fs_fau_word_count;
        fs_dctx.mem = mem;

        const uint32_t x0 = static_cast<uint32_t>(std::max<int32_t>(0, pass->scissor.offset.x));
        const uint32_t y0 = static_cast<uint32_t>(std::max<int32_t>(0, pass->scissor.offset.y));
        const uint32_t x1 = (pass->scissor.extent.width > 0)
            ? std::min<uint32_t>(w, x0 + pass->scissor.extent.width) : w;
        const uint32_t y1 = (pass->scissor.extent.height > 0)
            ? std::min<uint32_t>(h, y0 + pass->scissor.extent.height) : h;

        NterpScreenVertex dummy{};
        for (uint32_t qy = (y0 & ~1u); qy < y1; qy += 2u) {
            for (uint32_t qx = (x0 & ~1u); qx < x1; qx += 2u) {
                NterpQuadContext quad{};
                quad.quad_x = qx;
                quad.quad_y = qy;
                quad.tri[0] = &dummy; quad.tri[1] = &dummy; quad.tri[2] = &dummy;
                uint8_t live = 0;
                for (uint8_t l = 0; l < 4u; ++l) {
                    uint32_t px = qx + (l & 1u);
                    uint32_t py = qy + ((l >> 1) & 1u);
                    quad.bary[l][0] = 1.0f;
                    if (px >= x0 && px < x1 && py >= y0 && py < y1) {
                        live |= static_cast<uint8_t>(1u << l);
                    }
                }
                if (live == 0) continue;
                quad.coverage_mask = live;

                NterpGfxStageCtx gfx_ctx{};
                gfx_ctx.stage = NterpGfxStageCtx::Stage::FRAGMENT;
                gfx_ctx.quad = &quad;
                for (uint32_t i = 0; i < pass->rt_count; ++i) {
                    gfx_ctx.rt_internal_fmt[i] = 1u;
                    gfx_ctx.rt_blend[i].blend_enable = false;
                    gfx_ctx.rt_blend[i].write_mask = pass->rts[i].write_mask ? pass->rts[i].write_mask : 0xFu;
                    if (i < 8u && has_blend_shader[i]) {
                        gfx_ctx.rt_blend_shader[i] = &blend_shaders[i];
                    }
                    for (uint8_t l = 0; l < 4u; ++l) {
                        if ((live >> l) & 1u) {
                            size_t idx = static_cast<size_t>(qy + ((l >> 1) & 1u)) * w + (qx + (l & 1u));
                            gfx_ctx.rt_color[i][l] = fb_color[i][idx];
                        }
                    }
                }
                if (!fb_depth.empty()) {
                    for (uint8_t l = 0; l < 4u; ++l) {
                        if ((live >> l) & 1u) {
                            size_t idx = static_cast<size_t>(qy + ((l >> 1) & 1u)) * w + (qx + (l & 1u));
                            gfx_ctx.frag_depth[l] = fb_depth[idx];
                        }
                    }
                }
                NterpWarpState warp{};
                warp.init(fs_shader.arch, 16u);
                warp.active_mask = 0xFu;
                warp.discard_mask = static_cast<uint32_t>((~live) & 0xFu);
                if (fs_dctx.fau_words && fs_dctx.fau_word_count > 0) {
                    uint32_t n = std::min<uint32_t>(fs_dctx.fau_word_count, kNterpFauWords);
                    std::memcpy(warp.fau_uniforms, fs_dctx.fau_words, n * sizeof(uint32_t));
                }
                for (uint8_t l = 0; l < 4u; ++l) {
                    uint32_t px = qx + (l & 1u);
                    uint32_t py = qy + ((l >> 1) & 1u);
                    const uint32_t lane_cov = ((live >> l) & 1u) ? 0x0000FFFFu : 0u;
                    warp.gpr[l][57] = 0u;
                    warp.gpr[l][58] = 0u;
                    warp.gpr[l][59] = ((py & 0xFFFFu) << 16) | (px & 0xFFFFu);
                    warp.gpr[l][60] = lane_cov;
                    warp.gpr[l][61] = lane_cov;
                }
                if (execute_graphics_warp(&fs_dctx, fs_shader, warp, &gfx_ctx) != 0) {
                    return -1;
                }
                for (uint32_t i = 0; i < pass->rt_count; ++i) {
                    uint32_t wm = gfx_ctx.rt_written[i] & live & ~warp.discard_mask;
                    for (uint8_t l = 0; l < 4u; ++l) {
                        if ((wm >> l) & 1u) {
                            size_t idx = static_cast<size_t>(qy + ((l >> 1) & 1u)) * w + (qx + (l & 1u));
                            fb_color[i][idx] = gfx_ctx.rt_color[i][l];
                        }
                    }
                }
                if (!fb_depth.empty() && pass->ds.depth_write_enable) {
                    uint32_t zm = gfx_ctx.frag_zs_emitted & live & ~warp.discard_mask;
                    for (uint8_t l = 0; l < 4u; ++l) {
                        if ((zm >> l) & 1u) {
                            size_t idx = static_cast<size_t>(qy + ((l >> 1) & 1u)) * w + (qx + (l & 1u));
                            fb_depth[idx] = gfx_ctx.frag_depth[l];
                        }
                    }
                }
            }
        }
    }

    auto to_u8 = [](float v) -> uint8_t {
        if (v <= 0.0f) return 0u;
        if (v >= 1.0f) return 255u;
        return static_cast<uint8_t>(std::lround(v * 255.0f));
    };

    for (uint32_t i = 0; i < pass->rt_count; ++i) {
        const vulkend_color_rt_t &rt = pass->rts[i];
        if (rt.store_op != VK_ATTACHMENT_STORE_OP_STORE || rt.guest_va == 0) continue;
        const uint32_t bpp = rt_fmts[i].bytes_per_block;
        if (bpp != 4u) continue;
        const uint32_t tight_stride = w * bpp;
        std::vector<uint8_t> linear(static_cast<size_t>(tight_stride) * h, 0u);
        for (size_t p = 0; p < npix; ++p) {
            linear[p * 4u + 0u] = to_u8(fb_color[i][p].x);
            linear[p * 4u + 1u] = to_u8(fb_color[i][p].y);
            linear[p * 4u + 2u] = to_u8(fb_color[i][p].z);
            linear[p * 4u + 3u] = to_u8(fb_color[i][p].w);
        }
        if (rt.block_format == VULKEND_BLOCK_AFBC || rt.block_format == VULKEND_BLOCK_AFBC_TILED) {
            vulkend_afbc_desc_t d = rt.afbc_desc;
            d.width = w; d.height = h; d.bpp = bpp;
            if (rt.block_format == VULKEND_BLOCK_AFBC_TILED) d.tiled_headers = true;
            size_t total = 0;
            if (vulkend_afbc_calc_layout(&d, nullptr, nullptr, &total) != VULKEND_FAULT_NONE) return -1;
            std::vector<uint8_t> enc(total, 0u);
            if (vulkend_afbc_encode(&d, linear.data(), tight_stride, enc.data(), enc.size()) != VULKEND_FAULT_NONE) {
                return -1;
            }
            if (!vulkend_mem_write(mem, pass->as_nr, rt.guest_va, enc.data(), enc.size()).ok) return -1;
        } else if (rt.block_format == VULKEND_BLOCK_TILED_U_INTERLEAVED) {
            uint32_t tx = (w + 15u) / 16u, ty = (h + 15u) / 16u;
            std::vector<uint8_t> tiled(static_cast<size_t>(tx) * ty * 256u * bpp, 0u);
            if (vulkend_morton_retile(linear.data(), linear.size(), tiled.data(), tiled.size(),
                                      w, h, bpp, tight_stride) != VULKEND_FAULT_NONE) {
                return -1;
            }
            if (!vulkend_mem_write(mem, pass->as_nr, rt.guest_va, tiled.data(), tiled.size()).ok) return -1;
        } else {
            uint32_t stride = rt.row_stride ? rt.row_stride : tight_stride;
            for (uint32_t y = 0; y < h; ++y) {
                if (!vulkend_mem_write(mem, pass->as_nr, rt.guest_va + static_cast<uint64_t>(y) * stride,
                                       linear.data() + static_cast<size_t>(y) * tight_stride,
                                       tight_stride).ok) {
                    return -1;
                }
            }
        }
    }
    if (!fb_depth.empty() && pass->ds.depth_store_op == VK_ATTACHMENT_STORE_OP_STORE &&
        pass->ds.guest_va != 0 && pass->ds.block_format == VULKEND_BLOCK_LINEAR) {
        const uint32_t tight_stride = w * 4u;
        const uint32_t stride = pass->ds.row_stride ? pass->ds.row_stride : tight_stride;
        for (uint32_t y = 0; y < h; ++y) {
            if (!vulkend_mem_write(mem, pass->as_nr, pass->ds.guest_va + static_cast<uint64_t>(y) * stride,
                                   &fb_depth[static_cast<size_t>(y) * w], tight_stride).ok) {
                return -1;
            }
        }
    }
    return 0;
}

vulkend_shader_provider_ops_t nterp_make_vulkend_provider_ops() noexcept {
    vulkend_shader_provider_ops_t ops{};
    ops.name = "nterp_direct";
    ops.translate_to_spirv = nullptr;
    ops.free_spirv = nullptr;
    ops.execute_direct = adapter_execute_direct_cb;
    ops.execute_graphics_direct = adapter_execute_graphics_direct_cb;
    return ops;
}

} // namespace nterp

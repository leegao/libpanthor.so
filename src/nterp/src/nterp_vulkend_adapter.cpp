#include "nterp/nterp_vulkend_adapter.h"
#include "nterp/nterp_alu.h"
#include "nterp/nterp_control_flow.h"
#include "nterp/nterp_mem.h"
#include "nterp/nterp_scoreboard.h"
#include "nterp/nterp_softfloat.h"
#include "nterp/nterp_warp.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace nterp {

namespace {

static bool str_eq(const char *a, const char *b) noexcept {
    return a && b && std::strcmp(a, b) == 0;
}

static bool str_contains(const char *hay, const char *needle) noexcept {
    return hay && needle && std::strstr(hay, needle) != nullptr;
}

static uint32_t read_u32_le(const uint8_t *p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static uint64_t read_u64_le(const uint8_t *p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static bool exec_warp_insn(NterpWarpState &warp,
                           NterpReconvStack &reconv,
                           NterpScoreboard &sb,
                           const NterpInsn &insn,
                           const vulkend_dispatch_ctx_t *dispatch,
                           uint64_t code_bytes,
                           NterpFault *out_fault) noexcept {
    const NterpOpMeta &meta = kNterpOpMeta[insn.opcode];
    const uint8_t nlanes = warp.num_lanes;
    const uint32_t active = warp.active_mask;
    const uint32_t non_helper = nterp_non_helper_mask(warp);

    if (insn.sem_class == NTERP_SEM_NOP) {
        warp.pc += 8u;
        return true;
    }

    if (insn.sem_class == NTERP_SEM_SYNC) {
        sb.wait(warp, 0xFFu);
        warp.pc += 8u;
        return true;
    }

    if (insn.sem_class == NTERP_SEM_CONTROL_FLOW) {
        if (str_contains(meta.name, "BRANCH")) {
            uint32_t cond_vals[kNterpMaxLanes] = {};
            for (uint8_t l = 0; l < nlanes; ++l) {
                if (((active >> l) & 1u) == 0) continue;
                cond_vals[l] = nterp_read_src32(warp, l, insn.src[0], insn.fau_page);
            }
            int32_t rel = static_cast<int32_t>(insn.imm32);
            NterpBranchMode bmode = str_contains(meta.name, "BRANCHZ") ? NterpBranchMode::BRANCHZ
                                                                      : NterpBranchMode::BRANCHNZ;
            NterpFault f = NTERP_FAULT_NONE;
            NterpCfStatus cf = nterp_exec_branch(warp, reconv, bmode, rel, warp.pc + 8u, cond_vals, &f);
            if (cf == NterpCfStatus::FAULT && f != NTERP_FAULT_NONE) {
                if (out_fault) *out_fault = f;
                return false;
            }
            return true;
        }
        warp.pc += 8u;
        return true;
    }

    if (insn.sem_class == NTERP_SEM_MEMORY) {
        const bool is_store = str_contains(meta.name, "STORE") || str_contains(meta.name, "ST_");
        const bool is_64 = str_contains(meta.variant, "i64") || str_contains(meta.variant, "64");
        const size_t xfer_bytes = is_64 ? 8u : 4u;
        const int32_t byte_off = static_cast<int32_t>(insn.imm32);

        for (uint8_t l = 0; l < nlanes; ++l) {
            uint32_t mask = is_store ? non_helper : active;
            if (((mask >> l) & 1u) == 0) continue;

            uint64_t base_va = 0;
            if (insn.num_srcs > 0 && insn.src[0] < 63u) {
                base_va = nterp_read_src64(warp, l, insn.src[0], insn.fau_page);
            } else if (dispatch->ssbo_count > 0) {
                base_va = dispatch->ssbo_vas[0];
            }
            uint64_t lane_va = static_cast<uint64_t>(
                static_cast<int64_t>(base_va) +
                static_cast<int64_t>(warp.gpr[l][60]) * static_cast<int64_t>(xfer_bytes) +
                static_cast<int64_t>(byte_off));

            if (is_store) {
                uint8_t src_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                uint64_t val64 = static_cast<uint64_t>(warp.gpr[l][src_reg]) |
                                 (is_64 && src_reg + 1u < 64u
                                      ? (static_cast<uint64_t>(warp.gpr[l][src_reg + 1u]) << 32)
                                      : 0ULL);
                vulkend_mem_status_t st = vulkend_mem_write(dispatch->mem, dispatch->as_nr,
                                                            lane_va, &val64, xfer_bytes);
                if (!st.ok) {
                    if (out_fault) {
                        *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                         ? NTERP_FAULT_MMU_PERMISSION
                                         : NTERP_FAULT_MMU_TRANSLATION;
                    }
                    return false;
                }
            } else {
                uint64_t val64 = 0;
                vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                           lane_va, &val64, xfer_bytes,
                                                           VULKEND_ACCESS_READ);
                if (!st.ok) {
                    if (out_fault) {
                        *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                         ? NTERP_FAULT_MMU_PERMISSION
                                         : NTERP_FAULT_MMU_TRANSLATION;
                    }
                    return false;
                }
                uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                if (dst_reg < 64u) {
                    if (is_64) {
                        nterp_stage_c_write64(warp, l, dst_reg, val64);
                    } else {
                        nterp_stage_c_write32(warp, l, dst_reg, static_cast<uint32_t>(val64),
                                              static_cast<NterpDestKind>(insn.dest_kind),
                                              insn.dest_width);
                    }
                }
            }
        }
        warp.pc += 8u;
        return true;
    }

    /* ALU / CVT / SWAR / Bitwise / Shift / FP / Sel */
    for (uint8_t l = 0; l < nlanes; ++l) {
        if (((active >> l) & 1u) == 0) continue;

        uint32_t s0 = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0u;
        uint32_t imm_val = (kNterpOpMeta[insn.opcode].imm_w > 0) ? insn.imm32 : static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
        uint32_t s1 = (insn.num_srcs >= 2u) ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page) : imm_val;
        uint32_t s2 = (insn.num_srcs >= 3u) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
        uint32_t res = s0;

        if (str_eq(meta.name, "MOV")) {
            res = (insn.num_srcs >= 1u) ? s0 : insn.imm32;
        } else if (insn.sem_class == NTERP_SEM_ALU_INT) {
            if (str_contains(meta.name, "SUB")) {
                res = s0 - s1;
            } else if (str_contains(meta.name, "MUL")) {
                res = s0 * s1;
            } else {
                res = s0 + s1;
            }
        } else if (insn.sem_class == NTERP_SEM_ALU_BITWISE) {
            if (str_contains(meta.name, "AND")) {
                res = s0 & s1;
            } else if (str_contains(meta.name, "XOR")) {
                res = s0 ^ s1;
            } else if (str_contains(meta.name, "OR")) {
                res = s0 | s1;
            } else {
                res = ~s0;
            }
        } else if (insn.sem_class == NTERP_SEM_ALU_SHIFT) {
            if (str_contains(meta.name, "ARSHIFT")) {
                res = alu_arshift_i32(s0, s1, true);
            } else if (str_contains(meta.name, "RSHIFT")) {
                res = alu_rshift_i32(s0, s1, true);
            } else {
                res = alu_lshift_i32(s0, s1, true);
            }
        } else if (insn.sem_class == NTERP_SEM_ALU_SWAR) {
            bool is_v4 = str_contains(meta.variant, "v4") || str_contains(meta.variant, "i8");
            if (str_contains(meta.name, "SUB")) {
                res = is_v4 ? alu_isub_v4i8(s0, s1) : alu_isub_v2i16(s0, s1);
            } else {
                res = is_v4 ? alu_iadd_v4i8(s0, s1) : alu_iadd_v2i16(s0, s1);
            }
        } else if (insn.sem_class == NTERP_SEM_ALU_SEL) {
            res = alu_mux_i32(s0, s1, s2, static_cast<NterpMuxf>(insn.cmpf_muxf & 3u));
        } else if (insn.sem_class == NTERP_SEM_ALU_FP) {
            bool ftz_in = (insn.flags & 1u) != 0;
            bool ftz_out = (insn.flags & 2u) != 0;
            uint32_t a = ftz_in ? sf32_ftz(s0) : s0;
            uint32_t b = ftz_in ? sf32_ftz(s1) : s1;
            uint32_t c = ftz_in ? sf32_ftz(s2) : s2;
            if (str_contains(meta.name, "FMA")) {
                res = sf32_fma_rscale(a, b, c, 0);
            } else if (str_contains(meta.name, "FMUL")) {
                res = sf32_fma_rscale(a, b, 0u, 0);
            } else if (str_contains(meta.name, "FMIN")) {
                res = sf32_min(a, b);
            } else if (str_contains(meta.name, "FMAX")) {
                res = sf32_max(a, b);
            } else {
                res = sf32_fadd_rscale(a, b, 0);
            }
            if (ftz_out) res = sf32_ftz(res);
        }

        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        if (dst_reg < 64u) {
            uint8_t dw = (meta.dest_width_w > 0) ? insn.dest_width : 3u;
            if (insn.sem_class != NTERP_SEM_ALU_FP && insn.dest_kind == NTERP_DEST_FULL32) dw = 3u;
            nterp_stage_c_write32(warp, l, dst_reg, res,
                                  static_cast<NterpDestKind>(insn.dest_kind), dw);
        }
    }

    warp.pc += 8u;
    (void)code_bytes;
    return true;
}

static int adapter_execute_direct_cb(void *ctx, const struct vulkend_dispatch_ctx *dispatch) {
    auto *adapter = static_cast<NterpVulkendAdapter *>(ctx);
    if (!adapter) return -1;
    return adapter->execute_dispatch(dispatch);
}

} // namespace

int NterpVulkendAdapter::execute_dispatch(const vulkend_dispatch_ctx_t *dispatch) noexcept {
    last_fault = NTERP_FAULT_NONE;
    last_fault_pc = 0;

    if (!dispatch || !dispatch->code || dispatch->code_bytes < 8u ||
        (dispatch->code_bytes % 8u) != 0u || !dispatch->mem) {
        last_fault = NTERP_FAULT_DATA_INVALID;
        return -1;
    }

    const uint8_t arch = static_cast<uint8_t>(std::clamp<uint32_t>(dispatch->gpu_arch, 9u, 14u));
    const size_t num_insns = dispatch->code_bytes / 8u;
    std::vector<NterpInsn> decoded(num_insns);

    for (size_t i = 0; i < num_insns; ++i) {
        uint64_t raw = read_u64_le(dispatch->code + i * 8u);
        NterpFault f = nterp_decode(raw, arch, &decoded[i]);
        if (f != NTERP_FAULT_NONE) {
            last_fault = f;
            last_fault_pc = i * 8u;
            return -1;
        }
    }

    const uint32_t wgx = std::max<uint32_t>(dispatch->wg_count[0], 1u);
    const uint32_t wgy = std::max<uint32_t>(dispatch->wg_count[1], 1u);
    const uint32_t wgz = std::max<uint32_t>(dispatch->wg_count[2], 1u);
    const uint32_t lsx = std::max<uint32_t>(dispatch->wg_size[0], 1u);
    const uint32_t lsy = std::max<uint32_t>(dispatch->wg_size[1], 1u);
    const uint32_t lsz = std::max<uint32_t>(dispatch->wg_size[2], 1u);
    const uint32_t total_local = lsx * lsy * lsz;
    const uint8_t warp_width = (arch >= 14u) ? 32u : 16u;
    const uint32_t warps_per_wg = (total_local + warp_width - 1u) / warp_width;

    for (uint32_t wz = 0; wz < wgz; ++wz) {
        for (uint32_t wy = 0; wy < wgy; ++wy) {
            for (uint32_t wx = 0; wx < wgx; ++wx) {
                for (uint32_t widx = 0; widx < warps_per_wg; ++widx) {
                    NterpWarpState warp{};
                    warp.init(arch, warp_width);
                    const uint32_t lane_base = widx * warp_width;
                    uint32_t active_mask = 0;
                    for (uint8_t l = 0; l < warp_width; ++l) {
                        uint32_t lid = lane_base + l;
                        if (lid >= total_local) break;
                        active_mask |= (1u << l);
                        uint32_t lx = lid % lsx;
                        uint32_t ly = (lid / lsx) % lsy;
                        uint32_t lz = lid / (lsx * lsy);
                        uint32_t gid = ((wz * wgy + wy) * wgx + wx) * total_local + lid;

                        warp.gpr[l][56] = lid;
                        warp.gpr[l][57] = wx;
                        warp.gpr[l][58] = wy;
                        warp.gpr[l][59] = wz;
                        warp.gpr[l][60] = gid;
                        warp.gpr[l][61] = lx;
                        warp.gpr[l][62] = ly;
                        warp.gpr[l][63] = lz;

                        if (dispatch->ssbo_count >= 1u) {
                            warp.gpr[l][0] = static_cast<uint32_t>(dispatch->ssbo_vas[0] & 0xFFFFFFFFu);
                            warp.gpr[l][1] = static_cast<uint32_t>(dispatch->ssbo_vas[0] >> 32);
                        }
                        if (dispatch->ssbo_count >= 2u) {
                            warp.gpr[l][2] = static_cast<uint32_t>(dispatch->ssbo_vas[1] & 0xFFFFFFFFu);
                            warp.gpr[l][3] = static_cast<uint32_t>(dispatch->ssbo_vas[1] >> 32);
                        }
                    }
                    warp.active_mask = active_mask;

                    if (dispatch->fau_words && dispatch->fau_word_count > 0) {
                        uint32_t copy_n = std::min<uint32_t>(dispatch->fau_word_count, kNterpFauWords);
                        std::memcpy(warp.fau_uniforms, dispatch->fau_words, copy_n * sizeof(uint32_t));
                    }

                    NterpReconvStack reconv{};
                    NterpScoreboard sb{};
                    sb.reset();

                    uint32_t step = 0;
                    constexpr uint32_t kMaxSteps = 65536u;
                    while (warp.pc < dispatch->code_bytes && warp.active_mask != 0u && step < kMaxSteps) {
                        if ((warp.pc & 7u) != 0u) {
                            last_fault = NTERP_FAULT_INSTR_INVALID_PC;
                            last_fault_pc = warp.pc;
                            return -1;
                        }
                        const NterpInsn &insn = decoded[warp.pc / 8u];
                        NterpFault f = NTERP_FAULT_NONE;
                        if (!exec_warp_insn(warp, reconv, sb, insn, dispatch,
                                            dispatch->code_bytes, &f)) {
                            last_fault = f;
                            last_fault_pc = warp.pc;
                            return -1;
                        }
                        instructions_executed++;
                        step++;
                        if (insn.flow == 8u || insn.flow == 15u) {
                            break;
                        }
                    }
                    warps_executed++;
                }
            }
        }
    }

    dispatches_executed++;
    (void)read_u32_le;
    return 0;
}

vulkend_shader_provider_ops_t nterp_make_vulkend_provider_ops() noexcept {
    vulkend_shader_provider_ops_t ops{};
    ops.name = "nterp_direct";
    ops.translate_to_spirv = nullptr;
    ops.free_spirv = nullptr;
    ops.execute_direct = adapter_execute_direct_cb;
    return ops;
}

} // namespace nterp

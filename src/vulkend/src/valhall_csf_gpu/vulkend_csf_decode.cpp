#include <cstdio>
#include <cstdlib>
#include "vulkend_csf_internal.h"
#include "vulkend_csf_v10_v14_gen.h"

#include <algorithm>
#include <cstring>

namespace vulkend::gpu {

namespace {

inline uint64_t reg_u64(const uint32_t *regs, uint32_t reg_count, uint32_t idx) {
    if (idx + 1u >= reg_count) return 0;
    return static_cast<uint64_t>(regs[idx]) | (static_cast<uint64_t>(regs[idx + 1u]) << 32);
}

/*
 * Valhall instruction flow control sits in bits [62:59] on v9..v13.
 * Flow value 0xF encodes END (terminal thread exit). If a forward BRANCH/JUMP
 * targets a PC beyond a non-dominant END, we continue scanning up to max_branch_pc
 * so shaders with multiple exit blocks are never truncated (fixing P0-06).
 */
constexpr uint32_t kValhallFlowEnd = 0xFu;

template <typename SpdT>
void fill_spd_fields(const SpdT &raw, uint64_t spd_va, DecodedShaderProgram *out) {
    out->spd_va = spd_va;
    out->binary_va = raw.binary;
    out->stage = raw.stage;
    out->preload_mask = raw.preload;
    out->ftz_mode = raw.flush_to_zero_mode;
    out->suppress_nan = raw.suppress_nan;
    out->suppress_inf = raw.suppress_inf;
}

template <typename TsdT>
void fill_tsd_fields(const TsdT &raw, uint64_t tsd_va, DecodedThreadStorage *out) {
    out->tsd_va = tsd_va;
    out->tls_size_bytes = (raw.tls_size > 0u && raw.tls_size < 27u) ? (16u << raw.tls_size) : 0u;
    out->wls_size_bytes = raw.wls_size_scale ? (raw.wls_size_base << raw.wls_size_scale) : 0u;
    out->tls_alloc_va = raw.tls_base_pointer;
    out->wls_alloc_va = raw.wls_base_pointer;
}

} // namespace

bool scan_valhall_shader_binary(struct vulkend_mem *mem,
                                uint32_t gpu_arch,
                                uint32_t as_nr,
                                uint64_t binary_va,
                                size_t max_scan_bytes,
                                std::vector<uint8_t> *out_code,
                                vulkend_fault_cb_t fault_cb,
                                void *fault_user) {
    (void)gpu_arch;
    if (!out_code) return false;
    out_code->clear();

    if (binary_va == 0 || (binary_va & 7ULL) != 0) {
        raise_fault(mem, fault_cb, fault_user, VULKEND_FAULT_DATA_INVALID,
                    VULKEND_FAULT_ACCESS_EXEC, as_nr, 3, binary_va, 0, 0,
                    "Shader binary VA is zero or not 8-byte aligned");
        return false;
    }

    /* max_scan_bytes == 0 means unlimited: scan until unmapped memory or FLOW_END past all forward branches. */
    const size_t max_insns = max_scan_bytes ? (max_scan_bytes / 8u) : 0u;
    size_t max_target_idx = 0;
    bool seen_end = false;

    for (size_t idx = 0; !max_insns || idx < max_insns; ++idx) {
        uint64_t insn = 0;
        uint64_t pc = binary_va + idx * 8ULL;
        vulkend_mem_status_t st =
            vulkend_mem_read(mem, as_nr, pc, &insn, sizeof(insn), VULKEND_ACCESS_EXEC);
        if (!st.ok) {
            return false;
        }


        const uint8_t *bytes = reinterpret_cast<const uint8_t *>(&insn);
        out_code->insert(out_code->end(), bytes, bytes + sizeof(insn));

        uint32_t flow = static_cast<uint32_t>((insn >> 59) & 0xFu);
        if (flow == kValhallFlowEnd) {
            seen_end = true;
        }
        /* Detect Valhall BRANCH / BRANCHZ relative offsets (v9..v14:
         * mask 0x01ffc00000000000 == value 0x001fc00000000000, signed 27-bit imm in [34:8]). */
        bool is_uncond_back_branch = false;
        if ((insn & 0x01ffc00000000000ULL) == 0x001fc00000000000ULL) {
            int32_t rel_words = static_cast<int32_t>((insn >> 8) & 0x07FFFFFFu);
            if (rel_words & 0x04000000) {
                rel_words |= static_cast<int32_t>(0xF8000000u);
            }
            if (rel_words > 0) {
                size_t target = idx + static_cast<size_t>(rel_words) + 1u;
                if ((!max_insns || target < max_insns) && target > max_target_idx) {
                    max_target_idx = target;
                }
            } else if (rel_words < 0 && (insn & 0xFFu) == 0xC0u) {
                /* Unconditional loop back-edge (BRANCHZ #0, neg_offset). */
                is_uncond_back_branch = true;
            }
        }

        if ((flow == kValhallFlowEnd || (seen_end && is_uncond_back_branch)) && idx >= max_target_idx) {
            return true;
        }
    }

    if (max_insns) {
        std::fprintf(stderr,
                     "[vulkend:csf_decode] WARN: shader at 0x%llx truncated at %zu bytes (max_target_pc=0x%zx)\n",
                     static_cast<unsigned long long>(binary_va),
                     out_code->size(),
                     max_target_idx * 8u);
    }
    return !out_code->empty();
}

bool decode_compute_job(struct vulkend_mem *mem,
                        uint32_t gpu_arch,
                        uint32_t as_nr,
                        uint8_t opcode,
                        const uint32_t *regs,
                        uint32_t reg_count,
                        DecodedComputeJob *out_job,
                        vulkend_fault_cb_t fault_cb,
                        void *fault_user) {
    if (!mem || !regs || reg_count < 48 || !out_job) {
        return false;
    }

    *out_job = DecodedComputeJob{};
    out_job->gpu_arch = gpu_arch;
    out_job->as_nr = as_nr;
    out_job->is_indirect = (opcode == 0x2Cu);

    /*
     * Mali CSF compute staging register convention (v10..v14):
     *   r0..r31  : compute arguments / FAU / workgroup size / indirect args
     *   r32..r39 : wg_count (x, y, z) or indirect buffer VA, task axis/increment
     *   r40:41   : Shader Program Descriptor (SPD) VA
     *   r42:43   : Thread Storage Descriptor (TSD) VA
     *   r44:45   : FAU buffer VA
     *   r46:47   : Shader Resource Table (SRDT) VA + table count in r48[15:0]
     */
    if (out_job->is_indirect) {
        uint64_t indirect_va = reg_u64(regs, reg_count, 32);
        if (indirect_va == 0 || (indirect_va & 3ULL) != 0) {
            raise_fault(mem, fault_cb, fault_user, VULKEND_FAULT_DATA_INVALID,
                        VULKEND_FAULT_ACCESS_READ, as_nr, 3, indirect_va, 0, 0,
                        "RUN_COMPUTE_INDIRECT buffer VA is null or misaligned");
            return false;
        }
        uint32_t wg_xyz[3] = {0, 0, 0};
        vulkend_mem_status_t st =
            vulkend_mem_read(mem, as_nr, indirect_va, wg_xyz, sizeof(wg_xyz), VULKEND_ACCESS_READ);
        if (!st.ok) return false;
        out_job->wg_count[0] = wg_xyz[0];
        out_job->wg_count[1] = wg_xyz[1];
        out_job->wg_count[2] = wg_xyz[2];
    } else {
        out_job->wg_count[0] = std::max(1u, regs[32]);
        out_job->wg_count[1] = std::max(1u, regs[33]);
        out_job->wg_count[2] = std::max(1u, regs[34]);
    }

    out_job->wg_size[0] = std::max(1u, regs[36] ? regs[36] : 1u);
    out_job->wg_size[1] = std::max(1u, regs[37] ? regs[37] : 1u);
    out_job->wg_size[2] = std::max(1u, regs[38] ? regs[38] : 1u);

    uint64_t spd_va = reg_u64(regs, reg_count, 40);
    uint64_t tsd_va = reg_u64(regs, reg_count, 42);
    uint64_t fau_va = reg_u64(regs, reg_count, 44);
    uint64_t srdt_va = reg_u64(regs, reg_count, 46);
    out_job->srdt_va = srdt_va;
    uint32_t fau_words = (reg_count > 48 && regs[48] > 0) ? regs[48] : 64u;
    uint32_t srt_table_count = (reg_count > 49 && regs[49] > 0) ? regs[49] : 1u;

    if (spd_va == 0 || (spd_va & 31ULL) != 0) {
        raise_fault(mem, fault_cb, fault_user, VULKEND_FAULT_DATA_INVALID,
                    VULKEND_FAULT_ACCESS_READ, as_nr, 3, spd_va, 0, 0,
                    "ShaderProgram descriptor VA is null or not 32B aligned");
        return false;
    }

    auto dbg_fail = [&](const char *step, uint64_t va) -> bool {
        if (const char *de = std::getenv("PANTHOR_EXEC_DEBUG"); de && std::atoi(de) >= 2) {
            std::fprintf(stderr, "[vulkend] decode_compute_job FAIL step=%s as=%u va=0x%llx\n",
                         step, as_nr, (unsigned long long)va);
        }
        return false;
    };
    uint32_t spd_words[8] = {};
    if (!vulkend_mem_read(mem, as_nr, spd_va, spd_words, sizeof(spd_words), VULKEND_ACCESS_READ).ok) {
        return dbg_fail("read_spd", spd_va);
    }

    switch (gpu_arch) {
    case 10:
        fill_spd_fields(vulkend::csf::v10::ShaderProgram::unpack(spd_words), spd_va, &out_job->spd);
        break;
    case 12:
        fill_spd_fields(vulkend::csf::v12::ShaderProgram::unpack(spd_words), spd_va, &out_job->spd);
        break;
    case 13:
        fill_spd_fields(vulkend::csf::v13::ShaderProgram::unpack(spd_words), spd_va, &out_job->spd);
        break;
    case 14:
        fill_spd_fields(vulkend::csf::v14::ShaderProgram::unpack(spd_words), spd_va, &out_job->spd);
        break;
    case 11:
    default:
        fill_spd_fields(vulkend::csf::v11::ShaderProgram::unpack(spd_words), spd_va, &out_job->spd);
        break;
    }

    if (!scan_valhall_shader_binary(mem, gpu_arch, as_nr, out_job->spd.binary_va,
                                    0u, &out_job->spd.code, fault_cb, fault_user)) {
        return dbg_fail("scan_binary", out_job->spd.binary_va);
    }
    out_job->spd.code_hash = vulkend_hash_code(out_job->spd.code.data(), out_job->spd.code.size());

    if (tsd_va != 0) {
        if ((tsd_va & 63ULL) != 0) {
            raise_fault(mem, fault_cb, fault_user, VULKEND_FAULT_DATA_INVALID,
                        VULKEND_FAULT_ACCESS_READ, as_nr, 3, tsd_va, 0, 0,
                        "ThreadStorage descriptor VA is not 64B aligned");
            return false;
        }
        uint32_t tsd_words[8] = {};
        if (!vulkend_mem_read(mem, as_nr, tsd_va, tsd_words, sizeof(tsd_words), VULKEND_ACCESS_READ).ok) {
            return dbg_fail("read_tsd", tsd_va);
        }
        switch (gpu_arch) {
        case 10:
            fill_tsd_fields(vulkend::csf::v10::LocalStorage::unpack(tsd_words), tsd_va, &out_job->tsd);
            break;
        case 12:
            fill_tsd_fields(vulkend::csf::v12::LocalStorage::unpack(tsd_words), tsd_va, &out_job->tsd);
            break;
        case 13:
            fill_tsd_fields(vulkend::csf::v13::LocalStorage::unpack(tsd_words), tsd_va, &out_job->tsd);
            break;
        case 14:
            fill_tsd_fields(vulkend::csf::v14::LocalStorage::unpack(tsd_words), tsd_va, &out_job->tsd);
            break;
        case 11:
        default:
            fill_tsd_fields(vulkend::csf::v11::LocalStorage::unpack(tsd_words), tsd_va, &out_job->tsd);
            break;
        }
    }

    if (fau_va != 0) {
        if (!decode_fau_block(mem, as_nr, fau_va, fau_words, &out_job->fau, fault_cb, fault_user)) {
            return dbg_fail("decode_fau", fau_va);
        }
    }

    if (srdt_va != 0) {
        if (!decode_srt_tables(mem, gpu_arch, as_nr, srdt_va, srt_table_count,
                               &out_job->srt_tables, fault_cb, fault_user)) {
            return dbg_fail("decode_srt", srdt_va);
        }
    }

    /* Optional Pilot Shader Program Descriptor (r50:51) for VULKEND_STAGE_PILOT (SRT -> FAU). */
    if (reg_count >= 52u) {
        uint64_t pilot_spd_va = reg_u64(regs, reg_count, 50);
        if (pilot_spd_va != 0) {
            if ((pilot_spd_va & 31ULL) != 0) {
                raise_fault(mem, fault_cb, fault_user, VULKEND_FAULT_DATA_INVALID,
                            VULKEND_FAULT_ACCESS_READ, as_nr, 3, pilot_spd_va, 0, 0,
                            "Pilot ShaderProgram descriptor VA is not 32B aligned");
                return false;
            }
            uint32_t pwords[8] = {};
            if (!vulkend_mem_read(mem, as_nr, pilot_spd_va, pwords, sizeof(pwords),
                                  VULKEND_ACCESS_READ).ok) {
                return false;
            }
            switch (gpu_arch) {
            case 10:
                fill_spd_fields(vulkend::csf::v10::ShaderProgram::unpack(pwords), pilot_spd_va, &out_job->pilot_spd);
                break;
            case 12:
                fill_spd_fields(vulkend::csf::v12::ShaderProgram::unpack(pwords), pilot_spd_va, &out_job->pilot_spd);
                break;
            case 13:
                fill_spd_fields(vulkend::csf::v13::ShaderProgram::unpack(pwords), pilot_spd_va, &out_job->pilot_spd);
                break;
            case 14:
                fill_spd_fields(vulkend::csf::v14::ShaderProgram::unpack(pwords), pilot_spd_va, &out_job->pilot_spd);
                break;
            case 11:
            default:
                fill_spd_fields(vulkend::csf::v11::ShaderProgram::unpack(pwords), pilot_spd_va, &out_job->pilot_spd);
                break;
            }
            if (!scan_valhall_shader_binary(mem, gpu_arch, as_nr, out_job->pilot_spd.binary_va,
                                            0u, &out_job->pilot_spd.code, fault_cb, fault_user)) {
                return false;
            }
            out_job->pilot_spd.code_hash =
                vulkend_hash_code(out_job->pilot_spd.code.data(), out_job->pilot_spd.code.size());
            out_job->has_pilot = true;
        }
    }

    return true;
}

static bool decode_stage_spd(struct vulkend_mem *mem,
                             uint32_t gpu_arch,
                             uint32_t as_nr,
                             uint64_t spd_va,
                             DecodedShaderProgram *out_spd,
                             vulkend_fault_cb_t fault_cb,
                             void *fault_user) {
    if (spd_va == 0) return true;
    if ((spd_va & 31ULL) != 0) {
        raise_fault(mem, fault_cb, fault_user, VULKEND_FAULT_DATA_INVALID,
                    VULKEND_FAULT_ACCESS_READ, as_nr, 3, spd_va, 0, 0,
                    "RUN_IDVS2 ShaderProgram descriptor VA is not 32B aligned");
        return false;
    }
    uint32_t words[8] = {};
    if (!vulkend_mem_read(mem, as_nr, spd_va, words, sizeof(words), VULKEND_ACCESS_READ).ok) {
        return false;
    }
    switch (gpu_arch) {
    case 10: fill_spd_fields(vulkend::csf::v10::ShaderProgram::unpack(words), spd_va, out_spd); break;
    case 11: fill_spd_fields(vulkend::csf::v11::ShaderProgram::unpack(words), spd_va, out_spd); break;
    case 13: fill_spd_fields(vulkend::csf::v13::ShaderProgram::unpack(words), spd_va, out_spd); break;
    case 14: fill_spd_fields(vulkend::csf::v14::ShaderProgram::unpack(words), spd_va, out_spd); break;
    case 12:
    default: fill_spd_fields(vulkend::csf::v12::ShaderProgram::unpack(words), spd_va, out_spd); break;
    }
    if (!scan_valhall_shader_binary(mem, gpu_arch, as_nr, out_spd->binary_va,
                                    0u, &out_spd->code, fault_cb, fault_user)) {
        return false;
    }
    out_spd->code_hash = vulkend_hash_code(out_spd->code.data(), out_spd->code.size());
    return true;
}

bool decode_idvs2_job(struct vulkend_mem *mem,
                      uint32_t gpu_arch,
                      uint32_t as_nr,
                      const uint32_t *regs,
                      uint32_t reg_count,
                      DecodedIdvs2Job *out_job,
                      vulkend_fault_cb_t fault_cb,
                      void *fault_user) {
    if (!mem || !regs || reg_count < 48u || !out_job) return false;
    *out_job = DecodedIdvs2Job{};
    out_job->gpu_arch = (gpu_arch >= 12u) ? gpu_arch : 12u;
    out_job->as_nr = as_nr;
    out_job->vertex_count = regs[32];
    out_job->instance_count = std::max(1u, regs[33]);
    uint64_t pos_va  = reg_u64(regs, reg_count, 40);
    uint64_t vary_va = reg_u64(regs, reg_count, 42);
    uint64_t frag_va = reg_u64(regs, reg_count, 44);
    out_job->fbd_va  = reg_u64(regs, reg_count, 46);

    if (pos_va == 0) {
        raise_fault(mem, fault_cb, fault_user, VULKEND_FAULT_DATA_INVALID,
                    VULKEND_FAULT_ACCESS_READ, as_nr, 3, 0, 0, 0,
                    "RUN_IDVS2 position SPD VA is null");
        return false;
    }
    if (!decode_stage_spd(mem, out_job->gpu_arch, as_nr, pos_va, &out_job->pos_spd, fault_cb, fault_user)) {
        return false;
    }
    if (!decode_stage_spd(mem, out_job->gpu_arch, as_nr, vary_va, &out_job->vary_spd, fault_cb, fault_user)) {
        return false;
    }
    if (!decode_stage_spd(mem, out_job->gpu_arch, as_nr, frag_va, &out_job->frag_spd, fault_cb, fault_user)) {
        return false;
    }
    return true;
}

bool decode_fragment2_job(struct vulkend_mem *mem,
                          uint32_t gpu_arch,
                          uint32_t as_nr,
                          const uint32_t *regs,
                          uint32_t reg_count,
                          DecodedFragment2Job *out_job,
                          vulkend_fault_cb_t fault_cb,
                          void *fault_user) {
    if (!mem || !regs || reg_count < 42u || !out_job) return false;
    *out_job = DecodedFragment2Job{};
    out_job->gpu_arch = (gpu_arch >= 14u) ? gpu_arch : 14u;
    out_job->as_nr = as_nr;
    uint64_t fbd_va = reg_u64(regs, reg_count, 40) & ~0x3FULL;
    out_job->fbd_va = fbd_va;
    if (fbd_va == 0) {
        raise_fault(mem, fault_cb, fault_user, VULKEND_FAULT_DATA_INVALID,
                    VULKEND_FAULT_ACCESS_READ, as_nr, 3, 0, 0, 0,
                    "RUN_FRAGMENT2 FBD VA is null");
        return false;
    }
    uint32_t fbp_words[16] = {};
    if (!vulkend_mem_read(mem, as_nr, fbd_va, fbp_words, sizeof(fbp_words), VULKEND_ACCESS_READ).ok) {
        return false;
    }
    auto fbp = vulkend::csf::v12::FramebufferParameters::unpack(fbp_words);
    out_job->width = fbp.width + 1u;
    out_job->height = fbp.height + 1u;
    out_job->bound_min_x = fbp.bound_min_x;
    out_job->bound_min_y = fbp.bound_min_y;
    out_job->bound_max_x = fbp.bound_max_x;
    out_job->bound_max_y = fbp.bound_max_y;
    out_job->render_target_count = fbp.render_target_count + 1u;
    out_job->has_zs_crc_ext = fbp.has_zs_crc_extension;
    return true;
}

} // namespace vulkend::gpu

/*
 * Mali CSF MCU Firmware (mali_csffw.bin) Binary Parser, ARMv7-M Thumb-2 Static Lifter
 * & Formal Operational Semantics Implementation (ported from panthor2kbase).
 */

#include "lifted_csffw.h"
#include "mali_emu_log.h"
#include "kbase_stub_config.h"
#include "generated/csffw_genxml_decode.h"

#ifndef CS_OPCODE_RUN_IDVS2
#define CS_OPCODE_RUN_IDVS2 12U
#endif
#ifndef CS_OPCODE_RUN_FRAGMENT2
#define CS_OPCODE_RUN_FRAGMENT2 14U
#endif

static inline const char *csffw_opcode_name_ext(uint32_t opcode) {
    if (opcode == CS_OPCODE_RUN_IDVS2) return "RUN_IDVS2";
    if (opcode == CS_OPCODE_RUN_FRAGMENT2) return "RUN_FRAGMENT2";
    return csffw_opcode_name(opcode);
}

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static bool csffw_is_mapped_va(uint64_t va, size_t len) {
    if (va < 0x10000ULL || len == 0 || (va + len) < va) return false;
    uint64_t p0 = va & ~4095ULL;
    uint64_t p1 = (va + len - 1ULL) & ~4095ULL;
    return msync((void *)(uintptr_t)p0, (size_t)(p1 - p0 + 4096ULL), MS_ASYNC) == 0;
}

static void *csffw_translate_va(const struct csffw_emu_state *st, uint64_t gpu_va, size_t len) {
    if (gpu_va == 0ULL || len == 0) return NULL;
    if (st && st->translate_va_fn) {
        return st->translate_va_fn(gpu_va, len, st->translate_va_user);
    }
    if (!csffw_is_mapped_va(gpu_va, len)) return NULL;
    return (void *)(uintptr_t)gpu_va;
}

static uint32_t read_u32_le(const uint8_t *p) {
    uint32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

bool csffw_parse_binary_file(const char *path, struct csffw_parsed_image *out_img) {
    if (!out_img) return false;
    memset(out_img, 0, sizeof(*out_img));

    const char *cands[] = {
        path,
#ifdef MALI_CSFFW_BIN_DEFAULT
        MALI_CSFFW_BIN_DEFAULT,
#endif
        "kernel/mali_csffw.bin",
        "../kernel/mali_csffw.bin",
        "../../kernel/mali_csffw.bin",
        "../../../kernel/mali_csffw.bin",
        "mali_csffw.bin",
        NULL
    };

    FILE *fp = NULL;
    for (int i = 0; cands[i] != NULL || i == 0; ++i) {
        if (!cands[i] || !cands[i][0]) continue;
        fp = fopen(cands[i], "rb");
        if (fp) break;
    }
    if (!fp) return false;

    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return false; }
    long fsz = ftell(fp);
    if (fsz < 0x43000 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return false; }

    uint8_t *fw = (uint8_t *)malloc((size_t)fsz);
    if (!fw) { fclose(fp); return false; }
    if (fread(fw, 1, (size_t)fsz, fp) != (size_t)fsz) { free(fw); fclose(fp); return false; }
    fclose(fp);

    out_img->file_size = (uint32_t)fsz;
    out_img->magic = read_u32_le(fw + 0);
    out_img->ver_minor = fw[4];
    out_img->ver_major = fw[5];
    out_img->hdr_size = read_u32_le(fw + 16);

    if (out_img->magic != CSFFW_BIN_MAGIC || (out_img->hdr_size != CSFFW_HEADER_SIZE_EXPECTED && out_img->hdr_size != 960U)) {
        free(fw);
        return false;
    }

    uint32_t off = 20;
    while (off + 4 <= out_img->hdr_size) {
        uint32_t hdr_word = read_u32_le(fw + off);
        uint32_t etype = hdr_word & 0xFFU;
        uint32_t esize = (hdr_word >> 8) & 0xFFU;
        if (esize < 4 || off + esize > out_img->hdr_size) break;
        const uint8_t *payload = fw + off + 4;
        if (etype == 0 && out_img->num_iface_sections < 8 && esize >= 24) {
            struct csffw_iface_section *sec = &out_img->iface_sections[out_img->num_iface_sections++];
            sec->flags = read_u32_le(payload + 0);
            sec->va_start = read_u32_le(payload + 4);
            sec->va_end = read_u32_le(payload + 8);
            sec->data_start = read_u32_le(payload + 12);
            sec->data_end = read_u32_le(payload + 16);
        } else if (etype == 7 && esize >= 12) {
            uint32_t f_va_start = read_u32_le(payload + 0);
            uint32_t f_va_end = read_u32_le(payload + 4);
            out_img->func_list_count = (f_va_end - f_va_start) / 8U;
        }
        out_img->num_entries++;
        off += esize;
    }

    out_img->initial_sp = read_u32_le(fw + 0x001124 + 0);
    out_img->reset_handler_va = read_u32_le(fw + 0x001124 + 4);
    out_img->systick_handler_va = read_u32_le(fw + 0x001124 + 15 * 4);
    out_img->irq0_handler_va = read_u32_le(fw + 0x001124 + 16 * 4);

    size_t shared_off = CSFFW_SHARED_IFACE_FILE_OFF;
    for (uint32_t i = 0; i < out_img->num_iface_sections; ++i) {
        if (out_img->iface_sections[i].va_start == CSFFW_SHARED_IFACE_VA &&
            out_img->iface_sections[i].data_start < (uint32_t)fsz) {
            shared_off = out_img->iface_sections[i].data_start;
            break;
        }
    }
    if (shared_off + 0x101C <= (size_t)fsz) {
        out_img->glb_group_num = read_u32_le(fw + shared_off + 0x0010);
        out_img->glb_group_stride = read_u32_le(fw + shared_off + 0x0014);
        out_img->glb_instr_features = read_u32_le(fw + shared_off + 0x001C);
        out_img->csg_stream_num = read_u32_le(fw + shared_off + 0x1014);
        out_img->csg_stream_stride = read_u32_le(fw + shared_off + 0x1018);
    } else {
        out_img->glb_group_num = 8U;
        out_img->glb_group_stride = 0x100U;
        out_img->csg_stream_num = 8U;
        out_img->csg_stream_stride = 0x100U;
    }

    uint32_t seen_emitters[64];
    uint32_t n_seen = 0;
    uint32_t fl_file_off = 0x0011A0U + (CSFFW_FUNC_LIST_VA_START - 0x00410000U);
    for (uint32_t i = 0; i < CSFFW_FUNC_LIST_PAIRS; ++i) {
        uint32_t target_va = read_u32_le(fw + fl_file_off + i * 8U + 4U);
        bool dup = false;
        for (uint32_t j = 0; j < n_seen; ++j) {
            if (seen_emitters[j] == target_va) { dup = true; break; }
        }
        if (!dup && n_seen < 64) seen_emitters[n_seen++] = target_va;
    }
    out_img->unique_tl_emitters = n_seen;

    uint32_t non_null = 0;
    for (uint32_t op = 0; op < CSFFW_OPCODE_TABLE_ENTRIES; ++op) {
        uint32_t fn_va = read_u32_le(fw + CSFFW_OPCODE_TABLE_FILE_OFF + op * 4U);
        out_img->opcode_table[op] = fn_va;
        if (fn_va != 0) non_null++;
    }
    out_img->non_null_opcode_handlers = non_null;
    out_img->valid = true;

    free(fw);
    return true;
}

static uint64_t csffw_read_reg64(const struct csffw_emu_state *st, uint32_t even_reg) {
    if (even_reg + 1 >= st->max_regs) return 0ULL;
    return ((uint64_t)st->cshwif_regs[even_reg + 1] << 32) | (uint64_t)st->cshwif_regs[even_reg];
}

static void csffw_write_reg64(struct csffw_emu_state *st, uint32_t even_reg, uint64_t val) {
    if (even_reg + 1 >= st->max_regs) return;
    st->cshwif_regs[even_reg] = (uint32_t)(val & 0xFFFFFFFFULL);
    st->cshwif_regs[even_reg + 1] = (uint32_t)(val >> 32);
}

static int csffw_strict_emu_enabled(void) {
    const char *e = getenv("PANTHOR_STRICT_EMU");
    return (e != NULL && e[0] == '1');
}

void default_valhall_gpu_run_stub(struct csffw_emu_state *st,
                                  const MaliCsfGpuRunInfo *info,
                                  void *user_data) {
    (void)user_data;
    if (!st || !info) return;
    if (csffw_strict_emu_enabled()) {
        fprintf(stderr,
                "[EMU_FAIL_LOUD] [CSF_STUB_FALLBACK] default_valhall_gpu_run_stub invoked for op=%s(0x%02x) pc=0x%llx\n",
                csffw_opcode_name_ext(info->opcode), (unsigned)info->opcode,
                (unsigned long long)st->cshwif_pc);
        st->fault_code = 73U; /* CS_INVALID_INSTRUCTION / CS_FATAL */
        st->fault_pc = st->cshwif_pc;
        st->csi_state = CSFFW_CSI_FAULT;
        st->stats.fault_ops++;
        return;
    }

    switch (info->opcode) {
    case CS_OPCODE_RUN_COMPUTE:
        st->stats.run_compute_ops++;
        break;
    case 0x05: /* RUN_TILING */
    case CS_OPCODE_RUN_IDVS:
    case CS_OPCODE_RUN_IDVS2:
        st->stats.run_tiler_idvs_ops++;
        break;
    case CS_OPCODE_RUN_FRAGMENT:
    case CS_OPCODE_RUN_FRAGMENT2:
        st->stats.run_fragment_ops++;
        break;
    case CS_OPCODE_RUN_FULLSCREEN:
        st->stats.run_fullscreen_ops++;
        break;
    case CS_OPCODE_RUN_COMPUTE_INDIRECT:
        st->stats.run_compute_indirect_ops++;
        break;
    default:
        break;
    }

    if (st->trace_enabled) {
        fprintf(stderr,
                "[csffw_gpu_run_stub] op=%s(0x%02x) wg=(%u,%u,%u) r33=0x%08x "
                "srdt=0x%llx spd=0x%llx fbd=0x%llx\n",
                csffw_opcode_name_ext(info->opcode), (unsigned)info->opcode,
                info->wg_x, info->wg_y, info->wg_z, info->r33_task_axis_or_cfg,
                (unsigned long long)info->srdt_va,
                (unsigned long long)info->spd_va,
                (unsigned long long)info->fbd_va);
    }
}


static pthread_once_t g_csffw_img_once = PTHREAD_ONCE_INIT;
static struct csffw_parsed_image g_csffw_img;

static void csffw_load_default_image_once(void) {
    const char *env_path = kbase_stub_config_from_env().csffw_bin_path;
    (void)csffw_parse_binary_file(env_path, &g_csffw_img);
}

const struct csffw_parsed_image *csffw_get_loaded_image(void) {
    pthread_once(&g_csffw_img_once, csffw_load_default_image_once);
    return &g_csffw_img;
}

void csffw_emu_state_init(struct csffw_emu_state *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->max_regs = CSFFW_MAX_REGS_DEFAULT;
    st->max_scoreboards = CSFFW_MAX_SCOREBOARDS;
    st->csi_iter_active = 1;
    st->csi_tiler_state = 8;
    st->csi_state = CSFFW_CSI_RUNNABLE;
    st->csg_state = CSFFW_TL_CSG_ENABLED;
    st->cshwif_state = CSFFW_TL_CSHWIF_ENABLED;
    for (int i = 0; i < 4; ++i) st->iter_states[i] = CSFFW_ITER_ENABLED;
    st->gpu_run_hook_fn = default_valhall_gpu_run_stub;
}

void csffw_emu_set_va_translator(struct csffw_emu_state *st,
                                 MaliCsfTranslateVaFn fn,
                                 void *user_data) {
    if (!st) return;
    st->translate_va_fn = fn;
    st->translate_va_user = user_data;
}

void csffw_emu_set_page_lookup(struct csffw_emu_state *st,
                               MaliCsfLookupPageFn fn,
                               void *user_data) {
    if (!st) return;
    st->lookup_page_fn = fn;
    st->lookup_page_user = user_data;
}

void csffw_emu_set_mmu_fault_injector(struct csffw_emu_state *st,
                                      MaliCsfInjectMmuFaultFn fn,
                                      void *user_data) {
    if (!st) return;
    st->inject_mmu_fault_fn = fn;
    st->inject_mmu_fault_user = user_data;
}

static MaliCsfFlushHookFn g_default_flush_hook_fn = NULL;
static void *g_default_flush_hook_user = NULL;

static inline void csffw_invoke_flush_hook(struct csffw_emu_state *st, uint64_t sync_va) {
    if (st && st->flush_hook_fn) {
        st->flush_hook_fn(st, sync_va, st->flush_hook_user);
        return;
    }
    MaliCsfFlushHookFn fn = __atomic_load_n(&g_default_flush_hook_fn, __ATOMIC_ACQUIRE);
    if (fn) {
        void *u = __atomic_load_n(&g_default_flush_hook_user, __ATOMIC_ACQUIRE);
        fn(st, sync_va, u);
    }
}

void csffw_emu_set_gpu_run_hook(struct csffw_emu_state *st,
                                MaliCsfGpuRunHookFn fn,
                                void *user_data) {
    if (!st) return;
    st->gpu_run_hook_fn = fn ? fn : default_valhall_gpu_run_stub;
    st->gpu_run_hook_user = fn ? user_data : NULL;
}

void csffw_emu_set_flush_hook(struct csffw_emu_state *st,
                              MaliCsfFlushHookFn fn,
                              void *user_data) {
    if (!st) return;
    st->flush_hook_fn = fn;
    st->flush_hook_user = user_data;
}

void csffw_set_default_flush_hook(MaliCsfFlushHookFn fn, void *user_data) {
    __atomic_store_n(&g_default_flush_hook_user, user_data, __ATOMIC_RELEASE);
    __atomic_store_n(&g_default_flush_hook_fn, fn, __ATOMIC_RELEASE);
}

void csffw_emu_dump_state(const struct csffw_emu_state *st, const char *reason) {
    if (!st) return;
    enum mali_emu_log_level lvl = (reason && strstr(reason, "fault")) ? MALI_EMU_LOG_ERROR : MALI_EMU_LOG_TRACE;
    mali_emu_log_printf(lvl, MALI_EMU_CAT_CSF,
        "csf_mcu_state (%s): g=%u s=%u pc=0x%llx csi_state=%d fault_code=%u fault_pc=0x%llx",
        reason ? reason : "dump", st->dump_group_id, st->dump_slot_id,
        (unsigned long long)st->cshwif_pc, (int)st->csi_state,
        st->fault_code, (unsigned long long)st->fault_pc);
    char rbuf[512];
    int pos = 0;
    for (uint32_t r = 0; r < st->max_regs && r < CSFFW_MAX_REGS_MAX; r++) {
        if (st->cshwif_regs[r] == 0) continue;
        int n = snprintf(rbuf + pos, sizeof(rbuf) - (size_t)pos, " r%u=0x%08x", r, st->cshwif_regs[r]);
        if (n <= 0 || (size_t)(pos + n) >= sizeof(rbuf) - 1U) {
            mali_emu_log_printf(lvl, MALI_EMU_CAT_CSF, "  regs:%s", rbuf);
            pos = 0;
            pos += snprintf(rbuf, sizeof(rbuf), " r%u=0x%08x", r, st->cshwif_regs[r]);
        } else {
            pos += n;
        }
    }
    if (pos > 0)
        mali_emu_log_printf(lvl, MALI_EMU_CAT_CSF, "  regs:%s", rbuf);
}

static enum csffw_opcode_ret csffw_raise_invalid_insn_fault(struct csffw_emu_state *st) {
    st->fault_code = 73U;
    st->fault_pc = st->cshwif_pc;
    st->csi_state = CSFFW_CSI_FAULT;
    st->stats.fault_ops++;
    mali_emu_log_printf(MALI_EMU_LOG_ERROR, MALI_EMU_CAT_CSF,
        "CSF FAULT: CS_INVALID_INSTRUCTION (73) g=%u s=%u pc=0x%llx",
        st->dump_group_id, st->dump_slot_id, (unsigned long long)st->cshwif_pc);
    if (mali_emu_log_get_unwind_on_error()) {
        csffw_emu_dump_state(st, "invalid_insn_fault");
        mali_emu_log_backtrace(MALI_EMU_CAT_CSF, "csf_invalid_insn_fault", true);
    }
    return CSFFW_OP_RET_FAULT;
}

static void csffw_invoke_gpu_run(struct csffw_emu_state *st, uint8_t opcode, uint64_t insn) {
    MaliCsfGpuRunInfo info;
    memset(&info, 0, sizeof(info));
    info.opcode = opcode;
    info.as_nr = st->as_nr;
    info.insn = insn;
    /* Valhall CSF register conventions:
     *   r6..r7   : SRDT (Shader Resource Descriptor Table)
     *   r22..r23 : SPD (Shader Program Descriptor)
     *   r33      : compute workgroup dimensions / task axis
     *   r37..r39 : compute groupCount (wg_x, wg_y, wg_z)
     *   r40..r41 : FBD (Framebuffer Descriptor for RUN_FRAGMENT) */
    if (opcode == CS_OPCODE_RUN_COMPUTE || opcode == CS_OPCODE_RUN_COMPUTE_INDIRECT) {
        uint32_t srt_sel = (uint32_t)((insn >> 40) & 3U);
        uint32_t spd_sel = (uint32_t)((insn >> 42) & 3U);
        info.srdt_va = csffw_read_reg64(st, srt_sel * 2U);
        info.spd_va = csffw_read_reg64(st, 16U + spd_sel * 2U);
        if (info.spd_va == 0) {
            info.spd_va = csffw_read_reg64(st, 16U) ? csffw_read_reg64(st, 16U) : csffw_read_reg64(st, 22U);
        }
    } else {
        info.srdt_va = csffw_read_reg64(st, 6U);
        info.spd_va = csffw_read_reg64(st, 16U) ? csffw_read_reg64(st, 16U) : csffw_read_reg64(st, 22U);
    }
    info.r33_task_axis_or_cfg = st->cshwif_regs[33];
    info.wg_x = st->cshwif_regs[37];
    info.wg_y = st->cshwif_regs[38];
    info.wg_z = st->cshwif_regs[39];
    if (opcode == CS_OPCODE_RUN_FRAGMENT2) {
        uint32_t base_reg = (uint32_t)((insn >> 48) & 0xFFU);
        uint32_t fbd_reg = (base_reg + 40U < (uint32_t)(st->max_regs - 1U)) ? (base_reg + 40U) : 40U;
        info.fbd_va = csffw_read_reg64(st, fbd_reg);
    } else {
        info.fbd_va = csffw_read_reg64(st, 40U);
    }

    if (st->gpu_run_hook_fn && st->gpu_run_hook_fn != default_valhall_gpu_run_stub) {
        switch (opcode) {
        case CS_OPCODE_RUN_COMPUTE:          st->stats.run_compute_ops++; break;
        case CS_OPCODE_RUN_COMPUTE_INDIRECT: st->stats.run_compute_indirect_ops++; break;
        case 0x05:
        case CS_OPCODE_RUN_IDVS:
        case CS_OPCODE_RUN_IDVS2:            st->stats.run_tiler_idvs_ops++; break;
        case CS_OPCODE_RUN_FRAGMENT:
        case CS_OPCODE_RUN_FRAGMENT2:        st->stats.run_fragment_ops++; break;
        case CS_OPCODE_RUN_FULLSCREEN:       st->stats.run_fullscreen_ops++; break;
        default: break;
        }
    }
    csffw_dump_on_gpu_run(st, opcode, csffw_opcode_name_ext(opcode), insn);
    MaliCsfGpuRunHookFn hook = st->gpu_run_hook_fn ? st->gpu_run_hook_fn : default_valhall_gpu_run_stub;
    hook(st, &info, st->gpu_run_hook_user);
}

enum csffw_opcode_ret lifted_csffw_dispatch_opcode(
    struct csffw_emu_state *st,
    uint32_t cshwif_idx,
    uint32_t cmd_lo,
    uint32_t cmd_hi) {
    (void)cshwif_idx;
    if (!st) return CSFFW_OP_RET_FAULT;

    const uint64_t insn = ((uint64_t)cmd_hi << 32) | (uint64_t)cmd_lo;
    const uint32_t opcode = (uint32_t)cs_base_opcode(insn);
    if (mali_emu_log_get_level() >= MALI_EMU_LOG_VERBOSE) {
        mali_emu_log_printf(MALI_EMU_LOG_VERBOSE, MALI_EMU_CAT_CSF,
            "exec g=%u s=%u pc=0x%llx op=0x%02x (%s) raw=0x%016llx",
            st->dump_group_id, st->dump_slot_id, (unsigned long long)st->cshwif_pc,
            opcode, csffw_opcode_name_ext((uint8_t)opcode), (unsigned long long)insn);
    }
    if (opcode > 128U) return csffw_raise_invalid_insn_fault(st);

    switch (opcode) {
    case CS_OPCODE_NOP:
    case 0x80:
        return CSFFW_OP_RET_COMPLETED;

    case CS_OPCODE_MOVE48: {
        uint32_t dst = (uint32_t)cs_move48_destination(insn);
        if (dst >= (uint32_t)(st->max_regs - 1U)) return csffw_raise_invalid_insn_fault(st);
        uint64_t imm48 = cs_move48_immediate(insn);
        st->cshwif_regs[dst] = (uint32_t)(imm48 & 0xFFFFFFFFULL);
        st->cshwif_regs[dst + 1] = (uint32_t)(imm48 >> 32);
        st->stats.move48_ops++;
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_MOVE32: {
        uint32_t dst = (uint32_t)cs_move32_destination(insn);
        if (dst >= st->max_regs) return csffw_raise_invalid_insn_fault(st);
        st->cshwif_regs[dst] = (uint32_t)cs_move32_immediate(insn);
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_WAIT:
    case CS_OPCODE_FINISH_TILING:
    case CS_OPCODE_SET_SB_ENTRY:
    case CS_OPCODE_NEXT_SB_ENTRY:
    case CS_OPCODE_SET_STATE:
    case CS_OPCODE_SET_STATE_IMM32:
    case CS_OPCODE_SHARED_SB_INC:
    case CS_OPCODE_SHARED_SB_DEC:
        return CSFFW_OP_RET_COMPLETED;

    case CS_OPCODE_ADD_IMMEDIATE32: {
        uint32_t dst = (uint32_t)cs_add_imm32_destination(insn);
        uint32_t src = (uint32_t)cs_add_imm32_source(insn);
        if (dst >= st->max_regs || src >= st->max_regs) return csffw_raise_invalid_insn_fault(st);
        st->cshwif_regs[dst] = st->cshwif_regs[src] + (uint32_t)cs_add_imm32_immediate(insn);
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_ADD_IMMEDIATE64: {
        uint32_t dst = (uint32_t)cs_add_imm64_destination(insn);
        uint32_t src = (uint32_t)cs_add_imm64_source(insn);
        if (dst >= (uint32_t)(st->max_regs - 1U) || src >= (uint32_t)(st->max_regs - 1U))
            return csffw_raise_invalid_insn_fault(st);
        int64_t imm = (int64_t)(int32_t)cs_add_imm64_immediate(insn);
        csffw_write_reg64(st, dst, (uint64_t)((int64_t)csffw_read_reg64(st, src) + imm));
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_LOAD_MULTIPLE: {
        uint32_t base_reg = (uint32_t)cs_load_multiple_base_register(insn);
        uint32_t addr_reg = (uint32_t)cs_load_multiple_address(insn);
        uint32_t mask = (uint32_t)cs_load_multiple_mask(insn);
        int16_t off = (int16_t)(uint16_t)cs_load_multiple_offset(insn);
        if (addr_reg >= (uint32_t)(st->max_regs - 1U))
            return csffw_raise_invalid_insn_fault(st);
        uint64_t base_va = (uint64_t)((int64_t)csffw_read_reg64(st, addr_reg) + (int64_t)off);
        /* CSF LOAD_MULTIPLE packs memory words consecutively for each set bit in mask
         * (ARM LDM semantics), not sparsely at base_va + i * 4. */
        uint32_t word_idx = 0U;
        for (uint32_t i = 0; i < 16U; i++) {
            if (!(mask & (1U << i))) continue;
            if (base_reg + i >= st->max_regs)
                return csffw_raise_invalid_insn_fault(st);
            const void *hp = csffw_translate_va(st, base_va + (uint64_t)word_idx * 4ULL, 4U);
            if (!hp)
                return csffw_raise_invalid_insn_fault(st);
            uint32_t val = 0;
            memcpy(&val, hp, sizeof(val));
            st->cshwif_regs[base_reg + i] = val;
            word_idx++;
        }
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_STORE_MULTIPLE: {
        uint32_t base_reg = (uint32_t)cs_store_multiple_base_register(insn);
        uint32_t addr_reg = (uint32_t)cs_store_multiple_address(insn);
        uint32_t mask = (uint32_t)cs_store_multiple_mask(insn);
        int16_t off = (int16_t)(uint16_t)cs_store_multiple_offset(insn);
        if (addr_reg >= (uint32_t)(st->max_regs - 1U))
            return csffw_raise_invalid_insn_fault(st);
        uint64_t base_va = (uint64_t)((int64_t)csffw_read_reg64(st, addr_reg) + (int64_t)off);
        /* Symmetric with LOAD_MULTIPLE: store consecutive 32-bit words for each set bit. */
        uint32_t word_idx = 0U;
        for (uint32_t i = 0; i < 16U; i++) {
            if (!(mask & (1U << i))) continue;
            if (base_reg + i >= st->max_regs)
                return csffw_raise_invalid_insn_fault(st);
            void *hp = csffw_translate_va(st, base_va + (uint64_t)word_idx * 4ULL, 4U);
            if (!hp)
                return csffw_raise_invalid_insn_fault(st);
            uint32_t val = st->cshwif_regs[base_reg + i];
            memcpy(hp, &val, sizeof(val));
            word_idx++;
        }
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_LOGIC_OP32: {
        /* ARM Mali CSF LOGIC_OP32 (ROP2 / GL_LOGIC_OP truth table):
         *   mode bit 0 (0x1): a & b     (AND32  = 0x1)
         *   mode bit 1 (0x2): a & ~b    (ANDN   = 0x2, BIT_CLEAR32)
         *   mode bit 2 (0x4): ~a & b    (COPY   = 0x3 = (a&b)|(a&~b) = a)
         *   mode bit 3 (0x8): ~a & ~b   (XOR32  = 0x6, OR32 = 0x7, NOT32 = 0xc)
         * When index bit (bit 4) is set, src1 is a 5-bit bit index: b = 1u << (b & 31u).
         */
        uint32_t dst = (uint32_t)cs_logic_op32_destination(insn);
        uint32_t src0 = (uint32_t)cs_logic_op32_source_0(insn);
        uint32_t src1 = (uint32_t)cs_logic_op32_source_1(insn);
        uint32_t mode = (uint32_t)cs_logic_op32_mode(insn);
        uint32_t is_index = (uint32_t)cs_logic_op32_index(insn);
        if (dst >= st->max_regs || src0 >= st->max_regs || src1 >= st->max_regs)
            return csffw_raise_invalid_insn_fault(st);
        uint32_t a = st->cshwif_regs[src0];
        uint32_t b = st->cshwif_regs[src1];
        if (is_index)
            b = 1U << (b & 31U);
        uint32_t res = 0;
        if (mode & 1U) res |= (a & b);
        if (mode & 2U) res |= (a & ~b);
        if (mode & 4U) res |= (~a & b);
        if (mode & 8U) res |= (~a & ~b);
        st->cshwif_regs[dst] = res;
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_COMPARE_SELECT32:
        return CSFFW_OP_RET_COMPLETED;

    case CS_OPCODE_RUN_COMPUTE:
        st->iter_states[CSFFW_TL_ITER_TYPE_COMPUTE] = CSFFW_ITER_ENABLED;
        st->csi_state = CSFFW_CSI_RUNNABLE;
        csffw_invoke_gpu_run(st, (uint8_t)opcode, insn);
        return CSFFW_OP_RET_COMPLETED;

    case 0x05: /* RUN_TILING (v10) */
    case CS_OPCODE_RUN_IDVS:
    case CS_OPCODE_RUN_IDVS2:
        st->iter_states[CSFFW_TL_ITER_TYPE_TILER] = CSFFW_ITER_ENABLED;
        st->csi_state = CSFFW_CSI_RUNNABLE;
        csffw_invoke_gpu_run(st, (uint8_t)opcode, insn);
        return CSFFW_OP_RET_COMPLETED;

    case CS_OPCODE_RUN_FRAGMENT:
    case CS_OPCODE_RUN_FRAGMENT2:
        st->iter_states[CSFFW_TL_ITER_TYPE_FRAGMENT] = CSFFW_ITER_ENABLED;
        st->csi_state = CSFFW_CSI_RUNNABLE;
        csffw_invoke_gpu_run(st, (uint8_t)opcode, insn);
        return CSFFW_OP_RET_COMPLETED;

    case CS_OPCODE_RUN_FULLSCREEN:
        st->iter_states[CSFFW_TL_ITER_TYPE_FRAGMENT] = CSFFW_ITER_ENABLED;
        st->csi_state = CSFFW_CSI_RUNNABLE;
        csffw_invoke_gpu_run(st, (uint8_t)opcode, insn);
        return CSFFW_OP_RET_COMPLETED;

    case CS_OPCODE_RUN_COMPUTE_INDIRECT:
        if (st->csi_iter_active && cs_run_compute_indirect_progress_increment(insn))
            st->cshwif_iter_state64 += 1ULL;
        st->iter_states[CSFFW_TL_ITER_TYPE_COMPUTE] = CSFFW_ITER_ENABLED;
        st->csi_state = CSFFW_CSI_RUNNABLE;
        csffw_invoke_gpu_run(st, (uint8_t)opcode, insn);
        return CSFFW_OP_RET_COMPLETED;

    case CS_OPCODE_FINISH_FRAGMENT: {
        uint32_t src0 = (uint32_t)cs_finish_fragment_first_heap_chunk(insn);
        uint32_t src1 = (uint32_t)cs_finish_fragment_last_heap_chunk(insn);
        if (src0 >= (uint32_t)(st->max_regs - 1U) || src1 >= (uint32_t)(st->max_regs - 1U))
            return csffw_raise_invalid_insn_fault(st);
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_PROGRESS_WAIT: {
        uint32_t src = (uint32_t)cs_progress_wait_source(insn);
        uint32_t slot = (uint32_t)cs_progress_wait_queue(insn);
        if (src >= (uint32_t)(st->max_regs - 1U) || slot >= 8U)
            return csffw_raise_invalid_insn_fault(st);
        st->csi_deferred_opcode = 24U;
        st->csi_deferred_arg0 = slot;
        st->csi_deferred_cmd_lo = st->cshwif_regs[src];
        st->csi_deferred_cmd_hi = st->cshwif_regs[src + 1];
        st->csi_state = CSFFW_CSI_BLOCKED_DEFERRED;
        return CSFFW_OP_RET_BLOCKED_DEFERRED;
    }

    case CS_OPCODE_SET_EXCEPTION_HANDLER: {
        uint32_t src0 = (uint32_t)cs_set_exception_handler_address(insn);
        uint32_t src1 = (uint32_t)cs_set_exception_handler_length(insn);
        if (src0 >= (uint32_t)(st->max_regs - 1U) || src1 >= st->max_regs)
            return csffw_raise_invalid_insn_fault(st);
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_CALL: {
        uint32_t src0 = (uint32_t)cs_call_address(insn);
        uint32_t src1 = (uint32_t)cs_call_length(insn);
        if (src0 >= (uint32_t)(st->max_regs - 1U) || src1 >= st->max_regs)
            return csffw_raise_invalid_insn_fault(st);
        if (st->csi_call_depth >= CSFFW_MAX_CALL_STACK_DEPTH)
            return csffw_raise_invalid_insn_fault(st);
        uint64_t target_va = csffw_read_reg64(st, src0) & ~7ULL;
        uint32_t len_bytes = st->cshwif_regs[src1] & ~7U;
        if (target_va == 0 || len_bytes == 0)
            return csffw_raise_invalid_insn_fault(st);
        st->call_stack_pc[st->csi_call_depth] = st->cshwif_pc + 8ULL;
        st->call_stack_end[st->csi_call_depth] = st->cshwif_end_pc;
        st->csi_call_depth++;
        st->cshwif_pc = target_va;
        st->cshwif_end_pc = target_va + len_bytes;
        st->stats.call_ops++;
        return CSFFW_OP_RET_BRANCHED;
    }

    case CS_OPCODE_JUMP: {
        uint32_t src0 = (uint32_t)cs_jump_address(insn);
        uint32_t src1 = (uint32_t)cs_jump_length(insn);
        if (src0 >= (uint32_t)(st->max_regs - 1U) || src1 >= st->max_regs)
            return csffw_raise_invalid_insn_fault(st);
        uint64_t target_va = csffw_read_reg64(st, src0) & ~7ULL;
        uint32_t len_bytes = st->cshwif_regs[src1] & ~7U;
        if (target_va == 0 || len_bytes == 0)
            return csffw_raise_invalid_insn_fault(st);
        st->cshwif_pc = target_va;
        st->cshwif_end_pc = target_va + len_bytes;
        return CSFFW_OP_RET_BRANCHED;
    }

    case CS_OPCODE_REQ_RESOURCE: {
        uint8_t req_mask = 0;
        if (cs_req_resource_compute(insn))  req_mask |= 1U << 0;
        if (cs_req_resource_fragment(insn)) req_mask |= 1U << 1;
        if (cs_req_resource_tiler(insn))    req_mask |= 1U << 2;
        if (cs_req_resource_idvs(insn))     req_mask |= 1U << 3;
        st->csi_req_res_mask = req_mask;
        st->csi_granted_res_mask = req_mask;
        for (int it = 0; it < 4; ++it) {
            if (req_mask & (1U << it)) st->iter_states[it] = CSFFW_ITER_ENABLED;
        }
        return (st->csi_granted_res_mask == st->csi_req_res_mask)
                   ? CSFFW_OP_RET_COMPLETED
                   : CSFFW_OP_RET_BLOCKED_RESOURCE;
    }

    case CS_OPCODE_FLUSH_CACHE2: {
        uint32_t sb = (uint32_t)cs_flush_cache2_signal_slot(insn);
        uint32_t reg = (uint32_t)cs_flush_cache2_latest_flush_id(insn);
        if (sb >= st->max_scoreboards || reg >= st->max_regs)
            return csffw_raise_invalid_insn_fault(st);
        st->stats.flush_cache_ops++;
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_SYNC_ADD32:
    case CS_OPCODE_SYNC_SET32:
    case CS_OPCODE_SYNC_ADD64:
    case CS_OPCODE_SYNC_SET64: {
        bool is_64 = (opcode == CS_OPCODE_SYNC_ADD64 || opcode == CS_OPCODE_SYNC_SET64);
        bool is_add = (opcode == CS_OPCODE_SYNC_ADD32 || opcode == CS_OPCODE_SYNC_ADD64);
        uint32_t addr_reg = (uint32_t)(is_64 ? cs_sync_add64_address(insn)
                                             : cs_sync_add32_address(insn));
        uint32_t val_reg = (uint32_t)(is_64 ? cs_sync_add64_data(insn)
                                            : cs_sync_add32_data(insn));
        uint32_t sb = (uint32_t)(is_64 ? cs_sync_add64_signal_slot(insn)
                                       : cs_sync_add32_signal_slot(insn));
        if (addr_reg >= (uint32_t)(st->max_regs - 1U) || sb >= st->max_scoreboards)
            return csffw_raise_invalid_insn_fault(st);
        if (is_64 ? (val_reg >= (uint32_t)(st->max_regs - 1U)) : (val_reg >= st->max_regs))
            return csffw_raise_invalid_insn_fault(st);
        st->stats.sync_ops++;
        uint64_t sync_va = csffw_read_reg64(st, addr_reg);
        if ((sync_va & 0x7ULL) != 0ULL)
            return csffw_raise_invalid_insn_fault(st);
        void *host_p = csffw_translate_va(st, sync_va, is_64 ? 8U : 4U);
        if (!host_p)
            return csffw_raise_invalid_insn_fault(st);
        static int s_sync_add_flush = -1;
        if (s_sync_add_flush < 0) {
            const char *e = getenv("PANTHOR_SYNC_ADD_FLUSH");
            s_sync_add_flush = (e && e[0] == '1') ? 1 : 0;
        }
        if (s_sync_add_flush) {
            csffw_invoke_flush_hook(st, sync_va);
        }
        if (is_64) {
            uint64_t v = csffw_read_reg64(st, val_reg);
            uint64_t before = is_add
                ? __atomic_fetch_add((uint64_t *)host_p, v, __ATOMIC_RELEASE)
                : __atomic_exchange_n((uint64_t *)host_p, v, __ATOMIC_RELEASE);
            uint64_t after = is_add ? (before + v) : v;
            if (st->trace_enabled) {
                fprintf(stderr, "  [csf_sync] %s va=0x%llx val=%llu -> now=%llu\n",
                        is_add ? "SYNC_ADD64" : "SYNC_SET64",
                        (unsigned long long)sync_va, (unsigned long long)v, (unsigned long long)after);
            }
            if (mali_emu_watch_va_match(sync_va)) {
                mali_emu_watch_va_log(MALI_EMU_CAT_CSF,
                        is_add ? "SYNC_ADD64" : "SYNC_SET64", sync_va,
                        "before=%llu val=%llu after=%llu pc=0x%llx g=%u s=%u",
                        (unsigned long long)before, (unsigned long long)v,
                        (unsigned long long)after, (unsigned long long)st->cshwif_pc,
                        st->dump_group_id, st->dump_slot_id);
            }
        } else {
            uint32_t v = st->cshwif_regs[val_reg];
            uint32_t before = is_add
                ? __atomic_fetch_add((uint32_t *)host_p, v, __ATOMIC_RELEASE)
                : __atomic_exchange_n((uint32_t *)host_p, v, __ATOMIC_RELEASE);
            uint32_t after = is_add ? (before + v) : v;
            if (st->trace_enabled) {
                fprintf(stderr, "  [csf_sync] %s va=0x%llx val=%u -> now=%u\n",
                        is_add ? "SYNC_ADD32" : "SYNC_SET32",
                        (unsigned long long)sync_va, v, after);
            }
            if (mali_emu_watch_va_match(sync_va)) {
                mali_emu_watch_va_log(MALI_EMU_CAT_CSF,
                        is_add ? "SYNC_ADD32" : "SYNC_SET32", sync_va,
                        "before=%u val=%u after=%u pc=0x%llx g=%u s=%u",
                        before, v, after, (unsigned long long)st->cshwif_pc,
                        st->dump_group_id, st->dump_slot_id);
            }
        }
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_SYNC_WAIT32:
    case CS_OPCODE_SYNC_WAIT64: {
        bool is_64 = (opcode == CS_OPCODE_SYNC_WAIT64);
        uint32_t addr_reg = (uint32_t)(is_64 ? cs_sync_wait64_address(insn)
                                             : cs_sync_wait32_address(insn));
        uint32_t val_reg = (uint32_t)(is_64 ? cs_sync_wait64_data(insn)
                                            : cs_sync_wait32_data(insn));
        uint32_t cond = (uint32_t)(is_64 ? cs_sync_wait64_condition(insn)
                                         : cs_sync_wait32_condition(insn));
        if (addr_reg >= (uint32_t)(st->max_regs - 1U))
            return csffw_raise_invalid_insn_fault(st);
        if (is_64 ? (val_reg >= (uint32_t)(st->max_regs - 1U)) : (val_reg >= st->max_regs))
            return csffw_raise_invalid_insn_fault(st);
        if (cond > 5U || (((1U << cond) & 0x23U) == 0U))
            return csffw_raise_invalid_insn_fault(st);
        uint64_t sync_va = csffw_read_reg64(st, addr_reg);
        if ((sync_va & 0x7ULL) != 0ULL)
            return csffw_raise_invalid_insn_fault(st);
        const void *host_p = csffw_translate_va(st, sync_va, is_64 ? 8U : 4U);
        if (!host_p)
            return csffw_raise_invalid_insn_fault(st);
        bool satisfied;
        uint64_t cur_val, ref_val;
        if (is_64) {
            cur_val = __atomic_load_n((const uint64_t *)host_p, __ATOMIC_ACQUIRE);
            ref_val = csffw_read_reg64(st, val_reg);
            satisfied = (cond == 0U) ? (cur_val <= ref_val) : (cond == 1U) ? (cur_val > ref_val) : (cur_val >= ref_val);
        } else {
            uint32_t cur = __atomic_load_n((const uint32_t *)host_p, __ATOMIC_ACQUIRE);
            uint32_t ref = st->cshwif_regs[val_reg];
            cur_val = (uint64_t)cur;
            ref_val = (uint64_t)ref;
            satisfied = (cond == 0U) ? (cur <= ref) : (cond == 1U) ? (cur > ref) : (cur >= ref);
        }
        if (mali_emu_watch_va_match(sync_va)) {
            mali_emu_watch_va_log(MALI_EMU_CAT_CSF,
                    is_64 ? "SYNC_WAIT64" : "SYNC_WAIT32", sync_va,
                    "cur=%llu ref=%llu cond=%u result=%s pc=0x%llx g=%u s=%u",
                    (unsigned long long)cur_val, (unsigned long long)ref_val, cond,
                    satisfied ? "SATISFIED" : "BLOCKED",
                    (unsigned long long)st->cshwif_pc,
                    st->dump_group_id, st->dump_slot_id);
        }
        if (!satisfied) {
            /* Flush any pending async GPU work that may write this sync word, then re-check. */
            csffw_invoke_flush_hook(st, sync_va);
            if (is_64) {
                cur_val = __atomic_load_n((const uint64_t *)host_p, __ATOMIC_ACQUIRE);
                satisfied = (cond == 0U) ? (cur_val <= ref_val) : (cond == 1U) ? (cur_val > ref_val) : (cur_val >= ref_val);
            } else {
                uint32_t cur = __atomic_load_n((const uint32_t *)host_p, __ATOMIC_ACQUIRE);
                uint32_t ref = st->cshwif_regs[val_reg];
                cur_val = (uint64_t)cur;
                satisfied = (cond == 0U) ? (cur <= ref) : (cond == 1U) ? (cur > ref) : (cur >= ref);
            }
        }
        if (!satisfied) {
            if (st->trace_enabled) {
                uint64_t cur_dbg = is_64 ? __atomic_load_n((const uint64_t *)host_p, __ATOMIC_RELAXED)
                                         : (uint64_t)__atomic_load_n((const uint32_t *)host_p, __ATOMIC_RELAXED);
                uint64_t ref_dbg = is_64 ? csffw_read_reg64(st, val_reg)
                                         : (uint64_t)st->cshwif_regs[val_reg];
                fprintf(stderr, "  [csf_sync] %s BLOCKED va=0x%llx cur=%llu ref=%llu cond=%u pc=0x%llx\n",
                        is_64 ? "SYNC_WAIT64" : "SYNC_WAIT32",
                        (unsigned long long)sync_va, (unsigned long long)cur_dbg,
                        (unsigned long long)ref_dbg, cond, (unsigned long long)st->cshwif_pc);
            }
            st->csi_state = CSFFW_CSI_BLOCKED_SYNC_WAIT;
            return CSFFW_OP_RET_BLOCKED_DEFERRED;
        }
        st->csi_state = CSFFW_CSI_RUNNABLE;
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_STORE_STATE: {
        uint32_t sb = (uint32_t)cs_store_state_signal_slot(insn);
        uint32_t reg = (uint32_t)cs_store_state_address(insn);
        if (reg >= (uint32_t)(st->max_regs - 1U) || sb >= st->max_scoreboards)
            return csffw_raise_invalid_insn_fault(st);
        int16_t delta = (int16_t)(uint16_t)(cs_store_state_offset(insn) & 0xFFF8U);
        uint64_t ptr = csffw_read_reg64(st, reg);
        ptr = (uint64_t)((int64_t)ptr + (int64_t)delta);
        if ((ptr & 0x7ULL) != 0ULL) return csffw_raise_invalid_insn_fault(st);
        csffw_write_reg64(st, reg, ptr);
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_PROT_REGION: {
        uint32_t skip_bytes = (uint32_t)cs_prot_region_size(insn);
        if (skip_bytes == 0) return CSFFW_OP_RET_COMPLETED;
        if (st->cshwif_pc + 8ULL + skip_bytes > st->cshwif_end_pc)
            return csffw_raise_invalid_insn_fault(st);
        st->cshwif_pc += skip_bytes;
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_PROGRESS_STORE: {
        uint32_t src = (uint32_t)cs_progress_store_source(insn);
        if (src >= (uint32_t)(st->max_regs - 1U)) return csffw_raise_invalid_insn_fault(st);
        st->cshwif_iter_state64 = csffw_read_reg64(st, src);
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_PROGRESS_LOAD: {
        uint32_t dst = (uint32_t)cs_progress_load_destination(insn);
        if (dst >= (uint32_t)(st->max_regs - 1U)) return csffw_raise_invalid_insn_fault(st);
        csffw_write_reg64(st, dst, st->cshwif_iter_state64);
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_BRANCH: {
        uint32_t cond = (uint32_t)cs_branch_condition(insn);
        uint32_t val_reg = (uint32_t)cs_branch_value(insn);
        int16_t off_words = (int16_t)(uint16_t)cs_branch_offset(insn);
        if (cond > 6U) return csffw_raise_invalid_insn_fault(st);
        if (cond != 6U && val_reg >= st->max_regs) return csffw_raise_invalid_insn_fault(st);
        int32_t sval = (cond != 6U) ? (int32_t)st->cshwif_regs[val_reg] : 0;
        bool take = false;
        switch (cond) {
        case 0U: take = (sval <= 0); break;
        case 1U: take = (sval > 0); break;
        case 2U: take = (sval == 0); break;
        case 3U: take = (sval != 0); break;
        case 4U: take = (sval < 0); break;
        case 5U: take = (sval >= 0); break;
        case 6U: take = true; break;
        default: break;
        }
        if (take) {
            int64_t delta_bytes = (int64_t)off_words * 8LL;
            int64_t next_pc = (int64_t)st->cshwif_pc + 8LL + delta_bytes;
            if (next_pc < 0 || (uint64_t)next_pc > st->cshwif_end_pc || ((uint64_t)next_pc & 7ULL) != 0ULL) {
                return csffw_raise_invalid_insn_fault(st);
            }
            st->cshwif_pc = (uint64_t)next_pc;
            return CSFFW_OP_RET_BRANCHED;
        }
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_ERROR_BARRIER:
        st->csi_iter_active = 0;
        return CSFFW_OP_RET_COMPLETED;

    case CS_OPCODE_HEAP_SET: {
        uint32_t src = (uint32_t)cs_heap_set_address(insn);
        if (src >= (uint32_t)(st->max_regs - 1U)) return csffw_raise_invalid_insn_fault(st);
        uint64_t heap_va = csffw_read_reg64(st, src);
        if (heap_va == 0ULL || (heap_va & 0x7ULL) != 0ULL || st->csi_tiler_state != 8U)
            return csffw_raise_invalid_insn_fault(st);
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_HEAP_OPERATION: {
        uint32_t mode = (uint32_t)cs_heap_operation_operation(insn);
        uint32_t sb = (uint32_t)cs_heap_operation_signal_slot(insn);
        if (mode > 3U || sb >= st->max_scoreboards) return csffw_raise_invalid_insn_fault(st);
        return CSFFW_OP_RET_COMPLETED;
    }

    case CS_OPCODE_TRACE_POINT: {
        uint32_t count = (uint32_t)cs_trace_point_register_count(insn);
        uint32_t sb = (uint32_t)cs_trace_point_signal_slot(insn);
        uint32_t base_reg = (uint32_t)cs_trace_point_base_register(insn);
        if (count > 16U || sb >= st->max_scoreboards || base_reg + count > st->max_regs)
            return csffw_raise_invalid_insn_fault(st);
        return CSFFW_OP_RET_COMPLETED;
    }

    default:
        if (csffw_strict_emu_enabled()) {
            fprintf(stderr,
                    "[EMU_FAIL_LOUD] [CSF_UNHANDLED_OPCODE] op=0x%02x pc=0x%llx raw=0x%016llx\n",
                    opcode, (unsigned long long)st->cshwif_pc, (unsigned long long)insn);
            return csffw_raise_invalid_insn_fault(st);
        }
        /* Legacy non-strict mode: ignore unknown CSF v11 extension opcodes. */
        return CSFFW_OP_RET_COMPLETED;
    }
}

static void csffw_emu_run_loop(struct csffw_emu_state *st, size_t max_instructions, struct csffw_dump_session *dump_sess) {
    if (!st) return;
    if (max_instructions == 0) max_instructions = 262144U;

    size_t executed = 0;
    uint64_t cached_page_va = ~0ULL;
    const uint8_t *cached_host_page = NULL;
    while (executed < max_instructions) {
        if (st->cshwif_pc >= st->cshwif_end_pc) {
            if (st->csi_call_depth > 0) {
                st->csi_call_depth--;
                st->cshwif_pc = st->call_stack_pc[st->csi_call_depth];
                st->cshwif_end_pc = st->call_stack_end[st->csi_call_depth];
                continue;
            }
            break;
        }

        const uint64_t pc_page = st->cshwif_pc & ~0xFFFULL;
        const uint64_t pc_off = st->cshwif_pc & 0xFFFULL;
        if (pc_page != cached_page_va || pc_off > 4088ULL) {
            const uint8_t *p = (const uint8_t *)csffw_translate_va(st, pc_page, 4096U);
            if (!p) {
                p = (const uint8_t *)csffw_translate_va(st, st->cshwif_pc, 8U);
                if (!p) {
                    if (st->csi_call_depth > 0) {
                        st->csi_call_depth--;
                        st->cshwif_pc = st->call_stack_pc[st->csi_call_depth];
                        st->cshwif_end_pc = st->call_stack_end[st->csi_call_depth];
                        continue;
                    }
                    break;
                }
                cached_page_va = ~0ULL;
                cached_host_page = NULL;
                uint64_t w_fallback = *(const uint64_t *)p;
                if (w_fallback == 0ULL) {
                    st->cshwif_pc += 8ULL;
                    continue;
                }
            } else {
                cached_page_va = pc_page;
                cached_host_page = p;
            }
        }
        const uint64_t *word_ptr = cached_host_page
            ? (const uint64_t *)(cached_host_page + pc_off)
            : (const uint64_t *)csffw_translate_va(st, st->cshwif_pc, 8U);
        if (!word_ptr) {
            if (st->csi_call_depth > 0) {
                st->csi_call_depth--;
                st->cshwif_pc = st->call_stack_pc[st->csi_call_depth];
                st->cshwif_end_pc = st->call_stack_end[st->csi_call_depth];
                continue;
            }
            break;
        }

        uint64_t w = *word_ptr;
        if (w == 0ULL) {
            st->cshwif_pc += 8ULL;
            continue;
        }

        st->stats.nonzero_words++;
        uint32_t cmd_lo = (uint32_t)(w & 0xFFFFFFFFULL);
        uint32_t cmd_hi = (uint32_t)(w >> 32);

        if (st->trace_enabled && st->stats.nonzero_words <= 64U) {
            uint8_t op = (uint8_t)(w >> 56);
            fprintf(stderr, "  [csf_word %llu] va=0x%llx word=0x%016llx op=%s(0x%02x)\n",
                    (unsigned long long)st->stats.nonzero_words,
                    (unsigned long long)st->cshwif_pc,
                    (unsigned long long)w,
                    csffw_opcode_name_ext(op), (unsigned)op);
        }

    if (dump_sess) {
            uint8_t op = (uint8_t)(w >> 56);
            csffw_dump_record_word(dump_sess, st->cshwif_pc, w, op, csffw_opcode_name_ext(op));
        }
        enum csffw_opcode_ret rc = lifted_csffw_dispatch_opcode(st, 0U, cmd_lo, cmd_hi);
        executed++;
        if (rc == CSFFW_OP_RET_BRANCHED) {
            continue;
        }
        if (rc == CSFFW_OP_RET_FAULT || rc == CSFFW_OP_RET_BLOCKED_DEFERRED) {
            break;
        }
        st->cshwif_pc += 8ULL;
    }
    if (executed >= max_instructions && st->csi_state == CSFFW_CSI_RUNNABLE &&
        (st->cshwif_pc < st->cshwif_end_pc || st->csi_call_depth > 0)) {
        mali_emu_log_printf(MALI_EMU_LOG_ERROR, MALI_EMU_CAT_CSF,
                            "csffw_emu_run_loop: instruction budget (%zu) reached at pc=0x%llx (end=0x%llx, depth=%u); ring truncated",
                            max_instructions,
                            (unsigned long long)st->cshwif_pc,
                            (unsigned long long)st->cshwif_end_pc,
                            (unsigned)st->csi_call_depth);
    }
}


static inline uint64_t csffw_gpu_op_total(const struct csffw_emu_state *st) {
    return st->stats.run_compute_ops +
           st->stats.run_tiler_idvs_ops +
           st->stats.run_fragment_ops +
           st->stats.run_fullscreen_ops +
           st->stats.run_compute_indirect_ops;
}

void csffw_emu_execute_ring(struct csffw_emu_state *st,
                            uint64_t ring_gpu_va,
                            size_t ring_bytes,
                            size_t max_instructions) {
    if (!st || !ring_gpu_va || ring_bytes < 8U) return;
    st->csi_state = CSFFW_CSI_RUNNABLE;
    st->cshwif_pc = ring_gpu_va;
    st->cshwif_end_pc = ring_gpu_va + (ring_bytes & ~7ULL);
    st->csi_call_depth = 0;
    struct csffw_dump_session *ds = csffw_dump_begin_submission(st, ring_gpu_va, ring_bytes, false);
    const uint64_t prev_gpu_ops = csffw_gpu_op_total(st);
    csffw_emu_run_loop(st, max_instructions, ds);
    if (!st->defer_ring_end_flush && csffw_gpu_op_total(st) != prev_gpu_ops) {
        csffw_invoke_flush_hook(st, 0ULL);
    }
    csffw_dump_end_submission(ds, st);
}

void csffw_emu_resume_ring(struct csffw_emu_state *st,
                           uint64_t new_top_end_pc,
                           size_t max_instructions) {
    if (!st || st->csi_state != CSFFW_CSI_BLOCKED_SYNC_WAIT) return;
    if (new_top_end_pc != 0ULL) {
        if (st->csi_call_depth == 0) {
            if (new_top_end_pc > st->cshwif_end_pc) {
                st->cshwif_end_pc = new_top_end_pc;
            }
        } else {
            if (new_top_end_pc > st->call_stack_end[0]) {
                st->call_stack_end[0] = new_top_end_pc;
            }
        }
    }
    st->csi_state = CSFFW_CSI_RUNNABLE;
    struct csffw_dump_session *ds = csffw_dump_begin_submission(st, st->cshwif_pc, 0, true);
    const uint64_t prev_gpu_ops = csffw_gpu_op_total(st);
    csffw_emu_run_loop(st, max_instructions, ds);
    if (!st->defer_ring_end_flush && csffw_gpu_op_total(st) != prev_gpu_ops) {
        csffw_invoke_flush_hook(st, 0ULL);
    }
    csffw_dump_end_submission(ds, st);
}

void csffw_emu_flush_deferred(struct csffw_emu_state *st) {
    if (!st) return;
    csffw_invoke_flush_hook(st, 0ULL);
}

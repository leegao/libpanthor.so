#include "valhall_to_spirv_vulkend.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int vh_translate_vulkend_compute_c(const vulkend_shader_request_t *req,
                                          vulkend_spirv_output_t *out);

static void emit_v2s_diag(const vulkend_diagnostics_sink_t *sink,
                          vulkend_diag_severity_t severity,
                          uint32_t pc_bytes,
                          const char *message) {
    if (sink && sink->emit && message) {
        sink->emit(sink->user_data, severity, pc_bytes, message);
    }
}

void valhall_to_spirv_record_unsupported_op(valhall_to_spirv_vulkend_ctx_t *ctx,
                                            uint32_t opcode_9bit) {
    if (!ctx) return;
    ctx->translate_unsupported_ops++;
    ctx->unsupported_op_counts[opcode_9bit & (VALHALL2SPIRV_OPCODE_HISTOGRAM_SIZE - 1U)]++;
}

uint64_t valhall_to_spirv_total_unsupported_ops(const valhall_to_spirv_vulkend_ctx_t *ctx) {
    if (!ctx) return 0U;
    uint64_t total = 0U;
    for (uint32_t i = 0U; i < VALHALL2SPIRV_OPCODE_HISTOGRAM_SIZE; ++i) {
        total += ctx->unsupported_op_counts[i];
    }
    return total;
}

static int v2s_translate_to_spirv(void *ctx,
                                  const vulkend_shader_request_t *req,
                                  vulkend_spirv_output_t *out) {
    valhall_to_spirv_vulkend_ctx_t *vctx = (valhall_to_spirv_vulkend_ctx_t *)ctx;
    if (vctx) vctx->translate_calls++;

    if (!req || !out) return -1;
    memset(out, 0, sizeof(*out));

    if (req->abi_version != VULKEND_SHADER_PROVIDER_ABI_VERSION ||
        !req->code || req->code_bytes == 0 || (req->code_bytes % 8u) != 0) {
        out->status = VULKEND_TRANSLATE_ERR_ILLEGAL_ENC;
        out->illegal_encoding = true;
        if (vctx) vctx->translate_illegal_encs++;
        emit_v2s_diag(req->diag_sink, VULKEND_DIAG_ERROR, 0u,
                      "valhall2spirv: ABI mismatch or unaligned/empty shader binary");
        return -1;
    }

    uint32_t vh_stage = VH_STAGE_COMPUTE;
    switch (req->stage) {
        case VULKEND_STAGE_COMPUTE:
            vh_stage = VH_STAGE_COMPUTE;
            break;
        case VULKEND_STAGE_VERTEX:
            vh_stage = VH_STAGE_VERTEX;
            break;
        case VULKEND_STAGE_FRAGMENT:
            vh_stage = VH_STAGE_FRAGMENT;
            break;
        case VULKEND_STAGE_BLEND:
            vh_stage = VH_STAGE_BLEND;
            break;
        default:
            out->status = VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP;
            emit_v2s_diag(req->diag_sink, VULKEND_DIAG_WARNING, 0u,
                          "valhall2spirv: unsupported shader stage; falling back to nterp");
            return -1;
    }

    if (req->stage == VULKEND_STAGE_COMPUTE) {
        vulkend_spirv_output_t cpp_out;
        memset(&cpp_out, 0, sizeof(cpp_out));
        int crc = vh_translate_vulkend_compute_c(req, &cpp_out);
        if (crc == 0 && cpp_out.words && cpp_out.word_count > 0) {
            *out = cpp_out;
            if (vctx) vctx->translate_successes++;
            return 0;
        }
        if (cpp_out.status == VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP) {
            *out = cpp_out;
            valhall_to_spirv_record_unsupported_op(vctx, out->unsupported_opcode);
            char msg[128];
            snprintf(msg, sizeof(msg),
                     "valhall2spirv: unsupported Valhall opcode 0x%03x at PC=0x%04x",
                     out->unsupported_opcode, out->fault_pc_offset);
            emit_v2s_diag(req->diag_sink, VULKEND_DIAG_WARNING, out->fault_pc_offset, msg);
            return -1;
        }
        if (cpp_out.status == VULKEND_TRANSLATE_ERR_OUT_OF_MEMORY) {
            *out = cpp_out;
            emit_v2s_diag(req->diag_sink, VULKEND_DIAG_ERROR, out->fault_pc_offset,
                          "valhall2spirv: out of memory during translation");
            return -1;
        }
        /* Legacy synthetic valhall_encode_insn() mock tests fall through to legacy path. */
    }

    const vulkend_descriptor_layout_t layout = req->descriptor_layout.layout_valid
        ? req->descriptor_layout
        : vulkend_default_descriptor_layout();

    uint32_t num_buffers = req->max_srt_tables;
    if (num_buffers == 0) {
        num_buffers = (vctx && vctx->default_num_buffers > 0) ? vctx->default_num_buffers : 2u;
    }
    if (num_buffers > 16u) num_buffers = 16u;

    struct valhall_to_spirv_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.stage = vh_stage;
    opts.num_buffers = num_buffers;
    opts.secondary_code = req->secondary_code;
    opts.secondary_bytes = req->secondary_bytes;
    opts.enable_bda_xlate_hook = req->enable_bda_xlate_hook;
    opts.fau_word_count = req->fau_word_count;
    opts.srt_descriptor_set = layout.srt_ssbo_set;
    opts.bda_descriptor_set = layout.bda_table_set;
    opts.bda_radix_binding = layout.bda_table_binding;
    opts.fault_fb_binding = layout.fault_fb_binding;

    struct valhall_to_spirv_result res;
    memset(&res, 0, sizeof(res));
    int rc = valhall_to_spirv_translate_ex(req->code, req->code_bytes, &opts, &res);
    if (rc != 0 || !res.words || res.word_count == 0) {
        valhall_to_spirv_free(&res);
        if (rc == -ENOMEM) {
            out->status = VULKEND_TRANSLATE_ERR_OUT_OF_MEMORY;
            emit_v2s_diag(req->diag_sink, VULKEND_DIAG_ERROR, res.fault_pc_offset,
                          "valhall2spirv: out of memory during translation");
        } else if (rc == -ENOTSUP) {
            uint32_t first_op = res.first_unsupported_op;
            if (first_op == 0u && req->code_bytes >= 8u) {
                uint64_t w0 = 0;
                memcpy(&w0, req->code, sizeof(w0));
                first_op = (uint32_t)((w0 >> 48) & 0x1FFu);
            }
            out->status = VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP;
            out->unsupported_opcode = first_op;
            out->fault_pc_offset = res.fault_pc_offset;
            valhall_to_spirv_record_unsupported_op(vctx, first_op);
            char msg[128];
            snprintf(msg, sizeof(msg),
                     "valhall2spirv: unsupported Valhall opcode 0x%03x at PC=0x%04x",
                     first_op, res.fault_pc_offset);
            emit_v2s_diag(req->diag_sink, VULKEND_DIAG_WARNING, res.fault_pc_offset, msg);
        } else {
            out->status = VULKEND_TRANSLATE_ERR_ILLEGAL_ENC;
            out->illegal_encoding = true;
            out->fault_pc_offset = res.fault_pc_offset;
            if (vctx) vctx->translate_illegal_encs++;
            emit_v2s_diag(req->diag_sink, VULKEND_DIAG_ERROR, res.fault_pc_offset,
                          "valhall2spirv: illegal instruction encoding");
        }
        return -1;
    }

    if (req->stage == VULKEND_STAGE_COMPUTE) {
        out->used_ssbo_mask = (num_buffers >= 32u) ? 0xFFFFFFFFu : ((1u << num_buffers) - 1u);
    }

    out->status = VULKEND_TRANSLATE_OK;
    out->words = res.words;
    out->word_count = res.word_count;
    out->used_fau_words = req->fau_word_count;
    out->uses_bda = res.uses_bda;
    out->uses_wls = (req->wls_size_bytes > 0);
    if (vctx) vctx->translate_successes++;
    return 0;
}

static void v2s_free_spirv(void *ctx, vulkend_spirv_output_t *out) {
    (void)ctx;
    if (!out) return;
    free(out->words);
    out->words = NULL;
    out->word_count = 0;
}

vulkend_shader_provider_ops_t valhall_to_spirv_make_vulkend_provider_ops(void) {
    vulkend_shader_provider_ops_t ops;
    memset(&ops, 0, sizeof(ops));
    ops.name = "valhall2spirv";
    ops.translate_to_spirv = v2s_translate_to_spirv;
    ops.free_spirv = v2s_free_spirv;
    ops.execute_direct = NULL;
    ops.execute_graphics_direct = NULL;
    return ops;
}

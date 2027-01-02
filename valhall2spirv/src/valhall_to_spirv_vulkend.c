#include "valhall_to_spirv_vulkend.h"
#include "valhall2spirv_build_hash.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int vh_translate_vulkend_shader_c(const vulkend_shader_request_t *req,
                                         vulkend_spirv_output_t *out);

#include "cache/vh_shader_cache.h"

static valhall_to_spirv_translate_fn g_custom_backend = NULL;

void valhall_to_spirv_set_backend(valhall_to_spirv_translate_fn fn) {
    g_custom_backend = fn;
}

const char *valhall_to_spirv_backend_name(void) {
    return g_custom_backend ? "external-callback" : "spec-driven-valhall2spirv-v2";
}

static void emit_v2s_diag(const vulkend_diagnostics_sink_t *sink,
                          vulkend_diag_severity_t severity,
                          uint32_t pc_bytes,
                          const char *message) {
    if (sink && sink->emit && message) {
        sink->emit(sink->user_data, severity, pc_bytes, message);
    }
}

static uint32_t fnv1a_32_bytes(const uint8_t *p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0u; i < n; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

static uint32_t hash_descriptor_layout(const vulkend_descriptor_layout_t *l,
                                       uint32_t num_buffers,
                                       bool enable_bda,
                                       uint32_t rt_count) {
    uint32_t h = 2166136261u;
    const uint32_t fields[12] = {
        l->fau_set, l->fau_binding, l->bda_table_set, l->bda_table_binding,
        l->fault_fb_set, l->fault_fb_binding, l->srt_ssbo_set, l->srt_ssbo_base_binding,
        l->tex_set, l->storage_img_set, num_buffers, (rt_count << 1u) | (enable_bda ? 1u : 0u),
    };
    for (uint32_t i = 0u; i < 12u; ++i) {
        h ^= fields[i];
        h *= 16777619u;
    }
    return h;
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

static const char *stage_to_json_name(vulkend_shader_stage_t stage) {
    switch (stage) {
        case VULKEND_STAGE_COMPUTE: return "compute";
        case VULKEND_STAGE_VERTEX: return "vertex";
        case VULKEND_STAGE_VARYING: return "varying";
        case VULKEND_STAGE_FRAGMENT: return "fragment";
        case VULKEND_STAGE_BLEND: return "blend";
        case VULKEND_STAGE_PILOT: return "pilot";
        default: return "compute";
    }
}

static void maybe_dump_shader(const vulkend_shader_request_t *req,
                              const vh_shader_cache_key_t *cache_key,
                              const uint32_t *words, size_t wc) {
    const char *dump_dir = getenv("VALHALL2SPIRV_DUMP_DIR");
    if (!dump_dir || dump_dir[0] == '\0' || !words || wc == 0u) return;
    const char *want = getenv("VALHALL2SPIRV_DUMP_HASH");
    if (want && want[0] != '\0') {
        uint64_t wh = strtoull(want, NULL, 0);
        if (wh != 0ULL && req->code_hash != wh) return;
    }
    char path[512];
    snprintf(path, sizeof(path), "%s/vh_s%u_0x%016llx.spv",
             dump_dir, (unsigned)req->stage, (unsigned long long)req->code_hash);
    FILE *fp = fopen(path, "wb");
    if (fp) {
        fwrite(words, sizeof(uint32_t), wc, fp);
        fclose(fp);
    }
    if (req->code && req->code_bytes > 0u) {
        snprintf(path, sizeof(path), "%s/vh_s%u_0x%016llx.bin",
                 dump_dir, (unsigned)req->stage, (unsigned long long)req->code_hash);
        fp = fopen(path, "wb");
        if (fp) {
            fwrite(req->code, 1u, req->code_bytes, fp);
            fclose(fp);
        }
    }
    snprintf(path, sizeof(path), "%s/vh_s%u_0x%016llx.lift_opts.json",
             dump_dir, (unsigned)req->stage, (unsigned long long)req->code_hash);
    fp = fopen(path, "w");
    if (fp) {
        const vulkend_descriptor_layout_t layout = req->descriptor_layout.layout_valid
            ? req->descriptor_layout
            : vulkend_default_descriptor_layout();
        const uint32_t gpu_arch = (req->gpu_arch >= 9u && req->gpu_arch <= 14u) ? req->gpu_arch : 11u;
        fprintf(fp,
                "{\n"
                "  \"stage\": \"%s\",\n"
                "  \"stage_id\": %u,\n"
                "  \"gpu_arch\": %u,\n"
                "  \"code_hash\": \"0x%016llx\",\n"
                "  \"is_varying_only\": %s,\n"
                "  \"rt_count\": %u,\n"
                "  \"srt_ssbo_count\": %u,\n"
                "  \"workgroup_size\": [%u, %u, %u],\n"
                "  \"wls_size_bytes\": %u,\n"
                "  \"tls_size_bytes\": %u,\n"
                "  \"enable_bda_xlate_hook\": %s,\n"
                "  \"early_fragment_tests\": %s,\n"
                "  \"idvs_screen_space_pos\": %s,\n"
                "  \"idvs_depth_clamp_enable\": %s,\n"
                "  \"idvs_vary_fau_offset_words\": %u,\n"
                "  \"idvs_meta_fau_offset_words\": %u,\n"
                "  \"fs_frame_arg_fau_offset_words\": %u,\n"
                "  \"idvs_frag_var_f16_mask\": %u,\n"
                "  \"idvs_frag_var_mixed_flat_mask\": %u,\n"
                "  \"frag_rt_uint_mask\": %u,\n"
                "  \"frag_rt_swizzle\": [%u, %u, %u, %u, %u, %u, %u, %u],\n"
                "  \"frag_use_bda_tex\": %s,\n"
                "  \"tex_msaa_mask\": %u,\n"
                "  \"tex_uint_mask\": %u,\n"
                "  \"tex_msaa_log2\": [",
                stage_to_json_name(req->stage),
                (unsigned)req->stage,
                gpu_arch,
                (unsigned long long)req->code_hash,
                (req->stage == VULKEND_STAGE_VARYING) ? "true" : "false",
                req->rt_count ? req->rt_count : 1u,
                req->max_srt_tables ? req->max_srt_tables : 2u,
                req->workgroup_size[0] ? req->workgroup_size[0] : 1u,
                req->workgroup_size[1] ? req->workgroup_size[1] : 1u,
                req->workgroup_size[2] ? req->workgroup_size[2] : 1u,
                req->wls_size_bytes,
                req->tls_size_bytes,
                req->enable_bda_xlate_hook ? "true" : "false",
                req->early_fragment_tests ? "true" : "false",
                req->idvs_screen_space_pos ? "true" : "false",
                req->idvs_depth_clamp_enable ? "true" : "false",
                req->idvs_vary_fau_offset_words,
                req->idvs_meta_fau_offset_words,
                req->fs_frame_arg_fau_offset_words,
                req->idvs_frag_var_f16_mask,
                req->idvs_frag_var_mixed_flat_mask,
                (unsigned)req->frag_rt_uint_mask,
                (unsigned)(req->frag_rt_swizzle[0] ? (req->frag_rt_swizzle[0] & 0xFFFu) : 0x688u),
                (unsigned)(req->frag_rt_swizzle[1] ? (req->frag_rt_swizzle[1] & 0xFFFu) : 0x688u),
                (unsigned)(req->frag_rt_swizzle[2] ? (req->frag_rt_swizzle[2] & 0xFFFu) : 0x688u),
                (unsigned)(req->frag_rt_swizzle[3] ? (req->frag_rt_swizzle[3] & 0xFFFu) : 0x688u),
                (unsigned)(req->frag_rt_swizzle[4] ? (req->frag_rt_swizzle[4] & 0xFFFu) : 0x688u),
                (unsigned)(req->frag_rt_swizzle[5] ? (req->frag_rt_swizzle[5] & 0xFFFu) : 0x688u),
                (unsigned)(req->frag_rt_swizzle[6] ? (req->frag_rt_swizzle[6] & 0xFFFu) : 0x688u),
                (unsigned)(req->frag_rt_swizzle[7] ? (req->frag_rt_swizzle[7] & 0xFFFu) : 0x688u),
                req->frag_use_bda_tex ? "true" : "false",
                req->tex_msaa_mask,
                req->tex_uint_mask);
        for (uint32_t i = 0u; i < 32u; ++i) {
            fprintf(fp, "%s%u", i ? ", " : "", (unsigned)req->tex_msaa_log2[i]);
        }
        fprintf(fp,
                "],\n"
                "  \"vs_use_bda_attr\": %s,\n"
                "  \"compute_vertex_stage\": %s,\n"
                "  \"spd_hw_preload_mask\": %u,\n"
                "  \"spd_ftz_mode\": %u,\n"
                "  \"spd_suppress_nan\": %s,\n"
                "  \"spd_suppress_inf\": %s,\n"
                "  \"emit_float_controls\": %s,\n"
                "  \"enable_gpu_desc_walk\": %s,\n"
                "  \"enable_bda_tlb\": %s,\n"
                "  \"enable_bda_tlb_subgroup\": %s,\n"
                "  \"enable_direct_desc_fastpath\": %s,\n"
                "  \"direct_pka_aligned4\": %s,\n"
                "  \"descriptor_layout\": {\n"
                "    \"fau_set\": %u, \"fau_binding\": %u,\n"
                "    \"bda_table_set\": %u, \"bda_table_binding\": %u,\n"
                "    \"fault_fb_set\": %u, \"fault_fb_binding\": %u,\n"
                "    \"srt_ssbo_set\": %u, \"srt_ssbo_base_binding\": %u,\n"
                "    \"tex_set\": %u, \"storage_img_set\": %u\n"
                "  }\n"
                "}\n",
                req->vs_use_bda_attr ? "true" : "false",
                req->compute_vertex_stage ? "true" : "false",
                (unsigned)(req->spd_preload_mask & 0xFFFFu),
                (unsigned)(req->spd_ftz_mode & 3u),
                req->spd_suppress_nan ? "true" : "false",
                req->spd_suppress_inf ? "true" : "false",
                req->emit_float_controls ? "true" : "false",
                req->enable_gpu_desc_walk ? "true" : "false",
                req->enable_bda_tlb ? "true" : "false",
                req->enable_bda_tlb_subgroup ? "true" : "false",
                req->enable_direct_desc_fastpath ? "true" : "false",
                req->direct_pka_aligned4 ? "true" : "false",
                layout.fau_set, layout.fau_binding,
                layout.bda_table_set, layout.bda_table_binding,
                layout.fault_fb_set, layout.fault_fb_binding,
                layout.srt_ssbo_set, layout.srt_ssbo_base_binding,
                layout.tex_set, layout.storage_img_set);
        fclose(fp);
    }
    fprintf(stderr, "[vh_dump] stage=%u hash=0x%016llx code=%zu spv_words=%zu key=%02x%02x%02x%02x\n",
            (unsigned)req->stage, (unsigned long long)req->code_hash,
            req->code_bytes, wc,
            cache_key->bytes[0], cache_key->bytes[1], cache_key->bytes[2], cache_key->bytes[3]);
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

    switch (req->stage) {
        case VULKEND_STAGE_COMPUTE:
        case VULKEND_STAGE_VERTEX:
        case VULKEND_STAGE_FRAGMENT:
        case VULKEND_STAGE_BLEND:
        case VULKEND_STAGE_VARYING:
        case VULKEND_STAGE_PILOT:
            break;
        default:
            out->status = VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP;
            if (vctx) vctx->translate_unsupported_ops++;
            emit_v2s_diag(req->diag_sink, VULKEND_DIAG_WARNING, 0u,
                          "valhall2spirv: unsupported shader stage; falling back to nterp");
            return -1;
    }

    const vulkend_descriptor_layout_t layout = req->descriptor_layout.layout_valid
        ? req->descriptor_layout
        : vulkend_default_descriptor_layout();
    const uint32_t num_buffers = req->max_srt_tables
        ? req->max_srt_tables
        : ((vctx && vctx->default_num_buffers > 0u) ? vctx->default_num_buffers : 2u);
    const uint32_t gpu_arch = (req->gpu_arch >= 9u && req->gpu_arch <= 14u) ? req->gpu_arch : 11u;
    const uint32_t layout_hash = hash_descriptor_layout(
        &layout, num_buffers, req->enable_bda_xlate_hook, req->rt_count ? req->rt_count : 1u) ^
        (req->early_fragment_tests ? 0xE471F701u : 0u) ^
        (req->idvs_screen_space_pos ? 0x1D755C01u : 0u) ^
        (req->idvs_depth_clamp_enable ? 0xDC1A4902u : 0u) ^
        (req->idvs_vary_fau_offset_words * 0x01000193u) ^
        (req->idvs_frag_var_f16_mask * 0x9E3779B1u) ^
        (req->idvs_frag_var_mixed_flat_mask * 0x85EBCA6Bu) ^
        ((uint32_t)req->frag_rt_uint_mask * 0x85EBCA6Bu) ^
        (((uint32_t)(req->frag_rt_swizzle[0] ? (req->frag_rt_swizzle[0] & 0xFFFu) : 0x688u) |
          ((uint32_t)(req->frag_rt_swizzle[1] ? (req->frag_rt_swizzle[1] & 0xFFFu) : 0x688u) << 16)) * 0x9E3779B9u) ^
        (((uint32_t)(req->frag_rt_swizzle[2] ? (req->frag_rt_swizzle[2] & 0xFFFu) : 0x688u) |
          ((uint32_t)(req->frag_rt_swizzle[3] ? (req->frag_rt_swizzle[3] & 0xFFFu) : 0x688u) << 16)) * 0xC2B2AE35u) ^
        (((uint32_t)(req->frag_rt_swizzle[4] ? (req->frag_rt_swizzle[4] & 0xFFFu) : 0x688u) |
          ((uint32_t)(req->frag_rt_swizzle[5] ? (req->frag_rt_swizzle[5] & 0xFFFu) : 0x688u) << 16)) * 0x27D4EB2Fu) ^
        (((uint32_t)(req->frag_rt_swizzle[6] ? (req->frag_rt_swizzle[6] & 0xFFFu) : 0x688u) |
          ((uint32_t)(req->frag_rt_swizzle[7] ? (req->frag_rt_swizzle[7] & 0xFFFu) : 0x688u) << 16)) * 0x165667B1u) ^
        (req->frag_use_bda_tex ? 0x3C6EF372u : 0u) ^
        (req->tex_msaa_mask * 0x45D9F3Bu) ^
        (req->tex_uint_mask * 0x119DE1F3u) ^
        (req->tex_msaa_mask ? fnv1a_32_bytes(req->tex_msaa_log2, sizeof(req->tex_msaa_log2)) : 0u) ^
        (req->vs_use_bda_attr ? 0x517CC1B7u : 0u) ^
        (req->compute_vertex_stage ? 0x9E3779B5u : 0u) ^
        ((req->spd_preload_mask & 0xFFFFu) * 0x2545F491u) ^
        (((uint32_t)(req->spd_ftz_mode & 3u) |
          (req->spd_suppress_nan ? 4u : 0u) |
          (req->spd_suppress_inf ? 8u : 0u) |
          (req->emit_float_controls ? 16u : 0u)) * 0x94D049BBu) ^
        (req->enable_gpu_desc_walk ? 0x6A09E667u : 0u) ^
        (req->enable_bda_tlb ? 0xBB67AE85u : 0u) ^
        (req->enable_bda_tlb_subgroup ? 0x3C6EF373u : 0u) ^
        (req->mmu_mode_relaxed ? 0x9B05688Cu : 0u) ^
        (req->workgroup_size[0] * 0x27D4EB2Du) ^
        (req->workgroup_size[1] * 0x165667B1u) ^
        (req->workgroup_size[2] * 0xD3A2646Cu);
    vh_shader_cache_key_t cache_key;
    vh_shader_cache_make_key(
        (uint32_t)req->stage, gpu_arch, req->code, req->code_bytes,
        req->secondary_code, req->secondary_bytes, layout_hash, &cache_key);

    uint32_t *cached_words = NULL;
    size_t cached_wc = 0u;
    if (vh_shader_cache_lookup(&cache_key, &cached_words, &cached_wc) != 0) {
        maybe_dump_shader(req, &cache_key, cached_words, cached_wc);
        out->status = VULKEND_TRANSLATE_OK;
        out->words = cached_words;
        out->word_count = cached_wc;
        out->used_fau_words = req->fau_word_count;
        out->uses_bda = req->enable_bda_xlate_hook;
        out->uses_wls = (req->wls_size_bytes > 0u);
        out->uses_tls = (req->tls_size_bytes > 0u);
        if (vctx) {
            vctx->cache_hits++;
            vctx->translate_successes++;
        }
        return 0;
    }

    int32_t neg_status = 0;
    uint32_t neg_op = 0u;
    uint32_t neg_pc = 0u;
    if (vh_shader_cache_lookup_negative(&cache_key, &neg_status, &neg_op, &neg_pc) != 0) {
        out->status = (vulkend_translate_status_t)neg_status;
        out->unsupported_opcode = neg_op;
        out->fault_pc_offset = neg_pc;
        out->illegal_encoding = (out->status == VULKEND_TRANSLATE_ERR_ILLEGAL_ENC);
        if (vctx) vctx->negative_cache_hits++;
        return -1;
    }

    if (vctx) vctx->cache_misses++;

    vulkend_spirv_output_t cpp_out;
    memset(&cpp_out, 0, sizeof(cpp_out));
    int crc = vh_translate_vulkend_shader_c(req, &cpp_out);
    if (crc == 0 && cpp_out.words && cpp_out.word_count > 0) {
        vh_shader_cache_store(&cache_key, cpp_out.words, cpp_out.word_count);
        maybe_dump_shader(req, &cache_key, cpp_out.words, cpp_out.word_count);
        *out = cpp_out;
        if (vctx) vctx->translate_successes++;
        return 0;
    }

    *out = cpp_out;
    if (out->status == VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP) {
        valhall_to_spirv_record_unsupported_op(vctx, out->unsupported_opcode);
        vh_shader_cache_store_negative(&cache_key, (int32_t)out->status,
                                       out->unsupported_opcode, out->fault_pc_offset);
        char msg[128];
        snprintf(msg, sizeof(msg),
                 "valhall2spirv: unsupported Valhall opcode 0x%03x at PC=0x%04x",
                 out->unsupported_opcode, out->fault_pc_offset);
        emit_v2s_diag(req->diag_sink, VULKEND_DIAG_WARNING, out->fault_pc_offset, msg);
    } else if (out->status == VULKEND_TRANSLATE_ERR_OUT_OF_MEMORY) {
        out->illegal_encoding = false;
        emit_v2s_diag(req->diag_sink, VULKEND_DIAG_ERROR, out->fault_pc_offset,
                      "valhall2spirv: out of memory during translation");
    } else if (out->status == VULKEND_TRANSLATE_ERR_ILLEGAL_ENC) {
        out->illegal_encoding = true;
        if (vctx) vctx->translate_illegal_encs++;
        vh_shader_cache_store_negative(&cache_key, (int32_t)out->status,
                                       out->unsupported_opcode, out->fault_pc_offset);
        emit_v2s_diag(req->diag_sink, VULKEND_DIAG_ERROR, out->fault_pc_offset,
                      "valhall2spirv: illegal instruction encoding");
    } else if (out->status == VULKEND_TRANSLATE_ERR_CFG_IRREDUCIBLE) {
        out->illegal_encoding = false;
        emit_v2s_diag(req->diag_sink, VULKEND_DIAG_ERROR, out->fault_pc_offset,
                      "valhall2spirv: irreducible CFG could not be structurized");
    } else {
        out->status = VULKEND_TRANSLATE_ERR_INTERNAL;
        out->illegal_encoding = false;
        emit_v2s_diag(req->diag_sink, VULKEND_DIAG_ERROR, out->fault_pc_offset,
                      "valhall2spirv: internal translation or SPIR-V validation error");
    }
    return -1;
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
    ops.compiler_build_hash = VALHALL2SPIRV_COMPILER_BUILD_HASH;
    return ops;
}

int valhall_to_spirv_translate_ex(const uint8_t *valhall_code,
                                  size_t max_bytes,
                                  const struct valhall_to_spirv_options *opts,
                                  struct valhall_to_spirv_result *out) {
    if (!valhall_code || !out || max_bytes < 8u) return -EINVAL;
    memset(out, 0, sizeof(*out));

    const uint32_t stage = opts ? opts->stage : VH_STAGE_COMPUTE;
    const uint32_t num_buffers = (opts && opts->num_buffers > 0u) ? opts->num_buffers : 2u;

    if (g_custom_backend && stage == VH_STAGE_COMPUTE &&
        (!opts || (!opts->secondary_code && !opts->enable_bda_xlate_hook))) {
        return g_custom_backend(valhall_code, max_bytes, num_buffers, out);
    }

    vulkend_shader_request_t req;
    memset(&req, 0, sizeof(req));
    req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    req.gpu_arch = 11u;
    switch (stage) {
        case VH_STAGE_COMPUTE:  req.stage = VULKEND_STAGE_COMPUTE;  break;
        case VH_STAGE_VERTEX:   req.stage = VULKEND_STAGE_VERTEX;   break;
        case VH_STAGE_FRAGMENT: req.stage = VULKEND_STAGE_FRAGMENT; break;
        case VH_STAGE_BLEND:    req.stage = VULKEND_STAGE_BLEND;    break;
        case VH_STAGE_VARYING:  req.stage = VULKEND_STAGE_VARYING;  break;
        case VH_STAGE_PILOT:    req.stage = VULKEND_STAGE_PILOT;    break;
        default:                return -ENOTSUP;
    }
    req.code = valhall_code;
    req.code_bytes = max_bytes & ~((size_t)7u);
    req.max_srt_tables = num_buffers;
    req.descriptor_layout = vulkend_default_descriptor_layout();
    if (opts) {
        req.secondary_code = opts->secondary_code;
        req.secondary_bytes = opts->secondary_bytes;
        req.enable_bda_xlate_hook = opts->enable_bda_xlate_hook;
        req.early_fragment_tests = opts->early_fragment_tests;
        req.fau_word_count = opts->fau_word_count;
        req.descriptor_layout.srt_ssbo_set = opts->srt_descriptor_set;
        if (opts->srt_descriptor_set == 0u && opts->fau_word_count == 0u) {
            req.descriptor_layout.fau_set = 1u;
        }
        req.descriptor_layout.bda_table_set = opts->bda_descriptor_set;
        if (opts->bda_radix_binding > 0u) {
            req.descriptor_layout.bda_table_binding = opts->bda_radix_binding;
        }
        if (opts->fault_fb_binding > 0u) {
            req.descriptor_layout.fault_fb_binding = opts->fault_fb_binding;
        }
    }

    vulkend_spirv_output_t spv_out;
    memset(&spv_out, 0, sizeof(spv_out));
    int rc = v2s_translate_to_spirv(NULL, &req, &spv_out);
    if (rc != 0 || !spv_out.words || spv_out.word_count == 0u) {
        out->first_unsupported_op = spv_out.unsupported_opcode;
        out->fault_pc_offset = spv_out.fault_pc_offset;
        free(spv_out.words);
        if (spv_out.status == VULKEND_TRANSLATE_ERR_OUT_OF_MEMORY) return -ENOMEM;
        if (spv_out.status == VULKEND_TRANSLATE_ERR_UNSUPPORTED_OP) return -ENOTSUP;
        return -EINVAL;
    }

    out->words = spv_out.words;
    out->word_count = spv_out.word_count;
    out->translated_insns = (uint32_t)(req.code_bytes / 8u);
    out->saw_store = (spv_out.used_ssbo_mask != 0u) || spv_out.uses_bda;
    out->uses_bda = spv_out.uses_bda;
    out->chained_secondary = (req.secondary_code != NULL && req.secondary_bytes > 0u);
    return 0;
}

int valhall_to_spirv_translate(const uint8_t *valhall_code,
                               size_t max_bytes,
                               uint32_t num_buffers,
                               struct valhall_to_spirv_result *out) {
    struct valhall_to_spirv_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.stage = VH_STAGE_COMPUTE;
    opts.num_buffers = num_buffers;
    opts.srt_descriptor_set = 0u;
    return valhall_to_spirv_translate_ex(valhall_code, max_bytes, &opts, out);
}

void valhall_to_spirv_free(struct valhall_to_spirv_result *res) {
    if (!res) return;
    free(res->words);
    res->words = NULL;
    res->word_count = 0;
}

#ifdef V2S_SANCOV_WEAK_STUBS
/* Weak fallback stubs so non-fuzzer binaries linking an instrumented
 * libvalhall2spirv.a resolve SanCov symbols without pulling in tools/fuzzer/.
 * panthor_fuzzer overrides these with strong definitions in coverage_map.cpp. */
__attribute__((weak, no_sanitize_coverage))
void __sanitizer_cov_trace_pc(void) {}

__attribute__((weak, no_sanitize_coverage))
void __sanitizer_cov_trace_pc_guard_init(uint32_t *start, uint32_t *stop) {
    (void)start;
    (void)stop;
}

__attribute__((weak, no_sanitize_coverage))
void __sanitizer_cov_trace_pc_guard(uint32_t *guard) {
    (void)guard;
}
#endif

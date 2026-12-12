#include "valhall_to_spirv_vulkend.h"

#include <stdlib.h>
#include <string.h>

static int v2s_translate_to_spirv(void *ctx,
                                  const vulkend_shader_request_t *req,
                                  vulkend_spirv_output_t *out) {
    valhall_to_spirv_vulkend_ctx_t *vctx = (valhall_to_spirv_vulkend_ctx_t *)ctx;
    if (vctx) vctx->translate_calls++;

    if (!req || !out) return -1;
    memset(out, 0, sizeof(*out));

    if (req->abi_version != VULKEND_SHADER_PROVIDER_ABI_VERSION ||
        !req->code || req->code_bytes == 0 || (req->code_bytes % 8u) != 0) {
        out->illegal_encoding = true;
        return -1;
    }

    if (req->stage != VULKEND_STAGE_COMPUTE) {
        /* valhall2spirv currently translates Valhall compute kernels. */
        return -1;
    }

    uint32_t num_buffers = req->max_srt_tables;
    if (num_buffers == 0) {
        num_buffers = (vctx && vctx->default_num_buffers > 0) ? vctx->default_num_buffers : 2u;
    }
    if (num_buffers > 16u) num_buffers = 16u;

    struct valhall_to_spirv_result res;
    memset(&res, 0, sizeof(res));
    if (valhall_to_spirv_translate(req->code, req->code_bytes, num_buffers, &res) != 0 ||
        !res.words || res.word_count == 0) {
        valhall_to_spirv_free(&res);
        out->illegal_encoding = true;
        return -1;
    }

    /* Remap standalone Set 0 SSBO decorations to vulkend's Set 1 SRT SSBO ABI. */
    for (size_t off = 5u; off < res.word_count; ) {
        uint32_t hdr = res.words[off];
        uint32_t wc = hdr >> 16;
        uint32_t op = hdr & 0xFFFFu;
        if (wc == 0 || off + wc > res.word_count) break;
        if (op == 71u && wc == 4u && res.words[off + 2u] == 34u && res.words[off + 3u] == 0u) {
            res.words[off + 3u] = 1u;
        }
        off += wc;
    }

    out->words = res.words;
    out->word_count = res.word_count;
    out->used_fau_words = req->fau_word_count;
    out->used_ssbo_mask = (num_buffers >= 32u) ? 0xFFFFFFFFu : ((1u << num_buffers) - 1u);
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

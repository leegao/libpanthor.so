/*
 * Checkpoint v196 regression tests:
 *   1. RAW64 (RG32_UINT, mali_fmt=141) BLEND lowering with sr_cnt=2 & frag_rt_uint_mask=1:
 *      verifies valhall2spirv compiles cleanly and skips f16-pair unpacking
 *      (GLSLstd450::UnpackHalf2x16 = 62) when targeting an integer RT, whereas
 *      float RT (frag_rt_uint_mask=0) performs f16-pair unpacking.
 *   2. Corrupt/uninitialized AFBC header tolerance:
 *      verifies vulkend_afbc_decode rejects raw pixel bytes (0xff7f853a x4) with
 *      VULKEND_FAULT_DATA_INVALID.
 */
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_shader_provider.h"
#include "valhall_to_spirv_vulkend.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static bool spirv_contains_ext_inst(const uint32_t *words, size_t count, uint32_t ext_op) {
    /* OpExtInst = opcode 12 (word0 = (len << 16) | 12), word4 = ext_op */
    for (size_t i = 5; i < count; ) {
        uint32_t w0 = words[i];
        uint32_t len = w0 >> 16;
        uint32_t op = w0 & 0xFFFFu;
        if (len == 0u || i + len > count) break;
        if (op == 12u && len >= 5u && words[i + 4u] == ext_op) {
            return true;
        }
        i += len;
    }
    return false;
}

static void test_v196_raw64_blend_uint_rt_no_f16_unpack() {
    /* Valhall v11 BLEND fixed match bits = 0x007f400030000000ULL, flow=8 (END),
     * sr_reg=r0 (bits 40..45=0), sr_cnt=2 (bits 33..35=2), rt=0 (bits 8..10=0). */
    const uint64_t code[1] = {
        0x007f400030000000ULL | (8ULL << 59) | (0ULL << 40) | (2ULL << 33),
    };

    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();
    valhall_to_spirv_vulkend_ctx_t ctx{};

    auto compile = [&](uint8_t uint_mask) -> std::vector<uint32_t> {
        vulkend_shader_request_t req{};
        req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        req.descriptor_layout = vulkend_default_descriptor_layout();
        req.code = reinterpret_cast<const uint8_t *>(code);
        req.code_bytes = sizeof(code);
        req.stage = VULKEND_STAGE_FRAGMENT;
        req.gpu_arch = 11u;
        req.rt_count = 1u;
        req.frag_rt_uint_mask = uint_mask;

        vulkend_spirv_output_t res{};
        int st = ops.translate_to_spirv(&ctx, &req, &res);
        assert(st == VULKEND_TRANSLATE_OK);
        assert(res.words != nullptr && res.word_count > 5u);
        std::vector<uint32_t> out(res.words, res.words + res.word_count);
        if (ops.free_spirv) ops.free_spirv(&ctx, &res);
        return out;
    };

    std::vector<uint32_t> spv_uint = compile(1u);
    std::vector<uint32_t> spv_float = compile(0u);
    /* GLSLstd450::UnpackHalf2x16 = 62. Integer RT (RAW64 -> RG32_UINT) must pass
     * raw u32 words without f16 unpacking; float RT with sr_cnt=2 unpacks f16 pairs. */
    assert(!spirv_contains_ext_inst(spv_uint.data(), spv_uint.size(), 62u));
    assert(spirv_contains_ext_inst(spv_float.data(), spv_float.size(), 62u));
    assert(spv_uint.size() < spv_float.size());
    std::fprintf(stderr, "[test_vulkend_v196] PASS: test_v196_raw64_blend_uint_rt_no_f16_unpack (uint=%zu words < float=%zu words)\n",
                 spv_uint.size(), spv_float.size());
}

static void test_v196_afbc_corrupt_header_rejected_by_decoder() {
    vulkend_afbc_desc_t d{};
    d.width = 32;
    d.height = 32;
    d.bpp = 4;
    d.sb_size = VULKEND_AFBC_SB_16X16;
    d.ytr = true;
    d.tiled_headers = true;

    size_t hdr = 0, body = 0, total = 0;
    assert(vulkend_afbc_calc_layout(&d, &hdr, &body, &total) == VULKEND_FAULT_NONE);
    std::vector<uint8_t> corrupt(total, 0u);
    const uint32_t raw_px = 0xff7f853au;
    for (size_t off = 0; off + 4u <= total; off += 4u) {
        std::memcpy(corrupt.data() + off, &raw_px, 4u);
    }
    std::vector<uint8_t> lin(32u * 32u * 4u, 0xABu);
    vulkend_fault_kind_t fk = vulkend_afbc_decode(&d, corrupt.data(), corrupt.size(), lin.data(), 32u * 4u);
    assert(fk == VULKEND_FAULT_DATA_INVALID);
    std::fprintf(stderr, "[test_vulkend_v196] PASS: test_v196_afbc_corrupt_header_rejected_by_decoder\n");
}

int main() {
    test_v196_raw64_blend_uint_rt_no_f16_unpack();
    test_v196_afbc_corrupt_header_rejected_by_decoder();
    return 0;
}

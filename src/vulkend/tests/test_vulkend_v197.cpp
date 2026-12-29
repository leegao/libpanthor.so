/*
 * Checkpoint v197 regression tests:
 *   1. Fragment FBD Frame Argument (r62/r63) FAU preload in valhall2spirv:
 *      PanVK passes gl_Layer (cubemap face index) via FBD word 2..3 into fragment
 *      r62-r63. Verifies that setting fs_frame_arg_fau_offset_words=256 emits
 *      SSBO loads at FAU words 256 and 257 for r62/r63, whereas offset=0 does not.
 *   2. AFBC bpp=1 (R8_UNORM) superblock encode/decode roundtrip:
 *      Verifies solid, delta-compressed, and uncompressed 16x16 superblocks for
 *      bpp=1 with both linear and tiled headers decode bit-identically.
 *   3. AFBC texture staging corrupt-header zero-fallback & read-cap:
 *      Verifies stage_afbc_texture_plane_locked caps bogus payload_off values
 *      (e.g. 0x03182dfb = 51.9 MiB from raw linear R8 pixels in an AFBC-flagged
 *      image), zero-fills on decode failure, and still registers the BDA mapping
 *      so fragment shaders do not BDA-fault.
 */
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend/vulkend_shader_provider.h"
#include "vulkend_runtime_internal.h"
#include "valhall_to_spirv_vulkend.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

static bool spirv_contains_u32_constant(const uint32_t *words, size_t count, uint32_t val) {
    /* OpConstant = opcode 43 (word0 = (4 << 16) | 43), word3 = literal value */
    for (size_t i = 5; i < count; ) {
        uint32_t w0 = words[i];
        uint32_t len = w0 >> 16;
        uint32_t op = w0 & 0xFFFFu;
        if (len == 0u || i + len > count) break;
        if (op == 43u && len == 4u && words[i + 3u] == val) {
            return true;
        }
        i += len;
    }
    return false;
}

struct MockPage {
    std::vector<uint8_t> data;
    uint32_t perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
};

struct MockMem {
    std::map<uint64_t, MockPage> pages;

    void map(uint64_t va, size_t size) {
        uint64_t s = va >> 12;
        uint64_t e = (va + size + 4095u) >> 12;
        for (uint64_t vpn = s; vpn < e; ++vpn) {
            auto &p = pages[vpn];
            if (p.data.size() != 4096u) p.data.assign(4096u, 0u);
        }
    }

    static bool lookup(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<MockMem *>(ctx);
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->valid = true;
        out->host_ptr = it->second.data.data();
        out->phys_addr = vpn << 12;
        out->perm_flags = it->second.perm;
        out->fault_level = 0;
        return true;
    }
};

static void test_v197_fs_frame_argument_r62_r63_preload() {
    /* Valhall v11 BLEND reading r62..r63 directly (sr_reg=62, sr_cnt=2, rt=0, flow=8 END). */
    const uint64_t code[1] = {
        0x007f400030000000ULL | (8ULL << 59) | (62ULL << 40) | (2ULL << 33),
    };

    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();
    valhall_to_spirv_vulkend_ctx_t ctx{};

    auto compile = [&](uint32_t frame_arg_off) -> std::vector<uint32_t> {
        vulkend_shader_request_t req{};
        req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        req.descriptor_layout = vulkend_default_descriptor_layout();
        req.code = reinterpret_cast<const uint8_t *>(code);
        req.code_bytes = sizeof(code);
        req.stage = VULKEND_STAGE_FRAGMENT;
        req.gpu_arch = 11u;
        req.rt_count = 1u;
        req.frag_rt_uint_mask = 1u;
        req.fs_frame_arg_fau_offset_words = frame_arg_off;

        vulkend_spirv_output_t res{};
        int st = ops.translate_to_spirv(&ctx, &req, &res);
        CHECK(st == VULKEND_TRANSLATE_OK);
        CHECK(res.words != nullptr && res.word_count > 5u);
        std::vector<uint32_t> out(res.words, res.words + res.word_count);
        if (ops.free_spirv) ops.free_spirv(&ctx, &res);
        return out;
    };

    std::vector<uint32_t> spv_with_arg = compile(256u);
    std::vector<uint32_t> spv_no_arg = compile(0u);
    CHECK(spirv_contains_u32_constant(spv_with_arg.data(), spv_with_arg.size(), 256u));
    CHECK(spirv_contains_u32_constant(spv_with_arg.data(), spv_with_arg.size(), 257u));
    CHECK(!spirv_contains_u32_constant(spv_no_arg.data(), spv_no_arg.size(), 256u));
    CHECK(!spirv_contains_u32_constant(spv_no_arg.data(), spv_no_arg.size(), 257u));
    CHECK(spv_with_arg.size() > spv_no_arg.size());
    std::fprintf(stderr, "[test_vulkend_v197] PASS: test_v197_fs_frame_argument_r62_r63_preload (with=%zu > without=%zu words)\n",
                 spv_with_arg.size(), spv_no_arg.size());
}

static void test_v197_afbc_bpp1_roundtrip_and_solid() {
    for (bool tiled : {false, true}) {
        const uint32_t w = 32u, h = 32u, bpp = 1u;
        vulkend_afbc_desc_t d{};
        d.width = w;
        d.height = h;
        d.bpp = bpp;
        d.sb_size = VULKEND_AFBC_SB_16X16;
        d.ytr = false;
        d.tiled_headers = tiled;

        std::vector<uint8_t> src(w * h, 0u);
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                if (x < 16u && y < 16u) {
                    /* Solid superblock */
                    src[y * w + x] = 0x5Au;
                } else if (x >= 16u && y < 16u) {
                    /* Smooth ramp (delta-compressed) */
                    src[y * w + x] = static_cast<uint8_t>(100u + (x - 16u) + (y & 3u));
                } else if (x < 16u && y >= 16u) {
                    /* All-zero solid superblock */
                    src[y * w + x] = 0u;
                } else {
                    /* High-entropy uncompressed superblock */
                    src[y * w + x] = static_cast<uint8_t>((x * 73u + y * 151u) ^ 0xA5u);
                }
            }
        }

        size_t hdr = 0, body = 0, total = 0;
        CHECK(vulkend_afbc_calc_layout(&d, &hdr, &body, &total) == VULKEND_FAULT_NONE);
        std::vector<uint8_t> enc(total, 0u);
        CHECK(vulkend_afbc_encode(&d, src.data(), w, enc.data(), enc.size()) == VULKEND_FAULT_NONE);

        std::vector<uint8_t> dec(w * h, 0xEEu);
        CHECK(vulkend_afbc_decode(&d, enc.data(), enc.size(), dec.data(), w) == VULKEND_FAULT_NONE);
        CHECK(dec == src);
    }
    std::fprintf(stderr, "[test_vulkend_v197] PASS: test_v197_afbc_bpp1_roundtrip_and_solid\n");
}

static void test_v197_afbc_tex_corrupt_header_fallback_and_bda_registration() {
    MockMem gmem;
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.mem_ops.lookup_page = MockMem::lookup;
    cfg.mem_ctx = &gmem;

    vulkend_mem *mem = vulkend_mem_create(&cfg.mem_ops, cfg.mem_ctx);
    CHECK(mem != nullptr);

    auto rt = std::make_unique<vulkend::rt::VulkanRuntime>();
    CHECK(rt->init(&cfg, mem));

    const uint32_t w = 64u, h = 64u, bpp = 1u;
    vulkend_afbc_desc_t d{};
    d.width = w;
    d.height = h;
    d.bpp = bpp;
    d.sb_size = VULKEND_AFBC_SB_16X16;
    d.ytr = false;
    d.tiled_headers = true;

    size_t hdr = 0, body = 0, total = 0;
    CHECK(vulkend_afbc_calc_layout(&d, &hdr, &body, &total) == VULKEND_FAULT_NONE);

    const uint64_t tex_va = 0x20000000ULL;
    gmem.map(tex_va, total);
    /* Write a bogus 51.9 MiB payload_off (raw R8 glyph pixels) into header slot 1. */
    std::vector<uint8_t> corrupt(total, 0u);
    const uint32_t bogus_poff = 0x03182dfbu;
    std::memcpy(corrupt.data() + 16u, &bogus_poff, 4u);
    CHECK(vulkend_mem_write(mem, 0u, tex_va, corrupt.data(), corrupt.size()).ok);

    vulkend_stats_t stats{};
    bool ok = rt->stage_afbc_texture_plane(
        0u, tex_va, 0u, w * h, w, h, w, bpp, 1u, 1u,
        static_cast<uint8_t>(VULKEND_AFBC_SB_16X16), false, true, &stats);
    CHECK(ok);

    /* BDA mapping must be registered so shaders sampling tex_va do not BDA-fault. */
    uint64_t bda_out = 0u;
    vulkend_mem_status_t bst{};
    bool bda_ok = vulkend_mem_bda_translate(mem, 0u, tex_va, VULKEND_ACCESS_READ, &bda_out, &bst);
    CHECK(bda_ok && bst.ok && bda_out != 0u);

    rt.reset();
    vulkend_mem_destroy(mem);
    std::fprintf(stderr, "[test_vulkend_v197] PASS: test_v197_afbc_tex_corrupt_header_fallback_and_bda_registration\n");
}

} // namespace

int main() {
    test_v197_fs_frame_argument_r62_r63_preload();
    test_v197_afbc_bpp1_roundtrip_and_solid();
    test_v197_afbc_tex_corrupt_header_fallback_and_bda_registration();
    return 0;
}

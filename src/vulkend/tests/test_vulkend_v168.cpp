/**
 * Checkpoint v168 regression test (Cluster C — Multi-Layer AFBC Texture Staging & Cache):
 *   Verifies that VulkanRuntime::stage_afbc_texture_plane_locked (shared by both graphics
 *   fragment shaders in vulkend_state.cpp and compute shaders in vulkend_runtime.cpp):
 *     1. Decodes ALL layers of a 4-layer 64x64 AFBC 2D Texture Array (Dolphin caustic shape)
 *        using per-layer Plane Descriptors at surfaces_va, not just layer 0.
 *     2. Hits the content-hashed AFBC decoded-layer cache on repeated passes of static layers
 *        (hits == 4, misses == 4 on Pass 2).
 *     3. Automatically invalidates and re-decodes a single mutated layer when guest memory
 *        changes while preserving cache hits on untouched layers (hits == 7, misses == 5).
 */
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend_runtime_internal.h"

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

static std::vector<uint8_t> encode_solid_afbc_layer(uint32_t w, uint32_t h,
                                                    uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    const uint32_t bpp = 4u;
    const uint32_t row_stride = w * bpp;
    std::vector<uint8_t> lin(static_cast<size_t>(h) * row_stride);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        lin[i * 4u + 0u] = r;
        lin[i * 4u + 1u] = g;
        lin[i * 4u + 2u] = b;
        lin[i * 4u + 3u] = a;
    }
    vulkend_afbc_desc_t ad{};
    ad.width = w;
    ad.height = h;
    ad.bpp = bpp;
    ad.sb_size = VULKEND_AFBC_SB_16X16;
    ad.ytr = false;
    ad.tiled_headers = false;
    size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
    CHECK(vulkend_afbc_calc_layout(&ad, &hdr_bytes, &body_off, &total_bytes) == VULKEND_FAULT_NONE);
    std::vector<uint8_t> afbc(total_bytes, 0u);
    CHECK(vulkend_afbc_encode(&ad, lin.data(), row_stride, afbc.data(), afbc.size()) == VULKEND_FAULT_NONE);
    return afbc;
}

} // namespace

int main() {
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

    const uint32_t w = 64u, h = 64u, bpp = 4u;
    const uint32_t row_stride = w * bpp;
    const uint32_t layers = 4u;
    const size_t layer_bytes = static_cast<size_t>(h) * row_stride;
    const size_t total_linear_bytes = static_cast<size_t>(layers) * layer_bytes;

    const uint8_t colors[4][4] = {
        {220, 20,  20,  255}, // Layer 0: red
        {20,  220, 20,  255}, // Layer 1: green
        {20,  20,  220, 255}, // Layer 2: blue
        {230, 230, 20,  255}, // Layer 3: yellow
    };

    const uint64_t surfaces_va = 0x100000ULL;
    gmem.map(surfaces_va, 4096u);
    uint64_t layer_vas[4] = {0x200000ULL, 0x240000ULL, 0x280000ULL, 0x2C0000ULL};

    for (uint32_t l = 0u; l < layers; ++l) {
        auto afbc = encode_solid_afbc_layer(w, h, colors[l][0], colors[l][1], colors[l][2], colors[l][3]);
        gmem.map(layer_vas[l], afbc.size() + 4096u);
        CHECK(vulkend_mem_write(mem, 0u, layer_vas[l], afbc.data(), afbc.size()).ok);

        // Write 32-byte Valhall Plane Descriptor (lp[0]=flags, lp[2]=va_lo, lp[3]=va_hi).
        uint32_t lp[8] = {};
        lp[0] = (static_cast<uint32_t>(VULKEND_AFBC_SB_16X16) << 8);
        lp[2] = static_cast<uint32_t>(layer_vas[l] & 0xFFFFFFFFu);
        lp[3] = static_cast<uint32_t>((layer_vas[l] >> 32) & 0xFFFFu);
        CHECK(vulkend_mem_write(mem, 0u, surfaces_va + static_cast<uint64_t>(l) * 32ULL, lp, sizeof(lp)).ok);
    }

    auto verify_arena_layers = [&](const uint8_t expected[4][4]) {
        uint64_t reg_bda = 0u;
        CHECK(vulkend_mem_bda_probe(mem, 0u, layer_vas[0], VULKEND_ACCESS_READ, &reg_bda));
        CHECK(reg_bda >= rt->arena_slab_bda());
        const uint8_t *base = static_cast<const uint8_t *>(rt->arena_slab_mapped()) + (reg_bda - rt->arena_slab_bda());
        for (uint32_t l = 0u; l < layers; ++l) {
            const uint8_t *px = base + static_cast<size_t>(l) * layer_bytes + (17u * row_stride + 23u * 4u);
            CHECK(px[0] == expected[l][0] && px[1] == expected[l][1] &&
                  px[2] == expected[l][2] && px[3] == expected[l][3]);
        }
    };

    vulkend_stats_t stats{};
    // Pass 1: Cold cache -> decodes all 4 layers (4 misses, 0 hits).
    CHECK(rt->stage_afbc_texture_plane(
        0u, layer_vas[0], surfaces_va, total_linear_bytes,
        w, h, row_stride, bpp, layers, 1u,
        static_cast<uint8_t>(VULKEND_AFBC_SB_16X16), false, false, &stats));
    CHECK(rt->afbc_decoded_cache_misses() == 4u);
    CHECK(rt->afbc_decoded_cache_hits() == 0u);
    verify_arena_layers(colors);
    std::printf("[PASS] Pass 1: 4-layer 64x64 AFBC 2D array decoded all 4 layers cleanly (misses=4 hits=0).\n");

    // Pass 2: Static texture -> all 4 layers hit decoded-layer cache (0 new decodes).
    CHECK(rt->stage_afbc_texture_plane(
        0u, layer_vas[0], surfaces_va, total_linear_bytes,
        w, h, row_stride, bpp, layers, 1u,
        static_cast<uint8_t>(VULKEND_AFBC_SB_16X16), false, false, &stats));
    CHECK(rt->afbc_decoded_cache_misses() == 4u);
    CHECK(rt->afbc_decoded_cache_hits() == 4u);
    verify_arena_layers(colors);
    std::printf("[PASS] Pass 2: Static 4-layer AFBC array hit decoded-layer cache (misses=4 hits=4).\n");

    // Pass 3: Mutate Layer 2 in guest RAM -> Layer 2 misses & re-decodes; Layers 0, 1, 3 hit cache.
    uint8_t updated_colors[4][4];
    std::memcpy(updated_colors, colors, sizeof(colors));
    updated_colors[2][0] = 240; updated_colors[2][1] = 10; updated_colors[2][2] = 240; updated_colors[2][3] = 255;
    auto afbc_l2_new = encode_solid_afbc_layer(w, h, 240, 10, 240, 255);
    CHECK(vulkend_mem_write(mem, 0u, layer_vas[2], afbc_l2_new.data(), afbc_l2_new.size()).ok);

    CHECK(rt->stage_afbc_texture_plane(
        0u, layer_vas[0], surfaces_va, total_linear_bytes,
        w, h, row_stride, bpp, layers, 1u,
        static_cast<uint8_t>(VULKEND_AFBC_SB_16X16), false, false, &stats));
    CHECK(rt->afbc_decoded_cache_misses() == 5u);
    CHECK(rt->afbc_decoded_cache_hits() == 7u);
    verify_arena_layers(updated_colors);
    std::printf("[PASS] Pass 3: Mutated Layer 2 auto-invalidated & re-decoded while Layers 0/1/3 hit cache (misses=5 hits=7).\n");

    // Pass 4 (v177): Partial 64 KiB prefix already staged must NOT prevent staging a >4 MiB contiguous span.
    {
        const uint64_t kBigBo = 0x0000000200000000ULL;
        const size_t kBigBytes = 5u * 1024u * 1024u; // 5 MiB (> 64 KiB and > 4 MiB)
        gmem.map(kBigBo, kBigBytes);

        // First stage only the 64 KiB prefix (mirrors fs_fau_words kMaxFragFauSpan = 64 KiB).
        CHECK(rt->stage_bda_pages_ro_for_test(0u, kBigBo, 65536u, &stats));
        uint64_t bda0 = 0u, bda64k = 0u, bda4m = 0u;
        CHECK(vulkend_mem_bda_probe(mem, 0u, kBigBo, VULKEND_ACCESS_READ, &bda0));
        CHECK(!vulkend_mem_bda_probe(mem, 0u, kBigBo + 65536u, VULKEND_ACCESS_READ, &bda64k));

        // Now stage the full 5 MiB span across the already-staged 64 KiB prefix.
        CHECK(rt->stage_bda_pages_ro_for_test(0u, kBigBo, kBigBytes, &stats));
        CHECK(vulkend_mem_bda_probe(mem, 0u, kBigBo + 65536u, VULKEND_ACCESS_READ, &bda64k));
        CHECK(vulkend_mem_bda_probe(mem, 0u, kBigBo + 0x420000ULL, VULKEND_ACCESS_READ, &bda4m));
        std::printf("[PASS] Pass 4 (v177): 5 MiB BDA span staged cleanly past pre-staged 64 KiB prefix & 4 MiB mark.\n");
    }

    rt.reset();
    vulkend_mem_destroy(mem);
    std::printf("ALL test_vulkend_v168 PASSED\n");
    return 0;
}

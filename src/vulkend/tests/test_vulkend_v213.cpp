#include <unistd.h>
#include <fstream>
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <array>
#include <vector>

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);\
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

// Validated SPIR-V 1.6 vertex shader:
//   location 0: vec2 pos (per-vertex)
//   location 1: vec4 color (per-instance)
//   output location 0: vec4 color
static const uint32_t kVertInstSpv[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x0000001Bu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x0009000Fu, 0x00000000u,
    0x00000001u, 0x6E69616Du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00050048u, 0x00000006u, 0x00000000u, 0x0000000Bu, 0x00000000u,
    0x00030047u, 0x00000006u, 0x00000002u, 0x00040047u, 0x00000003u, 0x0000001Eu,
    0x00000000u, 0x00040047u, 0x00000004u, 0x0000001Eu, 0x00000001u, 0x00040047u,
    0x00000005u, 0x0000001Eu, 0x00000000u, 0x00020013u, 0x00000007u, 0x00030021u,
    0x00000008u, 0x00000007u, 0x00030016u, 0x00000009u, 0x00000020u, 0x00040015u,
    0x0000000Au, 0x00000020u, 0x00000001u, 0x00040017u, 0x0000000Bu, 0x00000009u,
    0x00000002u, 0x00040017u, 0x0000000Cu, 0x00000009u, 0x00000004u, 0x0003001Eu,
    0x00000006u, 0x0000000Cu, 0x00040020u, 0x0000000Du, 0x00000003u, 0x00000006u,
    0x00040020u, 0x0000000Eu, 0x00000003u, 0x0000000Cu, 0x00040020u, 0x0000000Fu,
    0x00000001u, 0x0000000Bu, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000Cu,
    0x0004003Bu, 0x0000000Du, 0x00000002u, 0x00000003u, 0x0004003Bu, 0x0000000Fu,
    0x00000003u, 0x00000001u, 0x0004003Bu, 0x00000010u, 0x00000004u, 0x00000001u,
    0x0004003Bu, 0x0000000Eu, 0x00000005u, 0x00000003u, 0x0004002Bu, 0x0000000Au,
    0x00000011u, 0x00000000u, 0x0004002Bu, 0x00000009u, 0x00000012u, 0x00000000u,
    0x0004002Bu, 0x00000009u, 0x00000013u, 0x3F800000u, 0x00050036u, 0x00000007u,
    0x00000001u, 0x00000000u, 0x00000008u, 0x000200F8u, 0x00000014u, 0x0004003Du,
    0x0000000Bu, 0x00000015u, 0x00000003u, 0x0004003Du, 0x0000000Cu, 0x00000016u,
    0x00000004u, 0x00050051u, 0x00000009u, 0x00000017u, 0x00000015u, 0x00000000u,
    0x00050051u, 0x00000009u, 0x00000018u, 0x00000015u, 0x00000001u, 0x00070050u,
    0x0000000Cu, 0x00000019u, 0x00000017u, 0x00000018u, 0x00000012u, 0x00000013u,
    0x00050041u, 0x0000000Eu, 0x0000001Au, 0x00000002u, 0x00000011u, 0x0003003Eu,
    0x0000001Au, 0x00000019u, 0x0003003Eu, 0x00000005u, 0x00000016u, 0x000100FDu,
    0x00010038u,
};

// Validated SPIR-V 1.6 fragment shader: RT0 = in_col
static const uint32_t kFragPassSpv[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x0000000Cu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x0007000Fu, 0x00000004u,
    0x00000001u, 0x6E69616Du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00030010u,
    0x00000001u, 0x00000007u, 0x00040047u, 0x00000002u, 0x0000001Eu, 0x00000000u,
    0x00040047u, 0x00000003u, 0x0000001Eu, 0x00000000u, 0x00020013u, 0x00000004u,
    0x00030021u, 0x00000005u, 0x00000004u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
    0x00000001u, 0x00000007u, 0x00040020u, 0x00000009u, 0x00000003u, 0x00000007u,
    0x0004003Bu, 0x00000008u, 0x00000002u, 0x00000001u, 0x0004003Bu, 0x00000009u,
    0x00000003u, 0x00000003u, 0x00050036u, 0x00000004u, 0x00000001u, 0x00000000u,
    0x00000005u, 0x000200F8u, 0x0000000Au, 0x0004003Du, 0x00000007u, 0x0000000Bu,
    0x00000002u, 0x0003003Eu, 0x00000003u, 0x0000000Bu, 0x000100FDu, 0x00010038u,
};

struct MockPage {
    std::vector<uint8_t> data;
    uint32_t perms;
};

struct MockMmu {
    std::unordered_map<uint64_t, MockPage> pages;
    uint64_t bo_gen_base = 0;
    size_t bo_gen_size = 0;
    uint64_t bo_gen_val = 100;
    bool bo_gen_no_mmap = true;
    uint32_t bo_gen_queries = 0;
    uint32_t bo_gen_oob_queries = 0;

    void map(uint64_t va, size_t bytes, uint32_t perms) {
        for (uint64_t off = 0; off < bytes; off += 4096u) {
            uint64_t vpn = (va + off) >> 12;
            pages[vpn] = {std::vector<uint8_t>(4096u, 0), perms};
        }
    }

    void write(uint64_t va, const void *src, size_t n) {
        const auto *in = static_cast<const uint8_t *>(src);
        size_t done = 0;
        while (done < n) {
            uint64_t vpn = (va + done) >> 12;
            size_t po = static_cast<size_t>((va + done) & 4095ULL);
            size_t chunk = std::min(n - done, 4096u - po);
            CHECK(pages.count(vpn) != 0);
            std::memcpy(pages[vpn].data.data() + po, in + done, chunk);
            done += chunk;
        }
    }

    void read(uint64_t va, void *dst, size_t n) const {
        auto *out = static_cast<uint8_t *>(dst);
        size_t done = 0;
        while (done < n) {
            uint64_t vpn = (va + done) >> 12;
            size_t po = static_cast<size_t>((va + done) & 4095ULL);
            size_t chunk = std::min(n - done, 4096u - po);
            auto it = pages.find(vpn);
            CHECK(it != pages.end());
            std::memcpy(out + done, it->second.data.data() + po, chunk);
            done += chunk;
        }
    }
};

static bool mock_lookup(void *ctx, uint32_t, uint64_t vpn, vulkend_page_info_t *out) {
    auto *mmu = static_cast<MockMmu *>(ctx);
    auto it = mmu->pages.find(vpn);
    if (it == mmu->pages.end()) {
        *out = {};
        out->valid = false;
        out->fault_level = 3;
        return false;
    }
    out->host_ptr = it->second.data.data();
    out->phys_addr = vpn << 12;
    out->perm_flags = it->second.perms;
    out->cache_attr = 1;
    out->valid = true;
    return true;
}

static bool mock_lookup_bo_gen(void *ctx, uint32_t, uint64_t va, size_t size,
                               uint64_t *out_gen, bool *out_no_mmap) {
    auto *mmu = static_cast<MockMmu *>(ctx);
    mmu->bo_gen_queries++;
    if (mmu->bo_gen_base != 0 && va >= mmu->bo_gen_base &&
        size <= mmu->bo_gen_size &&
        (va - mmu->bo_gen_base) + size <= mmu->bo_gen_size) {
        if (out_gen) *out_gen = mmu->bo_gen_val;
        if (out_no_mmap) *out_no_mmap = mmu->bo_gen_no_mmap;
        return true;
    }
    if (mmu->bo_gen_base != 0 && va >= mmu->bo_gen_base && va < mmu->bo_gen_base + mmu->bo_gen_size) {
        mmu->bo_gen_oob_queries++;
    }
    return false;
}

static bool near_u8(uint8_t a, uint8_t b, int tol = 4) {
    return std::abs(static_cast<int>(a) - static_cast<int>(b)) <= tol;
}

static std::vector<uint8_t> run_msaa_sequence(bool batch_msaa,
                                              bool split_sample_mask,
                                              vulkend_stats_t *out_stats) {
    setenv("VULKEND_BATCH_MSAA", batch_msaa ? "1" : "0", 1);
    constexpr uint32_t W = 32, H = 32;
    constexpr uint64_t kVbLeftVa  = 0x40000000ULL;
    constexpr uint64_t kVbRightVa = 0x40002000ULL;
    constexpr uint64_t kVbFullVa  = 0x40004000ULL;
    constexpr uint64_t kColRedVa  = 0x40010000ULL;
    constexpr uint64_t kColGrnVa  = 0x40012000ULL;
    constexpr uint64_t kRtVa      = 0x40100000ULL;

    MockMmu mmu;
    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.map(kVbLeftVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kVbRightVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kVbFullVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColRedVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColGrnVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kRtVa, W * H * 4u + 4096u, rw);

    const float left_quad[12] = {
        -1.0f, -1.0f,  0.0f, -1.0f,  0.0f,  1.0f,
        -1.0f, -1.0f,  0.0f,  1.0f, -1.0f,  1.0f,
    };
    const float right_quad[12] = {
         0.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
         0.0f, -1.0f,  1.0f,  1.0f,  0.0f,  1.0f,
    };
    const float full_quad[12] = {
        -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
        -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    };
    const float red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    const float grn[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    mmu.write(kVbLeftVa, left_quad, sizeof(left_quad));
    mmu.write(kVbRightVa, right_quad, sizeof(right_quad));
    mmu.write(kVbFullVa, full_quad, sizeof(full_quad));
    mmu.write(kColRedVa, red, sizeof(red));
    mmu.write(kColGrnVa, grn, sizeof(grn));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = mock_lookup;
    cfg.mem_ctx = &mmu;

    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint64_t kVsHash = 0x2130000000000001ULL;
    const uint64_t kFsHash = 0x2130000000000002ULL;
    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertInstSpv,
                                          sizeof(kVertInstSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragPassSpv,
                                          sizeof(kFragPassSpv) / sizeof(uint32_t)) == 0);

    vulkend_vertex_attr_t attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};

    auto exec_msaa = [&](uint64_t vb_va, uint64_t col_va,
                         VkAttachmentLoadOp load_op, uint32_t smask) {
        vulkend_vertex_binding_t vbs[2]{};
        vbs[0] = {0, vb_va, static_cast<uint32_t>(sizeof(full_quad)), 8, VK_VERTEX_INPUT_RATE_VERTEX, 0, false, nullptr};
        vbs[1] = {1, col_va, 16, 16, VK_VERTEX_INPUT_RATE_INSTANCE, 1, false, nullptr};

        vulkend_graphics_pass_t p{};
        p.as_nr = 0;
        p.width = W;
        p.height = H;
        p.vs_code_hash = kVsHash;
        p.fs_code_hash = kFsHash;
        p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        p.cull_mode = VK_CULL_MODE_NONE;
        p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        p.sample_count = 4;
        p.sample_mask = smask;
        p.vertex_count = 6;
        p.instance_count = 1;
        p.vertex_bindings = vbs;
        p.vertex_binding_count = 2;
        p.vertex_attrs = attrs;
        p.vertex_attr_count = 2;
        p.rt_count = 1;
        p.rts[0].guest_va = kRtVa;
        p.rts[0].mali_format = 187u; // R8G8B8A8_UNORM
        p.rts[0].row_stride = W * 4u;
        p.rts[0].load_op = load_op;
        p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        p.rts[0].write_mask = 0xFu;
        p.rts[0].clear_color[0] = 0.0f;
        p.rts[0].clear_color[1] = 0.0f;
        p.rts[0].clear_color[2] = 0.0f;
        p.rts[0].clear_color[3] = 1.0f;
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
    };

    if (split_sample_mask) {
        // Draw 1: 4x MSAA CLEAR (black), Red on samples 0 & 1
        exec_msaa(kVbFullVa, kColRedVa, VK_ATTACHMENT_LOAD_OP_CLEAR, 0x3u);
        // Draw 2: 4x MSAA LOAD (coalesced!), Green on samples 2 & 3 -> resolved average (128, 128, 0, 255)
        exec_msaa(kVbFullVa, kColGrnVa, VK_ATTACHMENT_LOAD_OP_LOAD, 0xCu);
    } else {
        // Draw 1: 4x MSAA CLEAR (black), Red on left half
        exec_msaa(kVbLeftVa, kColRedVa, VK_ATTACHMENT_LOAD_OP_CLEAR, 0xFu);
        // Draw 2: 4x MSAA LOAD (coalesced!), Green on right half
        exec_msaa(kVbRightVa, kColGrnVa, VK_ATTACHMENT_LOAD_OP_LOAD, 0xFu);
    }

    CHECK(vulkend_flush_pending(dev) == 0);
    if (out_stats) {
        vulkend_get_stats(dev, out_stats);
    }
    std::vector<uint8_t> fb(W * H * 4u, 0);
    mmu.read(kRtVa, fb.data(), fb.size());
    vulkend_device_destroy(dev);
    return fb;
}

static void test_ws4_batched_coalesced_msaa() {
    // 1. Left/right half 4x MSAA draws: bit-exact parity vs VULKEND_BATCH_MSAA=0
    vulkend_stats_t st_off{};
    auto fb_off = run_msaa_sequence(/*batch_msaa=*/false, /*split_sample_mask=*/false, &st_off);
    vulkend_stats_t st_on{};
    auto fb_on = run_msaa_sequence(/*batch_msaa=*/true, /*split_sample_mask=*/false, &st_on);

    CHECK(fb_on == fb_off);
    CHECK(st_on.batched_graphics_passes >= 2u);
    CHECK(st_on.d2h_readbacks_skipped >= 2u);
    const uint8_t *px_l = &fb_on[(16 * 32 + 8) * 4];
    const uint8_t *px_r = &fb_on[(16 * 32 + 24) * 4];
    CHECK(near_u8(px_l[0], 255) && near_u8(px_l[1], 0) && near_u8(px_l[2], 0));
    CHECK(near_u8(px_r[0], 0) && near_u8(px_r[1], 255) && near_u8(px_r[2], 0));

    // 2. Live 4x MSAA sample preservation across coalesced LOAD (samples 0,1 = Red; samples 2,3 = Green)
    vulkend_stats_t st_split{};
    auto fb_split = run_msaa_sequence(/*batch_msaa=*/true, /*split_sample_mask=*/true, &st_split);
    CHECK(st_split.batched_graphics_passes >= 2u);
    const uint8_t *px_mid = &fb_split[(16 * 32 + 16) * 4];
    CHECK(near_u8(px_mid[0], 128, 6) && near_u8(px_mid[1], 128, 6) && near_u8(px_mid[2], 0, 4));
    std::printf("  [PASS] test_ws4_batched_coalesced_msaa (batched=%llu, skipped_d2h=%llu, mid=(%u,%u,%u))\n",
                static_cast<unsigned long long>(st_on.batched_graphics_passes),
                static_cast<unsigned long long>(st_on.d2h_readbacks_skipped),
                px_mid[0], px_mid[1], px_mid[2]);
}

static void test_ws4_1x_to_msaa_gpu_replication() {
    setenv("VULKEND_BATCH_MSAA", "1", 1);
    constexpr uint32_t W = 32, H = 32;
    constexpr uint64_t kVbFullVa = 0x41000000ULL;
    constexpr uint64_t kColRedVa = 0x41010000ULL;
    constexpr uint64_t kColBluVa = 0x41012000ULL;
    constexpr uint64_t kRtVa     = 0x41100000ULL;

    MockMmu mmu;
    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.map(kVbFullVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColRedVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColBluVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kRtVa, W * H * 4u + 4096u, rw);

    const float full_quad[12] = {
        -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
        -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    };
    const float red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    const float blu[4] = {0.0f, 0.0f, 1.0f, 1.0f};
    mmu.write(kVbFullVa, full_quad, sizeof(full_quad));
    mmu.write(kColRedVa, red, sizeof(red));
    mmu.write(kColBluVa, blu, sizeof(blu));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = mock_lookup;
    cfg.mem_ctx = &mmu;

    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint64_t kVsHash = 0x2130000000000011ULL;
    const uint64_t kFsHash = 0x2130000000000012ULL;
    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertInstSpv,
                                          sizeof(kVertInstSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragPassSpv,
                                          sizeof(kFragPassSpv) / sizeof(uint32_t)) == 0);

    vulkend_vertex_attr_t attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};

    auto exec_pass = [&](uint32_t sc, uint64_t col_va, VkAttachmentLoadOp lop, uint32_t smask) {
        vulkend_vertex_binding_t vbs[2]{};
        vbs[0] = {0, kVbFullVa, static_cast<uint32_t>(sizeof(full_quad)), 8, VK_VERTEX_INPUT_RATE_VERTEX, 0, false, nullptr};
        vbs[1] = {1, col_va, 16, 16, VK_VERTEX_INPUT_RATE_INSTANCE, 1, false, nullptr};

        vulkend_graphics_pass_t p{};
        p.as_nr = 0;
        p.width = W;
        p.height = H;
        p.vs_code_hash = kVsHash;
        p.fs_code_hash = kFsHash;
        p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        p.cull_mode = VK_CULL_MODE_NONE;
        p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        p.sample_count = sc;
        p.sample_mask = smask;
        p.vertex_count = 6;
        p.instance_count = 1;
        p.vertex_bindings = vbs;
        p.vertex_binding_count = 2;
        p.vertex_attrs = attrs;
        p.vertex_attr_count = 2;
        p.rt_count = 1;
        p.rts[0].guest_va = kRtVa;
        p.rts[0].mali_format = 187u;
        p.rts[0].row_stride = W * 4u;
        p.rts[0].load_op = lop;
        p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        p.rts[0].write_mask = 0xFu;
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
    };

    // Pass 1: 1x draw fills RT with Blue (stays dirty_on_gpu, msaa_samples_valid=false)
    exec_pass(1u, kColBluVa, VK_ATTACHMENT_LOAD_OP_CLEAR, 0xFu);

    // Pass 2: 4x MSAA LOAD with sample_mask=0x3 draws Red on 2 of 4 samples;
    // GPU-only replication copies 1x Blue -> all 4 samples, then Red overwrites 2 -> (128, 0, 128, 255)
    exec_pass(4u, kColRedVa, VK_ATTACHMENT_LOAD_OP_LOAD, 0x3u);

    CHECK(vulkend_flush_pending(dev) == 0);
    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    CHECK(st.batched_graphics_passes >= 2u);

    std::vector<uint8_t> fb(W * H * 4u, 0);
    mmu.read(kRtVa, fb.data(), fb.size());
    const uint8_t *px = &fb[(16 * W + 16) * 4];
    CHECK(near_u8(px[0], 128, 6) && near_u8(px[1], 0, 4) && near_u8(px[2], 128, 6));
    vulkend_device_destroy(dev);
    std::printf("  [PASS] test_ws4_1x_to_msaa_gpu_replication (px=(%u,%u,%u))\n", px[0], px[1], px[2]);
}

static void test_ws3_tiled_multimip_plane_span_and_bogen() {
    setenv("VULKEND_BO_GEN_TRACKING", "1", 1);
    constexpr uint32_t W = 32, H = 32;
    constexpr uint64_t kVbFullVa = 0x42000000ULL;
    constexpr uint64_t kColRedVa = 0x42010000ULL;
    constexpr uint64_t kRtVa     = 0x42100000ULL;
    constexpr uint64_t kPtabVa   = 0x42200000ULL;
    constexpr uint64_t kTexVa    = 0x42300000ULL;
    // Exact tiled size for 32x32 mip0 (4096 B) + 16x16 mip1 (1024 B) = 5120 B (2 pages = 8192 B).
    // Pre-WS3 bug computed pstride * mh = (32*4*16) * 32 = 65536 B (16x too large -> OOB fault!).
    constexpr size_t kExactTexBytes = 8192u;

    MockMmu mmu;
    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.map(kVbFullVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColRedVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kRtVa, W * H * 4u + 4096u, rw);
    mmu.map(kPtabVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kTexVa, kExactTexBytes, VULKEND_ACCESS_READ);
    mmu.bo_gen_base = kTexVa;
    mmu.bo_gen_size = kExactTexBytes;
    mmu.bo_gen_val = 777u;
    mmu.bo_gen_no_mmap = true;

    const float full_quad[12] = {
        -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
        -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    };
    const float red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    mmu.write(kVbFullVa, full_quad, sizeof(full_quad));
    mmu.write(kColRedVa, red, sizeof(red));

    // Valhall plane descriptors: 2 mip levels, 16x16 tiled (cord = 4), pstride = 16-row tile strip.
    uint32_t planes[16] = {};
    // Mip 0: 32x32, cord=4 (bits 8..11), pointer=kTexVa, row_stride=32*4*16=2048
    planes[0] = (4u << 8);
    planes[2] = static_cast<uint32_t>(kTexVa & 0xFFFFFFFFULL);
    planes[3] = static_cast<uint32_t>(kTexVa >> 32);
    planes[4] = 32u * 4u * 16u;
    // Mip 1: 16x16, cord=4, pointer=kTexVa+4096, row_stride=16*4*16=1024
    const uint64_t mip1_va = kTexVa + 4096ULL;
    planes[8 + 0] = (4u << 8);
    planes[8 + 2] = static_cast<uint32_t>(mip1_va & 0xFFFFFFFFULL);
    planes[8 + 3] = static_cast<uint32_t>(mip1_va >> 32);
    planes[8 + 4] = 16u * 4u * 16u;
    mmu.write(kPtabVa, planes, sizeof(planes));

    std::vector<uint8_t> tex_data(5120u, 0x5Au);
    mmu.write(kTexVa, tex_data.data(), tex_data.size());

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = mock_lookup;
    cfg.mem_ops.lookup_bo_gen = mock_lookup_bo_gen;
    cfg.mem_ctx = &mmu;

    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint64_t kVsHash = 0x2130000000000021ULL;
    const uint64_t kFsHash = 0x2130000000000022ULL;
    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertInstSpv,
                                          sizeof(kVertInstSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragPassSpv,
                                          sizeof(kFragPassSpv) / sizeof(uint32_t)) == 0);

    vulkend_vertex_binding_t vbs[2]{};
    vbs[0] = {0, kVbFullVa, static_cast<uint32_t>(sizeof(full_quad)), 8, VK_VERTEX_INPUT_RATE_VERTEX, 0, false, nullptr};
    vbs[1] = {1, kColRedVa, 16, 16, VK_VERTEX_INPUT_RATE_INSTANCE, 1, false, nullptr};
    vulkend_vertex_attr_t attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};

    vulkend_texture_desc_t tex{};
    tex.guest_va = kTexVa;
    tex.surfaces_va = kPtabVa;
    tex.width = 32;
    tex.height = 32;
    tex.depth = 1;
    tex.mip_levels = 2;
    tex.array_layers = 1;
    tex.view_type = VK_IMAGE_VIEW_TYPE_2D;
    tex.mali_format = 187u;
    tex.block_format = VULKEND_BLOCK_TILED_U_INTERLEAVED;
    tex.row_stride = 32u * 4u * 16u;

    vulkend_graphics_pass_t p{};
    p.as_nr = 0;
    p.width = W;
    p.height = H;
    p.vs_code_hash = kVsHash;
    p.fs_code_hash = kFsHash;
    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p.cull_mode = VK_CULL_MODE_NONE;
    p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p.sample_count = 1;
    p.sample_mask = 0xFu;
    p.vertex_count = 6;
    p.instance_count = 1;
    p.vertex_bindings = vbs;
    p.vertex_binding_count = 2;
    p.vertex_attrs = attrs;
    p.vertex_attr_count = 2;
    p.rt_count = 1;
    p.rts[0].guest_va = kRtVa;
    p.rts[0].mali_format = 187u;
    p.rts[0].row_stride = W * 4u;
    p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p.rts[0].write_mask = 0xFu;
    p.textures = &tex;
    p.texture_count = 1;

    // Pass 1: cold upload (must NOT read past 8192 B or report OOB bo_gen query!)
    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);
    // Pass 2: warm frame -> must hit bo_gen fast-path with zero OOB queries
    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);
    CHECK(mmu.bo_gen_queries >= 2u);
    CHECK(mmu.bo_gen_oob_queries == 0u);

    // W3.3: Range-scoped invalidation of an UNRELATED guest range must NOT bump global
    // uma_write_epoch_ or invalidate our NO_MMAP texture's bo_gen fast-path.
    vulkend_guest_range_t unrelated_rng{};
    unrelated_rng.va_start = 0x50000000ULL;
    unrelated_rng.va_end = 0x50001000ULL;
    vulkend_invalidate_guest_ranges(dev, 0u, &unrelated_rng, 1u);
    const uint32_t q_before_pass3 = mmu.bo_gen_queries;
    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);
    CHECK(mmu.bo_gen_queries > q_before_pass3);
    CHECK(mmu.bo_gen_oob_queries == 0u);

    vulkend_device_destroy(dev);
    std::printf("  [PASS] test_ws3_tiled_multimip_plane_span_and_bogen (bo_gen_queries=%u, oob=%u)\n",
                mmu.bo_gen_queries, mmu.bo_gen_oob_queries);
}

static void test_v218_native_msaa_and_s8_uint_tex_staging() {
    constexpr uint32_t W = 16, H = 16;
    constexpr uint64_t kVbFullVa = 0x43000000ULL;
    constexpr uint64_t kColRedVa = 0x43010000ULL;
    constexpr uint64_t kRtVa     = 0x43100000ULL;
    constexpr uint64_t kMsaaTexVa = 0x43200000ULL;
    constexpr uint64_t kS8TexVa   = 0x43300000ULL;

    MockMmu mmu;
    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.map(kVbFullVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColRedVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kRtVa, W * H * 4u + 4096u, rw);
    /* 4x MSAA 2D_ARRAY texture: 4 slices * 16 * 16 * 4 B = 4096 B */
    mmu.map(kMsaaTexVa, W * H * 4u * 4u, VULKEND_ACCESS_READ);
    /* S8_UINT stencil texture: 16 * 16 * 1 B = 256 B (1 page) */
    mmu.map(kS8TexVa, 4096u, VULKEND_ACCESS_READ);

    const float full_quad[12] = {
        -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
        -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    };
    const float red[4] = {1.0f, 0.25f, 0.5f, 1.0f};
    mmu.write(kVbFullVa, full_quad, sizeof(full_quad));
    mmu.write(kColRedVa, red, sizeof(red));

    std::vector<uint8_t> msaa_px(W * H * 4u * 4u, 0x7Fu);
    std::vector<uint8_t> s8_px(W * H, 0xA5u);
    mmu.write(kMsaaTexVa, msaa_px.data(), msaa_px.size());
    mmu.write(kS8TexVa, s8_px.data(), s8_px.size());

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = mock_lookup;
    cfg.mem_ctx = &mmu;

    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint64_t kVsHash = 0x2180000000000001ULL;
    const uint64_t kFsHash = 0x2180000000000002ULL;
    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertInstSpv,
                                          sizeof(kVertInstSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragPassSpv,
                                          sizeof(kFragPassSpv) / sizeof(uint32_t)) == 0);

    vulkend_vertex_attr_t attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};

    vulkend_vertex_binding_t vbs[2]{};
    vbs[0] = {0, kVbFullVa, static_cast<uint32_t>(sizeof(full_quad)), 8, VK_VERTEX_INPUT_RATE_VERTEX, 0, false, nullptr};
    vbs[1] = {1, kColRedVa, 16, 16, VK_VERTEX_INPUT_RATE_INSTANCE, 1, false, nullptr};

    vulkend_texture_desc_t texs[2]{};
    /* Slot 0: 4x MSAA layered 2D texture staged as VK_IMAGE_VIEW_TYPE_2D_ARRAY */
    texs[0].guest_va = kMsaaTexVa;
    texs[0].width = W;
    texs[0].height = H;
    texs[0].depth = 1u;
    texs[0].array_layers = 4u;
    texs[0].mip_levels = 1u;
    texs[0].mali_format = 187u;
    texs[0].block_format = VULKEND_BLOCK_LINEAR;
    texs[0].view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    texs[0].row_stride = W * 4u;
    texs[0].slice_stride = W * H * 4u;
    texs[0].log2_samples = 2u;
    texs[0].is_uint_tex = false;

    /* Slot 1: S8_UINT stencil texture staged via R8_UINT color view */
    texs[1].guest_va = kS8TexVa;
    texs[1].width = W;
    texs[1].height = H;
    texs[1].depth = 1u;
    texs[1].array_layers = 1u;
    texs[1].mip_levels = 1u;
    texs[1].mali_format = 0x5du;
    texs[1].block_format = VULKEND_BLOCK_LINEAR;
    texs[1].view_type = VK_IMAGE_VIEW_TYPE_2D;
    texs[1].row_stride = W;
    texs[1].slice_stride = W * H;
    texs[1].log2_samples = 0u;
    texs[1].is_uint_tex = true;

    vulkend_graphics_pass_t p{};
    p.as_nr = 0;
    p.width = W;
    p.height = H;
    p.vs_code_hash = kVsHash;
    p.fs_code_hash = kFsHash;
    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p.cull_mode = VK_CULL_MODE_NONE;
    p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p.sample_count = 1;
    p.sample_mask = 0xFu;
    p.vertex_count = 6;
    p.instance_count = 1;
    p.vertex_bindings = vbs;
    p.vertex_binding_count = 2;
    p.vertex_attrs = attrs;
    p.vertex_attr_count = 2;
    p.rt_count = 1;
    p.rts[0].guest_va = kRtVa;
    p.rts[0].mali_format = 187u;
    p.rts[0].row_stride = W * 4u;
    p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p.rts[0].write_mask = 0xFu;
    p.textures = texs;
    p.texture_count = 2;
    p.fs_tex_msaa_mask = 1u << 0u;
    p.fs_tex_msaa_log2[0] = 2u;
    p.fs_tex_uint_mask = 1u << 1u;

    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);

    std::vector<uint8_t> fb(W * H * 4u, 0);
    mmu.read(kRtVa, fb.data(), fb.size());
    const uint8_t *px = &fb[(8 * W + 8) * 4];
    CHECK(near_u8(px[0], 255, 4) && near_u8(px[1], 64, 4) && near_u8(px[2], 128, 4));
    vulkend_device_destroy(dev);
    std::printf("  [PASS] test_v218_native_msaa_and_s8_uint_tex_staging (px=(%u,%u,%u))\n", px[0], px[1], px[2]);
}

static void test_v219_batched_resident_msaa_layered(bool with_resolve_alias) {
    constexpr uint32_t W = 16, H = 16;
    constexpr uint32_t kPlaneBytes = W * H * 4u; /* 1024 B */
    constexpr uint32_t kStride = 4096u;
    constexpr uint64_t kVbFullVa  = 0x44000000ULL;
    constexpr uint64_t kColGrnVa  = 0x44010000ULL;
    constexpr uint64_t kColBluVa  = 0x44020000ULL;
    constexpr uint64_t kMsaaRtVa  = 0x44100000ULL;
    constexpr uint64_t kResRtVa   = 0x44200000ULL;

    MockMmu mmu;
    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.map(kVbFullVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColGrnVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColBluVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kMsaaRtVa, kStride * 4u, rw);
    mmu.map(kResRtVa, 4096u, rw);

    const float full_quad[12] = {
        -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
        -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    };
    const float green[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    const float blue[4]  = {0.0f, 0.0f, 1.0f, 1.0f};
    mmu.write(kVbFullVa, full_quad, sizeof(full_quad));
    mmu.write(kColGrnVa, green, sizeof(green));
    mmu.write(kColBluVa, blue, sizeof(blue));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = mock_lookup;
    cfg.mem_ctx = &mmu;

    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint64_t kVsHash = 0x2190000000000001ULL;
    const uint64_t kFsHash = 0x2190000000000002ULL;
    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertInstSpv,
                                          sizeof(kVertInstSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragPassSpv,
                                          sizeof(kFragPassSpv) / sizeof(uint32_t)) == 0);

    vulkend_vertex_attr_t attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};

    vulkend_vertex_binding_t vbs1[2]{};
    vbs1[0] = {0, kVbFullVa, static_cast<uint32_t>(sizeof(full_quad)), 8, VK_VERTEX_INPUT_RATE_VERTEX, 0, false, nullptr};
    vbs1[1] = {1, kColGrnVa, 16, 16, VK_VERTEX_INPUT_RATE_INSTANCE, 1, false, nullptr};

    vulkend_graphics_pass_t p1{};
    p1.as_nr = 0;
    p1.width = W;
    p1.height = H;
    p1.sample_count = 4u;
    p1.sample_mask = 0x3u; /* Samples 0 & 1 -> green; samples 2 & 3 stay red clear */
    p1.vs_code_hash = kVsHash;
    p1.fs_code_hash = kFsHash;
    p1.vertex_count = 6;
    p1.instance_count = 1;
    p1.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p1.cull_mode = VK_CULL_MODE_NONE;
    p1.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p1.vertex_bindings = vbs1;
    p1.vertex_binding_count = 2;
    p1.vertex_attrs = attrs;
    p1.vertex_attr_count = 2;
    p1.rt_count = 1;
    p1.rts[0].mali_format = 187u; /* R8G8B8A8_UNORM */
    p1.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p1.rts[0].guest_va = kMsaaRtVa;
    p1.rts[0].row_stride = W * 4u;
    p1.rts[0].msaa_layered = true;
    p1.rts[0].surface_stride = kStride;
    p1.rts[0].has_resolve_alias = with_resolve_alias;
    p1.rts[0].resolve_guest_va = with_resolve_alias ? kResRtVa : 0ULL;
    p1.rts[0].resolve_block_format = VULKEND_BLOCK_LINEAR;
    p1.rts[0].resolve_row_stride = W * 4u;
    p1.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p1.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p1.rts[0].clear_color[0] = 1.0f;
    p1.rts[0].clear_color[1] = 0.0f;
    p1.rts[0].clear_color[2] = 0.0f;
    p1.rts[0].clear_color[3] = 1.0f;
    p1.rts[0].write_mask = 0xFu;

    vulkend_vertex_binding_t vbs2[2] = {vbs1[0], vbs1[1]};
    vbs2[1].guest_va = kColBluVa;
    vulkend_graphics_pass_t p2 = p1;
    p2.vertex_bindings = vbs2;
    p2.sample_mask = 0x4u; /* Sample 2 -> blue; samples 0 & 1 stay green, sample 3 stays red */
    p2.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;

    vulkend_stats_t st{};
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);
    vulkend_get_stats(dev, &st);
    CHECK(st.batched_graphics_passes >= 2u);
    CHECK(st.d2h_readbacks_skipped >= 2u);
    CHECK(vulkend_flush_pending(dev) == 0);

    auto read_mid_px = [&](uint64_t base_va) {
        uint8_t px[4] = {};
        const size_t off = ((H / 2u) * W + (W / 2u)) * 4u;
        mmu.read(base_va + off, px, 4u);
        return std::array<uint8_t, 4>{{px[0], px[1], px[2], px[3]}};
    };
    const auto s0 = read_mid_px(kMsaaRtVa + 0ULL * kStride);
    const auto s1 = read_mid_px(kMsaaRtVa + 1ULL * kStride);
    const auto s2 = read_mid_px(kMsaaRtVa + 2ULL * kStride);
    const auto s3 = read_mid_px(kMsaaRtVa + 3ULL * kStride);
    CHECK(s0[0] == 0u && s0[1] == 255u && s0[2] == 0u && s0[3] == 255u);
    CHECK(s1[0] == 0u && s1[1] == 255u && s1[2] == 0u && s1[3] == 255u);
    CHECK(s2[0] == 0u && s2[1] == 0u && s2[2] == 255u && s2[3] == 255u);
    CHECK(s3[0] == 255u && s3[1] == 0u && s3[2] == 0u && s3[3] == 255u);
    if (with_resolve_alias) {
        const auto res = read_mid_px(kResRtVa);
        /* Average of (0,255,0), (0,255,0), (0,0,255), (255,0,0) = (64, 128, 64, 255) */
        CHECK(std::abs(int(res[0]) - 64) <= 2);
        CHECK(std::abs(int(res[1]) - 128) <= 2);
        CHECK(std::abs(int(res[2]) - 64) <= 2);
        CHECK(res[3] == 255u);
    }

    (void)kPlaneBytes;
    vulkend_device_destroy(dev);
    std::printf("  [PASS] test_v219_batched_resident_msaa_layered(resolve_alias=%d) (batched=%llu, skipped_d2h=%llu)\n",
                with_resolve_alias ? 1 : 0,
                static_cast<unsigned long long>(st.batched_graphics_passes),
                static_cast<unsigned long long>(st.d2h_readbacks_skipped));
}



/* v221 P4.4 + P4.4b: In-batch GPU->GPU layered-MSAA sample-to-2D_ARRAY texture extraction
 * + zero-redraw deferred_msaa_extract reuse from cached 2D_ARRAY resident texture. */
static void test_v221_msaa_layered_g2g_tex_extract() {
    constexpr uint32_t W = 16, H = 16;
    constexpr uint32_t kStride = 4096u;
    constexpr uint64_t kVbFullVa  = 0x45000000ULL;
    constexpr uint64_t kColGrnVa  = 0x45010000ULL;
    constexpr uint64_t kColBluVa  = 0x45020000ULL;
    constexpr uint64_t kMsaaRtVa  = 0x45100000ULL;
    constexpr uint64_t kOutRtVa   = 0x45200000ULL;

    MockMmu mmu;
    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.map(kVbFullVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColGrnVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColBluVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kMsaaRtVa, kStride * 4u, rw);
    mmu.map(kOutRtVa, 4096u, rw);

    /* Fill guest MSAA backing with 0xAA sentinel so we can verify zero D2H happened before flush. */
    std::vector<uint8_t> sentinel(kStride * 4u, 0xAAu);
    mmu.write(kMsaaRtVa, sentinel.data(), sentinel.size());

    const float full_quad[12] = {
        -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
        -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    };
    const float green[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    const float blue[4]  = {0.0f, 0.0f, 1.0f, 1.0f};
    mmu.write(kVbFullVa, full_quad, sizeof(full_quad));
    mmu.write(kColGrnVa, green, sizeof(green));
    mmu.write(kColBluVa, blue, sizeof(blue));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = mock_lookup;
    cfg.mem_ctx = &mmu;

    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint64_t kVsHash = 0x2210000000000001ULL;
    const uint64_t kFsHash = 0x2210000000000002ULL;
    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertInstSpv,
                                          sizeof(kVertInstSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragPassSpv,
                                          sizeof(kFragPassSpv) / sizeof(uint32_t)) == 0);

    vulkend_vertex_attr_t attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};

    vulkend_vertex_binding_t vbs1[2]{};
    vbs1[0] = {0, kVbFullVa, static_cast<uint32_t>(sizeof(full_quad)), 8, VK_VERTEX_INPUT_RATE_VERTEX, 0, false, nullptr};
    vbs1[1] = {1, kColGrnVa, 16, 16, VK_VERTEX_INPUT_RATE_INSTANCE, 1, false, nullptr};

    /* Pass 1 & 2: Render 4x MSAA layered RT (s0,s1=green, s2=blue, s3=red). */
    vulkend_graphics_pass_t p1{};
    p1.as_nr = 0;
    p1.width = W;
    p1.height = H;
    p1.sample_count = 4u;
    p1.sample_mask = 0x3u;
    p1.vs_code_hash = kVsHash;
    p1.fs_code_hash = kFsHash;
    p1.vertex_count = 6;
    p1.instance_count = 1;
    p1.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p1.cull_mode = VK_CULL_MODE_NONE;
    p1.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p1.vertex_bindings = vbs1;
    p1.vertex_binding_count = 2;
    p1.vertex_attrs = attrs;
    p1.vertex_attr_count = 2;
    p1.rt_count = 1;
    p1.rts[0].mali_format = 187u;
    p1.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p1.rts[0].guest_va = kMsaaRtVa;
    p1.rts[0].row_stride = W * 4u;
    p1.rts[0].msaa_layered = true;
    p1.rts[0].surface_stride = kStride;
    p1.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p1.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p1.rts[0].clear_color[0] = 1.0f;
    p1.rts[0].clear_color[1] = 0.0f;
    p1.rts[0].clear_color[2] = 0.0f;
    p1.rts[0].clear_color[3] = 1.0f;
    p1.rts[0].write_mask = 0xFu;

    vulkend_vertex_binding_t vbs2[2] = {vbs1[0], vbs1[1]};
    vbs2[1].guest_va = kColBluVa;
    vulkend_graphics_pass_t p2 = p1;
    p2.vertex_bindings = vbs2;
    p2.sample_mask = 0x4u;
    p2.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;

    /* Pass 3 & 4: 1x passes sampling kMsaaRtVa as 2D_ARRAY MSAA texture (log2_samples=2). */
    vulkend_texture_desc_t mtex{};
    mtex.slot = 0;
    mtex.guest_va = kMsaaRtVa;
    mtex.width = W;
    mtex.height = H;
    mtex.depth = 1u;
    mtex.array_layers = 4u;
    mtex.mip_levels = 1u;
    mtex.mali_format = 187u;
    mtex.block_format = VULKEND_BLOCK_LINEAR;
    mtex.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    mtex.row_stride = W * 4u;
    mtex.slice_stride = kStride;
    mtex.log2_samples = 2u;

    vulkend_graphics_pass_t p3{};
    p3.as_nr = 0;
    p3.width = W;
    p3.height = H;
    p3.sample_count = 1u;
    p3.sample_mask = 0xFu;
    p3.vs_code_hash = kVsHash;
    p3.fs_code_hash = kFsHash;
    p3.vertex_count = 6;
    p3.instance_count = 1;
    p3.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p3.cull_mode = VK_CULL_MODE_NONE;
    p3.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p3.vertex_bindings = vbs1;
    p3.vertex_binding_count = 2;
    p3.vertex_attrs = attrs;
    p3.vertex_attr_count = 2;
    p3.rt_count = 1;
    p3.rts[0].mali_format = 187u;
    p3.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p3.rts[0].guest_va = kOutRtVa;
    p3.rts[0].row_stride = W * 4u;
    p3.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p3.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p3.rts[0].write_mask = 0xFu;
    p3.textures = &mtex;
    p3.texture_count = 1;
    p3.fs_tex_msaa_mask = 1u << 0u;
    p3.fs_tex_msaa_log2[0] = 2u;

    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);
    CHECK(vulkend_exec_graphics(dev, &p3) == 0);
    CHECK(vulkend_exec_graphics(dev, &p3) == 0);

    /* Before explicit flush, guest MSAA backing must STILL hold 0xAA sentinel (zero sync D2H!). */
    uint8_t pre_px[4] = {};
    const size_t mid_off = ((H / 2u) * W + (W / 2u)) * 4u;
    mmu.read(kMsaaRtVa + mid_off, pre_px, 4u);
    CHECK(pre_px[0] == 0xAAu && pre_px[1] == 0xAAu && pre_px[2] == 0xAAu && pre_px[3] == 0xAAu);

    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    CHECK(st.batched_graphics_passes >= 4u);
    CHECK(st.resident_tex_hits >= 2u);

    /* Explicit flush triggers P4.4b zero-redraw copy from cached 2D_ARRAY to guest RAM. */
    CHECK(vulkend_flush_pending(dev) == 0);
    auto read_mid_px = [&](uint64_t base_va) {
        uint8_t px[4] = {};
        mmu.read(base_va + mid_off, px, 4u);
        return std::array<uint8_t, 4>{{px[0], px[1], px[2], px[3]}};
    };
    const auto s0 = read_mid_px(kMsaaRtVa + 0ULL * kStride);
    const auto s1 = read_mid_px(kMsaaRtVa + 1ULL * kStride);
    const auto s2 = read_mid_px(kMsaaRtVa + 2ULL * kStride);
    const auto s3 = read_mid_px(kMsaaRtVa + 3ULL * kStride);
    CHECK(s0[0] == 0u && s0[1] == 255u && s0[2] == 0u && s0[3] == 255u);
    CHECK(s1[0] == 0u && s1[1] == 255u && s1[2] == 0u && s1[3] == 255u);
    CHECK(s2[0] == 0u && s2[1] == 0u && s2[2] == 255u && s2[3] == 255u);
    CHECK(s3[0] == 255u && s3[1] == 0u && s3[2] == 0u && s3[3] == 255u);

    vulkend_device_destroy(dev);
    std::printf("  [PASS] test_v221_msaa_layered_g2g_tex_extract (batched=%llu, resident_tex_hits=%llu)\n",
                static_cast<unsigned long long>(st.batched_graphics_passes),
                static_cast<unsigned long long>(st.resident_tex_hits));
}


/* v222 P8.2: Verify VULKEND_FLUSH_SYNC_LAZY_MSAA skips D2H readback of internal msaa_layered RTs
 * while still flushing 1x RTs, and a subsequent explicit VA-range flush writes all 4 MSAA samples. */
static void test_v222_lazy_msaa_d2h_sync_flush() {
    constexpr uint32_t W = 16, H = 16;
    constexpr uint32_t kStride = 4096u;
    constexpr uint64_t kVbFullVa = 0x46000000ULL;
    constexpr uint64_t kColGrnVa = 0x46010000ULL;
    constexpr uint64_t kColBluVa = 0x46020000ULL;
    constexpr uint64_t kMsaaRtVa = 0x46100000ULL;
    constexpr uint64_t kOutRtVa  = 0x46200000ULL;

    MockMmu mmu;
    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.map(kVbFullVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColGrnVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColBluVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kMsaaRtVa, kStride * 4u, rw);
    mmu.map(kOutRtVa, 4096u, rw);

    std::vector<uint8_t> msaa_sent(kStride * 4u, 0xAAu);
    std::vector<uint8_t> out_sent(4096u, 0xBBu);
    mmu.write(kMsaaRtVa, msaa_sent.data(), msaa_sent.size());
    mmu.write(kOutRtVa, out_sent.data(), out_sent.size());

    const float full_quad[12] = {
        -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
        -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    };
    const float green[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    const float blue[4]  = {0.0f, 0.0f, 1.0f, 1.0f};
    mmu.write(kVbFullVa, full_quad, sizeof(full_quad));
    mmu.write(kColGrnVa, green, sizeof(green));
    mmu.write(kColBluVa, blue, sizeof(blue));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = mock_lookup;
    cfg.mem_ctx = &mmu;

    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint64_t kVsHash = 0x2220000000000001ULL;
    const uint64_t kFsHash = 0x2220000000000002ULL;
    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertInstSpv,
                                          sizeof(kVertInstSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragPassSpv,
                                          sizeof(kFragPassSpv) / sizeof(uint32_t)) == 0);

    vulkend_vertex_attr_t attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};

    vulkend_vertex_binding_t vbs_grn[2]{};
    vbs_grn[0] = {0, kVbFullVa, static_cast<uint32_t>(sizeof(full_quad)), 8, VK_VERTEX_INPUT_RATE_VERTEX, 0, false, nullptr};
    vbs_grn[1] = {1, kColGrnVa, 16, 16, VK_VERTEX_INPUT_RATE_INSTANCE, 1, false, nullptr};
    vulkend_vertex_binding_t vbs_blu[2] = {vbs_grn[0], vbs_grn[1]};
    vbs_blu[1].guest_va = kColBluVa;

    /* Pass 1 & 2: 4x msaa_layered RT cleared red, samples 0..1 green, sample 2 blue. */
    vulkend_graphics_pass_t p1{};
    p1.as_nr = 0; p1.width = W; p1.height = H; p1.sample_count = 4u; p1.sample_mask = 0x3u;
    p1.vs_code_hash = kVsHash; p1.fs_code_hash = kFsHash;
    p1.vertex_count = 6; p1.instance_count = 1;
    p1.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p1.cull_mode = VK_CULL_MODE_NONE; p1.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p1.vertex_bindings = vbs_grn; p1.vertex_binding_count = 2;
    p1.vertex_attrs = attrs; p1.vertex_attr_count = 2;
    p1.rt_count = 1;
    p1.rts[0].mali_format = 187u; p1.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p1.rts[0].guest_va = kMsaaRtVa; p1.rts[0].row_stride = W * 4u;
    p1.rts[0].msaa_layered = true; p1.rts[0].surface_stride = kStride;
    p1.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR; p1.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p1.rts[0].clear_color[0] = 1.0f; p1.rts[0].clear_color[3] = 1.0f; p1.rts[0].write_mask = 0xFu;

    vulkend_graphics_pass_t p2 = p1;
    p2.vertex_bindings = vbs_blu; p2.sample_mask = 0x4u;
    p2.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;

    /* Pass 3: 1x RT drawn green. */
    vulkend_graphics_pass_t p3 = p1;
    p3.sample_count = 1u; p3.sample_mask = 0xFu;
    p3.rts[0].guest_va = kOutRtVa; p3.rts[0].msaa_layered = false; p3.rts[0].surface_stride = 0u;
    p3.rts[0].clear_color[0] = 0.0f;

    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);
    CHECK(vulkend_exec_graphics(dev, &p3) == 0);

    /* SYNC_LAZY_MSAA flush: 1x RT must be flushed to guest RAM, msaa_layered must stay 0xAA. */
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SYNC_LAZY_MSAA) == 0);
    const size_t mid_off = ((H / 2u) * W + (W / 2u)) * 4u;
    auto read_mid_px = [&](uint64_t base_va) {
        uint8_t px[4] = {};
        mmu.read(base_va + mid_off, px, 4u);
        return std::array<uint8_t, 4>{{px[0], px[1], px[2], px[3]}};
    };
    const auto out_px = read_mid_px(kOutRtVa);
    CHECK(out_px[0] == 0u && out_px[1] == 255u && out_px[2] == 0u && out_px[3] == 255u);
    const auto msaa_skipped = read_mid_px(kMsaaRtVa);
    CHECK(msaa_skipped[0] == 0xAAu && msaa_skipped[1] == 0xAAu &&
          msaa_skipped[2] == 0xAAu && msaa_skipped[3] == 0xAAu);

    /* Explicit VA-range flush must materialize all 4 MSAA samples bit-exact. */
    CHECK(vulkend_flush_va_range(dev, 0, kMsaaRtVa, 4u * kStride) == 0);
    const auto s0 = read_mid_px(kMsaaRtVa + 0ULL * kStride);
    const auto s1 = read_mid_px(kMsaaRtVa + 1ULL * kStride);
    const auto s2 = read_mid_px(kMsaaRtVa + 2ULL * kStride);
    const auto s3 = read_mid_px(kMsaaRtVa + 3ULL * kStride);
    CHECK(s0[0] == 0u && s0[1] == 255u && s0[2] == 0u && s0[3] == 255u);
    CHECK(s1[0] == 0u && s1[1] == 255u && s1[2] == 0u && s1[3] == 255u);
    CHECK(s2[0] == 0u && s2[1] == 0u && s2[2] == 255u && s2[3] == 255u);
    CHECK(s3[0] == 255u && s3[1] == 0u && s3[2] == 0u && s3[3] == 255u);

    vulkend_device_destroy(dev);
    std::printf("  [PASS] test_v222_lazy_msaa_d2h_sync_flush (1x flushed, msaa_layered skipped then materialized)\n");
}


static void test_v223_batched_coalesced_msaa_ds() {
    constexpr uint32_t W = 16, H = 16;
    constexpr uint64_t kVbFullVa = 0x47000000ULL;
    constexpr uint64_t kColGrnVa = 0x47010000ULL;
    constexpr uint64_t kColBluVa = 0x47020000ULL;
    constexpr uint64_t kColRedVa = 0x47030000ULL;
    constexpr uint64_t kRtVa     = 0x47100000ULL;
    constexpr uint64_t kDsVa     = 0x47200000ULL;

    MockMmu mmu;
    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.map(kVbFullVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColGrnVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColBluVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kColRedVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kRtVa, 4096, rw);
    mmu.map(kDsVa, 4096, rw);

    const float full_quad[12] = {
        -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,
        -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,
    };
    const float green[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    const float blue[4]  = {0.0f, 0.0f, 1.0f, 1.0f};
    const float red[4]   = {1.0f, 0.0f, 0.0f, 1.0f};
    mmu.write(kVbFullVa, full_quad, sizeof(full_quad));
    mmu.write(kColGrnVa, green, sizeof(green));
    mmu.write(kColBluVa, blue, sizeof(blue));
    mmu.write(kColRedVa, red, sizeof(red));

    // Sentinel 0.75f in guest DS memory so we can verify D2H resolve actually overwrote it with 0.0f.
    std::vector<float> ds_init(W * H, 0.75f);
    mmu.write(kDsVa, ds_init.data(), ds_init.size() * sizeof(float));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = mock_lookup;
    cfg.mem_ctx = &mmu;

    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint64_t kVsHash = 0x2230000000000001ULL;
    const uint64_t kFsHash = 0x2230000000000002ULL;
    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertInstSpv,
                                          sizeof(kVertInstSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragPassSpv,
                                          sizeof(kFragPassSpv) / sizeof(uint32_t)) == 0);

    vulkend_vertex_attr_t attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};

    vulkend_vertex_binding_t vbs_grn[2]{};
    vbs_grn[0] = {0, kVbFullVa, static_cast<uint32_t>(sizeof(full_quad)), 8, VK_VERTEX_INPUT_RATE_VERTEX, 0, false, nullptr};
    vbs_grn[1] = {1, kColGrnVa, 16, 16, VK_VERTEX_INPUT_RATE_INSTANCE, 1, false, nullptr};
    vulkend_vertex_binding_t vbs_blu[2] = {vbs_grn[0], vbs_grn[1]};
    vbs_blu[1].guest_va = kColBluVa;
    vulkend_vertex_binding_t vbs_red[2] = {vbs_grn[0], vbs_grn[1]};
    vbs_red[1].guest_va = kColRedVa;

    // Pass 1: 4x MSAA color + D32_SFLOAT depth (STORE -> msaa resolve). Clears depth to 1.0,
    // draws green at z=0.0 -> passes LESS, writes depth=0.0 and color=green to all 4 samples.
    vulkend_graphics_pass_t p1{};
    p1.as_nr = 0; p1.width = W; p1.height = H; p1.sample_count = 4u; p1.sample_mask = 0xFu;
    p1.vs_code_hash = kVsHash; p1.fs_code_hash = kFsHash;
    p1.vertex_count = 6; p1.instance_count = 1;
    p1.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p1.cull_mode = VK_CULL_MODE_NONE; p1.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p1.vertex_bindings = vbs_grn; p1.vertex_binding_count = 2;
    p1.vertex_attrs = attrs; p1.vertex_attr_count = 2;
    p1.rt_count = 1;
    p1.rts[0].mali_format = 187u; p1.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p1.rts[0].guest_va = kRtVa; p1.rts[0].row_stride = W * 4u;
    p1.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR; p1.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p1.rts[0].clear_color[3] = 1.0f; p1.rts[0].write_mask = 0xFu;
    p1.ds.enabled = true;
    p1.ds.mali_format = 76u; // D32_SFLOAT
    p1.ds.block_format = VULKEND_BLOCK_LINEAR;
    p1.ds.guest_va = kDsVa;
    p1.ds.row_stride = W * 4u;
    p1.ds.depth_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p1.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p1.ds.clear_depth = 1.0f;
    p1.ds.depth_test_enable = true;
    p1.ds.depth_write_enable = true;
    p1.ds.depth_compare_op = VK_COMPARE_OP_LESS;
    p1.ds.depth_resolve_mode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;

    // Pass 2: LOAD color + LOAD depth, draws blue at z=0.0 with LESS -> MUST be occluded by z=0.0!
    vulkend_graphics_pass_t p2 = p1;
    p2.vertex_bindings = vbs_blu;
    p2.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    p2.ds.depth_load_op = VK_ATTACHMENT_LOAD_OP_LOAD;

    // Pass 3: LOAD color + LOAD depth, draws red at z=0.0 with EQUAL on samples 0..1 only
    // -> resolves to average(red, red, green, green) = (128, 128, 0, 255).
    vulkend_graphics_pass_t p3 = p2;
    p3.vertex_bindings = vbs_red;
    p3.sample_mask = 0x3u;
    p3.ds.depth_compare_op = VK_COMPARE_OP_EQUAL;

    vulkend_stats_t st{};
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);
    CHECK(vulkend_exec_graphics(dev, &p3) == 0);
    vulkend_get_stats(dev, &st);
    CHECK(st.batched_graphics_passes >= 3u);
    CHECK(st.d2h_readbacks_skipped >= 3u);
    CHECK(vulkend_flush_pending(dev) == 0);

    const size_t mid_idx = (H / 2u) * W + (W / 2u);
    uint8_t px[4] = {};
    mmu.read(kRtVa + mid_idx * 4u, px, 4u);
    CHECK(std::abs(int(px[0]) - 128) <= 2);
    CHECK(std::abs(int(px[1]) - 128) <= 2);
    CHECK(px[2] == 0u && px[3] == 255u);

    float resolved_d = -1.0f;
    mmu.read(kDsVa + mid_idx * 4u, &resolved_d, sizeof(float));
    CHECK(std::fabs(resolved_d - 0.0f) < 1e-4f);

    vulkend_device_destroy(dev);
    std::printf("  [PASS] test_v223_batched_coalesced_msaa_ds (batched=%llu coalesced=%llu px=(%u,%u,%u) d=%.3f)\n",
                (unsigned long long)st.batched_graphics_passes,
                (unsigned long long)st.coalesced_render_passes,
                px[0], px[1], px[2], resolved_d);
}


static void test_v224_ws0_telemetry_attribution() {
    std::printf("[TEST] v224 WS-0: telemetry attribution (exclusive desc_parse, CPU-TID sync submit, MMU/rusage counters)...\n");
    const std::string trace_path = "/tmp/v224_ws0_unit_trace_" + std::to_string(getpid()) + ".json";
    std::remove(trace_path.c_str());
    setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    setenv("VULKEND_TRACE_SUBSPANS", "1", 1);
    setenv("VULKEND_PROFILE", "2", 1);

    MockMmu mmu;
    const uint32_t W = 32, H = 32;
    const uint64_t kRtVa = 0x18000000ULL;
    const uint64_t kVbVa = 0x18200000ULL;
    const uint64_t kColVa = 0x18210000ULL;
    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.map(kRtVa, size_t(W) * H * 4u, rw);
    mmu.map(kVbVa, 4096u, VULKEND_ACCESS_READ);
    mmu.map(kColVa, 4096u, VULKEND_ACCESS_READ);
    const float quad[12] = {-1.f,-1.f, 1.f,-1.f, 1.f,1.f, -1.f,-1.f, 1.f,1.f, -1.f,1.f};
    const float col[4] = {0.25f, 0.50f, 0.75f, 1.0f};
    mmu.write(kVbVa, quad, sizeof(quad));
    mmu.write(kColVa, col, sizeof(col));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = mock_lookup;
    cfg.mem_ctx = &mmu;
    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    const uint64_t kVsHash = 0x224001ULL;
    const uint64_t kFsHash = 0x224002ULL;
    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertInstSpv,
                                          sizeof(kVertInstSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragPassSpv,
                                          sizeof(kFragPassSpv) / sizeof(uint32_t)) == 0);

    vulkend_set_external_mmu_stats(dev, 4200ULL, 123ULL, 456ULL);
    vulkend_record_frame_rusage_counters(dev);

    vulkend_vertex_attr_t attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    vulkend_vertex_binding_t vbs[2]{};
    vbs[0] = {0, kVbVa, static_cast<uint32_t>(sizeof(quad)), 8, VK_VERTEX_INPUT_RATE_VERTEX, 0, false, nullptr};
    vbs[1] = {1, kColVa, 16, 16, VK_VERTEX_INPUT_RATE_INSTANCE, 1, false, nullptr};

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0; pass.width = W; pass.height = H; pass.sample_count = 1u; pass.sample_mask = 1u;
    pass.vs_code_hash = kVsHash; pass.fs_code_hash = kFsHash;
    pass.vertex_count = 6; pass.instance_count = 1;
    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.cull_mode = VK_CULL_MODE_NONE; pass.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    pass.vertex_bindings = vbs; pass.vertex_binding_count = 2;
    pass.vertex_attrs = attrs; pass.vertex_attr_count = 2;
    pass.rt_count = 1;
    pass.rts[0].mali_format = 187u; pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].guest_va = kRtVa; pass.rts[0].row_stride = W * 4u;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR; pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[3] = 1.0f; pass.rts[0].write_mask = 0xFu;

    for (int i = 0; i < 3; ++i) {
        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    }
    CHECK(vulkend_flush_pending(dev) == 0);

    vulkend_prof_breakdown_t br{};
    vulkend_get_prof_breakdown(dev, &br);
    const double sum_excl = br.rt_setup_ms + br.tex_upload_ms + br.rt_preload_ms +
                            br.srdt_parse_ms + br.vb_ib_ms + br.shader_lift_ms +
                            br.pso_lookup_ms + br.h2d_upload_ms + br.cmd_record_ms;
    CHECK(br.exec_gfx_total_ms > 0.0);
    CHECK(sum_excl <= br.exec_gfx_total_ms * 1.05 + 0.05);
    CHECK(br.desc_parse_net_ms <= br.exec_gfx_total_ms + 0.05);
    CHECK(br.ext_tlb_hits == 4200ULL);
    CHECK(br.ext_tlb_misses == 123ULL);
    CHECK(br.ext_lpae_walks == 456ULL);

    vulkend_device_destroy(dev);

    std::ifstream ifs(trace_path);
    CHECK(ifs.is_open());
    std::string trace_txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    CHECK(trace_txt.find("\"name\":\"batch_sync_submit\",\"cat\":\"vulkend.submit\",\"ph\":\"X\",\"pid\":1,\"tid\":1,") != std::string::npos);
    CHECK(trace_txt.find("\"name\":\"mmu_lpae_walks\"") != std::string::npos);
    CHECK(trace_txt.find("\"name\":\"rusage_minflt\"") != std::string::npos);
    CHECK(trace_txt.find("\"name\":\"rt_setup\"") != std::string::npos);

    unsetenv("VULKEND_TRACE_JSON");
    unsetenv("VULKEND_TRACE_SUBSPANS");
    std::remove(trace_path.c_str());
    std::printf("  [PASS] test_v224_ws0_telemetry_attribution (exec_gfx=%.3fms sum_excl=%.3fms desc_net=%.3fms)\n",
                br.exec_gfx_total_ms, sum_excl, br.desc_parse_net_ms);
}


/* v225 P8.2-B: Verify range-scoped compute/UMA sync in tex_upload + VB upload:
 *  - Non-overlapping async compute SSBO write followed by textured graphics pass
 *    skips synchronous flush_batch_locked(wait_gpu=true) and increments
 *    tex_comp_flush_skips + vb_comp_flush_skips (flush_sync_wait == 0).
 *  - Overlapping async compute SSBO write into the sampled texture's guest VA
 *    triggers a synchronous flush before CPU readback so the texture upload sees
 *    the exact compute-written green pixels (0xFF00FF00).
 */
static void test_v225_p82b_range_scoped_compute_tex_sync() {
    static const uint32_t kComputeFillGreenSpv[] = {
        0x07230203u, 0x00010500u, 0x00070000u, 0x00000014u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
        0x00000000u, 0x00000001u, 0x0007000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
        0x00000003u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00040047u,
        0x00000002u, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000004u, 0x00000006u, 0x00000004u, 0x00030047u,
        0x00000005u, 0x00000002u, 0x00050048u, 0x00000005u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u,
        0x00000003u, 0x00000022u, 0x00000001u, 0x00040047u, 0x00000003u, 0x00000021u, 0x00000000u, 0x00020013u,
        0x00000006u, 0x00030021u, 0x00000007u, 0x00000006u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u,
        0x00040017u, 0x00000009u, 0x00000008u, 0x00000003u, 0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u,
        0x00040020u, 0x0000000bu, 0x00000001u, 0x00000008u, 0x0004003bu, 0x0000000au, 0x00000002u, 0x00000001u,
        0x0003001du, 0x00000004u, 0x00000008u, 0x0003001eu, 0x00000005u, 0x00000004u, 0x00040020u, 0x0000000cu,
        0x0000000cu, 0x00000005u, 0x00040020u, 0x0000000du, 0x0000000cu, 0x00000008u, 0x0004003bu, 0x0000000cu,
        0x00000003u, 0x0000000cu, 0x0004002bu, 0x00000008u, 0x0000000eu, 0x00000000u, 0x0004002bu, 0x00000008u,
        0x0000000fu, 0xff00ff00u, 0x00050036u, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000007u, 0x000200f8u,
        0x00000010u, 0x00050041u, 0x0000000bu, 0x00000011u, 0x00000002u, 0x0000000eu, 0x0004003du, 0x00000008u,
        0x00000012u, 0x00000011u, 0x00060041u, 0x0000000du, 0x00000013u, 0x00000003u, 0x0000000eu, 0x00000012u,
        0x0003003eu, 0x00000013u, 0x0000000fu, 0x000100fdu, 0x00010038u,
    };

    MockMmu mmu;
    const uint32_t W = 4u, H = 4u;
    const uint64_t kVbVa = 0x10000000ULL;
    const uint64_t kColVa = 0x10010000ULL;
    const uint64_t kRtVa = 0x10020000ULL;
    const uint64_t kTexNonOvlpVa = 0x20000000ULL;
    const uint64_t kTexOvlpVa = 0x21000000ULL;
    const uint64_t kCompNonOvlpVa = 0x30000000ULL;
    const uint64_t kSpdVa = 0x40000000ULL;
    const uint64_t kCodeVa = 0x40010000ULL;
    const uint64_t kSrtVa = 0x40020000ULL;

    mmu.map(kVbVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kColVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kRtVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kTexNonOvlpVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kTexOvlpVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kCompNonOvlpVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kSpdVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kCodeVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC);
    mmu.map(kSrtVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);

    const float quad[12] = {-1.f, -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, 1.f};
    const float white[4] = {1.f, 1.f, 1.f, 1.f};
    mmu.write(kVbVa, quad, sizeof(quad));
    mmu.write(kColVa, white, sizeof(white));
    std::vector<uint8_t> init_aa(W * H * 4u, 0xAA); mmu.write(kTexNonOvlpVa, init_aa.data(), init_aa.size());
    std::vector<uint8_t> init_11(W * H * 4u, 0x11); mmu.write(kTexOvlpVa, init_11.data(), init_11.size());
    std::vector<uint8_t> init_00(W * H * 4u, 0x00); mmu.write(kCompNonOvlpVa, init_00.data(), init_00.size());

    vulkend_config_t cfg{};
    cfg.gpu_arch = 10u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = mock_lookup;
    cfg.mem_ctx = &mmu;

    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    vulkend_mem *vmem = vulkend_device_mem(dev);

    const uint64_t kVsHash = 0x225A0001ULL;
    const uint64_t kFsHash = 0x225A0002ULL;
    const uint64_t prog[1] = {0x7800000000000000ULL}; /* Valhall NOP with flow=END (bit 59) */
    const uint64_t kCsHash = vulkend_hash_code(prog, sizeof(prog));
    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertInstSpv,
                                          sizeof(kVertInstSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragPassSpv,
                                          sizeof(kFragPassSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kCsHash, kComputeFillGreenSpv,
                                          sizeof(kComputeFillGreenSpv) / sizeof(uint32_t)) == 0);

    auto dispatch_compute_write = [&](uint64_t dst_ssbo_va) {
        CHECK(vulkend_mem_write(vmem, 0u, kCodeVa, prog, sizeof(prog)).ok);
        uint32_t spd[16] = {};
        spd[0] = 8u | (1u << 4);
        spd[2] = static_cast<uint32_t>(kCodeVa & 0xFFFFFFFFu);
        spd[3] = static_cast<uint32_t>(kCodeVa >> 32);
        CHECK(vulkend_mem_write(vmem, 0u, kSpdVa, spd, sizeof(spd)).ok);

        const uint64_t tbl_va = kSrtVa + 256u;
        uint32_t bufs[8] = {};
        bufs[0] = 9u | (1u << 4);
        bufs[1] = W * H * 4u;
        bufs[2] = static_cast<uint32_t>(dst_ssbo_va & 0xFFFFFFFFu);
        bufs[3] = static_cast<uint32_t>(dst_ssbo_va >> 32);
        CHECK(vulkend_mem_write(vmem, 0u, tbl_va, bufs, sizeof(bufs)).ok);

        uint32_t srdt[4] = {};
        srdt[0] = static_cast<uint32_t>(tbl_va & 0xFFFFFFFFu);
        srdt[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (1u << 24);
        srdt[2] = sizeof(bufs);
        CHECK(vulkend_mem_write(vmem, 0u, kSrtVa, srdt, sizeof(srdt)).ok);

        const uint64_t fau_va = kSrtVa + 512u;
        uint32_t fau[64] = {};
        CHECK(vulkend_mem_write(vmem, 0u, fau_va, fau, sizeof(fau)).ok);

        uint32_t regs[96] = {};
        regs[32] = W * H; regs[33] = 1u; regs[34] = 1u;
        regs[40] = static_cast<uint32_t>(kSpdVa & 0xFFFFFFFFu);
        regs[41] = static_cast<uint32_t>(kSpdVa >> 32);
        regs[44] = static_cast<uint32_t>(fau_va & 0xFFFFFFFFu);
        regs[45] = static_cast<uint32_t>(fau_va >> 32);
        regs[46] = static_cast<uint32_t>(kSrtVa & 0xFFFFFFFFu);
        regs[47] = static_cast<uint32_t>(kSrtVa >> 32);
        regs[48] = 64u;
        regs[49] = 1u;
        CHECK(vulkend_exec_cs_compute(dev, 0u, 0x04u, regs, 96u) == 0);
    };

    vulkend_vertex_attr_t attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    vulkend_vertex_binding_t vbs[2]{};
    vbs[0] = {0, kVbVa, static_cast<uint32_t>(sizeof(quad)), 8, VK_VERTEX_INPUT_RATE_VERTEX, 0, false, nullptr};
    vbs[1] = {1, kColVa, 16, 16, VK_VERTEX_INPUT_RATE_INSTANCE, 1, false, nullptr};

    vulkend_texture_desc_t tex{};
    tex.slot = 0u;
    tex.guest_va = kTexNonOvlpVa;
    tex.width = W;
    tex.height = H;
    tex.depth = 1u;
    tex.mip_levels = 1u;
    tex.array_layers = 1u;
    tex.mali_format = 187u;
    tex.block_format = VULKEND_BLOCK_LINEAR;
    tex.row_stride = W * 4u;
    tex.swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0; pass.width = W; pass.height = H; pass.sample_count = 1u; pass.sample_mask = 1u;
    pass.vs_code_hash = kVsHash; pass.fs_code_hash = kFsHash;
    pass.vertex_count = 6; pass.instance_count = 1;
    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.cull_mode = VK_CULL_MODE_NONE; pass.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    pass.vertex_bindings = vbs; pass.vertex_binding_count = 2;
    pass.vertex_attrs = attrs; pass.vertex_attr_count = 2;
    pass.rt_count = 1;
    pass.rts[0].mali_format = 187u; pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].guest_va = kRtVa; pass.rts[0].row_stride = W * 4u;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR; pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[3] = 1.0f; pass.rts[0].write_mask = 0xFu;
    pass.textures = &tex;
    pass.texture_count = 1;

    // 1. Non-overlapping compute write -> graphics tex_upload + VB upload must NOT sync-flush.
    dispatch_compute_write(kCompNonOvlpVa);
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    vulkend_prof_breakdown_t br1{};
    vulkend_get_prof_breakdown(dev, &br1);
    CHECK(br1.flush_sync_wait == 0ULL);
    CHECK(br1.tex_comp_flush_skips >= 1ULL);
    CHECK(br1.tex_slice_uma_skips >= 1ULL);

    // 2. Overlapping compute write directly into kTexOvlpVa -> MUST sync-flush before tex_upload
    //    and make compute-written 0xFF00FF00 pixels visible in guest memory.
    dispatch_compute_write(kTexOvlpVa);
    tex.guest_va = kTexOvlpVa;
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    vulkend_prof_breakdown_t br2{};
    vulkend_get_prof_breakdown(dev, &br2);
    CHECK(br2.flush_sync_wait >= 1ULL);

    uint32_t ovlp_px[16] = {};
    CHECK(vulkend_mem_read(vmem, 0u, kTexOvlpVa, ovlp_px, sizeof(ovlp_px), VULKEND_ACCESS_READ).ok);
    for (uint32_t i = 0; i < 16u; ++i) {
        CHECK(ovlp_px[i] == 0xFF00FF00u);
    }

    CHECK(vulkend_flush_pending(dev) == 0);
    vulkend_device_destroy(dev);
    std::printf("  [PASS] test_v225_p82b_range_scoped_compute_tex_sync (non_ovlp sync_waits=%llu tex_skips=%llu vb_skips=%llu; ovlp sync_waits=%llu)\n",
                (unsigned long long)br1.flush_sync_wait,
                (unsigned long long)br1.tex_comp_flush_skips,
                (unsigned long long)br1.vb_comp_flush_skips,
                (unsigned long long)br2.flush_sync_wait);
}

int main() {
    test_ws4_batched_coalesced_msaa();
    test_ws4_1x_to_msaa_gpu_replication();
    test_ws3_tiled_multimip_plane_span_and_bogen();
    test_v218_native_msaa_and_s8_uint_tex_staging();
    test_v219_batched_resident_msaa_layered(false);
    test_v219_batched_resident_msaa_layered(true);
    test_v221_msaa_layered_g2g_tex_extract();
    test_v222_lazy_msaa_d2h_sync_flush();
    test_v223_batched_coalesced_msaa_ds();
    test_v224_ws0_telemetry_attribution();
    test_v225_p82b_range_scoped_compute_tex_sync();
    {
        std::printf("[TEST] v226 P9.3: VULKEND_HOST_ICD .json manifest library_path resolution...\n");
        const char *orig_icd = std::getenv("VULKEND_HOST_ICD");
        std::string saved_icd = orig_icd ? orig_icd : "";
        std::string so_path;
        if (!saved_icd.empty() && saved_icd.size() >= 3 && saved_icd.compare(saved_icd.size() - 3, 3, ".so") == 0) {
            so_path = saved_icd;
        } else if (std::ifstream("/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so").good()) {
            so_path = "/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so";
        }
        if (!so_path.empty()) {
            const std::string json_path = "/tmp/v226_test_icd_" + std::to_string(getpid()) + ".json";
            {
                std::ofstream ofs(json_path);
                ofs << "{\n  \"file_format_version\": \"1.0.0\",\n  \"ICD\": {\n    \"library_path\": \""
                    << so_path << "\"\n  }\n}\n";
            }
            MockMmu mmu;
            vulkend_config_t cfg{};
            cfg.gpu_arch = 11;
            cfg.gpu_id = 0xB8A20000u;
            cfg.mode = VULKEND_MODE_VULKAN_ONLY;
            cfg.host_icd_path = json_path.c_str();
            cfg.mem_ops.lookup_page = mock_lookup;
            cfg.mem_ctx = &mmu;
            vulkend_device *dev = vulkend_device_create(&cfg);
            CHECK(dev != nullptr);
            vulkend_device_destroy(dev);
            std::remove(json_path.c_str());
            std::printf("  [PASS] v226 P9.3 JSON ICD manifest resolution (%s -> %s)\n",
                        json_path.c_str(), so_path.c_str());
        } else {
            std::printf("  [SKIP] v226 P9.3 JSON ICD test (no direct .so path detected)\n");
        }
    }
    std::printf("test_vulkend_v213: ALL CHECKS PASSED\n");
    return 0;
}

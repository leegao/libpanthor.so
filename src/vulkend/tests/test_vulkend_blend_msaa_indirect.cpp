#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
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
//   location 1: vec4 color (per-instance, divisor=2 tested)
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

// Validated SPIR-V 1.6 blend-chained fragment shader:
//   RT0 = vec4(1.0 - in_col.r, in_col.g * 0.5, in_col.b, 1.0)
static const uint32_t kFragBlendChainedSpv[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x00000014u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x0007000Fu, 0x00000004u,
    0x00000001u, 0x6E69616Du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00030010u,
    0x00000001u, 0x00000007u, 0x00040047u, 0x00000002u, 0x0000001Eu, 0x00000000u,
    0x00040047u, 0x00000003u, 0x0000001Eu, 0x00000000u, 0x00020013u, 0x00000004u,
    0x00030021u, 0x00000005u, 0x00000004u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
    0x00000001u, 0x00000007u, 0x00040020u, 0x00000009u, 0x00000003u, 0x00000007u,
    0x0004003Bu, 0x00000008u, 0x00000002u, 0x00000001u, 0x0004003Bu, 0x00000009u,
    0x00000003u, 0x00000003u, 0x0004002Bu, 0x00000006u, 0x0000000Au, 0x3F800000u,
    0x0004002Bu, 0x00000006u, 0x0000000Bu, 0x3F000000u, 0x00050036u, 0x00000004u,
    0x00000001u, 0x00000000u, 0x00000005u, 0x000200F8u, 0x0000000Cu, 0x0004003Du,
    0x00000007u, 0x0000000Du, 0x00000002u, 0x00050051u, 0x00000006u, 0x0000000Eu,
    0x0000000Du, 0x00000000u, 0x00050051u, 0x00000006u, 0x0000000Fu, 0x0000000Du,
    0x00000001u, 0x00050051u, 0x00000006u, 0x00000010u, 0x0000000Du, 0x00000002u,
    0x00050083u, 0x00000006u, 0x00000011u, 0x0000000Au, 0x0000000Eu, 0x00050085u,
    0x00000006u, 0x00000012u, 0x0000000Fu, 0x0000000Bu, 0x00070050u, 0x00000007u,
    0x00000013u, 0x00000011u, 0x00000012u, 0x00000010u, 0x0000000Au, 0x0003003Eu,
    0x00000003u, 0x00000013u, 0x000100FDu, 0x00010038u,
};

struct MockPage {
    std::vector<uint8_t> data;
    uint32_t perms;
};

struct MockMmu {
    std::unordered_map<uint64_t, MockPage> pages;
    vulkend_fault_kind_t last_fault = VULKEND_FAULT_NONE;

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

static void on_fault_cb(const vulkend_fault_info_t *info, void *user) {
    static_cast<MockMmu *>(user)->last_fault = info->kind;
}

struct BlendProviderCtx {
    int chained_calls = 0;
};

static int blend_provider_translate(void *ctx, const vulkend_shader_request_t *req,
                                    vulkend_spirv_output_t *out) {
    auto *bctx = static_cast<BlendProviderCtx *>(ctx);
    if (req->stage == VULKEND_STAGE_FRAGMENT &&
        req->secondary_code != nullptr && req->secondary_bytes > 0) {
        bctx->chained_calls++;
        out->words = const_cast<uint32_t *>(kFragBlendChainedSpv);
        out->word_count = sizeof(kFragBlendChainedSpv) / sizeof(uint32_t);
        return 0;
    }
    return -1;
}

static bool near_u8(uint8_t a, uint8_t b, int tol = 4) {
    return std::abs(static_cast<int>(a) - static_cast<int>(b)) <= tol;
}

int main() {
    MockMmu mmu;
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.force_sync_per_kick = true;
    cfg.mem_ops.lookup_page = mock_lookup;
    cfg.mem_ctx = &mmu;
    cfg.on_fault = on_fault_cb;
    cfg.on_fault_user = &mmu;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint64_t kVsHash = 0xCC01000000000001ULL;
    const uint64_t kFsHash = 0xDD01000000000002ULL;
    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertInstSpv,
                                          sizeof(kVertInstSpv) / sizeof(uint32_t)) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragPassSpv,
                                          sizeof(kFragPassSpv) / sizeof(uint32_t)) == 0);

    BlendProviderCtx bp_ctx{};
    vulkend_shader_provider_ops_t bp_ops{};
    bp_ops.name = "test_blend_chainer";
    bp_ops.translate_to_spirv = blend_provider_translate;
    CHECK(vulkend_register_shader_provider(dev, &bp_ops, &bp_ctx, 100) == 0);

    const uint32_t W = 16, H = 16;
    const uint32_t RW = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    const uint64_t kVbPosVa = 0x20000000ULL;
    const uint64_t kVbColVa = 0x20010000ULL;
    const uint64_t kIbU8Va  = 0x20020000ULL;
    const uint64_t kIndVa   = 0x20030000ULL;
    const uint64_t kRtVa    = 0x20040000ULL;
    const uint64_t kOccVa   = 0x20050000ULL;
    const uint64_t kTsVa    = 0x20060000ULL;
    const uint64_t kRoOccVa = 0x20070000ULL;

    mmu.map(kVbPosVa, 4096, RW);
    mmu.map(kVbColVa, 4096, RW);
    mmu.map(kIbU8Va,  4096, RW);
    mmu.map(kIndVa,   4096, RW);
    mmu.map(kRtVa,    4096, RW);
    mmu.map(kOccVa,   4096, RW);
    mmu.map(kTsVa,    4096, RW);
    mmu.map(kRoOccVa, 4096, VULKEND_ACCESS_READ); /* Read-only page for negative fault test */

    // Full-screen quad vertices (two triangles via triangle strip or 2 strips with 0xFF restart)
    // Strip 0: left half (x in [-1, 0]) -> vertices 0,1,2,3
    // Strip 1: right half (x in [0, 1]) -> vertices 4,5,6,7
    const float pos_verts[8][2] = {
        {-1.0f, -1.0f}, { 0.0f, -1.0f}, {-1.0f,  1.0f}, { 0.0f,  1.0f},
        { 0.0f, -1.0f}, { 1.0f, -1.0f}, { 0.0f,  1.0f}, { 1.0f,  1.0f},
    };
    mmu.write(kVbPosVa, pos_verts, sizeof(pos_verts));

    // Per-instance colors: element 0 = Red (1, 0.8, 0.2, 1), element 1 = Blue (0, 0.4, 1, 1)
    const float inst_cols[2][4] = {
        {1.0f, 0.8f, 0.2f, 1.0f},
        {0.0f, 0.4f, 1.0f, 1.0f},
    };
    mmu.write(kVbColVa, inst_cols, sizeof(inst_cols));

    // UINT8 index buffer with 0xFF primitive restart between two triangle strips
    const uint8_t u8_indices[9] = {0, 1, 2, 3, 0xFFu, 4, 5, 6, 7};
    mmu.write(kIbU8Va, u8_indices, sizeof(u8_indices));

    vulkend_vertex_binding_t vbs[2]{};
    vbs[0] = {0, kVbPosVa, sizeof(pos_verts), sizeof(float) * 2u, VK_VERTEX_INPUT_RATE_VERTEX, 0, false};
    vbs[1] = {1, kVbColVa, sizeof(inst_cols), sizeof(float) * 4u, VK_VERTEX_INPUT_RATE_INSTANCE, 2, false};

    vulkend_vertex_attr_t attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};

    auto make_pass = [&]() {
        vulkend_graphics_pass_t p{};
        p.as_nr = 0;
        p.width = W;
        p.height = H;
        p.rt_count = 1;
        p.rts[0].mali_format = 187; /* R8G8B8A8_UNORM */
        p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        p.rts[0].guest_va = kRtVa;
        p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        p.rts[0].clear_color[0] = 0.0f;
        p.rts[0].clear_color[1] = 0.0f;
        p.rts[0].clear_color[2] = 0.0f;
        p.rts[0].clear_color[3] = 1.0f;
        p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        p.primitive_restart_enable = true;
        p.cull_mode = VK_CULL_MODE_NONE;
        p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        p.vs_code_hash = kVsHash;
        p.fs_code_hash = kFsHash;
        p.vertex_bindings = vbs;
        p.vertex_binding_count = 2;
        p.vertex_attrs = attrs;
        p.vertex_attr_count = 2;
        return p;
    };


    // Case 0: Non-indexed vkCmdDrawIndirect (left half strip)
    {
        VkDrawIndirectCommand ind{};
        ind.vertexCount = 4;
        ind.instanceCount = 1;
        ind.firstVertex = 0;
        ind.firstInstance = 0;
        mmu.write(kIndVa, &ind, sizeof(ind));

        vulkend_graphics_pass_t p0 = make_pass();
        p0.indexed = false;
        p0.indirect_draw = true;
        p0.indirect_buffer_va = kIndVa;
        p0.indirect_draw_count = 1;
        CHECK(vulkend_exec_graphics(dev, &p0) == 0);
        std::vector<uint8_t> fb(W * H * 4u, 0);
        mmu.read(kRtVa, fb.data(), fb.size());
        const uint8_t *px = &fb[(8 * W + 4) * 4];
        CHECK(near_u8(px[0], 255) && near_u8(px[1], 204) && near_u8(px[2], 51));
    }

    // Case 1: VK_INDEX_TYPE_UINT8_EXT + primitive_restart (0xFF) + instanced divisor=2 +
    //         indirect indexed draw + occlusion & timestamp queries.
    {
        VkDrawIndexedIndirectCommand ind{};
        ind.indexCount = 9;
        ind.instanceCount = 2; // With divisor=2, both instance 0 and instance 1 read inst_cols[0] (Red)
        ind.firstIndex = 0;
        ind.vertexOffset = 0;
        ind.firstInstance = 0;
        mmu.write(kIndVa, &ind, sizeof(ind));

        vulkend_graphics_pass_t p = make_pass();
        p.indexed = true;
        p.index_buffer_va = kIbU8Va;
        p.index_buffer_bytes = sizeof(u8_indices);
        p.index_type = VK_INDEX_TYPE_UINT8_EXT;
        p.indirect_draw = true;
        p.indirect_buffer_va = kIndVa;
        p.indirect_draw_count = 1;
        p.occlusion_query_va = kOccVa;
        p.occlusion_query_precise = true;
        p.timestamp_begin_va = kTsVa;
        p.timestamp_end_va = kTsVa + 8u;

        CHECK(vulkend_exec_graphics(dev, &p) == 0);

        std::vector<uint8_t> fb(W * H * 4u, 0);
        mmu.read(kRtVa, fb.data(), fb.size());
        // Both left (x=4) and right (x=12) halves must be covered via the two restarted strips
        const uint8_t *px_left = &fb[(8 * W + 4) * 4];
        const uint8_t *px_right = &fb[(8 * W + 12) * 4];
        CHECK(near_u8(px_left[0], 255) && near_u8(px_left[1], 204) && near_u8(px_left[2], 51));
        CHECK(near_u8(px_right[0], 255) && near_u8(px_right[1], 204) && near_u8(px_right[2], 51));

        uint64_t occ = 0, ts0 = 0, ts1 = 0;
        mmu.read(kOccVa, &occ, sizeof(occ));
        mmu.read(kTsVa, &ts0, sizeof(ts0));
        mmu.read(kTsVa + 8u, &ts1, sizeof(ts1));
        // Two instances covering 16x16 = 512 samples passed (at least 256)
        CHECK(occ >= 256u);
        CHECK(ts1 >= ts0);
    }

    // Case 2: Instanced vertex divisor=2 with firstInstance=2 -> reads inst_cols[1] (Blue)
    {
        VkDrawIndexedIndirectCommand ind{};
        ind.indexCount = 9;
        ind.instanceCount = 3; // instances 0,1 -> elem 0 (Red); instance 2 -> 2/2 == 1 (Blue)
        ind.firstIndex = 0;
        ind.vertexOffset = 0;
        ind.firstInstance = 0;
        mmu.write(kIndVa, &ind, sizeof(ind));

        vulkend_graphics_pass_t p = make_pass();
        p.indexed = true;
        p.index_buffer_va = kIbU8Va;
        p.index_buffer_bytes = sizeof(u8_indices);
        p.index_type = VK_INDEX_TYPE_UINT8_EXT;
        p.indirect_draw = true;
        p.indirect_buffer_va = kIndVa;
        p.indirect_draw_count = 1;

        CHECK(vulkend_exec_graphics(dev, &p) == 0);
        std::vector<uint8_t> fb(W * H * 4u, 0);
        mmu.read(kRtVa, fb.data(), fb.size());
        const uint8_t *px = &fb[(8 * W + 8) * 4];
        CHECK(near_u8(px[0], 0) && near_u8(px[1], 102) && near_u8(px[2], 255));
    }

    // Case 3: Programmable blend shader chaining via secondary_code
    {
        const uint8_t fake_blend_bin[16] = {0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        vulkend_graphics_pass_t p = make_pass();
        p.indexed = true;
        p.index_buffer_va = kIbU8Va;
        p.index_buffer_bytes = sizeof(u8_indices);
        p.index_type = VK_INDEX_TYPE_UINT8_EXT;
        p.index_count = 9;
        p.instance_count = 1;
        p.rts[0].blend_shader_hash = vulkend_hash_code(fake_blend_bin, sizeof(fake_blend_bin));
        p.rts[0].blend_shader_code = fake_blend_bin;
        p.rts[0].blend_shader_bytes = sizeof(fake_blend_bin);

        CHECK(vulkend_exec_graphics(dev, &p) == 0);
        CHECK(bp_ctx.chained_calls == 1);

        // Chained blend shader transforms Red(1.0, 0.8, 0.2) -> (0.0, 0.4, 0.2, 1.0)
        std::vector<uint8_t> fb(W * H * 4u, 0);
        mmu.read(kRtVa, fb.data(), fb.size());
        const uint8_t *px = &fb[(8 * W + 4) * 4];
        CHECK(near_u8(px[0], 0) && near_u8(px[1], 102) && near_u8(px[2], 51));
    }

    // Case 4: 4x MSAA + sample_mask (2 of 4 samples enabled -> 50% average resolve)
    {
        vulkend_graphics_pass_t p = make_pass();
        p.sample_count = 4;
        p.sample_mask = 0x3u; // Enable only samples 0 and 1 out of 4
        p.indexed = true;
        p.index_buffer_va = kIbU8Va;
        p.index_buffer_bytes = sizeof(u8_indices);
        p.index_type = VK_INDEX_TYPE_UINT8_EXT;
        p.index_count = 9;
        p.instance_count = 1;
        // Clear color is black (0,0,0,1), quad draws Red (255, 204, 51, 255) on 2 of 4 samples
        // Average resolve -> (128, 102, 26, 255)
        CHECK(vulkend_exec_graphics(dev, &p) == 0);

        std::vector<uint8_t> fb(W * H * 4u, 0);
        mmu.read(kRtVa, fb.data(), fb.size());
        const uint8_t *px = &fb[(8 * W + 4) * 4];
        CHECK(near_u8(px[0], 128, 6) && near_u8(px[1], 102, 6) && near_u8(px[2], 26, 6));
    }

    // Case 5: Negative test — RO occlusion query VA triggers VULKEND_FAULT_MMU_PERMISSION
    {
        mmu.last_fault = VULKEND_FAULT_NONE;
        vulkend_graphics_pass_t p = make_pass();
        p.indexed = true;
        p.index_buffer_va = kIbU8Va;
        p.index_buffer_bytes = sizeof(u8_indices);
        p.index_type = VK_INDEX_TYPE_UINT8_EXT;
        p.index_count = 9;
        p.instance_count = 1;
        p.occlusion_query_va = kRoOccVa;

        CHECK(vulkend_exec_graphics(dev, &p) != 0);
        CHECK(mmu.last_fault == VULKEND_FAULT_MMU_PERMISSION);
    }

    // Case 6: Negative test — invalid MSAA sample count (3) triggers VULKEND_FAULT_DATA_INVALID
    {
        mmu.last_fault = VULKEND_FAULT_NONE;
        vulkend_graphics_pass_t p = make_pass();
        p.sample_count = 3;
        CHECK(vulkend_exec_graphics(dev, &p) != 0);
        CHECK(mmu.last_fault == VULKEND_FAULT_DATA_INVALID);
    }

    vulkend_device_destroy(dev);
    std::printf("test_vulkend_blend_msaa_indirect: ALL CHECKS PASSED\n");
    return 0;
}

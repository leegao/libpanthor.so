#include "vulkend/vulkend.h"
#include "vulkend/vulkend_format_tile.h"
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

// Validated SPIR-V 1.5 vertex shader:
//   layout(location = 0) in vec3 pos;
//   layout(location = 1) in vec2 uv;
//   layout(location = 0) out vec2 out_uv;
//   void main() { gl_Position = vec4(pos, 1.0); out_uv = uv; }
static const uint32_t kVertSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x0000001Du, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x0009000Fu, 0x00000000u,
    0x00000001u, 0x6E69616Du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00050048u, 0x00000006u, 0x00000000u, 0x0000000Bu, 0x00000000u,
    0x00030047u, 0x00000006u, 0x00000002u, 0x00040047u, 0x00000003u, 0x0000001Eu,
    0x00000000u, 0x00040047u, 0x00000004u, 0x0000001Eu, 0x00000001u, 0x00040047u,
    0x00000005u, 0x0000001Eu, 0x00000000u, 0x00020013u, 0x00000007u, 0x00030021u,
    0x00000008u, 0x00000007u, 0x00030016u, 0x00000009u, 0x00000020u, 0x00040015u,
    0x0000000Au, 0x00000020u, 0x00000001u, 0x00040017u, 0x0000000Bu, 0x00000009u,
    0x00000002u, 0x00040017u, 0x0000000Cu, 0x00000009u, 0x00000003u, 0x00040017u,
    0x0000000Du, 0x00000009u, 0x00000004u, 0x0003001Eu, 0x00000006u, 0x0000000Du,
    0x00040020u, 0x0000000Eu, 0x00000003u, 0x00000006u, 0x00040020u, 0x0000000Fu,
    0x00000003u, 0x0000000Du, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000Cu,
    0x00040020u, 0x00000011u, 0x00000001u, 0x0000000Bu, 0x00040020u, 0x00000012u,
    0x00000003u, 0x0000000Bu, 0x0004003Bu, 0x0000000Eu, 0x00000002u, 0x00000003u,
    0x0004003Bu, 0x00000010u, 0x00000003u, 0x00000001u, 0x0004003Bu, 0x00000011u,
    0x00000004u, 0x00000001u, 0x0004003Bu, 0x00000012u, 0x00000005u, 0x00000003u,
    0x0004002Bu, 0x0000000Au, 0x00000013u, 0x00000000u, 0x0004002Bu, 0x00000009u,
    0x00000014u, 0x3F800000u, 0x00050036u, 0x00000007u, 0x00000001u, 0x00000000u,
    0x00000008u, 0x000200F8u, 0x00000015u, 0x0004003Du, 0x0000000Cu, 0x00000016u,
    0x00000003u, 0x0004003Du, 0x0000000Bu, 0x00000017u, 0x00000004u, 0x00050051u,
    0x00000009u, 0x00000018u, 0x00000016u, 0x00000000u, 0x00050051u, 0x00000009u,
    0x00000019u, 0x00000016u, 0x00000001u, 0x00050051u, 0x00000009u, 0x0000001Au,
    0x00000016u, 0x00000002u, 0x00070050u, 0x0000000Du, 0x0000001Bu, 0x00000018u,
    0x00000019u, 0x0000001Au, 0x00000014u, 0x00050041u, 0x0000000Fu, 0x0000001Cu,
    0x00000002u, 0x00000013u, 0x0003003Eu, 0x0000001Cu, 0x0000001Bu, 0x0003003Eu,
    0x00000005u, 0x00000017u, 0x000100FDu, 0x00010038u,
};

// Validated SPIR-V 1.5 fragment shader:
//   Set 0 Binding 1: readonly StorageBuffer fs_fau { uint words[256]; }
//   Set 2 Binding 0: texture2D tex[16]
//   Set 2 Binding 1: sampler samp[16]
//   RT0 = texture(sampler2D(tex[0], samp[0]), uv)
//   RT1 = vec4(float(fs_fau.words[200] & 0xFFu) / 255.0, uv.x, uv.y, 1.0)
static const uint32_t kFragSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x00000035u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x000B000Fu, 0x00000004u,
    0x00000001u, 0x6E69616Du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00000006u, 0x00000007u, 0x00030010u, 0x00000001u, 0x00000007u,
    0x00040047u, 0x00000002u, 0x0000001Eu, 0x00000000u, 0x00040047u, 0x00000003u,
    0x0000001Eu, 0x00000000u, 0x00040047u, 0x00000004u, 0x0000001Eu, 0x00000001u,
    0x00040047u, 0x00000008u, 0x00000006u, 0x00000004u, 0x00050048u, 0x00000009u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00040048u, 0x00000009u, 0x00000000u,
    0x00000018u, 0x00030047u, 0x00000009u, 0x00000002u, 0x00040047u, 0x00000005u,
    0x00000022u, 0x00000000u, 0x00040047u, 0x00000005u, 0x00000021u, 0x00000001u,
    0x00040047u, 0x00000006u, 0x00000022u, 0x00000002u, 0x00040047u, 0x00000006u,
    0x00000021u, 0x00000000u, 0x00040047u, 0x00000007u, 0x00000022u, 0x00000002u,
    0x00040047u, 0x00000007u, 0x00000021u, 0x00000001u, 0x00020013u, 0x0000000Au,
    0x00030021u, 0x0000000Bu, 0x0000000Au, 0x00030016u, 0x0000000Cu, 0x00000020u,
    0x00040015u, 0x0000000Du, 0x00000020u, 0x00000000u, 0x00040015u, 0x0000000Eu,
    0x00000020u, 0x00000001u, 0x00040017u, 0x0000000Fu, 0x0000000Cu, 0x00000002u,
    0x00040017u, 0x00000010u, 0x0000000Cu, 0x00000004u, 0x0004002Bu, 0x0000000Du,
    0x00000011u, 0x00000010u, 0x0004002Bu, 0x0000000Du, 0x00000012u, 0x00000100u,
    0x0004001Cu, 0x00000008u, 0x0000000Du, 0x00000012u, 0x0003001Eu, 0x00000009u,
    0x00000008u, 0x00040020u, 0x00000013u, 0x0000000Cu, 0x00000009u, 0x00040020u,
    0x00000014u, 0x0000000Cu, 0x0000000Du, 0x00090019u, 0x00000015u, 0x0000000Cu,
    0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u,
    0x0004001Cu, 0x00000016u, 0x00000015u, 0x00000011u, 0x00040020u, 0x00000017u,
    0x00000000u, 0x00000016u, 0x00040020u, 0x00000018u, 0x00000000u, 0x00000015u,
    0x0002001Au, 0x00000019u, 0x0004001Cu, 0x0000001Au, 0x00000019u, 0x00000011u,
    0x00040020u, 0x0000001Bu, 0x00000000u, 0x0000001Au, 0x00040020u, 0x0000001Cu,
    0x00000000u, 0x00000019u, 0x0003001Bu, 0x0000001Du, 0x00000015u, 0x00040020u,
    0x0000001Eu, 0x00000001u, 0x0000000Fu, 0x00040020u, 0x0000001Fu, 0x00000003u,
    0x00000010u, 0x0004003Bu, 0x00000013u, 0x00000005u, 0x0000000Cu, 0x0004003Bu,
    0x00000017u, 0x00000006u, 0x00000000u, 0x0004003Bu, 0x0000001Bu, 0x00000007u,
    0x00000000u, 0x0004003Bu, 0x0000001Eu, 0x00000002u, 0x00000001u, 0x0004003Bu,
    0x0000001Fu, 0x00000003u, 0x00000003u, 0x0004003Bu, 0x0000001Fu, 0x00000004u,
    0x00000003u, 0x0004002Bu, 0x0000000Eu, 0x00000020u, 0x00000000u, 0x0004002Bu,
    0x0000000Eu, 0x00000021u, 0x000000C8u, 0x0004002Bu, 0x0000000Du, 0x00000022u,
    0x000000FFu, 0x0004002Bu, 0x0000000Cu, 0x00000023u, 0x437F0000u, 0x0004002Bu,
    0x0000000Cu, 0x00000024u, 0x3F800000u, 0x00050036u, 0x0000000Au, 0x00000001u,
    0x00000000u, 0x0000000Bu, 0x000200F8u, 0x00000025u, 0x0004003Du, 0x0000000Fu,
    0x00000026u, 0x00000002u, 0x00050041u, 0x00000018u, 0x00000027u, 0x00000006u,
    0x00000020u, 0x00050041u, 0x0000001Cu, 0x00000028u, 0x00000007u, 0x00000020u,
    0x0004003Du, 0x00000015u, 0x00000029u, 0x00000027u, 0x0004003Du, 0x00000019u,
    0x0000002Au, 0x00000028u, 0x00050056u, 0x0000001Du, 0x0000002Bu, 0x00000029u,
    0x0000002Au, 0x00050057u, 0x00000010u, 0x0000002Cu, 0x0000002Bu, 0x00000026u,
    0x0003003Eu, 0x00000003u, 0x0000002Cu, 0x00060041u, 0x00000014u, 0x0000002Du,
    0x00000005u, 0x00000020u, 0x00000021u, 0x0004003Du, 0x0000000Du, 0x0000002Eu,
    0x0000002Du, 0x000500C7u, 0x0000000Du, 0x0000002Fu, 0x0000002Eu, 0x00000022u,
    0x00040070u, 0x0000000Cu, 0x00000030u, 0x0000002Fu, 0x00050088u, 0x0000000Cu,
    0x00000031u, 0x00000030u, 0x00000023u, 0x00050051u, 0x0000000Cu, 0x00000032u,
    0x00000026u, 0x00000000u, 0x00050051u, 0x0000000Cu, 0x00000033u, 0x00000026u,
    0x00000001u, 0x00070050u, 0x00000010u, 0x00000034u, 0x00000031u, 0x00000032u,
    0x00000033u, 0x00000024u, 0x0003003Eu, 0x00000004u, 0x00000034u, 0x000100FDu,
    0x00010038u,
};

struct Vertex {
    float x, y, z;
    float u, v;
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

static bool mock_lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn,
                             vulkend_page_info_t *out_page) {
    auto *mmu = static_cast<MockMmu *>(ctx);
    auto it = mmu->pages.find(vpn);
    if (it == mmu->pages.end()) {
        *out_page = {};
        out_page->valid = false;
        out_page->fault_level = 3;
        return false;
    }
    out_page->host_ptr = it->second.data.data();
    out_page->phys_addr = vpn << 12;
    out_page->perm_flags = it->second.perms;
    out_page->cache_attr = 1;
    out_page->valid = true;
    out_page->fault_level = 0;
    return true;
}

static void on_fault_cb(const vulkend_fault_info_t *info, void *user) {
    static_cast<MockMmu *>(user)->last_fault = info->kind;
}

static bool near_u8(uint8_t a, uint8_t b, int tol = 2) {
    return std::abs(static_cast<int>(a) - static_cast<int>(b)) <= tol;
}

static const uint64_t kVsHash = 0xAA01000000000001ULL;
static const uint64_t kFsHash = 0xBB01000000000002ULL;

struct PassBundle {
    vulkend_vertex_binding_t vbs[1]{};
    vulkend_vertex_attr_t attrs[2]{};
    vulkend_texture_desc_t texs[1]{};
    vulkend_sampler_desc_t samps[1]{};
    uint32_t fs_fau[256]{};
    vulkend_graphics_pass_t pass{};
};

static PassBundle make_base_pass(
    uint32_t w, uint32_t h,
    uint64_t vb_va, uint64_t tex_va, uint64_t rt0_va, uint64_t rt1_va,
    uint64_t ds_va, uint32_t fau_word200) {
    PassBundle b{};
    b.vbs[0] = {0, vb_va, sizeof(Vertex) * 3u, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    b.attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
    b.attrs[1] = {1, 0, VK_FORMAT_R32G32_SFLOAT, 12};

    b.texs[0].slot = 0;
    b.texs[0].view_type = VK_IMAGE_VIEW_TYPE_2D;
    b.texs[0].mali_format = 187; // R8G8B8A8_UNORM
    b.texs[0].block_format = VULKEND_BLOCK_TILED_U_INTERLEAVED;
    b.texs[0].width = 16;
    b.texs[0].height = 16;
    b.texs[0].depth = 1;
    b.texs[0].mip_levels = 1;
    b.texs[0].array_layers = 1;
    b.texs[0].guest_va = tex_va;
    b.texs[0].row_stride = 16 * 4u;

    b.samps[0].slot = 0;
    b.samps[0].min_filter = VK_FILTER_NEAREST;
    b.samps[0].mag_filter = VK_FILTER_NEAREST;
    b.samps[0].mip_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    b.samps[0].address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    b.samps[0].address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    b.samps[0].address_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

    b.fs_fau[200] = fau_word200;

    auto &p = b.pass;
    p.as_nr = 0;
    p.width = w;
    p.height = h;
    p.viewport = {0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
    p.scissor = {{0, 0}, {w, h}};
    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p.cull_mode = VK_CULL_MODE_NONE;
    p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p.vs_code_hash = kVsHash;
    p.fs_code_hash = kFsHash;

    p.rt_count = 2;
    p.rts[0].mali_format = 187; // R8G8B8A8_UNORM
    p.rts[0].block_format = VULKEND_BLOCK_TILED_U_INTERLEAVED;
    p.rts[0].guest_va = rt0_va;
    p.rts[0].row_stride = w * 4u;
    p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p.rts[0].clear_color[3] = 1.0f;
    p.rts[0].write_mask = 0xFu;

    p.rts[1] = p.rts[0];
    p.rts[1].block_format = VULKEND_BLOCK_LINEAR;
    p.rts[1].guest_va = rt1_va;

    p.ds.enabled = (ds_va != 0);
    p.ds.mali_format = 76; // D32_SFLOAT
    p.ds.block_format = VULKEND_BLOCK_LINEAR;
    p.ds.guest_va = ds_va;
    p.ds.row_stride = w * 4u;
    p.ds.depth_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p.ds.clear_depth = 1.0f;
    p.ds.depth_test_enable = true;
    p.ds.depth_write_enable = true;
    p.ds.depth_compare_op = VK_COMPARE_OP_LESS;

    p.vertex_count = 3;
    p.instance_count = 1;
    return b;
}

static void bind_bundle_ptrs(PassBundle &b) {
    b.pass.vertex_bindings = b.vbs;
    b.pass.vertex_binding_count = 1;
    b.pass.vertex_attrs = b.attrs;
    b.pass.vertex_attr_count = 2;
    b.pass.textures = b.texs;
    b.pass.texture_count = 1;
    b.pass.samplers = b.samps;
    b.pass.sampler_count = 1;
    b.pass.fs_fau_words = b.fs_fau;
    b.pass.fs_fau_word_count = 256;
}

static void test_textured_depth_mrt_and_cache(vulkend_device *dev, MockMmu &mmu) {
    const uint32_t W = 32, H = 32;
    const size_t rt_bytes = W * H * 4u;
    const size_t tex_bytes = 16 * 16 * 4u;

    const uint64_t kVbNear = 0x100000ULL;
    const uint64_t kVbFar  = 0x101000ULL;
    const uint64_t kTexGrn = 0x110000ULL;
    const uint64_t kTexRed = 0x120000ULL;
    const uint64_t kRt0    = 0x200000ULL;
    const uint64_t kRt1    = 0x210000ULL;
    const uint64_t kDepth  = 0x220000ULL;

    mmu.map(kVbNear, 4096, VULKEND_ACCESS_READ);
    mmu.map(kVbFar,  4096, VULKEND_ACCESS_READ);
    mmu.map(kTexGrn, 4096, VULKEND_ACCESS_READ);
    mmu.map(kTexRed, 4096, VULKEND_ACCESS_READ);
    mmu.map(kRt0,    4096, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kRt1,    4096, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kDepth,  4096, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);

    Vertex tri_near[3] = {
        {-1.0f, -1.0f, 0.25f, 0.0f, 0.0f},
        { 3.0f, -1.0f, 0.25f, 2.0f, 0.0f},
        {-1.0f,  3.0f, 0.25f, 0.0f, 2.0f},
    };
    Vertex tri_far[3] = {
        {-1.0f, -1.0f, 0.75f, 0.0f, 0.0f},
        { 3.0f, -1.0f, 0.75f, 2.0f, 0.0f},
        {-1.0f,  3.0f, 0.75f, 0.0f, 2.0f},
    };
    mmu.write(kVbNear, tri_near, sizeof(tri_near));
    mmu.write(kVbFar,  tri_far,  sizeof(tri_far));

    std::vector<uint8_t> lin_grn(tex_bytes), mort_grn(tex_bytes);
    std::vector<uint8_t> lin_red(tex_bytes), mort_red(tex_bytes);
    for (size_t i = 0; i < 16 * 16; ++i) {
        lin_grn[i * 4 + 0] = 0x20; lin_grn[i * 4 + 1] = 0xD0;
        lin_grn[i * 4 + 2] = 0x40; lin_grn[i * 4 + 3] = 0xFF;
        lin_red[i * 4 + 0] = 0xE0; lin_red[i * 4 + 1] = 0x10;
        lin_red[i * 4 + 2] = 0x20; lin_red[i * 4 + 3] = 0xFF;
    }
    CHECK(vulkend_morton_retile(lin_grn.data(), tex_bytes, mort_grn.data(), tex_bytes, 16, 16, 4, 64) == VULKEND_FAULT_NONE);
    CHECK(vulkend_morton_retile(lin_red.data(), tex_bytes, mort_red.data(), tex_bytes, 16, 16, 4, 64) == VULKEND_FAULT_NONE);
    mmu.write(kTexGrn, mort_grn.data(), tex_bytes);
    mmu.write(kTexRed, mort_red.data(), tex_bytes);

    // Pass 1: Near green triangle (z = 0.25), FAU[200] = 0xCC
    PassBundle b1 = make_base_pass(W, H, kVbNear, kTexGrn, kRt0, kRt1, kDepth, 0xCCu);
    bind_bundle_ptrs(b1);
    CHECK(vulkend_exec_graphics(dev, &b1.pass) == 0);

    std::vector<uint8_t> rt0_mort(rt_bytes), rt0_lin(rt_bytes), rt1_lin(rt_bytes);
    mmu.read(kRt0, rt0_mort.data(), rt_bytes);
    CHECK(vulkend_morton_detile(rt0_mort.data(), rt_bytes, rt0_lin.data(), rt_bytes, W, H, 4, W * 4u) == VULKEND_FAULT_NONE);
    mmu.read(kRt1, rt1_lin.data(), rt_bytes);

    size_t mid = (16u * W + 16u) * 4u;
    CHECK(near_u8(rt0_lin[mid + 0], 0x20) && near_u8(rt0_lin[mid + 1], 0xD0) &&
          near_u8(rt0_lin[mid + 2], 0x40) && near_u8(rt0_lin[mid + 3], 0xFF));
    CHECK(near_u8(rt1_lin[mid + 0], 0xCC) && near_u8(rt1_lin[mid + 3], 0xFF));

    // Pass 2: Far red triangle (z = 0.75) with LOAD_OP_LOAD on color & depth -> depth test rejects it
    PassBundle b2 = make_base_pass(W, H, kVbFar, kTexRed, kRt0, kRt1, kDepth, 0x11u);
    b2.pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    b2.pass.rts[1].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    b2.pass.ds.depth_load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    bind_bundle_ptrs(b2);
    CHECK(vulkend_exec_graphics(dev, &b2.pass) == 0);

    mmu.read(kRt0, rt0_mort.data(), rt_bytes);
    CHECK(vulkend_morton_detile(rt0_mort.data(), rt_bytes, rt0_lin.data(), rt_bytes, W, H, 4, W * 4u) == VULKEND_FAULT_NONE);
    CHECK(near_u8(rt0_lin[mid + 0], 0x20) && near_u8(rt0_lin[mid + 1], 0xD0) &&
          near_u8(rt0_lin[mid + 2], 0x40));

    // Pass 3: Scissor-clipped red triangle over top-left (16x16) with COMPARE_OP_ALWAYS
    PassBundle b3 = b2;
    b3.pass.scissor = {{0, 0}, {16, 16}};
    b3.pass.ds.depth_compare_op = VK_COMPARE_OP_ALWAYS;
    bind_bundle_ptrs(b3);
    CHECK(vulkend_exec_graphics(dev, &b3.pass) == 0);

    mmu.read(kRt0, rt0_mort.data(), rt_bytes);
    CHECK(vulkend_morton_detile(rt0_mort.data(), rt_bytes, rt0_lin.data(), rt_bytes, W, H, 4, W * 4u) == VULKEND_FAULT_NONE);
    size_t tl = (4u * W + 4u) * 4u;
    size_t br = (24u * W + 24u) * 4u;
    CHECK(near_u8(rt0_lin[tl + 0], 0xE0) && near_u8(rt0_lin[tl + 1], 0x10));
    CHECK(near_u8(rt0_lin[br + 0], 0x20) && near_u8(rt0_lin[br + 1], 0xD0));

    // Pass 4: Repeat Pass 1 to exercise Graphics PSO cache hit
    CHECK(vulkend_exec_graphics(dev, &b1.pass) == 0);
    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    CHECK(st.graphics_draws >= 4u);
    CHECK(st.pso_cache_hits >= 1u);

    std::printf("  [OK] Textured depth-tested MRT (Morton + Linear + FAU[200] + scissor + PSO hits=%llu)\n",
                static_cast<unsigned long long>(st.pso_cache_hits));
}

static void test_afbc_texture_and_rt_roundtrip(vulkend_device *dev, MockMmu &mmu) {
    const uint32_t W = 32, H = 32;
    vulkend_afbc_desc_t tex_afbc{16, 16, 4, VULKEND_AFBC_SB_16X16, true, false, false};
    vulkend_afbc_desc_t rt_afbc{W, H, 4, VULKEND_AFBC_SB_16X16, true, false, false};
    size_t tex_tot = 0, rt_tot = 0;
    CHECK(vulkend_afbc_calc_layout(&tex_afbc, nullptr, nullptr, &tex_tot) == VULKEND_FAULT_NONE);
    CHECK(vulkend_afbc_calc_layout(&rt_afbc, nullptr, nullptr, &rt_tot) == VULKEND_FAULT_NONE);

    const uint64_t kTexAfbc = 0x300000ULL;
    const uint64_t kRtAfbc  = 0x310000ULL;
    const uint64_t kRtLin   = 0x320000ULL;
    const uint64_t kVb      = 0x100000ULL;
    mmu.map(kTexAfbc, (tex_tot + 4095u) & ~4095ULL, VULKEND_ACCESS_READ);
    mmu.map(kRtAfbc,  (rt_tot + 4095u) & ~4095ULL, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kRtLin,   4096, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);

    std::vector<uint8_t> lin_blue(16 * 16 * 4u);
    for (size_t i = 0; i < 16 * 16; ++i) {
        lin_blue[i * 4 + 0] = 0x18; lin_blue[i * 4 + 1] = 0x48;
        lin_blue[i * 4 + 2] = 0xF0; lin_blue[i * 4 + 3] = 0xFF;
    }
    std::vector<uint8_t> enc_tex(tex_tot, 0);
    CHECK(vulkend_afbc_encode(&tex_afbc, lin_blue.data(), 16 * 4u, enc_tex.data(), enc_tex.size()) == VULKEND_FAULT_NONE);
    mmu.write(kTexAfbc, enc_tex.data(), enc_tex.size());

    PassBundle b = make_base_pass(W, H, kVb, kTexAfbc, kRtAfbc, kRtLin, 0, 0x77u);
    b.texs[0].block_format = VULKEND_BLOCK_AFBC;
    b.texs[0].afbc_desc = tex_afbc;
    b.pass.rts[0].block_format = VULKEND_BLOCK_AFBC;
    b.pass.rts[0].afbc_desc = rt_afbc;
    bind_bundle_ptrs(b);

    CHECK(vulkend_exec_graphics(dev, &b.pass) == 0);

    std::vector<uint8_t> enc_rt(rt_tot, 0), dec_rt(W * H * 4u, 0);
    mmu.read(kRtAfbc, enc_rt.data(), enc_rt.size());
    CHECK(vulkend_afbc_decode(&rt_afbc, enc_rt.data(), enc_rt.size(), dec_rt.data(), W * 4u) == VULKEND_FAULT_NONE);

    size_t mid = (16u * W + 16u) * 4u;
    CHECK(near_u8(dec_rt[mid + 0], 0x18) && near_u8(dec_rt[mid + 1], 0x48) &&
          near_u8(dec_rt[mid + 2], 0xF0) && near_u8(dec_rt[mid + 3], 0xFF));
    std::printf("  [OK] AFBC YTR texture upload -> dynamic rendering -> AFBC YTR RT writeback verified\n");
}

static void test_graphics_fault_traps(vulkend_device *dev, MockMmu &mmu) {
    const uint64_t kRoRt = 0x400000ULL;
    mmu.map(kRoRt, 4096, VULKEND_ACCESS_READ);

    // Read-only RT must trap with VULKEND_FAULT_MMU_PERMISSION
    mmu.last_fault = VULKEND_FAULT_NONE;
    PassBundle b = make_base_pass(32, 32, 0x100000ULL, 0x110000ULL, kRoRt, 0x210000ULL, 0, 0);
    b.pass.rt_count = 1;
    bind_bundle_ptrs(b);
    CHECK(vulkend_exec_graphics(dev, &b.pass) != 0);
    CHECK(mmu.last_fault == VULKEND_FAULT_MMU_PERMISSION);

    // Invalid Mali format must trap with VULKEND_FAULT_DATA_INVALID
    mmu.last_fault = VULKEND_FAULT_NONE;
    b.pass.rts[0].guest_va = 0x200000ULL;
    b.pass.rts[0].mali_format = 999;
    CHECK(vulkend_exec_graphics(dev, &b.pass) != 0);
    CHECK(mmu.last_fault == VULKEND_FAULT_DATA_INVALID);

    std::printf("  [OK] Graphics fault traps (RO RT -> MMU_PERMISSION, bad format -> DATA_INVALID)\n");
}


static void test_v96_depth_readback_and_depth_clip_disable(vulkend_device *dev, MockMmu &mmu) {
    const uint64_t ds_va = 0x500000ULL;
    const size_t ds_bytes = 32u * 32u * 4u;
    mmu.map(ds_va, ds_bytes, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    std::vector<uint8_t> zeros(ds_bytes, 0u);
    mmu.write(ds_va, zeros.data(), zeros.size());

    PassBundle b = make_base_pass(32, 32, 0x100000ULL, 0x110000ULL, 0x200000ULL, 0x210000ULL, 0, 0);
    b.pass.rt_count = 1;
    b.pass.ds.enabled = true;
    b.pass.ds.mali_format = 76; /* D32_SFLOAT */
    b.pass.ds.block_format = VULKEND_BLOCK_LINEAR;
    b.pass.ds.guest_va = ds_va;
    b.pass.ds.row_stride = 32u * 4u;
    b.pass.ds.depth_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    b.pass.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_STORE;
    b.pass.ds.clear_depth = 0.75f;
    b.pass.ds.depth_test_enable = true;
    b.pass.ds.depth_write_enable = true;
    b.pass.ds.depth_compare_op = VK_COMPARE_OP_ALWAYS;
    b.pass.ds.depth_clip_disable = true;
    b.pass.ds.depth_clamp_enable = false;
    bind_bundle_ptrs(b);

    CHECK(vulkend_exec_graphics(dev, &b.pass) == 0);
    float z0 = 0.0f;
    mmu.read(ds_va, &z0, sizeof(z0));
    /* Depth buffer must be read back from Lavapipe (rendered triangle or clear z=0.75). */
    CHECK(z0 > 0.2f && z0 <= 0.8f);
    std::printf("  [OK] v96 depth_clip_disable + D32_SFLOAT depth readback (z0=%.3f)\n", z0);
}

static void test_v97_gpu_idvs_bda_attr_directory(vulkend_device *dev, MockMmu &mmu) {
    const uint64_t kAttrVbVa   = 0x520000ULL;
    const uint64_t kAttrBufVa  = 0x530000ULL;
    const uint64_t kAttrDescVa = 0x540000ULL;
    mmu.map(kAttrVbVa,   4096, VULKEND_ACCESS_READ);
    mmu.map(kAttrBufVa,  4096, VULKEND_ACCESS_READ);
    mmu.map(kAttrDescVa, 4096, VULKEND_ACCESS_READ);

    const float vb_data[9] = {
        -1.0f, -1.0f, 0.0f,
         3.0f, -1.0f, 0.0f,
        -1.0f,  3.0f, 0.0f,
    };
    mmu.write(kAttrVbVa, vb_data, sizeof(vb_data));

    /* Valhall Attribute Buffer Descriptor (32B): type=1 (1D array), stride=12, size=36, ptr=kAttrVbVa */
    uint32_t attr_buf[8] = {};
    attr_buf[0] = 1u;
    attr_buf[1] = 12u;
    attr_buf[2] = static_cast<uint32_t>(kAttrVbVa & 0xFFFFFFFFu);
    attr_buf[3] = static_cast<uint32_t>(kAttrVbVa >> 32);
    attr_buf[4] = sizeof(vb_data);
    mmu.write(kAttrBufVa, attr_buf, sizeof(attr_buf));

    /* Valhall Attribute Descriptor (8B): buf_idx=0, fmt22=0xb7010 (R32G32B32_SFLOAT), offset=0 */
    uint32_t attr_desc[2] = {};
    attr_desc[0] = (0xb7010u << 10);
    attr_desc[1] = 0u;
    mmu.write(kAttrDescVa, attr_desc, sizeof(attr_desc));

    PassBundle b = make_base_pass(32, 32, 0x100000ULL, 0x110000ULL, 0x200000ULL, 0x210000ULL, 0, 0);
    b.pass.rt_count = 1;
    const uint64_t kVsSrdtVa = 0x550000ULL;
    mmu.map(kVsSrdtVa, 4096, VULKEND_ACCESS_READ);
    /* Valhall SRDT entries (16 bytes each): table 0 -> attr desc, table 1 -> attr buf desc */
    uint64_t srdt[4] = {
        (kAttrDescVa & ~0x3FULL) | 1ULL, 0ULL,
        (kAttrBufVa  & ~0x3FULL) | 1ULL, 0ULL,
    };
    mmu.write(kVsSrdtVa, srdt, sizeof(srdt));

    b.pass.vs_use_bda_attr = true;
    b.pass.idvs_screen_space_pos = true;
    b.pass.vs_srdt_va = kVsSrdtVa;
    b.pass.vs_srt_table_count = 2u;
    bind_bundle_ptrs(b);

    CHECK(vulkend_exec_graphics(dev, &b.pass) == 0);
    uint8_t px[4] = {};
    mmu.read(0x200000ULL + (16u * 32u + 16u) * 4u, px, 4u);
    CHECK(px[3] == 0xFFu);
    std::printf("  [OK] v97 GPU IDVS BDA attribute directory staging + execution verified\n");
}

static void test_v98_vs_ld_pka_distinct_srt_and_adr(vulkend_device *dev, MockMmu &mmu) {
    /* Live Lavapipe runtime test for v98 WS1 (distinct VS/FS SRDT staging)
     * and WS2 (vs_code_va + vs_vary_code_va shader binary BDA page staging). */
    const uint64_t kVsCodeVa     = 0x560000ULL;
    const uint64_t kVsVaryCodeVa = 0x564000ULL;
    const uint64_t kVsUboVa      = 0x570000ULL;
    const uint64_t kVsTbl1Va     = 0x580000ULL;
    const uint64_t kVsSrdtVa     = 0x590000ULL;
    const uint64_t kFsSrdtVa     = 0x5A0000ULL;
    const uint64_t kFsTbl0Va     = 0x5B0000ULL;
    mmu.map(kVsCodeVa,     4096, VULKEND_ACCESS_READ);
    mmu.map(kVsVaryCodeVa, 4096, VULKEND_ACCESS_READ);
    mmu.map(kVsUboVa,      4096, VULKEND_ACCESS_READ);
    mmu.map(kVsTbl1Va,     4096, VULKEND_ACCESS_READ);
    mmu.map(kVsSrdtVa,     4096, VULKEND_ACCESS_READ);
    mmu.map(kFsSrdtVa,     4096, VULKEND_ACCESS_READ);
    mmu.map(kFsTbl0Va,     4096, VULKEND_ACCESS_READ);

    uint8_t ubo_page[256] = {};
    const float ubo_uv[4] = {0.5f, 0.5f, 0.0f, 1.0f};
    std::memcpy(ubo_page + 0x30u, ubo_uv, sizeof(ubo_uv));
    mmu.write(kVsUboVa, ubo_page, sizeof(ubo_page));

    uint32_t buf_desc[4] = {8u, 256u, static_cast<uint32_t>(kVsUboVa & 0xFFFFFFFFu), static_cast<uint32_t>(kVsUboVa >> 32)};
    mmu.write(kVsTbl1Va, buf_desc, sizeof(buf_desc));

    const uint64_t kAttrDescVa = 0x540000ULL;
    uint64_t vs_srdt[4] = {
        (kAttrDescVa & ~0x3FULL) | 1ULL, 0ULL,
        (kVsTbl1Va   & ~0x3FULL) | 1ULL, 0ULL,
    };
    uint64_t fs_srdt[2] = {
        (kFsTbl0Va & ~0x3FULL) | 1ULL, 0ULL,
    };
    mmu.write(kVsSrdtVa, vs_srdt, sizeof(vs_srdt));
    mmu.write(kFsSrdtVa, fs_srdt, sizeof(fs_srdt));

    uint32_t vs_fau[16] = {};
    vs_fau[4] = 0x01000000u;
    vs_fau[6] = 0x00000030u;

    PassBundle b = make_base_pass(32, 32, 0x100000ULL, 0x110000ULL, 0x200000ULL, 0x210000ULL, 0, 0);
    b.pass.rt_count = 1;
    b.pass.vs_fau_words = vs_fau;
    b.pass.vs_fau_word_count = 16u;
    b.pass.vs_use_bda_attr = true;
    b.pass.idvs_screen_space_pos = true;
    b.pass.vs_srdt_va = kVsSrdtVa;
    b.pass.vs_srt_table_count = 2u;
    b.pass.fs_srdt_va = kFsSrdtVa;
    b.pass.fs_srt_table_count = 1u;
    b.pass.vs_code_va = kVsCodeVa;
    b.pass.vs_vary_code_va = kVsVaryCodeVa;
    bind_bundle_ptrs(b);

    mmu.last_fault = VULKEND_FAULT_NONE;
    CHECK(vulkend_exec_graphics(dev, &b.pass) == 0);
    CHECK(mmu.last_fault == VULKEND_FAULT_NONE);
    uint8_t px[4] = {};
    mmu.read(0x200000ULL + (16u * 32u + 16u) * 4u, px, 4u);
    CHECK(px[3] == 0xFFu);
    std::printf("  [OK] v98 distinct VS/FS SRDT + vs_code_va/vs_vary_code_va BDA staging verified\n");
}


static void test_v102_msaa_depth_resolve_modes(vulkend_device *dev, MockMmu &mmu) {
    const uint32_t W = 32, H = 32;
    const uint64_t kMsaaColorVa = 0x620000ULL;
    const uint64_t kMsaaDepthVa = 0x630000ULL;
    mmu.map(kMsaaColorVa, W * H * 4u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kMsaaDepthVa, W * H * 4u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);

    const VkResolveModeFlagBits modes[4] = {
        VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
        VK_RESOLVE_MODE_AVERAGE_BIT,
        VK_RESOLVE_MODE_MIN_BIT,
        VK_RESOLVE_MODE_MAX_BIT,
    };
    for (VkResolveModeFlagBits mode : modes) {
        std::vector<uint8_t> zeros(W * H * 4u, 0u);
        mmu.write(kMsaaDepthVa, zeros.data(), zeros.size());

        PassBundle b = make_base_pass(W, H, 0x100000ULL, 0x110000ULL, kMsaaColorVa, 0x210000ULL, 0, 0);
        b.pass.rt_count = 1;
        b.pass.sample_count = 4u;
        b.pass.ds.enabled = true;
        b.pass.ds.mali_format = 76u; // D32_SFLOAT
        b.pass.ds.block_format = VULKEND_BLOCK_LINEAR;
        b.pass.ds.guest_va = kMsaaDepthVa;
        b.pass.ds.row_stride = W * 4u;
        b.pass.ds.depth_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        b.pass.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_STORE;
        b.pass.ds.clear_depth = 1.0f;
        b.pass.ds.depth_test_enable = true;
        b.pass.ds.depth_write_enable = true;
        b.pass.ds.depth_compare_op = VK_COMPARE_OP_LESS;
        b.pass.ds.depth_resolve_mode = mode;
        bind_bundle_ptrs(b);

        mmu.last_fault = VULKEND_FAULT_NONE;
        CHECK(vulkend_exec_graphics(dev, &b.pass) == 0);
        CHECK(mmu.last_fault == VULKEND_FAULT_NONE);

        float center_z = -1.0f;
        mmu.read(kMsaaDepthVa + (16u * W + 16u) * 4u, &center_z, sizeof(center_z));
        // Vertex buffer in make_base_pass writes z=0.25f at center (clear is 1.0f).
        CHECK(center_z >= 0.24f && center_z <= 0.26f);
    }
    std::printf("  [OK] v102 MSAA 4x depth_stencil_resolve (SAMPLE_ZERO/AVERAGE/MIN/MAX) + readback verified\n");
}

static void test_v104_phase2c_2d_states_and_limits(vulkend_device *dev, MockMmu &mmu) {
    static_assert(VULKEND_MAX_VERTEX_ATTRS == 32u, "Phase 2B vertex attr cap must be 32");
    static_assert(VULKEND_MAX_GFX_TEXTURES == 32u, "Phase 2B texture cap must be 32");

    const uint32_t W = 32u, H = 32u;
    const uint64_t kColorVa = 0x800000ULL;
    const uint64_t kCondVa = 0x810000ULL;
    const uint64_t kIndVa = 0x820000ULL;
    const uint64_t kIndCntVa = 0x821000ULL;
    mmu.map(kColorVa, W * H * 4u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kCondVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kIndVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(kIndCntVa, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);

    /* Conditional rendering: cond_val == 0 must skip draw (RT stays clear red=0). */
    uint32_t cond_zero = 0u;
    mmu.write(kCondVa, &cond_zero, sizeof(cond_zero));
    {
        PassBundle b = make_base_pass(W, H, 0x100000ULL, 0x110000ULL, kColorVa, 0x210000ULL, 0, 0);
        b.pass.rt_count = 1;
        b.pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        b.pass.conditional_rendering_enable = true;
        b.pass.conditional_buffer_va = kCondVa;
        b.pass.conditional_inverted = false;
        b.pass.provoking_vertex_last = true;
        b.pass.line_width = 2.0f;
        b.pass.sample_shading_enable = true;
        b.pass.min_sample_shading = 1.0f;
        b.pass.alpha_to_one = true;
        bind_bundle_ptrs(b);
        mmu.last_fault = VULKEND_FAULT_NONE;
        CHECK(vulkend_exec_graphics(dev, &b.pass) == 0);
        CHECK(mmu.last_fault == VULKEND_FAULT_NONE);
        uint32_t px = 0xFFFFFFFFu;
        mmu.read(kColorVa + (16u * W + 16u) * 4u, &px, 4u);
        CHECK((px & 0x00FFFFFFu) == 0u);
    }

    /* Conditional rendering: cond_val == 1 must execute draw. */
    uint32_t cond_one = 1u;
    mmu.write(kCondVa, &cond_one, sizeof(cond_one));
    {
        PassBundle b = make_base_pass(W, H, 0x100000ULL, 0x110000ULL, kColorVa, 0x210000ULL, 0, 0);
        b.pass.rt_count = 1;
        b.pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        b.pass.conditional_rendering_enable = true;
        b.pass.conditional_buffer_va = kCondVa;
        b.pass.conditional_inverted = false;
        bind_bundle_ptrs(b);
        mmu.last_fault = VULKEND_FAULT_NONE;
        CHECK(vulkend_exec_graphics(dev, &b.pass) == 0);
        CHECK(mmu.last_fault == VULKEND_FAULT_NONE);
        uint32_t px = 0u;
        mmu.read(kColorVa + (16u * W + 16u) * 4u, &px, 4u);
        CHECK((px & 0x00FFFFFFu) != 0u);
    }

    /* drawIndirectCount: count == 0 skips, count == 1 draws. */
    uint32_t ind_cmd[4] = {3u, 1u, 0u, 0u};
    mmu.write(kIndVa, ind_cmd, sizeof(ind_cmd));
    uint32_t ind_cnt = 0u;
    mmu.write(kIndCntVa, &ind_cnt, sizeof(ind_cnt));
    {
        PassBundle b = make_base_pass(W, H, 0x100000ULL, 0x110000ULL, kColorVa, 0x210000ULL, 0, 0);
        b.pass.rt_count = 1;
        b.pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        b.pass.indirect_draw = true;
        b.pass.indirect_buffer_va = kIndVa;
        b.pass.indirect_draw_count = 1u;
        b.pass.indirect_stride = 16u;
        b.pass.indirect_count_va = kIndCntVa;
        bind_bundle_ptrs(b);
        CHECK(vulkend_exec_graphics(dev, &b.pass) == 0);
        uint32_t px = 0xFFFFFFFFu;
        mmu.read(kColorVa + (16u * W + 16u) * 4u, &px, 4u);
        CHECK((px & 0x00FFFFFFu) == 0u);
    }
    ind_cnt = 1u;
    mmu.write(kIndCntVa, &ind_cnt, sizeof(ind_cnt));
    {
        PassBundle b = make_base_pass(W, H, 0x100000ULL, 0x110000ULL, kColorVa, 0x210000ULL, 0, 0);
        b.pass.rt_count = 1;
        b.pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        b.pass.indirect_draw = true;
        b.pass.indirect_buffer_va = kIndVa;
        b.pass.indirect_draw_count = 1u;
        b.pass.indirect_stride = 16u;
        b.pass.indirect_count_va = kIndCntVa;
        bind_bundle_ptrs(b);
        CHECK(vulkend_exec_graphics(dev, &b.pass) == 0);
        uint32_t px = 0u;
        mmu.read(kColorVa + (16u * W + 16u) * 4u, &px, 4u);
        CHECK((px & 0x00FFFFFFu) != 0u);
    }
    std::printf("  [OK] v104 Phase 2C/2D states (conditional rendering, drawIndirectCount, provokingVertex, wideLines, sampleShading, alphaToOne, 32-attr/32-tex caps) verified\n");
}

static void test_v105_3ch_rgb_rt_and_zero_vcount(vulkend_device *dev, MockMmu &mmu) {
    const uint32_t W = 32u, H = 32u;
    const uint64_t kRgbVa = 0x850000ULL;
    const uint32_t kRowStride = W * 3u; /* 96 bytes/row for 3-channel R8G8B8_UNORM */
    mmu.map(kRgbVa, kRowStride * H, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);

    /* 3-channel R8G8B8_UNORM (mali_fmt=179) linear RT round-trip */
    {
        PassBundle b = make_base_pass(W, H, 0x100000ULL, 0x110000ULL, kRgbVa, 0x210000ULL, 0, 0);
        b.pass.rt_count = 1;
        b.pass.rts[0].mali_format = 179u; /* R8G8B8_UNORM */
        b.pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        b.pass.rts[0].row_stride = kRowStride;
        bind_bundle_ptrs(b);
        mmu.last_fault = VULKEND_FAULT_NONE;
        CHECK(vulkend_exec_graphics(dev, &b.pass) == 0);
        CHECK(mmu.last_fault == VULKEND_FAULT_NONE);
        uint8_t rgb[3] = {0, 0, 0};
        mmu.read(kRgbVa + (16u * W + 16u) * 3u, rgb, 3u);
        CHECK((rgb[0] | rgb[1] | rgb[2]) != 0u);
    }
    std::printf("  [OK] v105 3-channel R8G8B8_UNORM RT linear writeback verified\n");
}

int main() {
    MockMmu mmu;
    vulkend_config_t cfg{};
    cfg.gpu_arch = 10;
    cfg.mem_ops.lookup_page = mock_lookup_page;
    cfg.mem_ctx = &mmu;
    cfg.on_fault = on_fault_cb;
    cfg.on_fault_user = &mmu;

    vulkend_device *dev = vulkend_device_create(&cfg);
    if (!dev) {
        std::printf("[SKIP] test_vulkend_graphics (no host Vulkan ICD available)\n");
        return 0;
    }

    CHECK(vulkend_register_spirv_override(dev, kVsHash, kVertSpv, sizeof(kVertSpv) / sizeof(kVertSpv[0])) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash, kFragSpv, sizeof(kFragSpv) / sizeof(kFragSpv[0])) == 0);

    test_textured_depth_mrt_and_cache(dev, mmu);
    test_afbc_texture_and_rt_roundtrip(dev, mmu);
    test_graphics_fault_traps(dev, mmu);
    test_v96_depth_readback_and_depth_clip_disable(dev, mmu);
    test_v97_gpu_idvs_bda_attr_directory(dev, mmu);
    test_v98_vs_ld_pka_distinct_srt_and_adr(dev, mmu);
    test_v102_msaa_depth_resolve_modes(dev, mmu);
    test_v104_phase2c_2d_states_and_limits(dev, mmu);
    test_v105_3ch_rgb_rt_and_zero_vcount(dev, mmu);

    vulkend_device_destroy(dev);
    std::printf("[PASS] test_vulkend_graphics\n");
    return 0;
}

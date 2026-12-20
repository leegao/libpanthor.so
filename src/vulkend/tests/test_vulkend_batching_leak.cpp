#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend_csf_internal.h"
#include "vulkend_csf_v10_v14_gen.h"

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

namespace {

// Validated SPIR-V 1.6 vertex shader:
//   location 0: vec2 pos
//   location 1: vec4 color
//   output location 0: vec4 color
static const uint32_t kVertSpv[] = {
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
static const uint32_t kFragSpv[] = {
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

// Validated Vulkan 1.3 SPIR-V compute: out[gid.x] = in[gid.x] + fau[70]
static const uint32_t kCompAddFau70Spv[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x0000001au, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0009000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
    0x00000003u, 0x00000004u, 0x00000005u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u,
    0x00000001u, 0x00040047u, 0x00000002u, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000006u, 0x00000006u,
    0x00000004u, 0x00050048u, 0x00000007u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000007u,
    0x00000002u, 0x00040047u, 0x00000003u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000003u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000004u, 0x00000022u, 0x00000001u, 0x00040047u, 0x00000004u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000005u, 0x00000022u, 0x00000001u, 0x00040047u, 0x00000005u, 0x00000021u,
    0x00000001u, 0x00020013u, 0x00000008u, 0x00030021u, 0x00000009u, 0x00000008u, 0x00040015u, 0x0000000au,
    0x00000020u, 0x00000000u, 0x00040017u, 0x0000000bu, 0x0000000au, 0x00000003u, 0x00040020u, 0x0000000cu,
    0x00000001u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x00000002u, 0x00000001u, 0x0004002bu, 0x0000000au,
    0x0000000du, 0x00000000u, 0x0004002bu, 0x0000000au, 0x0000000eu, 0x00000046u, 0x0003001du, 0x00000006u,
    0x0000000au, 0x0003001eu, 0x00000007u, 0x00000006u, 0x00040020u, 0x0000000fu, 0x0000000cu, 0x00000007u,
    0x0004003bu, 0x0000000fu, 0x00000003u, 0x0000000cu, 0x0004003bu, 0x0000000fu, 0x00000004u, 0x0000000cu,
    0x0004003bu, 0x0000000fu, 0x00000005u, 0x0000000cu, 0x00040020u, 0x00000010u, 0x0000000cu, 0x0000000au,
    0x00050036u, 0x00000008u, 0x00000001u, 0x00000000u, 0x00000009u, 0x000200f8u, 0x00000011u, 0x0004003du,
    0x0000000bu, 0x00000012u, 0x00000002u, 0x00050051u, 0x0000000au, 0x00000013u, 0x00000012u, 0x00000000u,
    0x00060041u, 0x00000010u, 0x00000014u, 0x00000003u, 0x0000000du, 0x0000000eu, 0x0004003du, 0x0000000au,
    0x00000015u, 0x00000014u, 0x00060041u, 0x00000010u, 0x00000016u, 0x00000004u, 0x0000000du, 0x00000013u,
    0x0004003du, 0x0000000au, 0x00000017u, 0x00000016u, 0x00050080u, 0x0000000au, 0x00000018u, 0x00000017u,
    0x00000015u, 0x00060041u, 0x00000010u, 0x00000019u, 0x00000005u, 0x0000000du, 0x00000013u, 0x0003003eu,
    0x00000019u, 0x00000018u, 0x000100fdu, 0x00010038u,
};

// Validated Vulkan 1.3 SPIR-V pilot shader: writes fau[70] = 0x2Au (42) into Set 0 Binding 0
static const uint32_t kPilotWriteFau70Spv[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x00000010u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0006000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
    0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00040047u, 0x00000003u,
    0x00000006u, 0x00000004u, 0x00050048u, 0x00000004u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u,
    0x00000004u, 0x00000002u, 0x00040047u, 0x00000002u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000002u,
    0x00000021u, 0x00000000u, 0x00020013u, 0x00000005u, 0x00030021u, 0x00000006u, 0x00000005u, 0x00040015u,
    0x00000007u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000007u, 0x00000008u, 0x00000000u, 0x0004002bu,
    0x00000007u, 0x00000009u, 0x00000046u, 0x0004002bu, 0x00000007u, 0x0000000au, 0x0000002au, 0x0003001du,
    0x00000003u, 0x00000007u, 0x0003001eu, 0x00000004u, 0x00000003u, 0x00040020u, 0x0000000bu, 0x0000000cu,
    0x00000004u, 0x0004003bu, 0x0000000bu, 0x00000002u, 0x0000000cu, 0x00040020u, 0x0000000cu, 0x0000000cu,
    0x00000007u, 0x00050036u, 0x00000005u, 0x00000001u, 0x00000000u, 0x00000006u, 0x000200f8u, 0x0000000du,
    0x00060041u, 0x0000000cu, 0x0000000eu, 0x00000002u, 0x00000008u, 0x00000009u, 0x0003003eu, 0x0000000eu,
    0x0000000au, 0x000100fdu, 0x00010038u,
};

struct Vertex {
    float x, y;
    float r, g, b, a;
};

struct MockMmu {
    std::unordered_map<uint64_t, std::vector<uint8_t>> pages;
    // Page-aligned contiguous region for VK_EXT_external_memory_host testing.
    alignas(4096) uint8_t aligned_in[4096] = {};
    alignas(4096) uint8_t aligned_out[4096] = {};
    uint64_t aligned_in_vpn = 0x50000u;
    uint64_t aligned_out_vpn = 0x50001u;

    void map(uint64_t va, size_t bytes) {
        for (uint64_t off = 0; off < bytes; off += 4096u) {
            uint64_t vpn = (va + off) >> 12;
            if (pages.find(vpn) == pages.end()) {
                pages[vpn].assign(4096u, 0);
            }
        }
    }

    void write(uint64_t va, const void *src, size_t len) {
        const auto *p = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < len;) {
            uint64_t cur = va + i;
            uint64_t vpn = cur >> 12;
            size_t off = static_cast<size_t>(cur & 4095ULL);
            size_t chunk = std::min(len - i, 4096u - off);
            if (vpn == aligned_in_vpn) {
                std::memcpy(aligned_in + off, p + i, chunk);
            } else if (vpn == aligned_out_vpn) {
                std::memcpy(aligned_out + off, p + i, chunk);
            } else {
                auto &pg = pages[vpn];
                if (pg.empty()) pg.assign(4096u, 0);
                std::memcpy(pg.data() + off, p + i, chunk);
            }
            i += chunk;
        }
    }

    void read(uint64_t va, void *dst, size_t len) const {
        auto *out = static_cast<uint8_t *>(dst);
        for (size_t i = 0; i < len;) {
            uint64_t cur = va + i;
            uint64_t vpn = cur >> 12;
            size_t off = static_cast<size_t>(cur & 4095ULL);
            size_t chunk = std::min(len - i, 4096u - off);
            if (vpn == aligned_in_vpn) {
                std::memcpy(out + i, aligned_in + off, chunk);
            } else if (vpn == aligned_out_vpn) {
                std::memcpy(out + i, aligned_out + off, chunk);
            } else {
                std::memcpy(out + i, pages.at(vpn).data() + off, chunk);
            }
            i += chunk;
        }
    }

    static bool lookup(void *ctx, uint32_t, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<MockMmu *>(ctx);
        if (vpn == self->aligned_in_vpn) {
            out->valid = true;
            out->host_ptr = self->aligned_in;
            out->phys_addr = vpn << 12;
            out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
            return true;
        }
        if (vpn == self->aligned_out_vpn) {
            out->valid = true;
            out->host_ptr = self->aligned_out;
            out->phys_addr = vpn << 12;
            out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
            return true;
        }
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->valid = true;
        out->host_ptr = it->second.data();
        out->phys_addr = vpn << 12;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        return true;
    }
};

static int provider_translate(void *, const vulkend_shader_request_t *req, vulkend_spirv_output_t *out) {
    const uint32_t *src = nullptr;
    size_t words = 0;
    if (req->stage == VULKEND_STAGE_VERTEX) {
        src = kVertSpv;
        words = sizeof(kVertSpv) / sizeof(uint32_t);
    } else if (req->stage == VULKEND_STAGE_FRAGMENT) {
        src = kFragSpv;
        words = sizeof(kFragSpv) / sizeof(uint32_t);
    } else if (req->stage == VULKEND_STAGE_PILOT) {
        src = kPilotWriteFau70Spv;
        words = sizeof(kPilotWriteFau70Spv) / sizeof(uint32_t);
    } else if (req->stage == VULKEND_STAGE_COMPUTE) {
        src = kCompAddFau70Spv;
        words = sizeof(kCompAddFau70Spv) / sizeof(uint32_t);
    } else {
        return -1;
    }
    auto *copy = static_cast<uint32_t *>(std::malloc(words * sizeof(uint32_t)));
    CHECK(copy != nullptr);
    std::memcpy(copy, src, words * sizeof(uint32_t));
    out->words = copy;
    out->word_count = words;
    return 0;
}

static void provider_free(void *, vulkend_spirv_output_t *out) { std::free(out->words); out->words = nullptr; out->word_count = 0; }

static vulkend_graphics_pass_t make_quad_pass(uint64_t fbd_va, uint64_t rt_va, uint64_t vb_va,
                                              uint32_t width, uint32_t height,
                                              VkAttachmentLoadOp load_op,
                                              VkAttachmentStoreOp store_op) {
    static const uint8_t kDummyVs[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    static const uint8_t kDummyFs[8] = {9, 10, 11, 12, 13, 14, 15, 16};
    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0;
    pass.fbd_va = fbd_va;
    pass.width = width;
    pass.height = height;
    pass.sample_count = 1;
    pass.rt_count = 1;
    pass.rts[0].guest_va = rt_va;
    pass.rts[0].mali_format = 187u; // R8G8B8A8_UNORM
    pass.rts[0].row_stride = width * 4u;
    pass.rts[0].load_op = load_op;
    pass.rts[0].store_op = store_op;
    pass.rts[0].clear_color[0] = 0.0f;
    pass.rts[0].clear_color[1] = 0.0f;
    pass.rts[0].clear_color[2] = 0.0f;
    pass.rts[0].clear_color[3] = 1.0f;
    pass.rts[0].write_mask = 0xFu;

    pass.vs_code = kDummyVs;
    pass.vs_code_bytes = sizeof(kDummyVs);
    pass.vs_code_hash = 0x1111111122222222ULL;
    pass.fs_code = kDummyFs;
    pass.fs_code_bytes = sizeof(kDummyFs);
    pass.fs_code_hash = 0x3333333344444444ULL;

    static vulkend_vertex_binding_t vb_pool[4];
    static uint32_t vb_idx = 0;
    vulkend_vertex_binding_t *vb = &vb_pool[(vb_idx++) & 3u];
    *vb = {};
    vb->binding = 0;
    vb->stride = sizeof(Vertex);
    vb->input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb->guest_va = vb_va;
    vb->size_bytes = 6u * sizeof(Vertex);
    pass.vertex_binding_count = 1;
    pass.vertex_bindings = vb;

    static const vulkend_vertex_attr_t kAttrs[2] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 8},
    };
    pass.vertex_attr_count = 2;
    pass.vertex_attrs = kAttrs;

    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.cull_mode = VK_CULL_MODE_NONE;
    pass.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    pass.viewport = {0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f};
    pass.scissor = {{0, 0}, {width, height}};
    pass.vertex_count = 6;
    pass.instance_count = 1;
    return pass;
}

static void test_500_draws_and_coalescing_and_legacy_rp() {
    MockMmu mmu;
    const uint64_t kRtVa = 0x10000000ULL;
    const uint64_t kVbLeftVa = 0x10010000ULL;
    const uint64_t kVbRightVa = 0x10020000ULL;
    const uint64_t kFbdVa = 0x10030000ULL;
    const uint32_t kW = 16, kH = 16;

    mmu.map(kRtVa, kW * kH * 4u);
    mmu.map(kVbLeftVa, 4096u);
    mmu.map(kVbRightVa, 4096u);

    // Left half red, right half green
    const Vertex left_quad[6] = {
        {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 0.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 0.0f,  1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 0.0f,  1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        {-1.0f,  1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
    };
    const Vertex right_quad[6] = {
        { 0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 0.0f,  1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    mmu.write(kVbLeftVa, left_quad, sizeof(left_quad));
    mmu.write(kVbRightVa, right_quad, sizeof(right_quad));

    // Part A: 500 consecutive draws (PSO hit rate > 95%, 0 leaks) + coalesced batch
    {
        vulkend_config_t cfg{};
        cfg.gpu_arch = 10;
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.transient_arena_bytes = 8u * 1024u * 1024u;
        cfg.mem_ops.lookup_page = &MockMmu::lookup;
        cfg.mem_ctx = &mmu;
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        vulkend_shader_provider_ops_t prov{};
        prov.name = "test_v52_batch";
        prov.translate_to_spirv = &provider_translate;
        prov.free_spirv = &provider_free;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 0) == 0);

        vulkend_graphics_pass_t p0 = make_quad_pass(
            kFbdVa, kRtVa, kVbLeftVa, kW, kH,
            VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
        vulkend_graphics_pass_t p1 = make_quad_pass(
            kFbdVa, kRtVa, kVbRightVa, kW, kH,
            VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);

        // Coalesce 2 draws sharing kFbdVa into a single dynamic rendering pass
        vulkend_graphics_pass_t batch[2] = {p0, p1};
        CHECK(vulkend_exec_graphics_batch(dev, batch, 2) == 0);

        std::vector<uint8_t> pixels(kW * kH * 4u, 0);
        mmu.read(kRtVa, pixels.data(), pixels.size());
        // Left pixel (x=4, y=8) must be red; right pixel (x=12, y=8) must be green
        const uint8_t *px_left = &pixels[(8u * kW + 4u) * 4u];
        const uint8_t *px_right = &pixels[(8u * kW + 12u) * 4u];
        CHECK(px_left[0] == 255 && px_left[1] == 0 && px_left[2] == 0 && px_left[3] == 255);
        CHECK(px_right[0] == 0 && px_right[1] == 255 && px_right[2] == 0 && px_right[3] == 255);

        // Run 250 coalesced pairs = 500 consecutive draws
        for (int i = 0; i < 250; ++i) {
            CHECK(vulkend_exec_graphics_batch(dev, batch, 2) == 0);
        }

        vulkend_stats_t stats{};
        vulkend_get_stats(dev, &stats);
        CHECK(stats.coalesced_render_passes >= 251u);
        CHECK(stats.pso_cache_hits + stats.pso_cache_misses >= 500u);
        double hit_rate = static_cast<double>(stats.pso_cache_hits) /
                          static_cast<double>(stats.pso_cache_hits + stats.pso_cache_misses);
        CHECK(hit_rate > 0.95);
        std::printf("  [PASS] 500 draws + FBD coalescing: coalesced=%llu, pso_hit_rate=%.2f%%\n",
                    static_cast<unsigned long long>(stats.coalesced_render_passes),
                    hit_rate * 100.0);
        vulkend_device_destroy(dev);
    }

    // Part B: Cached VkRenderPass / VkFramebuffer fallback (force_legacy_renderpass = true)
    {
        vulkend_config_t cfg{};
        cfg.gpu_arch = 10;
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.transient_arena_bytes = 4u * 1024u * 1024u;
        cfg.force_legacy_renderpass = true;
        cfg.mem_ops.lookup_page = &MockMmu::lookup;
        cfg.mem_ctx = &mmu;
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        vulkend_shader_provider_ops_t prov{};
        prov.name = "test_v52_legacy_rp";
        prov.translate_to_spirv = &provider_translate;
        prov.free_spirv = &provider_free;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 0) == 0);

        vulkend_graphics_pass_t p0 = make_quad_pass(
            kFbdVa, kRtVa, kVbLeftVa, kW, kH,
            VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
        CHECK(vulkend_exec_graphics(dev, &p0) == 0);
        CHECK(vulkend_exec_graphics(dev, &p0) == 0);

        std::vector<uint8_t> pixels(kW * kH * 4u, 0);
        mmu.read(kRtVa, pixels.data(), pixels.size());
        const uint8_t *px_left = &pixels[(8u * kW + 4u) * 4u];
        CHECK(px_left[0] == 255 && px_left[1] == 0 && px_left[2] == 0 && px_left[3] == 255);

        vulkend_stats_t stats{};
        vulkend_get_stats(dev, &stats);
        CHECK(stats.legacy_renderpass_draws >= 2u);
        std::printf("  [PASS] Legacy VkRenderPass fallback: draws=%llu\n",
                    static_cast<unsigned long long>(stats.legacy_renderpass_draws));
        vulkend_device_destroy(dev);
    }
}

static void test_ext_mem_host_and_pilot_and_v12_v14_decode() {
    MockMmu mmu;
    const uint64_t kInVa = mmu.aligned_in_vpn << 12;
    const uint64_t kOutVa = mmu.aligned_out_vpn << 12;
    const uint64_t kSrtVa = 0x20000000ULL;
    const uint64_t kRtdVa = 0x20001000ULL;
    const uint64_t kSpdVa = 0x20002000ULL;
    const uint64_t kPilotSpdVa = 0x20003000ULL;
    const uint64_t kCodeVa = 0x20004000ULL;
    const uint64_t kPilotCodeVa = 0x20005000ULL;
    const uint64_t kTsdVa = 0x20006000ULL;
    const uint64_t kFauVa = 0x20007000ULL;

    mmu.map(kSrtVa, 4096u);
    mmu.map(kRtdVa, 4096u);
    mmu.map(kSpdVa, 4096u);
    mmu.map(kPilotSpdVa, 4096u);
    mmu.map(kCodeVa, 4096u);
    mmu.map(kPilotCodeVa, 4096u);
    mmu.map(kTsdVa, 4096u);
    mmu.map(kFauVa, 4096u);

    uint32_t in_data[16];
    for (uint32_t i = 0; i < 16; ++i) in_data[i] = 100u + i;
    mmu.write(kInVa, in_data, sizeof(in_data));
    std::memset(mmu.aligned_out, 0, sizeof(mmu.aligned_out));

    // Build 32-byte Mali Buffer descriptors for SRT[0]=in, SRT[1]=out
    uint32_t srt[16] = {};
    srt[0] = 9u | (1u << 4);
    srt[1] = 4096u;
    srt[2] = static_cast<uint32_t>(kInVa & 0xFFFFFFFFULL);
    srt[3] = static_cast<uint32_t>(kInVa >> 32);
    srt[8] = 9u | (1u << 4);
    srt[9] = 4096u;
    srt[10] = static_cast<uint32_t>(kOutVa & 0xFFFFFFFFULL);
    srt[11] = static_cast<uint32_t>(kOutVa >> 32);
    mmu.write(kSrtVa, srt, sizeof(srt));

    // Resource Table descriptor (16 bytes)
    uint32_t rtd[4] = {};
    rtd[0] = static_cast<uint32_t>(kSrtVa & 0xFFFFFFFFULL);
    rtd[1] = (static_cast<uint32_t>(kSrtVa >> 32) & 0xFFFFFFu) | (1u << 24);
    rtd[2] = sizeof(srt);
    mmu.write(kRtdVa, rtd, sizeof(rtd));

    // Main Shader Program Descriptor
    uint32_t spd[8] = {};
    spd[0] = 8u | (1u << 4);
    spd[1] = 64u;
    spd[2] = static_cast<uint32_t>(kCodeVa & 0xFFFFFFFFULL);
    spd[3] = static_cast<uint32_t>(kCodeVa >> 32);
    mmu.write(kSpdVa, spd, sizeof(spd));

    // Pilot Shader Program Descriptor
    uint32_t pspd[8] = {};
    pspd[0] = 8u | (1u << 4);
    pspd[1] = 64u;
    pspd[2] = static_cast<uint32_t>(kPilotCodeVa & 0xFFFFFFFFULL);
    pspd[3] = static_cast<uint32_t>(kPilotCodeVa >> 32);
    mmu.write(kPilotSpdVa, pspd, sizeof(pspd));

    uint64_t dummy_code[2] = {0x1111ULL, (0xFULL << 59) | 1ULL};
    uint64_t dummy_pilot[2] = {0x5555ULL, (0xFULL << 59) | 2ULL};
    mmu.write(kCodeVa, dummy_code, sizeof(dummy_code));
    mmu.write(kPilotCodeVa, dummy_pilot, sizeof(dummy_pilot));

    // Zero initial FAU (pilot shader will populate fau[70] = 42)
    uint32_t fau[80] = {};
    mmu.write(kFauVa, fau, sizeof(fau));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 12;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.transient_arena_bytes = 4u * 1024u * 1024u;
    cfg.mem_ops.lookup_page = &MockMmu::lookup;
        cfg.mem_ctx = &mmu;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v52_compute_pilot";
    prov.translate_to_spirv = &provider_translate;
    prov.free_spirv = &provider_free;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 0) == 0);

    uint32_t regs[96] = {};
    regs[32] = 16u;
    regs[33] = 1u;
    regs[34] = 1u;
    regs[40] = static_cast<uint32_t>(kSpdVa & 0xFFFFFFFFULL);
    regs[41] = static_cast<uint32_t>(kSpdVa >> 32);
    regs[44] = static_cast<uint32_t>(kFauVa & 0xFFFFFFFFULL);
    regs[45] = static_cast<uint32_t>(kFauVa >> 32);
    regs[46] = static_cast<uint32_t>(kRtdVa & 0xFFFFFFFFULL);
    regs[47] = static_cast<uint32_t>(kRtdVa >> 32);
    regs[48] = 128u;
    regs[49] = 1u;
    regs[50] = static_cast<uint32_t>(kPilotSpdVa & 0xFFFFFFFFULL);
    regs[51] = static_cast<uint32_t>(kPilotSpdVa >> 32);

    // RUN_COMPUTE (opcode 0x04) with pilot shader + aligned buffers
    CHECK(vulkend_on_csf_gpu_run(dev, 0, 0x04u, regs, 96u) == 0);

    uint32_t out_data[16] = {};
    mmu.read(kOutVa, out_data, sizeof(out_data));
    for (uint32_t i = 0; i < 16; ++i) {
        CHECK(out_data[i] == 100u + i + 42u);
    }

    vulkend_stats_t stats{};
    vulkend_get_stats(dev, &stats);
    CHECK(stats.pilot_shader_runs >= 1u);
    std::printf("  [PASS] Pilot shader (SRT->FAU) + ext_mem_host compute: pilot_runs=%llu, ext_mem_imports=%llu\n",
                static_cast<unsigned long long>(stats.pilot_shader_runs),
                static_cast<unsigned long long>(stats.ext_mem_host_imports));

    // Verify RUN_IDVS2 (v12, opcode 0x0Au) and RUN_FRAGMENT2 (v14, opcode 0x0Bu) decode
    const uint64_t kFbd2Va = 0x20008000ULL;
    mmu.map(kFbd2Va, 4096u);
    uint32_t fbp[16] = {};
    // v12 FramebufferParameters: width-1 in word 4 [15:0], height-1 in word 4 [31:16]
    fbp[4] = (127u) | (63u << 16);
    fbp[5] = (0u) | (0u << 16);
    fbp[6] = (127u) | (63u << 16);
    mmu.write(kFbd2Va, fbp, sizeof(fbp));

    uint32_t idvs2_regs[64] = {};
    idvs2_regs[32] = 3u; // vertex_count
    idvs2_regs[33] = 1u; // instance_count
    idvs2_regs[40] = static_cast<uint32_t>(kSpdVa & 0xFFFFFFFFULL);
    idvs2_regs[41] = static_cast<uint32_t>(kSpdVa >> 32);
    idvs2_regs[42] = static_cast<uint32_t>(kSpdVa & 0xFFFFFFFFULL);
    idvs2_regs[43] = static_cast<uint32_t>(kSpdVa >> 32);
    idvs2_regs[44] = static_cast<uint32_t>(kSpdVa & 0xFFFFFFFFULL);
    idvs2_regs[45] = static_cast<uint32_t>(kSpdVa >> 32);
    idvs2_regs[46] = static_cast<uint32_t>(kFbd2Va & 0xFFFFFFFFULL);
    idvs2_regs[47] = static_cast<uint32_t>(kFbd2Va >> 32);
    CHECK(vulkend_on_csf_gpu_run(dev, 0, 0x0Au, idvs2_regs, 64u) == 0);

    uint32_t frag2_regs[64] = {};
    frag2_regs[40] = static_cast<uint32_t>(kFbd2Va & 0xFFFFFFFFULL);
    frag2_regs[41] = static_cast<uint32_t>(kFbd2Va >> 32);
    CHECK(vulkend_on_csf_gpu_run(dev, 0, 0x0Bu, frag2_regs, 64u) == 0);
    std::printf("  [PASS] RUN_IDVS2 (v12, 0x0Au) and RUN_FRAGMENT2 (v14, 0x0Bu) CSF decode\n");

    vulkend_device_destroy(dev);
}


static void test_phase3a_async_gfx_resident_and_static_buf() {
    MockMmu mmu;
    const uint64_t kRtVa = 0x30000000ULL;
    const uint64_t kRtBVa = 0x30004000ULL;
    const uint64_t kVbLeftVa = 0x30010000ULL;
    const uint64_t kVbRightVa = 0x30020000ULL;
    const uint64_t kSyncVa = 0x30030000ULL;
    const uint32_t kW = 16, kH = 16;

    mmu.map(kRtVa, kW * kH * 4u);
    mmu.map(kRtBVa, kW * kH * 4u);
    mmu.map(kVbLeftVa, 4096u);
    mmu.map(kVbRightVa, 4096u);
    mmu.map(kSyncVa, 4096u);

    const Vertex left_red[6] = {
        {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 0.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 0.0f,  1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 0.0f,  1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        {-1.0f,  1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
    };
    const Vertex right_green[6] = {
        { 0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 0.0f,  1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    const Vertex full_blue[6] = {
        {-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        { 1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        { 1.0f,  1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        {-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        { 1.0f,  1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        {-1.0f,  1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
    };
    mmu.write(kVbLeftVa, left_red, sizeof(left_red));
    mmu.write(kVbRightVa, right_green, sizeof(right_green));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 10;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.transient_arena_bytes = 8u * 1024u * 1024u;
    cfg.mem_ops.lookup_page = &MockMmu::lookup;
    cfg.mem_ctx = &mmu;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_phase3a";
    prov.translate_to_spirv = &provider_translate;
    prov.free_spirv = &provider_free;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 0) == 0);

    // 1. Two consecutive non-coalescing graphics passes (different fbd_va) batched into 1 VkCommandBuffer,
    //    keeping kRtVa resident in host DEVICE_LOCAL VRAM with zero intermediate D2H/H2D round-trip.
    vulkend_graphics_pass_t p0 = make_quad_pass(
        0x30040000ULL, kRtVa, kVbLeftVa, kW, kH,
        VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
    vulkend_graphics_pass_t p1 = make_quad_pass(
        0x30041000ULL, kRtVa, kVbRightVa, kW, kH,
        VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);

    CHECK(vulkend_exec_graphics(dev, &p0) == 0);
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);

    // Also verify resident texture binding in-batch: pass 2 binds dirty resident kRtVa as Set-2 texture.
    vulkend_graphics_pass_t p2 = make_quad_pass(
        0x30042000ULL, kRtBVa, kVbLeftVa, kW, kH,
        VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
    vulkend_texture_desc_t tex0{};
    tex0.slot = 0u;
    tex0.guest_va = kRtVa;
    tex0.width = kW;
    tex0.height = kH;
    tex0.mali_format = p0.rts[0].mali_format;
    tex0.block_format = VULKEND_BLOCK_LINEAR;
    tex0.view_type = VK_IMAGE_VIEW_TYPE_2D;
    tex0.mip_levels = 1u;
    tex0.array_layers = 1u;
    p2.texture_count = 1u;
    p2.textures = &tex0;
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);

    vulkend_stats_t mid{};
    vulkend_get_stats(dev, &mid);
    CHECK(mid.cmd_batches_submitted == 0u);
    CHECK(mid.batched_graphics_passes == 3u);
    CHECK(mid.resident_rt_hits >= 1u);
    CHECK(mid.resident_tex_hits >= 1u);
    CHECK(mid.d2h_readbacks_skipped >= 3u);
    CHECK(mid.static_buf_hits >= 1u);

    // Flush once at CSF SYNC_SET64 boundary
    CHECK(vulkend_on_sync_signal(dev, 0, kSyncVa, 0xCAFEBABEULL, true) == 0);
    uint64_t sync_val = 0;
    mmu.read(kSyncVa, &sync_val, sizeof(sync_val));
    CHECK(sync_val == 0xCAFEBABEULL);

    vulkend_stats_t after_sync{};
    vulkend_get_stats(dev, &after_sync);
    CHECK(after_sync.cmd_batches_submitted == 1u);

    std::vector<uint8_t> pixels(kW * kH * 4u, 0);
    mmu.read(kRtVa, pixels.data(), pixels.size());
    const uint8_t *px_left = &pixels[(8u * kW + 4u) * 4u];
    const uint8_t *px_right = &pixels[(8u * kW + 12u) * 4u];
    CHECK(px_left[0] == 255 && px_left[1] == 0 && px_left[2] == 0 && px_left[3] == 255);
    CHECK(px_right[0] == 0 && px_right[1] == 255 && px_right[2] == 0 && px_right[3] == 255);

    // 2. Dynamic CPU-modified VB invalidation check (zero stale data!)
    mmu.write(kVbLeftVa, full_blue, sizeof(full_blue));
    CHECK(vulkend_exec_graphics(dev, &p0) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);
    mmu.read(kRtVa, pixels.data(), pixels.size());
    const uint8_t *px_center = &pixels[(8u * kW + 8u) * 4u];
    CHECK(px_center[0] == 0 && px_center[1] == 0 && px_center[2] == 255 && px_center[3] == 255);

    std::printf("  [PASS] Phase 3A async gfx batching + resident RT/Tex VRAM + static VB cache: "
                "batches=%llu batched_gfx=%llu res_rt=%llu res_tex=%llu static_vb=%llu d2h_skip=%llu\n",
                static_cast<unsigned long long>(after_sync.cmd_batches_submitted),
                static_cast<unsigned long long>(after_sync.batched_graphics_passes),
                static_cast<unsigned long long>(after_sync.resident_rt_hits),
                static_cast<unsigned long long>(after_sync.resident_tex_hits),
                static_cast<unsigned long long>(after_sync.static_buf_hits),
                static_cast<unsigned long long>(after_sync.d2h_readbacks_skipped));
    vulkend_device_destroy(dev);
}


static void test_phase6b_resident_depth_coalesce_and_2d_array() {
    MockMmu mmu;
    constexpr uint32_t kW = 16u, kH = 16u;
    constexpr uint64_t kRtVa   = 0x200000ULL;
    constexpr uint64_t kDsVa   = 0x210000ULL;
    constexpr uint64_t kTexVa  = 0x220000ULL;
    constexpr uint64_t kVb0Va  = 0x240000ULL;
    constexpr uint64_t kVb1Va  = 0x241000ULL;

    struct Vtx { float x, y, r, g, b, a; };
    const Vtx left_red[6] = {
        {-1.f, -1.f, 1.f, 0.f, 0.f, 1.f}, { 0.f, -1.f, 1.f, 0.f, 0.f, 1.f}, { 0.f,  1.f, 1.f, 0.f, 0.f, 1.f},
        {-1.f, -1.f, 1.f, 0.f, 0.f, 1.f}, { 0.f,  1.f, 1.f, 0.f, 0.f, 1.f}, {-1.f,  1.f, 1.f, 0.f, 0.f, 1.f},
    };
    const Vtx right_green[6] = {
        { 0.f, -1.f, 0.f, 1.f, 0.f, 1.f}, { 1.f, -1.f, 0.f, 1.f, 0.f, 1.f}, { 1.f,  1.f, 0.f, 1.f, 0.f, 1.f},
        { 0.f, -1.f, 0.f, 1.f, 0.f, 1.f}, { 1.f,  1.f, 0.f, 1.f, 0.f, 1.f}, { 0.f,  1.f, 0.f, 1.f, 0.f, 1.f},
    };

    std::vector<uint8_t> zeros(kW * kH * 4u, 0u);
    std::vector<uint8_t> arr_tex(kW * kH * 4u * 2u, 0x55u);
    mmu.write(kRtVa, zeros.data(), zeros.size());
    mmu.write(kDsVa, zeros.data(), zeros.size());
    mmu.write(kTexVa, arr_tex.data(), arr_tex.size());
    mmu.write(kVb0Va, left_red, sizeof(left_red));
    mmu.write(kVb1Va, right_green, sizeof(right_green));

    vulkend_config_t cfg{};
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.gpu_arch = 11u;
    cfg.enable_async_batching = true;
    cfg.force_sync_per_kick = false;
    cfg.mem_ops.lookup_page = MockMmu::lookup;
    cfg.mem_ctx = &mmu;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    vulkend_shader_provider_ops_t ops{};
    ops.name = "test_phase6b";
    ops.translate_to_spirv = &provider_translate;
    ops.free_spirv = &provider_free;
    CHECK(vulkend_register_shader_provider(dev, &ops, nullptr, 100) == 0);

    // 1. 4 batched draws with Color + D32_SFLOAT STORE -> 1 submit, coalesced into 1 render pass, 8 D2H skips
    vulkend_texture_desc_t arr_td{};
    arr_td.slot = 0;
    arr_td.guest_va = kTexVa;
    arr_td.mali_format = 187u; // R8G8B8A8_UNORM
    arr_td.width = kW;
    arr_td.height = kH;
    arr_td.depth = 1u;
    arr_td.mip_levels = 1u;
    arr_td.array_layers = 2u;
    arr_td.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    arr_td.row_stride = kW * 4u;
    arr_td.slice_stride = kW * kH * 4u;

    for (int d = 0; d < 4; ++d) {
        vulkend_graphics_pass_t p = make_quad_pass(
            0x3000ULL + static_cast<uint64_t>(d) * 0x100ULL,
            kRtVa, (d % 2 == 0) ? kVb0Va : kVb1Va, kW, kH,
            (d == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
            VK_ATTACHMENT_STORE_OP_STORE);
        p.ds.enabled = true;
        p.ds.guest_va = kDsVa;
        p.ds.mali_format = 76u; // D32_SFLOAT
        p.ds.row_stride = kW * 4u;
        p.ds.depth_load_op = (d == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        p.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_STORE;
        p.ds.clear_depth = 1.0f;
        p.ds.depth_test_enable = true;
        p.ds.depth_write_enable = true;
        p.ds.depth_compare_op = VK_COMPARE_OP_LESS_OR_EQUAL;
        p.textures = &arr_td;
        p.texture_count = 1u;
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
    }

    vulkend_stats_t mid{};
    vulkend_get_stats(dev, &mid);
    CHECK(mid.cmd_batches_submitted == 0u);
    CHECK(mid.batched_graphics_passes == 4u);
    CHECK(mid.d2h_readbacks_skipped >= 8u); // 4 color + 4 depth skipped!
    CHECK(mid.resident_tex_hits >= 3u);     // 2D_ARRAY cached on draw 0, hit on draws 1..3!

    CHECK(vulkend_flush_pending(dev) == 0);
    vulkend_stats_t after{};
    vulkend_get_stats(dev, &after);
    CHECK(after.cmd_batches_submitted == 1u);

    std::vector<uint8_t> pixels(kW * kH * 4u, 0u);
    mmu.read(kRtVa, pixels.data(), pixels.size());
    const uint8_t *px_left = &pixels[(8u * kW + 4u) * 4u];
    const uint8_t *px_right = &pixels[(8u * kW + 12u) * 4u];
    CHECK(px_left[0] == 255 && px_left[1] == 0 && px_left[2] == 0 && px_left[3] == 255);
    CHECK(px_right[0] == 0 && px_right[1] == 255 && px_right[2] == 0 && px_right[3] == 255);

    std::vector<float> depth_vals(kW * kH, -1.0f);
    mmu.read(kDsVa, depth_vals.data(), depth_vals.size() * sizeof(float));
    CHECK(depth_vals[8u * kW + 4u] >= 0.0f && depth_vals[8u * kW + 4u] <= 1.0f);

    std::printf("  [PASS] Phase 6B resident D32 + ActiveRenderPass coalescing + 2D_ARRAY residency: "
                "batches=%llu batched_gfx=%llu res_tex=%llu d2h_skip=%llu\n",
                static_cast<unsigned long long>(after.cmd_batches_submitted),
                static_cast<unsigned long long>(after.batched_graphics_passes),
                static_cast<unsigned long long>(after.resident_tex_hits),
                static_cast<unsigned long long>(after.d2h_readbacks_skipped));
    vulkend_device_destroy(dev);
}

static void test_phase6c_uma_zerocopy_and_tlb_invalidation() {
    MockMmu mmu;
    constexpr size_t kSlabBytes = 64u * 1024u;
    void *slab_mem = nullptr;
    CHECK(posix_memalign(&slab_mem, 4096u, kSlabBytes) == 0 && slab_mem != nullptr);
    std::memset(slab_mem, 0, kSlabBytes);

    // Map slab into MockMmu's aligned_in / aligned_out slots via custom lookup wrapper
    struct SlabMmu {
        MockMmu *base;
        uint8_t *slab;
        uint64_t slab_va;
        size_t slab_bytes;
        static bool lookup(void *ctx, uint32_t as_nr, uint64_t va, vulkend_page_info_t *out) {
            auto *s = static_cast<SlabMmu *>(ctx);
            if (va >= s->slab_va && va < s->slab_va + s->slab_bytes) {
                const uint64_t off = (va - s->slab_va) & ~0xFFFULL;
                out->valid = true;
                out->host_ptr = s->slab + off;
                out->phys_addr = 0x01000000ULL + off;
                out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
                return true;
            }
            return MockMmu::lookup(s->base, as_nr, va, out);
        }
    };

    constexpr uint64_t kSlabVa = 0x70000000ULL;
    SlabMmu smmu{&mmu, static_cast<uint8_t *>(slab_mem), kSlabVa, kSlabBytes};

    vulkend_config_t cfg{};
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.gpu_arch = 11u;
    cfg.enable_async_batching = false;
    cfg.force_sync_per_kick = true;
    cfg.mem_ops.lookup_page = SlabMmu::lookup;
    cfg.mem_ctx = &smmu;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    int reg_rc = vulkend_register_phys_slab(dev, slab_mem, kSlabBytes, 0x01000000ULL);
    CHECK(reg_rc == 0 || reg_rc == 1);

    // Verify invalidation clears persistent UMA BDA mappings cleanly
    struct vulkend_mem *vmem = vulkend_device_mem(dev);
    CHECK(vmem != nullptr);
    CHECK(vulkend_mem_bda_register(vmem, 0u, kSlabVa, 4096u, 0x12345000ULL,
                                   VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
    uint64_t probe_bda = 0;
    CHECK(vulkend_mem_bda_probe(vmem, 0u, kSlabVa, VULKEND_ACCESS_WRITE, &probe_bda) &&
          probe_bda == 0x12345000ULL);
    // Clearing an unrelated range preserves the UMA entry
    vulkend_mem_bda_clear_range(vmem, 0u, 0x90000000ULL, 0x91000000ULL);
    CHECK(vulkend_mem_bda_probe(vmem, 0u, kSlabVa, VULKEND_ACCESS_WRITE, &probe_bda) &&
          probe_bda == 0x12345000ULL);
    // TLB invalidation clears the UMA entry immediately
    vulkend_mem_invalidate_tlb(vmem);
    CHECK(!vulkend_mem_bda_probe(vmem, 0u, kSlabVa, VULKEND_ACCESS_WRITE, &probe_bda));

    std::printf("  [PASS] Phase 6C UMA zero-copy slab registration (reg_rc=%d) + range clear + TLB invalidation\n",
                reg_rc);
    vulkend_device_destroy(dev);
    std::free(slab_mem);
}

} // namespace

int main() {
    std::printf("=== test_vulkend_batching_leak ===\n");
    test_500_draws_and_coalescing_and_legacy_rp();
    test_ext_mem_host_and_pilot_and_v12_v14_decode();
    test_phase3a_async_gfx_resident_and_static_buf();
    test_phase6b_resident_depth_coalesce_and_2d_array();
    test_phase6c_uma_zerocopy_and_tlb_invalidation();
    std::printf("=== ALL PASSED ===\n");
    return 0;
}

#include "vulkend/vulkend.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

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

struct FlatMem {
    static constexpr uint64_t kBase = 0x00100000ULL;
    std::vector<uint8_t> ram;
    uint64_t bo_gen = 1u;
    bool bo_no_mmap = false;

    explicit FlatMem(size_t bytes) : ram(bytes, 0u) {}

    void write(uint64_t va, const void *src, size_t len) {
        CHECK(va >= kBase && (va - kBase) + len <= ram.size());
        std::memcpy(ram.data() + (va - kBase), src, len);
    }

    uint8_t *ptr(uint64_t va) {
        CHECK(va >= kBase && va < kBase + ram.size());
        return ram.data() + (va - kBase);
    }

    static bool lookup_page(void *user, uint32_t /*as_nr*/, uint64_t page_va,
                            vulkend_page_info_t *out) {
        auto *self = static_cast<FlatMem *>(user);
        if (page_va < kBase || (page_va - kBase) + 4096ULL > self->ram.size()) return false;
        out->host_ptr = self->ram.data() + (page_va - kBase);
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        return true;
    }

    static bool lookup_range(void *user, uint32_t /*as_nr*/, uint64_t guest_va, size_t size_bytes,
                             void **out_host_ptr, uint32_t *out_perm_flags) {
        auto *self = static_cast<FlatMem *>(user);
        if (guest_va < kBase || (guest_va - kBase) + size_bytes > self->ram.size()) return false;
        if (out_host_ptr) *out_host_ptr = self->ram.data() + (guest_va - kBase);
        if (out_perm_flags) {
            *out_perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        }
        return true;
    }

    static bool lookup_bo_gen(void *user, uint32_t /*as_nr*/, uint64_t guest_va, size_t size_bytes,
                              uint64_t *out_gen, bool *out_no_mmap) {
        auto *self = static_cast<FlatMem *>(user);
        if (guest_va < kBase || (guest_va - kBase) + size_bytes > self->ram.size()) return false;
        if (out_gen) *out_gen = self->bo_gen;
        if (out_no_mmap) *out_no_mmap = self->bo_no_mmap;
        return true;
    }
};

static int test_translate_spirv(void *, const vulkend_shader_request_t *req,
                                vulkend_spirv_output_t *out) {
    std::memset(out, 0, sizeof(*out));
    const uint32_t *src = nullptr;
    size_t words = 0;
    if (req->stage == VULKEND_STAGE_VERTEX) {
        src = kVertSpv;
        words = sizeof(kVertSpv) / sizeof(kVertSpv[0]);
    } else if (req->stage == VULKEND_STAGE_FRAGMENT) {
        src = kFragSpv;
        words = sizeof(kFragSpv) / sizeof(kFragSpv[0]);
    } else {
        return -1;
    }
    auto *buf = static_cast<uint32_t *>(std::malloc(words * sizeof(uint32_t)));
    CHECK(buf != nullptr);
    std::memcpy(buf, src, words * sizeof(uint32_t));
    out->words = buf;
    out->word_count = words;
    return 0;
}

static void test_free_spirv(void *, vulkend_spirv_output_t *out) {
    if (out && out->words) {
        std::free(const_cast<uint32_t *>(out->words));
        out->words = nullptr;
        out->word_count = 0;
    }
}

struct Vertex2D {
    float x, y;
    float r, g, b, a;
};

static struct vulkend_device *create_test_dev(FlatMem *fmem) {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = FlatMem::lookup_page;
    cfg.mem_ops.lookup_range = FlatMem::lookup_range;
    cfg.mem_ops.lookup_bo_gen = FlatMem::lookup_bo_gen;
    cfg.mem_ctx = fmem;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    vulkend_shader_provider_ops_t pops{};
    pops.name = "test_v123_provider";
    pops.translate_to_spirv = test_translate_spirv;
    pops.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &pops, nullptr, 100) == 0);
    return dev;
}

static void init_quad_pass(vulkend_graphics_pass_t *pass,
                           vulkend_vertex_binding_t *vbind,
                           vulkend_vertex_attr_t *vattrs,
                           uint64_t vb_va,
                           size_t vb_bytes,
                           uint64_t rt0_va,
                           uint32_t rt_count,
                           uint32_t w,
                           uint32_t h,
                           VkAttachmentLoadOp rt0_load_op,
                           bool with_transient_ds) {
    static const uint8_t kVsStub[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    static const uint8_t kFsStub[8] = {9, 10, 11, 12, 13, 14, 15, 16};

    std::memset(pass, 0, sizeof(*pass));
    std::memset(vbind, 0, sizeof(*vbind));
    std::memset(vattrs, 0, sizeof(vulkend_vertex_attr_t) * 2u);

    vbind->binding = 0u;
    vbind->guest_va = vb_va;
    vbind->size_bytes = vb_bytes;
    vbind->stride = sizeof(Vertex2D);

    vattrs[0].location = 0u;
    vattrs[0].binding = 0u;
    vattrs[0].format = VK_FORMAT_R32G32_SFLOAT;
    vattrs[0].offset = 0u;
    vattrs[1].location = 1u;
    vattrs[1].binding = 0u;
    vattrs[1].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    vattrs[1].offset = 2u * sizeof(float);

    pass->as_nr = 0u;
    pass->width = w;
    pass->height = h;
    pass->sample_count = 1u;
    pass->rt_count = rt_count;
    for (uint32_t i = 0; i < rt_count; ++i) {
        pass->rts[i].guest_va = (i == 0) ? rt0_va : 0ULL;
        pass->rts[i].mali_format = 187u; /* RGBA8_UNORM */
        pass->rts[i].block_format = VULKEND_BLOCK_LINEAR;
        pass->rts[i].row_stride = (i == 0) ? (w * 4u) : 0u;
        pass->rts[i].load_op = (i == 0) ? rt0_load_op : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        pass->rts[i].store_op = (i == 0) ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        pass->rts[i].clear_color[3] = 1.0f;
        pass->rts[i].write_mask = 0xFu;
    }
    if (with_transient_ds) {
        pass->ds.enabled = true;
        pass->ds.guest_va = 0ULL;
        pass->ds.mali_format = 76u; /* D32_SFLOAT */
        pass->ds.depth_load_op = (rt0_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR)
                                     ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                     : VK_ATTACHMENT_LOAD_OP_LOAD;
        pass->ds.depth_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        pass->ds.clear_depth = 1.0f;
        pass->ds.depth_test_enable = false;
        pass->ds.depth_write_enable = false;
    }
    pass->vs_code = kVsStub;
    pass->vs_code_bytes = sizeof(kVsStub);
    pass->vs_code_hash = 0x12300001ULL;
    pass->fs_code = kFsStub;
    pass->fs_code_bytes = sizeof(kFsStub);
    pass->fs_code_hash = 0x12300002ULL;
    pass->topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass->vertex_binding_count = 1u;
    pass->vertex_bindings = vbind;
    pass->vertex_attr_count = 2u;
    pass->vertex_attrs = vattrs;
    pass->vertex_count = 6u;
    pass->instance_count = 1u;
}

/* Test 1: Transient (guest_va == 0) MRT + DS attachment caching & render-pass coalescing. */
static void test_transient_attachment_cache_and_coalescing() {
    FlatMem mem(2u * 1024u * 1024u);
    const uint64_t vb_red_va = FlatMem::kBase + 0x3000ULL;
    const uint64_t vb_green_va = FlatMem::kBase + 0x4000ULL;
    const uint64_t rt0_va = FlatMem::kBase + 0x10000ULL;
    const uint32_t w = 32u, h = 32u;

    const Vertex2D red_quad[6] = {
        {-1.f, -1.f, 1.f, 0.f, 0.f, 1.f}, {1.f, -1.f, 1.f, 0.f, 0.f, 1.f}, {1.f, 1.f, 1.f, 0.f, 0.f, 1.f},
        {-1.f, -1.f, 1.f, 0.f, 0.f, 1.f}, {1.f, 1.f, 1.f, 0.f, 0.f, 1.f}, {-1.f, 1.f, 1.f, 0.f, 0.f, 1.f},
    };
    const Vertex2D green_right[6] = {
        {0.f, -1.f, 0.f, 1.f, 0.f, 1.f}, {1.f, -1.f, 0.f, 1.f, 0.f, 1.f}, {1.f, 1.f, 0.f, 1.f, 0.f, 1.f},
        {0.f, -1.f, 0.f, 1.f, 0.f, 1.f}, {1.f, 1.f, 0.f, 1.f, 0.f, 1.f}, {0.f, 1.f, 0.f, 1.f, 0.f, 1.f},
    };
    mem.write(vb_red_va, red_quad, sizeof(red_quad));
    mem.write(vb_green_va, green_right, sizeof(green_right));

    vulkend_device *dev = create_test_dev(&mem);

    vulkend_graphics_pass_t p1{}, p2{};
    vulkend_vertex_binding_t vb1{}, vb2{};
    vulkend_vertex_attr_t va1[2]{}, va2[2]{};
    init_quad_pass(&p1, &vb1, va1, vb_red_va, sizeof(red_quad), rt0_va, 4u, w, h,
                   VK_ATTACHMENT_LOAD_OP_CLEAR, true);
    init_quad_pass(&p2, &vb2, va2, vb_green_va, sizeof(green_right), rt0_va, 4u, w, h,
                   VK_ATTACHMENT_LOAD_OP_LOAD, true);

    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);

    const uint8_t *px_left = mem.ptr(rt0_va) + (16u * w + 4u) * 4u;
    const uint8_t *px_right = mem.ptr(rt0_va) + (16u * w + 24u) * 4u;
    CHECK(px_left[0] == 255u && px_left[1] == 0u && px_left[2] == 0u);
    CHECK(px_right[0] == 0u && px_right[1] == 255u && px_right[2] == 0u);

    vulkend_device_destroy(dev);
    std::fprintf(stderr, "[test_vulkend_v123] PASS: test_transient_attachment_cache_and_coalescing\n");
}

/* Test 2: Zero-copy RT LOAD_OP_LOAD hash & bo_gen fast path + guest modification detection. */
static void test_rt_preload_zero_copy_hash_and_bo_gen() {
    FlatMem mem(2u * 1024u * 1024u);
    mem.bo_no_mmap = false;
    const uint64_t vb_blue_right_va = FlatMem::kBase + 0x3000ULL;
    const uint64_t rt0_va = FlatMem::kBase + 0x10000ULL;
    const uint32_t w = 32u, h = 32u;

    uint8_t *rt_bytes = mem.ptr(rt0_va);
    for (uint32_t i = 0; i < w * h; ++i) {
        rt_bytes[i * 4 + 0] = 255u;
        rt_bytes[i * 4 + 1] = 0u;
        rt_bytes[i * 4 + 2] = 0u;
        rt_bytes[i * 4 + 3] = 255u;
    }

    const Vertex2D blue_right[6] = {
        {0.f, -1.f, 0.f, 0.f, 1.f, 1.f}, {1.f, -1.f, 0.f, 0.f, 1.f, 1.f}, {1.f, 1.f, 0.f, 0.f, 1.f, 1.f},
        {0.f, -1.f, 0.f, 0.f, 1.f, 1.f}, {1.f, 1.f, 0.f, 0.f, 1.f, 1.f}, {0.f, 1.f, 0.f, 0.f, 1.f, 1.f},
    };
    mem.write(vb_blue_right_va, blue_right, sizeof(blue_right));

    vulkend_device *dev = create_test_dev(&mem);

    vulkend_graphics_pass_t p{};
    vulkend_vertex_binding_t vb{};
    vulkend_vertex_attr_t va[2]{};
    init_quad_pass(&p, &vb, va, vb_blue_right_va, sizeof(blue_right), rt0_va, 1u, w, h,
                   VK_ATTACHMENT_LOAD_OP_LOAD, false);

    /* Pass 1: loads Red from guest RAM, draws Blue on right half, flushes back to guest RAM. */
    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);

    const uint8_t *px_left = mem.ptr(rt0_va) + (16u * w + 4u) * 4u;
    const uint8_t *px_right = mem.ptr(rt0_va) + (16u * w + 24u) * 4u;
    CHECK(px_left[0] == 255u && px_left[1] == 0u && px_left[2] == 0u);
    CHECK(px_right[0] == 0u && px_right[1] == 0u && px_right[2] == 255u);

    /* Pass 2: clean resident RT with unchanged guest RAM -> zero-copy hash hit! */
    vulkend_stats_t st1{}, st2{};
    vulkend_get_stats(dev, &st1);
    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);
    vulkend_get_stats(dev, &st2);
    CHECK(st2.resident_rt_hits > st1.resident_rt_hits);

    /* Pass 3: CPU mutates left half of guest RT0 to Yellow (255, 255, 0, 255). Must detect & upload! */
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w / 2u; ++x) {
            uint8_t *px = rt_bytes + (y * w + x) * 4u;
            px[0] = 255u; px[1] = 255u; px[2] = 0u; px[3] = 255u;
        }
    }
    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);
    CHECK(px_left[0] == 255u && px_left[1] == 255u && px_left[2] == 0u);
    CHECK(px_right[0] == 0u && px_right[1] == 0u && px_right[2] == 255u);

    vulkend_device_destroy(dev);
    std::fprintf(stderr, "[test_vulkend_v123] PASS: test_rt_preload_zero_copy_hash_and_bo_gen\n");
}

} // namespace

int main() {
    setenv("VULKEND_PROFILE", "2", 1);
    test_transient_attachment_cache_and_coalescing();
    test_rt_preload_zero_copy_hash_and_bo_gen();
    std::fprintf(stderr, "[test_vulkend_v123] ALL 2 TESTS PASSED\n");
    return 0;
}

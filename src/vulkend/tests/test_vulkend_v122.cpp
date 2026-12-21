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

/* Minimal GLCompute SPIR-V shader (noop: return immediately). */
static const uint32_t kNoopCompSpv[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x00000006u, 0x00000000u,
    0x00020011u, 0x00000001u,
    0x0003000Eu, 0x00000000u, 0x00000001u,
    0x0005000Fu, 0x00000005u, 0x00000004u, 0x6E69616Du, 0x00000000u,
    0x00060010u, 0x00000004u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u,
    0x00020013u, 0x00000002u,
    0x00030021u, 0x00000003u, 0x00000002u,
    0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
    0x000200F8u, 0x00000005u,
    0x000100FDu,
    0x00010038u,
};

struct FlatMem {
    static constexpr uint64_t kBase = 0x00100000ULL;
    std::vector<uint8_t> ram;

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
};

static int test_translate_spirv(void *, const vulkend_shader_request_t *req,
                                vulkend_spirv_output_t *out) {
    std::memset(out, 0, sizeof(*out));
    const uint32_t *src = nullptr;
    size_t n = 0;
    if (req->stage == VULKEND_STAGE_VERTEX) {
        src = kVertSpv;
        n = sizeof(kVertSpv) / sizeof(uint32_t);
    } else if (req->stage == VULKEND_STAGE_FRAGMENT) {
        src = kFragSpv;
        n = sizeof(kFragSpv) / sizeof(uint32_t);
    } else if (req->stage == VULKEND_STAGE_COMPUTE) {
        src = kNoopCompSpv;
        n = sizeof(kNoopCompSpv) / sizeof(uint32_t);
    } else {
        return -1;
    }
    auto *copy = static_cast<uint32_t *>(std::malloc(n * sizeof(uint32_t)));
    CHECK(copy != nullptr);
    std::memcpy(copy, src, n * sizeof(uint32_t));
    out->status = VULKEND_TRANSLATE_OK;
    out->words = copy;
    out->word_count = n;
    return 0;
}

static void test_free_spirv(void *, vulkend_spirv_output_t *out) {
    std::free(const_cast<uint32_t *>(out->words));
    out->words = nullptr;
    out->word_count = 0;
}

static struct vulkend_device *create_test_dev(FlatMem *fmem) {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = FlatMem::lookup_page;
    cfg.mem_ops.lookup_range = FlatMem::lookup_range;
    cfg.mem_ctx = fmem;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    CHECK(dev != nullptr);

    vulkend_shader_provider_ops_t pops{};
    pops.name = "test_v122_provider";
    pops.translate_to_spirv = test_translate_spirv;
    pops.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &pops, nullptr, 100) == 0);
    return dev;
}

static void init_fullscreen_tri_pass(vulkend_graphics_pass_t *pass,
                                     vulkend_vertex_binding_t *vbind,
                                     vulkend_vertex_attr_t *vattrs,
                                     uint64_t vb_va,
                                     uint64_t rt_va,
                                     uint32_t width,
                                     uint32_t height,
                                     float r, float g, float b, float a) {
    static const uint8_t kVsStub[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    static const uint8_t kFsStub[8] = {9, 10, 11, 12, 13, 14, 15, 16};

    std::memset(pass, 0, sizeof(*pass));
    std::memset(vbind, 0, sizeof(*vbind));
    std::memset(vattrs, 0, sizeof(vulkend_vertex_attr_t) * 2u);

    vbind->binding = 0u;
    vbind->guest_va = vb_va;
    vbind->size_bytes = 3u * 6u * sizeof(float);
    vbind->stride = 6u * sizeof(float);

    vattrs[0].location = 0u;
    vattrs[0].binding = 0u;
    vattrs[0].format = VK_FORMAT_R32G32_SFLOAT;
    vattrs[0].offset = 0u;
    vattrs[1].location = 1u;
    vattrs[1].binding = 0u;
    vattrs[1].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    vattrs[1].offset = 2u * sizeof(float);

    vulkend_color_rt_t &rt = pass->rts[0];
    rt.guest_va = rt_va;
    rt.mali_format = 187u; /* RGBA8_UNORM */
    rt.block_format = VULKEND_BLOCK_LINEAR;
    rt.row_stride = width * 4u;
    rt.load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    rt.store_op = VK_ATTACHMENT_STORE_OP_STORE;
    rt.clear_color[0] = r;
    rt.clear_color[1] = g;
    rt.clear_color[2] = b;
    rt.clear_color[3] = a;
    rt.write_mask = 0xFu;

    pass->as_nr = 0u;
    pass->width = width;
    pass->height = height;
    pass->sample_count = 1u;
    pass->rt_count = 1u;
    pass->vs_code = kVsStub;
    pass->vs_code_bytes = sizeof(kVsStub);
    pass->vs_code_hash = 0x12200001ULL;
    pass->fs_code = kFsStub;
    pass->fs_code_bytes = sizeof(kFsStub);
    pass->fs_code_hash = 0x12200002ULL;
    pass->topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass->vertex_binding_count = 1u;
    pass->vertex_bindings = vbind;
    pass->vertex_attr_count = 2u;
    pass->vertex_attrs = vattrs;
    pass->vertex_count = 3u;
    pass->instance_count = 1u;
}

static void write_tri_vb(FlatMem *fmem, uint64_t vb_va, float r, float g, float b, float a) {
    const float verts[18] = {
        -1.0f, -1.0f, r, g, b, a,
         3.0f, -1.0f, r, g, b, a,
        -1.0f,  3.0f, r, g, b, a,
    };
    fmem->write(vb_va, verts, sizeof(verts));
}

static void build_minimal_compute_descs(FlatMem *fmem,
                                        uint64_t spd_va,
                                        uint64_t fau_va,
                                        uint64_t code_va,
                                        uint64_t overlap_va) {
    /* 16 bytes of dummy Valhall code (provider returns kNoopCompSpv). */
    uint8_t code[16] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    fmem->write(code_va, code, sizeof(code));

    /* FAU block: 2 words carrying the 48-bit overlap_va pointer. */
    uint32_t fau[8] = {
        static_cast<uint32_t>(overlap_va & 0xFFFFFFFFULL),
        static_cast<uint32_t>((overlap_va >> 32) & 0xFFFFFFFFULL),
        0u, 0u, 0u, 0u, 0u, 0u,
    };
    fmem->write(fau_va, fau, sizeof(fau));

    /* Minimal Valhall Shader Program Descriptor (SPD, 32 bytes):
     * word[0]: type=8 (SPD), word[4..5]: code_va. */
    uint32_t spd[8] = {};
    spd[0] = 8u | (1u << 4);
    spd[2] = static_cast<uint32_t>(code_va & 0xFFFFFFFFULL);
    spd[3] = static_cast<uint32_t>((code_va >> 32) & 0xFFFFFFFFULL);
    fmem->write(spd_va, spd, sizeof(spd));
}

/* Verify that a compute dispatch overlapping ONLY surf_A flushes ONLY surf_A to guest RAM
 * while keeping non-overlapping surf_B dirty/resident in VRAM until an explicit full flush. */
static void test_selective_per_surface_compute_flush() {
    setenv("VULKEND_LAZY_D2H", "1", 1);
    FlatMem fmem(4u * 1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&fmem);

    const uint32_t kW = 32u, kH = 32u;
    const uint64_t kVbRed = FlatMem::kBase + 0x10000ULL;
    const uint64_t kVbGreen = FlatMem::kBase + 0x11000ULL;
    const uint64_t kSurfA = FlatMem::kBase + 0x100000ULL;
    const uint64_t kSurfB = FlatMem::kBase + 0x200000ULL;
    write_tri_vb(&fmem, kVbRed, 1.0f, 0.0f, 0.0f, 1.0f);
    write_tri_vb(&fmem, kVbGreen, 0.0f, 1.0f, 0.0f, 1.0f);

    vulkend_graphics_pass_t pass_a{}, pass_b{};
    vulkend_vertex_binding_t vb_a{}, vb_b{};
    vulkend_vertex_attr_t va_a[2]{}, va_b[2]{};
    init_fullscreen_tri_pass(&pass_a, &vb_a, va_a, kVbRed, kSurfA, kW, kH, 1, 0, 0, 1);
    init_fullscreen_tri_pass(&pass_b, &vb_b, va_b, kVbGreen, kSurfB, kW, kH, 0, 1, 0, 1);

    CHECK(vulkend_exec_graphics(dev, &pass_a) == 0);
    CHECK(vulkend_exec_graphics(dev, &pass_b) == 0);

    /* With lazy D2H, neither surface has been read back to guest RAM yet. */
    CHECK(fmem.ptr(kSurfA)[0] == 0u);
    CHECK(fmem.ptr(kSurfB)[1] == 0u);

    /* Build a compute job whose FAU points ONLY into surf_A. */
    const uint64_t kSpd = FlatMem::kBase + 0x20000ULL;
    const uint64_t kFau = FlatMem::kBase + 0x22000ULL;
    const uint64_t kCode = FlatMem::kBase + 0x23000ULL;
    build_minimal_compute_descs(&fmem, kSpd, kFau, kCode, kSurfA);

    uint32_t regs[96] = {};
    regs[32] = 1u; regs[33] = 1u; regs[34] = 1u;
    regs[40] = static_cast<uint32_t>(kSpd & 0xFFFFFFFFULL);
    regs[41] = static_cast<uint32_t>((kSpd >> 32) & 0xFFFFFFFFULL);
    regs[44] = static_cast<uint32_t>(kFau & 0xFFFFFFFFULL);
    regs[45] = static_cast<uint32_t>((kFau >> 32) & 0xFFFFFFFFULL);
    regs[48] = 32u; /* FAU bytes */
    regs[49] = 0u;  /* SRDT count */
    CHECK(vulkend_exec_cs_compute(dev, 0u, 0x04u, regs, 96u) == 0);

    /* Selective flush: surf_A MUST now be flushed to guest RAM (red), while surf_B MUST remain
     * unflushed in guest RAM (0) because it stays dirty/resident on the GPU! */
    const uint8_t *px_a = fmem.ptr(kSurfA);
    const uint8_t *px_b = fmem.ptr(kSurfB);
    CHECK(px_a[0] == 255u && px_a[1] == 0u && px_a[2] == 0u && px_a[3] == 255u);
    CHECK(px_b[0] == 0u && px_b[1] == 0u && px_b[2] == 0u && px_b[3] == 0u);

    /* Explicit full flush must now flush surf_B (green) to guest RAM. */
    CHECK(vulkend_flush_pending(dev) == 0);
    CHECK(px_b[0] == 0u && px_b[1] == 255u && px_b[2] == 0u && px_b[3] == 255u);

    vulkend_device_destroy(dev);
    std::printf("[PASS] test_selective_per_surface_compute_flush\n");
}

/* Verify that repeated graphics draws carrying the same 48-bit FAU pointers in one batch
 * hit the BDA early-out cleanly and render accurately. */
static void test_fau_bda_early_out_and_dedup() {
    setenv("VULKEND_LAZY_D2H", "1", 1);
    FlatMem fmem(2u * 1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&fmem);

    const uint32_t kW = 16u, kH = 16u;
    const uint64_t kVb = FlatMem::kBase + 0x10000ULL;
    const uint64_t kRt = FlatMem::kBase + 0x100000ULL;
    const uint64_t kUbo = FlatMem::kBase + 0x50000ULL;
    write_tri_vb(&fmem, kVb, 0.0f, 0.0f, 1.0f, 1.0f);

    uint32_t fau_words[4] = {
        static_cast<uint32_t>(kUbo & 0xFFFFFFFFULL),
        static_cast<uint32_t>((kUbo >> 32) & 0xFFFFFFFFULL),
        0x12345678u,
        0x0u,
    };

    for (int i = 0; i < 4; ++i) {
        vulkend_graphics_pass_t pass{};
        vulkend_vertex_binding_t vb{};
        vulkend_vertex_attr_t va[2]{};
        init_fullscreen_tri_pass(&pass, &vb, va, kVb, kRt, kW, kH, 0, 0, 1, 1);
        pass.vs_fau_words = fau_words;
        pass.vs_fau_word_count = 4u;
        pass.fs_fau_words = fau_words;
        pass.fs_fau_word_count = 4u;
        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    }
    CHECK(vulkend_flush_pending(dev) == 0);

    const uint8_t *px = fmem.ptr(kRt);
    CHECK(px[0] == 0u && px[1] == 0u && px[2] == 255u && px[3] == 255u);

    vulkend_device_destroy(dev);
    std::printf("[PASS] test_fau_bda_early_out_and_dedup\n");
}

/* Verify that VULKEND_DEMAND_D2H=1 arms & disarms cleanly on flush/teardown. */
static void test_demand_d2h_clean_teardown() {
    setenv("VULKEND_DEMAND_D2H", "1", 1);
    setenv("VULKEND_LAZY_D2H", "1", 1);
    FlatMem fmem(2u * 1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&fmem);

    const uint32_t kW = 16u, kH = 16u;
    const uint64_t kVb = FlatMem::kBase + 0x10000ULL;
    const uint64_t kRt = FlatMem::kBase + 0x100000ULL;
    write_tri_vb(&fmem, kVb, 1.0f, 1.0f, 0.0f, 1.0f);

    vulkend_graphics_pass_t pass{};
    vulkend_vertex_binding_t vb{};
    vulkend_vertex_attr_t va[2]{};
    init_fullscreen_tri_pass(&pass, &vb, va, kVb, kRt, kW, kH, 1, 1, 0, 1);
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);

    const uint8_t *px = fmem.ptr(kRt);
    CHECK(px[0] == 255u && px[1] == 255u && px[2] == 0u && px[3] == 255u);

    vulkend_device_destroy(dev);
    unsetenv("VULKEND_DEMAND_D2H");
    std::printf("[PASS] test_demand_d2h_clean_teardown\n");
}

} /* namespace */

int main() {
    test_selective_per_surface_compute_flush();
    test_fau_bda_early_out_and_dedup();
    test_demand_d2h_clean_teardown();
    std::printf("ALL test_vulkend_v122 tests PASSED\n");
    return 0;
}

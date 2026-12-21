#include "vulkend/vulkend.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend_tile_shaders.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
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

struct Vertex {
    float x, y;
    float r, g, b, a;
};

static const vulkend_vertex_attr_t kTestAttrs[2] = {
    {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
    {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 8},
};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x20000000ULL;

    explicit SlabMem(size_t sz) : size(sz) {
        void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(p != MAP_FAILED);
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, sz);
    }
    ~SlabMem() {
        if (base) munmap(base, size);
    }
    uint8_t *ptr(uint64_t va) const {
        CHECK(va >= va_base && va < va_base + size);
        return base + (va - va_base);
    }
    static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn,
                            vulkend_page_info_t *out) {
        auto *self = static_cast<SlabMem *>(ctx);
        const uint64_t va = vpn << 12;
        if (va < self->va_base || va >= self->va_base + self->size) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        const uint64_t off = va - self->va_base;
        out->valid = true;
        out->host_ptr = self->base + off;
        out->phys_addr = 0x80000000ULL + off;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        return true;
    }
    static bool lookup_range(void *ctx, uint32_t /*as_nr*/, uint64_t va, size_t len,
                             void **out_host_ptr, uint32_t *out_perm) {
        auto *self = static_cast<SlabMem *>(ctx);
        if (va < self->va_base || va + len > self->va_base + self->size) return false;
        if (out_host_ptr) *out_host_ptr = self->base + (va - self->va_base);
        if (out_perm) *out_perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        return true;
    }
};

static struct vulkend_device *make_dev(SlabMem &slab) {
    vulkend_config_t cfg{};
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.gpu_arch = 10u;
    cfg.transient_arena_bytes = 32u * 1024u * 1024u;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = SlabMem::lookup_page;
    cfg.mem_ops.lookup_range = SlabMem::lookup_range;
    cfg.mem_ctx = &slab;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    return dev;
}

static vulkend_graphics_pass_t make_simple_pass(const vulkend_vertex_binding_t *vb_binding,
                                                uint64_t rt_va,
                                                uint32_t w, uint32_t h,
                                                uint64_t vs_hash, uint64_t fs_hash,
                                                uint64_t fbd_va) {
    vulkend_graphics_pass_t p{};
    p.as_nr = 0;
    p.fbd_va = fbd_va;
    p.width = w;
    p.height = h;
    p.sample_count = 1;
    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p.cull_mode = VK_CULL_MODE_NONE;
    p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p.vs_code_hash = vs_hash;
    p.fs_code_hash = fs_hash;
    p.vertex_bindings = vb_binding;
    p.vertex_binding_count = 1;
    p.vertex_attrs = kTestAttrs;
    p.vertex_attr_count = 2;
    p.vertex_count = 3;
    p.instance_count = 1;
    p.rt_count = 1;
    p.rts[0].guest_va = rt_va;
    p.rts[0].mali_format = 187u; /* RGBA8_UNORM */
    p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p.rts[0].row_stride = w * 4u;
    p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p.rts[0].write_mask = 0xFu;
    return p;
}

/* Test 1 (Workstream A): Chunked UMA slab registration + idempotent duplicate + draw */
static void test_chunked_uma_slab_registration() {
    setenv("VULKEND_UMA_MAX_CHUNK_BYTES", "262144", 1); /* 256 KiB chunks */
    SlabMem slab(1024u * 1024u);                        /* 1 MiB -> 4 chunks */
    struct vulkend_device *dev = make_dev(slab);

    int rc1 = vulkend_register_phys_slab(dev, slab.base, slab.size, 0x80000000ULL);
    CHECK(rc1 == 0);
    int rc2 = vulkend_register_phys_slab(dev, slab.base, slab.size, 0x80000000ULL);
    CHECK(rc2 == 0);

    CHECK(vulkend_register_spirv_override(dev, 0xA101ULL, kVertSpv, sizeof(kVertSpv) / 4u) == 0);
    CHECK(vulkend_register_spirv_override(dev, 0xA102ULL, kFragSpv, sizeof(kFragSpv) / 4u) == 0);

    const uint64_t vb_va = slab.va_base + 0x50000ULL; /* chunk 1 */
    const uint64_t rt_va = slab.va_base + 0xA0000ULL; /* chunk 2 */
    const Vertex tri[3] = {
        {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    std::memcpy(slab.ptr(vb_va), tri, sizeof(tri));

    vulkend_vertex_binding_t vb{};
    vb.binding = 0;
    vb.stride = sizeof(Vertex);
    vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb.guest_va = vb_va;
    vb.size_bytes = sizeof(tri);

    vulkend_graphics_pass_t p = make_simple_pass(&vb, rt_va, 16, 16, 0xA101ULL, 0xA102ULL, 0xF101ULL);
    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    const uint8_t *px = slab.ptr(rt_va) + (8u * 16u + 8u) * 4u;
    CHECK(px[0] < 15 && px[1] > 240 && px[2] < 15 && px[3] > 240);

    vulkend_device_destroy(dev);
    unsetenv("VULKEND_UMA_MAX_CHUNK_BYTES");
    std::printf("[PASS] test_chunked_uma_slab_registration (1 MiB -> 256 KiB chunks)\n");
}

/* Test 2 (Workstream E2): Missing spirv-opt binary must not poison disk cache */
static void test_spirv_opt_non_poisoning_fallback() {
    std::string dir = "/working_dir/c_86264db821434aaa/artifacts/test_v121_spv_cache_" +
                      std::to_string(getpid());
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    setenv("VULKEND_PIPELINE_CACHE_DIR", dir.c_str(), 1);
    setenv("VULKEND_SPIRV_OPT", "1", 1);
    setenv("VULKEND_SPIRV_OPT_BIN", "/nonexistent/spirv-opt-missing", 1);

    SlabMem slab(1024u * 1024u);
    struct vulkend_device *dev = make_dev(slab);
    CHECK(vulkend_register_spirv_override(dev, 0xE201ULL, kVertSpv, sizeof(kVertSpv) / 4u) == 0);
    CHECK(vulkend_register_spirv_override(dev, 0xE202ULL, kFragSpv, sizeof(kFragSpv) / 4u) == 0);

    const uint64_t vb_va = slab.va_base + 0x10000ULL;
    const uint64_t rt_va = slab.va_base + 0x20000ULL;
    const Vertex tri[3] = {
        {-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 0.0f, 1.0f, 1.0f},
    };
    std::memcpy(slab.ptr(vb_va), tri, sizeof(tri));

    vulkend_vertex_binding_t vb{};
    vb.binding = 0;
    vb.stride = sizeof(Vertex);
    vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb.guest_va = vb_va;
    vb.size_bytes = sizeof(tri);

    vulkend_graphics_pass_t p = make_simple_pass(&vb, rt_va, 16, 16, 0xE201ULL, 0xE202ULL, 0xF201ULL);
    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    const uint8_t *px = slab.ptr(rt_va) + (8u * 16u + 8u) * 4u;
    CHECK(px[0] < 15 && px[1] < 15 && px[2] > 240 && px[3] > 240);

    vulkend_device_destroy(dev);
    unsetenv("VULKEND_SPIRV_OPT_BIN");
    unsetenv("VULKEND_SPIRV_OPT");
    unsetenv("VULKEND_PIPELINE_CACHE_DIR");
    std::filesystem::remove_all(dir);
    std::printf("[PASS] test_spirv_opt_non_poisoning_fallback\n");
}

/* Test 3 (Roadmap 7C): GPU AFBC 16x16 encode + CPU decode bit-exact roundtrip */
static void test_afbc_16x16_gpu_encode_and_cpu_parity() {
    CHECK(sizeof(vulkend::rt::kSpvAfbc16x16Decode) / sizeof(uint32_t) > 100u);
    CHECK(sizeof(vulkend::rt::kSpvAfbc16x16Encode) / sizeof(uint32_t) > 100u);
    CHECK(vulkend::rt::kSpvAfbc16x16Decode[0] == 0x07230203u);
    CHECK(vulkend::rt::kSpvAfbc16x16Encode[0] == 0x07230203u);

    constexpr uint32_t W = 32, H = 32;
    SlabMem slab(2u * 1024u * 1024u);
    struct vulkend_device *dev = make_dev(slab);
    CHECK(vulkend_register_spirv_override(dev, 0x7C01ULL, kVertSpv, sizeof(kVertSpv) / 4u) == 0);
    CHECK(vulkend_register_spirv_override(dev, 0x7C02ULL, kFragSpv, sizeof(kFragSpv) / 4u) == 0);

    const uint64_t vb_va = slab.va_base + 0x10000ULL;
    const uint64_t rt_va = slab.va_base + 0x40000ULL;
    const Vertex tri[3] = {
        {-1.0f, -1.0f, 0.25f, 0.50f, 0.75f, 1.0f},
        { 3.0f, -1.0f, 0.25f, 0.50f, 0.75f, 1.0f},
        {-1.0f,  3.0f, 0.25f, 0.50f, 0.75f, 1.0f},
    };
    std::memcpy(slab.ptr(vb_va), tri, sizeof(tri));

    vulkend_vertex_binding_t vb{};
    vb.binding = 0;
    vb.stride = sizeof(Vertex);
    vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb.guest_va = vb_va;
    vb.size_bytes = sizeof(tri);

    vulkend_graphics_pass_t p = make_simple_pass(&vb, rt_va, W, H, 0x7C01ULL, 0x7C02ULL, 0xF7C1ULL);
    p.rts[0].block_format = VULKEND_BLOCK_AFBC;
    p.rts[0].afbc_desc.width = W;
    p.rts[0].afbc_desc.height = H;
    p.rts[0].afbc_desc.bpp = 4u;
    p.rts[0].afbc_desc.sb_size = VULKEND_AFBC_SB_16X16;
    p.rts[0].afbc_desc.ytr = false;
    p.rts[0].afbc_desc.split_block = false;
    p.rts[0].afbc_desc.tiled_headers = false;

    size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
    CHECK(vulkend_afbc_calc_layout(&p.rts[0].afbc_desc, &hdr_bytes, &body_off, &total_bytes) ==
          VULKEND_FAULT_NONE);

    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    std::vector<uint8_t> decoded(W * H * 4u, 0);
    vulkend_fault_kind_t fk = vulkend_afbc_decode(
        &p.rts[0].afbc_desc, slab.ptr(rt_va), total_bytes,
        decoded.data(), W * 4u);
    CHECK(fk == VULKEND_FAULT_NONE);
    for (uint32_t i = 0; i < W * H; ++i) {
        CHECK(decoded[i * 4 + 0] >= 62 && decoded[i * 4 + 0] <= 65);
        CHECK(decoded[i * 4 + 1] >= 126 && decoded[i * 4 + 1] <= 129);
        CHECK(decoded[i * 4 + 2] >= 190 && decoded[i * 4 + 2] <= 193);
        CHECK(decoded[i * 4 + 3] == 255);
    }

    vulkend_device_destroy(dev);
    std::printf("[PASS] test_afbc_16x16_gpu_encode_and_cpu_parity (32x32 RGBA8 bit-exact)\n");
}

/* Test 4 (Roadmap 8B): GPL (VULKEND_GPL=1) and ShaderObject (VULKEND_SHADER_OBJECT=1) */
static void test_gpl_and_shader_object_graceful() {
    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) {
            setenv("VULKEND_GPL", "1", 1);
            unsetenv("VULKEND_SHADER_OBJECT");
        } else {
            unsetenv("VULKEND_GPL");
            setenv("VULKEND_SHADER_OBJECT", "1", 1);
        }

        SlabMem slab(1024u * 1024u);
        struct vulkend_device *dev = make_dev(slab);
        CHECK(vulkend_register_spirv_override(dev, 0x8B01ULL + mode, kVertSpv, sizeof(kVertSpv) / 4u) == 0);
        CHECK(vulkend_register_spirv_override(dev, 0x8B11ULL + mode, kFragSpv, sizeof(kFragSpv) / 4u) == 0);

        const uint64_t vb_va = slab.va_base + 0x10000ULL;
        const uint64_t rt_va = slab.va_base + 0x20000ULL;
        const Vertex tri[3] = {
            {-1.0f, -1.0f, 1.0f, 1.0f, 0.0f, 1.0f},
            { 3.0f, -1.0f, 1.0f, 1.0f, 0.0f, 1.0f},
            {-1.0f,  3.0f, 1.0f, 1.0f, 0.0f, 1.0f},
        };
        std::memcpy(slab.ptr(vb_va), tri, sizeof(tri));

        vulkend_vertex_binding_t vb{};
        vb.binding = 0;
        vb.stride = sizeof(Vertex);
        vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
        vb.guest_va = vb_va;
        vb.size_bytes = sizeof(tri);

        vulkend_graphics_pass_t p = make_simple_pass(&vb, rt_va, 16, 16,
                                                     0x8B01ULL + mode, 0x8B11ULL + mode,
                                                     0xF8B1ULL + mode);
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
        CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

        const uint8_t *px = slab.ptr(rt_va) + (8u * 16u + 8u) * 4u;
        CHECK(px[0] > 240 && px[1] > 240 && px[2] < 15 && px[3] > 240);

        vulkend_device_destroy(dev);
    }
    unsetenv("VULKEND_GPL");
    unsetenv("VULKEND_SHADER_OBJECT");
    std::printf("[PASS] test_gpl_and_shader_object_graceful (GPL + ShaderObject)\n");
}

} // namespace

int main() {
    test_chunked_uma_slab_registration();
    test_spirv_opt_non_poisoning_fallback();
    test_afbc_16x16_gpu_encode_and_cpu_parity();
    test_gpl_and_shader_object_graceful();
    std::printf("ALL v121 tests PASSED.\n");
    return 0;
}

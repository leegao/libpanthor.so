#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

/* Validated Vulkan 1.3 SPIR-V: out[gid.x] = in[gid.x] + fau[70] */
static const uint32_t kSpvAddFau70[] = {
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

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x20000000ULL;
    uint64_t bo_gen = 1u;
    bool bo_no_mmap = true;

    explicit SlabMem(size_t sz) : size(sz) {
        void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(p != MAP_FAILED);
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, sz);
    }
    ~SlabMem() {
        if (base) munmap(base, size);
    }

    uint8_t *ptr_at(uint64_t va) {
        CHECK(va >= va_base && va < va_base + size);
        return base + (va - va_base);
    }
};

static bool slab_lookup_page(void *user, uint32_t /*as_nr*/, uint64_t vpn,
                             vulkend_page_info_t *out) {
    auto *m = static_cast<SlabMem *>(user);
    const uint64_t va = vpn << 12;
    if (va < m->va_base || va >= m->va_base + m->size) {
        out->valid = false;
        out->fault_level = 3;
        return false;
    }
    out->valid = true;
    out->host_ptr = m->base + (va - m->va_base);
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out->phys_addr = va;
    out->fault_level = 0;
    return true;
}

static bool slab_lookup_range(void *user, uint32_t /*as_nr*/, uint64_t va, size_t len,
                              void **out_host_ptr, uint32_t *out_perms) {
    auto *m = static_cast<SlabMem *>(user);
    if (va < m->va_base || va + len > m->va_base + m->size) return false;
    if (out_host_ptr) *out_host_ptr = m->base + (va - m->va_base);
    if (out_perms) *out_perms = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static bool slab_lookup_bo_gen(void *user, uint32_t /*as_nr*/, uint64_t /*va*/, size_t /*len*/,
                               uint64_t *out_gen, bool *out_no_mmap) {
    auto *m = static_cast<SlabMem *>(user);
    if (out_gen) *out_gen = m->bo_gen;
    if (out_no_mmap) *out_no_mmap = m->bo_no_mmap;
    return true;
}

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
    } else if (req->stage == VULKEND_STAGE_COMPUTE) {
        src = kSpvAddFau70;
        words = sizeof(kSpvAddFau70) / sizeof(kSpvAddFau70[0]);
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

static struct vulkend_device *create_test_dev(SlabMem *mem, bool with_bo_gen) {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    if (with_bo_gen) {
        cfg.mem_ops.lookup_bo_gen = slab_lookup_bo_gen;
    }
    cfg.mem_ctx = mem;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v130";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    return dev;
}

struct Vertex {
    float x, y;
    float r, g, b, a;
};

static vulkend_graphics_pass_t make_quad_pass(uint64_t rt_va, uint64_t vb_va, uint32_t w, uint32_t h,
                                              VkAttachmentLoadOp load_op,
                                              vulkend_vertex_binding_t *vb_out,
                                              vulkend_vertex_attr_t attrs_out[2]) {
    static const uint8_t kVsTag[16] = {30, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    static const uint8_t kFsTag[16] = {30, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35};
    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0;
    pass.width = w;
    pass.height = h;
    pass.sample_count = 1u;
    pass.vs_code = kVsTag;
    pass.vs_code_bytes = sizeof(kVsTag);
    pass.fs_code = kFsTag;
    pass.fs_code_bytes = sizeof(kFsTag);

    pass.rt_count = 1;
    pass.rts[0].guest_va = rt_va;
    pass.rts[0].mali_format = 187u; /* RGBA8_UNORM */
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].row_stride = w * 4u;
    pass.rts[0].load_op = load_op;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[3] = 1.0f;
    pass.rts[0].write_mask = 0xFu;

    pass.viewport = {0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
    pass.scissor = {{0, 0}, {w, h}};

    *vb_out = {};
    vb_out->binding = 0;
    vb_out->stride = sizeof(Vertex);
    vb_out->guest_va = vb_va;
    vb_out->size_bytes = 6u * sizeof(Vertex);
    pass.vertex_bindings = vb_out;
    pass.vertex_binding_count = 1;

    attrs_out[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    attrs_out[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};
    pass.vertex_attrs = attrs_out;
    pass.vertex_attr_count = 2;

    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.vertex_count = 6;
    pass.instance_count = 1;
    pass.cull_mode = VK_CULL_MODE_NONE;
    pass.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    return pass;
}

static void test_targeted_flush_va_range() {
    std::printf("Test 1: targeted flush_va_range skips unrelated dirty surfaces...\n");
    setenv("VULKEND_LAZY_D2H", "1", 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);

    SlabMem mem(4u * 1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&mem, false);

    const uint32_t kW = 32, kH = 32;
    const uint64_t kRtAVa = mem.va_base + 0x10000ULL;
    const uint64_t kVbVa = mem.va_base + 0x18000ULL;
    const uint64_t kUnrelatedVa = mem.va_base + 0x80000ULL;
    const size_t kRtBytes = static_cast<size_t>(kW) * kH * 4u;
    std::memset(mem.ptr_at(kRtAVa), 0, kRtBytes);

    static const Vertex kRedQuad[6] = {
        {-1.f, -1.f, 1.f, 0.f, 0.f, 1.f},
        { 1.f, -1.f, 1.f, 0.f, 0.f, 1.f},
        { 1.f,  1.f, 1.f, 0.f, 0.f, 1.f},
        {-1.f, -1.f, 1.f, 0.f, 0.f, 1.f},
        { 1.f,  1.f, 1.f, 0.f, 0.f, 1.f},
        {-1.f,  1.f, 1.f, 0.f, 0.f, 1.f},
    };
    std::memcpy(mem.ptr_at(kVbVa), kRedQuad, sizeof(kRedQuad));

    vulkend_vertex_binding_t vb{};
    vulkend_vertex_attr_t attrs[2]{};
    auto pass = make_quad_pass(kRtAVa, kVbVa, kW, kH, VK_ATTACHMENT_LOAD_OP_CLEAR, &vb, attrs);
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

    /* Unrelated VA range flush must NOT read back dirty RT A into guest RAM. */
    CHECK(vulkend_flush_va_range(dev, 0u, kUnrelatedVa, 4096u) == 0);
    const uint8_t *rt_px = mem.ptr_at(kRtAVa);
    CHECK(rt_px[0] == 0u && rt_px[3] == 0u);

    /* Overlapping VA range flush MUST read back RT A (red pixel). */
    CHECK(vulkend_flush_va_range(dev, 0u, kRtAVa, kRtBytes) == 0);
    CHECK(rt_px[0] >= 250u && rt_px[1] <= 5u && rt_px[2] <= 5u && rt_px[3] >= 250u);

    vulkend_device_destroy(dev);
    std::printf("  PASS\n");
}

static void test_uma_write_epoch_invalidates_bo_gen_under_sync_uma() {
    std::printf("Test 2: uma_write_epoch invalidates stale bo_gen after GPU write (VULKEND_ASYNC_UMA_WRITES=0)...\n");
    setenv("VULKEND_LAZY_D2H", "1", 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "0", 1);
    setenv("VULKEND_BO_GEN", "1", 1);

    SlabMem mem(4u * 1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&mem, true);

    const uint32_t kW = 16, kH = 16;
    const uint64_t kRtVa = mem.va_base + 0x20000ULL;
    const uint64_t kVbVa = mem.va_base + 0x28000ULL;
    const size_t kRtBytes = static_cast<size_t>(kW) * kH * 4u;
    uint8_t *rt_px = mem.ptr_at(kRtVa);
    for (size_t i = 0; i < kRtBytes; i += 4u) {
        rt_px[i + 0] = 0u;
        rt_px[i + 1] = 0u;
        rt_px[i + 2] = 255u;
        rt_px[i + 3] = 255u;
    }

    static const Vertex kEmptyQuad[6] = {};
    std::memcpy(mem.ptr_at(kVbVa), kEmptyQuad, sizeof(kEmptyQuad));

    vulkend_vertex_binding_t vb{};
    vulkend_vertex_attr_t attrs[2]{};
    auto pass = make_quad_pass(kRtVa, kVbVa, kW, kH, VK_ATTACHMENT_LOAD_OP_LOAD, &vb, attrs);
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
    CHECK(rt_px[2] >= 250u && rt_px[1] <= 5u);

    /* Run a CS compute job so uma_write_epoch_ increments while bo_gen stays constant (=1). */
    const uint64_t kCsBinVa = mem.va_base + 0x40000ULL;
    const uint64_t kCsSpdVa = mem.va_base + 0x41000ULL;
    const uint64_t kCsFauVa = mem.va_base + 0x42000ULL;
    const uint64_t kCsTblVa = mem.va_base + 0x43000ULL;
    const uint64_t kCsSrdtVa = mem.va_base + 0x44000ULL;
    const uint64_t kInVa = mem.va_base + 0x45000ULL;
    const uint64_t kOutVa = mem.va_base + 0x46000ULL;

    uint64_t cs_code[2] = {0x0000000000000011ULL, (0xFULL << 59) | 1ULL};
    std::memcpy(mem.ptr_at(kCsBinVa), cs_code, sizeof(cs_code));
    uint64_t cs_hash = vulkend_hash_code(cs_code, sizeof(cs_code));
    CHECK(vulkend_register_spirv_override(dev, cs_hash, kSpvAddFau70,
                                          sizeof(kSpvAddFau70) / sizeof(uint32_t)) == 0);

    uint32_t spd[8] = {};
    spd[0] = 8u | (1u << 4);
    spd[2] = static_cast<uint32_t>(kCsBinVa);
    spd[3] = static_cast<uint32_t>(kCsBinVa >> 32);
    std::memcpy(mem.ptr_at(kCsSpdVa), spd, sizeof(spd));

    uint32_t fau[80] = {};
    fau[70] = 32u;
    std::memcpy(mem.ptr_at(kCsFauVa), fau, sizeof(fau));

    uint32_t *in_buf = reinterpret_cast<uint32_t *>(mem.ptr_at(kInVa));
    in_buf[0] = 10u;

    uint32_t bufs[16] = {};
    bufs[0] = 9u | (1u << 4);
    bufs[1] = 64u;
    bufs[2] = static_cast<uint32_t>(kInVa);
    bufs[3] = static_cast<uint32_t>(kInVa >> 32);
    bufs[8] = 9u | (1u << 4);
    bufs[9] = 64u;
    bufs[10] = static_cast<uint32_t>(kOutVa);
    bufs[11] = static_cast<uint32_t>(kOutVa >> 32);
    std::memcpy(mem.ptr_at(kCsTblVa), bufs, sizeof(bufs));

    uint32_t srdt[4] = {};
    srdt[0] = static_cast<uint32_t>(kCsTblVa);
    srdt[1] = (static_cast<uint32_t>(kCsTblVa >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[2] = sizeof(bufs);
    std::memcpy(mem.ptr_at(kCsSrdtVa), srdt, sizeof(srdt));

    uint32_t cs_regs[96] = {};
    cs_regs[32] = 1u;
    cs_regs[33] = 1u;
    cs_regs[34] = 1u;
    cs_regs[40] = static_cast<uint32_t>(kCsSpdVa);
    cs_regs[41] = static_cast<uint32_t>(kCsSpdVa >> 32);
    cs_regs[44] = static_cast<uint32_t>(kCsFauVa);
    cs_regs[45] = static_cast<uint32_t>(kCsFauVa >> 32);
    cs_regs[46] = static_cast<uint32_t>(kCsSrdtVa);
    cs_regs[47] = static_cast<uint32_t>(kCsSrdtVa >> 32);
    cs_regs[48] = 128u;
    cs_regs[49] = 1u;
    CHECK(vulkend_exec_cs_compute(dev, 0u, 0x04u, cs_regs, 96u) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

    /* Simulate GPU UMA write changing RT guest RAM to GREEN WITHOUT bumping bo_gen. */
    for (size_t i = 0; i < kRtBytes; i += 4u) {
        rt_px[i + 0] = 0u;
        rt_px[i + 1] = 255u;
        rt_px[i + 2] = 0u;
        rt_px[i + 3] = 255u;
    }

    /* Next LOAD_OP_LOAD pass MUST NOT false-hit stale blue via bo_gen=1! */
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
    CHECK(rt_px[1] >= 250u && rt_px[2] <= 5u);

    vulkend_device_destroy(dev);
    std::printf("  PASS\n");
}

static void test_bda_table_reuse_with_tex_or_attr_and_80b_fault_fb() {
    std::printf("Test 3: BDA table reuse with uses_bda_tex_or_attr=true & 80B fault_fb...\n");
    setenv("VULKEND_LAZY_D2H", "1", 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    setenv("VULKEND_PERSISTENT_GPU_PT", "1", 1);

    SlabMem mem(4u * 1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&mem, false);

    const uint32_t kW = 16, kH = 16;
    const uint64_t kRtVa = mem.va_base + 0x50000ULL;
    const uint64_t kVbVa = mem.va_base + 0x58000ULL;
    static const Vertex kGreenQuad[6] = {
        {-1.f, -1.f, 0.f, 1.f, 0.f, 1.f},
        { 1.f, -1.f, 0.f, 1.f, 0.f, 1.f},
        { 1.f,  1.f, 0.f, 1.f, 0.f, 1.f},
        {-1.f, -1.f, 0.f, 1.f, 0.f, 1.f},
        { 1.f,  1.f, 0.f, 1.f, 0.f, 1.f},
        {-1.f,  1.f, 0.f, 1.f, 0.f, 1.f},
    };
    std::memcpy(mem.ptr_at(kVbVa), kGreenQuad, sizeof(kGreenQuad));

    vulkend_vertex_binding_t vb{};
    vulkend_vertex_attr_t attrs[2]{};
    auto pass = make_quad_pass(kRtVa, kVbVa, kW, kH, VK_ATTACHMENT_LOAD_OP_CLEAR, &vb, attrs);
    pass.vs_use_bda_attr = true;
    /* 3 consecutive draws in one batch should reuse the 771 KiB BDA+tex/attr table on draws 2 & 3. */
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    const uint8_t *rt_px = mem.ptr_at(kRtVa);
    CHECK(rt_px[0] <= 5u && rt_px[1] >= 250u && rt_px[2] <= 5u && rt_px[3] >= 250u);

    vulkend_device_destroy(dev);
    std::printf("  PASS\n");
}

} // namespace

int main() {
    test_targeted_flush_va_range();
    test_uma_write_epoch_invalidates_bo_gen_under_sync_uma();
    test_bda_table_reuse_with_tex_or_attr_and_80b_fault_fb();
    std::printf("ALL test_vulkend_v130 CHECKS PASSED\n");
    return 0;
}

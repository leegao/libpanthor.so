#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

/* Compute shader: out[gid.x] = in[gid.x] + fau[70] */
static const uint32_t kCompCopySpv[] = {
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

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x10000000ULL;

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
    const uint64_t off = va - m->va_base;
    out->valid = true;
    out->host_ptr = m->base + off;
    out->phys_addr = 0x80000000ULL + off;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static bool slab_lookup_range(void *user, uint32_t /*as_nr*/, uint64_t va, size_t len,
                              void **out_host_ptr, uint32_t *out_perm) {
    auto *m = static_cast<SlabMem *>(user);
    if (va < m->va_base || va + len > m->va_base + m->size) return false;
    if (out_host_ptr) *out_host_ptr = m->base + (va - m->va_base);
    if (out_perm) *out_perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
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
        src = kCompCopySpv;
        words = sizeof(kCompCopySpv) / sizeof(kCompCopySpv[0]);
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

static struct vulkend_device *create_test_dev(SlabMem *mem) {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ctx = mem;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    (void)vulkend_register_phys_slab(dev, mem->base, mem->size, 0x80000000ULL);
    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v125";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    return dev;
}

/* Test 1: RAM-staged vulkend_mem_bda_fill_hash_table_ex + vulkend_mem_bda_get_gen. */
static void test_bda_hash_table_cached_build_and_gen() {
    SlabMem mem_buf(256u * 1024u);
    vulkend_mem_ops_t ops{};
    ops.lookup_page = slab_lookup_page;
    ops.lookup_range = slab_lookup_range;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &mem_buf);
    CHECK(mem != nullptr);

    const uint64_t g0 = vulkend_mem_bda_get_gen(mem);
    for (uint32_t i = 0; i < 16u; ++i) {
        const uint64_t gva = mem_buf.va_base + static_cast<uint64_t>(i) * 4096ULL;
        const uint64_t hbda = 0xDEAD00000000ULL + static_cast<uint64_t>(i) * 4096ULL;
        CHECK(vulkend_mem_bda_register(mem, 0u, gva, 4096u, hbda, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
    }
    const uint64_t g1 = vulkend_mem_bda_get_gen(mem);
    CHECK(g1 > g0);

    std::vector<vulkend_bda_hash_slot_t> t1(VULKEND_BDA_HASH_SLOTS);
    std::vector<vulkend_bda_hash_slot_t> t2(VULKEND_BDA_HASH_SLOTS);
    uint32_t ov1 = 99u, ov2 = 99u;
    const uint32_t n1 = vulkend_mem_bda_fill_hash_table_ex(mem, 0u, t1.data(), VULKEND_BDA_HASH_SLOTS, &ov1);
    const uint32_t n2 = vulkend_mem_bda_fill_hash_table_ex(mem, 0u, t2.data(), VULKEND_BDA_HASH_SLOTS, &ov2);
    CHECK(n1 == 16u && ov1 == 0u);
    CHECK(n2 == 16u && ov2 == 0u);
    CHECK(std::memcmp(t1.data(), t2.data(), t1.size() * sizeof(vulkend_bda_hash_slot_t)) == 0);

    for (uint32_t i = 0; i < 16u; ++i) {
        const uint64_t gva = mem_buf.va_base + static_cast<uint64_t>(i) * 4096ULL + 0x123ULL;
        const uint64_t expected = 0xDEAD00000000ULL + static_cast<uint64_t>(i) * 4096ULL + 0x123ULL;
        CHECK(vulkend_mem_bda_lookup_hash_table(t1.data(), VULKEND_BDA_HASH_SLOTS, gva) == expected);
    }

    vulkend_mem_bda_clear_as(mem, 0u);
    CHECK(vulkend_mem_bda_get_gen(mem) > g1);
    const uint32_t n3 = vulkend_mem_bda_fill_hash_table_ex(mem, 0u, t1.data(), VULKEND_BDA_HASH_SLOTS, &ov1);
    CHECK(n3 == 0u && ov1 == 0u);
    CHECK(vulkend_mem_bda_lookup_hash_table(t1.data(), VULKEND_BDA_HASH_SLOTS, mem_buf.va_base) == 0ULL);

    vulkend_mem_destroy(mem);
    std::fprintf(stderr, "[test_vulkend_v125] PASS: test_bda_hash_table_cached_build_and_gen\n");
}

/* Test 2: G2G BDA copy for comp_ovlp_tex + async UMA write submission + flush_va_range sync. */
static void run_g2g_and_async_uma_case(bool enable_g2g) {
    setenv("VULKEND_COMP_G2G_BDA", enable_g2g ? "1" : "0", 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);

    SlabMem mem(4u * 1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&mem);

    const uint64_t vb_va = mem.va_base + 0x10000u;
    const uint64_t rt_va = mem.va_base + 0x100000u;
    const uint64_t dst_va = mem.va_base + 0x120000u;
    const uint64_t fau_va = mem.va_base + 0x30000u;
    const uint64_t srt_va = mem.va_base + 0x31000u;
    const uint64_t rtd_va = mem.va_base + 0x31800u;
    const uint64_t spd_va = mem.va_base + 0x32000u;
    const uint64_t cs_code_va = mem.va_base + 0x33000u;

    /* Full-screen green triangle: RGBA8 = (0, 255, 0, 255) = 0xFF00FF00u */
    const float verts[18] = {
        -1.0f, -1.0f,  0.0f, 1.0f, 0.0f, 1.0f,
         3.0f, -1.0f,  0.0f, 1.0f, 0.0f, 1.0f,
        -1.0f,  3.0f,  0.0f, 1.0f, 0.0f, 1.0f,
    };
    std::memcpy(mem.ptr_at(vb_va), verts, sizeof(verts));

    static const uint8_t kVsTag[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    static const uint8_t kFsTag[16] = {21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36};
    static const uint8_t kCsTag[16] = {41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56};
    std::memcpy(mem.ptr_at(cs_code_va), kCsTag, sizeof(kCsTag));

    /* Strided linear color RT: width=12 (48B), height=8, row_stride=64B (total 512B). */
    const uint32_t w = 12u, h = 8u, stride = 64u;
    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.stride = 24u;
    vbind.guest_va = vb_va;
    vbind.size_bytes = sizeof(verts);
    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = w;
    pass.height = h;
    pass.sample_count = 1u;
    pass.rt_count = 1u;
    pass.rts[0].guest_va = rt_va;
    pass.rts[0].mali_format = 187u;
    pass.rts[0].row_stride = stride;
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[3] = 1.0f;
    pass.rts[0].write_mask = 0xFu;
    pass.viewport = {0.f, 0.f, static_cast<float>(w), static_cast<float>(h), 0.f, 1.f};
    pass.scissor = {{0, 0}, {w, h}};
    pass.vs_code = kVsTag;
    pass.vs_code_bytes = sizeof(kVsTag);
    pass.vs_code_hash = vulkend_hash_code(kVsTag, sizeof(kVsTag));
    pass.fs_code = kFsTag;
    pass.fs_code_bytes = sizeof(kFsTag);
    pass.fs_code_hash = vulkend_hash_code(kFsTag, sizeof(kFsTag));
    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.vertex_binding_count = 1u;
    pass.vertex_bindings = &vbind;
    pass.vertex_attr_count = 2u;
    pass.vertex_attrs = vattrs;
    pass.vertex_count = 3u;
    pass.instance_count = 1u;

    /* Draw green into resident RT0 (stays dirty on GPU, no flush yet). */
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);

    /* Dispatch compute shader reading rt_va (overlaps dirty RT0!) and copying 128 u32 words to dst_va. */
    uint32_t *srt = reinterpret_cast<uint32_t *>(mem.ptr_at(srt_va));
    srt[0] = 9u | (1u << 4);
    srt[1] = 4096u;
    srt[2] = static_cast<uint32_t>(rt_va & 0xFFFFFFFFu);
    srt[3] = static_cast<uint32_t>(rt_va >> 32);
    srt[8] = 9u | (1u << 4);
    srt[9] = 4096u;
    srt[10] = static_cast<uint32_t>(dst_va & 0xFFFFFFFFu);
    srt[11] = static_cast<uint32_t>(dst_va >> 32);

    uint32_t *rtd = reinterpret_cast<uint32_t *>(mem.ptr_at(rtd_va));
    rtd[0] = static_cast<uint32_t>(srt_va & 0xFFFFFFFFu);
    rtd[1] = (static_cast<uint32_t>(srt_va >> 32) & 0xFFFFFFu) | (1u << 24);
    rtd[2] = 64u;

    uint32_t *spd = reinterpret_cast<uint32_t *>(mem.ptr_at(spd_va));
    spd[0] = 8u | (1u << 4);
    spd[1] = 64u;
    spd[2] = static_cast<uint32_t>(cs_code_va & 0xFFFFFFFFu);
    spd[3] = static_cast<uint32_t>(cs_code_va >> 32);

    uint32_t vregs[96] = {};
    vregs[32] = 128u; vregs[33] = 1u; vregs[34] = 1u;
    vregs[36] = 1u;   vregs[37] = 1u; vregs[38] = 1u;
    vregs[40] = static_cast<uint32_t>(spd_va & 0xFFFFFFFFu);
    vregs[41] = static_cast<uint32_t>(spd_va >> 32);
    vregs[44] = static_cast<uint32_t>(fau_va & 0xFFFFFFFFu);
    vregs[45] = static_cast<uint32_t>(fau_va >> 32);
    vregs[46] = static_cast<uint32_t>(rtd_va & 0xFFFFFFFFu);
    vregs[47] = static_cast<uint32_t>(rtd_va >> 32);
    vregs[48] = 128u;
    vregs[49] = 1u;
    CHECK(vulkend_on_csf_gpu_run(dev, 0u, 0x04u, vregs, 96u) == 0);

    /* Submit asynchronously (UMA BDA writes allowed async) and synchronize via flush_va_range. */
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);
    CHECK(vulkend_flush_va_range(dev, 0u, dst_va, 4096u) == 0);

    /* Both rt_va (copied via G2G or fallback) and dst_va (written by compute) must have green pixels. */
    const uint8_t *rt_px = mem.ptr_at(rt_va) + 4u * stride + 5u * 4u;
    const uint8_t *dst_px = mem.ptr_at(dst_va) + 4u * stride + 5u * 4u;
    CHECK(rt_px[0] == 0u && rt_px[1] == 255u && rt_px[2] == 0u && rt_px[3] == 255u);
    CHECK(dst_px[0] == 0u && dst_px[1] == 255u && dst_px[2] == 0u && dst_px[3] == 255u);

    vulkend_device_destroy(dev);
    std::fprintf(stderr, "[test_vulkend_v125] PASS: run_g2g_and_async_uma_case(g2g=%d)\n", enable_g2g ? 1 : 0);
}

/* Test 3: Per-batch BDA hash table reuse across repeated graphics draws in one batch. */
static void test_per_batch_bda_table_reuse() {
    SlabMem mem(2u * 1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&mem);

    const uint64_t vb_va = mem.va_base + 0x10000u;
    const uint64_t rt_va = mem.va_base + 0x100000u;
    const float verts[18] = {
        -1.0f, -1.0f,  0.0f, 0.0f, 1.0f, 1.0f,
         3.0f, -1.0f,  0.0f, 0.0f, 1.0f, 1.0f,
        -1.0f,  3.0f,  0.0f, 0.0f, 1.0f, 1.0f,
    };
    std::memcpy(mem.ptr_at(vb_va), verts, sizeof(verts));

    static const uint8_t kVsTag[16] = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26};
    static const uint8_t kFsTag[16] = {31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46};

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.stride = 24u;
    vbind.guest_va = vb_va;
    vbind.size_bytes = sizeof(verts);
    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = 16u;
    pass.height = 16u;
    pass.sample_count = 1u;
    pass.rt_count = 1u;
    pass.rts[0].guest_va = rt_va;
    pass.rts[0].mali_format = 187u;
    pass.rts[0].row_stride = 64u;
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[3] = 1.0f;
    pass.rts[0].write_mask = 0xFu;
    pass.viewport = {0.f, 0.f, 16.f, 16.f, 0.f, 1.f};
    pass.scissor = {{0, 0}, {16u, 16u}};
    pass.vs_code = kVsTag;
    pass.vs_code_bytes = sizeof(kVsTag);
    pass.vs_code_hash = vulkend_hash_code(kVsTag, sizeof(kVsTag));
    pass.fs_code = kFsTag;
    pass.fs_code_bytes = sizeof(kFsTag);
    pass.fs_code_hash = vulkend_hash_code(kFsTag, sizeof(kFsTag));
    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.vertex_binding_count = 1u;
    pass.vertex_bindings = &vbind;
    pass.vertex_attr_count = 2u;
    pass.vertex_attrs = vattrs;
    pass.vertex_count = 3u;
    pass.instance_count = 1u;

    for (int i = 0; i < 4; ++i) {
        pass.rts[0].load_op = (i == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    }
    CHECK(vulkend_flush_pending(dev) == 0);

    const uint8_t *px = mem.ptr_at(rt_va) + (8u * 16u + 8u) * 4u;
    CHECK(px[0] == 0u && px[1] == 0u && px[2] == 255u && px[3] == 255u);

    vulkend_device_destroy(dev);
    std::fprintf(stderr, "[test_vulkend_v125] PASS: test_per_batch_bda_table_reuse\n");
}

}  // namespace

int main() {
    test_bda_hash_table_cached_build_and_gen();
    run_g2g_and_async_uma_case(true);
    run_g2g_and_async_uma_case(false);
    test_per_batch_bda_table_reuse();
    return 0;
}

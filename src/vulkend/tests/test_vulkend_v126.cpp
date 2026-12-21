#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"
#include "../src/runtime/vulkend_write_watch.h"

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
    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v126";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    return dev;
}

static void test_write_watch_unarm_and_capacity() {
    vulkend::rt::WriteWatchManager ww;
    ww.set_mode(vulkend::rt::WriteWatchMode::kAuto);
    ww.set_enabled(true);

    const size_t ps = 4096u;
    void *region = mmap(nullptr, ps * 4u, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(region != MAP_FAILED);
    std::memset(region, 0, ps * 4u);

    /* 10 consecutive D2H writeback cycles: unarm -> write -> re-arm must never
     * trigger a fault or false DYNAMIC promotion. */
    for (uint64_t frame = 1u; frame <= 10u; ++frame) {
        uint64_t gen = 0u;
        CHECK(ww.arm_region(region, ps * 4u, frame, &gen));
        CHECK(ww.is_clean(region, ps * 4u, gen));
        ww.unarm_region(region, ps * 4u);
        CHECK(!ww.is_clean(region, ps * 4u, gen));
        static_cast<volatile uint32_t *>(region)[0] = static_cast<uint32_t>(frame);
    }
    CHECK(!ww.is_dynamic(region, ps * 4u));
    CHECK(ww.dynamic_promotions() == 0u);

    /* Real guest CPU writes while armed must trip is_clean() and promote DYNAMIC
     * after >= 2 faults within 4 frames. */
    uint64_t gen1 = 0u;
    CHECK(ww.arm_region(region, ps * 4u, 20u, &gen1));
    CHECK(ww.is_clean(region, ps * 4u, gen1));
    static_cast<volatile uint32_t *>(region)[1] = 0x11223344u;
    CHECK(!ww.is_clean(region, ps * 4u, gen1));

    uint64_t gen2 = 0u;
    CHECK(ww.arm_region(region, ps * 4u, 21u, &gen2));
    static_cast<volatile uint32_t *>(region)[2] = 0x55667788u;
    CHECK(!ww.is_clean(region, ps * 4u, gen2));

    uint64_t gen3 = 0u;
    CHECK(!ww.arm_region(region, ps * 4u, 22u, &gen3));
    CHECK(ww.is_dynamic(region, ps * 4u));
    CHECK(ww.dynamic_promotions() >= 1u);

    ww.unarm_region(region, ps * 4u);
    munmap(region, ps * 4u);

    /* Capacity test: > 256 concurrent watch slots (300 pages). */
    const size_t kNumPages = 300u;
    void *bulk = mmap(nullptr, ps * kNumPages, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(bulk != MAP_FAILED);
    std::memset(bulk, 0, ps * kNumPages);
    std::vector<uint64_t> gens(kNumPages, 0u);
    for (size_t i = 0; i < kNumPages; ++i) {
        void *p = static_cast<uint8_t *>(bulk) + i * ps;
        CHECK(ww.arm_region(p, ps, 1u, &gens[i]));
        CHECK(ww.is_clean(p, ps, gens[i]));
    }
    ww.unarm_all();
    munmap(bulk, ps * kNumPages);
    std::fprintf(stderr, "[test_vulkend_v126] PASS: test_write_watch_unarm_and_capacity (mode=%d)\n",
                 static_cast<int>(ww.active_mode()));
}

static void test_rt_preload_write_watch_and_srdt_cache() {
    setenv("VULKEND_WRITE_WATCH", "1", 1);
    setenv("VULKEND_SRDT_CACHE", "1", 1);
    setenv("VULKEND_PROFILE", "1", 1);

    SlabMem mem(2u * 1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&mem);

    const uint32_t kW = 64u, kH = 64u;
    const uint64_t kRtVa = mem.va_base + 0x100000u;    /* 16 KiB, page-aligned */
    const uint64_t kVbVa = mem.va_base + 0x10000u;
    const uint64_t kSrdtVa = mem.va_base + 0x20000u;
    const uint64_t kBufTblVa = mem.va_base + 0x21000u;
    const uint64_t kSsbo1Va = mem.va_base + 0x30000u;
    const uint64_t kSsbo2Va = mem.va_base + 0x34000u;

    /* Small green triangle in bottom-right corner [0.5..1.0, 0.5..1.0],
     * leaving pixel (0, 0) untouched by the rasterizer. */
    const float verts[18] = {
        0.5f, 0.5f, 0.0f, 1.0f, 0.0f, 1.0f,
        1.0f, 0.5f, 0.0f, 1.0f, 0.0f, 1.0f,
        0.5f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f,
    };
    std::memcpy(mem.ptr_at(kVbVa), verts, sizeof(verts));

    static const uint8_t kVsTag[16] = {10, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    static const uint8_t kFsTag[16] = {20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36};

    /* Valid Valhall v11 Resource Table Descriptor pointing to kBufTblVa (size 64 bytes). */
    uint32_t *rtd = reinterpret_cast<uint32_t *>(mem.ptr_at(kSrdtVa));
    rtd[0] = static_cast<uint32_t>(kBufTblVa & 0xFFFFFFFFu);
    rtd[1] = (static_cast<uint32_t>(kBufTblVa >> 32) & 0xFFFFFFu) | (1u << 24);
    rtd[2] = 64u;

    auto write_buf_desc = [&](uint64_t buf_va) {
        uint32_t *bd = reinterpret_cast<uint32_t *>(mem.ptr_at(kBufTblVa));
        bd[0] = 9u | (1u << 4);
        bd[1] = 4096u;
        bd[2] = static_cast<uint32_t>(buf_va & 0xFFFFFFFFu);
        bd[3] = static_cast<uint32_t>(buf_va >> 32);
    };
    write_buf_desc(kSsbo1Va);

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.stride = 24u;
    vbind.guest_va = kVbVa;
    vbind.size_bytes = sizeof(verts);
    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    auto make_pass = [&](VkAttachmentLoadOp load_op, float cr, float cg, float cb) {
        vulkend_graphics_pass_t p{};
        p.as_nr = 0u;
        p.width = kW;
        p.height = kH;
        p.sample_count = 1u;
        p.rt_count = 1u;
        p.rts[0].guest_va = kRtVa;
        p.rts[0].mali_format = 187u;
        p.rts[0].row_stride = kW * 4u;
        p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        p.rts[0].load_op = load_op;
        p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        p.rts[0].clear_color[0] = cr;
        p.rts[0].clear_color[1] = cg;
        p.rts[0].clear_color[2] = cb;
        p.rts[0].clear_color[3] = 1.0f;
        p.rts[0].write_mask = 0xFu;
        p.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
        p.scissor = {{0, 0}, {kW, kH}};
        p.vs_code = kVsTag;
        p.vs_code_bytes = sizeof(kVsTag);
        p.vs_code_hash = vulkend_hash_code(kVsTag, sizeof(kVsTag));
        p.fs_code = kFsTag;
        p.fs_code_bytes = sizeof(kFsTag);
        p.fs_code_hash = vulkend_hash_code(kFsTag, sizeof(kFsTag));
        p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        p.vertex_binding_count = 1u;
        p.vertex_bindings = &vbind;
        p.vertex_attr_count = 2u;
        p.vertex_attrs = vattrs;
        p.vertex_count = 3u;
        p.instance_count = 1u;
        p.fs_srdt_va = kSrdtVa;
        p.fs_srt_table_count = 1u;
        return p;
    };

    uint8_t *rt_host = mem.ptr_at(kRtVa);

    /* Pass 1: CLEAR to red -> flush D2H -> arms write-watch on RT + populates SRDT cache. */
    vulkend_graphics_pass_t p1 = make_pass(VK_ATTACHMENT_LOAD_OP_CLEAR, 1.0f, 0.0f, 0.0f);
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);
    CHECK(rt_host[0] == 255u && rt_host[1] == 0u && rt_host[2] == 0u && rt_host[3] == 255u);

    /* Pass 2 & Pass 3: LOAD_OP_LOAD with unchanged RT + unchanged SRDT.
     * Exercises O(1) rt_preload write-watch hits AND SRDT decode cache hits. */
    for (int iter = 0; iter < 2; ++iter) {
        vulkend_graphics_pass_t p_load = make_pass(VK_ATTACHMENT_LOAD_OP_LOAD, 0.0f, 0.0f, 0.0f);
        CHECK(vulkend_exec_graphics(dev, &p_load) == 0);
        CHECK(vulkend_flush_pending(dev) == 0);
        CHECK(rt_host[0] == 255u && rt_host[1] == 0u && rt_host[2] == 0u && rt_host[3] == 255u);
    }

    /* Guest CPU mutates pixel (0, 0) in guest RAM to blue (0, 0, 255, 255)
     * and mutates the SRDT buffer descriptor to point to kSsbo2Va. */
    rt_host[0] = 0u;
    rt_host[1] = 0u;
    rt_host[2] = 255u;
    rt_host[3] = 255u;
    write_buf_desc(kSsbo2Va);

    /* Pass 4: LOAD_OP_LOAD must detect the tripped write-watch, re-upload the mutated RT,
     * invalidate the SRDT cache, and preserve blue at pixel (0, 0). */
    vulkend_graphics_pass_t p4 = make_pass(VK_ATTACHMENT_LOAD_OP_LOAD, 0.0f, 0.0f, 0.0f);
    CHECK(vulkend_exec_graphics(dev, &p4) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);
    CHECK(rt_host[0] == 0u && rt_host[1] == 0u && rt_host[2] == 255u && rt_host[3] == 255u);

    vulkend_device_destroy(dev);
    std::fprintf(stderr, "[test_vulkend_v126] PASS: test_rt_preload_write_watch_and_srdt_cache\n");
}

} // namespace

int main() {
    test_write_watch_unarm_and_capacity();
    test_rt_preload_write_watch_and_srdt_cache();
    return 0;
}

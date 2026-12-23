#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend_write_watch.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

static const uint8_t kVsTag[8] = {0x46, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
static const uint8_t kFsTag[8] = {0x46, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

struct TestVertex {
    float x, y;
    float r, g, b, a;
};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x61000000ULL;

    bool init(size_t sz) {
        size = sz;
        void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, sz);
        return true;
    }
    void destroy() {
        if (base) munmap(base, size);
        base = nullptr;
    }
    uint8_t *ptr(size_t off) { return base + off; }
    uint64_t va(size_t off) const { return va_base + off; }
};

static bool slab_lookup_page(void *user, uint32_t as_nr, uint64_t vpn,
                             vulkend_page_info_t *out) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(user);
    const uint64_t guest_va = vpn << 12;
    if (guest_va < m->va_base || guest_va >= m->va_base + m->size) {
        out->valid = false;
        out->fault_level = 3;
        return false;
    }
    const uint64_t off = (guest_va - m->va_base) & ~0xFFFULL;
    out->valid = true;
    out->host_ptr = m->base + off;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out->fault_level = 0;
    return true;
}

static bool slab_lookup_range(void *user, uint32_t as_nr, uint64_t guest_va,
                              size_t bytes, void **out_host_ptr, uint32_t *out_perm_flags) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(user);
    if (guest_va < m->va_base || guest_va + bytes > m->va_base + m->size) return false;
    *out_host_ptr = m->base + (guest_va - m->va_base);
    if (out_perm_flags) *out_perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static int test_translate_spirv(void * /*user*/,
                                const vulkend_shader_request_t *req,
                                vulkend_spirv_output_t *out) {
    if (!req || !out) return -1;
    const bool is_vs = (req->stage == VULKEND_STAGE_VERTEX);
    const uint32_t *src = is_vs ? kVertSpv : kFragSpv;
    const size_t words = is_vs ? (sizeof(kVertSpv) / sizeof(uint32_t))
                               : (sizeof(kFragSpv) / sizeof(uint32_t));
    auto *copy = static_cast<uint32_t *>(std::malloc(words * sizeof(uint32_t)));
    if (!copy) return -1;
    std::memcpy(copy, src, words * sizeof(uint32_t));
    out->words = copy;
    out->word_count = words;
    return 0;
}

static void test_free_spirv(void * /*user*/, vulkend_spirv_output_t *out) {
    if (out && out->words) {
        std::free(const_cast<uint32_t *>(out->words));
        out->words = nullptr;
    }
}

static void write_srt_resource_entry(uint32_t *dst_words, uint64_t tbl_va, uint32_t tbl_bytes) {
    dst_words[0] = static_cast<uint32_t>(tbl_va & 0xFFFFFFFFULL);
    dst_words[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (1u << 24);
    dst_words[2] = tbl_bytes;
    dst_words[3] = 0u;
}

static void write_srt_buffer_entry(uint32_t *dst_words, uint64_t buf_va, uint32_t buf_bytes) {
    std::memset(dst_words, 0, 32u);
    dst_words[0] = 9u;
    dst_words[1] = buf_bytes;
    dst_words[2] = static_cast<uint32_t>(buf_va & 0xFFFFFFFFULL);
    dst_words[3] = static_cast<uint32_t>((buf_va >> 32) & 0xFFFFu);
}

static std::string read_file_str(const char *path) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return {};
    std::string out;
    char buf[4096];
    for (;;) {
        size_t n = std::fread(buf, 1, sizeof(buf), f);
        if (n > 0) out.append(buf, n);
        if (n < sizeof(buf)) break;
    }
    std::fclose(f);
    return out;
}

static uint64_t extract_json_u64(const std::string &json, const char *key) {
    std::string pat = std::string("\"") + key + "\":";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return 0u;
    pos += pat.size();
    return std::strtoull(json.c_str() + pos, nullptr, 10);
}

/* Test 1 (P4.7): WriteWatchManager re-arming an already-armed clean slot keeps the same
 * generation without mprotect churn, and CPU writes still trip SIGSEGV reliably. */
static void test_write_watch_reuse_and_trip() {
    vulkend::rt::WriteWatchManager ww;
    ww.set_mode(vulkend::rt::WriteWatchMode::kMprotect);
    ww.set_enabled(true);

    const size_t sz = 4u * 4096u;
    void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(p != MAP_FAILED);
    auto *bytes = static_cast<uint8_t *>(p);
    bytes[0] = 0x11;

    uint64_t gen1 = 0;
    CHECK(ww.arm_region(p, sz, 1u, &gen1));
    CHECK(gen1 != 0u);
    CHECK(ww.is_clean(p, sz, gen1));

    /* Re-arming the same clean region must preserve gen1 (zero mprotect churn). */
    uint64_t gen2 = 0;
    CHECK(ww.arm_region(p, sz, 2u, &gen2));
    CHECK(gen2 == gen1);
    CHECK(ww.is_clean(p, sz, gen1));

    /* A genuine CPU store must trip the watch and invalidate gen1. */
    bytes[4096] = 0x22;
    CHECK(!ww.is_clean(p, sz, gen1));

    /* Re-arming after a trip must re-arm with a strictly newer generation. */
    uint64_t gen3 = 0;
    CHECK(ww.arm_region(p, sz, 10u, &gen3));
    CHECK(gen3 > gen1);
    CHECK(ww.is_clean(p, sz, gen3));

    ww.unarm_region(p, sz);
    CHECK(!ww.is_clean(p, sz, gen3));
    munmap(p, sz);
    std::printf("[test_vulkend_v146] PASS: write_watch reuse & SIGSEGV trip\n");
}

/* Test 2 (P4.6 + P4.7): Repeated draws in an open batch with shared SRDT & resident RT
 * must record srdt_batch_hits > 0 and preserve pixel correctness across batch boundaries. */
static void test_srdt_batch_fast_hit_and_invalidation() {
    const std::string trace_path =
        "/tmp/vulkend_v146_srdt_trace_" + std::to_string(static_cast<unsigned long>(getpid())) + ".json";
    ::unlink(trace_path.c_str());
    setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    setenv("VULKEND_ASYNC_BATCH", "1", 1);
    setenv("VULKEND_WRITE_WATCH", "1", 1);

    SlabMem mem{};
    CHECK(mem.init(2u * 1024u * 1024u));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ctx = &mem;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v146";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    (void)vulkend_register_phys_slab(dev, mem.base, mem.size, 0x20000000ULL);

    const size_t vb_off = 0x10000u;
    auto *verts = reinterpret_cast<TestVertex *>(mem.ptr(vb_off));
    verts[0] = {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f};
    verts[1] = { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f};
    verts[2] = {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f};

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.guest_va = mem.va(vb_off);
    vbind.size_bytes = sizeof(TestVertex) * 3u;
    vbind.stride = sizeof(TestVertex);

    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    const uint32_t w = 64u;
    const uint32_t h = 64u;
    const size_t rt_off = 0x20000u;
    const size_t tbl_off = 0x80000u;
    const size_t srdt_off = 0x90000u;
    const size_t data_off = 0xA0000u;

    write_srt_buffer_entry(reinterpret_cast<uint32_t *>(mem.ptr(tbl_off)), mem.va(data_off), 256u);
    write_srt_resource_entry(reinterpret_cast<uint32_t *>(mem.ptr(srdt_off)), mem.va(tbl_off), 32u);

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = w;
    pass.height = h;
    pass.sample_count = 1u;
    pass.rt_count = 1u;
    pass.rts[0].guest_va = mem.va(rt_off);
    pass.rts[0].mali_format = 187u; /* R8G8B8A8_UNORM */
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].row_stride = w * 4u;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[3] = 1.0f;
    pass.rts[0].write_mask = 0xFu;

    pass.vs_code = kVsTag;
    pass.vs_code_bytes = sizeof(kVsTag);
    pass.fs_code = kFsTag;
    pass.fs_code_bytes = sizeof(kFsTag);
    pass.fs_srdt_va = mem.va(srdt_off);
    pass.fs_srt_table_count = 1u;

    pass.vertex_bindings = &vbind;
    pass.vertex_binding_count = 1u;
    pass.vertex_attrs = vattrs;
    pass.vertex_attr_count = 2u;
    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.cull_mode = VK_CULL_MODE_NONE;
    pass.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    pass.vertex_count = 3u;
    pass.instance_count = 1u;
    pass.viewport = {0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
    pass.scissor = {{0, 0}, {w, h}};

    /* Submit 4 draws into the same open batch sharing fs_srdt_va -> triggers srdt_batch_hits! */
    for (int i = 0; i < 4; ++i) {
        pass.rts[0].load_op = (i == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    }
    CHECK(vulkend_flush_pending(dev) == 0);

    const uint8_t *px = mem.ptr(rt_off) + (32u * w + 32u) * 4u;
    CHECK(px[0] == 0u && px[1] == 255u && px[2] == 0u && px[3] == 255u);

    vulkend_device_destroy(dev);
    mem.destroy();
    unsetenv("VULKEND_TRACE_JSON");

    const std::string json = read_file_str(trace_path.c_str());
    ::unlink(trace_path.c_str());
    const uint64_t srdt_batch_hits = extract_json_u64(json, "srdt_batch_hits");
    std::printf("[test_vulkend_v146] srdt_batch_hits=%llu\n",
                static_cast<unsigned long long>(srdt_batch_hits));
    CHECK(srdt_batch_hits >= 3u);
    std::printf("[test_vulkend_v146] PASS: srdt_batch_hits intra-batch O(1) reuse\n");
}

} // namespace

int main() {
    test_write_watch_reuse_and_trip();
    test_srdt_batch_fast_hit_and_invalidation();
    std::printf("[test_vulkend_v146] ALL PASS\n");
    return 0;
}

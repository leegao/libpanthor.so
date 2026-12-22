#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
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

static const uint8_t kVsTag[16] = {138, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
static const uint8_t kFsTag[16] = {138, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x40000000ULL;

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

static bool slab_lookup_range(void *user, uint32_t /*as_nr*/, uint64_t va, size_t len,
                              void **out_host_ptr, uint32_t *out_perms) {
    auto *m = static_cast<SlabMem *>(user);
    if (va < m->va_base || va + len > m->va_base + m->size) return false;
    if (out_host_ptr) *out_host_ptr = m->base + (va - m->va_base);
    if (out_perms) *out_perms = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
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
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ctx = mem;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v138";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    (void)vulkend_register_phys_slab(dev, mem->base, mem->size, 0u);
    return dev;
}

static uint64_t parse_json_u64_key(const std::string &json, const std::string &key) {
    const std::string needle = "\"" + key + "\":";
    const size_t pos = json.find(needle);
    if (pos == std::string::npos) return 0u;
    size_t i = pos + needle.size();
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t')) ++i;
    return std::strtoull(json.c_str() + i, nullptr, 10);
}

static std::string read_file_str(const std::string &path) {
    std::ifstream ifs(path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static vulkend_graphics_pass_t make_pass(uint64_t rt_va, const vulkend_vertex_binding_t *vbind,
                                         const vulkend_vertex_attr_t *vattrs, uint32_t w,
                                         uint32_t h, VkAttachmentLoadOp load_op,
                                         const float clear_rgba[4], uint32_t vtx_count) {
    vulkend_graphics_pass_t p{};
    p.as_nr = 0u;
    p.width = w;
    p.height = h;
    p.sample_count = 1u;
    p.rt_count = 1u;
    p.rts[0].guest_va = rt_va;
    p.rts[0].mali_format = 187u; /* RGBA8_UNORM */
    p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p.rts[0].row_stride = w * 4u;
    p.rts[0].load_op = load_op;
    p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    std::memcpy(p.rts[0].clear_color, clear_rgba, 16u);
    p.rts[0].write_mask = 0xFu;

    p.vs_code = kVsTag;
    p.vs_code_bytes = sizeof(kVsTag);
    p.fs_code = kFsTag;
    p.fs_code_bytes = sizeof(kFsTag);

    p.vertex_bindings = vbind;
    p.vertex_binding_count = 1u;
    p.vertex_attrs = vattrs;
    p.vertex_attr_count = 2u;

    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p.cull_mode = VK_CULL_MODE_NONE;
    p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p.vertex_count = vtx_count;
    p.instance_count = 1u;
    p.viewport = {0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
    p.scissor = {{0, 0}, {w, h}};
    return p;
}

static void write_srdt_with_buf(SlabMem &mem, size_t srdt_off, size_t tbl_off, uint64_t buf_va,
                                uint32_t buf_size) {
    uint32_t bufs[8] = {};
    bufs[0] = 9u | (1u << 4);
    bufs[1] = buf_size;
    bufs[2] = static_cast<uint32_t>(buf_va);
    bufs[3] = static_cast<uint32_t>(buf_va >> 32);
    std::memcpy(mem.ptr(tbl_off), bufs, sizeof(bufs));

    const uint64_t tbl_va = mem.va(tbl_off);
    uint32_t srdt[4] = {};
    srdt[0] = static_cast<uint32_t>(tbl_va);
    srdt[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[2] = sizeof(bufs);
    std::memcpy(mem.ptr(srdt_off), srdt, sizeof(srdt));
}

/* Pillar 1: Lock-free flush_va_range C-ABI (0=skipped, 1=fallback) & cached completed_tl. */
static void test_lockfree_va_flush_abi_and_cached_tl() {
    const std::string trace_path =
        "/tmp/vulkend_v138_p1_" + std::to_string(static_cast<unsigned long>(getpid())) + ".json";
    std::filesystem::remove(trace_path);
    setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);

    SlabMem mem;
    CHECK(mem.init(1024u * 1024u));

    struct Vtx { float x, y, r, g, b, a; };
    const Vtx tri[3] = {
        {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    std::memcpy(mem.ptr(0x0000), tri, sizeof(tri));

    const size_t rt0_off = 0x10000;
    const size_t clean_off = 0x40000;
    const uint32_t W = 32, H = 32;

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.stride = 24u;
    vbind.guest_va = mem.va(0x0000);
    vbind.size_bytes = sizeof(tri);
    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    struct vulkend_device *dev = create_test_dev(&mem);
    const float clear_black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    vulkend_graphics_pass_t p = make_pass(mem.va(rt0_off), &vbind, vattrs, W, H,
                                          VK_ATTACHMENT_LOAD_OP_CLEAR, clear_black, 3u);
    CHECK(vulkend_exec_graphics(dev, &p) == 0);

    /* Dirty RT0: MUST return 1 (fallback required). */
    CHECK(vulkend_try_flush_va_range_lockfree(dev, 0u, mem.va(rt0_off), W * H * 4u, 0u) == 1);
    /* Clean VA: MUST return 0 (completed lock-free). */
    CHECK(vulkend_try_flush_va_range_lockfree(dev, 0u, mem.va(clean_off), 4096u, 0u) == 0);

    uint64_t tl = 0u;
    CHECK(vulkend_submit_async_timeline_fence(dev, &tl) == 0);
    CHECK(vulkend_flush_va_range_up_to_tl(dev, 0u, mem.va(rt0_off), W * H * 4u, tl) == 0);

    /* Now RT0 is flushed and tl is completed -> repeated lock-free checks MUST hit cached tl and return 0. */
    for (int i = 0; i < 8; ++i) {
        CHECK(vulkend_try_flush_va_range_lockfree(dev, 0u, mem.va(rt0_off), W * H * 4u, tl) == 0);
    }

    vulkend_device_destroy(dev);
    mem.destroy();
    unsetenv("VULKEND_TRACE_JSON");

    const std::string json = read_file_str(trace_path);
    CHECK(parse_json_u64_key(json, "uma_va_flush_lf_skips") >= 9u);
    std::filesystem::remove(trace_path);
    std::printf("PASS: test_lockfree_va_flush_abi_and_cached_tl\n");
}

/* Pillar 2 + 3: SRDT dir-hash secondary index on rotating srdt_va + persistent compact BDA reuse. */
static void test_srdt_dir_hash_and_compact_bda_persist() {
    const std::string trace_path =
        "/tmp/vulkend_v138_p23_" + std::to_string(static_cast<unsigned long>(getpid())) + ".json";
    std::filesystem::remove(trace_path);
    setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);

    SlabMem mem;
    CHECK(mem.init(2u * 1024u * 1024u));

    struct Vtx { float x, y, r, g, b, a; };
    const Vtx tri[3] = {
        {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    std::memcpy(mem.ptr(0x0000), tri, sizeof(tri));

    const size_t rt0_off = 0x10000;
    const size_t tex_off = 0x20000;
    const size_t tbl_base_off = 0x30000;
    const size_t srdt_base_off = 0x40000;
    const size_t buf_base_off = 0x50000;
    const uint32_t W = 16, H = 16;

    std::memset(mem.ptr(tex_off), 0x80, W * H * 4u);

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.stride = 24u;
    vbind.guest_va = mem.va(0x0000);
    vbind.size_bytes = sizeof(tri);
    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    vulkend_texture_desc_t tex{};
    tex.slot = 0u;
    tex.guest_va = mem.va(tex_off);
    tex.width = W;
    tex.height = H;
    tex.depth = 1u;
    tex.mali_format = 187u;
    tex.block_format = VULKEND_BLOCK_LINEAR;
    tex.row_stride = W * 4u;
    tex.mip_levels = 1u;
    tex.array_layers = 1u;

    struct vulkend_device *dev = create_test_dev(&mem);
    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    (void)vulkend_notify_va_map(dev, 0u, mem.va_base, mem.base, mem.size, rw);
    const float clear_black[4] = {0.0f, 0.0f, 0.0f, 1.0f};

    /* Part A: Rotate srdt_va across 16 ring addresses pointing to the SAME table VA/payload.
     * srdt_by_dir_hash_ must hit on all 15 subsequent draws (0 extra SRDT decode misses). */
    const size_t shared_tbl_off = tbl_base_off;
    for (uint32_t i = 0; i < 16u; ++i) {
        const size_t cur_srdt_off = srdt_base_off + i * 64u;
        write_srdt_with_buf(mem, cur_srdt_off, shared_tbl_off, mem.va(buf_base_off), 256u);

        vulkend_graphics_pass_t p = make_pass(
            mem.va(rt0_off), &vbind, vattrs, W, H,
            i == 0u ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD, clear_black, 3u);
        p.vs_srdt_va = mem.va(cur_srdt_off);
        p.vs_srt_table_count = 1u;
        p.fs_srdt_va = mem.va(cur_srdt_off);
        p.fs_srt_table_count = 1u;
        p.vs_use_bda_attr = true;
        p.frag_use_bda_tex = true;
        p.textures = &tex;
        p.texture_count = 1u;
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
    }

    /* Flush batch and run 6 separate batches where the buffer VA changes every batch,
     * while the compact Tex/Samp descriptors stay identical -> persistent compact cache MUST hit. */
    for (uint32_t b = 0; b < 6u; ++b) {
        uint64_t tl = 0u;
        CHECK(vulkend_submit_async_timeline_fence(dev, &tl) == 0);
        CHECK(vulkend_wait_timeline_value(dev, tl, 5000000000ULL) == 0);

        const size_t cur_tbl_off = tbl_base_off + (b + 1u) * 64u;
        const size_t cur_srdt_off = srdt_base_off + (16u + b) * 64u;
        write_srdt_with_buf(mem, cur_srdt_off, cur_tbl_off, mem.va(buf_base_off + (b + 1u) * 256u),
                            256u);

        vulkend_graphics_pass_t p = make_pass(mem.va(rt0_off), &vbind, vattrs, W, H,
                                              VK_ATTACHMENT_LOAD_OP_LOAD, clear_black, 3u);
        p.vs_srdt_va = mem.va(cur_srdt_off);
        p.vs_srt_table_count = 1u;
        p.fs_srdt_va = mem.va(cur_srdt_off);
        p.fs_srt_table_count = 1u;
        p.vs_use_bda_attr = true;
        p.frag_use_bda_tex = true;
        p.textures = &tex;
        p.texture_count = 1u;
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
    }
    CHECK(vulkend_flush_pending(dev) == 0);

    vulkend_device_destroy(dev);
    mem.destroy();
    unsetenv("VULKEND_TRACE_JSON");

    const std::string json = read_file_str(trace_path);
    const uint64_t srdt_hits = parse_json_u64_key(json, "srdt_hits");
    const uint64_t srdt_misses = parse_json_u64_key(json, "srdt_misses");
    const uint64_t bda_tbl_reuse = parse_json_u64_key(json, "bda_tbl_reuse");
    const uint64_t compact_persist = parse_json_u64_key(json, "compact_bda_persist_hits");
    const uint64_t arena_wraps = parse_json_u64_key(json, "arena_wraps");
    std::printf(
        "PASS: test_srdt_dir_hash_and_compact_bda_persist (srdt_hits=%llu srdt_misses=%llu "
        "bda_reuse=%llu compact_persist=%llu arena_wraps=%llu)\n",
        static_cast<unsigned long long>(srdt_hits), static_cast<unsigned long long>(srdt_misses),
        static_cast<unsigned long long>(bda_tbl_reuse),
        static_cast<unsigned long long>(compact_persist),
        static_cast<unsigned long long>(arena_wraps));
    CHECK(srdt_hits >= 15u);
    CHECK(bda_tbl_reuse >= 15u);
    CHECK(compact_persist >= 5u);
    CHECK(arena_wraps == 0u);
    std::filesystem::remove(trace_path);
}

/* Pillar 4: ActiveCmdState dirty tracking elides redundant vkCmd* calls while keeping pixel-exact
 * updates when scissor, viewport, or vertex buffers change. */
static void test_active_cmd_state_dirty_tracking_and_correctness() {
    const std::string trace_path =
        "/tmp/vulkend_v138_p4_" + std::to_string(static_cast<unsigned long>(getpid())) + ".json";
    std::filesystem::remove(trace_path);
    setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);

    SlabMem mem;
    CHECK(mem.init(1024u * 1024u));

    struct Vtx { float x, y, r, g, b, a; };
    const Vtx tri_green[3] = {
        {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    const Vtx tri_blue[3] = {
        {-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 0.0f, 1.0f, 1.0f},
    };
    const Vtx tri_red[3] = {
        {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 1.0f, 0.0f, 0.0f, 1.0f},
    };
    std::memcpy(mem.ptr(0x0000), tri_green, sizeof(tri_green));
    std::memcpy(mem.ptr(0x1000), tri_blue, sizeof(tri_blue));
    std::memcpy(mem.ptr(0x2000), tri_red, sizeof(tri_red));

    const size_t rt0_off = 0x10000;
    const uint32_t W = 32, H = 32;

    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    vulkend_vertex_binding_t vb_green{};
    vb_green.binding = 0u; vb_green.stride = 24u; vb_green.guest_va = mem.va(0x0000); vb_green.size_bytes = sizeof(tri_green);
    vulkend_vertex_binding_t vb_blue{};
    vb_blue.binding = 0u; vb_blue.stride = 24u; vb_blue.guest_va = mem.va(0x1000); vb_blue.size_bytes = sizeof(tri_blue);
    vulkend_vertex_binding_t vb_red{};
    vb_red.binding = 0u; vb_red.stride = 24u; vb_red.guest_va = mem.va(0x2000); vb_red.size_bytes = sizeof(tri_red);

    struct vulkend_device *dev = create_test_dev(&mem);
    const float clear_black[4] = {0.0f, 0.0f, 0.0f, 1.0f};

    /* 32 identical coalesced green draws -> massive cmd_state_skips. */
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < 32u; ++i) {
        vulkend_graphics_pass_t p = make_pass(
            mem.va(rt0_off), &vb_green, vattrs, W, H,
            i == 0u ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD, clear_black, 3u);
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
    }

    /* Change scissor to right half + blue VB -> must NOT be elided. */
    {
        vulkend_graphics_pass_t p = make_pass(mem.va(rt0_off), &vb_blue, vattrs, W, H,
                                              VK_ATTACHMENT_LOAD_OP_LOAD, clear_black, 3u);
        p.scissor = {{16, 0}, {16, 32}};
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
    }

    /* Change scissor to top-left quadrant + red VB -> must NOT be elided. */
    {
        vulkend_graphics_pass_t p = make_pass(mem.va(rt0_off), &vb_red, vattrs, W, H,
                                              VK_ATTACHMENT_LOAD_OP_LOAD, clear_black, 3u);
        p.scissor = {{0, 0}, {16, 16}};
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
    }

    CHECK(vulkend_flush_pending(dev) == 0);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    /* Verify all 3 quadrants have exact pixels. */
    auto px_at = [&](uint32_t x, uint32_t y) -> const uint8_t * {
        return mem.ptr(rt0_off) + (y * W + x) * 4u;
    };
    const uint8_t *tl = px_at(4, 4);   /* red */
    const uint8_t *bl = px_at(4, 24);  /* green */
    const uint8_t *tr = px_at(24, 4);  /* blue */
    const uint8_t *br = px_at(24, 24); /* blue */
    CHECK(tl[0] == 255u && tl[1] == 0u && tl[2] == 0u && tl[3] == 255u);
    CHECK(bl[0] == 0u && bl[1] == 255u && bl[2] == 0u && bl[3] == 255u);
    CHECK(tr[0] == 0u && tr[1] == 0u && tr[2] == 255u && tr[3] == 255u);
    CHECK(br[0] == 0u && br[1] == 0u && br[2] == 255u && br[3] == 255u);

    vulkend_device_destroy(dev);
    mem.destroy();
    unsetenv("VULKEND_TRACE_JSON");

    const std::string json = read_file_str(trace_path);
    const uint64_t skips = parse_json_u64_key(json, "cmd_state_skips");
    std::printf("PASS: test_active_cmd_state_dirty_tracking_and_correctness "
                "(cmd_state_skips=%llu, 34_draws_ms=%.2f)\n",
                static_cast<unsigned long long>(skips), ms);
    CHECK(skips >= 200u);
    std::filesystem::remove(trace_path);
}

} /* namespace */

int main() {
    test_lockfree_va_flush_abi_and_cached_tl();
    test_srdt_dir_hash_and_compact_bda_persist();
    test_active_cmd_state_dirty_tracking_and_correctness();
    std::printf("=== test_vulkend_v138 ALL PASSED ===\n");
    return 0;
}

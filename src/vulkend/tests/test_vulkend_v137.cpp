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
#include <thread>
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

static const uint8_t kVsTag[16] = {137, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
static const uint8_t kFsTag[16] = {137, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x30000000ULL;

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
    prov.name = "test_v137";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    return dev;
}

static uint64_t parse_json_u64_key(const std::string &json, const std::string &key) {
    const std::string needle = "\"" + key + "\":";
    const size_t pos = json.find(needle);
    if (pos == std::string::npos) return 0u;
    return std::strtoull(json.c_str() + pos + needle.size(), nullptr, 10);
}

static vulkend_graphics_pass_t make_simple_pass(uint64_t rt0_va, uint64_t ds_va,
                                                const vulkend_vertex_binding_t *vbind,
                                                const vulkend_vertex_attr_t *vattrs,
                                                uint32_t width, uint32_t height,
                                                VkAttachmentLoadOp load_op,
                                                const float clear_rgba[4],
                                                bool with_transient_rt1,
                                                uint32_t vertex_count) {
    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = width;
    pass.height = height;
    pass.sample_count = 1u;
    pass.rt_count = with_transient_rt1 ? 2u : 1u;

    pass.rts[0].guest_va = rt0_va;
    pass.rts[0].mali_format = 187u; /* RGBA8_UNORM */
    pass.rts[0].row_stride = width * 4u;
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].load_op = load_op;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[0] = clear_rgba[0];
    pass.rts[0].clear_color[1] = clear_rgba[1];
    pass.rts[0].clear_color[2] = clear_rgba[2];
    pass.rts[0].clear_color[3] = clear_rgba[3];
    pass.rts[0].write_mask = 0xFu;

    if (with_transient_rt1) {
        pass.rts[1].guest_va = 0u; /* transient attachment */
        pass.rts[1].mali_format = 187u;
        pass.rts[1].row_stride = width * 4u;
        pass.rts[1].block_format = VULKEND_BLOCK_LINEAR;
        pass.rts[1].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        pass.rts[1].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        pass.rts[1].write_mask = 0xFu;
    }

    if (ds_va != 0u) {
        pass.ds.enabled = true;
        pass.ds.mali_format = 76u; /* D32_SFLOAT */
        pass.ds.guest_va = ds_va;
        pass.ds.row_stride = width * 4u;
        pass.ds.block_format = VULKEND_BLOCK_LINEAR;
        pass.ds.depth_load_op = load_op;
        pass.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_STORE;
        pass.ds.clear_depth = 1.0f;
        pass.ds.depth_test_enable = true;
        pass.ds.depth_write_enable = true;
        pass.ds.depth_compare_op = VK_COMPARE_OP_LESS_OR_EQUAL;
    }

    pass.vs_code = kVsTag;
    pass.vs_code_bytes = sizeof(kVsTag);
    pass.fs_code = kFsTag;
    pass.fs_code_bytes = sizeof(kFsTag);

    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.vertex_bindings = vbind;
    pass.vertex_binding_count = 1u;
    pass.vertex_attrs = vattrs;
    pass.vertex_attr_count = 2u;

    pass.viewport = {0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f};
    pass.scissor = {{0, 0}, {width, height}};
    pass.cull_mode = VK_CULL_MODE_NONE;
    pass.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    pass.vertex_count = vertex_count;
    pass.instance_count = 1u;
    return pass;
}

/* Pillar 1: Lock-free FlushRangeSnapshot seqlock + dirty resident surface safety + max_tl_cap. */
static void test_lockfree_va_flush_and_dirty_safety() {
    const std::string trace_path =
        "/tmp/vulkend_v137_p1_" + std::to_string(static_cast<unsigned long>(getpid())) + ".json";
    std::filesystem::remove(trace_path);
    setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);
    setenv("VULKEND_MAX_INFLIGHT", "6", 1);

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

    const float clear_red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    vulkend_graphics_pass_t p1 = make_simple_pass(mem.va(rt0_off), 0u, &vbind, vattrs,
                                                  W, H, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                                  clear_red, false, 3u);
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);

    /* RT0 is dirty on GPU -> lock-free check MUST return 1 (fallback required). */
    CHECK(vulkend_try_flush_va_range_lockfree(dev, 0u, mem.va(rt0_off), W * H * 4u, 0u) == 1);

    /* Unrelated clean VA range -> lock-free check MUST return 0 (skips without exec_mu_). */
    CHECK(vulkend_try_flush_va_range_lockfree(dev, 0u, mem.va(clean_off), 4096u, 0u) == 0);

    /* Targeted VA flush on RT0 must flush the dirty surface to host memory. */
    uint64_t tl = 0u;
    CHECK(vulkend_submit_async_timeline_fence(dev, &tl) == 0);
    CHECK(vulkend_flush_va_range_up_to_tl(dev, 0u, mem.va(rt0_off), W * H * 4u, tl) == 0);

    const uint8_t *px = mem.ptr(rt0_off);
    CHECK(px[0] == 0u && px[1] == 255u && px[2] == 0u && px[3] == 255u);

    /* Now RT0 is clean -> lock-free check MUST return 0 (skips without exec_mu_). */
    CHECK(vulkend_try_flush_va_range_lockfree(dev, 0u, mem.va(rt0_off), W * H * 4u, tl) == 0);

    vulkend_device_destroy(dev);
    mem.destroy();
    unsetenv("VULKEND_TRACE_JSON");

    std::ifstream ifs(trace_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string json = oss.str();
    CHECK(parse_json_u64_key(json, "uma_va_flush_lf_skips") >= 2u);
    std::filesystem::remove(trace_path);
    std::printf("PASS: test_lockfree_va_flush_and_dirty_safety\n");
}

/* Pillar 2: Calibrated timestamps / unbiased lo fallback keeps launch_us low under delayed reclaim. */
static void test_gpu_timestamp_launch_us_unbiased() {
    const std::string trace_path =
        "/tmp/vulkend_v137_p2_" + std::to_string(static_cast<unsigned long>(getpid())) + ".json";
    std::filesystem::remove(trace_path);
    setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);
    setenv("VULKEND_MAX_INFLIGHT", "6", 1);

    SlabMem mem;
    CHECK(mem.init(512u * 1024u));
    struct Vtx { float x, y, r, g, b, a; };
    const Vtx tri[3] = {
        {-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 0.0f, 1.0f, 1.0f},
    };
    std::memcpy(mem.ptr(0x0000), tri, sizeof(tri));

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.stride = 24u;
    vbind.guest_va = mem.va(0x0000);
    vbind.size_bytes = sizeof(tri);
    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    struct vulkend_device *dev = create_test_dev(&mem);

    const float clear_blk[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    vulkend_graphics_pass_t p1 = make_simple_pass(mem.va(0x10000), 0u, &vbind, vattrs,
                                                  16u, 16u, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                                  clear_blk, false, 3u);
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);

    uint64_t tl = 0u;
    CHECK(vulkend_submit_async_timeline_fence(dev, &tl) == 0);
    CHECK(vulkend_wait_timeline_value(dev, tl, UINT64_MAX) == 0);

    /* Simulate 15 ms lazy slot reclaim delay (like 6-slot ring waiting for a later frame). */
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CHECK(vulkend_flush_pending(dev) == 0);

    vulkend_device_destroy(dev);
    mem.destroy();
    unsetenv("VULKEND_TRACE_JSON");

    std::ifstream ifs(trace_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string json = oss.str();
    const size_t gb_pos = json.find("\"name\":\"gpu_batch\"");
    CHECK(gb_pos != std::string::npos);
    const size_t lu_pos = json.find("\"launch_us\":", gb_pos);
    CHECK(lu_pos != std::string::npos);
    const uint64_t launch_us = std::strtoull(json.c_str() + lu_pos + 12u, nullptr, 10);
    CHECK(launch_us < 5000u);
    std::filesystem::remove(trace_path);
    std::printf("PASS: test_gpu_timestamp_launch_us_unbiased (launch_us=%llu)\n",
                static_cast<unsigned long long>(launch_us));
}

/* Pillar 3: Merged single-call vkCmdPipelineBarrier preserves multi-RT + D/S coherency & counters. */
static void test_merged_multi_rt_ds_pass_barriers() {
    const std::string trace_path =
        "/tmp/vulkend_v137_p3_" + std::to_string(static_cast<unsigned long>(getpid())) + ".json";
    std::filesystem::remove(trace_path);
    setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    setenv("VULKEND_COALESCE_DRAWS", "0", 1);

    SlabMem mem;
    CHECK(mem.init(1024u * 1024u));

    /* Small triangle covering top-left quadrant (NDC x in [-1, 0], y in [-1, 0]). */
    struct Vtx { float x, y, r, g, b, a; };
    const Vtx tri[3] = {
        {-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        { 0.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
        {-1.0f,  0.0f, 0.0f, 0.0f, 1.0f, 1.0f},
    };
    std::memcpy(mem.ptr(0x0000), tri, sizeof(tri));

    const size_t rt0_off = 0x10000;
    const size_t ds_off = 0x30000;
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

    /* Pass 1: Clear RT0 to red + transient RT1 + D32 depth, 0 vertices. */
    const float clear_red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    vulkend_graphics_pass_t p1 = make_simple_pass(mem.va(rt0_off), mem.va(ds_off), &vbind, vattrs,
                                                  W, H, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                                  clear_red, true, 0u);
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);

    /* Pass 2: LOAD_OP_LOAD on RT0 + D32 + transient RT1, draw blue triangle. */
    vulkend_graphics_pass_t p2 = make_simple_pass(mem.va(rt0_off), mem.va(ds_off), &vbind, vattrs,
                                                  W, H, VK_ATTACHMENT_LOAD_OP_LOAD,
                                                  clear_red, true, 3u);
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);

    CHECK(vulkend_flush_pending(dev) == 0);

    /* Pixel (2, 2) is inside the blue triangle; pixel (30, 30) must retain Pass 1's red clear. */
    const uint8_t *px_in = mem.ptr(rt0_off) + (2u * W + 2u) * 4u;
    const uint8_t *px_out = mem.ptr(rt0_off) + (30u * W + 30u) * 4u;
    CHECK(px_in[0] == 0u && px_in[1] == 0u && px_in[2] == 255u && px_in[3] == 255u);
    CHECK(px_out[0] == 255u && px_out[1] == 0u && px_out[2] == 0u && px_out[3] == 255u);

    vulkend_device_destroy(dev);
    mem.destroy();
    unsetenv("VULKEND_TRACE_JSON");
    unsetenv("VULKEND_COALESCE_DRAWS");

    std::ifstream ifs(trace_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string json = oss.str();
    CHECK(parse_json_u64_key(json, "same_layout_att_barriers") >= 2u);
    std::filesystem::remove(trace_path);
    std::printf("PASS: test_merged_multi_rt_ds_pass_barriers\n");
}

} // namespace

int main() {
    test_lockfree_va_flush_and_dirty_safety();
    test_gpu_timestamp_launch_us_unbiased();
    test_merged_multi_rt_ds_pass_barriers();
    std::printf("=== test_vulkend_v137 ALL PASSED ===\n");
    return 0;
}

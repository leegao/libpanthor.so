#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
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

/* Minimal GLSL 450 vertex shader: pass-through pos + color. */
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

/* Minimal GLSL 450 fragment shader: output input color. */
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
    uint64_t va_base = 0x40000000ULL;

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

static bool g_mark_bda_store = false;

static int test_translate_spirv(void * /*user*/, const vulkend_shader_request_t *req,
                                vulkend_spirv_output_t *out) {
    if (!req || !out) return -1;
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
    out->uses_bda = false;
    out->uses_bda_store = g_mark_bda_store && (req->stage == VULKEND_STAGE_FRAGMENT);
    return 0;
}

static void test_free_spirv(void *, vulkend_spirv_output_t *out) {
    if (out && out->words) {
        std::free(const_cast<uint32_t *>(out->words));
        out->words = nullptr;
        out->word_count = 0;
    }
}

static std::string read_file_to_string(const char *path) {
    std::ifstream ifs(path);
    CHECK(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static uint64_t parse_json_u64(const std::string &json, const std::string &key) {
    const std::string needle = "\"" + key + "\":";
    size_t pos = json.rfind(needle);
    CHECK(pos != std::string::npos);
    pos += needle.size();
    return std::strtoull(json.c_str() + pos, nullptr, 10);
}

/* Test 1: 6-slot async ring (no stall at 4+ slots), gpu_batch gfx_passes attribution,
 * and stack-allocated vertex binding/attribute rendering. */
static void test_six_slot_ring_and_gpu_batch_gfx_passes() {
    std::printf("Test 1: 6-slot in-flight ring & gpu_batch gfx_passes attribution...\n");

    char trace_path[256];
    std::snprintf(trace_path, sizeof(trace_path), "/tmp/test_vulkend_v135_ring_%d.json",
                  static_cast<int>(getpid()));
    std::remove(trace_path);

    setenv("VULKEND_LAZY_D2H", "1", 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);
    setenv("VULKEND_DISK_CACHE", "0", 1);
    setenv("VULKEND_TRACE_JSON", trace_path, 1);
    unsetenv("VULKEND_MAX_INFLIGHT"); /* exercise new default = 6 */

    g_mark_bda_store = false;
    SlabMem mem(4u * 1024u * 1024u);
    const uint64_t kRtVa = mem.va_base + 0x010000ULL;
    const uint64_t kVbVa = mem.va_base + 0x004000ULL;
    const uint32_t kW = 16u, kH = 16u;

    struct Vert { float x, y, r, g, b, a; };
    const Vert tri[3] = {
        {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    std::memcpy(mem.ptr_at(kVbVa), tri, sizeof(tri));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ctx = &mem;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v135_ring";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    (void)vulkend_register_phys_slab(dev, mem.base, mem.size, 0x80000000ULL);

    const uint8_t dummy_vs[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const uint8_t dummy_fs[8] = {9, 10, 11, 12, 13, 14, 15, 16};

    vulkend_vertex_binding_t vb{};
    vb.binding = 0u;
    vb.stride = sizeof(Vert);
    vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb.guest_va = kVbVa;
    vb.size_bytes = sizeof(tri);

    vulkend_vertex_attr_t attrs[2] = {};
    attrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    attrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    auto make_pass = [&](uint64_t rt_va) {
        vulkend_graphics_pass_t p{};
        p.as_nr = 0u;
        p.width = kW;
        p.height = kH;
        p.rt_count = 1u;
        p.rts[0].guest_va = rt_va;
        p.rts[0].row_stride = kW * 4u;
        p.rts[0].mali_format = 187u; /* RGBA8_UNORM */
        p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        p.rts[0].write_mask = 0xFu;
        p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        p.cull_mode = VK_CULL_MODE_NONE;
        p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        p.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
        p.scissor = {{0, 0}, {kW, kH}};
        p.vs_code = dummy_vs;
        p.vs_code_bytes = sizeof(dummy_vs);
        p.vs_code_hash = 0x1351ULL;
        p.fs_code = dummy_fs;
        p.fs_code_bytes = sizeof(dummy_fs);
        p.fs_code_hash = 0x1352ULL;
        p.vertex_bindings = &vb;
        p.vertex_binding_count = 1u;
        p.vertex_attrs = attrs;
        p.vertex_attr_count = 2u;
        p.vertex_count = 3u;
        p.instance_count = 1u;
        return p;
    };

    /* Submit 5 separate async batches so slot indices 3 and 4 are actively exercised. */
    for (uint32_t i = 0; i < 5u; ++i) {
        auto pass = make_pass(kRtVa + i * 0x4000ULL);
            CHECK(vulkend_exec_graphics(dev, &pass) == 0);
        uint64_t tl_val = 0;
        CHECK(vulkend_submit_async_timeline_fence(dev, &tl_val) == 0);
        CHECK(tl_val > 0u);
    }

    /* Flush RT 0 to verify rendered green pixel via stack-allocated vertex input state. */
    CHECK(vulkend_flush_va_range(dev, 0u, kRtVa, kW * kH * 4u) == 0);
    const uint8_t *px = mem.ptr_at(kRtVa + (8u * kW + 8u) * 4u);
    CHECK(px[0] == 0u && px[1] == 255u && px[2] == 0u && px[3] == 255u);

    vulkend_device_destroy(dev);

    const std::string json = read_file_to_string(trace_path);
    std::remove(trace_path);

    /* Slot 4 ("slot":4) proves kMaxInFlightFrames >= 5 (default 6). */
    CHECK(json.find("\"slot\":4") != std::string::npos);
    /* gpu_batch carries both launch_us and gfx_passes. */
    CHECK(json.find("\"name\":\"gpu_batch\"") != std::string::npos);
    CHECK(json.find("\"launch_us\":") != std::string::npos);
    CHECK(json.find("\"gfx_passes\":1") != std::string::npos);
    std::printf("  PASS (slot 4 active, gpu_batch gfx_passes=1 verified, pixel=(0,255,0,255))\n");
}

/* Test 2: Lock-free async timeline flush_va_range for UMA-only writes avoids batch_sync_submit. */
static void test_async_timeline_uma_flush_va_range() {
    std::printf("Test 2: lock-free async timeline flush_va_range (no batch_sync_submit)...\n");

    char trace_path[256];
    std::snprintf(trace_path, sizeof(trace_path), "/tmp/test_vulkend_v135_async_fva_%d.json",
                  static_cast<int>(getpid()));
    std::remove(trace_path);

    setenv("VULKEND_LAZY_D2H", "1", 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);
    setenv("VULKEND_DISK_CACHE", "0", 1);
    setenv("VULKEND_TRACE_JSON", trace_path, 1);

    /* Mark fragment shader as emitting a BDA store so batch_.has_uma_bda_writes is set
     * (unbounded) while kUmaTargetVa has NO overlapping resident surface. */
    g_mark_bda_store = true;
    SlabMem mem(4u * 1024u * 1024u);
    const uint64_t kRtVa = mem.va_base + 0x010000ULL;
    const uint64_t kVbVa = mem.va_base + 0x004000ULL;
    const uint64_t kUmaTargetVa = mem.va_base + 0x200000ULL;
    const uint32_t kW = 16u, kH = 16u;

    struct Vert { float x, y, r, g, b, a; };
    const Vert tri[3] = {
        {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 1.0f, 0.0f, 0.0f, 1.0f},
    };
    std::memcpy(mem.ptr_at(kVbVa), tri, sizeof(tri));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ctx = &mem;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v135_async_fva";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    (void)vulkend_register_phys_slab(dev, mem.base, mem.size, 0x80000000ULL);

    const uint8_t dummy_vs[8] = {21, 22, 23, 24, 25, 26, 27, 28};
    const uint8_t dummy_fs[8] = {29, 30, 31, 32, 33, 34, 35, 36};

    vulkend_vertex_binding_t vb{};
    vb.binding = 0u;
    vb.stride = sizeof(Vert);
    vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb.guest_va = kVbVa;
    vb.size_bytes = sizeof(tri);

    vulkend_vertex_attr_t attrs[2] = {};
    attrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    attrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    vulkend_graphics_pass_t p{};
    p.as_nr = 0u;
    p.width = kW;
    p.height = kH;
    p.rt_count = 1u;
    p.rts[0].guest_va = kRtVa;
    p.rts[0].row_stride = kW * 4u;
    p.rts[0].mali_format = 187u; /* RGBA8_UNORM */
    p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p.rts[0].write_mask = 0xFu;
    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p.cull_mode = VK_CULL_MODE_NONE;
    p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
    p.scissor = {{0, 0}, {kW, kH}};
    p.vs_code = dummy_vs;
    p.vs_code_bytes = sizeof(dummy_vs);
    p.vs_code_hash = 0x1353ULL;
    p.fs_code = dummy_fs;
    p.fs_code_bytes = sizeof(dummy_fs);
    p.fs_code_hash = 0x1354ULL;
    p.vertex_bindings = &vb;
    p.vertex_binding_count = 1u;
    p.vertex_attrs = attrs;
    p.vertex_attr_count = 2u;
    p.vertex_count = 3u;
    p.instance_count = 1u;

    CHECK(vulkend_exec_graphics(dev, &p) == 0);

    /* Flushing kUmaTargetVa (disjoint from kRtVa, so need_surface_flush == false)
     * must submit batch_ asynchronously and wait lock-free on the timeline semaphore
     * instead of forcing batch_sync_submit or wait_all_slots. */
    CHECK(vulkend_flush_va_range(dev, 0u, kUmaTargetVa, 4096u) == 0);

    vulkend_device_destroy(dev);

    const std::string json = read_file_to_string(trace_path);
    std::remove(trace_path);

    CHECK(json.find("\"name\":\"flush_va_range\"") != std::string::npos);
    CHECK(json.find("\"async_tl\":1") != std::string::npos);
    CHECK(json.find("\"name\":\"batch_async_submit\"") != std::string::npos);
    CHECK(json.find("\"name\":\"batch_sync_submit\"") == std::string::npos);
    const uint64_t async_flushes = parse_json_u64(json, "uma_async_va_flushes");
    CHECK(async_flushes >= 1u);
    std::printf("  PASS (uma_async_va_flushes=%llu, async_tl=1, 0 batch_sync_submit)\n",
                static_cast<unsigned long long>(async_flushes));
}

} // namespace

int main() {
    test_six_slot_ring_and_gpu_batch_gfx_passes();
    test_async_timeline_uma_flush_va_range();
    std::printf("ALL test_vulkend_v135 CHECKS PASSED\n");
    return 0;
}

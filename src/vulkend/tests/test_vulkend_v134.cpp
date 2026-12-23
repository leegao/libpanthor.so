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
    uint64_t va_base = 0x30000000ULL;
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
    out->uses_bda_store = false;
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

/* Test 1: vulkend_mem_bda_has_writable_overlap unit invariants. */
static void test_bda_writable_overlap() {
    std::printf("Test 1: vulkend_mem_bda_has_writable_overlap...\n");
    vulkend_mem_ops_t ops{};
    struct vulkend_mem *mem = vulkend_mem_create(&ops, nullptr);
    CHECK(mem != nullptr);

    /* Empty map -> false. */
    CHECK(!vulkend_mem_bda_has_writable_overlap(mem, 0u, 0x10000ULL, 4096u));
    CHECK(!vulkend_mem_bda_has_writable_overlap(mem, UINT32_MAX, 0x10000ULL, 4096u));

    /* Register RO page at 0x10000 in AS 0 -> must NOT report writable overlap. */
    CHECK(vulkend_mem_bda_register(mem, 0u, 0x10000ULL, 4096u, 0xA0000ULL, VULKEND_ACCESS_READ));
    CHECK(!vulkend_mem_bda_has_writable_overlap(mem, 0u, 0x10000ULL, 4096u));

    /* Register RW page at 0x20000..0x22000 in AS 1. */
    CHECK(vulkend_mem_bda_register(mem, 1u, 0x20000ULL, 8192u, 0xB0000ULL,
                                   VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
    /* Cross-AS isolation: AS 0 must not see AS 1's RW page. */
    CHECK(!vulkend_mem_bda_has_writable_overlap(mem, 0u, 0x20000ULL, 8192u));
    /* AS 1 exact, partial, and adjacent boundary checks. */
    CHECK(vulkend_mem_bda_has_writable_overlap(mem, 1u, 0x20000ULL, 4096u));
    CHECK(vulkend_mem_bda_has_writable_overlap(mem, 1u, 0x21800ULL, 4096u));
    CHECK(!vulkend_mem_bda_has_writable_overlap(mem, 1u, 0x1F000ULL, 4096u));
    CHECK(!vulkend_mem_bda_has_writable_overlap(mem, 1u, 0x22000ULL, 4096u));
    /* Wildcard AS (UINT32_MAX) must see AS 1's RW page. */
    CHECK(vulkend_mem_bda_has_writable_overlap(mem, UINT32_MAX, 0x21000ULL, 4096u));

    vulkend_mem_destroy(mem);
    std::printf("  PASS\n");
}

/* Test 2: Targeted flush_va_range skips unrelated VA ranges without forcing
 * batch_sync_submit, bo_gen fast-hit stays active with epoch_miss=0, and
 * gpu_batch emits hardware-calibrated launch_us timestamps. */
static void test_targeted_flush_and_calibrated_gpu_ts() {
    std::printf("Test 2: targeted flush_va_range, bo_gen fast-hit, and calibrated gpu_batch...\n");

    char trace_path[256];
    std::snprintf(trace_path, sizeof(trace_path), "/tmp/test_vulkend_v134_%d.json",
                  static_cast<int>(getpid()));
    std::remove(trace_path);

    setenv("VULKEND_LAZY_D2H", "1", 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);
    setenv("VULKEND_BO_GEN", "1", 1);
    setenv("VULKEND_DISK_CACHE", "0", 1);
    setenv("VULKEND_TRACE_JSON", trace_path, 1);
    setenv("VULKEND_LAZY_FLUSH", "0", 1);

    SlabMem mem(4u * 1024u * 1024u);
    const uint64_t kRtVa = mem.va_base + 0x010000ULL;
    const uint64_t kTexVa = mem.va_base + 0x080000ULL;
    const uint64_t kUnrelVa = mem.va_base + 0x200000ULL;
    const uint64_t kVbVa = mem.va_base + 0x004000ULL;
    const uint32_t kW = 16u, kH = 16u;

    uint8_t *tex_ptr = mem.ptr_at(kTexVa);
    for (uint32_t i = 0; i < kW * kH * 4u; ++i) {
        tex_ptr[i] = static_cast<uint8_t>((i * 37u) & 0xFFu);
    }

    struct Vert { float x, y, r, g, b, a; };
    const Vert quad[6] = {
        {-1.f, -1.f, 1.f, 0.f, 0.f, 1.f},
        { 1.f, -1.f, 1.f, 0.f, 0.f, 1.f},
        { 1.f,  1.f, 1.f, 0.f, 0.f, 1.f},
        {-1.f, -1.f, 1.f, 0.f, 0.f, 1.f},
        { 1.f,  1.f, 1.f, 0.f, 0.f, 1.f},
        {-1.f,  1.f, 1.f, 0.f, 0.f, 1.f},
    };
    std::memcpy(mem.ptr_at(kVbVa), quad, sizeof(quad));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ops.lookup_bo_gen = slab_lookup_bo_gen;
    cfg.mem_ctx = &mem;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v134";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    (void)vulkend_register_phys_slab(dev, mem.base, mem.size, 0x80000000ULL);

    const uint8_t kVsTag[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const uint8_t kFsTag[8] = {8, 7, 6, 5, 4, 3, 2, 1};

    vulkend_vertex_binding_t vb{};
    vb.binding = 0;
    vb.stride = sizeof(Vert);
    vb.guest_va = kVbVa;
    vb.size_bytes = sizeof(quad);

    vulkend_vertex_attr_t attrs[2] = {};
    attrs[0].location = 0;
    attrs[0].binding = 0;
    attrs[0].offset = 0;
    attrs[0].format = VK_FORMAT_R32G32_SFLOAT;
    attrs[1].location = 1;
    attrs[1].binding = 0;
    attrs[1].offset = 8;
    attrs[1].format = VK_FORMAT_R32G32B32A32_SFLOAT;

    vulkend_texture_desc_t tex{};
    tex.slot = 0;
    tex.guest_va = kTexVa;
    tex.width = kW;
    tex.height = kH;
    tex.mali_format = 187u; /* RGBA8_UNORM */
    tex.block_format = VULKEND_BLOCK_LINEAR;
    tex.row_stride = kW * 4u;
    tex.mip_levels = 1u;
    tex.array_layers = 1u;

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = kW;
    pass.height = kH;
    pass.vs_code = kVsTag;
    pass.vs_code_bytes = sizeof(kVsTag);
    pass.fs_code = kFsTag;
    pass.fs_code_bytes = sizeof(kFsTag);
    pass.rt_count = 1;
    pass.rts[0].guest_va = kRtVa;
    pass.rts[0].mali_format = 187u;
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].row_stride = kW * 4u;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].write_mask = 0xFu;
    pass.texture_count = 1;
    pass.textures = &tex;
    pass.viewport = {0.f, 0.f, static_cast<float>(kW), static_cast<float>(kH), 0.f, 1.f};
    pass.scissor = {{0, 0}, {kW, kH}};
    pass.vertex_bindings = &vb;
    pass.vertex_binding_count = 1;
    pass.vertex_attrs = attrs;
    pass.vertex_attr_count = 2;
    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.vertex_count = 6;
    pass.instance_count = 1;
    pass.cull_mode = VK_CULL_MODE_NONE;
    pass.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;

    /* Batch 1: warm static texture kTexVa and render to kRtVa (async submit). */
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

    /* Unrelated flush_va_range on kUnrelVa must be a fast no-op (no sync submit, no flush_va_range slice). */
    CHECK(vulkend_flush_va_range(dev, 0u, kUnrelVa, 4096u) == 0);

    /* Batch 2 & 3: draw again sampling kTexVa -> must hit bo_gen_hits with epoch_miss=0
     * and cycle async slots to emit hardware-calibrated gpu_batch slices. */
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    vulkend_device_destroy(dev);

    const std::string json = read_file_to_string(trace_path);
    std::remove(trace_path);
    unsetenv("VULKEND_TRACE_JSON");
    unsetenv("VULKEND_LAZY_FLUSH");

    const uint64_t bo_gen_hits = parse_json_u64(json, "bo_gen_hits");
    CHECK(bo_gen_hits >= 2u);
    CHECK(json.find("\"epoch_miss\":0") != std::string::npos);
    CHECK(json.find("\"epoch_miss\":1") == std::string::npos);
    CHECK(json.find("\"flush_va_range\"") == std::string::npos);
    CHECK(json.find("\"gpu_batch\"") != std::string::npos);
    CHECK(json.find("\"launch_us\":") != std::string::npos);
    std::printf("  PASS (bo_gen_hits=%llu, calibrated launch_us present)\n",
                static_cast<unsigned long long>(bo_gen_hits));
}

} // namespace

int main() {
    test_bda_writable_overlap();
    test_targeted_flush_and_calibrated_gpu_ts();
    std::printf("ALL test_vulkend_v134 TESTS PASSED\n");
    return 0;
}

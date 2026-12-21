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

struct ProviderFlags {
    bool report_bda_store = false;
};

static int test_translate_spirv(void *user, const vulkend_shader_request_t *req,
                                vulkend_spirv_output_t *out) {
    auto *pf = static_cast<ProviderFlags *>(user);
    std::memset(out, 0, sizeof(*out));
    const uint32_t *src = nullptr;
    size_t words = 0;
    if (req->stage == VULKEND_STAGE_VERTEX) {
        src = kVertSpv;
        words = sizeof(kVertSpv) / sizeof(kVertSpv[0]);
    } else if (req->stage == VULKEND_STAGE_FRAGMENT) {
        src = kFragSpv;
        words = sizeof(kFragSpv) / sizeof(kFragSpv[0]);
        out->uses_bda_store = pf ? pf->report_bda_store : false;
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

struct Vertex {
    float x, y;
    float r, g, b, a;
};

static uint64_t parse_json_u64(const std::string &json, const std::string &key) {
    const std::string needle = "\"" + key + "\":";
    size_t pos = json.rfind(needle);
    CHECK(pos != std::string::npos);
    pos += needle.size();
    return std::strtoull(json.c_str() + pos, nullptr, 10);
}

static std::string read_file_to_string(const char *path) {
    std::ifstream ifs(path);
    CHECK(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

/* Verify compact GPU descriptor walk on uses_bda_tex_or_attr passes, SRDT bo_gen
 * O(1) fast-hit, uses_bda_store gating of uma_write_epoch_, and Kernel Ioctls
 * external Perfetto trace track emission. */
static void test_compact_gpu_desc_walk_srdt_bo_gen_and_external_trace() {
    std::printf("Test 1: compact GPU desc walk, uses_bda_store epoch gating, SRDT bo_gen fast-hit, and external trace...\n");
    char trace_path[256];
    std::snprintf(trace_path, sizeof(trace_path), "/tmp/test_vulkend_v131_%d.json",
                  static_cast<int>(getpid()));
    std::remove(trace_path);

    setenv("VULKEND_LAZY_D2H", "1", 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    setenv("VULKEND_PERSISTENT_GPU_PT", "1", 1);
    setenv("VULKEND_BO_GEN", "1", 1);
    setenv("VULKEND_DISK_CACHE", "0", 1);
    setenv("VULKEND_TRACE_JSON", trace_path, 1);

    SlabMem mem(4u * 1024u * 1024u);
    ProviderFlags pf{};
    pf.report_bda_store = false;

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
    prov.name = "test_v131";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, &pf, 100) == 0);

    const int reg_rc = vulkend_register_phys_slab(dev, mem.base, mem.size, 0x80000000ULL);
    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;

    const uint32_t kW = 16, kH = 16;
    const uint64_t kRtVa = mem.va_base + 0x10000ULL;
    const uint64_t kVbVa = mem.va_base + 0x18000ULL;
    const uint64_t kTexVa = mem.va_base + 0x20000ULL;
    const uint64_t kSrdtVa = mem.va_base + 0x30000ULL;
    const uint64_t kTblVa = mem.va_base + 0x31000ULL;
    const uint64_t kBufVa = mem.va_base + 0x32000ULL;

    if (reg_rc == 0) {
        CHECK(vulkend_notify_va_map(dev, 0u, kRtVa, mem.ptr_at(kRtVa), 0x4000u, rw) == 0);
        CHECK(vulkend_notify_va_map(dev, 0u, kVbVa, mem.ptr_at(kVbVa), 0x1000u, rw) == 0);
        CHECK(vulkend_notify_va_map(dev, 0u, kTexVa, mem.ptr_at(kTexVa), 0x4000u, rw) == 0);
        CHECK(vulkend_notify_va_map(dev, 0u, kSrdtVa, mem.ptr_at(kSrdtVa), 0x4000u, rw) == 0);
    }

    static const Vertex kCyanQuad[6] = {
        {-1.f, -1.f, 0.f, 1.f, 1.f, 1.f},
        { 1.f, -1.f, 0.f, 1.f, 1.f, 1.f},
        { 1.f,  1.f, 0.f, 1.f, 1.f, 1.f},
        {-1.f, -1.f, 0.f, 1.f, 1.f, 1.f},
        { 1.f,  1.f, 0.f, 1.f, 1.f, 1.f},
        {-1.f,  1.f, 0.f, 1.f, 1.f, 1.f},
    };
    std::memcpy(mem.ptr_at(kVbVa), kCyanQuad, sizeof(kCyanQuad));

    /* Populate a 1-table guest SRDT pointing to a 1-entry buffer descriptor. */
    uint32_t bufs[8] = {};
    bufs[0] = 9u | (1u << 4);
    bufs[1] = 256u;
    bufs[2] = static_cast<uint32_t>(kBufVa);
    bufs[3] = static_cast<uint32_t>(kBufVa >> 32);
    std::memcpy(mem.ptr_at(kTblVa), bufs, sizeof(bufs));

    uint32_t srdt[4] = {};
    srdt[0] = static_cast<uint32_t>(kTblVa);
    srdt[1] = (static_cast<uint32_t>(kTblVa >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[2] = sizeof(bufs);
    std::memcpy(mem.ptr_at(kSrdtVa), srdt, sizeof(srdt));

    /* Populate a 16x16 RGBA8 texture in guest memory. */
    uint8_t *tex_px = mem.ptr_at(kTexVa);
    for (size_t i = 0; i < kW * kH * 4u; i += 4u) {
        tex_px[i + 0] = 200u;
        tex_px[i + 1] = 100u;
        tex_px[i + 2] = 50u;
        tex_px[i + 3] = 255u;
    }

    static const uint8_t kVsTagRo[16] = {131, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    static const uint8_t kFsTagRo[16] = {131, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35};

    vulkend_vertex_binding_t vb{};
    vb.binding = 0;
    vb.stride = sizeof(Vertex);
    vb.guest_va = kVbVa;
    vb.size_bytes = sizeof(kCyanQuad);
    vulkend_vertex_attr_t attrs[2] = {
        {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u},
        {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u},
    };

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0;
    pass.width = kW;
    pass.height = kH;
    pass.sample_count = 1u;
    pass.vs_code = kVsTagRo;
    pass.vs_code_bytes = sizeof(kVsTagRo);
    pass.fs_code = kFsTagRo;
    pass.fs_code_bytes = sizeof(kFsTagRo);
    pass.vs_srdt_va = kSrdtVa;
    pass.vs_srt_table_count = 1u;
    pass.fs_srdt_va = kSrdtVa;
    pass.fs_srt_table_count = 1u;
    pass.vs_use_bda_attr = true;
    pass.frag_use_bda_tex = true;

    pass.rt_count = 1;
    pass.rts[0].guest_va = kRtVa;
    pass.rts[0].mali_format = 187u;
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].row_stride = kW * 4u;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[3] = 1.0f;
    pass.rts[0].write_mask = 0xFu;

    vulkend_texture_desc_t tex{};
    tex.slot = 0;
    tex.guest_va = kTexVa;
    tex.width = kW;
    tex.height = kH;
    tex.mali_format = 187u;
    tex.block_format = VULKEND_BLOCK_LINEAR;
    tex.row_stride = kW * 4u;
    tex.mip_levels = 1u;
    tex.array_layers = 1u;
    pass.texture_count = 1;
    pass.textures = &tex;

    pass.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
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

    /* Record an external kernel ioctl slice on track 3 (Kernel Ioctls). */
    const uint64_t ext_t0 = vulkend_trace_now_us(dev);
    CHECK(ext_t0 > 0u);

    /* Batch 1: 2 consecutive draws in one batch -> compact GPU desc walk + table reuse. */
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    /* Verify rendered cyan pixels. */
    const uint8_t *rt_px = mem.ptr_at(kRtVa);
    CHECK(rt_px[0] <= 5u && rt_px[1] >= 250u && rt_px[2] >= 250u && rt_px[3] >= 250u);

    /* Batch 2: another read-only graphics pass. Because Batch 1 had uses_bda_store=false,
     * uma_write_epoch_ was NOT bumped, so both SRDT bo_gen and texture bo_gen must hit! */
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    const uint64_t ext_t1 = vulkend_trace_now_us(dev);
    vulkend_record_external_trace_slice(dev, "ioctl_group_submit", "kernel.ioctl", 3u,
                                        ext_t0, ext_t1 >= ext_t0 ? (ext_t1 - ext_t0) : 1u,
                                        "group", 7u, "queues", 1u);

    vulkend_device_destroy(dev);

    const std::string json = read_file_to_string(trace_path);
    std::remove(trace_path);

    /* Pillar 4: Kernel Ioctls track + external slice + tex_upload args. */
    CHECK(json.find("\"Kernel Ioctls\"") != std::string::npos);
    CHECK(json.find("\"ioctl_group_submit\"") != std::string::npos);
    CHECK(json.find("\"epoch_miss\"") != std::string::npos);
    CHECK(json.find("\"hashed_bytes\"") != std::string::npos);

    /* Pillar 2: SRDT bo_gen O(1) fast-hit must fire (> 0). */
    const uint64_t srdt_bg_hits = parse_json_u64(json, "srdt_bo_gen_hits");
    CHECK(srdt_bg_hits > 0u);

    /* Pillar 1: read-only graphics passes must NOT falsely bump uma_write_epoch_,
     * so Batch 2 hits texture bo_gen_hits (> 0) with zero BDA faults. */
    const uint64_t bo_gen_hits = parse_json_u64(json, "bo_gen_hits");
    const uint64_t bda_faults = parse_json_u64(json, "bda_faults");
    CHECK(bo_gen_hits > 0u);
    CHECK(bda_faults == 0u);

    if (reg_rc == 0) {
        const uint64_t gpu_desc_walk = parse_json_u64(json, "gpu_desc_walk");
        const uint64_t bda_tbl_reuse = parse_json_u64(json, "bda_tbl_reuse");
        CHECK(gpu_desc_walk >= 2u);
        CHECK(bda_tbl_reuse >= 1u);
    }

    unsetenv("VULKEND_TRACE_JSON");
    std::printf("  PASS (srdt_bo_gen_hits=%llu, bo_gen_hits=%llu)\n",
                static_cast<unsigned long long>(srdt_bg_hits),
                static_cast<unsigned long long>(bo_gen_hits));
}

/* Verify that when a graphics shader DOES report uses_bda_store=true,
 * uma_write_epoch_ IS bumped so a subsequent pass does not false-hit stale bo_gen. */
static void test_uses_bda_store_true_bumps_uma_write_epoch() {
    std::printf("Test 2: uses_bda_store=true bumps uma_write_epoch_ and invalidates stale bo_gen...\n");
    char trace_path[256];
    std::snprintf(trace_path, sizeof(trace_path), "/tmp/test_vulkend_v131_store_%d.json",
                  static_cast<int>(getpid()));
    std::remove(trace_path);

    setenv("VULKEND_LAZY_D2H", "1", 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "0", 1);
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    setenv("VULKEND_PERSISTENT_GPU_PT", "1", 1);
    setenv("VULKEND_BO_GEN", "1", 1);
    setenv("VULKEND_DISK_CACHE", "0", 1);
    setenv("VULKEND_TRACE_JSON", trace_path, 1);

    SlabMem mem(4u * 1024u * 1024u);
    ProviderFlags pf{};
    pf.report_bda_store = true;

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
    prov.name = "test_v131_store";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, &pf, 100) == 0);

    const uint32_t kW = 16, kH = 16;
    const uint64_t kRtVa = mem.va_base + 0x10000ULL;
    const uint64_t kVbVa = mem.va_base + 0x18000ULL;
    const uint64_t kTexVa = mem.va_base + 0x20000ULL;

    static const Vertex kQuad[6] = {
        {-1.f, -1.f, 1.f, 0.f, 0.f, 1.f},
        { 1.f, -1.f, 1.f, 0.f, 0.f, 1.f},
        { 1.f,  1.f, 1.f, 0.f, 0.f, 1.f},
        {-1.f, -1.f, 1.f, 0.f, 0.f, 1.f},
        { 1.f,  1.f, 1.f, 0.f, 0.f, 1.f},
        {-1.f,  1.f, 1.f, 0.f, 0.f, 1.f},
    };
    std::memcpy(mem.ptr_at(kVbVa), kQuad, sizeof(kQuad));
    std::memset(mem.ptr_at(kTexVa), 0x77, kW * kH * 4u);

    static const uint8_t kVsTagRw[16] = {131, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65};
    static const uint8_t kFsTagRw[16] = {131, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85};

    vulkend_vertex_binding_t vb{};
    vb.binding = 0;
    vb.stride = sizeof(Vertex);
    vb.guest_va = kVbVa;
    vb.size_bytes = sizeof(kQuad);
    vulkend_vertex_attr_t attrs[2] = {
        {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u},
        {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u},
    };

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0;
    pass.width = kW;
    pass.height = kH;
    pass.sample_count = 1u;
    pass.vs_code = kVsTagRw;
    pass.vs_code_bytes = sizeof(kVsTagRw);
    pass.fs_code = kFsTagRw;
    pass.fs_code_bytes = sizeof(kFsTagRw);
    pass.vs_use_bda_attr = true;
    pass.frag_use_bda_tex = true;

    pass.rt_count = 1;
    pass.rts[0].guest_va = kRtVa;
    pass.rts[0].mali_format = 187u;
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].row_stride = kW * 4u;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].write_mask = 0xFu;

    vulkend_texture_desc_t tex{};
    tex.slot = 0;
    tex.guest_va = kTexVa;
    tex.width = kW;
    tex.height = kH;
    tex.mali_format = 187u;
    tex.block_format = VULKEND_BLOCK_LINEAR;
    tex.row_stride = kW * 4u;
    tex.mip_levels = 1u;
    tex.array_layers = 1u;
    pass.texture_count = 1;
    pass.textures = &tex;

    pass.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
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

    /* Batch 1: shader has uses_bda_store=true -> bumps uma_write_epoch_ on flush. */
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    /* Batch 2: texture bo_gen stays constant (=1), so it MUST miss epoch and NOT hit bo_gen_hits! */
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    vulkend_device_destroy(dev);

    const std::string json = read_file_to_string(trace_path);
    std::remove(trace_path);

    const uint64_t bo_gen_hits = parse_json_u64(json, "bo_gen_hits");
    CHECK(bo_gen_hits == 0u);
    CHECK(json.find("\"epoch_miss\":1") != std::string::npos);

    unsetenv("VULKEND_TRACE_JSON");
    std::printf("  PASS (bo_gen_hits=0, epoch_miss=1 verified)\n");
}

} // namespace

int main() {
    test_compact_gpu_desc_walk_srdt_bo_gen_and_external_trace();
    test_uses_bda_store_true_bumps_uma_write_epoch();
    std::printf("ALL test_vulkend_v131 CHECKS PASSED\n");
    return 0;
}

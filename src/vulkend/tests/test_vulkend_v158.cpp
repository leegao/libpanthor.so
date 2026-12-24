/**
 * Checkpoint v158 regression test:
 *   1. P8.2b out_attr_buf_tables_mask in decode_srt_tables_ex: verifies only tables
 *      referenced by PendingSrtAttr (desc_type==5) are marked in the mask.
 *   2. P8.2b ignore_non_attr_bufs SRDT cache invariance: verifies that mutating a
 *      dynamic UBO buffer (desc_type==9) in a non-attribute table produces ZERO
 *      srdt_miss_pay cache misses across batches, while mutating a vertex attribute
 *      buffer in an attribute-referenced table properly invalidates the cache.
 *   3. v158 default VULKEND_LAZY_FLUSH=0 everywhere + host_present_copy= GPU pass
 *      telemetry in [vulkend:prof:gpu_passes].
 */
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend/vulkend_shader_provider.h"
#include "vulkend_csf_internal.h"
#include "vulkend_csf_v10_v14_gen.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace {

static const uint32_t kVertSpv[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x0000002d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000016, 0x00000022, 0x00030003,
    0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00050005, 0x0000000c,
    0x00736f70, 0x00000000, 0x00000000, 0x00060005, 0x00000014, 0x505f6c67, 0x65567265, 0x78657472,
    0x00000000, 0x00060006, 0x00000014, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006,
    0x00000014, 0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x00000014,
    0x00000002, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x00000014, 0x00000003,
    0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x00000016, 0x00000000, 0x00060005,
    0x00000022, 0x565f6c67, 0x65747265, 0x64497878, 0x00000000, 0x00030047, 0x00000014, 0x00000002,
    0x00050048, 0x00000014, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x00000014, 0x00000001,
    0x0000000b, 0x00000001, 0x00050048, 0x00000014, 0x00000002, 0x0000000b, 0x00000003, 0x00050048,
    0x00000014, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000022, 0x0000000b, 0x0000002a,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x00000008, 0x00000020, 0x00000000,
    0x0004002b, 0x00000008, 0x00000009, 0x00000003, 0x0004001c, 0x0000000a, 0x00000007, 0x00000009,
    0x00040020, 0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006, 0x0000000d, 0xbf800000,
    0x0005002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b, 0x00000006, 0x0000000f,
    0x40400000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d, 0x0005002c, 0x00000007,
    0x00000011, 0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012, 0x0000000e, 0x00000010,
    0x00000011, 0x00040017, 0x00000013, 0x00000006, 0x00000004, 0x0004002b, 0x00000008, 0x00000017,
    0x00000001, 0x0004001c, 0x00000018, 0x00000006, 0x00000017, 0x0006001e, 0x00000014, 0x00000013,
    0x00000006, 0x00000018, 0x00000018, 0x00040020, 0x00000015, 0x00000003, 0x00000014, 0x0004003b,
    0x00000015, 0x00000016, 0x00000003, 0x00040015, 0x00000019, 0x00000020, 0x00000001, 0x0004002b,
    0x00000019, 0x0000001a, 0x00000000, 0x00040020, 0x00000021, 0x00000001, 0x00000019, 0x0004003b,
    0x00000021, 0x00000022, 0x00000001, 0x00040020, 0x00000024, 0x00000007, 0x00000007, 0x0004002b,
    0x00000006, 0x00000027, 0x00000000, 0x0004002b, 0x00000006, 0x00000028, 0x3f800000, 0x00040020,
    0x0000002b, 0x00000003, 0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000007, 0x0003003e, 0x0000000c,
    0x00000012, 0x0004003d, 0x00000019, 0x00000023, 0x00000022, 0x00050041, 0x00000024, 0x00000025,
    0x0000000c, 0x00000023, 0x0004003d, 0x00000007, 0x00000026, 0x00000025, 0x00050051, 0x00000006,
    0x00000029, 0x00000026, 0x00000000, 0x00050051, 0x00000006, 0x0000002a, 0x00000026, 0x00000001,
    0x00070050, 0x00000013, 0x0000002c, 0x00000029, 0x0000002a, 0x00000027, 0x00000028, 0x00050041,
    0x0000002b, 0x00000020, 0x00000016, 0x0000001a, 0x0003003e, 0x00000020, 0x0000002c, 0x000100fd,
    0x00010038
};

static const uint32_t kFragSpv[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x0000000e, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x00030010, 0x00000004,
    0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000,
    0x00040005, 0x00000009, 0x0074756f, 0x00000000, 0x00040047, 0x00000009, 0x0000001e, 0x00000000,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007,
    0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x0004002b, 0x00000006, 0x0000000a, 0x00000000,
    0x0004002b, 0x00000006, 0x0000000b, 0x3f800000, 0x0007002c, 0x00000007, 0x0000000c, 0x0000000a,
    0x0000000b, 0x0000000a, 0x0000000b, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x0003003e, 0x00000009, 0x0000000c, 0x000100fd, 0x00010038
};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t gpu_va = 0x10000000ULL;

    bool init(size_t bytes) {
        size = bytes;
        void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, bytes);
        return true;
    }
    ~SlabMem() {
        if (base) munmap(base, size);
    }
};

static bool slab_lookup_page(void *ctx, uint32_t as_nr, uint64_t gpu_va,
                             vulkend_page_info_t *out) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(ctx);
    if (!m || !out) return false;
    if (gpu_va < m->gpu_va || gpu_va >= m->gpu_va + m->size) return false;
    uint64_t page_off = (gpu_va - m->gpu_va) & ~0xFFFULL;
    out->host_ptr = m->base + page_off;
    out->phys_addr = 0x80000000ULL + page_off;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out->valid = true;
    return true;
}

static bool slab_lookup_range(void *ctx, uint32_t as_nr, uint64_t gpu_va,
                              size_t len, void **out_ptr, uint32_t *out_perms) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(ctx);
    if (!m || !out_ptr) return false;
    if (gpu_va < m->gpu_va || gpu_va + len > m->gpu_va + m->size) return false;
    *out_ptr = m->base + (gpu_va - m->gpu_va);
    if (out_perms) *out_perms = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static int stub_translate(void *ctx, const vulkend_shader_request_t *req,
                          vulkend_spirv_output_t *out) {
    (void)ctx;
    const uint32_t *src = (req->stage == VULKEND_STAGE_VERTEX) ? kVertSpv : kFragSpv;
    const size_t nwords = (req->stage == VULKEND_STAGE_VERTEX)
                              ? (sizeof(kVertSpv) / sizeof(uint32_t))
                              : (sizeof(kFragSpv) / sizeof(uint32_t));
    auto *copy = static_cast<uint32_t *>(std::malloc(nwords * sizeof(uint32_t)));
    if (!copy) return -1;
    std::memcpy(copy, src, nwords * sizeof(uint32_t));
    out->words = copy;
    out->word_count = nwords;
    return 0;
}

static void stub_free(void *ctx, vulkend_spirv_output_t *spv) {
    (void)ctx;
    if (!spv) return;
    std::free(spv->words);
    spv->words = nullptr;
    spv->word_count = 0;
}

static std::string capture_stderr(const std::function<void()> &fn) {
    int pipefd[2] = {-1, -1};
    CHECK(pipe(pipefd) == 0);
    std::fflush(stderr);
    int saved = dup(STDERR_FILENO);
    CHECK(saved >= 0);
    CHECK(dup2(pipefd[1], STDERR_FILENO) >= 0);
    close(pipefd[1]);
    fn();
    std::fflush(stderr);
    CHECK(dup2(saved, STDERR_FILENO) >= 0);
    close(saved);
    std::string out;
    char buf[4096];
    for (;;) {
        ssize_t n = read(pipefd[0], buf, sizeof(buf));
        if (n <= 0) break;
        out.append(buf, static_cast<size_t>(n));
    }
    close(pipefd[0]);
    return out;
}

static uint64_t parse_u64_field(const std::string &line, const char *key) {
    std::string needle = std::string(key) + "=";
    size_t pos = line.find(needle);
    if (pos == std::string::npos) return 0u;
    pos += needle.size();
    return std::strtoull(line.c_str() + pos, nullptr, 10);
}

/* Pack a Mali Valhall v11 Resource descriptor (16 bytes) pointing to a table of `count` 32B entries. */
static void write_resource_desc(uint8_t *dst, uint64_t table_va, uint32_t count) {
    uint32_t w[4] = {};
    w[0] = static_cast<uint32_t>(table_va & 0xFFFFFFFFULL);
    w[1] = static_cast<uint32_t>((table_va >> 32) & 0x00FFFFFFULL) | (1u << 24); /* contains_descriptors=1 */
    w[2] = count * 32u;
    w[3] = 0u;
    std::memcpy(dst, w, sizeof(w));
}

/* Pack a Mali Valhall v11 Buffer descriptor (32 bytes, desc_type == 9). */
static void write_buffer_desc(uint8_t *dst, uint64_t buf_va, uint32_t size_bytes, uint32_t stride) {
    uint32_t w[8] = {};
    w[0] = 9u; /* type=9 (Buffer), buffer_type=0 */
    w[1] = size_bytes;
    w[2] = static_cast<uint32_t>(buf_va & 0xFFFFFFFFULL);
    w[3] = static_cast<uint32_t>(buf_va >> 32);
    w[4] = stride;
    std::memcpy(dst, w, sizeof(w));
}

/* Pack a Mali Valhall v11 Attribute descriptor (32 bytes, desc_type == 5). */
static void write_attr_desc(uint8_t *dst, uint32_t buf_table, uint32_t buf_index,
                            uint32_t offset, uint32_t stride) {
    uint32_t w[8] = {};
    w[0] = 5u | (0x10u << 10); /* type=5 (Attribute), format=0x10 */
    w[1] = (buf_table & 0x3Fu);
    w[2] = offset;
    w[3] = buf_index;
    w[4] = stride;
    std::memcpy(dst, w, sizeof(w));
}

static void test_p8_2b_unit_attr_mask() {
    SlabMem slab;
    CHECK(slab.init(512u * 1024u));

    vulkend_mem_ops_t ops{};
    ops.lookup_page = slab_lookup_page;
    ops.lookup_range = slab_lookup_range;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &slab);
    CHECK(mem != nullptr);

    const uint64_t srdt_va = slab.gpu_va + 0x1000u;
    const uint64_t tbl0_va = slab.gpu_va + 0x2000u; /* Attr (entry 0 -> tbl0, idx 1) + VB Buf (entry 1) */
    const uint64_t tbl1_va = slab.gpu_va + 0x3000u; /* Dynamic UBO Buf (entry 0) */
    const uint64_t vb_va   = slab.gpu_va + 0x20000u;
    const uint64_t ubo_va  = slab.gpu_va + 0x30000u;

    write_resource_desc(slab.base + 0x1000u, tbl0_va, 2u);
    write_resource_desc(slab.base + 0x1010u, tbl1_va, 1u);
    write_attr_desc(slab.base + 0x2000u, /*buf_table=*/0u, /*buf_index=*/1u, 0u, 16u);
    write_buffer_desc(slab.base + 0x2020u, vb_va, 4096u, 16u);
    write_buffer_desc(slab.base + 0x3000u, ubo_va, 256u, 0u);

    uint64_t attr_mask = 0xDEADBEEFULL;
    vulkend::gpu::SrtTableCacheLookup lookup{};
    lookup.out_attr_buf_tables_mask = &attr_mask;
    std::vector<vulkend::gpu::SrtTable> tables;
    CHECK(vulkend::gpu::decode_srt_tables_ex(mem, 11u, 1u, srdt_va, 2u, false, &lookup,
                                             &tables, nullptr, nullptr));
    CHECK(tables.size() == 2u);
    CHECK(attr_mask == 1ULL); /* Only table 0 is referenced by an Attribute descriptor! */
    CHECK(tables[0].textures.size() == 1u);
    CHECK(tables[0].textures[0].is_attr);
    CHECK(tables[0].textures[0].plane_va == vb_va);

    vulkend_mem_destroy(mem);
}

static void test_p8_2b_srdt_cache_and_v158_defaults() {
    unsetenv("VULKEND_LAZY_FLUSH");
    setenv("VULKEND_PROFILE", "2", 1);
    setenv("VULKEND_GPU_PASS_TIMING", "1", 1);
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    setenv("VULKEND_PERSISTENT_GPU_PT", "1", 1);

    SlabMem slab;
    CHECK(slab.init(2u * 1024u * 1024u));

    const uint64_t rt_va   = slab.gpu_va + 0x10000u;
    const uint64_t srdt_va = slab.gpu_va + 0x20000u;
    const uint64_t tbl0_va = slab.gpu_va + 0x21000u;
    const uint64_t tbl1_va = slab.gpu_va + 0x22000u;
    const uint64_t vb_va1  = slab.gpu_va + 0x30000u;
    const uint64_t vb_va2  = slab.gpu_va + 0x31000u;
    const uint64_t ubo_va1 = slab.gpu_va + 0x40000u;
    const uint64_t ubo_va2 = slab.gpu_va + 0x41000u;

    write_resource_desc(slab.base + 0x20000u, tbl0_va, 2u);
    write_resource_desc(slab.base + 0x20010u, tbl1_va, 1u);
    write_attr_desc(slab.base + 0x21000u, /*buf_table=*/0u, /*buf_index=*/1u, 0u, 16u);
    write_buffer_desc(slab.base + 0x21020u, vb_va1, 4096u, 16u);
    write_buffer_desc(slab.base + 0x22000u, ubo_va1, 256u, 0u);

    static const uint64_t kVsCode[1] = {0x1111222233334444ULL};
    static const uint64_t kFsCode[1] = {0x5555666677778888ULL};

    auto make_pass = [&]() -> vulkend_graphics_pass_t {
        vulkend_graphics_pass_t p{};
        p.as_nr = 1u;
        p.width = 16u;
        p.height = 16u;
        p.sample_count = 1u;
        p.rt_count = 1u;
        p.rts[0].guest_va = rt_va;
        p.rts[0].mali_format = 187u; /* RGBA8_UNORM */
        p.rts[0].row_stride = 64u;
        p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        p.rts[0].clear_color[1] = 1.0f;
        p.rts[0].clear_color[3] = 1.0f;
        p.vs_code = reinterpret_cast<const uint8_t *>(kVsCode);
        p.vs_code_bytes = sizeof(kVsCode);
        p.vs_code_hash = 0x15800001ULL;
        p.fs_code = reinterpret_cast<const uint8_t *>(kFsCode);
        p.fs_code_bytes = sizeof(kFsCode);
        p.fs_code_hash = 0x15800002ULL;
        p.vs_srdt_va = srdt_va;
        p.vs_srt_table_count = 2u;
        p.vs_use_bda_attr = true;
        p.vertex_count = 3u;
        p.instance_count = 1u;
        p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        p.cull_mode = VK_CULL_MODE_NONE;
        p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        p.viewport = {0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f};
        p.scissor = {{0, 0}, {16u, 16u}};
        return p;
    };

    uint64_t miss_pay_after_ubo_churn = 999u;
    uint64_t miss_pay_after_vb_change = 0u;
    bool found_summary = false;
    bool found_hp_copy_metric = false;
    uint64_t batches = 0u;
    uint64_t coalesced_submits = 999u;

    /* Phase A: 2 draws across separate batches with dynamic UBO VA mutation in Table 1. */
    std::string log_a = capture_stderr([&]() {
        vulkend_config_t cfg{};
        cfg.gpu_arch = 11u;
        cfg.gpu_id = 0xB8A20000u;
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.enable_async_batching = true;
        cfg.mem_ctx = &slab;
        cfg.mem_ops.lookup_page = slab_lookup_page;
        cfg.mem_ops.lookup_range = slab_lookup_range;
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        vulkend_shader_provider_ops_t prov{};
        prov.name = "test_v158";
        prov.translate_to_spirv = stub_translate;
        prov.free_spirv = stub_free;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
        (void)vulkend_register_phys_slab(dev, slab.base, slab.size, slab.gpu_va);
        (void)vulkend_notify_va_map(dev, 1u, slab.gpu_va, slab.base, slab.size,
                                    VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC);

        vulkend_graphics_pass_t p1 = make_pass();
        CHECK(vulkend_exec_graphics(dev, &p1) == 0);
        CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

        /* Mutate dynamic UBO in Table 1 (NOT referenced by any Attribute descriptor). */
        write_buffer_desc(slab.base + 0x22000u, ubo_va2, 256u, 0u);

        vulkend_graphics_pass_t p2 = make_pass();
        p2.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
        CHECK(vulkend_exec_graphics(dev, &p2) == 0);
        CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
        vulkend_device_destroy(dev);
    });

    size_t pos = 0;
    while (pos < log_a.size()) {
        size_t nl = log_a.find('\n', pos);
        std::string line = (nl == std::string::npos) ? log_a.substr(pos) : log_a.substr(pos, nl - pos);
        if (line.find("[vulkend:prof:summary]") != std::string::npos) {
            found_summary = true;
            batches = parse_u64_field(line, "batches");
            coalesced_submits = parse_u64_field(line, "coalesced_submits");
            miss_pay_after_ubo_churn = parse_u64_field(line, "srdt_miss_pay");
        }
        if (line.find("[vulkend:prof:gpu_passes]") != std::string::npos) {
            if (line.find("host_present_copy=") != std::string::npos) {
                found_hp_copy_metric = true;
            }
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }

    CHECK(found_summary);
    CHECK(found_hp_copy_metric);
    CHECK(coalesced_submits == 0u);
    CHECK(batches >= 2u);
    CHECK(miss_pay_after_ubo_churn == 0u);

    /* Phase B: Now mutate Table 0's vertex attribute buffer VA — MUST trigger srdt_miss_pay >= 1! */
    write_buffer_desc(slab.base + 0x21020u, vb_va1, 4096u, 16u);
    write_buffer_desc(slab.base + 0x22000u, ubo_va1, 256u, 0u);
    std::string log_b = capture_stderr([&]() {
        vulkend_config_t cfg{};
        cfg.gpu_arch = 11u;
        cfg.gpu_id = 0xB8A20000u;
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.enable_async_batching = true;
        cfg.mem_ctx = &slab;
        cfg.mem_ops.lookup_page = slab_lookup_page;
        cfg.mem_ops.lookup_range = slab_lookup_range;
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        vulkend_shader_provider_ops_t prov{};
        prov.name = "test_v158";
        prov.translate_to_spirv = stub_translate;
        prov.free_spirv = stub_free;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
        (void)vulkend_register_phys_slab(dev, slab.base, slab.size, slab.gpu_va);
        (void)vulkend_notify_va_map(dev, 1u, slab.gpu_va, slab.base, slab.size,
                                    VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC);

        vulkend_graphics_pass_t p1 = make_pass();
        CHECK(vulkend_exec_graphics(dev, &p1) == 0);
        CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

        /* Mutate vertex attribute buffer in Table 0 (referenced by Attribute descriptor!). */
        write_buffer_desc(slab.base + 0x21020u, vb_va2, 4096u, 16u);

        vulkend_graphics_pass_t p2 = make_pass();
        p2.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
        CHECK(vulkend_exec_graphics(dev, &p2) == 0);
        CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
        vulkend_device_destroy(dev);
    });

    pos = 0;
    while (pos < log_b.size()) {
        size_t nl = log_b.find('\n', pos);
        std::string line = (nl == std::string::npos) ? log_b.substr(pos) : log_b.substr(pos, nl - pos);
        if (line.find("[vulkend:prof:summary]") != std::string::npos) {
            miss_pay_after_vb_change = parse_u64_field(line, "srdt_miss_pay");
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    CHECK(miss_pay_after_vb_change >= 1u);

    unsetenv("VULKEND_PROFILE");
    unsetenv("VULKEND_GPU_PASS_TIMING");
    unsetenv("VULKEND_FAST_UMA_DESC");
    unsetenv("VULKEND_PERSISTENT_GPU_PT");

    std::printf("PASS test_vulkend_v158 (ubo_churn_miss_pay=%llu vb_change_miss_pay=%llu "
                "batches=%llu coalesced_submits=%llu host_present_copy_metric=%d)\n",
                static_cast<unsigned long long>(miss_pay_after_ubo_churn),
                static_cast<unsigned long long>(miss_pay_after_vb_change),
                static_cast<unsigned long long>(batches),
                static_cast<unsigned long long>(coalesced_submits),
                found_hp_copy_metric ? 1 : 0);
}

}  // namespace

int main() {
    test_p8_2b_unit_attr_mask();
    test_p8_2b_srdt_cache_and_v158_defaults();
    return 0;
}

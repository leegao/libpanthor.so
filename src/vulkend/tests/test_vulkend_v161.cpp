/**
 * Checkpoint v161 regression test:
 *   1. P8.2c entry-level selective attribute-buffer SRDT hashing: verifies that
 *      mutating a dynamic UBO buffer descriptor co-located in the SAME SRT table
 *      as an attribute-referenced vertex buffer produces ZERO srdt_miss_pay cache
 *      misses, while mutating the attribute-referenced vertex buffer itself
 *      properly invalidates the cache.
 *   2. P9.1b mutable sRGB/UNORM counterpart direct-render matching and per-reason
 *      direct-render miss telemetry (hp_miss_fmt, hp_miss_ext, hp_miss_nacq,
 *      hp_miss_load, hp_miss_sem) in try_acquire_direct_host_rt_locked and
 *      [vulkend:prof:summary].
 */
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend/vulkend_shader_provider.h"
#include "vulkend_csf_internal.h"
#include "vulkend_runtime_internal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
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

static void write_resource_desc(uint8_t *dst, uint64_t table_va, uint32_t count) {
    uint32_t w[4] = {};
    w[0] = static_cast<uint32_t>(table_va & 0xFFFFFFFFULL);
    w[1] = static_cast<uint32_t>((table_va >> 32) & 0x00FFFFFFULL) | (1u << 24);
    w[2] = count * 32u;
    w[3] = 0u;
    std::memcpy(dst, w, sizeof(w));
}

static void write_buffer_desc(uint8_t *dst, uint64_t buf_va, uint32_t size_bytes, uint32_t stride) {
    uint32_t w[8] = {};
    w[0] = 9u;
    w[1] = size_bytes;
    w[2] = static_cast<uint32_t>(buf_va & 0xFFFFFFFFULL);
    w[3] = static_cast<uint32_t>(buf_va >> 32);
    w[4] = stride;
    std::memcpy(dst, w, sizeof(w));
}

static void write_attr_desc(uint8_t *dst, uint32_t buf_table, uint32_t buf_index,
                            uint32_t offset, uint32_t stride) {
    uint32_t w[8] = {};
    w[0] = 5u | (0x10u << 10);
    w[1] = (buf_table & 0x3Fu);
    w[2] = offset;
    w[3] = buf_index;
    w[4] = stride;
    std::memcpy(dst, w, sizeof(w));
}

static void test_p8_2c_same_table_selective_srdt_hashing() {
    setenv("VULKEND_PROFILE", "2", 1);
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    setenv("VULKEND_PERSISTENT_GPU_PT", "1", 1);

    SlabMem slab;
    CHECK(slab.init(2u * 1024u * 1024u));

    const uint64_t rt_va   = slab.gpu_va + 0x10000u;
    const uint64_t srdt_va = slab.gpu_va + 0x20000u;
    const uint64_t tbl0_va = slab.gpu_va + 0x21000u;
    const uint64_t vb_va1  = slab.gpu_va + 0x30000u;
    const uint64_t vb_va2  = slab.gpu_va + 0x31000u;
    const uint64_t ubo_va1 = slab.gpu_va + 0x40000u;
    const uint64_t ubo_va2 = slab.gpu_va + 0x41000u;
    const uint64_t ubo_va3 = slab.gpu_va + 0x42000u;

    /* Single table 0 containing BOTH the attribute-referenced VB (entry 1) and a
     * co-located dynamic UBO buffer descriptor (entry 2). Under v158 P8.2b table-level
     * hashing, mutating entry 2 caused srdt_miss_pay on every frame. Under v161 P8.2c
     * entry-level hashing, only (table 0, entry 1) is hashed. */
    write_resource_desc(slab.base + 0x20000u, tbl0_va, 3u);
    write_attr_desc(slab.base + 0x21000u, /*buf_table=*/0u, /*buf_index=*/1u, 0u, 16u);
    write_buffer_desc(slab.base + 0x21020u, vb_va1, 4096u, 16u);
    write_buffer_desc(slab.base + 0x21040u, ubo_va1, 256u, 0u);

    vulkend_mem_ops_t ops{};
    ops.lookup_page = slab_lookup_page;
    ops.lookup_range = slab_lookup_range;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &slab);
    CHECK(mem != nullptr);

    /* Unit check: decode_srt_tables_ex must record ONLY (0, 1) in out_attr_buf_entries. */
    uint64_t attr_mask = 0ULL;
    std::vector<uint32_t> attr_entries;
    vulkend::gpu::SrtTableCacheLookup lookup{};
    lookup.out_attr_buf_tables_mask = &attr_mask;
    lookup.out_attr_buf_entries = &attr_entries;
    std::vector<vulkend::gpu::SrtTable> tables;
    CHECK(vulkend::gpu::decode_srt_tables_ex(mem, 11u, 1u, srdt_va, 1u, false, &lookup,
                                             &tables, nullptr, nullptr));
    CHECK(attr_mask == 1ULL);
    CHECK(attr_entries.size() == 1u);
    CHECK(attr_entries[0] == ((0u << 16) | 1u));

    static const uint64_t kVsCode[1] = {0x1610000100000001ULL};
    static const uint64_t kFsCode[1] = {0x1610000200000002ULL};

    auto make_pass = [&]() -> vulkend_graphics_pass_t {
        vulkend_graphics_pass_t p{};
        p.as_nr = 1u;
        p.width = 16u;
        p.height = 16u;
        p.sample_count = 1u;
        p.rt_count = 1u;
        p.rts[0].guest_va = rt_va;
        p.rts[0].mali_format = 187u;
        p.rts[0].row_stride = 64u;
        p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        p.rts[0].clear_color[0] = 0.25f;
        p.rts[0].clear_color[3] = 1.0f;
        p.vs_code = reinterpret_cast<const uint8_t *>(kVsCode);
        p.vs_code_bytes = sizeof(kVsCode);
        p.vs_code_hash = 0x16100001ULL;
        p.fs_code = reinterpret_cast<const uint8_t *>(kFsCode);
        p.fs_code_bytes = sizeof(kFsCode);
        p.fs_code_hash = 0x16100002ULL;
        p.vs_srdt_va = srdt_va;
        p.vs_srt_table_count = 1u;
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

    auto run_seq = [&](bool mutate_vb) -> uint64_t {
        std::string log = capture_stderr([&]() {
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
            prov.name = "test_v161";
            prov.translate_to_spirv = stub_translate;
            prov.free_spirv = stub_free;
            CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
            (void)vulkend_register_phys_slab(dev, slab.base, slab.size, slab.gpu_va);
            (void)vulkend_notify_va_map(dev, 1u, slab.gpu_va, slab.base, slab.size,
                                        VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC);

            auto p = make_pass();
            CHECK(vulkend_exec_graphics(dev, &p) == 0);
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

            /* Churn co-located UBO (table 0, entry 2) across two passes. */
            write_buffer_desc(slab.base + 0x21040u, ubo_va2, 256u, 0u);
            p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
            CHECK(vulkend_exec_graphics(dev, &p) == 0);
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

            write_buffer_desc(slab.base + 0x21040u, ubo_va3, 256u, 0u);
            CHECK(vulkend_exec_graphics(dev, &p) == 0);
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

            if (mutate_vb) {
                /* Mutate the attribute-referenced VB (table 0, entry 1) -> MUST miss! */
                write_buffer_desc(slab.base + 0x21020u, vb_va2, 4096u, 16u);
                CHECK(vulkend_exec_graphics(dev, &p) == 0);
            }
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
            vulkend_device_destroy(dev);
        });
        size_t pos = log.find("[vulkend:prof:summary]");
        CHECK(pos != std::string::npos);
        size_t nl = log.find('\n', pos);
        std::string line = log.substr(pos, (nl == std::string::npos) ? std::string::npos : (nl - pos));
        return parse_u64_field(line, "srdt_miss_pay");
    };

    const uint64_t miss_pay_after_same_table_ubo = run_seq(false);
    write_buffer_desc(slab.base + 0x21020u, vb_va1, 4096u, 16u);
    write_buffer_desc(slab.base + 0x21040u, ubo_va1, 256u, 0u);
    const uint64_t miss_pay_after_attr_vb_change = run_seq(true);

    CHECK(miss_pay_after_same_table_ubo == 0u);
    CHECK(miss_pay_after_attr_vb_change >= 1u);

    vulkend_mem_destroy(mem);
    unsetenv("VULKEND_PROFILE");
    unsetenv("VULKEND_FAST_UMA_DESC");
    unsetenv("VULKEND_PERSISTENT_GPU_PT");
    std::printf("PASS: test_vulkend_v161 P8.2c same-table selective SRDT hashing "
                "(ubo_churn_miss_pay=%llu, vb_change_miss_pay=%llu)\n",
                static_cast<unsigned long long>(miss_pay_after_same_table_ubo),
                static_cast<unsigned long long>(miss_pay_after_attr_vb_change));
}

} // namespace

namespace vulkend::rt {

struct VulkendV161TestAccess {
    static void run_direct_present_mutable_and_telemetry_test() {
        setenv("VULKEND_PROFILE", "2", 1);
        setenv("VULKEND_HOST_PRESENT_DIRECT", "1", 1);

        vulkend_mem_ops_t mops{};
        mops.lookup_page = [](void *, uint32_t, uint64_t, vulkend_page_info_t *) -> bool {
            return false;
        };
        struct vulkend_mem *mem = vulkend_mem_create(&mops, nullptr);
        CHECK(mem != nullptr);

        std::string summary_log = capture_stderr([&]() {
            vulkend_config_t cfg{};
            cfg.gpu_arch = 11u;
            cfg.gpu_id = 0xB8A20000u;
            cfg.mode = VULKEND_MODE_VULKAN_ONLY;
            auto rt_ptr = std::make_unique<VulkanRuntime>();
            VulkanRuntime &rt = *rt_ptr;
            CHECK(rt.init(&cfg, mem));

            const VkFormat fmts[2] = {VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_B8G8R8A8_UNORM};
            VkImageFormatListCreateInfo flci{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
            flci.viewFormatCount = 2u;
            flci.pViewFormats = fmts;

            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici.pNext = &flci;
            ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = VK_FORMAT_B8G8R8A8_SRGB;
            ici.extent = {64u, 64u, 1u};
            ici.mipLevels = 1u;
            ici.arrayLayers = 1u;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            VkImage img = VK_NULL_HANDLE;
            CHECK(rt.vk_.create_image(rt.device_, &ici, nullptr, &img) == VK_SUCCESS);

            VkMemoryRequirements req{};
            rt.vk_.get_img_mem_req(rt.device_, img, &req);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = 0u;
            VkDeviceMemory dev_mem = VK_NULL_HANDLE;
            CHECK(rt.vk_.alloc_mem(rt.device_, &mai, nullptr, &dev_mem) == VK_SUCCESS);
            CHECK(rt.vk_.bind_img_mem(rt.device_, img, dev_mem, 0u) == VK_SUCCESS);

            auto make_view = [&](VkFormat fmt) -> VkImageView {
                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                vci.image = img;
                vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vci.format = fmt;
                vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                VkImageView v = VK_NULL_HANDLE;
                CHECK(rt.vk_.create_image_view(rt.device_, &vci, nullptr, &v) == VK_SUCCESS);
                return v;
            };
            VkImageView srgb_view = make_view(VK_FORMAT_B8G8R8A8_SRGB);
            VkImageView unorm_view = make_view(VK_FORMAT_B8G8R8A8_UNORM);

            const uint64_t kGuestVa = 0x20000000ULL;
            {
                std::lock_guard<std::mutex> lk(rt.exec_mu_);
                auto sc = std::make_unique<VulkanRuntime::HostSwapchain>();
                sc->handle = 1u;
                sc->extent = {64u, 64u};
                sc->format = VK_FORMAT_B8G8R8A8_SRGB;
                sc->alt_format = VK_FORMAT_B8G8R8A8_UNORM;
                sc->direct_capable = true;
                sc->host_images = {img};
                sc->host_views = {srgb_view};
                sc->host_alt_views = {unorm_view};
                sc->acquired_by_guest.resize(1u);
                sc->guest_images.push_back({kGuestVa, 64u, 64u, VK_FORMAT_B8G8R8A8_UNORM});
                VulkanRuntime::HostSwapchain *sc_raw = sc.get();
                rt.host_swapchains_[1u] = std::move(sc);
                rt.host_present_rt_vas_.insert(kGuestVa);

                VkImage out_img = VK_NULL_HANDLE;
                VkImageView out_view = VK_NULL_HANDLE;
                VulkanRuntime::HostSwapchain *out_sc = nullptr;
                uint32_t out_gi = UINT32_MAX;

                /* Not acquired -> hp_miss_nacq */
                CHECK(!rt.try_acquire_direct_host_rt_locked(
                    kGuestVa, VK_FORMAT_B8G8R8A8_UNORM, 64u, 64u,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, &out_img, &out_view, &out_sc, &out_gi));
                CHECK(rt.prof_hp_direct_miss_not_acq_.load() == 1u);

                /* Mark acquired for remaining checks. */
                sc_raw->acquired_by_guest[0].host_idx = 0u;
                sc_raw->acquired_by_guest[0].sync_slot = 0u;
                sc_raw->acquired_by_guest[0].acq_sem_pending = false;
                sc_raw->acquired_by_guest[0].direct_rendered = false;

                /* Extent mismatch -> hp_miss_ext */
                CHECK(!rt.try_acquire_direct_host_rt_locked(
                    kGuestVa, VK_FORMAT_B8G8R8A8_UNORM, 32u, 64u,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, &out_img, &out_view, &out_sc, &out_gi));
                CHECK(rt.prof_hp_direct_miss_extent_.load() == 1u);

                /* Format mismatch -> hp_miss_fmt */
                CHECK(!rt.try_acquire_direct_host_rt_locked(
                    kGuestVa, VK_FORMAT_R16G16B16A16_SFLOAT, 64u, 64u,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, &out_img, &out_view, &out_sc, &out_gi));
                CHECK(rt.prof_hp_direct_miss_fmt_.load() == 1u);

                /* LOAD_OP_LOAD on fresh image -> hp_miss_load */
                CHECK(!rt.try_acquire_direct_host_rt_locked(
                    kGuestVa, VK_FORMAT_B8G8R8A8_UNORM, 64u, 64u,
                    VK_ATTACHMENT_LOAD_OP_LOAD, &out_img, &out_view, &out_sc, &out_gi));
                CHECK(rt.prof_hp_direct_miss_load_.load() == 1u);

                /* Mutable UNORM counterpart match -> HIT returning unorm_view! */
                CHECK(rt.try_acquire_direct_host_rt_locked(
                    kGuestVa, VK_FORMAT_B8G8R8A8_UNORM, 64u, 64u,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, &out_img, &out_view, &out_sc, &out_gi));
                CHECK(out_img == img);
                CHECK(out_view == unorm_view);
                CHECK(out_sc == sc_raw);
                CHECK(out_gi == 0u);

                rt.prof_totals_.batches = 1u;
                rt.emit_prof_summary_locked();
                rt.host_swapchains_.clear();
                rt.host_present_rt_vas_.clear();
            }

            rt.vk_.destroy_image_view(rt.device_, unorm_view, nullptr);
            rt.vk_.destroy_image_view(rt.device_, srgb_view, nullptr);
            rt.vk_.destroy_image(rt.device_, img, nullptr);
            rt.vk_.free_mem(rt.device_, dev_mem, nullptr);
        });

        size_t pos = summary_log.find("[vulkend:prof:summary]");
        CHECK(pos != std::string::npos);
        size_t nl = summary_log.find('\n', pos);
        std::string line = summary_log.substr(pos, (nl == std::string::npos) ? std::string::npos : (nl - pos));
        CHECK(parse_u64_field(line, "hp_miss_nacq") == 1u);
        CHECK(parse_u64_field(line, "hp_miss_ext") == 1u);
        CHECK(parse_u64_field(line, "hp_miss_fmt") == 1u);
        CHECK(parse_u64_field(line, "hp_miss_load") == 1u);
        CHECK(line.find("hp_miss_sem=0") != std::string::npos);

        vulkend_mem_destroy(mem);
        unsetenv("VULKEND_PROFILE");
        unsetenv("VULKEND_HOST_PRESENT_DIRECT");
        std::printf("PASS: test_vulkend_v161 P9.1b mutable sRGB/UNORM direct view + hp_miss_* telemetry\n");
    }
};

} // namespace vulkend::rt

int main() {
    test_p8_2c_same_table_selective_srdt_hashing();
    vulkend::rt::VulkendV161TestAccess::run_direct_present_mutable_and_telemetry_test();
    std::printf("ALL v161 VULKEND TESTS PASSED\n");
    return 0;
}

/**
 * Checkpoint v163 regression test:
 *   - P8.2e per-batch pooled SRDT VA alias fast-hit: verifies that when a second
 *     srdt_va (e.g., PanVK linear descriptor pool) matches an existing entry via
 *     srdt_by_dir_hash_ within an open batch, subsequent draws using that pooled
 *     srdt_va in the same batch hit O(1) srdt_batch_hits without re-hashing, and
 *     properly re-validate after batch flush.
 *   - P8.2e BO-gen lookup skip on known CPU-mmapped SRDT BOs: verifies that
 *     lookup_bo_gen() is NOT re-queried on every batch for CPU-mmapped SRDT BOs,
 *     while NO_MMAP BOs still hit srdt_bg_hits and notify_va_unmap() resets the
 *     cached mmapped flag cleanly.
 */
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend/vulkend_shader_provider.h"
#include "vulkend_csf_internal.h"

#include <cstdint>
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
            std::fprintf(stdout, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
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
    0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x0004002b, 0x00000006, 0x0000000a, 0x3f800000,
    0x0004002b, 0x00000006, 0x0000000b, 0x00000000, 0x0007002c, 0x00000007, 0x0000000c, 0x0000000a,
    0x0000000b, 0x0000000b, 0x0000000a, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x0003003e, 0x00000009, 0x0000000c, 0x000100fd, 0x00010038
};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t gpu_va = 0x40000000ULL;
    bool bo_no_mmap = false;
    uint64_t bo_gen = 1ULL;
    uint64_t bo_gen_calls = 0;

    explicit SlabMem(size_t sz) : size(sz) {
        void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(p != MAP_FAILED);
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, sz);
    }
    ~SlabMem() {
        if (base) munmap(base, size);
    }
};

static bool slab_lookup_page(void *user, uint32_t /*as_nr*/, uint64_t gpu_va, vulkend_page_info_t *out) {
    auto *m = static_cast<SlabMem *>(user);
    if (!m || gpu_va < m->gpu_va) return false;
    const uint64_t off = (gpu_va - m->gpu_va) & ~0xFFFULL;
    if (off + 4096ULL > m->size) return false;
    out->host_ptr = m->base + off;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out->valid = true;
    return true;
}

static bool slab_lookup_range(void *user, uint32_t /*as_nr*/, uint64_t gpu_va, size_t len,
                              void **out_ptr, uint32_t *out_perms) {
    auto *m = static_cast<SlabMem *>(user);
    if (!m || gpu_va < m->gpu_va) return false;
    const uint64_t off = gpu_va - m->gpu_va;
    if (off + len > m->size) return false;
    if (out_ptr) *out_ptr = m->base + off;
    if (out_perms) *out_perms = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static bool slab_lookup_bo_gen(void *user, uint32_t /*as_nr*/, uint64_t gpu_va, size_t len,
                               uint64_t *out_gen, bool *out_no_mmap) {
    auto *m = static_cast<SlabMem *>(user);
    if (!m || gpu_va < m->gpu_va || (gpu_va - m->gpu_va) + len > m->size) return false;
    m->bo_gen_calls++;
    if (out_gen) *out_gen = m->bo_gen;
    if (out_no_mmap) *out_no_mmap = m->bo_no_mmap;
    return true;
}

static int stub_translate(void * /*user*/, const vulkend_shader_request_t *req,
                          vulkend_spirv_output_t *out) {
    const uint32_t *src = (req->stage == VULKEND_STAGE_VERTEX) ? kVertSpv : kFragSpv;
    const size_t n = (req->stage == VULKEND_STAGE_VERTEX)
                         ? (sizeof(kVertSpv) / sizeof(uint32_t))
                         : (sizeof(kFragSpv) / sizeof(uint32_t));
    auto *buf = static_cast<uint32_t *>(std::malloc(n * sizeof(uint32_t)));
    CHECK(buf != nullptr);
    std::memcpy(buf, src, n * sizeof(uint32_t));
    out->words = buf;
    out->word_count = n;
    return 0;
}

static void stub_free(void * /*user*/, vulkend_spirv_output_t *out) {
    if (out && out->words) {
        std::free(const_cast<uint32_t *>(out->words));
        out->words = nullptr;
        out->word_count = 0;
    }
}

static std::string capture_stderr(const std::function<void()> &fn) {
    int pipefd[2];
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
    char buf[512];
    ssize_t n;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) out.append(buf, static_cast<size_t>(n));
    close(pipefd[0]);
    return out;
}

static uint64_t extract_u64(const std::string &log, const char *key) {
    const std::string needle = std::string(key) + "=";
    size_t pos = log.rfind(needle);
    CHECK(pos != std::string::npos);
    return std::strtoull(log.c_str() + pos + needle.size(), nullptr, 10);
}

static void write_resource_desc(uint8_t *dst, uint64_t table_va, uint32_t num_entries) {
    uint32_t w[4] = {};
    w[0] = (num_entries & 0xFFFFu);
    w[2] = static_cast<uint32_t>(table_va & 0xFFFFFFFFULL);
    w[3] = static_cast<uint32_t>(table_va >> 32);
    std::memcpy(dst, w, sizeof(w));
}

static void write_buffer_desc(uint8_t *dst, uint64_t ptr, uint32_t size, uint32_t stride) {
    uint32_t w[8] = {};
    w[0] = 8u;
    w[1] = size;
    w[2] = static_cast<uint32_t>(ptr & 0xFFFFFFFFULL);
    w[3] = static_cast<uint32_t>(ptr >> 32);
    w[4] = stride;
    std::memcpy(dst, w, sizeof(w));
}

static void write_attr_desc(uint8_t *dst, uint32_t table_idx, uint32_t buf_idx,
                            uint32_t offset, uint32_t stride) {
    uint32_t w[8] = {};
    w[0] = 0xAu | ((table_idx & 0x3Fu) << 16);
    w[1] = (buf_idx & 0xFFFFu);
    w[2] = offset;
    w[3] = stride;
    std::memcpy(dst, w, sizeof(w));
}

static void test_p8_2e_srdt_batch_alias_and_bogen_skip() {
    setenv("VULKEND_PROFILE", "2", 1);
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    setenv("VULKEND_SRDT_CACHE", "1", 1);
    setenv("VULKEND_BO_GEN_TRACKING", "1", 1);

    SlabMem slab(512u * 1024u);
    const uint64_t rt_va    = slab.gpu_va + 0x10000ULL;
    const uint64_t srdt_va1 = slab.gpu_va + 0x20000ULL;
    const uint64_t srdt_va2 = slab.gpu_va + 0x20100ULL;
    const uint64_t tbl0_va  = slab.gpu_va + 0x21000ULL;
    const uint64_t vb_va    = slab.gpu_va + 0x30000ULL;

    /* Two distinct SRDT directory VAs pointing to identical descriptor table payload. */
    write_resource_desc(slab.base + 0x20000u, tbl0_va, 3u);
    write_resource_desc(slab.base + 0x20100u, tbl0_va, 3u);
    write_buffer_desc(slab.base + 0x21000u + 0u * 32u, vb_va, 4096u, 16u);
    write_attr_desc(slab.base + 0x21000u + 1u * 32u, 0u, 0u, 0u, 16u);

    static const uint64_t kVsCode[1] = {0x1630000100000001ULL};
    static const uint64_t kFsCode[1] = {0x1630000200000002ULL};

    auto make_pass = [&](uint64_t srdt_va, VkAttachmentLoadOp load_op) -> vulkend_graphics_pass_t {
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
        p.rts[0].load_op = load_op;
        p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        p.rts[0].clear_color[0] = 0.25f;
        p.rts[0].clear_color[3] = 1.0f;
        p.vs_code = reinterpret_cast<const uint8_t *>(kVsCode);
        p.vs_code_bytes = sizeof(kVsCode);
        p.vs_code_hash = 0x16300001ULL;
        p.fs_code = reinterpret_cast<const uint8_t *>(kFsCode);
        p.fs_code_bytes = sizeof(kFsCode);
        p.fs_code_hash = 0x16300002ULL;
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

    /* CPU-mmapped SRDT BO: verify pooled srdt_va2 hits batch alias AND bo_gen calls stay bounded. */
    slab.bo_no_mmap = false;
    slab.bo_gen_calls = 0;
    std::string log_mmap = capture_stderr([&]() {
        vulkend_config_t cfg{};
        cfg.gpu_arch = 11u;
        cfg.gpu_id = 0xB8A20000u;
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.enable_async_batching = true;
        cfg.mem_ctx = &slab;
        cfg.mem_ops.lookup_page = slab_lookup_page;
        cfg.mem_ops.lookup_range = slab_lookup_range;
        cfg.mem_ops.lookup_bo_gen = slab_lookup_bo_gen;
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);

        vulkend_shader_provider_ops_t prov{};
        prov.name = "test_v163";
        prov.translate_to_spirv = stub_translate;
        prov.free_spirv = stub_free;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
        (void)vulkend_register_phys_slab(dev, slab.base, slab.size, slab.gpu_va);
        (void)vulkend_notify_va_map(dev, 1u, slab.gpu_va, slab.base, slab.size,
                                    VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC);

        /* Batch 1: cold insert srdt_va1, then 4 draws with pooled srdt_va2.
         * Draw 2 hits srdt_by_dir_hash_ and records batch alias; draws 3, 4, 5
         * must hit O(1) srdt_batch_hits via srdt_batch_aliases_. */
        vulkend_graphics_pass_t p1 = make_pass(srdt_va1, VK_ATTACHMENT_LOAD_OP_CLEAR);
        CHECK(vulkend_exec_graphics(dev, &p1) == 0);
        vulkend_graphics_pass_t p2 = make_pass(srdt_va2, VK_ATTACHMENT_LOAD_OP_LOAD);
        for (int i = 0; i < 4; ++i) {
            CHECK(vulkend_exec_graphics(dev, &p2) == 0);
        }
        CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

        /* Batches 2..6: repeated draws on srdt_va1 across separate batches.
         * Because dir_bo_known_mmapped is cached after cold insert, bo_gen_calls
         * must NOT grow on every new batch. */
        const uint64_t bogen_after_batch1 = slab.bo_gen_calls;
        for (int b = 0; b < 5; ++b) {
            vulkend_graphics_pass_t pb = make_pass(srdt_va1, VK_ATTACHMENT_LOAD_OP_LOAD);
            CHECK(vulkend_exec_graphics(dev, &pb) == 0);
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);
        }
        CHECK(slab.bo_gen_calls == bogen_after_batch1);

        /* Unmap + remap must clear dir_bo_known_mmapped so NO_MMAP upgrade is observed. */
        CHECK(vulkend_notify_va_unmap(dev, 1u, slab.gpu_va, slab.size) == 0);
        CHECK(vulkend_notify_va_map(dev, 1u, slab.gpu_va, slab.base, slab.size,
                                    VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC) == 0);
        slab.bo_no_mmap = true;
        vulkend_graphics_pass_t pu = make_pass(srdt_va1, VK_ATTACHMENT_LOAD_OP_LOAD);
        CHECK(vulkend_exec_graphics(dev, &pu) == 0);
        CHECK(slab.bo_gen_calls > bogen_after_batch1);

        CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
        vulkend_device_destroy(dev);
    });

    const uint64_t batch_hits = extract_u64(log_mmap, "srdt_batch_hits");
    const uint64_t miss_cold  = extract_u64(log_mmap, "srdt_miss_cold");
    const uint64_t miss_pay   = extract_u64(log_mmap, "srdt_miss_pay");
    CHECK(batch_hits >= 3u);
    CHECK(miss_cold == 1u);
    CHECK(miss_pay == 0u);
    std::printf("PASS: test_p8_2e_srdt_batch_alias_and_bogen_skip (batch_hits=%llu bo_gen_calls=%llu)\n",
                static_cast<unsigned long long>(batch_hits),
                static_cast<unsigned long long>(slab.bo_gen_calls));
}

} /* namespace */

int main() {
    test_p8_2e_srdt_batch_alias_and_bogen_skip();
    std::printf("ALL test_vulkend_v163 TESTS PASSED\n");
    return 0;
}

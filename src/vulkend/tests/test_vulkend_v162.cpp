/**
 * Checkpoint v162 regression test:
 *   - P8.2d zero-copy word-level selective SRDT hashing + monotonic attribute cursor:
 *      verifies that contiguous guest SRDT tables hash via vulkend_mem_lookup_host_range()
 *      with zero copies, skip multiple interleaved dynamic UBO buffer mutations in the
 *      same SRT table as multiple attribute-referenced VBs (srdt_miss_pay == 0), and
 *      immediately invalidate when any attribute-referenced VB mutates.
 *   - P8.2d non-contiguous fallback parity: verifies the same selective hashing
 *      semantics hold when lookup_range is unavailable and vulkend_mem_read() fallback
 *      is exercised.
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
    uint64_t gpu_va = 0x50000000ULL;
    uint64_t range_calls = 0;

    bool init(size_t bytes) {
        size = bytes;
        void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, bytes);
        return true;
    }
    ~SlabMem() {
        if (base) munmap(base, size);
    }
};

static bool slab_lookup_page(void *ctx, uint32_t as_nr, uint64_t vpn,
                             vulkend_page_info_t *out) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(ctx);
    if (!m || !out) return false;
    const uint64_t va = vpn << 12;
    if (va < m->gpu_va || va >= m->gpu_va + m->size) return false;
    const uint64_t page_off = va - m->gpu_va;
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
    m->range_calls++;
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

static void write_resource_desc(uint8_t *dst, uint64_t tbl_va, uint32_t entry_count) {
    uint32_t w[4] = {};
    w[0] = static_cast<uint32_t>(tbl_va & 0xFFFFFFFFULL);
    w[1] = static_cast<uint32_t>((tbl_va >> 32) & 0x00FFFFFFULL) | (1u << 24);
    w[2] = entry_count * 32u;
    w[3] = 0u;
    std::memcpy(dst, w, sizeof(w));
}

static void write_buffer_desc(uint8_t *dst, uint64_t va, uint32_t size, uint32_t stride) {
    uint32_t w[8] = {};
    w[0] = 9u;
    w[1] = size;
    w[2] = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    w[3] = static_cast<uint32_t>(va >> 32);
    w[4] = stride;
    std::memcpy(dst, w, sizeof(w));
}

static void write_attr_desc(uint8_t *dst, uint32_t buf_table, uint32_t buf_idx, uint32_t offset, uint32_t stride) {
    uint32_t w[8] = {};
    w[0] = 5u | (0x10u << 10);
    w[1] = (buf_table & 0x3Fu);
    w[2] = offset;
    w[3] = buf_idx;
    w[4] = stride;
    std::memcpy(dst, w, sizeof(w));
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

static uint64_t extract_u64(const std::string &log, const char *key) {
    size_t pos = log.find("[vulkend:prof:summary]");
    CHECK(pos != std::string::npos);
    size_t nl = log.find('\n', pos);
    std::string line = log.substr(pos, (nl == std::string::npos) ? std::string::npos : (nl - pos));
    std::string needle = std::string(key) + "=";
    size_t kpos = line.find(needle);
    CHECK(kpos != std::string::npos);
    return std::strtoull(line.c_str() + kpos + needle.size(), nullptr, 10);
}

static void test_p8_2d_zero_copy_word_srdt_hashing(bool enable_lookup_range) {
    setenv("VULKEND_PROFILE", "2", 1);
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    setenv("VULKEND_PERSISTENT_GPU_PT", "1", 1);

    SlabMem slab;
    CHECK(slab.init(2u * 1024u * 1024u));

    const uint64_t rt_va   = slab.gpu_va + 0x10000u;
    const uint64_t srdt_va = slab.gpu_va + 0x20000u;
    const uint64_t tbl0_va = slab.gpu_va + 0x21000u;
    const uint64_t vb1_va  = slab.gpu_va + 0x30000u;
    const uint64_t vb2_va  = slab.gpu_va + 0x31000u;
    const uint64_t vb2_alt = slab.gpu_va + 0x32000u;
    const uint64_t ubo1_a  = slab.gpu_va + 0x40000u;
    const uint64_t ubo1_b  = slab.gpu_va + 0x41000u;
    const uint64_t ubo2_a  = slab.gpu_va + 0x42000u;
    const uint64_t ubo2_b  = slab.gpu_va + 0x43000u;

    /* Single table 0 with interleaved dynamic UBOs (entries 0, 2, 4) and
     * attribute-referenced vertex buffers (entries 1, 3), referenced by
     * attribute descriptors at entries 5 and 6. */
    write_resource_desc(slab.base + 0x20000u, tbl0_va, 7u);
    write_attr_desc(slab.base + 0x21000u + 5u * 32u, 0u, 1u, 0u, 16u);
    write_attr_desc(slab.base + 0x21000u + 6u * 32u, 0u, 3u, 0u, 16u);

    static const uint64_t kVsCode[1] = {0x1620000100000001ULL};
    static const uint64_t kFsCode[1] = {0x1620000200000002ULL};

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
        p.vs_code_hash = 0x16200001ULL;
        p.fs_code = reinterpret_cast<const uint8_t *>(kFsCode);
        p.fs_code_bytes = sizeof(kFsCode);
        p.fs_code_hash = 0x16200002ULL;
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

    auto run_seq = [&](bool mutate_attr_vb) -> uint64_t {
        slab.range_calls = 0;
        write_buffer_desc(slab.base + 0x21000u + 0u * 32u, ubo1_a, 256u, 0u);
        write_buffer_desc(slab.base + 0x21000u + 1u * 32u, vb1_va, 4096u, 16u);
        write_buffer_desc(slab.base + 0x21000u + 2u * 32u, ubo2_a, 256u, 0u);
        write_buffer_desc(slab.base + 0x21000u + 3u * 32u, vb2_va, 4096u, 16u);
        write_buffer_desc(slab.base + 0x21000u + 4u * 32u, ubo1_a + 256ULL, 256u, 0u);

        std::string log = capture_stderr([&]() {
            vulkend_config_t cfg{};
            cfg.gpu_arch = 11u;
            cfg.gpu_id = 0xB8A20000u;
            cfg.mode = VULKEND_MODE_VULKAN_ONLY;
            cfg.enable_async_batching = true;
            cfg.mem_ctx = &slab;
            cfg.mem_ops.lookup_page = slab_lookup_page;
            cfg.mem_ops.lookup_range = enable_lookup_range ? slab_lookup_range : nullptr;
            struct vulkend_device *dev = vulkend_device_create(&cfg);
            CHECK(dev != nullptr);

            vulkend_shader_provider_ops_t prov{};
            prov.name = "test_v162";
            prov.translate_to_spirv = stub_translate;
            prov.free_spirv = stub_free;
            CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
            (void)vulkend_register_phys_slab(dev, slab.base, slab.size, slab.gpu_va);
            (void)vulkend_notify_va_map(dev, 1u, slab.gpu_va, slab.base, slab.size,
                                        VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC);

            vulkend_graphics_pass_t p = make_pass();
            CHECK(vulkend_exec_graphics(dev, &p) == 0);
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

            /* Mutate ALL THREE interleaved dynamic UBO entries across batches. */
            write_buffer_desc(slab.base + 0x21000u + 0u * 32u, ubo1_b, 512u, 0u);
            write_buffer_desc(slab.base + 0x21000u + 2u * 32u, ubo2_b, 512u, 0u);
            write_buffer_desc(slab.base + 0x21000u + 4u * 32u, ubo2_b + 512ULL, 512u, 0u);
            if (mutate_attr_vb) {
                write_buffer_desc(slab.base + 0x21000u + 3u * 32u, vb2_alt, 8192u, 16u);
            }

            p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
            CHECK(vulkend_exec_graphics(dev, &p) == 0);
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
            vulkend_device_destroy(dev);
        });
        if (enable_lookup_range) {
            CHECK(slab.range_calls > 0u);
        }
        return extract_u64(log, "srdt_miss_pay");
    };

    const uint64_t miss_ubo_only = run_seq(/*mutate_attr_vb=*/false);
    const uint64_t miss_with_vb  = run_seq(/*mutate_attr_vb=*/true);
    CHECK(miss_ubo_only == 0u);
    CHECK(miss_with_vb >= 1u);
    std::printf("PASS: test_p8_2d_zero_copy_word_srdt_hashing(lookup_range=%d): ubo_only=%llu with_vb=%llu\n",
                enable_lookup_range ? 1 : 0,
                static_cast<unsigned long long>(miss_ubo_only),
                static_cast<unsigned long long>(miss_with_vb));
}

} /* namespace */

int main() {
    test_p8_2d_zero_copy_word_srdt_hashing(/*enable_lookup_range=*/true);
    test_p8_2d_zero_copy_word_srdt_hashing(/*enable_lookup_range=*/false);
    std::printf("ALL test_vulkend_v162 TESTS PASSED\n");
    return 0;
}

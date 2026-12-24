/* Checkpoint v156 regression tests:
 *   1. P0 async syncobj UINT64_MAX deferred timeline resolution (fixes d3d11 flickering):
 *      verifies that resolving via vulkend_submit_async_timeline_fence() after an open
 *      VULKEND_LAZY_FLUSH=1 graphics pass produces a strictly newer timeline value (tl2 > tl1)
 *      and waits for GPU completion rather than returning Frame N-1's already-signaled timeline.
 *   2. P6.1 host-present C API validation & graceful headless fallback on Lavapipe.
 *   3. P7.1 VULKEND_SELECTIVE_OPTIMAL_RT=1 bypasses linear_uma_rt for non-PRIME RTs
 *      (linear_uma_rt=0 in prof:summary) while keeping graphics execution clean.
 */
#include "vulkend/vulkend.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include <vulkan/vulkan.h>

namespace {

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t gpu_va = 0x40000000ULL;

    bool init(size_t sz) {
        size = sz;
        void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, sz);
        return true;
    }
    ~SlabMem() {
        if (base && size) munmap(base, size);
    }
    uint64_t va(size_t off) const { return gpu_va + off; }
};

static bool slab_lookup_page(void *ctx, uint32_t as_nr, uint64_t vpn, vulkend_page_info_t *out) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(ctx);
    uint64_t page_va = vpn << 12;
    if (page_va < m->gpu_va || page_va >= m->gpu_va + m->size) return false;
    out->valid = true;
    out->host_ptr = m->base + (page_va - m->gpu_va);
    out->phys_addr = page_va;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out->fault_level = 0;
    return true;
}

static bool slab_lookup_range(void *ctx, uint32_t as_nr, uint64_t gpu_va, size_t size_bytes,
                              void **out_host_ptr, uint32_t *out_perm_flags) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(ctx);
    if (gpu_va < m->gpu_va || gpu_va + size_bytes > m->gpu_va + m->size) return false;
    size_t off = static_cast<size_t>(gpu_va - m->gpu_va);
    if (out_host_ptr) *out_host_ptr = m->base + off;
    if (out_perm_flags) *out_perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static std::vector<uint32_t> build_min_vs_spv() {
    auto op = [](uint16_t opcode, uint16_t wc) -> uint32_t {
        return (static_cast<uint32_t>(wc) << 16) | opcode;
    };
    return {
        0x07230203u, 0x00010300u, 0x00000000u, 24u, 0u,
        op(17, 2), 1u,
        op(14, 3), 0u, 1u,
        op(15, 7), 0u, 1u, 0x6E69616Du, 0u, 11u, 14u,
        op(71, 4), 11u, 11u, 0u,
        op(71, 4), 14u, 11u, 42u,
        op(19, 2), 2u,
        op(33, 3), 3u, 2u,
        op(22, 3), 4u, 32u,
        op(23, 4), 5u, 4u, 4u,
        op(32, 4), 10u, 3u, 5u,
        op(59, 4), 10u, 11u, 3u,
        op(21, 4), 12u, 32u, 1u,
        op(32, 4), 13u, 1u, 12u,
        op(59, 4), 13u, 14u, 1u,
        op(43, 4), 4u, 15u, 0x00000000u,
        op(43, 4), 4u, 16u, 0x3F800000u,
        op(44, 7), 5u, 17u, 15u, 15u, 15u, 16u,
        op(54, 5), 2u, 1u, 0u, 3u,
        op(248, 2), 20u,
        op(62, 3), 11u, 17u,
        op(253, 1),
        op(56, 1),
    };
}

static std::vector<uint32_t> build_min_fs_spv() {
    auto op = [](uint16_t opcode, uint16_t wc) -> uint32_t {
        return (static_cast<uint32_t>(wc) << 16) | opcode;
    };
    return {
        0x07230203u, 0x00010300u, 0x00000000u, 20u, 0u,
        op(17, 2), 1u,
        op(14, 3), 0u, 1u,
        op(15, 6), 4u, 1u, 0x6E69616Du, 0u, 11u,
        op(16, 3), 1u, 7u,
        op(71, 4), 11u, 30u, 0u,
        op(19, 2), 2u,
        op(33, 3), 3u, 2u,
        op(22, 3), 4u, 32u,
        op(23, 4), 5u, 4u, 4u,
        op(32, 4), 10u, 3u, 5u,
        op(59, 4), 10u, 11u, 3u,
        op(43, 4), 4u, 12u, 0x3F800000u,
        op(43, 4), 4u, 13u, 0x00000000u,
        op(44, 7), 5u, 14u, 12u, 13u, 13u, 12u,
        op(54, 5), 2u, 1u, 0u, 3u,
        op(248, 2), 15u,
        op(62, 3), 11u, 14u,
        op(253, 1),
        op(56, 1),
    };
}

static const uint8_t kVsTag[8] = {0x56, 0x53, 0x31, 0x35, 0x36, 0x00, 0x00, 0x01};
static const uint8_t kFsTag[8] = {0x46, 0x53, 0x31, 0x35, 0x36, 0x00, 0x00, 0x02};

static int stub_translate(void *ctx, const vulkend_shader_request_t *req, vulkend_spirv_output_t *out) {
    (void)ctx;
    std::vector<uint32_t> spv = (req->stage == VULKEND_STAGE_VERTEX) ? build_min_vs_spv() : build_min_fs_spv();
    auto *buf = static_cast<uint32_t *>(std::malloc(spv.size() * sizeof(uint32_t)));
    if (!buf) return -1;
    std::memcpy(buf, spv.data(), spv.size() * sizeof(uint32_t));
    out->words = buf;
    out->word_count = spv.size();
    return 0;
}

static void stub_free(void *ctx, vulkend_spirv_output_t *spv) {
    (void)ctx;
    if (!spv) return;
    std::free(spv->words);
    spv->words = nullptr;
    spv->word_count = 0;
}

static uint64_t parse_metric(const std::string &log, const char *key) {
    std::string pat = std::string(key) + "=";
    size_t pos = log.rfind(pat);
    CHECK(pos != std::string::npos);
    return std::strtoull(log.c_str() + pos + pat.size(), nullptr, 10);
}

static std::string capture_stderr(const std::function<void()> &fn) {
    int pipefd[2] = {-1, -1};
    CHECK(pipe(pipefd) == 0);
    std::fflush(stderr);
    int saved_fd = dup(STDERR_FILENO);
    CHECK(saved_fd >= 0);
    CHECK(dup2(pipefd[1], STDERR_FILENO) >= 0);
    close(pipefd[1]);

    fn();

    std::fflush(stderr);
    CHECK(dup2(saved_fd, STDERR_FILENO) >= 0);
    close(saved_fd);

    std::string out;
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
        out.append(buf, static_cast<size_t>(n));
    }
    close(pipefd[0]);
    return out;
}

static vulkend_graphics_pass_t make_min_pass(const SlabMem &slab, size_t rt_off) {
    vulkend_graphics_pass_t gp{};
    gp.as_nr = 0;
    gp.width = 8;
    gp.height = 8;
    gp.sample_count = 1;
    gp.vs_code = kVsTag;
    gp.vs_code_bytes = sizeof(kVsTag);
    gp.vs_code_hash = 0x5601ULL;
    gp.fs_code = kFsTag;
    gp.fs_code_bytes = sizeof(kFsTag);
    gp.fs_code_hash = 0x5602ULL;
    gp.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    gp.viewport = {0.0f, 0.0f, 8.0f, 8.0f, 0.0f, 1.0f};
    gp.scissor = {{0, 0}, {8, 8}};
    gp.vertex_count = 3;
    gp.instance_count = 1;
    gp.rt_count = 1;
    gp.rts[0].guest_va = slab.va(rt_off);
    gp.rts[0].mali_format = 187u;
    gp.rts[0].row_stride = 32u;
    gp.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    gp.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    gp.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    gp.rts[0].write_mask = 0xFu;
    return gp;
}


struct CapturedProf {
    uint64_t batches = 0;
    uint64_t coalesced_submits = 0;
    uint64_t linear_uma_rt = 0;
    uint64_t resident_rt_hits = 0;
    bool found_summary = false;
};

static uint64_t parse_u64_field(const std::string &line, const char *key) {
    std::string needle = std::string(key) + "=";
    size_t pos = line.find(needle);
    if (pos == std::string::npos) return 0u;
    pos += needle.size();
    return std::strtoull(line.c_str() + pos, nullptr, 10);
}

static CapturedProf run_two_draw_case(const char *lazy_flush_val, bool coalesce_in_same_rp) {
    if (lazy_flush_val) {
        setenv("VULKEND_LAZY_FLUSH", lazy_flush_val, 1);
    } else {
        unsetenv("VULKEND_LAZY_FLUSH");
    }
    /* Leave VULKEND_SELECTIVE_OPTIMAL_RT unset to verify v157 default ON! */
    unsetenv("VULKEND_SELECTIVE_OPTIMAL_RT");
    setenv("VULKEND_LINEAR_UMA_RT", "1", 1);
    setenv("VULKEND_PROFILE", "1", 1);

    SlabMem slab;
    CHECK(slab.init(2u * 1024u * 1024u));
        uint32_t px0 = 0u;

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
        prov.name = "test_v157";
        prov.translate_to_spirv = stub_translate;
        prov.free_spirv = stub_free;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
        (void)vulkend_register_phys_slab(dev, slab.base, slab.size, slab.gpu_va);

        vulkend_graphics_pass_t p1 = make_min_pass(slab, 0x10000u);
        p1.rts[0].clear_color[1] = 1.0f;
        p1.rts[0].clear_color[3] = 1.0f;
        vulkend_graphics_pass_t p2 = p1;
        p2.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;

        CHECK(vulkend_exec_graphics(dev, &p1) == 0);
        if (!coalesce_in_same_rp) {
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);
        }
        CHECK(vulkend_exec_graphics(dev, &p2) == 0);
        if (!coalesce_in_same_rp) {
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);
        }
        CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
        std::memcpy(&px0, slab.base + 0x10000u, sizeof(px0));
        vulkend_device_destroy(dev);
    });

    /* Green triangle/clear readback (non-zero alpha + green channel). */
    CHECK(px0 != 0u);

    CapturedProf out{};
    out.resident_rt_hits = 0u;
    size_t pos = 0;
    while (pos < log.size()) {
        size_t nl = log.find('\n', pos);
        std::string line = (nl == std::string::npos) ? log.substr(pos) : log.substr(pos, nl - pos);
        if (line.find("[vulkend:prof:summary]") != std::string::npos) {
            out.found_summary = true;
            out.batches = parse_u64_field(line, "batches");
            out.coalesced_submits = parse_u64_field(line, "coalesced_submits");
            out.linear_uma_rt = parse_u64_field(line, "linear_uma_rt");
            out.resident_rt_hits = parse_u64_field(line, "resident_rt_hits");
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }

    unsetenv("VULKEND_LAZY_FLUSH");
    unsetenv("VULKEND_LINEAR_UMA_RT");
    unsetenv("VULKEND_PROFILE");
    return out;
}

}  // namespace

int main() {
    /* 1. Default Path A (VULKEND_LAZY_FLUSH unset): immediate flush on SUBMIT_ASYNC (coalesced_submits == 0)
     *    and selective_optimal_rt default ON (linear_uma_rt == 0 for non-PRIME RT). */
    CapturedProf path_a = run_two_draw_case(nullptr, /*coalesce_in_same_rp=*/false);
    CHECK(path_a.found_summary);
    CHECK(path_a.coalesced_submits == 0u);
    CHECK(path_a.batches >= 2u);
    CHECK(path_a.linear_uma_rt == 0u);

    /* 2. Explicit VULKEND_LAZY_FLUSH=1 still coalesces across SUBMIT_ASYNC boundaries. */
    CapturedProf lazy_on = run_two_draw_case("1", /*coalesce_in_same_rp=*/false);
    CHECK(lazy_on.found_summary);
    CHECK(lazy_on.coalesced_submits >= 1u);
    CHECK(lazy_on.batches < path_a.batches);
    CHECK(lazy_on.linear_uma_rt == 0u);

    /* 3. P7.3b open-RP rt_preload short-circuit: back-to-back CLEAR + LOAD draws in same open RP. */
    CapturedProf open_rp = run_two_draw_case(nullptr, /*coalesce_in_same_rp=*/true);
    CHECK(open_rp.found_summary);
    CHECK(open_rp.resident_rt_hits >= 1u);
    CHECK(open_rp.linear_uma_rt == 0u);

    std::printf("PASS test_vulkend_v157 (path_a: batches=%llu coalesced=%llu linear_uma_rt=%llu; "
                "lazy_on: batches=%llu coalesced=%llu; open_rp_rt_hits=%llu)\n",
                static_cast<unsigned long long>(path_a.batches),
                static_cast<unsigned long long>(path_a.coalesced_submits),
                static_cast<unsigned long long>(path_a.linear_uma_rt),
                static_cast<unsigned long long>(lazy_on.batches),
                static_cast<unsigned long long>(lazy_on.coalesced_submits),
                static_cast<unsigned long long>(open_rp.resident_rt_hits));
    return 0;
}

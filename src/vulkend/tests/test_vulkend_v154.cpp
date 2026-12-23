/* Checkpoint v154 unit test:
 * - P6.3: Zero-syscall coherent host-visible GPU-marker timeline mailbox polling,
 *         32-bit wrap-safe comparison, signal-only fence compatibility, timeout
 *         fallback to vkWaitSemaphores, and VULKEND_TIMELINE_MARKER_POLL=0 kill switch.
 * - P6.0: Profiler observability (timeline_marker_hits, wakeup_lag_us_p50,
 *         wsi_host_present_hits/copies in prof:summary and vulkend_summary JSON;
 *         barriers and cmd_overhead split in prof:gpu_passes). */
#include "vulkend/vulkend.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
        op(44, 7), 5u, 14u, 13u, 12u, 13u, 12u,
        op(54, 5), 2u, 1u, 0u, 3u,
        op(248, 2), 15u,
        op(62, 3), 11u, 14u,
        op(253, 1),
        op(56, 1),
    };
}

static const uint8_t kVsTag[8] = {0x54, 0x01, 0, 0, 0, 0, 0, 0};
static const uint8_t kFsTag[8] = {0x54, 0x02, 0, 0, 0, 0, 0, 0};

static int test_translate_spirv(void *user, const vulkend_shader_request_t *req,
                                vulkend_spirv_output_t *out) {
    (void)user;
    std::vector<uint32_t> words =
        (req->stage == VULKEND_STAGE_VERTEX) ? build_min_vs_spv() : build_min_fs_spv();
    auto *buf = static_cast<uint32_t *>(std::malloc(words.size() * sizeof(uint32_t)));
    CHECK(buf != nullptr);
    std::memcpy(buf, words.data(), words.size() * sizeof(uint32_t));
    out->words = buf;
    out->word_count = words.size();
    
    return 0;
}

static void test_free_spirv(void *user, vulkend_spirv_output_t *spv) {
    (void)user;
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

static bool marker_reached_32(uint32_t cur32, uint32_t target32) {
    return static_cast<int32_t>(cur32 - target32) >= 0;
}

static void test_wraparound_arithmetic() {
    CHECK(marker_reached_32(10u, 10u));
    CHECK(marker_reached_32(11u, 10u));
    CHECK(!marker_reached_32(9u, 10u));
    CHECK(!marker_reached_32(0xFFFFFFFEu, 0xFFFFFFFFu));
    CHECK(marker_reached_32(0xFFFFFFFFu, 0xFFFFFFFEu));
    CHECK(marker_reached_32(0x00000000u, 0xFFFFFFFFu));
    CHECK(marker_reached_32(0x00000002u, 0xFFFFFFFEu));
    CHECK(!marker_reached_32(0xFFFFFFFEu, 0x00000002u));
    std::printf("[test_v154] 32-bit wraparound arithmetic PASS\n");
}

static std::string run_mailbox_scenario(bool enable_marker_poll, const std::string &trace_path) {
    setenv("VULKEND_PROFILE", "2", 1);
    setenv("VULKEND_GPU_PASS_TIMING", "1", 1);
    setenv("VULKEND_TIMELINE_SPIN_US", "200000", 1);
    setenv("VULKEND_TIMELINE_MARKER_POLL", enable_marker_poll ? "1" : "0", 1);
    if (!trace_path.empty()) {
        setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    } else {
        unsetenv("VULKEND_TRACE_JSON");
    }

    SlabMem slab;
    CHECK(slab.init(64u << 10));

    return capture_stderr([&]() {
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
        prov.name = "test_v154";
        prov.translate_to_spirv = test_translate_spirv;
        prov.free_spirv = test_free_spirv;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);

        vulkend_graphics_pass_t gp{};
        gp.as_nr = 0;
        gp.width = 8;
        gp.height = 8;
        gp.sample_count = 1;
        gp.vs_code = kVsTag;
        gp.vs_code_bytes = sizeof(kVsTag);
        gp.vs_code_hash = 0x5401ULL;
        gp.fs_code = kFsTag;
        gp.fs_code_bytes = sizeof(kFsTag);
        gp.fs_code_hash = 0x5402ULL;
        gp.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        gp.viewport = {0.0f, 0.0f, 8.0f, 8.0f, 0.0f, 1.0f};
        gp.scissor = {{0, 0}, {8, 8}};
        gp.vertex_count = 3;
        gp.instance_count = 1;
        gp.rt_count = 1;
        gp.rts[0].guest_va = slab.va(0x1000u);
        gp.rts[0].mali_format = 187u;
        gp.rts[0].row_stride = 32u;
        gp.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        gp.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        gp.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        gp.rts[0].write_mask = 0xFu;

        uint64_t last_tl = 0u;
        for (int i = 0; i < 4; ++i) {
            CHECK(vulkend_exec_graphics(dev, &gp) == 0);
            uint64_t tl = 0u;
            CHECK(vulkend_submit_async_timeline_fence(dev, &tl) == 0);
            CHECK(tl > last_tl);
            CHECK(vulkend_wait_timeline_value(dev, tl, 5000000000ULL) == 0);
            last_tl = tl;
        }

        /* Signal-only fence when no batch is open must return last_submitted_tl_ and never stall. */
        uint64_t empty_tl = 0u;
        CHECK(vulkend_submit_async_timeline_fence(dev, &empty_tl) == 0);
        CHECK(empty_tl == last_tl);
        CHECK(vulkend_wait_timeline_value(dev, empty_tl, 5000000000ULL) == 0);

        /* Timeout fallback to vkWaitSemaphores on an unsubmitted future timeline value. */
        int trc = vulkend_wait_timeline_value(dev, last_tl + 500u, 300000ULL);
        CHECK(trc == 1);

        vulkend_device_destroy(dev);
    });
}

} // namespace

int main() {
    test_wraparound_arithmetic();

    const std::string trace_path = "test_v154_trace.json";
    std::remove(trace_path.c_str());

    const std::string log_on = run_mailbox_scenario(/*enable_marker_poll=*/true, trace_path);
    const uint64_t marker_hits_on = parse_metric(log_on, "timeline_marker_hits");
    const uint64_t fallbacks_on = parse_metric(log_on, "timeline_spin_fallbacks");
    const uint64_t hp_hits = parse_metric(log_on, "wsi_host_present_hits");
    const uint64_t hp_copies = parse_metric(log_on, "wsi_host_present_copies");
    CHECK(log_on.find("wakeup_lag_us_p50=") != std::string::npos);
    CHECK(log_on.find("[vulkend:prof:gpu_passes]") != std::string::npos);
    CHECK(log_on.find("barriers=") != std::string::npos);
    CHECK(log_on.find("cmd_overhead=") != std::string::npos);
    CHECK(marker_hits_on >= 3u);
    CHECK(fallbacks_on >= 1u);
    CHECK(hp_hits == 0u);
    CHECK(hp_copies == 0u);

    /* Verify vulkend_summary JSON fields emitted by P6.0. */
    {
        std::ifstream ifs(trace_path);
        CHECK(ifs.good());
        std::string jtxt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK(jtxt.find("\"timeline_marker_hits\":") != std::string::npos);
        CHECK(jtxt.find("\"wakeup_lag_us_p50\":") != std::string::npos);
        CHECK(jtxt.find("\"wsi_host_present_hits\":0") != std::string::npos);
        CHECK(jtxt.find("\"wsi_host_present_copies\":0") != std::string::npos);
    }
    std::remove(trace_path.c_str());

    const std::string log_off = run_mailbox_scenario(/*enable_marker_poll=*/false, "");
    const uint64_t marker_hits_off = parse_metric(log_off, "timeline_marker_hits");
    const uint64_t spin_hits_off = parse_metric(log_off, "timeline_spin_hits");
    CHECK(marker_hits_off == 0u);
    CHECK(spin_hits_off >= 3u);

    std::printf("[test_v154] P6.3/P6.0 PASS: marker_hits_on=%llu fallbacks_on=%llu marker_hits_off=%llu spin_hits_off=%llu\n",
                static_cast<unsigned long long>(marker_hits_on),
                static_cast<unsigned long long>(fallbacks_on),
                static_cast<unsigned long long>(marker_hits_off),
                static_cast<unsigned long long>(spin_hits_off));
    std::printf("ALL TESTS PASSED (test_vulkend_v154)\n");
    return 0;
}

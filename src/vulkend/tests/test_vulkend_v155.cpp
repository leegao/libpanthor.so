/* Checkpoint v155 unit test:
 * - P8.3: Deferred lazy flush on GROUP_SUBMIT (batch coalescing),
 *         vulkend_reserve_pending_timeline(), coalesced_submits counter in
 *         prof:summary and vulkend_summary JSON, VULKEND_LAZY_FLUSH=0 kill switch,
 *         wait_timeline_value(timeout=0) non-blocking poll triggering flush,
 *         and 2-thread concurrent submit + wait safety. */
#include "vulkend/vulkend.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <sys/mman.h>
#include <thread>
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

static const uint8_t kVsTag[8] = {0x55, 0x01, 0, 0, 0, 0, 0, 0};
static const uint8_t kFsTag[8] = {0x55, 0x02, 0, 0, 0, 0, 0, 0};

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

static vulkend_graphics_pass_t make_min_pass(const SlabMem &slab, size_t rt_off) {
    vulkend_graphics_pass_t gp{};
    gp.as_nr = 0;
    gp.width = 8;
    gp.height = 8;
    gp.sample_count = 1;
    gp.vs_code = kVsTag;
    gp.vs_code_bytes = sizeof(kVsTag);
    gp.vs_code_hash = 0x5501ULL;
    gp.fs_code = kFsTag;
    gp.fs_code_bytes = sizeof(kFsTag);
    gp.fs_code_hash = 0x5502ULL;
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

struct CoalesceResult {
    std::string log;
    uint64_t batches = 0;
    uint64_t coalesced = 0;
};

static CoalesceResult run_coalescing_scenario(bool lazy_flush, const std::string &trace_path) {
    setenv("VULKEND_PROFILE", "2", 1);
    setenv("VULKEND_GPU_PASS_TIMING", "1", 1);
    setenv("VULKEND_LAZY_FLUSH", lazy_flush ? "1" : "0", 1);
    if (!trace_path.empty()) {
        setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    } else {
        unsetenv("VULKEND_TRACE_JSON");
    }

    SlabMem slab;
    CHECK(slab.init(64u << 10));

    CoalesceResult res;
    res.log = capture_stderr([&]() {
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
        prov.name = "test_v155";
        prov.translate_to_spirv = test_translate_spirv;
        prov.free_spirv = test_free_spirv;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);

        vulkend_graphics_pass_t p0 = make_min_pass(slab, 0x1000u);
        vulkend_graphics_pass_t p1 = make_min_pass(slab, 0x2000u);

        /* Simulate 3 frames, each with 2 back-to-back GROUP_SUBMITs before a sync wait. */
        uint64_t prev_tl = 0u;
        for (int f = 0; f < 3; ++f) {
            CHECK(vulkend_exec_graphics(dev, &p0) == 0);
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);
            uint64_t tl0 = vulkend_reserve_pending_timeline(dev);
            CHECK(tl0 > prev_tl);

            CHECK(vulkend_exec_graphics(dev, &p1) == 0);
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);
            uint64_t tl1 = vulkend_reserve_pending_timeline(dev);
            if (lazy_flush) {
                /* Both passes coalesced into one pending batch with the same reserved timeline. */
                CHECK(tl1 == tl0);
            } else {
                /* Immediate flush gives each submit its own timeline value. */
                CHECK(tl1 > tl0);
            }

            /* Wait on tl1 must flush the deferred batch and complete cleanly. */
            CHECK(vulkend_wait_timeline_value(dev, tl1, 5000000000ULL) == 0);
            /* Waiting on tl0 must also succeed immediately. */
            CHECK(vulkend_wait_timeline_value(dev, tl0, 5000000000ULL) == 0);
            prev_tl = tl1;
        }

        vulkend_device_destroy(dev);
    });

    res.batches = parse_metric(res.log, "batches");
    res.coalesced = parse_metric(res.log, "coalesced_submits");
    return res;
}

static void test_multithread_and_nonblocking_poll() {
    setenv("VULKEND_PROFILE", "1", 1);
    setenv("VULKEND_LAZY_FLUSH", "1", 1);
    unsetenv("VULKEND_TRACE_JSON");

    SlabMem slab;
    CHECK(slab.init(64u << 10));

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
    prov.name = "test_v155_mt";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);

    vulkend_graphics_pass_t p0 = make_min_pass(slab, 0x1000u);
    vulkend_graphics_pass_t p1 = make_min_pass(slab, 0x2000u);

    /* Non-blocking poll (timeout=0) must flush a deferred batch so polling loops never livelock. */
    CHECK(vulkend_exec_graphics(dev, &p0) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);
    uint64_t poll_tl = vulkend_reserve_pending_timeline(dev);
    CHECK(poll_tl >= 1u);
    int poll_rc = vulkend_wait_timeline_value(dev, poll_tl, 0ULL);
    CHECK(poll_rc == 0 || poll_rc == 1);
    CHECK(vulkend_wait_timeline_value(dev, poll_tl, 5000000000ULL) == 0);

    /* 2-thread concurrency: producer submits + reserves, consumer waits. */
    std::atomic<uint64_t> shared_tl{0u};
    std::atomic<bool> producer_done{false};

    std::thread producer([&]() {
        for (int i = 0; i < 6; ++i) {
            CHECK(vulkend_exec_graphics(dev, (i & 1) ? &p1 : &p0) == 0);
            CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);
            uint64_t tl = vulkend_reserve_pending_timeline(dev);
            CHECK(tl >= 1u);
            shared_tl.store(tl, std::memory_order_release);
        }
        producer_done.store(true, std::memory_order_release);
    });

    std::thread consumer([&]() {
        uint64_t last_seen = 0u;
        while (!producer_done.load(std::memory_order_acquire) ||
               shared_tl.load(std::memory_order_acquire) > last_seen) {
            uint64_t tl = shared_tl.load(std::memory_order_acquire);
            if (tl > last_seen) {
                CHECK(vulkend_wait_timeline_value(dev, tl, 5000000000ULL) == 0);
                last_seen = tl;
            } else {
                std::this_thread::yield();
            }
        }
    });

    producer.join();
    consumer.join();

    vulkend_device_destroy(dev);
    std::printf("[test_v155] non-blocking poll + 2-thread submit/wait PASS\n");
}

} // namespace

int main() {
    const std::string trace_path = "test_v155_trace.json";
    std::remove(trace_path.c_str());

    CoalesceResult on = run_coalescing_scenario(/*lazy_flush=*/true, trace_path);
    CHECK(on.batches == 3u);
    CHECK(on.coalesced == 3u);

    {
        std::ifstream ifs(trace_path);
        CHECK(ifs.good());
        std::string jtxt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK(jtxt.find("\"coalesced_submits\":3") != std::string::npos);
    }
    std::remove(trace_path.c_str());

    CoalesceResult off = run_coalescing_scenario(/*lazy_flush=*/false, "");
    CHECK(off.batches == 6u);
    CHECK(off.coalesced == 0u);

    test_multithread_and_nonblocking_poll();

    std::printf("[test_v155] P8.3 PASS: lazy_on(batches=%llu, coalesced=%llu) lazy_off(batches=%llu, coalesced=%llu)\n",
                static_cast<unsigned long long>(on.batches),
                static_cast<unsigned long long>(on.coalesced),
                static_cast<unsigned long long>(off.batches),
                static_cast<unsigned long long>(off.coalesced));
    std::printf("ALL TESTS PASSED (test_vulkend_v155)\n");
    return 0;
}

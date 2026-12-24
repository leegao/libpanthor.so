/**
 * Checkpoint v159 regression test:
 *   1. P9.1 telemetry & kill-switch: verifies wsi_host_present_direct_hits is emitted
 *      in [vulkend:prof:summary] and vulkend_summary JSON, and both default
 *      VULKEND_HOST_PRESENT_DIRECT=1 and kill-switch VULKEND_HOST_PRESENT_DIRECT=0
 *      execute graphics passes and flush cleanly.
 *   2. P9.1 host_present API safety: verifies invalid swapchain handles return cleanly
 *      without deadlocking or crashing under the unlocked present path.
 */
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend/vulkend_shader_provider.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
    uint64_t gpu_va = 0x20000000ULL;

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
    out->phys_addr = 0x90000000ULL + page_off;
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
    int pfd[2] = {-1, -1};
    CHECK(pipe(pfd) == 0);
    std::fflush(stderr);
    int saved = dup(STDERR_FILENO);
    CHECK(saved >= 0);
    CHECK(dup2(pfd[1], STDERR_FILENO) >= 0);
    close(pfd[1]);

    fn();

    std::fflush(stderr);
    CHECK(dup2(saved, STDERR_FILENO) >= 0);
    close(saved);

    std::string out;
    char buf[4096];
    ssize_t n;
    while ((n = read(pfd[0], buf, sizeof(buf))) > 0) {
        out.append(buf, static_cast<size_t>(n));
    }
    close(pfd[0]);
    return out;
}

static std::string run_direct_telemetry_case(bool direct_on, const std::string &trace_path) {
    setenv("VULKEND_PROFILE", "1", 1);
    setenv("VULKEND_HOST_PRESENT_DIRECT", direct_on ? "1" : "0", 1);
    if (!trace_path.empty()) {
        setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    } else {
        unsetenv("VULKEND_TRACE_JSON");
    }

    return capture_stderr([&]() {
        SlabMem slab;
        CHECK(slab.init(256u * 1024u));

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
        prov.name = "test_v159";
        prov.translate_to_spirv = stub_translate;
        prov.free_spirv = stub_free;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
        (void)vulkend_register_phys_slab(dev, slab.base, slab.size, slab.gpu_va);
        (void)vulkend_notify_va_map(dev, 0u, slab.gpu_va, slab.base, slab.size,
                                    VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC);

        /* Verify host-present API error handling on invalid swapchain handles. */
        CHECK(vulkend_host_present_register_image(dev, 0u, 0u, slab.gpu_va, 64u, 64u, 44u) != 0);
        uint32_t dummy_idx = 99u;
        CHECK(vulkend_host_present_acquire(dev, 0u, 0u, &dummy_idx) != 0);
        CHECK(vulkend_host_present_submit(dev, 0u, 0u) != 0);
        vulkend_host_present_destroy(dev, 0u);

        const uint8_t fake_vs[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        const uint8_t fake_fs[8] = {8, 7, 6, 5, 4, 3, 2, 1};
        vulkend_graphics_pass_t pass{};
        pass.as_nr = 0;
        pass.width = 16;
        pass.height = 16;
        pass.sample_count = 1;
        pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        pass.cull_mode = VK_CULL_MODE_NONE;
        pass.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        pass.viewport = {0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f};
        pass.scissor = {{0, 0}, {16u, 16u}};
        pass.vertex_count = 3;
        pass.instance_count = 1;
        pass.vs_code = fake_vs;
        pass.vs_code_bytes = sizeof(fake_vs);
        pass.vs_code_hash = 0x15901ULL;
        pass.fs_code = fake_fs;
        pass.fs_code_bytes = sizeof(fake_fs);
        pass.fs_code_hash = 0x15902ULL;
        pass.rt_count = 1;
        pass.rts[0].guest_va = slab.gpu_va + 0x10000ULL;
        pass.rts[0].mali_format = 187u; /* RGBA8_UNORM */
        pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        pass.rts[0].row_stride = 16u * 4u;
        pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
        CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

        /* Pixel should be green (0, 255, 0, 255) from kFragSpv. */
        const uint8_t *px = slab.base + 0x10000ULL;
        CHECK(px[0] == 0u && px[1] == 255u && px[2] == 0u && px[3] == 255u);

        vulkend_device_destroy(dev);
    });
}

} // namespace

int main() {
    const std::string trace_path = "test_v159_trace.json";
    std::remove(trace_path.c_str());

    const std::string log_on = run_direct_telemetry_case(/*direct_on=*/true, trace_path);
    CHECK(log_on.find("wsi_host_present_direct_hits=0") != std::string::npos);

    {
        std::ifstream ifs(trace_path);
        CHECK(ifs.good());
        std::string jtxt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK(jtxt.find("\"wsi_host_present_direct_hits\":0") != std::string::npos);
    }
    std::remove(trace_path.c_str());

    const std::string log_off = run_direct_telemetry_case(/*direct_on=*/false, "");
    CHECK(log_off.find("wsi_host_present_direct_hits=0") != std::string::npos);

    std::printf("[test_v159] P9.1 direct-to-swapchain telemetry & kill-switch PASS\n");
    std::printf("ALL TESTS PASSED (test_vulkend_v159)\n");
    return 0;
}

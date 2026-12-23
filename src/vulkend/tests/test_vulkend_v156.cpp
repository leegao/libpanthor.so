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

void run_tests() {
    setenv("VULKEND_LAZY_FLUSH", "1", 1);
    setenv("VULKEND_LINEAR_UMA_RT", "1", 1);
    setenv("VULKEND_SELECTIVE_OPTIMAL_RT", "1", 1);
    setenv("VULKEND_PROFILE", "1", 1);

    SlabMem slab;
    CHECK(slab.init(2u * 1024u * 1024u));

    uint64_t tl1 = 0u;
    uint64_t tl2 = 0u;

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
        prov.name = "test_v156";
        prov.translate_to_spirv = stub_translate;
        prov.free_spirv = stub_free;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
        (void)vulkend_register_phys_slab(dev, slab.base, slab.size, slab.gpu_va);

        /* Test 2: P6.1 host present C API validation & graceful headless fallback */
        uint32_t img_count = 99u;
        CHECK(vulkend_host_present_create(dev, nullptr, &img_count) == 0u);
        vulkend_host_surface_desc_t desc{};
        desc.kind = VULKEND_HOST_SURFACE_XCB;
        desc.width = 640;
        desc.height = 480;
        desc.vk_format = VK_FORMAT_B8G8R8A8_UNORM;
        desc.present_mode = VK_PRESENT_MODE_FIFO_KHR;
        desc.min_image_count = 3u;
        desc.native_display = nullptr;
        desc.native_window = 0u;
        CHECK(vulkend_host_present_create(dev, &desc, &img_count) == 0u);
        CHECK(img_count == 0u);
        CHECK(vulkend_host_present_register_image(dev, 0u, 0u, slab.va(0x10000), 8, 8, 44u) == -1);
        CHECK(vulkend_host_present_register_image(dev, 999999u, 0u, slab.va(0x10000), 8, 8, 44u) == -1);
        uint32_t host_idx = 0u;
        CHECK(vulkend_host_present_acquire(dev, 999999u, 0u, &host_idx) == -1);
        CHECK(vulkend_host_present_submit(dev, 999999u, 0u) == -1);
        vulkend_host_present_destroy(dev, 999999u);

        /* Test 1: P0 deferred UINT64_MAX timeline resolution (submit_async_timeline_fence
         * after an open VULKEND_LAZY_FLUSH=1 graphics pass returns strictly newer tl2 > tl1) */
        vulkend_graphics_pass_t gp1 = make_min_pass(slab, 0x10000u);
        CHECK(vulkend_exec_graphics(dev, &gp1) == 0);
        CHECK(vulkend_submit_async_timeline_fence(dev, &tl1) == 0);
        CHECK(tl1 >= 1u);
        CHECK(vulkend_wait_timeline_value(dev, tl1, UINT64_MAX) == 0);

        vulkend_graphics_pass_t gp2 = make_min_pass(slab, 0x20000u);
        CHECK(vulkend_exec_graphics(dev, &gp2) == 0);
        CHECK(vulkend_submit_async_timeline_fence(dev, &tl2) == 0);
        CHECK(tl2 > tl1);
        CHECK(vulkend_wait_timeline_value(dev, tl2, UINT64_MAX) == 0);
        CHECK(vulkend_get_timeline_value(dev) >= tl2);

        vulkend_device_destroy(dev);
    });

    /* Test 3: P7.1 VULKEND_SELECTIVE_OPTIMAL_RT=1 bypassed linear_uma_rt for non-PRIME RTs */
    const uint64_t lin_rt = parse_metric(log, "linear_uma_rt");
    CHECK(lin_rt == 0u);
    std::printf("PASS: test_vulkend_v156 (tl1=%llu tl2=%llu linear_uma_rt=%llu)\n",
                static_cast<unsigned long long>(tl1),
                static_cast<unsigned long long>(tl2),
                static_cast<unsigned long long>(lin_rt));
}

} // namespace

int main() {
    run_tests();
    return 0;
}

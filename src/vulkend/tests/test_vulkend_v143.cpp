#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static const uint8_t kVsTag[8] = {0x43, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
static const uint8_t kFsTag[8] = {0x43, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

struct TestVertex {
    float x, y;
    float r, g, b, a;
};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x50000000ULL;

    bool init(size_t sz) {
        size = sz;
        void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, sz);
        return true;
    }
    void destroy() {
        if (base) munmap(base, size);
        base = nullptr;
    }
    uint8_t *ptr(size_t off) { return base + off; }
    uint64_t va(size_t off) const { return va_base + off; }
};

static bool slab_lookup_page(void *user, uint32_t as_nr, uint64_t vpn,
                             vulkend_page_info_t *out) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(user);
    const uint64_t guest_va = vpn << 12;
    if (guest_va < m->va_base || guest_va >= m->va_base + m->size) {
        out->valid = false;
        out->fault_level = 3;
        return false;
    }
    const uint64_t off = (guest_va - m->va_base) & ~0xFFFULL;
    out->valid = true;
    out->host_ptr = m->base + off;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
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

static int test_translate_spirv(void *, const vulkend_shader_request_t *req,
                                vulkend_spirv_output_t *out) {
    std::memset(out, 0, sizeof(*out));
    const uint32_t *src = nullptr;
    size_t words = 0;
    if (req->stage == VULKEND_STAGE_VERTEX) {
        src = kVertSpv;
        words = sizeof(kVertSpv) / sizeof(kVertSpv[0]);
    } else if (req->stage == VULKEND_STAGE_FRAGMENT) {
        src = kFragSpv;
        words = sizeof(kFragSpv) / sizeof(kFragSpv[0]);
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

static bool run_linear_uma_rt_case(bool enable_linear_uma_rt) {
    setenv("VULKEND_SELECTIVE_OPTIMAL_RT", "0", 1);
    setenv("VULKEND_LINEAR_UMA_RT", enable_linear_uma_rt ? "1" : "0", 1);
    setenv("VULKEND_UMA_ZEROCOPY", "1", 1);
    setenv("VULKEND_PROFILE", "2", 1);

    SlabMem mem{};
    CHECK(mem.init(2u * 1024u * 1024u));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ctx = &mem;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v143";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);

    const int slab_rc = vulkend_register_phys_slab(dev, mem.base, mem.size, 0x20000000ULL);
    const bool uma_available = (slab_rc == 0);

    /* Place a tiny triangle in top-left corner and a 64x64 linear RT at page offset 4096. */
    const size_t vb_off = 0x10000u;
    auto *verts = reinterpret_cast<TestVertex *>(mem.ptr(vb_off));
    verts[0] = {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    verts[1] = {-0.9f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    verts[2] = {-1.0f, -0.9f, 1.0f, 0.0f, 0.0f, 1.0f};

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.guest_va = mem.va(vb_off);
    vbind.size_bytes = sizeof(TestVertex) * 3u;
    vbind.stride = sizeof(TestVertex);

    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    const uint32_t w = 64u;
    const uint32_t h = 64u;
    const uint32_t row_stride = w * 4u;
    const size_t rt_off = 4096u;
    const uint64_t rt_va = mem.va(rt_off);
    auto *rt_pixels = reinterpret_cast<uint32_t *>(mem.ptr(rt_off));

    const float clear_rgba[4] = {0x99 / 255.0f, 0x66 / 255.0f, 0x33 / 255.0f, 1.0f};
    vulkend_graphics_pass_t p1{};
    p1.as_nr = 0u;
    p1.width = w;
    p1.height = h;
    p1.sample_count = 1u;
    p1.rt_count = 1u;
    p1.rts[0].guest_va = rt_va;
    p1.rts[0].mali_format = 187u; /* RGBA8_UNORM */
    p1.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p1.rts[0].row_stride = row_stride;
    p1.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p1.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    std::memcpy(p1.rts[0].clear_color, clear_rgba, 16u);
    p1.rts[0].write_mask = 0xFu;
    p1.vs_code = kVsTag;
    p1.vs_code_bytes = sizeof(kVsTag);
    p1.fs_code = kFsTag;
    p1.fs_code_bytes = sizeof(kFsTag);
    p1.vertex_bindings = &vbind;
    p1.vertex_binding_count = 1u;
    p1.vertex_attrs = vattrs;
    p1.vertex_attr_count = 2u;
    p1.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p1.cull_mode = VK_CULL_MODE_NONE;
    p1.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p1.vertex_count = 3u;
    p1.instance_count = 1u;
    p1.viewport = {0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
    p1.scissor = {{0, 0}, {w, h}};

    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);

    /* Bottom-right pixel must match clear color 0xFF336699u. */
    CHECK(rt_pixels[w * h - 1] == 0xFF336699u);

    /* Mutate a pixel outside the corner triangle from CPU, then run two LOAD_OP_LOAD passes
     * (different scissor so they don't coalesce into 1 render pass) to verify:
     * (a) CPU mutation is preserved on UMA-aliased RT without staging preload, and
     * (b) back-to-back preserved RT passes trigger tightened attachment barriers (P4.1). */
    rt_pixels[(h - 2) * w + (w - 2)] = 0xFF112233u;

    vulkend_graphics_pass_t p2 = p1;
    p2.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);

    /* Close RT0's active render pass by executing a pass on a second RT (RT1), then
     * re-bind RT0 with LOAD_OP_LOAD so the preserved-RT attachment barrier fires (P4.1). */
    vulkend_graphics_pass_t p_other = p1;
    p_other.rts[0].guest_va = mem.va(rt_off + 0x20000u);
    CHECK(vulkend_exec_graphics(dev, &p_other) == 0);

    vulkend_graphics_pass_t p3 = p2;
    p3.scissor = {{0, 0}, {8, 8}};
    CHECK(vulkend_exec_graphics(dev, &p3) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);

    CHECK(rt_pixels[w * h - 1] == 0xFF336699u);
    CHECK(rt_pixels[(h - 2) * w + (w - 2)] == 0xFF112233u);

    vulkend_device_destroy(dev);
    mem.destroy();
    return uma_available;
}

static std::string run_and_capture_stderr(bool enable_linear_uma_rt, bool *out_uma_ok) {
    int pipefd[2]{-1, -1};
    CHECK(::pipe(pipefd) == 0);
    int saved_err = ::dup(STDERR_FILENO);
    CHECK(saved_err >= 0);
    ::fflush(stderr);
    CHECK(::dup2(pipefd[1], STDERR_FILENO) >= 0);
    ::close(pipefd[1]);

    const bool uma_ok = run_linear_uma_rt_case(enable_linear_uma_rt);
    if (out_uma_ok) *out_uma_ok = uma_ok;

    ::fflush(stderr);
    CHECK(::dup2(saved_err, STDERR_FILENO) >= 0);
    ::close(saved_err);

    std::string captured;
    char buf[4096];
    ssize_t n = 0;
    while ((n = ::read(pipefd[0], buf, sizeof(buf))) > 0) {
        captured.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    return captured;
}

static uint64_t parse_metric(const std::string &log, const char *key) {
    std::string needle = std::string(key) + "=";
    size_t pos = log.rfind(needle);
    if (pos == std::string::npos) return 0u;
    return std::strtoull(log.c_str() + pos + needle.size(), nullptr, 10);
}

} // namespace

int main() {
    bool uma_on = false;
    std::string log_on = run_and_capture_stderr(/*enable_linear_uma_rt=*/true, &uma_on);
    const uint64_t linear_creates_on = parse_metric(log_on, "linear_uma_rt");
    const uint64_t tight_bar_on = parse_metric(log_on, "tight_bar");
    const uint64_t d2h_skip_on = parse_metric(log_on, "d2h_skipped");

    std::printf("[test_vulkend_v143] ON: uma_avail=%d linear_uma_rt=%llu tight_bar=%llu d2h_skip=%llu\n",
                uma_on ? 1 : 0,
                static_cast<unsigned long long>(linear_creates_on),
                static_cast<unsigned long long>(tight_bar_on),
                static_cast<unsigned long long>(d2h_skip_on));

    if (uma_on) {
        CHECK(linear_creates_on >= 1u);
        CHECK(d2h_skip_on >= 1u);
    }

    bool uma_off = false;
    std::string log_off = run_and_capture_stderr(/*enable_linear_uma_rt=*/false, &uma_off);
    const uint64_t linear_creates_off = parse_metric(log_off, "linear_uma_rt");
    const uint64_t tight_bar_off = parse_metric(log_off, "tight_bar");

    std::printf("[test_vulkend_v143] OFF: uma_avail=%d linear_uma_rt=%llu tight_bar=%llu\n",
                uma_off ? 1 : 0,
                static_cast<unsigned long long>(linear_creates_off),
                static_cast<unsigned long long>(tight_bar_off));

    CHECK(linear_creates_off == 0u);
    CHECK(tight_bar_off >= 1u);

    std::printf("PASS: test_vulkend_v143\n");
    return 0;
}

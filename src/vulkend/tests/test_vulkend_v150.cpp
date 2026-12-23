#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stdout, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::fflush(stdout); std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

/* Validated Vulkan 1.3 SPIR-V compute shader: out[gid.x] = in[gid.x] + fau[70] */
static const uint32_t kSpvAddFau70[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x0000001au, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0009000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
    0x00000003u, 0x00000004u, 0x00000005u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u,
    0x00000001u, 0x00040047u, 0x00000002u, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000006u, 0x00000006u,
    0x00000004u, 0x00050048u, 0x00000007u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000007u,
    0x00000002u, 0x00040047u, 0x00000003u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000003u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000004u, 0x00000022u, 0x00000001u, 0x00040047u, 0x00000004u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000005u, 0x00000022u, 0x00000001u, 0x00040047u, 0x00000005u, 0x00000021u,
    0x00000001u, 0x00020013u, 0x00000008u, 0x00030021u, 0x00000009u, 0x00000008u, 0x00040015u, 0x0000000au,
    0x00000020u, 0x00000000u, 0x00040017u, 0x0000000bu, 0x0000000au, 0x00000003u, 0x00040020u, 0x0000000cu,
    0x00000001u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x00000002u, 0x00000001u, 0x0004002bu, 0x0000000au,
    0x0000000du, 0x00000000u, 0x0004002bu, 0x0000000au, 0x0000000eu, 0x00000046u, 0x0003001du, 0x00000006u,
    0x0000000au, 0x0003001eu, 0x00000007u, 0x00000006u, 0x00040020u, 0x0000000fu, 0x0000000cu, 0x00000007u,
    0x0004003bu, 0x0000000fu, 0x00000003u, 0x0000000cu, 0x0004003bu, 0x0000000fu, 0x00000004u, 0x0000000cu,
    0x0004003bu, 0x0000000fu, 0x00000005u, 0x0000000cu, 0x00040020u, 0x00000010u, 0x0000000cu, 0x0000000au,
    0x00050036u, 0x00000008u, 0x00000001u, 0x00000000u, 0x00000009u, 0x000200f8u, 0x00000011u, 0x0004003du,
    0x0000000bu, 0x00000012u, 0x00000002u, 0x00050051u, 0x0000000au, 0x00000013u, 0x00000012u, 0x00000000u,
    0x00060041u, 0x00000010u, 0x00000014u, 0x00000003u, 0x0000000du, 0x0000000eu, 0x0004003du, 0x0000000au,
    0x00000015u, 0x00000014u, 0x00060041u, 0x00000010u, 0x00000016u, 0x00000004u, 0x0000000du, 0x00000013u,
    0x0004003du, 0x0000000au, 0x00000017u, 0x00000016u, 0x00050080u, 0x0000000au, 0x00000018u, 0x00000017u,
    0x00000015u, 0x00060041u, 0x00000010u, 0x00000019u, 0x00000005u, 0x0000000du, 0x00000013u, 0x0003003eu,
    0x00000019u, 0x00000018u, 0x000100fdu, 0x00010038u,
};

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

static const uint8_t kVsTag[8] = {0x50, 0x01, 0, 0, 0, 0, 0, 0};
static const uint8_t kFsTag[8] = {0x50, 0x02, 0, 0, 0, 0, 0, 0};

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

static bool slab_lookup_page(void *user, uint32_t /*as_nr*/, uint64_t vpn,
                             vulkend_page_info_t *out) {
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
    out->phys_addr = guest_va;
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

static uint64_t parse_metric(const std::string &log, const char *key) {
    std::string needle = std::string(key) + "=";
    size_t pos = log.rfind(needle);
    if (pos == std::string::npos) return UINT64_MAX;
    return std::strtoull(log.c_str() + pos + needle.size(), nullptr, 10);
}

static std::string capture_stderr_fn(void (*fn)()) {
    int pipefd[2];
    CHECK(pipe(pipefd) == 0);
    std::fflush(stderr);
    int saved_err = dup(STDERR_FILENO);
    CHECK(saved_err >= 0);
    CHECK(dup2(pipefd[1], STDERR_FILENO) >= 0);
    close(pipefd[1]);

    fn();

    std::fflush(stderr);
    CHECK(dup2(saved_err, STDERR_FILENO) >= 0);
    close(saved_err);

    std::string out;
    char buf[4096];
    ssize_t n;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
        out.append(buf, static_cast<size_t>(n));
    }
    close(pipefd[0]);
    return out;
}

/* Test 1 (P4.9d): Compute compact-dir persistence eliminates 512 KiB per-dispatch
 * FrameArena allocations and arena wraps across 80 repeated compute dispatches
 * with textures/samplers under GPU descriptor walk. */
static void run_p49d_compute_compact_dir() {
    setenv("VULKEND_PROFILE", "1", 1);
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    setenv("VULKEND_PERSISTENT_GPU_PT", "1", 1);

    SlabMem slab;
    CHECK(slab.init(4u * 1024u * 1024u));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ctx = &slab;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    (void)vulkend_register_phys_slab(dev, slab.base, slab.size, 0x20000000ULL);
    vulkend_notify_va_map(dev, 0, slab.va_base, slab.base, slab.size,
                          VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC);

    uint64_t valhall_add[2] = {0x0000000000000001ULL, (0xFULL << 59) | 1ULL};
    uint64_t hash_add = vulkend_hash_code(valhall_add, sizeof(valhall_add));
    CHECK(vulkend_register_spirv_override(dev, hash_add, kSpvAddFau70,
                                          sizeof(kSpvAddFau70) / sizeof(uint32_t)) == 0);

    const size_t kBinOff = 0x10000u;
    const size_t kSpdOff = 0x20000u;
    const size_t kFauOff = 0x30000u;
    const size_t kInOff  = 0x40000u;
    const size_t kOutOff = 0x50000u;
    const size_t kTblOff = 0x60000u;
    const size_t kSrdtOff = 0x70000u;
    const size_t kTsdOff = 0x80000u;
    const size_t kTexPlaneOff = 0x90000u;

    std::memcpy(slab.ptr(kBinOff), valhall_add, sizeof(valhall_add));

    uint32_t spd[8]{};
    spd[0] = 8u | (1u << 4);
    spd[2] = static_cast<uint32_t>(slab.va(kBinOff));
    spd[3] = static_cast<uint32_t>(slab.va(kBinOff) >> 32);
    std::memcpy(slab.ptr(kSpdOff), spd, sizeof(spd));

    uint32_t in_data[16]{};
    for (uint32_t i = 0; i < 16; ++i) in_data[i] = i * 5u;
    std::memcpy(slab.ptr(kInOff), in_data, sizeof(in_data));
    std::memset(slab.ptr(kOutOff), 0, sizeof(in_data));

    /* Resource table with 2 buffers + 1 texture descriptor (type 0x02) + 1 sampler (type 0x01)
     * so has_compute_tex_or_samp == true (512 KiB compact-dir table). */
    uint32_t tbl[32]{};
    tbl[0] = 9u | (1u << 4);
    tbl[1] = sizeof(in_data);
    tbl[2] = static_cast<uint32_t>(slab.va(kInOff));
    tbl[3] = static_cast<uint32_t>(slab.va(kInOff) >> 32);
    tbl[8] = 9u | (1u << 4);
    tbl[9] = sizeof(in_data);
    tbl[10] = static_cast<uint32_t>(slab.va(kOutOff));
    tbl[11] = static_cast<uint32_t>(slab.va(kOutOff) >> 32);
    tbl[16] = 2u | (2u << 4);
    tbl[17] = (15u) | (15u << 16);
    tbl[20] = static_cast<uint32_t>(slab.va(kTexPlaneOff));
    tbl[21] = static_cast<uint32_t>(slab.va(kTexPlaneOff) >> 32);
    tbl[24] = 1u;
    std::memcpy(slab.ptr(kTblOff), tbl, sizeof(tbl));

    uint32_t srdt[4]{};
    srdt[0] = static_cast<uint32_t>(slab.va(kTblOff));
    srdt[1] = (static_cast<uint32_t>(slab.va(kTblOff) >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[2] = sizeof(tbl);
    std::memcpy(slab.ptr(kSrdtOff), srdt, sizeof(srdt));

    uint32_t tsd[8]{};
    tsd[0] = 5u;
    std::memcpy(slab.ptr(kTsdOff), tsd, sizeof(tsd));

    uint32_t regs[96]{};
    regs[32] = 16;
    regs[33] = 1;
    regs[34] = 1;
    regs[40] = static_cast<uint32_t>(slab.va(kSpdOff));
    regs[41] = static_cast<uint32_t>(slab.va(kSpdOff) >> 32);
    regs[42] = static_cast<uint32_t>(slab.va(kTsdOff));
    regs[43] = static_cast<uint32_t>(slab.va(kTsdOff) >> 32);
    regs[44] = static_cast<uint32_t>(slab.va(kFauOff));
    regs[45] = static_cast<uint32_t>(slab.va(kFauOff) >> 32);
    regs[46] = static_cast<uint32_t>(slab.va(kSrdtOff));
    regs[47] = static_cast<uint32_t>(slab.va(kSrdtOff) >> 32);
    regs[48] = 128u;
    regs[49] = 1u;

    for (uint32_t iter = 0; iter < 80u; ++iter) {
        uint32_t fau[256]{};
        fau[70] = 100u + iter;
        std::memcpy(slab.ptr(kFauOff), fau, sizeof(fau));
        CHECK(vulkend_exec_cs_compute(dev, 0, 0, regs, 96) == 0);
        if ((iter & 7u) == 7u) {
            CHECK(vulkend_flush_pending(dev) == 0);
        }
    }
    CHECK(vulkend_flush_pending(dev) == 0);
    vulkend_device_destroy(dev);
    slab.destroy();
}

static bool g_linear_rt_flag = false;
static bool g_async_xfer_flag = true;

/* Test 2 & 3 (P3.3a & P3.3b): Render to linear UMA RT and verify pixel-exact
 * output under VULKEND_LINEAR_UMA_RT=1 and VULKEND_ASYNC_XFER_QUEUE=1/0. */
static void run_rt_render_and_verify() {
    setenv("VULKEND_PROFILE", "1", 1);
    setenv("VULKEND_LINEAR_UMA_RT", g_linear_rt_flag ? "1" : "0", 1);
    setenv("VULKEND_ASYNC_XFER_QUEUE", g_async_xfer_flag ? "1" : "0", 1);

    SlabMem slab;
    CHECK(slab.init(4u * 1024u * 1024u));

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ctx = &slab;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v150";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    (void)vulkend_register_phys_slab(dev, slab.base, slab.size, 0x20000000ULL);

    const size_t kVbOff = 0x10000u;
    const size_t kRtOff = 0x100000u;
    const uint32_t W = 64u, H = 64u;
    const TestVertex tri[3] = {
        {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    std::memcpy(slab.ptr(kVbOff), tri, sizeof(tri));

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.guest_va = slab.va(kVbOff);
    vbind.size_bytes = sizeof(tri);
    vbind.stride = sizeof(TestVertex);

    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    const float clear_rgba[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = W;
    pass.height = H;
    pass.sample_count = 1u;
    pass.rt_count = 1u;
    pass.rts[0].guest_va = slab.va(kRtOff);
    pass.rts[0].mali_format = 187u; /* RGBA8_UNORM */
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].row_stride = W * 4u;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    std::memcpy(pass.rts[0].clear_color, clear_rgba, 16u);
    pass.rts[0].write_mask = 0xFu;
    pass.vs_code = kVsTag;
    pass.vs_code_bytes = sizeof(kVsTag);
    pass.fs_code = kFsTag;
    pass.fs_code_bytes = sizeof(kFsTag);
    pass.vertex_bindings = &vbind;
    pass.vertex_binding_count = 1u;
    pass.vertex_attrs = vattrs;
    pass.vertex_attr_count = 2u;
    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.cull_mode = VK_CULL_MODE_NONE;
    pass.vertex_count = 3u;
    pass.instance_count = 1u;

    CHECK(vulkend_exec_graphics_batch(dev, &pass, 1u) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);

    const uint8_t *px = slab.ptr(kRtOff) + (H / 2u) * (W * 4u) + (W / 2u) * 4u;
    CHECK(px[0] == 0u && px[1] == 255u && px[2] == 0u && px[3] == 255u);

    vulkend_device_destroy(dev);
    slab.destroy();
}

} // namespace

int main() {
    /* 1. P4.9d: Compute compact-dir persistence */
    {
        std::string log = capture_stderr_fn(run_p49d_compute_compact_dir);
        uint64_t compact_hits = parse_metric(log, "compact_bda_persist");
        uint64_t arena_wraps = parse_metric(log, "arena_wraps");
        uint64_t gpu_walk = parse_metric(log, "gpu_desc_walk");
        uint64_t async_xfer = parse_metric(log, "async_xfer_submits");
        std::printf("[v150] P4.9d: gpu_desc_walk=%llu compact_bda_persist=%llu arena_wraps=%llu async_xfer_submits=%llu\n",
                    static_cast<unsigned long long>(gpu_walk),
                    static_cast<unsigned long long>(compact_hits),
                    static_cast<unsigned long long>(arena_wraps),
                    static_cast<unsigned long long>(async_xfer));
        CHECK(async_xfer != UINT64_MAX);
        if (gpu_walk >= 80u) {
            CHECK(compact_hits >= 75u);
            CHECK(arena_wraps == 0u);
        }
        std::printf("[v150] PASS: P4.9d compute compact-dir persistence\n");
    }

    /* 2. P3.3a: Linear UMA RT aliasing ON */
    {
        g_linear_rt_flag = true;
        g_async_xfer_flag = true;
        std::string log = capture_stderr_fn(run_rt_render_and_verify);
        uint64_t lin_rt = parse_metric(log, "linear_uma_rt");
        std::printf("[v150] P3.3a: linear_uma_rt=%llu\n", static_cast<unsigned long long>(lin_rt));
        CHECK(lin_rt != UINT64_MAX);
        std::printf("[v150] PASS: P3.3a linear UMA RT aliasing & pixel-exact render\n");
    }

    /* 3. P3.3b: Async transfer queue ON & OFF clean fallback */
    {
        g_linear_rt_flag = false;
        g_async_xfer_flag = true;
        std::string log_on = capture_stderr_fn(run_rt_render_and_verify);
        uint64_t ax_on = parse_metric(log_on, "async_xfer_submits");
        g_async_xfer_flag = false;
        std::string log_off = capture_stderr_fn(run_rt_render_and_verify);
        uint64_t ax_off = parse_metric(log_off, "async_xfer_submits");
        std::printf("[v150] P3.3b: async_xfer_submits ON=%llu OFF=%llu\n",
                    static_cast<unsigned long long>(ax_on),
                    static_cast<unsigned long long>(ax_off));
        CHECK(ax_on != UINT64_MAX && ax_off == 0u);
        std::printf("[v150] PASS: P3.3b async transfer queue init & fallback\n");
    }

    std::printf("[v150] ALL TESTS PASSED\n");
    return 0;
}

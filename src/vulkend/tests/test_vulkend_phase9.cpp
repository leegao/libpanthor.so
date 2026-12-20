#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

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

struct Vertex {
    float x, y;
    float r, g, b, a;
};

static const vulkend_vertex_attr_t kTestAttrs[2] = {
    {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
    {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 8},
};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x20000000ULL;

    explicit SlabMem(size_t sz) : size(sz) {
        void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(p != MAP_FAILED);
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, sz);
    }
    ~SlabMem() {
        if (base) munmap(base, size);
    }
    uint8_t *ptr(uint64_t va) const {
        CHECK(va >= va_base && va < va_base + size);
        return base + (va - va_base);
    }
    static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn,
                            vulkend_page_info_t *out) {
        auto *self = static_cast<SlabMem *>(ctx);
        const uint64_t va = vpn << 12;
        if (va < self->va_base || va >= self->va_base + self->size) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        const uint64_t off = va - self->va_base;
        out->valid = true;
        out->host_ptr = self->base + off;
        out->phys_addr = 0x80000000ULL + off;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        return true;
    }
    static bool lookup_range(void *ctx, uint32_t /*as_nr*/, uint64_t va, size_t len,
                             void **out_host_ptr, uint32_t *out_perm) {
        auto *self = static_cast<SlabMem *>(ctx);
        if (va < self->va_base || va + len > self->va_base + self->size) return false;
        if (out_host_ptr) *out_host_ptr = self->base + (va - self->va_base);
        if (out_perm) *out_perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        return true;
    }
};

static struct vulkend_device *make_dev(SlabMem &slab) {
    vulkend_config_t cfg{};
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.gpu_arch = 10u;
    cfg.transient_arena_bytes = 32u * 1024u * 1024u;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = SlabMem::lookup_page;
    cfg.mem_ops.lookup_range = SlabMem::lookup_range;
    cfg.mem_ctx = &slab;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    return dev;
}

static vulkend_graphics_pass_t make_simple_pass(const vulkend_vertex_binding_t *vb_binding,
                                                uint64_t rt_va,
                                                uint32_t w, uint32_t h,
                                                uint64_t vs_hash, uint64_t fs_hash,
                                                uint64_t fbd_va) {
    vulkend_graphics_pass_t p{};
    p.as_nr = 0;
    p.fbd_va = fbd_va;
    p.width = w;
    p.height = h;
    p.sample_count = 1;
    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p.cull_mode = VK_CULL_MODE_NONE;
    p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p.vs_code_hash = vs_hash;
    p.fs_code_hash = fs_hash;
    p.vertex_bindings = vb_binding;
    p.vertex_binding_count = 1;
    p.vertex_attrs = kTestAttrs;
    p.vertex_attr_count = 2;
    p.vertex_count = 3;
    p.instance_count = 1;
    p.rt_count = 1;
    p.rts[0].guest_va = rt_va;
    p.rts[0].mali_format = 187u; /* RGBA8_UNORM */
    p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p.rts[0].row_stride = w * 4u;
    p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p.rts[0].write_mask = 0xFu;
    return p;
}

/* Test 1: Regression test for AIO Frame-1 repeat bug with VULKEND_DEMAND_D2H=1.
 * Frame 1 (red) -> FULL_D2H -> Frame 2 (green) -> SUBMIT_ASYNC -> FULL_D2H.
 * Before v119, flush_batch_locked returned early when batch_.cmd == VK_NULL_HANDLE,
 * leaving guest RAM stuck on stale Frame 1! */
static void test_demand_d2h_frame_advance_regression() {
    setenv("VULKEND_DEMAND_D2H", "1", 1);
    SlabMem slab(4u * 1024u * 1024u);
    struct vulkend_device *dev = make_dev(slab);
    CHECK(vulkend_register_spirv_override(dev, 0x9001ULL, kVertSpv, sizeof(kVertSpv) / 4u) == 0);
    CHECK(vulkend_register_spirv_override(dev, 0x9002ULL, kFragSpv, sizeof(kFragSpv) / 4u) == 0);

    const uint64_t vb1_va = slab.va_base + 0x10000ULL;
    const uint64_t vb2_va = slab.va_base + 0x12000ULL;
    const uint64_t rt_va = slab.va_base + 0x20000ULL;
    const uint32_t w = 32, h = 32;

    const Vertex tri_red[3] = {
        {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 1.0f, 0.0f, 0.0f, 1.0f},
    };
    const Vertex tri_green[3] = {
        {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    std::memcpy(slab.ptr(vb1_va), tri_red, sizeof(tri_red));
    std::memcpy(slab.ptr(vb2_va), tri_green, sizeof(tri_green));

    vulkend_vertex_binding_t vb1{};
    vb1.binding = 0;
    vb1.stride = sizeof(Vertex);
    vb1.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb1.guest_va = vb1_va;
    vb1.size_bytes = sizeof(tri_red);

    vulkend_vertex_binding_t vb2 = vb1;
    vb2.guest_va = vb2_va;

    /* Frame 1: Red + full flush so guest RAM has Red */
    vulkend_graphics_pass_t p1 = make_simple_pass(&vb1, rt_va, w, h, 0x9001ULL, 0x9002ULL, 0xFBD1ULL);
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
    const uint8_t *px = slab.ptr(rt_va) + (16u * w + 16u) * 4u;
    CHECK(px[0] > 240 && px[1] < 15 && px[2] < 15 && px[3] > 240);

    /* Frame 2: Green -> SUBMIT_ASYNC (arms demand D2H, clears batch_.cmd) -> FULL_D2H */
    vulkend_graphics_pass_t p2 = make_simple_pass(&vb2, rt_va, w, h, 0x9001ULL, 0x9002ULL, 0xFBD1ULL);
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
    CHECK(px[0] < 15 && px[1] > 240 && px[2] < 15 && px[3] > 240);

    vulkend_device_destroy(dev);
    unsetenv("VULKEND_DEMAND_D2H");
    std::printf("[PASS] test_demand_d2h_frame_advance_regression (Frame 1 Red -> Frame 2 Green)\n");
}

/* Test 2 (Phase 9A): Multi-threaded secondary command buffer recording (>256 draws) + 3,000-draw bench. */
static void test_phase9a_mt_secondary_recording() {
    SlabMem slab(4u * 1024u * 1024u);
    const uint64_t vb_va = slab.va_base + 0x10000ULL;
    const uint64_t rt_st_va = slab.va_base + 0x20000ULL;
    const uint64_t rt_mt_va = slab.va_base + 0x40000ULL;
    const uint32_t w = 64, h = 64;
    const Vertex tri_blue[3] = {
        {-1.0f, -1.0f, 0.0f, 0.25f, 1.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 0.25f, 1.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 0.25f, 1.0f, 1.0f},
    };
    std::memcpy(slab.ptr(vb_va), tri_blue, sizeof(tri_blue));

    vulkend_vertex_binding_t vb{};
    vb.binding = 0;
    vb.stride = sizeof(Vertex);
    vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb.guest_va = vb_va;
    vb.size_bytes = sizeof(tri_blue);

    constexpr uint32_t kNumDraws = 3000u;

    /* Run 1: Single-threaded baseline */
    setenv("VULKEND_MT_RECORD", "0", 1);
    struct vulkend_device *dev_st = make_dev(slab);
    CHECK(vulkend_register_spirv_override(dev_st, 0x9101ULL, kVertSpv, sizeof(kVertSpv) / 4u) == 0);
    CHECK(vulkend_register_spirv_override(dev_st, 0x9102ULL, kFragSpv, sizeof(kFragSpv) / 4u) == 0);
    std::vector<vulkend_graphics_pass_t> passes_st(
        kNumDraws, make_simple_pass(&vb, rt_st_va, w, h, 0x9101ULL, 0x9102ULL, 0xFBD2ULL));
    CHECK(vulkend_exec_graphics(dev_st, &passes_st[0]) == 0);
    CHECK(vulkend_flush_pending(dev_st) == 0);
    auto t0 = std::chrono::steady_clock::now();
    CHECK(vulkend_exec_graphics_batch(dev_st, passes_st.data(), kNumDraws) == 0);
    auto t1 = std::chrono::steady_clock::now();
    const double st_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    vulkend_stats_t st_stats{};
    vulkend_get_stats(dev_st, &st_stats);
    CHECK(st_stats.mt_secondary_passes == 0u);
    vulkend_device_destroy(dev_st);

    /* Run 2: Multi-threaded secondary command buffers (VULKEND_MT_RECORD=1) */
    setenv("VULKEND_MT_RECORD", "1", 1);
    setenv("VULKEND_MT_RECORD_THRESHOLD", "256", 1);
    setenv("VULKEND_MT_RECORD_THREADS", "4", 1);
    struct vulkend_device *dev_mt = make_dev(slab);
    CHECK(vulkend_register_spirv_override(dev_mt, 0x9101ULL, kVertSpv, sizeof(kVertSpv) / 4u) == 0);
    CHECK(vulkend_register_spirv_override(dev_mt, 0x9102ULL, kFragSpv, sizeof(kFragSpv) / 4u) == 0);
    std::vector<vulkend_graphics_pass_t> passes_mt(
        kNumDraws, make_simple_pass(&vb, rt_mt_va, w, h, 0x9101ULL, 0x9102ULL, 0xFBD2ULL));
    CHECK(vulkend_exec_graphics(dev_mt, &passes_mt[0]) == 0);
    CHECK(vulkend_flush_pending(dev_mt) == 0);
    auto t2 = std::chrono::steady_clock::now();
    CHECK(vulkend_exec_graphics_batch(dev_mt, passes_mt.data(), kNumDraws) == 0);
    auto t3 = std::chrono::steady_clock::now();
    const double mt_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    vulkend_stats_t mt_stats{};
    vulkend_get_stats(dev_mt, &mt_stats);
    CHECK(mt_stats.mt_secondary_passes >= 1u);
    CHECK(mt_stats.mt_secondary_draws >= kNumDraws);

    /* Verify bit-exact framebuffer match between ST and MT secondary recording */
    CHECK(std::memcmp(slab.ptr(rt_st_va), slab.ptr(rt_mt_va), w * h * 4u) == 0);
    const uint8_t *px = slab.ptr(rt_mt_va) + (32u * w + 32u) * 4u;
    CHECK(px[0] < 10 && px[1] >= 58 && px[1] <= 70 && px[2] > 240 && px[3] > 240);

    vulkend_device_destroy(dev_mt);
    std::printf("[PASS] test_phase9a_mt_secondary_recording (3000 draws: ST=%.2fms MT=%.2fms mt_passes=%llu mt_draws=%llu)\n",
                st_ms, mt_ms,
                static_cast<unsigned long long>(mt_stats.mt_secondary_passes),
                static_cast<unsigned long long>(mt_stats.mt_secondary_draws));
}

/* Test 3 (Phase 9B): Native UMA indirect draw passthrough + VK_KHR_timeline_semaphore sync bridge. */
static void test_phase9b_uma_indirect_and_timeline_sync() {
    SlabMem slab(4u * 1024u * 1024u);
    struct vulkend_device *dev = make_dev(slab);
    CHECK(vulkend_register_spirv_override(dev, 0x9201ULL, kVertSpv, sizeof(kVertSpv) / 4u) == 0);
    CHECK(vulkend_register_spirv_override(dev, 0x9202ULL, kFragSpv, sizeof(kFragSpv) / 4u) == 0);

    const int slab_rc = vulkend_register_phys_slab(dev, slab.base, slab.size, slab.va_base);

    const uint64_t vb_va = slab.va_base + 0x10000ULL;
    const uint64_t ind_va = slab.va_base + 0x14000ULL;
    const uint64_t rt_va = slab.va_base + 0x20000ULL;
    const uint32_t w = 32, h = 32;

    const Vertex tri_yellow[3] = {
        {-1.0f, -1.0f, 1.0f, 1.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 1.0f, 1.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 1.0f, 1.0f, 0.0f, 1.0f},
    };
    std::memcpy(slab.ptr(vb_va), tri_yellow, sizeof(tri_yellow));

    vulkend_vertex_binding_t vb{};
    vb.binding = 0;
    vb.stride = sizeof(Vertex);
    vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb.guest_va = vb_va;
    vb.size_bytes = sizeof(tri_yellow);

    VkDrawIndirectCommand cmd_ind{};
    cmd_ind.vertexCount = 3u;
    cmd_ind.instanceCount = 1u;
    cmd_ind.firstVertex = 0u;
    cmd_ind.firstInstance = 0u;
    std::memcpy(slab.ptr(ind_va), &cmd_ind, sizeof(cmd_ind));

    vulkend_graphics_pass_t p = make_simple_pass(&vb, rt_va, w, h, 0x9201ULL, 0x9202ULL, 0xFBD3ULL);
    p.indirect_draw = true;
    p.indirect_buffer_va = ind_va;
    p.indirect_draw_count = 1u;
    p.indirect_stride = sizeof(VkDrawIndirectCommand);

    CHECK(vulkend_exec_graphics(dev, &p) == 0);

    /* Test VK_KHR_timeline_semaphore async fence submission + wait + counter query */
    uint64_t fence_val = 0u;
    CHECK(vulkend_submit_async_timeline_fence(dev, &fence_val) == 0);
    if (fence_val > 0u) {
        CHECK(vulkend_wait_timeline_value(dev, fence_val, 5000000000ULL) == 0);
        CHECK(vulkend_get_timeline_value(dev) >= fence_val);
    }

    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
    const uint8_t *px = slab.ptr(rt_va) + (16u * w + 16u) * 4u;
    CHECK(px[0] > 240 && px[1] > 240 && px[2] < 15 && px[3] > 240);

    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    if (slab_rc == 0) {
        CHECK(st.uma_indirect_draws >= 1u);
    }

    vulkend_device_destroy(dev);
    std::printf("[PASS] test_phase9b_uma_indirect_and_timeline_sync (slab_rc=%d uma_ind=%llu fence_val=%llu)\n",
                slab_rc,
                static_cast<unsigned long long>(st.uma_indirect_draws),
                static_cast<unsigned long long>(fence_val));
}

/* Custom provider emitting kFragSpv padded with OpNop instructions so spirv-opt -O
 * measurably shrinks word_count while preserving exact output. */
struct PaddedSpvProvider {
    std::vector<uint32_t> vert_copy;
    std::vector<uint32_t> frag_with_nops;
    std::atomic<uint32_t> calls{0u};

    PaddedSpvProvider() {
        vert_copy.assign(kVertSpv, kVertSpv + sizeof(kVertSpv) / 4u);
        frag_with_nops.assign(kFragSpv, kFragSpv + sizeof(kFragSpv) / 4u);
        /* Insert 16 OpNop words (0x00010000) right before OpReturn (0x000100FD) */
        const size_t pos = frag_with_nops.size() - 2u;
        frag_with_nops.insert(frag_with_nops.begin() + static_cast<ptrdiff_t>(pos), 16u, 0x00010000u);
    }

    static int translate(void *ctx, const vulkend_shader_request_t *req, vulkend_spirv_output_t *out) {
        auto *self = static_cast<PaddedSpvProvider *>(ctx);
        self->calls.fetch_add(1u, std::memory_order_relaxed);
        std::memset(out, 0, sizeof(*out));
        out->status = VULKEND_TRANSLATE_OK;
        if (req->stage == VULKEND_STAGE_VERTEX) {
            out->words = self->vert_copy.data();
            out->word_count = self->vert_copy.size();
        } else {
            out->words = self->frag_with_nops.data();
            out->word_count = self->frag_with_nops.size();
        }
        return 0;
    }
};

/* Test 4 (Phase 9D): spirv-opt -O optimization pass + spv_cache_v1 disk caching. */
static void test_phase9d_spirv_opt_and_disk_cache() {
    const std::string cache_dir =
        std::filesystem::temp_directory_path().string() + "/vulkend_p9d_cache_" +
        std::to_string(static_cast<unsigned long>(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(cache_dir, ec);

    setenv("VULKEND_SPIRV_OPT", "1", 1);
    setenv("VULKEND_SPV_DISK_CACHE", "1", 1);
    setenv("VULKEND_SPV_CACHE_DIR", cache_dir.c_str(), 1);

    SlabMem slab(4u * 1024u * 1024u);
    const uint64_t vb_va = slab.va_base + 0x10000ULL;
    const uint64_t rt_va = slab.va_base + 0x20000ULL;
    const uint32_t w = 32, h = 32;
    const Vertex tri_cyan[3] = {
        {-1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 1.0f, 1.0f, 1.0f},
    };
    std::memcpy(slab.ptr(vb_va), tri_cyan, sizeof(tri_cyan));

    vulkend_vertex_binding_t vb{};
    vb.binding = 0;
    vb.stride = sizeof(Vertex);
    vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb.guest_va = vb_va;
    vb.size_bytes = sizeof(tri_cyan);

    PaddedSpvProvider prov;
    vulkend_shader_provider_ops_t ops{};
    ops.name = "test_p9d_padded";
    ops.translate_to_spirv = PaddedSpvProvider::translate;

    /* Cold run: invokes provider + spirv-opt -O + saves optimized SPIR-V to disk cache */
    struct vulkend_device *dev1 = make_dev(slab);
    CHECK(vulkend_register_shader_provider(dev1, &ops, &prov, 100) == 0);
    vulkend_graphics_pass_t p = make_simple_pass(&vb, rt_va, w, h, 0x9301ULL, 0x9302ULL, 0xFBD4ULL);
    CHECK(vulkend_exec_graphics(dev1, &p) == 0);
    CHECK(vulkend_flush_pending(dev1) == 0);
    const uint8_t *px = slab.ptr(rt_va) + (16u * w + 16u) * 4u;
    CHECK(px[0] < 15 && px[1] > 240 && px[2] > 240 && px[3] > 240);

    vulkend_stats_t st1{};
    vulkend_get_stats(dev1, &st1);
    const uint32_t cold_calls = prov.calls.load();
    CHECK(cold_calls >= 2u);
    if (st1.spirv_opt_passes > 0u) {
        CHECK(st1.spirv_opt_words_after < st1.spirv_opt_words_before);
    }
    vulkend_device_destroy(dev1);

    /* Warm run on fresh device: loads optimized SPIR-V straight from disk (0 provider calls) */
    prov.calls.store(0u);
    std::memset(slab.ptr(rt_va), 0, w * h * 4u);
    struct vulkend_device *dev2 = make_dev(slab);
    CHECK(vulkend_register_shader_provider(dev2, &ops, &prov, 100) == 0);
    CHECK(vulkend_exec_graphics(dev2, &p) == 0);
    CHECK(vulkend_flush_pending(dev2) == 0);
    CHECK(px[0] < 15 && px[1] > 240 && px[2] > 240 && px[3] > 240);
    CHECK(prov.calls.load() == 0u);
    vulkend_device_destroy(dev2);

    std::filesystem::remove_all(cache_dir, ec);
    unsetenv("VULKEND_SPIRV_OPT");
    unsetenv("VULKEND_SPV_DISK_CACHE");
    unsetenv("VULKEND_SPV_CACHE_DIR");
    std::printf("[PASS] test_phase9d_spirv_opt_and_disk_cache (opt_passes=%llu words=%llu->%llu warm_calls=0)\n",
                static_cast<unsigned long long>(st1.spirv_opt_passes),
                static_cast<unsigned long long>(st1.spirv_opt_words_before),
                static_cast<unsigned long long>(st1.spirv_opt_words_after));
}

static void test_v120_targeted_va_range_flush() {
    setenv("VULKEND_DEMAND_D2H", "1", 1);
    SlabMem slab(4u * 1024u * 1024u);
    struct vulkend_device *dev = make_dev(slab);
    CHECK(vulkend_register_spirv_override(dev, 0x1201ULL, kVertSpv, sizeof(kVertSpv) / 4u) == 0);
    CHECK(vulkend_register_spirv_override(dev, 0x1202ULL, kFragSpv, sizeof(kFragSpv) / 4u) == 0);

    const uint32_t w = 64u, h = 64u;
    const uint64_t vb1_va = slab.va_base + 0x10000ULL;
    const uint64_t vb2_va = slab.va_base + 0x11000ULL;
    const uint64_t rt_va = slab.va_base + 0x20000ULL;
    const uint64_t unrelated_va = slab.va_base + 0x200000ULL;

    const Vertex tri_magenta[3] = {
        {-1.0f, -1.0f, 1.0f, 0.0f, 1.0f, 1.0f},
        { 3.0f, -1.0f, 1.0f, 0.0f, 1.0f, 1.0f},
        {-1.0f,  3.0f, 1.0f, 0.0f, 1.0f, 1.0f},
    };
    const Vertex tri_cyan[3] = {
        {-1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 1.0f, 1.0f, 1.0f},
    };
    std::memcpy(slab.ptr(vb1_va), tri_magenta, sizeof(tri_magenta));
    std::memcpy(slab.ptr(vb2_va), tri_cyan, sizeof(tri_cyan));
    std::memset(slab.ptr(rt_va), 0, w * h * 4u);

    vulkend_vertex_binding_t vb1{};
    vb1.binding = 0; vb1.stride = sizeof(Vertex);
    vb1.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb1.guest_va = vb1_va; vb1.size_bytes = sizeof(tri_magenta);

    vulkend_vertex_binding_t vb2 = vb1;
    vb2.guest_va = vb2_va; vb2.size_bytes = sizeof(tri_cyan);

    /* Frame 1: render magenta and submit asynchronously (surface stays dirty_on_gpu). */
    vulkend_graphics_pass_t p1 = make_simple_pass(&vb1, rt_va, w, h, 0x1201ULL, 0x1202ULL, 0xFBD1201ULL);
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

    const uint64_t tl_before = vulkend_get_timeline_value(dev);

    /* Non-overlapping VA range must NOT trigger a D2H flush or GPU submission. */
    CHECK(vulkend_flush_va_range(dev, UINT32_MAX, unrelated_va, 65536u) == 0);
    const uint64_t tl_after_non_overlap = vulkend_get_timeline_value(dev);
    CHECK(tl_after_non_overlap == tl_before);

    /* Overlapping VA range MUST flush the dirty RT to guest RAM. */
    CHECK(vulkend_flush_va_range(dev, UINT32_MAX, rt_va, 4096u) == 0);
    const uint8_t *px = slab.ptr(rt_va) + (32u * w + 32u) * 4u;
    CHECK(px[0] > 240 && px[1] < 15 && px[2] > 240 && px[3] > 240);

    const uint64_t tl_after_overlap = vulkend_get_timeline_value(dev);
    CHECK(tl_after_overlap > tl_after_non_overlap);

    /* Second overlapping call on now-clean surface must be a 0-cost no-op. */
    CHECK(vulkend_flush_va_range(dev, UINT32_MAX, rt_va, 4096u) == 0);
    const uint64_t tl_after_second = vulkend_get_timeline_value(dev);
    CHECK(tl_after_second == tl_after_overlap);

    /* Frame 2: advance to cyan and verify targeted flush updates guest RAM. */
    vulkend_graphics_pass_t p2 = make_simple_pass(&vb2, rt_va, w, h, 0x1201ULL, 0x1202ULL, 0xFBD1202ULL);
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);
    CHECK(vulkend_flush_va_range(dev, UINT32_MAX, rt_va, w * h * 4u) == 0);
    CHECK(px[0] < 15 && px[1] > 240 && px[2] > 240 && px[3] > 240);

    vulkend_device_destroy(dev);
    unsetenv("VULKEND_DEMAND_D2H");
    std::printf("[PASS] test_v120_targeted_va_range_flush (tl=%llu->%llu->%llu->%llu)\n",
                static_cast<unsigned long long>(tl_before),
                static_cast<unsigned long long>(tl_after_non_overlap),
                static_cast<unsigned long long>(tl_after_overlap),
                static_cast<unsigned long long>(tl_after_second));
}

} // namespace

int main() {
    test_demand_d2h_frame_advance_regression();
    test_phase9a_mt_secondary_recording();
    test_phase9b_uma_indirect_and_timeline_sync();
    test_phase9d_spirv_opt_and_disk_cache();
    test_v120_targeted_va_range_flush();
    std::printf("ALL Phase 9 + v120 tests PASSED.\n");
    return 0;
}

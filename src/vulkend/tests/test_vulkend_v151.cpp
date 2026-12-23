#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <thread>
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

static const uint8_t kVsTag[8] = {0x51, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
static const uint8_t kFsTag[8] = {0x51, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

struct TestVertex {
    float x, y;
    float r, g, b, a;
};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x62000000ULL;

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
    uint8_t *ptr(size_t off) const { return base + off; }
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

static bool slab_lookup_range(void *user, uint32_t as_nr, uint64_t guest_va,
                              size_t bytes, void **out_host_ptr, uint32_t *out_perm_flags) {
    (void)as_nr;
    auto *m = static_cast<SlabMem *>(user);
    if (guest_va < m->va_base || guest_va + bytes > m->va_base + m->size) return false;
    *out_host_ptr = m->base + (guest_va - m->va_base);
    if (out_perm_flags) *out_perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static int test_translate_spirv(void * /*user*/,
                                const vulkend_shader_request_t *req,
                                vulkend_spirv_output_t *out) {
    if (!req || !out) return -1;
    const bool is_vs = (req->stage == VULKEND_STAGE_VERTEX);
    const uint32_t *src = is_vs ? kVertSpv : kFragSpv;
    const size_t words = is_vs ? (sizeof(kVertSpv) / sizeof(uint32_t))
                               : (sizeof(kFragSpv) / sizeof(uint32_t));
    auto *copy = static_cast<uint32_t *>(std::malloc(words * sizeof(uint32_t)));
    if (!copy) return -1;
    std::memcpy(copy, src, words * sizeof(uint32_t));
    out->words = copy;
    out->word_count = words;
    return 0;
}

static void test_free_spirv(void * /*user*/, vulkend_spirv_output_t *out) {
    if (out && out->words) {
        std::free(const_cast<uint32_t *>(out->words));
        out->words = nullptr;
    }
}

static uint64_t parse_metric(const std::string &log, const char *key) {
    std::string needle = std::string(" ") + key + "=";
    size_t pos = log.rfind(needle);
    if (pos == std::string::npos) return 0u;
    pos += needle.size();
    return std::strtoull(log.c_str() + pos, nullptr, 10);
}

static vulkend_graphics_pass_t make_8rt_pass(const SlabMem &slab, uint32_t w, uint32_t h,
                                             size_t rt0_off, size_t ib_off,
                                             const vulkend_vertex_binding_t *vbind,
                                             const vulkend_vertex_attr_t *vattrs,
                                             VkAttachmentLoadOp rt0_load) {
    vulkend_graphics_pass_t p{};
    p.as_nr = 0;
    p.width = w;
    p.height = h;
    p.sample_count = 1;
    p.vs_code = kVsTag;
    p.vs_code_bytes = sizeof(kVsTag);
    p.vs_code_hash = 0x5101ULL;
    p.fs_code = kFsTag;
    p.fs_code_bytes = sizeof(kFsTag);
    p.fs_code_hash = 0x5102ULL;
    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p.cull_mode = VK_CULL_MODE_NONE;
    p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p.viewport = {0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
    p.scissor = {{0, 0}, {w, h}};

    p.vertex_bindings = vbind;
    p.vertex_binding_count = 1;
    p.vertex_attrs = vattrs;
    p.vertex_attr_count = 2;

    p.indexed = true;
    p.index_buffer_va = slab.va(ib_off);
    p.index_buffer_bytes = 3u * sizeof(uint16_t);
    p.index_type = VK_INDEX_TYPE_UINT16;
    p.index_count = 3;
    p.instance_count = 1;

    /* DX11-style 8-RT framebuffer where only RT0 is bound and RTs 1..7 are inactive. */
    p.rt_count = 8;
    p.rts[0].guest_va = slab.va(rt0_off);
    p.rts[0].mali_format = 187u; /* R8G8B8A8_UNORM */
    p.rts[0].row_stride = w * 4u;
    p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p.rts[0].load_op = rt0_load;
    p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p.rts[0].write_mask = 0xFu;
    p.rts[0].write_disable = false;

    for (uint32_t i = 1; i < 8u; ++i) {
        p.rts[i].guest_va = 0ULL;
        p.rts[i].mali_format = 187u;
        p.rts[i].row_stride = w * 4u;
        p.rts[i].block_format = VULKEND_BLOCK_LINEAR;
        p.rts[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
        p.rts[i].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        p.rts[i].write_mask = 0xFu;
        p.rts[i].write_disable = true;
    }
    return p;
}

static std::string run_v151_suite() {
    int pipefd[2] = {-1, -1};
    CHECK(pipe(pipefd) == 0);
    std::fflush(stderr);
    int saved_stderr = dup(STDERR_FILENO);
    CHECK(saved_stderr >= 0);
    CHECK(dup2(pipefd[1], STDERR_FILENO) >= 0);
    close(pipefd[1]);

    /* Verify v151 defaults: unset LINEAR_UMA_RT, ASYNC_XFER_QUEUE, EXEC_LOCK_SPLIT, BDA_TLB. */
    unsetenv("VULKEND_LINEAR_UMA_RT");
    unsetenv("VULKEND_ASYNC_XFER_QUEUE");
    unsetenv("VULKEND_EXEC_LOCK_SPLIT");
    unsetenv("VULKEND_BDA_TLB");
    setenv("VULKEND_UMA_ZEROCOPY", "1", 1);
    setenv("VULKEND_PROFILE", "2", 1);

    SlabMem slab;
    CHECK(slab.init(4u * 1024u * 1024u));

    const uint32_t kW = 64u, kH = 64u;
    const size_t kRt0Off = 0x10000u;
    const size_t kVbOff = 0x40000u;
    const size_t kIbOff = 0x41000u;

    const TestVertex verts[3] = {
        {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 1.0f, 0.0f, 0.0f, 1.0f},
    };
    const uint16_t indices[3] = {0, 1, 2};
    std::memcpy(slab.ptr(kVbOff), verts, sizeof(verts));
    std::memcpy(slab.ptr(kIbOff), indices, sizeof(indices));

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.guest_va = slab.va(kVbOff);
    vbind.size_bytes = sizeof(verts);
    vbind.stride = sizeof(TestVertex);
    vbind.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;

    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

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
    prov.name = "test_v151";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    (void)vulkend_register_phys_slab(dev, slab.base, slab.size, 0x20000000ULL);


    /* Phase 1: 6 passes with 8 RTs (RT0 active, RTs 1..7 inactive), 3 coalesced draws per pass
     * sharing identical VB+IB, flushed asynchronously between passes to exercise P4.10 & P4.11. */
    for (int pass_idx = 0; pass_idx < 6; ++pass_idx) {
        const VkAttachmentLoadOp first_load =
            (pass_idx == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        for (int draw_idx = 0; draw_idx < 3; ++draw_idx) {
            vulkend_graphics_pass_t p = make_8rt_pass(
                slab, kW, kH, kRt0Off, kIbOff, &vbind, vattrs,
                (draw_idx == 0) ? first_load : VK_ATTACHMENT_LOAD_OP_LOAD);
            CHECK(vulkend_exec_graphics(dev, &p) == 0);
        }
        uint64_t tl_val = 0;
        CHECK(vulkend_submit_async_timeline_fence(dev, &tl_val) == 0);
        CHECK(tl_val > 0u);
    }

    /* Phase 2: Concurrent multi-threaded stress test of exec_mu_ lock split + queue_mu_ FIFO. */
    std::atomic<int> failures{0};
    auto worker = [&](int /*tid*/) {
        for (int iter = 0; iter < 8; ++iter) {
            vulkend_graphics_pass_t p = make_8rt_pass(
                slab, kW, kH, kRt0Off, kIbOff, &vbind, vattrs, VK_ATTACHMENT_LOAD_OP_LOAD);
            if (vulkend_exec_graphics(dev, &p) != 0) {
                failures.fetch_add(1);
                return;
            }
            uint64_t tl = 0;
            if (vulkend_submit_async_timeline_fence(dev, &tl) != 0) {
                failures.fetch_add(1);
                return;
            }
            if (tl > 0u && (iter % 2 == 1)) {
                if (vulkend_wait_timeline_value(dev, tl, 5000000000ULL) != 0) {
                    failures.fetch_add(1);
                    return;
                }
            }
        }
    };
    std::thread t0(worker, 0);
    std::thread t1(worker, 1);
    t0.join();
    t1.join();
    CHECK(failures.load() == 0);

    /* Final synchronous flush to verify pixel output in RT0. */
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);
    const uint8_t *px = slab.ptr(kRt0Off) + (32u * kW + 32u) * 4u;
    CHECK(px[0] >= 250u && px[1] <= 5u && px[2] <= 5u && px[3] >= 250u);

    vulkend_device_destroy(dev);
    slab.destroy();

    std::fflush(stderr);
    CHECK(dup2(saved_stderr, STDERR_FILENO) >= 0);
    close(saved_stderr);

    std::string captured;
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
        captured.append(buf, static_cast<size_t>(n));
    }
    close(pipefd[0]);
    return captured;
}

} // namespace

int main() {
    const std::string log = run_v151_suite();
    const uint64_t pruned_rt = parse_metric(log, "pruned_rt_barriers");
    const uint64_t transient_hits = parse_metric(log, "transient_rt_hits");
    const uint64_t vb_ib_skips = parse_metric(log, "vb_ib_bind_skips");
    const uint64_t lock_splits = parse_metric(log, "exec_lock_splits");
    const uint64_t async_xfer = parse_metric(log, "async_xfer_submits");
    const uint64_t bda_tlb = parse_metric(log, "bda_tlb");
    const uint64_t same_layout = parse_metric(log, "same_layout_bar");

    std::printf("[test_vulkend_v151] pruned_rt_barriers=%llu transient_rt_hits=%llu "
                "same_layout_bar=%llu vb_ib_bind_skips=%llu exec_lock_splits=%llu "
                "async_xfer_submits=%llu bda_tlb=%llu\n",
                static_cast<unsigned long long>(pruned_rt),
                static_cast<unsigned long long>(transient_hits),
                static_cast<unsigned long long>(same_layout),
                static_cast<unsigned long long>(vb_ib_skips),
                static_cast<unsigned long long>(lock_splits),
                static_cast<unsigned long long>(async_xfer),
                static_cast<unsigned long long>(bda_tlb));

    /* 1. P4.10: All 7 inactive RTs across >=6 passes pruned (0 transient RT lookups). */
    CHECK(pruned_rt >= 42u);
    CHECK(transient_hits == 0u);
    /* 2. P4.11: Coalesced draws with identical VB+IB skip redundant binds. */
    CHECK(vb_ib_skips >= 12u);
    /* 3. P4.11: Unlocked vkQueueSubmit FIFO split active on async submits. */
    CHECK(lock_splits >= 6u);
    /* 4. v151 defaults: async_xfer_queue=0, bda_tlb=1. */
    CHECK(async_xfer == 0u);
    CHECK(bda_tlb == 1u);

    std::printf("[test_vulkend_v151] PASS\n");
    return 0;
}

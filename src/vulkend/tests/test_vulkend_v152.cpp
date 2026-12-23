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
    0x07230203u, 0x00010600u, 0x00070000u, 0x0000000Du, 0x00000000u, 0x00020011u,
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

static const uint8_t kVsTag[8] = {0x52, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
static const uint8_t kFsTag[8] = {0x52, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

struct TestVertex {
    float x, y;
    float r, g, b, a;
};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x64000000ULL;

    bool init(size_t sz) {
        size = sz;
        void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, sz);
        return true;
    }
    ~SlabMem() {
        if (base) munmap(base, size);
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

static int test_translate_spirv(void *, const vulkend_shader_request_t *req,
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

static void test_free_spirv(void *, vulkend_spirv_output_t *out) {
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

static bool has_metric(const std::string &log, const char *key) {
    return log.rfind(std::string(" ") + key + "=") != std::string::npos;
}

/* Encode a Valhall v11 Resource Table Descriptor (16 bytes). */
static void write_srt_resource_entry(uint32_t out[4], uint64_t addr, uint32_t size_bytes) {
    /* Valhall v11 Resource descriptor: word[0] = addr_lo, word[1] = addr_hi | contains_descriptors(bit 24),
     * word[2] = size_bytes, word[3] = 0. */
    out[0] = static_cast<uint32_t>(addr & 0xFFFFFFFFULL);
    out[1] = (static_cast<uint32_t>(addr >> 32) & 0xFFFFFFu) | (1u << 24);
    out[2] = size_bytes;
    out[3] = 0u;
}

/* Encode a Valhall v11 Buffer Descriptor (32 bytes, type=9). */
static void write_srt_buffer_entry(uint32_t out[8], uint64_t addr, uint32_t size_bytes) {
    std::memset(out, 0, 32u);
    out[0] = 9u;
    out[1] = size_bytes;
    out[2] = static_cast<uint32_t>(addr & 0xFFFFFFFFULL);
    out[3] = static_cast<uint32_t>((addr >> 32) & 0xFFFFFFFFULL);
}

template <typename Fn>
static std::string capture_stderr(Fn &&fn) {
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

static void run_p410b_and_p412_tests() {
    setenv("VULKEND_PROFILE", "2", 1);
    setenv("VULKEND_LINEAR_UMA_RT", "0", 1);
    setenv("VULKEND_SRDT_CACHE", "1", 1);
    setenv("VULKEND_UMA_ZEROCOPY", "1", 1);

    SlabMem slab;
    CHECK(slab.init(2u << 20));

    const uint32_t W = 32, H = 32;
    const size_t rt0_off = 0x001000u;
    const size_t vb_off = 0x020000u;
    const size_t ib_off = 0x021000u;
    const size_t srdt_base = 0x040000u;
    const size_t ring_tbl_base = 0x060000u;
    const size_t data_buf_off = 0x080000u;

    const TestVertex verts[3] = {
        {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    const uint16_t indices[3] = {0, 1, 2};
    std::memcpy(slab.ptr(vb_off), verts, sizeof(verts));
    std::memcpy(slab.ptr(ib_off), indices, sizeof(indices));

    std::string prof_log = capture_stderr([&]() {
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
        prov.name = "test_v152";
        prov.translate_to_spirv = test_translate_spirv;
        prov.free_spirv = test_free_spirv;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);

        vulkend_vertex_binding_t vbind{};
        vbind.binding = 0;
        vbind.guest_va = slab.va(vb_off);
        vbind.size_bytes = sizeof(verts);
        vbind.stride = sizeof(TestVertex);

        vulkend_vertex_attr_t vattrs[2]{};
        vattrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
        vattrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 8};

        vulkend_graphics_pass_t base{};
        base.as_nr = 0;
        base.width = W;
        base.height = H;
        base.sample_count = 1;
        base.vs_code = kVsTag;
        base.vs_code_bytes = sizeof(kVsTag);
        base.vs_code_hash = 0x5201ULL;
        base.fs_code = kFsTag;
        base.fs_code_bytes = sizeof(kFsTag);
        base.fs_code_hash = 0x5202ULL;
        base.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        base.cull_mode = VK_CULL_MODE_NONE;
        base.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        base.viewport = {0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
        base.scissor = {{0, 0}, {W, H}};
        base.vertex_bindings = &vbind;
        base.vertex_binding_count = 1;
        base.vertex_attrs = vattrs;
        base.vertex_attr_count = 2;
        base.indexed = true;
        base.index_buffer_va = slab.va(ib_off);
        base.index_buffer_bytes = sizeof(indices);
        base.index_type = VK_INDEX_TYPE_UINT16;
        base.index_count = 3;
        base.instance_count = 1;

        /* P4.10b: 8-RT DX11-style pass where slots 1..7 have guest_va=0 and
         * store_op=DONT_CARE, with write_disable=false (exact PanVK DX11 state). */
        base.rt_count = 8u;
        base.rts[0].guest_va = slab.va(rt0_off);
        base.rts[0].mali_format = 187u;
        base.rts[0].row_stride = W * 4u;
        base.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        base.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        base.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        base.rts[0].write_mask = 0xFu;
        base.rts[0].write_disable = false;
        for (uint32_t i = 1u; i < 8u; ++i) {
            base.rts[i].guest_va = 0ULL;
            base.rts[i].mali_format = 187u;
            base.rts[i].row_stride = W * 4u;
            base.rts[i].block_format = VULKEND_BLOCK_LINEAR;
            base.rts[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
            base.rts[i].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            base.rts[i].write_mask = 0xFu;
            base.rts[i].write_disable = false; /* Crucially false on real PanVK DX11! */
        }

        /* P4.12: Rotating ring-VA SRDT test.
         * Place byte-identical table 0 contents at 4 DIFFERENT ring VAs, while table 1
         * mutates each pass so the top-level SRDT directory misses every time.
         * Content-addressed srt_table_cache_ must hit on passes 1..3 for table 0! */
        for (int iter = 0; iter < 4; ++iter) {
            const size_t t0_off = ring_tbl_base + static_cast<size_t>(iter) * 0x200u;
            const size_t t1_off = t0_off + 0x100u;
            write_srt_buffer_entry(reinterpret_cast<uint32_t *>(slab.ptr(t0_off)),
                                   slab.va(data_buf_off), 64u);
            write_srt_buffer_entry(reinterpret_cast<uint32_t *>(slab.ptr(t1_off)),
                                   slab.va(data_buf_off + 0x100u + static_cast<size_t>(iter) * 0x100u), 64u);

            const size_t srdt_off = srdt_base + static_cast<size_t>(iter) * 0x100u;
            uint32_t *srdt = reinterpret_cast<uint32_t *>(slab.ptr(srdt_off));
            write_srt_resource_entry(srdt + 0u, slab.va(t0_off), 32u);
            write_srt_resource_entry(srdt + 4u, slab.va(t1_off), 32u);

            vulkend_graphics_pass_t p = base;
            p.rts[0].load_op = (iter == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            p.fs_srdt_va = slab.va(srdt_off);
            p.fs_srt_table_count = 2u;
            CHECK(vulkend_exec_graphics(dev, &p) == 0);
            CHECK(vulkend_flush_pending(dev) == 0);
        }

        /* Flush RT0 to guest memory and verify green pixel output. */
        CHECK(vulkend_flush_va_range(dev, 0, slab.va(rt0_off), W * H * 4u) == 0);
        const uint8_t *px = slab.ptr(rt0_off + (H / 2u) * W * 4u + (W / 2u) * 4u);
        CHECK(px[0] == 0u && px[1] == 255u && px[2] == 0u && px[3] == 255u);

        vulkend_device_destroy(dev);
    });

    const uint64_t pruned = parse_metric(prof_log, "pruned_rt_barriers");
    const uint64_t transient_hits = parse_metric(prof_log, "transient_rt_hits");
    const uint64_t tbl_hits = parse_metric(prof_log, "srdt_tbl_hits");

    std::printf("[test_v152] P4.10b+P4.12: pruned_rt_barriers=%llu transient_rt_hits=%llu srdt_tbl_hits=%llu\n",
                static_cast<unsigned long long>(pruned),
                static_cast<unsigned long long>(transient_hits),
                static_cast<unsigned long long>(tbl_hits));

    CHECK(pruned >= 28u);
    CHECK(transient_hits == 0u);
    CHECK(tbl_hits >= 3u);
    CHECK(has_metric(prof_log, "srdt_parse"));
    CHECK(has_metric(prof_log, "timeline_spin_polls"));
}

static uint64_t run_spin_backoff_case(int backoff_mode) {
    setenv("VULKEND_PROFILE", "2", 1);
    setenv("VULKEND_TIMELINE_MARKER_POLL", "0", 1);
    setenv("VULKEND_TIMELINE_SPIN_US", "400", 1);
    if (backoff_mode < 0) {
        unsetenv("VULKEND_TIMELINE_SPIN_BACKOFF");
    } else {
        setenv("VULKEND_TIMELINE_SPIN_BACKOFF", backoff_mode ? "1" : "0", 1);
    }

    SlabMem slab;
    CHECK(slab.init(64u << 10));

    std::string prof_log = capture_stderr([&]() {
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
        prov.name = "test_v152";
        prov.translate_to_spirv = test_translate_spirv;
        prov.free_spirv = test_free_spirv;
        CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);

        /* Submit 1 tiny compute/flush batch so [vulkend:prof:summary] emits on destroy. */
        vulkend_graphics_pass_t gp{};
        gp.as_nr = 0;
        gp.width = 8;
        gp.height = 8;
        gp.sample_count = 1;
        gp.vs_code = kVsTag;
        gp.vs_code_bytes = sizeof(kVsTag);
        gp.vs_code_hash = 0x5201ULL;
        gp.fs_code = kFsTag;
        gp.fs_code_bytes = sizeof(kFsTag);
        gp.fs_code_hash = 0x5202ULL;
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
        CHECK(vulkend_exec_graphics(dev, &gp) == 0);

        uint64_t base_tl = 0u;
        CHECK(vulkend_submit_async_timeline_fence(dev, &base_tl) == 0);
        CHECK(vulkend_wait_timeline_value(dev, base_tl, 5000000000ULL) == 0);

        for (int i = 0; i < 6; ++i) {
            int r = vulkend_wait_timeline_value(dev, base_tl + 1000u, 500000ULL);
            CHECK(r == 1); /* Expected VK_TIMEOUT */
        }

        vulkend_device_destroy(dev);
    });

    const uint64_t polls = parse_metric(prof_log, "timeline_spin_polls");
    const uint64_t fallbacks = parse_metric(prof_log, "timeline_spin_fallbacks");
    std::printf("[test_v152] P4.13 backoff=%d: timeline_spin_polls=%llu fallbacks=%llu\n",
                backoff_mode,
                static_cast<unsigned long long>(polls),
                static_cast<unsigned long long>(fallbacks));
    CHECK(fallbacks >= 6u);
    CHECK(polls > 0u);
    return polls;
}

} // namespace

int main() {
    run_p410b_and_p412_tests();
    const uint64_t polls_default = run_spin_backoff_case(-1);
    const uint64_t polls_fixed = run_spin_backoff_case(0);
    const uint64_t polls_backoff = run_spin_backoff_case(1);
    std::printf("[test_v152] P4.13/P5.0a polls: default=%llu fixed=%llu backoff=%llu\n",
                static_cast<unsigned long long>(polls_default),
                static_cast<unsigned long long>(polls_fixed),
                static_cast<unsigned long long>(polls_backoff));
    CHECK(polls_backoff < polls_fixed);
    /* v153 P5.0a: default is fixed cadence (backoff=0) after RADV A/B showed +64/+85 FPS. */
    CHECK(polls_backoff < polls_default);
    std::printf("ALL TESTS PASSED (test_vulkend_v152)\n");
    return 0;
}

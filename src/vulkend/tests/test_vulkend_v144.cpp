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

static const uint8_t kVsTag[8] = {0x44, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
static const uint8_t kFsTag[8] = {0x44, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

struct TestVertex {
    float x, y;
    float r, g, b, a;
};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x60000000ULL;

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
    std::string pat = std::string(key) + "=";
    size_t pos = log.rfind(pat);
    if (pos == std::string::npos) return 0u;
    return std::strtoull(log.c_str() + pos + pat.size(), nullptr, 10);
}

static void write_srt_resource_entry(uint32_t *dst_words, uint64_t tbl_va, uint32_t tbl_bytes) {
    /* Valhall v11 Resource descriptor: word[0] = addr_lo, word[1] = addr_hi | contains_descriptors(bit 24),
     * word[2] = size_bytes. */
    dst_words[0] = static_cast<uint32_t>(tbl_va & 0xFFFFFFFFULL);
    dst_words[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (1u << 24);
    dst_words[2] = tbl_bytes;
    dst_words[3] = 0u;
}

static void write_srt_sampler_entry(uint32_t *dst_words) {
    std::memset(dst_words, 0, 32u);
    dst_words[0] = 1u | (1u << 25);
}

static void write_srt_buffer_entry(uint32_t *dst_words, uint64_t buf_va, uint32_t buf_bytes) {
    std::memset(dst_words, 0, 32u);
    dst_words[0] = 9u;
    dst_words[1] = buf_bytes;
    dst_words[2] = static_cast<uint32_t>(buf_va & 0xFFFFFFFFULL);
    dst_words[3] = static_cast<uint32_t>((buf_va >> 32) & 0xFFFFu);
}

static void run_v144_scenario() {
    /* v151 flipped default VULKEND_LINEAR_UMA_RT to 1; pin =0 here to exercise optimal-RT tight_bar. */
    setenv("VULKEND_LINEAR_UMA_RT", "0", 1);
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
    prov.name = "test_v144";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    (void)vulkend_register_phys_slab(dev, mem.base, mem.size, 0x20000000ULL);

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
    const size_t rt0_off = 0x20000u;
    const size_t rt1_off = 0x40000u;
    const size_t static_tbl_off = 0x80000u;
    const size_t rot_tbl_base = 0x81000u;
    const size_t srdt_base = 0x90000u;
    const size_t data_buf_off = 0xA0000u;

    /* Populate Table 0 (static sampler + buffer) once. */
    uint32_t *static_tbl = reinterpret_cast<uint32_t *>(mem.ptr(static_tbl_off));
    write_srt_sampler_entry(static_tbl + 0u);
    write_srt_buffer_entry(static_tbl + 8u, mem.va(data_buf_off), 256u);

    const float clear_rgba[4] = {0x99 / 255.0f, 0x66 / 255.0f, 0x33 / 255.0f, 1.0f};
    vulkend_graphics_pass_t base{};
    base.as_nr = 0u;
    base.width = w;
    base.height = h;
    base.sample_count = 1u;
    base.rt_count = 1u;
    base.rts[0].guest_va = mem.va(rt0_off);
    base.rts[0].mali_format = 187u;
    base.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    base.rts[0].row_stride = row_stride;
    base.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    base.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    std::memcpy(base.rts[0].clear_color, clear_rgba, 16u);
    base.rts[0].write_mask = 0xFu;
    base.vs_code = kVsTag;
    base.vs_code_bytes = sizeof(kVsTag);
    base.fs_code = kFsTag;
    base.fs_code_bytes = sizeof(kFsTag);
    base.vertex_bindings = &vbind;
    base.vertex_binding_count = 1u;
    base.vertex_attrs = vattrs;
    base.vertex_attr_count = 2u;
    base.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    base.cull_mode = VK_CULL_MODE_NONE;
    base.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    base.vertex_count = 3u;
    base.instance_count = 1u;
    base.viewport = {0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
    base.scissor = {{0, 0}, {w, h}};

    /* Run 4 graphics passes with rotating Table 1 and static Table 0, alternating
     * between RT0 (LOAD_OP_LOAD after iter 0) and RT1 so preserved RT barriers fire. */
    for (int iter = 0; iter < 4; ++iter) {
        const size_t rot_off = rot_tbl_base + static_cast<size_t>(iter) * 0x100u;
        uint32_t *rot_tbl = reinterpret_cast<uint32_t *>(mem.ptr(rot_off));
        write_srt_buffer_entry(rot_tbl, mem.va(data_buf_off + static_cast<size_t>(iter) * 0x100u), 64u);

        const size_t srdt_off = srdt_base + static_cast<size_t>(iter) * 0x100u;
        uint32_t *srdt = reinterpret_cast<uint32_t *>(mem.ptr(srdt_off));
        write_srt_resource_entry(srdt + 0u, mem.va(static_tbl_off), 64u);
        write_srt_resource_entry(srdt + 4u, mem.va(rot_off), 32u);

        vulkend_graphics_pass_t p = base;
        p.rts[0].load_op = (iter == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        p.fs_srdt_va = mem.va(srdt_off);
        p.fs_srt_table_count = 2u;
        CHECK(vulkend_exec_graphics(dev, &p) == 0);

        /* Close RT0's render pass by drawing twice to RT1 with identical Set-0 bindings
         * (verifies P4.2 FAU/fault_fb dedup + push_desc_skips). */
        vulkend_graphics_pass_t p_other = base;
        p_other.rts[0].guest_va = mem.va(rt1_off);
        p_other.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        CHECK(vulkend_exec_graphics(dev, &p_other) == 0);
        p_other.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
        CHECK(vulkend_exec_graphics(dev, &p_other) == 0);
    }

    CHECK(vulkend_flush_pending(dev) == 0);

    auto *rt_pixels = reinterpret_cast<uint32_t *>(mem.ptr(rt0_off));
    CHECK(rt_pixels[w * h - 1] == 0xFF336699u);

    vulkend_device_destroy(dev);
    mem.destroy();
}

static std::string run_and_capture_stderr() {
    int pipefd[2];
    CHECK(pipe(pipefd) == 0);
    std::fflush(stderr);
    int saved = dup(STDERR_FILENO);
    CHECK(saved >= 0);
    CHECK(dup2(pipefd[1], STDERR_FILENO) >= 0);
    close(pipefd[1]);

    run_v144_scenario();

    std::fflush(stderr);
    CHECK(dup2(saved, STDERR_FILENO) >= 0);
    close(saved);

    std::string out;
    char buf[4096];
    ssize_t n;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
        out.append(buf, static_cast<size_t>(n));
    }
    close(pipefd[0]);
    return out;
}

} // namespace

int main() {
    const std::string log = run_and_capture_stderr();
    const uint64_t linear_creates = parse_metric(log, "linear_uma_rt");
    const uint64_t tight_bar = parse_metric(log, "tight_bar");
    const uint64_t srdt_tbl_hits = parse_metric(log, "srdt_tbl_hits");
    const uint64_t push_desc_skips = parse_metric(log, "push_desc_skips");

    const uint64_t push_desc = parse_metric(log, "push_desc");
    const uint64_t fau_skip = parse_metric(log, "fau_skip");
    const uint64_t bda_reuse = parse_metric(log, "bda_tbl_reuse");
    const uint64_t cs_skips = parse_metric(log, "cmd_state_skips");
    const uint64_t coalesced = parse_metric(log, "coalesced_draws");
    const uint64_t nb_legacy = parse_metric(log, "nb_legacy");
    std::printf("[test_vulkend_v144] cs_skips=%llu coalesced=%llu nb_legacy=%llu\n", (unsigned long long)cs_skips, (unsigned long long)coalesced, (unsigned long long)nb_legacy);
    std::printf("[test_vulkend_v144] linear_uma_rt=%llu tight_bar=%llu srdt_tbl_hits=%llu push_desc=%llu push_desc_skips=%llu fau_skip=%llu bda_reuse=%llu\n",
                (unsigned long long)linear_creates,
                (unsigned long long)tight_bar,
                (unsigned long long)srdt_tbl_hits,
                (unsigned long long)push_desc,
                (unsigned long long)push_desc_skips,
                (unsigned long long)fau_skip,
                (unsigned long long)bda_reuse);

    /* 1. Explicit VULKEND_LINEAR_UMA_RT=0 must create 0 linear UMA RTs (optimal-RT path). */
    CHECK(linear_creates == 0u);
    /* 2. P4.1 tightened attachment barriers must fire on preserved optimal RTs. */
    CHECK(tight_bar >= 3u);
    /* 3. P4.3 per-table SRDT cache must serve static Table 0 across rotating Table 1 passes. */
    CHECK(srdt_tbl_hits >= 3u);
    /* 4. P4.2 FAU/fault_fb dedup + ActiveCmdState must skip redundant push descriptors. */
    CHECK(push_desc_skips >= 3u);

    std::printf("[test_vulkend_v144] PASS\n");
    return 0;
}

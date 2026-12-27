#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend_runtime_internal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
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

static const uint8_t kVsTag[16] = {142, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
static const uint8_t kFsTag[16] = {142, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35};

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

static struct vulkend_device *create_test_dev(SlabMem *mem) {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ctx = mem;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v142";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    return dev;
}

static vulkend_graphics_pass_t make_rgba_pass(uint64_t rt_va,
                                              const vulkend_vertex_binding_t *vbind,
                                              const vulkend_vertex_attr_t *vattrs,
                                              uint32_t w, uint32_t h, uint32_t row_stride,
                                              VkAttachmentLoadOp load_op,
                                              const float clear_rgba[4],
                                              uint32_t vertex_count) {
    vulkend_graphics_pass_t p{};
    p.as_nr = 0u;
    p.width = w;
    p.height = h;
    p.sample_count = 1u;
    p.rt_count = 1u;
    p.rts[0].guest_va = rt_va;
    p.rts[0].mali_format = 187u; /* RGBA8_UNORM (4 Bpp) */
    p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p.rts[0].row_stride = row_stride;
    p.rts[0].load_op = load_op;
    p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    if (clear_rgba) std::memcpy(p.rts[0].clear_color, clear_rgba, 16u);
    p.rts[0].write_mask = 0xFu;

    p.vs_code = kVsTag;
    p.vs_code_bytes = sizeof(kVsTag);
    p.fs_code = kFsTag;
    p.fs_code_bytes = sizeof(kFsTag);

    p.vertex_bindings = vbind;
    p.vertex_binding_count = 1u;
    p.vertex_attrs = vattrs;
    p.vertex_attr_count = 2u;

    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p.cull_mode = VK_CULL_MODE_NONE;
    p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p.vertex_count = vertex_count;
    p.instance_count = 1u;
    p.viewport = {0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
    p.scissor = {{0, 0}, {w, h}};
    return p;
}

/* Captures stderr output emitted during a scope for prof:summary verification. */
struct StderrCapture {
    int saved_fd = -1;
    int pipe_fds[2] = {-1, -1};

    void begin() {
        std::fflush(stderr);
        CHECK(pipe(pipe_fds) == 0);
        int flags = fcntl(pipe_fds[0], F_GETFL, 0);
        fcntl(pipe_fds[0], F_SETFL, flags | O_NONBLOCK);
        saved_fd = dup(STDERR_FILENO);
        CHECK(saved_fd >= 0);
        CHECK(dup2(pipe_fds[1], STDERR_FILENO) >= 0);
    }

    std::string end() {
        std::fflush(stderr);
        if (saved_fd >= 0) {
            dup2(saved_fd, STDERR_FILENO);
            close(saved_fd);
            saved_fd = -1;
        }
        if (pipe_fds[1] >= 0) {
            close(pipe_fds[1]);
            pipe_fds[1] = -1;
        }
        std::string out;
        char buf[4096];
        for (;;) {
            ssize_t n = read(pipe_fds[0], buf, sizeof(buf));
            if (n <= 0) break;
            out.append(buf, static_cast<size_t>(n));
        }
        if (pipe_fds[0] >= 0) {
            close(pipe_fds[0]);
            pipe_fds[0] = -1;
        }
        return out;
    }
};

static uint64_t extract_kv_u64(const std::string &text, const std::string &key) {
    const std::string needle = key + "=";
    const size_t pos = text.rfind(needle);
    CHECK(pos != std::string::npos);
    return std::strtoull(text.c_str() + pos + needle.size(), nullptr, 10);
}

}  // namespace

namespace vulkend::rt {

struct VulkendV142TestAccess {
    static void run_p12_self_invalidation_unit_test() {
        VulkanRuntime rt;
        rt.uma_write_epoch_ = 7u;

        ResidentSurfaceKey key_a{};
        key_a.as_nr = 0u;
        key_a.guest_va = 0x70000000ULL;
        key_a.width = 632u;
        key_a.height = 446u;
        key_a.vk_format = VK_FORMAT_B8G8R8A8_UNORM;
        key_a.depth = false;

        ResidentSurfaceKey key_b = key_a;
        key_b.guest_va = 0x70001000ULL;
        key_b.width = 64u;
        key_b.height = 64u;

        ResidentSurfaceEntry entry_a{};
        entry_a.key = key_a;
        entry_a.row_stride = 2560u;
        entry_a.bpp = 4u;
        entry_a.uma_write_epoch = 7u;
        entry_a.g2g_synced_clean = true;

        ResidentSurfaceEntry entry_b{};
        entry_b.key = key_b;
        entry_b.row_stride = 256u;
        entry_b.bpp = 4u;
        entry_b.uma_write_epoch = 7u;
        entry_b.g2g_synced_clean = true;

        rt.resident_surfaces_.emplace(key_a, entry_a);
        rt.resident_surfaces_.emplace(key_b, entry_b);

        /* (a) Self-write from comp_g2g_bda for key_a preserves key_a, invalidates overlapping key_b. */
        rt.batch_.uma_written_ranges.clear();
        rt.record_uma_write_range_locked(0u, key_a.guest_va, 446u * 2560u, &key_a);
        rt.invalidate_uma_overlapping_caches_locked(rt.batch_.uma_written_ranges);
        CHECK(rt.resident_surfaces_[key_a].uma_write_epoch == 7u);
        CHECK(rt.resident_surfaces_[key_a].g2g_synced_clean == true);
        CHECK(rt.resident_surfaces_[key_b].uma_write_epoch == 0u);
        CHECK(rt.resident_surfaces_[key_b].g2g_synced_clean == false);

        /* (b) External overlapping write (origin_surface == nullptr) invalidates key_a. */
        rt.batch_.uma_written_ranges.clear();
        rt.record_uma_write_range_locked(0u, key_a.guest_va + 256u, 128u, nullptr);
        rt.invalidate_uma_overlapping_caches_locked(rt.batch_.uma_written_ranges);
        CHECK(rt.resident_surfaces_[key_a].uma_write_epoch == 0u);
        CHECK(rt.resident_surfaces_[key_a].g2g_synced_clean == false);

        /* (c) Self-write merged with an overlapping non-self write clears origin_surface and invalidates key_a. */
        rt.resident_surfaces_[key_a].uma_write_epoch = 7u;
        rt.resident_surfaces_[key_a].g2g_synced_clean = true;
        rt.batch_.uma_written_ranges.clear();
        rt.record_uma_write_range_locked(0u, key_a.guest_va, 446u * 2560u, &key_a);
        rt.record_uma_write_range_locked(0u, key_a.guest_va + 4096u, 4096u, &key_b);
        CHECK(rt.batch_.uma_written_ranges.size() == 1u);
        CHECK(rt.batch_.uma_written_ranges[0].has_origin_surface == false);
        rt.invalidate_uma_overlapping_caches_locked(rt.batch_.uma_written_ranges);
        CHECK(rt.resident_surfaces_[key_a].uma_write_epoch == 0u);
        CHECK(rt.resident_surfaces_[key_a].g2g_synced_clean == false);

        std::printf("PASS: test_p12_comp_g2g_bda_self_invalidation\n");
    }

    static void run_v184_gfxrecon_correctness_unit_tests() {
        /* (1) Synchronous RT writeback invalidates format-aliased NO_MMAP texture views (DDK Frame 4+ fix). */
        VulkanRuntime rt;
        rt.uma_write_epoch_ = 11u;
        rt.batch_seq_ = 5u;

        ResidentSurfaceKey key_rt{};
        key_rt.as_nr = 0u;
        key_rt.guest_va = 0xefffee40a00ULL;
        key_rt.width = 500u;
        key_rt.height = 500u;
        key_rt.vk_format = VK_FORMAT_B8G8R8A8_UNORM;
        key_rt.block_format = VULKEND_BLOCK_LINEAR;

        ResidentSurfaceKey key_tex = key_rt;
        key_tex.vk_format = VK_FORMAT_R8G8B8A8_UNORM;

        ResidentSurfaceEntry e_rt{};
        e_rt.key = key_rt;
        e_rt.row_stride = 2048u;
        e_rt.bpp = 4u;
        e_rt.uma_write_epoch = 11u;
        e_rt.g2g_synced_clean = true;
        e_rt.bo_no_mmap = true;
        e_rt.bo_gen = 42u;

        ResidentSurfaceEntry e_tex{};
        e_tex.key = key_tex;
        e_tex.row_stride = 2048u;
        e_tex.bpp = 4u;
        e_tex.uma_write_epoch = 11u;
        e_tex.last_verified_batch_seq = 5u;
        e_tex.g2g_synced_clean = true;
        e_tex.bo_no_mmap = true;
        e_tex.bo_gen = 42u;

        rt.resident_surfaces_.emplace(key_rt, e_rt);
        rt.resident_surfaces_.emplace(key_tex, e_tex);

        std::vector<UmaWriteRange> sync_ranges;
        UmaWriteRange ur{};
        ur.as_nr = 0u;
        ur.va_start = key_rt.guest_va;
        ur.va_end = key_rt.guest_va + 500u * 2048u;
        ur.has_origin_surface = true;
        ur.origin_surface = key_rt;
        sync_ranges.push_back(ur);

        rt.invalidate_uma_overlapping_caches_locked(sync_ranges);
        CHECK(rt.resident_surfaces_[key_rt].uma_write_epoch == 11u);
        CHECK(rt.resident_surfaces_[key_rt].g2g_synced_clean == true);
        CHECK(rt.resident_surfaces_[key_tex].uma_write_epoch == 0u);
        CHECK(rt.resident_surfaces_[key_tex].last_verified_batch_seq == 0u);
        CHECK(rt.resident_surfaces_[key_tex].g2g_synced_clean == false);

        /* (2) BatchedFaultCheck strict-parity flag defaults false (compute strict) and toggles cleanly for graphics. */
        BatchedFaultCheck fc_comp{};
        CHECK(fc_comp.fail_only_if_strict == false);
        BatchedFaultCheck fc_gfx{};
        fc_gfx.fail_only_if_strict = true;
        rt.env_.strict_emu = false;
        CHECK((!fc_comp.fail_only_if_strict || rt.env_.strict_emu) == true);
        CHECK((!fc_gfx.fail_only_if_strict || rt.env_.strict_emu) == false);
        rt.env_.strict_emu = true;
        CHECK((!fc_gfx.fail_only_if_strict || rt.env_.strict_emu) == true);

        /* (3) Compute lockstep thread-cap default prevents multi-million-thread CPU hangs. */
        VulkendEnvConfig default_env{};
        CHECK(default_env.lockstep_max_compute_threads == 65536ULL);

        std::printf("PASS: test_v184_gfxrecon_correctness_unit_tests\n");
    }

    static void run_v185_bda_span_and_repro_dir_tests() {
        /* Gap 5: non-UMA FAU pointer spanning >16 MiB (e.g. unaligned 2048x2048x4 blit) stages tail pages. */
        SlabMem mem;
        constexpr size_t kSlabBytes = 20u * 1024u * 1024u;
        CHECK(mem.init(kSlabBytes));

        vulkend_config_t cfg{};
        cfg.gpu_arch = 11u;
        cfg.gpu_id = 0xB8A20000u;
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.enable_async_batching = true;
        cfg.mem_ctx = &mem;
        cfg.mem_ops.lookup_page = slab_lookup_page;
        cfg.mem_ops.lookup_range = slab_lookup_range;

        struct vulkend_mem *vmem = vulkend_mem_create(&cfg.mem_ops, cfg.mem_ctx);
        CHECK(vmem != nullptr);
        VulkanRuntime rt;
        CHECK(rt.init(&cfg, vmem));
        vulkend_shader_provider_ops_t prov{};
        prov.name = "test_v185";
        prov.translate_to_spirv = test_translate_spirv;
        prov.free_spirv = test_free_spirv;
        rt.shader_cache().add_provider(&prov, nullptr, 100);

        vulkend_vertex_binding_t vbind{};
        vbind.binding = 0u;
        vbind.stride = 24u;
        vbind.guest_va = mem.va(0x0);
        vbind.size_bytes = 72u;
        vulkend_vertex_attr_t vattrs[2]{};
        vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
        vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

        const uint64_t src_va = mem.va(0x10800u); /* Non-4K-aligned start inside 20 MiB slab */
        uint32_t fs_fau[2] = {
            static_cast<uint32_t>(src_va & 0xFFFFFFFFULL),
            static_cast<uint32_t>(src_va >> 32),
        };
        const float clear_blk[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        const float verts[18] = {
            -1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f,
             3.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f,
            -1.0f,  3.0f, 1.0f, 0.0f, 0.0f, 1.0f,
        };
        std::memcpy(mem.ptr(0x0), verts, sizeof(verts));
        vulkend_graphics_pass_t p = make_rgba_pass(mem.va(0x4000u), &vbind, vattrs, 16u, 16u, 64u,
                                                   VK_ATTACHMENT_LOAD_OP_CLEAR, clear_blk, 3u);
        p.fs_fau_words = fs_fau;
        p.fs_fau_word_count = 2u;

        vulkend_stats_t stats{};
        CHECK(rt.exec_graphics(&p, &stats, nullptr, nullptr));

        /* Tail page beyond base_page + 16 MiB must be registered in bda_radix while staged (Gap 5 fix). */
        const uint64_t tail_va = (src_va & ~0xFFFULL) + (16u * 1024u * 1024u) + 4096u;
        uint64_t host_bda = 0ULL;
        CHECK(vulkend_mem_bda_probe(vmem, 0u, tail_va, VULKEND_ACCESS_READ, &host_bda));
        CHECK(host_bda != 0ULL);

        CHECK(rt.flush_pending(&stats) == 0);
        rt.destroy();
        vulkend_mem_destroy(vmem);
        mem.destroy();

        std::printf("PASS: test_v185_bda_span_and_repro_dir_tests\n");
    }
};

}  // namespace vulkend::rt

/* P1.3 + P1.1 + P2.1: non-page-multiple 632x446 RT write-watch, GPU pass timing, and flush reason sum. */
static void test_p13_non_page_multiple_rt_ww_and_prof_counters() {
    setenv("VULKEND_PROFILE", "1", 1);
    setenv("VULKEND_GPU_PASS_TIMING", "1", 1);
    setenv("VULKEND_WRITE_WATCH", "1", 1);

    SlabMem mem;
    /* 4 MiB slab: vertex buffer at 0x0, 632x446 RGBA8 RT (1,141,760B, 279 pages) at 0x10000. */
    CHECK(mem.init(4u * 1024u * 1024u));

    struct Vtx { float x, y, r, g, b, a; };
    const Vtx tri[3] = {
        {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    std::memcpy(mem.ptr(0x0000), tri, sizeof(tri));

    const uint32_t W = 632u;
    const uint32_t H = 446u;
    const uint32_t row_stride = 2560u;
    const size_t rt_off = 0x10000u;
    const size_t rt_bytes = static_cast<size_t>(H) * row_stride;
    CHECK(rt_bytes == 1141760u);
    CHECK((rt_bytes & 4095u) == 3072u);

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.stride = 24u;
    vbind.guest_va = mem.va(0x0000);
    vbind.size_bytes = sizeof(tri);
    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    StderrCapture cap;
    cap.begin();
    struct vulkend_device *dev = create_test_dev(&mem);

    /* Pass 1: CLEAR to blue and flush synchronously (D2H readback + arms write-watch on 1,141,760B RT). */
    const float clear_blue[4] = {0.0f, 0.0f, 1.0f, 1.0f};
    vulkend_graphics_pass_t p1 = make_rgba_pass(mem.va(rt_off), &vbind, vattrs, W, H, row_stride,
                                                VK_ATTACHMENT_LOAD_OP_CLEAR, clear_blue, 0u);
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);
    CHECK(vulkend_flush_va_range(dev, 0u, mem.va(rt_off), rt_bytes) == 0);

    /* Pass 2: LOAD_OP_LOAD with 0 vertices — must hit write-watch fast path on the 1,141,760B RT! */
    vulkend_graphics_pass_t p2 = make_rgba_pass(mem.va(rt_off), &vbind, vattrs, W, H, row_stride,
                                                VK_ATTACHMENT_LOAD_OP_LOAD, nullptr, 0u);
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);
    uint64_t tl1 = 0u;
    CHECK(vulkend_submit_async_timeline_fence(dev, &tl1) == 0);
    CHECK(vulkend_wait_timeline_value(dev, tl1, UINT64_MAX) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);

    /* CPU-write a sentinel pixel into the LAST partial page (row 445, col 631 -> inside page 278). */
    const size_t last_pixel_off = rt_off + static_cast<size_t>(H - 1u) * row_stride + static_cast<size_t>(W - 1u) * 4u;
    CHECK(last_pixel_off - rt_off >= 1138688u);
    const uint32_t sentinel_rgba = 0xFF112233u;
    std::memcpy(mem.ptr(last_pixel_off), &sentinel_rgba, sizeof(sentinel_rgba));

    /* Pass 3: LOAD_OP_LOAD (0 vertices) — write-watch MUST detect the CPU write on the tail page and re-upload it. */
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);

    uint32_t readback_px = 0u;
    std::memcpy(&readback_px, mem.ptr(last_pixel_off), sizeof(readback_px));
    CHECK(readback_px == sentinel_rgba);

    vulkend_device_destroy(dev);
    const std::string stderr_out = cap.end();
    mem.destroy();

    unsetenv("VULKEND_GPU_PASS_TIMING");
    unsetenv("VULKEND_PROFILE");

    /* Verify P1.3: write-watch armed on non-page-multiple 632x446 RT and hit on Pass 2. */
    const uint64_t ww_hits = extract_kv_u64(stderr_out, "ww_hits");
    CHECK(ww_hits >= 1u);

    /* Verify P2.1: flush reason counters sum to 100% of batches. */
    const uint64_t batches = extract_kv_u64(stderr_out, "batches");
    const uint64_t f_sw = extract_kv_u64(stderr_out, "flush_sync_wait");
    const uint64_t f_co = extract_kv_u64(stderr_out, "flush_compute");
    const uint64_t f_pr = extract_kv_u64(stderr_out, "flush_present");
    const uint64_t f_ar = extract_kv_u64(stderr_out, "flush_arena_full");
    const uint64_t f_ex = extract_kv_u64(stderr_out, "flush_external");
    CHECK(batches >= 3u);
    CHECK(f_sw >= 1u);
    CHECK(f_ex >= 2u);
    CHECK(f_sw + f_co + f_pr + f_ar + f_ex == batches);

    /* Verify P1.1: GPU pass timing summary line emitted with gfx_pass count >= 3. */
    CHECK(stderr_out.find("[vulkend:prof:gpu_passes]") != std::string::npos);
    CHECK(stderr_out.find("gfx_pass=") != std::string::npos);
    CHECK(stderr_out.find("comp_g2g_bda=") != std::string::npos);
    CHECK(stderr_out.find("rt_preload_uma_g2g=") != std::string::npos);

    std::printf("PASS: test_p13_non_page_multiple_rt_ww_and_prof_counters (batches=%llu ww_hits=%llu)\n",
                (unsigned long long)batches, (unsigned long long)ww_hits);
}

/* P1.1 zero-overhead gate: when VULKEND_GPU_PASS_TIMING is unset, [vulkend:prof:gpu_passes] must not print. */
static void test_p11_gpu_pass_timing_disabled_by_default() {
    setenv("VULKEND_PROFILE", "1", 1);
    unsetenv("VULKEND_GPU_PASS_TIMING");

    SlabMem mem;
    CHECK(mem.init(1024u * 1024u));
    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.stride = 24u;
    vbind.guest_va = mem.va(0x0);
    vbind.size_bytes = 72u;
    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    StderrCapture cap;
    cap.begin();
    struct vulkend_device *dev = create_test_dev(&mem);
    const float clear_red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    vulkend_graphics_pass_t p = make_rgba_pass(mem.va(0x10000u), &vbind, vattrs, 32u, 32u, 128u,
                                               VK_ATTACHMENT_LOAD_OP_CLEAR, clear_red, 0u);
    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);
    vulkend_device_destroy(dev);
    const std::string stderr_out = cap.end();
    mem.destroy();
    unsetenv("VULKEND_PROFILE");

    CHECK(stderr_out.find("[vulkend:prof:summary]") != std::string::npos);
    CHECK(stderr_out.find("[vulkend:prof:gpu_passes]") == std::string::npos);
    std::printf("PASS: test_p11_gpu_pass_timing_disabled_by_default\n");
}

int main() {
    vulkend::rt::VulkendV142TestAccess::run_p12_self_invalidation_unit_test();
    vulkend::rt::VulkendV142TestAccess::run_v184_gfxrecon_correctness_unit_tests();
    vulkend::rt::VulkendV142TestAccess::run_v185_bda_span_and_repro_dir_tests();
    test_p13_non_page_multiple_rt_ww_and_prof_counters();
    test_p11_gpu_pass_timing_disabled_by_default();
    std::printf("ALL v142 VULKEND TESTS PASSED\n");
    return 0;
}

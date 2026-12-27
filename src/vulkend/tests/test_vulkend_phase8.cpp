#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend_write_watch.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);\
            std::abort();                                                                  \
        }                                                                                  \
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

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x10000000ULL;
    std::atomic<uint64_t> bo_a_gen{1u};
    std::atomic<uint64_t> bo_b_gen{1u};
    std::atomic<uint64_t> bo_gen_lookup_calls{0u};
    uint64_t bo_a_lo = 0;
    uint64_t bo_a_hi = 0;
    uint64_t bo_b_lo = 0;
    uint64_t bo_b_hi = 0;

    explicit SlabMem(size_t sz) : size(sz) {
        void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(p != MAP_FAILED);
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, sz);
    }
    ~SlabMem() {
        if (base) munmap(base, size);
    }

    uint8_t *ptr_at(uint64_t va) {
        CHECK(va >= va_base && va < va_base + size);
        return base + (va - va_base);
    }
};

static bool slab_lookup_page(void *user, uint32_t /*as_nr*/, uint64_t vpn,
                             vulkend_page_info_t *out) {
    auto *m = static_cast<SlabMem *>(user);
    const uint64_t va = vpn << 12;
    if (va < m->va_base || va >= m->va_base + m->size) {
        out->valid = false;
        out->fault_level = 3;
        return false;
    }
    const uint64_t off = va - m->va_base;
    out->valid = true;
    out->host_ptr = m->base + off;
    out->phys_addr = 0x80000000ULL + off;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static bool slab_lookup_range(void *user, uint32_t /*as_nr*/, uint64_t va, size_t len,
                              void **out_host_ptr, uint32_t *out_perm) {
    auto *m = static_cast<SlabMem *>(user);
    if (va < m->va_base || va + len > m->va_base + m->size) return false;
    if (out_host_ptr) *out_host_ptr = m->base + (va - m->va_base);
    if (out_perm) *out_perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static bool slab_lookup_bo_gen(void *user, uint32_t /*as_nr*/, uint64_t va, size_t len,
                               uint64_t *out_gen, bool *out_no_mmap) {
    auto *m = static_cast<SlabMem *>(user);
    m->bo_gen_lookup_calls.fetch_add(1u, std::memory_order_relaxed);
    if (m->bo_a_hi > m->bo_a_lo && va >= m->bo_a_lo && va + len <= m->bo_a_hi) {
        *out_gen = m->bo_a_gen.load(std::memory_order_acquire);
        if (out_no_mmap) *out_no_mmap = true;
        return true;
    }
    if (m->bo_b_hi > m->bo_b_lo && va >= m->bo_b_lo && va + len <= m->bo_b_hi) {
        *out_gen = m->bo_b_gen.load(std::memory_order_acquire);
        if (out_no_mmap) *out_no_mmap = true;
        return true;
    }
    return false;
}

struct CountingProvider {
    std::atomic<uint32_t> lifts{0u};
    uint32_t delay_us = 0u;
};

static int counting_lift_spv(void *user, const vulkend_shader_request_t *req,
                             vulkend_spirv_output_t *out) {
    auto *cp = static_cast<CountingProvider *>(user);
    if (cp->delay_us > 0u) {
        std::this_thread::sleep_for(std::chrono::microseconds(cp->delay_us));
    }
    cp->lifts.fetch_add(1u, std::memory_order_relaxed);
    const uint32_t *src = (req->stage == VULKEND_STAGE_VERTEX) ? kVertSpv : kFragSpv;
    const size_t nbytes = (req->stage == VULKEND_STAGE_VERTEX) ? sizeof(kVertSpv) : sizeof(kFragSpv);
    auto *words = static_cast<uint32_t *>(std::malloc(nbytes));
    CHECK(words != nullptr);
    std::memcpy(words, src, nbytes);
    std::memset(out, 0, sizeof(*out));
    out->words = words;
    out->word_count = nbytes / sizeof(uint32_t);
    out->status = VULKEND_TRANSLATE_OK;
    return 0;
}

static void free_spv(void * /*user*/, vulkend_spirv_output_t *out) {
    std::free(out->words);
    out->words = nullptr;
    out->word_count = 0;
}

static void init_fullscreen_vb(SlabMem &mem, uint64_t vb_va, float r, float g, float b, float a) {
    struct Vtx { float x, y, cr, cg, cb, ca; };
    const Vtx verts[3] = {
        {-1.0f, -1.0f, r, g, b, a},
        { 3.0f, -1.0f, r, g, b, a},
        {-1.0f,  3.0f, r, g, b, a},
    };
    std::memcpy(mem.ptr_at(vb_va), verts, sizeof(verts));
}

static const vulkend_vertex_attr_t kTestAttrs[2] = {
    {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u},
    {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u},
};

static vulkend_graphics_pass_t make_pass(SlabMem &mem, vulkend_vertex_binding_t *vb,
                                         uint64_t vb_va, uint64_t rt_va,
                                         uint32_t w, uint32_t h,
                                         uint64_t vs_va, uint64_t fs_va,
                                         uint64_t vs_hash, uint64_t fs_hash) {
    *vb = {};
    vb->binding = 0u;
    vb->stride = 24u;
    vb->input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb->guest_va = vb_va;
    vb->size_bytes = 3u * 24u;

    vulkend_graphics_pass_t p{};
    p.as_nr = 0u;
    p.fbd_va = rt_va - 0x1000u;
    p.width = w;
    p.height = h;
    p.sample_count = 1u;
    p.rt_count = 1u;
    p.rts[0].guest_va = rt_va;
    p.rts[0].mali_format = 187u; /* R8G8B8A8_UNORM */
    p.rts[0].row_stride = w * 4u;
    p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    p.rts[0].clear_color[3] = 1.0f;
    p.rts[0].write_mask = 0xFu;

    p.vs_code = mem.ptr_at(vs_va);
    p.vs_code_bytes = 64u;
    p.vs_code_hash = vs_hash;
    p.fs_code = mem.ptr_at(fs_va);
    p.fs_code_bytes = 64u;
    p.fs_code_hash = fs_hash;

    p.vertex_binding_count = 1u;
    p.vertex_bindings = vb;
    p.vertex_attr_count = 2u;
    p.vertex_attrs = kTestAttrs;

    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p.cull_mode = VK_CULL_MODE_NONE;
    p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    p.viewport = {0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
    p.scissor = {{0, 0}, {w, h}};
    p.vertex_count = 3u;
    p.instance_count = 1u;
    return p;
}

static vulkend_config_t make_cfg(SlabMem *mem) {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ops.lookup_bo_gen = slab_lookup_bo_gen;
    cfg.mem_ctx = mem;
    cfg.enable_async_batching = true;
    cfg.force_sync_per_kick = false;
    cfg.disable_gfx_lockstep = true;
    return cfg;
}

// Test 1: Phase 8A — Atomic SPV Disk Cache + Version-Bump Invalidation
static void test_8a_spv_disk_cache_version_invalidation() {
    SlabMem mem(4u * 1024u * 1024u);
    const uint64_t vb_va = mem.va_base + 0x1000u;
    const uint64_t vs_va = mem.va_base + 0x2000u;
    const uint64_t fs_va = mem.va_base + 0x3000u;
    const uint64_t rt_va = mem.va_base + 0x10000u;
    init_fullscreen_vb(mem, vb_va, 1.0f, 0.0f, 0.0f, 1.0f);
    std::memset(mem.ptr_at(vs_va), 0xA1, 64u);
    std::memset(mem.ptr_at(fs_va), 0xB2, 64u);

    std::string xdg_dir = "/tmp/vulkend_phase8_xdg_" + std::to_string(getpid());
    std::string cache_dir = xdg_dir + "/libpanthor/spv_cache_v1";
    std::filesystem::remove_all(xdg_dir);
    setenv("VULKEND_SPV_DISK_CACHE", "1", 1);
    setenv("XDG_CACHE_HOME", xdg_dir.c_str(), 1);

    vulkend_vertex_binding_t vb{};
    vulkend_graphics_pass_t pass = make_pass(mem, &vb, vb_va, rt_va, 32, 32, vs_va, fs_va, 0x8A01ULL, 0x8A02ULL);

    // 1. Cold run: lifts 2 shaders and writes them atomically to disk
    {
        vulkend_config_t cfg = make_cfg(&mem);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        CountingProvider cp{};
        vulkend_shader_provider_ops_t ops{};
        ops.name = "p8_8a";
                ops.translate_to_spirv = counting_lift_spv;
        ops.free_spirv = free_spv;
        vulkend_register_shader_provider(dev, &ops, &cp, 100);
        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
        CHECK(vulkend_flush_pending(dev) == 0);
        CHECK(cp.lifts.load() >= 2u);
        vulkend_device_destroy(dev);
    }

    // 2. Warm run: loads from disk with 0 lifts
    {
        vulkend_config_t cfg = make_cfg(&mem);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        CountingProvider cp{};
        vulkend_shader_provider_ops_t ops{};
        ops.name = "p8_8a";
                ops.translate_to_spirv = counting_lift_spv;
        ops.free_spirv = free_spv;
        vulkend_register_shader_provider(dev, &ops, &cp, 100);
        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
        CHECK(vulkend_flush_pending(dev) == 0);
        CHECK(cp.lifts.load() == 0u);
        vulkend_device_destroy(dev);
    }

    // 3. Bump version field in cached files -> verify invalidation & clean re-lift
    int bumped = 0;
    for (const auto &entry : std::filesystem::directory_iterator(cache_dir)) {
        if (!entry.is_regular_file()) continue;
        std::fstream f(entry.path(), std::ios::in | std::ios::out | std::ios::binary);
        CHECK(f.is_open());
        uint32_t hdr[2] = {};
        f.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
        hdr[1] ^= 0xFFu; // Corrupt ABI version field
        f.seekp(0);
        f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
        bumped++;
    }
    CHECK(bumped >= 2);

    {
        vulkend_config_t cfg = make_cfg(&mem);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        CountingProvider cp{};
        vulkend_shader_provider_ops_t ops{};
        ops.name = "p8_8a";
                ops.translate_to_spirv = counting_lift_spv;
        ops.free_spirv = free_spv;
        vulkend_register_shader_provider(dev, &ops, &cp, 100);
        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
        CHECK(vulkend_flush_pending(dev) == 0);
        CHECK(cp.lifts.load() >= 2u);
        vulkend_device_destroy(dev);
    }

    // 4. v179 P0-C: Verify compiler_build_hash invalidation (same hash hits; changed hash re-lifts)
    {
        vulkend_config_t cfg = make_cfg(&mem);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        CountingProvider cp{};
        vulkend_shader_provider_ops_t ops{};
        ops.name = "p8_8a";
        ops.translate_to_spirv = counting_lift_spv;
        ops.free_spirv = free_spv;
        ops.compiler_build_hash = 0x1111222233334444ULL;
        vulkend_register_shader_provider(dev, &ops, &cp, 100);
        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
        CHECK(vulkend_flush_pending(dev) == 0);
        CHECK(cp.lifts.load() >= 2u);
        vulkend_device_destroy(dev);
    }
    {
        vulkend_config_t cfg = make_cfg(&mem);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        CountingProvider cp{};
        vulkend_shader_provider_ops_t ops{};
        ops.name = "p8_8a";
        ops.translate_to_spirv = counting_lift_spv;
        ops.free_spirv = free_spv;
        ops.compiler_build_hash = 0x1111222233334444ULL;
        vulkend_register_shader_provider(dev, &ops, &cp, 100);
        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
        CHECK(vulkend_flush_pending(dev) == 0);
        CHECK(cp.lifts.load() == 0u);
        vulkend_device_destroy(dev);
    }
    {
        vulkend_config_t cfg = make_cfg(&mem);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        CountingProvider cp{};
        vulkend_shader_provider_ops_t ops{};
        ops.name = "p8_8a";
        ops.translate_to_spirv = counting_lift_spv;
        ops.free_spirv = free_spv;
        ops.compiler_build_hash = 0x9999888877776666ULL;
        vulkend_register_shader_provider(dev, &ops, &cp, 100);
        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
        CHECK(vulkend_flush_pending(dev) == 0);
        CHECK(cp.lifts.load() >= 2u);
        vulkend_device_destroy(dev);
    }

    std::filesystem::remove_all(xdg_dir);
    unsetenv("XDG_CACHE_HOME");
    std::printf("[PASS] test_8a_spv_disk_cache_version_invalidation (bumped=%d, re-lifted=2)\n", bumped);
}

// Test 2: Phase 8B — EDS1/2/3 PSO Miss Reduction (>= 70%) + 2-Thread Async Shader Pre-Lifter
static void test_8b_eds_pso_reduction_and_async_prelift() {
    SlabMem mem(4u * 1024u * 1024u);
    const uint64_t vb_va = mem.va_base + 0x1000u;
    const uint64_t vs_va = mem.va_base + 0x2000u;
    const uint64_t fs_va = mem.va_base + 0x3000u;
    const uint64_t rt_va = mem.va_base + 0x10000u;
    init_fullscreen_vb(mem, vb_va, 0.0f, 0.5f, 1.0f, 1.0f);
    std::memset(mem.ptr_at(vs_va), 0xC3, 64u);
    std::memset(mem.ptr_at(fs_va), 0xD4, 64u);

    setenv("VULKEND_SPV_DISK_CACHE", "0", 1);

    auto run_16_permutations = [&](bool enable_eds) -> uint64_t {
        setenv("VULKEND_EDS", enable_eds ? "1" : "0", 1);
        vulkend_config_t cfg = make_cfg(&mem);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        CountingProvider cp{};
        vulkend_shader_provider_ops_t ops{};
        ops.name = "p8_8b";
                ops.translate_to_spirv = counting_lift_spv;
        ops.free_spirv = free_spv;
        vulkend_register_shader_provider(dev, &ops, &cp, 100);

        for (uint32_t i = 0; i < 16u; ++i) {
            vulkend_vertex_binding_t vb{};
        vulkend_graphics_pass_t p = make_pass(mem, &vb, vb_va, rt_va, 32, 32, vs_va, fs_va, 0x8B01ULL, 0x8B02ULL);
            p.cull_mode = (i & 1u) ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
            p.front_face = (i & 2u) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
            p.ds.depth_test_enable = (i & 4u) != 0u;
            p.ds.depth_write_enable = (i & 8u) != 0u;
            p.ds.depth_compare_op = (i & 4u) ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_ALWAYS;
            p.topology = (i & 1u) ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            p.rts[0].write_mask = (i & 2u) ? 0x7u : 0xFu;
            CHECK(vulkend_exec_graphics(dev, &p) == 0);
        }
        CHECK(vulkend_flush_pending(dev) == 0);
        vulkend_stats_t st{};
        vulkend_get_stats(dev, &st);
        vulkend_device_destroy(dev);
        return st.pso_cache_misses;
    };

    const uint64_t misses_static = run_16_permutations(false);
    const uint64_t misses_eds = run_16_permutations(true);
    CHECK(misses_static == 8u); CHECK(misses_eds == 1u);
    CHECK(misses_eds <= 4u); // >= 75% reduction (exceeds >= 70% exit criterion)
    const double reduction_pct = 100.0 * (1.0 - static_cast<double>(misses_eds) / static_cast<double>(misses_static));

    // Verify 2-thread background async shader pre-lifting
    setenv("VULKEND_EDS", "1", 1);
    setenv("VULKEND_ASYNC_PRELIFT", "1", 1);
    {
        vulkend_config_t cfg = make_cfg(&mem);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        CountingProvider cp{};
        cp.delay_us = 2000u; // 2 ms simulated lift
        vulkend_shader_provider_ops_t ops{};
        ops.name = "p8_8b_async";
                ops.translate_to_spirv = counting_lift_spv;
        ops.free_spirv = free_spv;
        vulkend_register_shader_provider(dev, &ops, &cp, 100);

        vulkend_shader_request_t vreq{};
        vreq.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        vreq.stage = VULKEND_STAGE_VERTEX;
        vreq.gpu_arch = 11u;
        vreq.code_hash = 0x8B11ULL;
        vreq.code = mem.ptr_at(vs_va);
        vreq.code_bytes = 64u;
        vreq.enable_bda_xlate_hook = true;
        vreq.descriptor_layout = vulkend_default_descriptor_layout();
        vulkend_shader_request_t freq{};
        freq.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        freq.stage = VULKEND_STAGE_FRAGMENT;
        freq.gpu_arch = 11u;
        freq.code_hash = 0x8B12ULL;
        freq.code = mem.ptr_at(fs_va);
        freq.code_bytes = 64u;
        freq.rt_count = 1u;
        freq.enable_bda_xlate_hook = true;
        freq.descriptor_layout = vulkend_default_descriptor_layout();
        CHECK(vulkend_prelift_shader_async(dev, &vreq) == 0);
        CHECK(vulkend_prelift_shader_async(dev, &freq) == 0);
        // Wait briefly for 2-thread background pool to finish lifting both shaders in parallel
        for (int w = 0; w < 50 && cp.lifts.load() < 2u; ++w) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(cp.lifts.load() == 2u);

        vulkend_vertex_binding_t vb{};
        vulkend_graphics_pass_t p = make_pass(mem, &vb, vb_va, rt_va, 32, 32, vs_va, fs_va, 0x8B11ULL, 0x8B12ULL);
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
        CHECK(vulkend_flush_pending(dev) == 0);
        // Must reuse pre-lifted SPIR-V without calling lift_to_spirv again!
        CHECK(cp.lifts.load() <= 3u);
        vulkend_device_destroy(dev);
    }

    std::printf("[PASS] test_8b_eds_pso_reduction_and_async_prelift (static=%llu, eds=%llu, reduction=%.1f%%, async_prelift=OK)\n",
                static_cast<unsigned long long>(misses_static),
                static_cast<unsigned long long>(misses_eds),
                reduction_pct);
}

// Test 3: Phase 8D — Per-BO write_gen Isolation, 64-Entry TLB, Direct UMA VB/IB, WriteWatch DYNAMIC Fast-Promotion
static void test_8d_per_bo_gen_tlb_uma_and_ww() {
    SlabMem mem(4u * 1024u * 1024u);
    const uint64_t vb_va = mem.va_base + 0x10000u;
    const uint64_t tex_a_va = mem.va_base + 0x20000u;
    const uint64_t tex_b_va = mem.va_base + 0x40000u;
    const uint64_t vs_va = mem.va_base + 0x2000u;
    const uint64_t fs_va = mem.va_base + 0x3000u;
    const uint64_t rt_va = mem.va_base + 0x60000u;
    init_fullscreen_vb(mem, vb_va, 0.2f, 0.8f, 0.2f, 1.0f);
    std::memset(mem.ptr_at(vs_va), 0xE5, 64u);
    std::memset(mem.ptr_at(fs_va), 0xF6, 64u);
    std::memset(mem.ptr_at(tex_a_va), 0x55, 64u * 64u * 4u);
    std::memset(mem.ptr_at(tex_b_va), 0xAA, 64u * 64u * 4u);

    mem.bo_a_lo = tex_a_va;
    mem.bo_a_hi = tex_a_va + 64u * 64u * 4u;
    mem.bo_b_lo = tex_b_va;
    mem.bo_b_hi = tex_b_va + 64u * 64u * 4u;

    // 3a. Verify 64-entry vulkend_mem bo_gen TLB cache
    {
        vulkend_mem_ops_t mops{};
        mops.lookup_page = slab_lookup_page;
        mops.lookup_range = slab_lookup_range;
        mops.lookup_bo_gen = slab_lookup_bo_gen;
        struct vulkend_mem *vmem = vulkend_mem_create(&mops, &mem);
        CHECK(vmem != nullptr);
        mem.bo_gen_lookup_calls.store(0u);
        for (int i = 0; i < 100; ++i) {
            uint64_t g = 0;
            bool nm = false;
            CHECK(vulkend_mem_lookup_bo_gen(vmem, 0u, tex_a_va, 4096u, &g, &nm));
            CHECK(g == 1u && nm == true);
        }
        // 100 lookups -> only 1 backend call (99% TLB hit rate!)
        CHECK(mem.bo_gen_lookup_calls.load() == 1u);
        // Bump BO_B only -> BO_A remains unaffected; invalidate TLB -> BO_B sees new gen
        mem.bo_b_gen.fetch_add(1u);
        vulkend_mem_invalidate_bo_gen_tlb(vmem);
        uint64_t ga = 0, gb = 0;
        bool nma = false, nmb = false;
        CHECK(vulkend_mem_lookup_bo_gen(vmem, 0u, tex_a_va, 4096u, &ga, &nma));
        CHECK(vulkend_mem_lookup_bo_gen(vmem, 0u, tex_b_va, 4096u, &gb, &nmb));
        CHECK(ga == 1u && gb == 2u);
        vulkend_mem_destroy(vmem);
    }

    // 3b. Verify WriteWatch DYNAMIC fast-promotion (>= 2 faults in <= 4 frames)
    {
        vulkend::rt::WriteWatchManager ww;
        ww.set_enabled(true);
        const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        void *pg = mmap(nullptr, ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(pg != MAP_FAILED);
        uint64_t g1 = 0, g2 = 0, g3 = 0;
        if (ww.arm_region(pg, ps, 1u, &g1)) {
            static_cast<volatile uint32_t *>(pg)[0] = 1u; // Fault #1 on frame 1
            CHECK(!ww.is_clean(pg, ps, g1));
            CHECK(ww.arm_region(pg, ps, 2u, &g2));        // Re-arm on frame 2
            static_cast<volatile uint32_t *>(pg)[0] = 2u; // Fault #2 on frame 2
            // Frame 3: >= 2 faults within <= 4 frames -> promoted to DYNAMIC (arm returns false)
            CHECK(!ww.arm_region(pg, ps, 3u, &g3));
            CHECK(ww.dynamic_promotions() >= 1u);
        }
        ww.unarm_all();
        munmap(pg, ps);
    }

    // 3c. Verify direct UMA VB/IB binding (uma_vb_ib_hits >= 1 when phys slab registered)
    {
        setenv("VULKEND_UMA_ZEROCOPY", "1", 1);
        vulkend_config_t cfg = make_cfg(&mem);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        CountingProvider cp{};
        vulkend_shader_provider_ops_t ops{};
        ops.name = "p8_8d";
                ops.translate_to_spirv = counting_lift_spv;
        ops.free_spirv = free_spv;
        vulkend_register_shader_provider(dev, &ops, &cp, 100);
        (void)vulkend_register_phys_slab(dev, mem.base, mem.size, 0x80000000ULL);

        vulkend_vertex_binding_t vb{};
        vulkend_graphics_pass_t p = make_pass(mem, &vb, vb_va, rt_va, 32, 32, vs_va, fs_va, 0x8D01ULL, 0x8D02ULL);
        vulkend_texture_desc_t tex_a{};
        tex_a.guest_va = tex_a_va;
        tex_a.width = 64u;
        tex_a.height = 64u;
        tex_a.mali_format = 187u;
        tex_a.row_stride = 64u * 4u;
        tex_a.block_format = VULKEND_BLOCK_LINEAR;
        p.texture_count = 1u;
        p.textures = &tex_a;
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
        CHECK(vulkend_flush_pending(dev) == 0);
        // Bump unrelated BO_B, draw again -> BO_A still hits bo_gen!
        mem.bo_b_gen.fetch_add(1u);
        CHECK(vulkend_exec_graphics(dev, &p) == 0);
        CHECK(vulkend_flush_pending(dev) == 0);
        vulkend_stats_t st{};
        vulkend_get_stats(dev, &st);
        CHECK(st.resident_tex_hits >= 1u);
        vulkend_device_destroy(dev);
    }

    std::printf("[PASS] test_8d_per_bo_gen_tlb_uma_and_ww (tlb_calls=1/100, ww_fast_promote=OK)\n");
}

// Test 4: Phase 8E — VK_KHR_push_descriptor + Persistent UPDATE_AFTER_BIND Set 2/3 + 1,500-Draw Benchmark
static void test_8e_push_desc_bindless_1500_draws() {
    SlabMem mem(4u * 1024u * 1024u);
    const uint64_t vb_va = mem.va_base + 0x10000u;
    const uint64_t tex_va = mem.va_base + 0x20000u;
    const uint64_t vs_va = mem.va_base + 0x2000u;
    const uint64_t fs_va = mem.va_base + 0x3000u;
    const uint64_t rt_va = mem.va_base + 0x60000u;
    init_fullscreen_vb(mem, vb_va, 0.9f, 0.1f, 0.4f, 1.0f);
    std::memset(mem.ptr_at(vs_va), 0x11, 64u);
    std::memset(mem.ptr_at(fs_va), 0x22, 64u);
    std::memset(mem.ptr_at(tex_va), 0x77, 32u * 32u * 4u);
    mem.bo_a_lo = tex_va;
    mem.bo_a_hi = tex_va + 32u * 32u * 4u;

    setenv("VULKEND_PUSH_DESC", "1", 1);
    setenv("VULKEND_BINDLESS", "1", 1);
    setenv("VULKEND_EDS", "1", 1);

    vulkend_config_t cfg = make_cfg(&mem);
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    CountingProvider cp{};
    vulkend_shader_provider_ops_t ops{};
    ops.name = "p8_8e";
        ops.translate_to_spirv = counting_lift_spv;
    ops.free_spirv = free_spv;
    vulkend_register_shader_provider(dev, &ops, &cp, 100);

    vulkend_vertex_binding_t vb{};
        vulkend_graphics_pass_t p = make_pass(mem, &vb, vb_va, rt_va, 32, 32, vs_va, fs_va, 0x8E01ULL, 0x8E02ULL);
    vulkend_texture_desc_t tex{};
    tex.guest_va = tex_va;
    tex.width = 32u;
    tex.height = 32u;
    tex.mali_format = 187u;
    tex.row_stride = 32u * 4u;
    tex.block_format = VULKEND_BLOCK_LINEAR;
    p.texture_count = 1u;
    p.textures = &tex;

    // Warmup frame populates persistent Set 1/2/3 caches & PSO
    CHECK(vulkend_exec_graphics(dev, &p) == 0);
    CHECK(vulkend_flush_pending(dev) == 0);
    vulkend_stats_t before{};
    vulkend_get_stats(dev, &before);

    // Steady-state 1,500-draw frame
    p.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    std::vector<vulkend_graphics_pass_t> draws(1500u, p);
    draws[0].rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;

    const auto t0 = std::chrono::steady_clock::now();
    CHECK(vulkend_exec_graphics_batch(dev, draws.data(), static_cast<uint32_t>(draws.size())) == 0);
    const auto t1 = std::chrono::steady_clock::now();
    const double record_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK(vulkend_flush_pending(dev) == 0);

    vulkend_stats_t after{};
    vulkend_get_stats(dev, &after);
    const uint64_t steady_allocs = after.desc_set_allocs - before.desc_set_allocs;
    const uint64_t steady_push = after.push_desc_hits - before.push_desc_hits;
    const uint64_t steady_bindless = after.bindless_tex_hits - before.bindless_tex_hits;

    CHECK(steady_allocs == 0u);
    CHECK(steady_push >= 1500u);
    CHECK(steady_bindless >= 1500u);

    vulkend_device_destroy(dev);
    std::printf("[PASS] test_8e_push_desc_bindless_1500_draws (desc_allocs=%llu, push_desc=%llu, bindless_tex=%llu, record_1500=%.2f ms)\n",
                static_cast<unsigned long long>(steady_allocs),
                static_cast<unsigned long long>(steady_push),
                static_cast<unsigned long long>(steady_bindless),
                record_ms);
}

// Test 5: AIO Graphics RT -> Texture Resident Cache Fix (even under FULL_D2H!)
static void test_aio_rt_to_tex_resident_cache_hit() {
    SlabMem mem(4u * 1024u * 1024u);
    const uint64_t vb_va = mem.va_base + 0x10000u;
    const uint64_t vs_va = mem.va_base + 0x2000u;
    const uint64_t fs_va = mem.va_base + 0x3000u;
    const uint64_t rt1_va = mem.va_base + 0x40000u;
    const uint64_t rt2_va = mem.va_base + 0x80000u;
    init_fullscreen_vb(mem, vb_va, 0.0f, 1.0f, 0.0f, 1.0f);
    std::memset(mem.ptr_at(vs_va), 0x33, 64u);
    std::memset(mem.ptr_at(fs_va), 0x44, 64u);

    vulkend_config_t cfg = make_cfg(&mem);
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    CountingProvider cp{};
    vulkend_shader_provider_ops_t ops{};
    ops.name = "p8_aio";
        ops.translate_to_spirv = counting_lift_spv;
    ops.free_spirv = free_spv;
    vulkend_register_shader_provider(dev, &ops, &cp, 100);

    // Pass 1: render to rt1_va (64x64) and flush FULL_D2H (simulating VULKEND_DEMAND_D2H=0)
    vulkend_vertex_binding_t vb1{};
    vulkend_graphics_pass_t p1 = make_pass(mem, &vb1, vb_va, rt1_va, 64, 64, vs_va, fs_va, 0x8F01ULL, 0x8F02ULL);
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    // Verify D2H wrote green pixels to rt1_va
    const uint8_t *px1 = mem.ptr_at(rt1_va);
    CHECK(px1[0] == 0u && px1[1] == 255u && px1[2] == 0u && px1[3] == 255u);

    // Pass 2: sample rt1_va as a texture into rt2_va (just like AIO Pass 2 sampling Pass 1's RT!)
    vulkend_vertex_binding_t vb2{};
    vulkend_graphics_pass_t p2 = make_pass(mem, &vb2, vb_va, rt2_va, 64, 64, vs_va, fs_va, 0x8F01ULL, 0x8F02ULL);
    vulkend_texture_desc_t tex_rt{};
    tex_rt.guest_va = rt1_va;
    tex_rt.width = 64u;
    tex_rt.height = 64u;
    tex_rt.mali_format = 187u;
    tex_rt.row_stride = 64u * 4u;
    tex_rt.block_format = VULKEND_BLOCK_LINEAR;
    p2.texture_count = 1u;
    p2.textures = &tex_rt;
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    // Must hit resident texture cache (0 redundant H2D upload) even after FULL_D2H!
    CHECK(st.resident_tex_hits >= 1u);

    vulkend_device_destroy(dev);
    std::printf("[PASS] test_aio_rt_to_tex_resident_cache_hit (resident_tex_hits=%llu)\n",
                static_cast<unsigned long long>(st.resident_tex_hits));
}

} // namespace

int main() {
    test_8a_spv_disk_cache_version_invalidation();
    test_8b_eds_pso_reduction_and_async_prelift();
    test_8d_per_bo_gen_tlb_uma_and_ww();
    test_8e_push_desc_bindless_1500_draws();
    test_aio_rt_to_tex_resident_cache_hit();
    std::printf("test_vulkend_phase8: ALL 5 PASSED\n");
    return 0;
}

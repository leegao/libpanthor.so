// Standalone, pure-vulkend (Gate-7 clean) frame profiling microbenchmark.
// Measures:
//   - Bench 1: Guest memory walk (cold TLB vs lookup_range) & 4-lane fnv1a_bytes_64 hashing
//   - Bench 2: 1280x720 Color-only / Color+D32 STORE / 2D_ARRAY / 70-draw FrameSlot ring
//   - Emits human-readable table + optional JSON report (--json <path>)

#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend_runtime_internal.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct FlatGuest {
    struct Region {
        uint64_t va;
        uint8_t *host;
        size_t size;
        uint32_t perms;
    };
    std::vector<Region> regions;
    bool enable_lookup_range = false;
    uint64_t gen = 1u;

    void add(uint64_t va, void *host, size_t size,
             uint32_t perms = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC) {
        regions.push_back({va, static_cast<uint8_t *>(host), size, perms});
    }

    static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<FlatGuest *>(ctx);
        const uint64_t va = vpn << 12;
        for (const auto &r : self->regions) {
            if (va >= r.va && va < r.va + r.size) {
                out->valid = true;
                out->host_ptr = r.host + (va - r.va);
                out->phys_addr = va;
                out->perm_flags = r.perms;
                out->fault_level = 0;
                return true;
            }
        }
        out->valid = false;
        out->fault_level = 3;
        return false;
    }

    static bool lookup_range(void *ctx, uint32_t /*as_nr*/, uint64_t va, size_t len,
                             void **out_host, uint32_t *out_perms) {
        auto *self = static_cast<FlatGuest *>(ctx);
        if (!self->enable_lookup_range) return false;
        for (const auto &r : self->regions) {
            if (va >= r.va && va + len <= r.va + r.size) {
                *out_host = r.host + (va - r.va);
                *out_perms = r.perms;
                return true;
            }
        }
        return false;
    }

    static bool lookup_bo_gen(void *ctx, uint32_t /*as_nr*/, uint64_t /*va*/, size_t /*size*/,
                              uint64_t *out_gen, bool *out_no_mmap) {
        auto *self = static_cast<FlatGuest *>(ctx);
        if (out_gen) *out_gen = self->gen;
        if (out_no_mmap) *out_no_mmap = false;
        return true;
    }
};

// Validated SPIR-V 1.6 vertex shader: loc0 vec2 pos, loc1 vec4 color -> out loc0 vec4 color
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

// Validated SPIR-V 1.6 fragment shader: RT0 = in_col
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

static int provider_translate(void * /*ctx*/, const vulkend_shader_request_t *req,
                              vulkend_spirv_output_t *out) {
    const uint32_t *src = (req->stage == VULKEND_STAGE_VERTEX) ? kVertSpv : kFragSpv;
    const size_t words = (req->stage == VULKEND_STAGE_VERTEX)
                             ? (sizeof(kVertSpv) / 4u)
                             : (sizeof(kFragSpv) / 4u);
    auto *buf = static_cast<uint32_t *>(std::malloc(words * 4u));
    if (!buf) return -1;
    std::memcpy(buf, src, words * 4u);
    out->words = buf;
    out->word_count = words;
    return 0;
}

static void provider_free(void * /*ctx*/, vulkend_spirv_output_t *out) {
    std::free(const_cast<uint32_t *>(out->words));
    out->words = nullptr;
    out->word_count = 0;
}

static vulkend_graphics_pass_t make_quad_pass(uint64_t fbd_va, uint64_t rt_va, uint64_t vb_va,
                                              uint32_t w, uint32_t h,
                                              VkAttachmentLoadOp load_op,
                                              VkAttachmentStoreOp store_op) {
    static const uint8_t kDummyVs[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    static const uint8_t kDummyFs[8] = {9, 10, 11, 12, 13, 14, 15, 16};
    static vulkend_vertex_binding_t vb{};
    vb.binding = 0u;
    vb.stride = 24u;
    vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb.guest_va = vb_va;
    vb.size_bytes = 6u * 24u;
    static const vulkend_vertex_attr_t kAttrs[2] = {
        {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u},
        {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u},
    };
    vulkend_graphics_pass_t p{};
    p.as_nr = 0u;
    p.fbd_va = fbd_va;
    p.width = w;
    p.height = h;
    p.sample_count = 1u;
    p.viewport = {0.f, 0.f, static_cast<float>(w), static_cast<float>(h), 0.f, 1.f};
    p.scissor = {{0, 0}, {w, h}};
    p.vs_code = kDummyVs;
    p.vs_code_bytes = sizeof(kDummyVs);
    p.vs_code_hash = 0x1111111122222222ULL;
    p.fs_code = kDummyFs;
    p.fs_code_bytes = sizeof(kDummyFs);
    p.fs_code_hash = 0x3333333344444444ULL;
    p.rt_count = 1u;
    p.rts[0].guest_va = rt_va;
    p.rts[0].mali_format = 187u; // R8G8B8A8_UNORM
    p.rts[0].row_stride = w * 4u;
    p.rts[0].load_op = load_op;
    p.rts[0].store_op = store_op;
    p.rts[0].clear_color[3] = 1.0f;
    p.rts[0].write_mask = 0xFu;
    p.vertex_count = 6u;
    p.instance_count = 1u;
    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    p.cull_mode = VK_CULL_MODE_NONE;
    p.vertex_binding_count = 1u;
    p.vertex_bindings = &vb;
    p.vertex_attr_count = 2u;
    p.vertex_attrs = kAttrs;
    return p;
}

int main(int argc, char **argv) {
    int frames = 5;
    int draws = 16;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) frames = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--draws") == 0 && i + 1 < argc) draws = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    }

    // --- Bench 1: Memory walk & 4-lane FNV-1a ---
    constexpr size_t kMemBytes = 16u * 1024u * 1024u;
    constexpr size_t kHashBytes = 8u * 1024u * 1024u + 300u * 1024u;
    std::vector<uint8_t> mem_src(kMemBytes, 0x3Cu);
    std::vector<uint8_t> mem_dst(kMemBytes, 0u);
    FlatGuest mem_guest;
    mem_guest.add(0x10000000ULL, mem_src.data(), kMemBytes);

    vulkend_mem_ops_t mops{};
    mops.lookup_page = FlatGuest::lookup_page;
    mops.lookup_range = FlatGuest::lookup_range;
    mops.lookup_bo_gen = FlatGuest::lookup_bo_gen;
    struct vulkend_mem *vmem = vulkend_mem_create(&mops, &mem_guest);

    mem_guest.enable_lookup_range = false;
    vulkend_mem_invalidate_tlb(vmem);
    auto t0 = Clock::now();
    for (int i = 0; i < 4; ++i) {
        vulkend_mem_invalidate_tlb(vmem);
        (void)vulkend_mem_read(vmem, 0u, 0x10000000ULL, mem_dst.data(), kMemBytes, VULKEND_ACCESS_READ);
    }
    const double mem_cold_ms = ms_since(t0, Clock::now()) / 4.0;

    mem_guest.enable_lookup_range = true;
    t0 = Clock::now();
    for (int i = 0; i < 4; ++i) {
        (void)vulkend_mem_read(vmem, 0u, 0x10000000ULL, mem_dst.data(), kMemBytes, VULKEND_ACCESS_READ);
    }
    const double mem_range_ms = ms_since(t0, Clock::now()) / 4.0;
    vulkend_mem_destroy(vmem);

    t0 = Clock::now();
    uint64_t h = 0;
    for (int i = 0; i < 8; ++i) {
        h ^= vulkend::rt::fnv1a_bytes_64(mem_src.data(), kHashBytes);
    }
    const double hash_ms = ms_since(t0, Clock::now()) / 8.0;

    // --- Bench 2: Graphics frame benchmarks (1280x720) ---
    constexpr uint32_t kW = 1280u, kH = 720u;
    constexpr uint64_t kRtVa = 0x20000000ULL;
    constexpr uint64_t kDsVa = 0x21000000ULL;
    constexpr uint64_t kTexVa = 0x22000000ULL;
    constexpr uint64_t kVbVa = 0x24000000ULL;
    std::vector<uint8_t> rt_buf(kW * kH * 4u, 0u);
    std::vector<uint8_t> ds_buf(kW * kH * 4u, 0u);
    std::vector<uint8_t> tex_buf(1024u * 1024u * 4u * 2u, 0x5Au);
    struct Vtx { float x, y, r, g, b, a; };
    const Vtx quad[6] = {
        {-1.f, -1.f, 0.2f, 0.6f, 0.9f, 1.f}, {1.f, -1.f, 0.2f, 0.6f, 0.9f, 1.f}, {1.f, 1.f, 0.2f, 0.6f, 0.9f, 1.f},
        {-1.f, -1.f, 0.2f, 0.6f, 0.9f, 1.f}, {1.f,  1.f, 0.2f, 0.6f, 0.9f, 1.f}, {-1.f, 1.f, 0.2f, 0.6f, 0.9f, 1.f},
    };
    std::vector<uint8_t> vb_buf(4096u, 0u);
    std::memcpy(vb_buf.data(), quad, sizeof(quad));

    FlatGuest gfx_guest;
    gfx_guest.enable_lookup_range = true;
    gfx_guest.add(kRtVa, rt_buf.data(), rt_buf.size());
    gfx_guest.add(kDsVa, ds_buf.data(), ds_buf.size());
    gfx_guest.add(kTexVa, tex_buf.data(), tex_buf.size());
    gfx_guest.add(kVbVa, vb_buf.data(), vb_buf.size());

    auto make_dev = [&](bool async_batch) -> vulkend_device * {
        vulkend_config_t cfg{};
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.gpu_arch = 11u;
        cfg.enable_async_batching = async_batch;
        cfg.force_sync_per_kick = !async_batch;
        cfg.mem_ops = mops;
        cfg.mem_ctx = &gfx_guest;
        vulkend_device *dev = vulkend_device_create(&cfg);
        vulkend_shader_provider_ops_t pops{};
        pops.name = "bench_vulkend_frame";
        pops.translate_to_spirv = &provider_translate;
        pops.free_spirv = &provider_free;
        vulkend_register_shader_provider(dev, &pops, nullptr, 100);
        return dev;
    };

    vulkend_texture_desc_t td2d{};
    td2d.slot = 0u;
    td2d.guest_va = kTexVa;
    td2d.mali_format = 187u;
    td2d.width = 512u;
    td2d.height = 512u;
    td2d.depth = 1u;
    td2d.mip_levels = 1u;
    td2d.array_layers = 1u;
    td2d.view_type = VK_IMAGE_VIEW_TYPE_2D;
    td2d.row_stride = 512u * 4u;

    vulkend_sampler_desc_t sd{};
    sd.slot = 0u;
    sd.mag_filter = VK_FILTER_LINEAR;
    sd.min_filter = VK_FILTER_LINEAR;
    sd.mip_mode = VK_SAMPLER_MIPMAP_MODE_LINEAR;

    auto run_gfx_scene = [&](bool async_batch, bool with_depth, bool is_2d_array, int n_draws) -> double {
        vulkend_device *dev = make_dev(async_batch);
        vulkend_texture_desc_t td = td2d;
        if (is_2d_array) {
            td.width = 1024u;
            td.height = 1024u;
            td.array_layers = 2u;
            td.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            td.row_stride = 1024u * 4u;
            td.slice_stride = 1024u * 1024u * 4u;
        }
        // Warmup 1 frame
        for (int d = 0; d < n_draws; ++d) {
            vulkend_graphics_pass_t p = make_quad_pass(
                1u, kRtVa, kVbVa, kW, kH,
                (d == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
                VK_ATTACHMENT_STORE_OP_STORE);
            p.textures = &td;
            p.texture_count = 1u;
            p.samplers = &sd;
            p.sampler_count = 1u;
            if (with_depth) {
                p.ds.enabled = true;
                p.ds.guest_va = kDsVa;
                p.ds.mali_format = 76u;
                p.ds.row_stride = kW * 4u;
                p.ds.depth_load_op = (d == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                p.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_STORE;
                p.ds.clear_depth = 1.0f;
                p.ds.depth_test_enable = true;
                p.ds.depth_write_enable = true;
                p.ds.depth_compare_op = VK_COMPARE_OP_LESS_OR_EQUAL;
            }
            (void)vulkend_exec_graphics(dev, &p);
        }
        (void)vulkend_flush_pending(dev);

        const auto ts = Clock::now();
        for (int f = 0; f < frames; ++f) {
            for (int d = 0; d < n_draws; ++d) {
                vulkend_graphics_pass_t p = make_quad_pass(
                    1u, kRtVa, kVbVa, kW, kH,
                    (d == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
                    VK_ATTACHMENT_STORE_OP_STORE);
                p.textures = &td;
                p.texture_count = 1u;
                p.samplers = &sd;
                p.sampler_count = 1u;
                if (with_depth) {
                    p.ds.enabled = true;
                    p.ds.guest_va = kDsVa;
                    p.ds.mali_format = 76u;
                    p.ds.row_stride = kW * 4u;
                    p.ds.depth_load_op = (d == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                    p.ds.depth_store_op = VK_ATTACHMENT_STORE_OP_STORE;
                    p.ds.clear_depth = 1.0f;
                    p.ds.depth_test_enable = true;
                    p.ds.depth_write_enable = true;
                    p.ds.depth_compare_op = VK_COMPARE_OP_LESS_OR_EQUAL;
                }
                (void)vulkend_exec_graphics(dev, &p);
            }
            (void)vulkend_flush_pending(dev);
        }
        const double avg_ms = ms_since(ts, Clock::now()) / static_cast<double>(frames);
        vulkend_device_destroy(dev);
        return avg_ms;
    };

    const double color_async_ms = run_gfx_scene(true, false, false, draws);
    const double color_d32_async_ms = run_gfx_scene(true, true, false, draws);
    const double array_async_ms = run_gfx_scene(true, false, true, 4);

    // 70-draw FrameSlot ring stress
    vulkend_device *rdev = make_dev(true);
    const auto rt0 = Clock::now();
    for (int d = 0; d < 70; ++d) {
        vulkend_graphics_pass_t p = make_quad_pass(
            2u, kRtVa, kVbVa, kW, kH,
            (d == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
            VK_ATTACHMENT_STORE_OP_STORE);
        (void)vulkend_exec_graphics(rdev, &p);
    }
    (void)vulkend_flush_pending(rdev);
    const double ring70_ms = ms_since(rt0, Clock::now());
    vulkend_stats_t rst{};
    vulkend_get_stats(rdev, &rst);
    const double ring70_per_batch = ring70_ms / std::max<double>(1.0, static_cast<double>(rst.cmd_batches_submitted));
    vulkend_device_destroy(rdev);

    std::printf("=== bench_vulkend_frame (frames=%d, draws=%d) ===\n", frames, draws);
    std::printf("  16 MiB mem_read (cold TLB)      : %.3f ms/op\n", mem_cold_ms);
    std::printf("  16 MiB mem_read (lookup_range)  : %.3f ms/op\n", mem_range_ms);
    std::printf("  8.3 MB fnv1a_bytes_64 (4-lane)  : %.3f ms/op (hash=0x%llx)\n",
                hash_ms, static_cast<unsigned long long>(h));
    std::printf("  1280x720 color async            : %.2f ms/frame (%.1f FPS)\n", color_async_ms, 1000.0 / color_async_ms);
    std::printf("  1280x720 color+D32 STORE async  : %.2f ms/frame (%.1f FPS)\n", color_d32_async_ms, 1000.0 / color_d32_async_ms);
    std::printf("  1280x720 2D_ARRAY async (4 drw) : %.2f ms/frame (%.1f FPS)\n", array_async_ms, 1000.0 / array_async_ms);
    std::printf("  70-draw FrameSlot ring          : %.2f ms total (%llu batches, %.2f ms/batch)\n",
                ring70_ms, static_cast<unsigned long long>(rst.cmd_batches_submitted), ring70_per_batch);

    if (!json_path.empty()) {
        std::ofstream ofs(json_path);
        ofs << "{\n"
            << "  \"frames\": " << frames << ",\n"
            << "  \"draws\": " << draws << ",\n"
            << "  \"benchmarks\": {\n"
            << "    \"mem_read_16m_cold_ms\": " << mem_cold_ms << ",\n"
            << "    \"mem_read_16m_range_ms\": " << mem_range_ms << ",\n"
            << "    \"fnv1a_8_3mb_ms\": " << hash_ms << ",\n"
            << "    \"gfx_color_async_ms\": " << color_async_ms << ",\n"
            << "    \"gfx_color_d32_async_ms\": " << color_d32_async_ms << ",\n"
            << "    \"gfx_2d_array_async_ms\": " << array_async_ms << ",\n"
            << "    \"gfx_ring70_total_ms\": " << ring70_ms << ",\n"
            << "    \"gfx_ring70_ms_per_batch\": " << ring70_per_batch << "\n"
            << "  }\n"
            << "}\n";
    }
    return 0;
}

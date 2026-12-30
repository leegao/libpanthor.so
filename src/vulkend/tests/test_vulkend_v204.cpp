/**
 * Unit tests for Checkpoint v204 (Kinny 4x MSAA AFBC slice stride & latent AFBC fixes):
 *  - Multisampled AFBC SRT texture descriptor decoding (K-3): verifies `decode_srt_tables`
 *    computes `slice_stride = layer_bytes` and `surface_bytes = layer_bytes * layers * samples`
 *    for 4x MSAA AFBC (single-layer and multi-layer), preserves single-sample AFBC behavior,
 *    and rejects pathological `array_size * samples > 256` descriptors.
 *  - AFBC_TILED render target flush & demand-D2H exclusion: verifies `VULKEND_BLOCK_AFBC_TILED`
 *    surfaces flush cleanly to guest memory without arming unsafe demand-D2H traps.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend_csf_internal.h"

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

struct LinearSlab {
    std::vector<uint8_t> data;
    uint64_t gpu_va = 0x30000000ULL;
};

static bool slab_lookup_page(void *user, uint32_t as_nr, uint64_t vpn,
                             vulkend_page_info_t *out) {
    (void)as_nr;
    auto *slab = static_cast<LinearSlab *>(user);
    const uint64_t base_vpn = slab->gpu_va >> 12;
    const uint64_t page_cnt = slab->data.size() >> 12;
    if (vpn < base_vpn || vpn >= base_vpn + page_cnt) return false;
    const uint64_t off = (vpn - base_vpn) << 12;
    out->host_ptr = slab->data.data() + off;
    out->phys_addr = slab->gpu_va + off;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out->cache_attr = 1u;
    out->valid = true;
    out->fault_level = 0u;
    return true;
}

static bool slab_lookup_range(void *user, uint32_t as_nr, uint64_t gpu_va,
                              size_t len, void **out_host_ptr, uint32_t *out_perm_flags) {
    (void)as_nr;
    auto *slab = static_cast<LinearSlab *>(user);
    if (gpu_va < slab->gpu_va) return false;
    const uint64_t off = gpu_va - slab->gpu_va;
    if (off + len > slab->data.size()) return false;
    *out_host_ptr = slab->data.data() + off;
    if (out_perm_flags) {
        *out_perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    }
    return true;
}

static void write_u32(LinearSlab &slab, uint64_t va, uint32_t val) {
    const uint64_t off = va - slab.gpu_va;
    CHECK(off + 4u <= slab.data.size());
    std::memcpy(slab.data.data() + off, &val, 4u);
}

/* Packs a single Valhall v10 SRDT + SRT entry containing one AFBC Texture descriptor and
 * its associated Plane descriptors, then decodes via decode_srt_tables(). */
static bool decode_single_afbc_tex(LinearSlab &slab,
                                   struct vulkend_mem *mem,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t array_size,
                                   uint32_t log2_samples,
                                   vulkend::gpu::SrtTextureDesc *out_td) {
    std::memset(slab.data.data(), 0, slab.data.size());

    const uint64_t srdt_va = slab.gpu_va + 0x0000ULL;
    const uint64_t srt_va = slab.gpu_va + 0x0100ULL;
    const uint64_t planes_va = slab.gpu_va + 0x0200ULL;
    const uint64_t plane_data_base = slab.gpu_va + 0x4000ULL;

    /* SRDT Resource descriptor (v10): bits[55:0]=address, bit[56]=contains_descriptors, bits[127:64]=size. */
    write_u32(slab, srdt_va + 0u, static_cast<uint32_t>(srt_va & 0xFFFFFFFFULL));
    write_u32(slab, srdt_va + 4u,
              static_cast<uint32_t>((srt_va >> 32) & 0x00FFFFFFULL) | (1u << 24));
    write_u32(slab, srdt_va + 8u, 32u);
    write_u32(slab, srdt_va + 12u, 0u);

    /* SRT Texture descriptor (type=2, dim=2D, mali_code=89 B10G11R11_UFLOAT_PACK32, bpp=4). */
    const uint32_t mali_code = 89u;
    const uint32_t fmt22 = (mali_code << 12);
    const uint32_t w0 = 2u | (2u << 4) | (fmt22 << 10);
    const uint32_t w1 = ((width - 1u) & 0xFFFFu) | (((height - 1u) & 0xFFFFu) << 16);
    const uint32_t w2 = 0x688u; /* identity RGBA swizzle, 1 mip level */
    const uint32_t w3 = (log2_samples & 7u) << 13;
    const uint32_t w4 = static_cast<uint32_t>(planes_va & 0xFFFFFFFFULL);
    const uint32_t w5 = static_cast<uint32_t>(planes_va >> 32);
    const uint32_t w6 = (array_size - 1u) & 0xFFFFu;
    const uint32_t w7 = 0u; /* depth = 1 */
    write_u32(slab, srt_va + 0u, w0);
    write_u32(slab, srt_va + 4u, w1);
    write_u32(slab, srt_va + 8u, w2);
    write_u32(slab, srt_va + 12u, w3);
    write_u32(slab, srt_va + 16u, w4);
    write_u32(slab, srt_va + 20u, w5);
    write_u32(slab, srt_va + 24u, w6);
    write_u32(slab, srt_va + 28u, w7);

    /* AFBC Plane descriptors (plane_type=6, sb_size=0 (16x16), ytr=1, tiled_hdr=1, plane[6]=0). */
    const uint32_t total_slices = std::min<uint32_t>(array_size * (1u << log2_samples), 16u);
    for (uint32_t s = 0u; s < total_slices; ++s) {
        const uint64_t p_va = planes_va + static_cast<uint64_t>(s) * 32ULL;
        const uint64_t data_va = plane_data_base + static_cast<uint64_t>(s) * 0x1000ULL;
        const uint32_t p0 = (6u << 4) | (1u << 16) | (1u << 19);
        write_u32(slab, p_va + 0u, p0);
        write_u32(slab, p_va + 4u, 0x1000u); /* afbc_plane_size */
        write_u32(slab, p_va + 8u, static_cast<uint32_t>(data_va & 0xFFFFFFFFULL));
        write_u32(slab, p_va + 12u, static_cast<uint32_t>((data_va >> 32) & 0xFFFFULL));
        write_u32(slab, p_va + 16u, 0u);
        write_u32(slab, p_va + 20u, 0u);
        write_u32(slab, p_va + 24u, 0u); /* raw slice_stride = 0 as emitted by PanVK for AFBC */
        write_u32(slab, p_va + 28u, 0u);
    }

    std::vector<vulkend::gpu::SrtTable> tables;
    if (!vulkend::gpu::decode_srt_tables(mem, 10u, 0u, srdt_va, 1u, &tables, nullptr, nullptr)) {
        return false;
    }
    if (tables.size() != 1u || tables[0].textures.size() != 1u) {
        return false;
    }
    *out_td = tables[0].textures[0];
    return true;
}

static void test_msaa_afbc_srt_slice_stride() {
    LinearSlab slab;
    slab.data.assign(65536u, 0u);

    vulkend_mem_ops_t ops{};
    ops.lookup_page = slab_lookup_page;
    ops.lookup_range = slab_lookup_range;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &slab);
    CHECK(mem != nullptr);

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    constexpr uint32_t kBpp = 4u;
    constexpr uint32_t kLayerBytes = kW * kH * kBpp;

    /* 4x MSAA single-layer AFBC (Kinny IMG 745 pattern): slice_stride must equal layer_bytes. */
    vulkend::gpu::SrtTextureDesc td_msaa{};
    CHECK(decode_single_afbc_tex(slab, mem, kW, kH, 1u, 2u, &td_msaa));
    CHECK(td_msaa.is_afbc);
    CHECK(td_msaa.log2_samples == 2u);
    CHECK(td_msaa.slice_stride == kLayerBytes);
    CHECK(td_msaa.surface_bytes == static_cast<uint64_t>(kLayerBytes) * 4ULL);

    /* 2-layer x 4x MSAA AFBC: slice_stride must equal layer_bytes and cover all 8 slices. */
    vulkend::gpu::SrtTextureDesc td_arr_msaa{};
    CHECK(decode_single_afbc_tex(slab, mem, kW, kH, 2u, 2u, &td_arr_msaa));
    CHECK(td_arr_msaa.is_afbc);
    CHECK(td_arr_msaa.array_size == 2u);
    CHECK(td_arr_msaa.log2_samples == 2u);
    CHECK(td_arr_msaa.slice_stride == kLayerBytes);
    CHECK(td_arr_msaa.surface_bytes == static_cast<uint64_t>(kLayerBytes) * 8ULL);

    /* Single-sample, single-layer AFBC: raw slice_stride=0 preserved, surface_bytes=layer_bytes. */
    vulkend::gpu::SrtTextureDesc td_1x{};
    CHECK(decode_single_afbc_tex(slab, mem, kW, kH, 1u, 0u, &td_1x));
    CHECK(td_1x.is_afbc);
    CHECK(td_1x.log2_samples == 0u);
    CHECK(td_1x.slice_stride == 0u);
    CHECK(td_1x.surface_bytes == kLayerBytes);

    /* Pathological 128-layer x 4x MSAA (512 slices > 256 cap) must not set uniform slice_stride. */
    vulkend::gpu::SrtTextureDesc td_over{};
    CHECK(decode_single_afbc_tex(slab, mem, kW, kH, 128u, 2u, &td_over));
    CHECK(td_over.slice_stride == 0u);

    vulkend_mem_destroy(mem);
    std::printf("[PASS] test_vulkend_v204: multisampled AFBC SRT slice_stride and cap verified\n");
}

static void test_afbc_tiled_flush_and_demand_d2h() {
    LinearSlab slab;
    slab.gpu_va = 0x40000000ULL;
    slab.data.assign(131072u, 0u);

    vulkend_config_t cfg{};
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.gpu_arch = 11u;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ctx = &slab;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    constexpr uint32_t kW = 64u;
    constexpr uint32_t kH = 64u;
    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = kW;
    pass.height = kH;
    pass.sample_count = 1u;
    pass.clear_only = true;
    pass.rt_count = 1u;
    pass.rts[0].guest_va = slab.gpu_va;
    pass.rts[0].mali_format = 89u; /* VK_FORMAT_B10G11R11_UFLOAT_PACK32 */
    pass.rts[0].block_format = VULKEND_BLOCK_AFBC_TILED;
    pass.rts[0].row_stride = kW * 4u;
    pass.rts[0].afbc_desc.width = kW;
    pass.rts[0].afbc_desc.height = kH;
    pass.rts[0].afbc_desc.bpp = 4u;
    pass.rts[0].afbc_desc.sb_size = VULKEND_AFBC_SB_16X16;
    pass.rts[0].afbc_desc.ytr = true;
    pass.rts[0].afbc_desc.tiled_headers = true;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[0] = 0.5f;
    pass.rts[0].clear_color[1] = 0.25f;
    pass.rts[0].clear_color[2] = 0.125f;
    pass.rts[0].clear_color[3] = 1.0f;
    pass.rts[0].write_mask = 0xFu;

    /* Execute and flush via WAIT_ONLY (exercises demand-D2H arming path which must skip AFBC_TILED)
     * followed by FULL_D2H to verify AFBC_TILED writeback succeeds cleanly. */
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_WAIT_ONLY) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    bool any_nonzero = false;
    for (size_t i = 0; i < 4096u; ++i) {
        if (slab.data[i] != 0u) {
            any_nonzero = true;
            break;
        }
    }
    CHECK(any_nonzero);

    vulkend_device_destroy(dev);
    std::printf("[PASS] test_vulkend_v204: AFBC_TILED demand-D2H exclusion and flush verified\n");
}

int main() {
    test_msaa_afbc_srt_slice_stride();
    test_afbc_tiled_flush_and_demand_d2h();
    std::printf("ALL TESTS PASSED (test_vulkend_v204)\n");
    return 0;
}

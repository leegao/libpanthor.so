/**
 * Unit tests for Checkpoint v237 (Steady-State Runtime Performance — Sprint 0 & Sprint 1):
 *   1. Mutable-format resident image creation (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) and
 *      format-keyed VkImageView caching in get_or_create_resident_tex_view_locked().
 *   2. find_dirty_resident_compat_locked(): positive match for SRGB<->UNORM (same 32-bit
 *      class), negative safety checks for clean surfaces, incompatible bit-width classes
 *      (R16G16B16A16_SFLOAT vs R8G8B8A8_UNORM), and non-mutable surfaces.
 *   3. End-to-end graphics pass execution verifying:
 *      (a) SRGB RT -> UNORM texture G2G hit (fmt_alias_g2g_hits >= 1, pre_tex_flushes == 0)
 *      (b) Multi-mip surfaces_va G2G assembly from 2 dirty 1-mip resident RTs
 *          (mip_g2g_copy_hits >= 2, pre_tex_flushes == 0)
 */

#include "vulkend/vulkend.h"
#include "vulkend_runtime_internal.h"
#include "vulkend/vulkend_faults.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct FlatMemCtx {
    std::vector<uint8_t> ram;
    uint64_t base_va = 0x10000000ULL;
};

bool mock_translate(void *ctx, uint32_t as_nr, uint64_t vpn,
                    vulkend_page_info_t *out_page) {
    (void)as_nr;
    auto *m = static_cast<FlatMemCtx *>(ctx);
    const uint64_t guest_va = vpn << 12;
    if (!m || guest_va < m->base_va) return false;
    const uint64_t off = (guest_va - m->base_va) & ~0xFFFULL;
    if (off + 4096ULL > m->ram.size()) return false;
    out_page->host_ptr = m->ram.data() + off;
    out_page->phys_addr = m->base_va + off;
    out_page->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out_page->valid = true;
    return true;
}

static const uint32_t kVertSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x0000001Du, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x0009000Fu, 0x00000000u,
    0x00000001u, 0x6E69616Du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00050048u, 0x00000006u, 0x00000000u, 0x0000000Bu, 0x00000000u,
    0x00030047u, 0x00000006u, 0x00000002u, 0x00040047u, 0x00000003u, 0x0000001Eu,
    0x00000000u, 0x00040047u, 0x00000004u, 0x0000001Eu, 0x00000001u, 0x00040047u,
    0x00000005u, 0x0000001Eu, 0x00000000u, 0x00020013u, 0x00000007u, 0x00030021u,
    0x00000008u, 0x00000007u, 0x00030016u, 0x00000009u, 0x00000020u, 0x00040015u,
    0x0000000Au, 0x00000020u, 0x00000001u, 0x00040017u, 0x0000000Bu, 0x00000009u,
    0x00000002u, 0x00040017u, 0x0000000Cu, 0x00000009u, 0x00000003u, 0x00040017u,
    0x0000000Du, 0x00000009u, 0x00000004u, 0x0003001Eu, 0x00000006u, 0x0000000Du,
    0x00040020u, 0x0000000Eu, 0x00000003u, 0x00000006u, 0x00040020u, 0x0000000Fu,
    0x00000003u, 0x0000000Du, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000Cu,
    0x00040020u, 0x00000011u, 0x00000001u, 0x0000000Bu, 0x00040020u, 0x00000012u,
    0x00000003u, 0x0000000Bu, 0x0004003Bu, 0x0000000Eu, 0x00000002u, 0x00000003u,
    0x0004003Bu, 0x00000010u, 0x00000003u, 0x00000001u, 0x0004003Bu, 0x00000011u,
    0x00000004u, 0x00000001u, 0x0004003Bu, 0x00000012u, 0x00000005u, 0x00000003u,
    0x0004002Bu, 0x0000000Au, 0x00000013u, 0x00000000u, 0x0004002Bu, 0x00000009u,
    0x00000014u, 0x3F800000u, 0x00050036u, 0x00000007u, 0x00000001u, 0x00000000u,
    0x00000008u, 0x000200F8u, 0x00000015u, 0x0004003Du, 0x0000000Cu, 0x00000016u,
    0x00000003u, 0x0004003Du, 0x0000000Bu, 0x00000017u, 0x00000004u, 0x00050051u,
    0x00000009u, 0x00000018u, 0x00000016u, 0x00000000u, 0x00050051u, 0x00000009u,
    0x00000019u, 0x00000016u, 0x00000001u, 0x00050051u, 0x00000009u, 0x0000001Au,
    0x00000016u, 0x00000002u, 0x00070050u, 0x0000000Du, 0x0000001Bu, 0x00000018u,
    0x00000019u, 0x0000001Au, 0x00000014u, 0x00050041u, 0x0000000Fu, 0x0000001Cu,
    0x00000002u, 0x00000013u, 0x0003003Eu, 0x0000001Cu, 0x0000001Bu, 0x0003003Eu,
    0x00000005u, 0x00000017u, 0x000100FDu, 0x00010038u,
};

// Validated SPIR-V 1.5 fragment shader:
//   Set 0 Binding 1: readonly StorageBuffer fs_fau { uint words[256]; }
//   Set 2 Binding 0: texture2D tex[16]
//   Set 2 Binding 1: sampler samp[16]
//   RT0 = texture(sampler2D(tex[0], samp[0]), uv)
//   RT1 = vec4(float(fs_fau.words[200] & 0xFFu) / 255.0, uv.x, uv.y, 1.0)
static const uint32_t kFragSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x00000035u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x000B000Fu, 0x00000004u,
    0x00000001u, 0x6E69616Du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00000006u, 0x00000007u, 0x00030010u, 0x00000001u, 0x00000007u,
    0x00040047u, 0x00000002u, 0x0000001Eu, 0x00000000u, 0x00040047u, 0x00000003u,
    0x0000001Eu, 0x00000000u, 0x00040047u, 0x00000004u, 0x0000001Eu, 0x00000001u,
    0x00040047u, 0x00000008u, 0x00000006u, 0x00000004u, 0x00050048u, 0x00000009u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00040048u, 0x00000009u, 0x00000000u,
    0x00000018u, 0x00030047u, 0x00000009u, 0x00000002u, 0x00040047u, 0x00000005u,
    0x00000022u, 0x00000000u, 0x00040047u, 0x00000005u, 0x00000021u, 0x00000001u,
    0x00040047u, 0x00000006u, 0x00000022u, 0x00000002u, 0x00040047u, 0x00000006u,
    0x00000021u, 0x00000000u, 0x00040047u, 0x00000007u, 0x00000022u, 0x00000002u,
    0x00040047u, 0x00000007u, 0x00000021u, 0x00000001u, 0x00020013u, 0x0000000Au,
    0x00030021u, 0x0000000Bu, 0x0000000Au, 0x00030016u, 0x0000000Cu, 0x00000020u,
    0x00040015u, 0x0000000Du, 0x00000020u, 0x00000000u, 0x00040015u, 0x0000000Eu,
    0x00000020u, 0x00000001u, 0x00040017u, 0x0000000Fu, 0x0000000Cu, 0x00000002u,
    0x00040017u, 0x00000010u, 0x0000000Cu, 0x00000004u, 0x0004002Bu, 0x0000000Du,
    0x00000011u, 0x00000010u, 0x0004002Bu, 0x0000000Du, 0x00000012u, 0x00000100u,
    0x0004001Cu, 0x00000008u, 0x0000000Du, 0x00000012u, 0x0003001Eu, 0x00000009u,
    0x00000008u, 0x00040020u, 0x00000013u, 0x0000000Cu, 0x00000009u, 0x00040020u,
    0x00000014u, 0x0000000Cu, 0x0000000Du, 0x00090019u, 0x00000015u, 0x0000000Cu,
    0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u,
    0x0004001Cu, 0x00000016u, 0x00000015u, 0x00000011u, 0x00040020u, 0x00000017u,
    0x00000000u, 0x00000016u, 0x00040020u, 0x00000018u, 0x00000000u, 0x00000015u,
    0x0002001Au, 0x00000019u, 0x0004001Cu, 0x0000001Au, 0x00000019u, 0x00000011u,
    0x00040020u, 0x0000001Bu, 0x00000000u, 0x0000001Au, 0x00040020u, 0x0000001Cu,
    0x00000000u, 0x00000019u, 0x0003001Bu, 0x0000001Du, 0x00000015u, 0x00040020u,
    0x0000001Eu, 0x00000001u, 0x0000000Fu, 0x00040020u, 0x0000001Fu, 0x00000003u,
    0x00000010u, 0x0004003Bu, 0x00000013u, 0x00000005u, 0x0000000Cu, 0x0004003Bu,
    0x00000017u, 0x00000006u, 0x00000000u, 0x0004003Bu, 0x0000001Bu, 0x00000007u,
    0x00000000u, 0x0004003Bu, 0x0000001Eu, 0x00000002u, 0x00000001u, 0x0004003Bu,
    0x0000001Fu, 0x00000003u, 0x00000003u, 0x0004003Bu, 0x0000001Fu, 0x00000004u,
    0x00000003u, 0x0004002Bu, 0x0000000Eu, 0x00000020u, 0x00000000u, 0x0004002Bu,
    0x0000000Eu, 0x00000021u, 0x000000C8u, 0x0004002Bu, 0x0000000Du, 0x00000022u,
    0x000000FFu, 0x0004002Bu, 0x0000000Cu, 0x00000023u, 0x437F0000u, 0x0004002Bu,
    0x0000000Cu, 0x00000024u, 0x3F800000u, 0x00050036u, 0x0000000Au, 0x00000001u,
    0x00000000u, 0x0000000Bu, 0x000200F8u, 0x00000025u, 0x0004003Du, 0x0000000Fu,
    0x00000026u, 0x00000002u, 0x00050041u, 0x00000018u, 0x00000027u, 0x00000006u,
    0x00000020u, 0x00050041u, 0x0000001Cu, 0x00000028u, 0x00000007u, 0x00000020u,
    0x0004003Du, 0x00000015u, 0x00000029u, 0x00000027u, 0x0004003Du, 0x00000019u,
    0x0000002Au, 0x00000028u, 0x00050056u, 0x0000001Du, 0x0000002Bu, 0x00000029u,
    0x0000002Au, 0x00050057u, 0x00000010u, 0x0000002Cu, 0x0000002Bu, 0x00000026u,
    0x0003003Eu, 0x00000003u, 0x0000002Cu, 0x00060041u, 0x00000014u, 0x0000002Du,
    0x00000005u, 0x00000020u, 0x00000021u, 0x0004003Du, 0x0000000Du, 0x0000002Eu,
    0x0000002Du, 0x000500C7u, 0x0000000Du, 0x0000002Fu, 0x0000002Eu, 0x00000022u,
    0x00040070u, 0x0000000Cu, 0x00000030u, 0x0000002Fu, 0x00050088u, 0x0000000Cu,
    0x00000031u, 0x00000030u, 0x00000023u, 0x00050051u, 0x0000000Cu, 0x00000032u,
    0x00000026u, 0x00000000u, 0x00050051u, 0x0000000Cu, 0x00000033u, 0x00000026u,
    0x00000001u, 0x00070050u, 0x00000010u, 0x00000034u, 0x00000031u, 0x00000032u,
    0x00000033u, 0x00000024u, 0x0003003Eu, 0x00000004u, 0x00000034u, 0x000100FDu,
    0x00010038u,
};


static constexpr uint64_t kVsHash = 0x2370000000000001ULL;
static constexpr uint64_t kFsHash = 0x2370000000000002ULL;


}  // namespace

namespace vulkend::rt {

struct VulkanRuntimeTestPeer {
    static void run_all_v237_tests() {
        FlatMemCtx mctx{};
        mctx.ram.resize(4u * 1024u * 1024u, 0u);
        vulkend_mem_ops_t mops{};
        mops.lookup_page = mock_translate;
        struct vulkend_mem *mem = vulkend_mem_create(&mops, &mctx);
        assert(mem != nullptr);

        vulkend_config_t cfg{};
        cfg.host_icd_path = std::getenv("VULKEND_HOST_ICD");
        if (!cfg.host_icd_path || !cfg.host_icd_path[0]) {
            cfg.host_icd_path = "/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so";
        }
        { VulkanRuntime rt;
        if (!rt.init(&cfg, mem)) {
            std::printf("[SKIP] test_vulkend_v237_g2g_persist (no host Vulkan ICD)\n");
            vulkend_mem_destroy(mem);
            return;
        }

        /* --- Test 1: Mutable-format image creation & format-keyed view cache --- */
        {
            std::lock_guard<std::mutex> lk(rt.exec_mu_);
            ResidentSurfaceKey srgb_key{};
            srgb_key.as_nr = 0u;
            srgb_key.guest_va = mctx.base_va + 0x10000ULL;
            srgb_key.width = 16u;
            srgb_key.height = 16u;
            srgb_key.depth = 1u;
            srgb_key.mip_levels = 1u;
            srgb_key.array_layers = 1u;
            srgb_key.view_type = VK_IMAGE_VIEW_TYPE_2D;
            srgb_key.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
            srgb_key.vk_format = VK_FORMAT_R8G8B8A8_SRGB;
            srgb_key.block_format = static_cast<uint32_t>(VULKEND_BLOCK_LINEAR);
            srgb_key.samples = VK_SAMPLE_COUNT_1_BIT;

            vulkend_afbc_desc_t dummy_afbc{};
            ResidentSurfaceEntry *re =
                rt.acquire_resident_surface_locked(srgb_key, 4u, 64u, dummy_afbc);
            assert(re != nullptr);
            assert(re->mutable_format == true);

            const VkComponentMapping id_swz{
                VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};

            /* Same format + identity swizzle returns default view. */
            VkImageView v_same = rt.get_or_create_resident_tex_view_locked(
                re, id_swz, VK_FORMAT_R8G8B8A8_SRGB);
            assert(v_same == re->view);

            /* Compatible format (UNORM on SRGB image) creates and caches a distinct view. */
            VkImageView v_unorm_1 = rt.get_or_create_resident_tex_view_locked(
                re, id_swz, VK_FORMAT_R8G8B8A8_UNORM);
            assert(v_unorm_1 != VK_NULL_HANDLE);
            assert(v_unorm_1 != re->view);
            VkImageView v_unorm_2 = rt.get_or_create_resident_tex_view_locked(
                re, id_swz, VK_FORMAT_R8G8B8A8_UNORM);
            assert(v_unorm_2 == v_unorm_1);
            assert(re->swizzle_views.size() == 1u);

            /* Compatible format + non-identity swizzle creates a second distinct cached view. */
            const VkComponentMapping bgra_swz{
                VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_G,
                VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_A};
            VkImageView v_bgra = rt.get_or_create_resident_tex_view_locked(
                re, bgra_swz, VK_FORMAT_R8G8B8A8_UNORM);
            assert(v_bgra != VK_NULL_HANDLE);
            assert(v_bgra != v_unorm_1);
            assert(re->swizzle_views.size() == 2u);

            /* Safety guard: non-mutable surface refuses cross-format view. */
            re->mutable_format = false;
            VkImageView v_refused = rt.get_or_create_resident_tex_view_locked(
                re, id_swz, VK_FORMAT_B8G8R8A8_UNORM);
            assert(v_refused == VK_NULL_HANDLE);
            re->mutable_format = true;

            /* --- Test 2: find_dirty_resident_compat_locked positive & negative checks --- */
            ResidentSurfaceKey unorm_probe = srgb_key;
            unorm_probe.vk_format = VK_FORMAT_R8G8B8A8_UNORM;

            /* Clean surface must NOT match. */
            re->dirty_on_gpu = false;
            assert(rt.find_dirty_resident_compat_locked(unorm_probe) == nullptr);

            /* Dirty mutable SRGB surface matches UNORM probe. */
            re->dirty_on_gpu = true;
            ResidentSurfaceEntry *hit = rt.find_dirty_resident_compat_locked(unorm_probe);
            assert(hit == re);

            /* Incompatible bit-width class (64-bit RGBA16F vs 32-bit RGBA8_SRGB) must NOT match. */
            ResidentSurfaceKey bad_probe = srgb_key;
            bad_probe.vk_format = VK_FORMAT_R16G16B16A16_SFLOAT;
            assert(rt.find_dirty_resident_compat_locked(bad_probe) == nullptr);

            /* Non-mutable dirty surface must NOT cross-format match. */
            re->mutable_format = false;
            assert(rt.find_dirty_resident_compat_locked(unorm_probe) == nullptr);
            re->mutable_format = true;
            re->dirty_on_gpu = false;
        }
        std::printf("[PASS] test_v237_mutable_format_views_and_compat_lookup\n");

        /* --- Test 3A: End-to-end SRGB RT -> UNORM texture G2G hit (zero pre_tex_flush) --- */
        {
            const uint64_t rt_srgb_va = mctx.base_va + 0x40000ULL;
            const uint64_t rt_out_va = mctx.base_va + 0x60000ULL;
            const uint64_t vs_va = mctx.base_va + 0x80000ULL;
            const uint64_t fs_va = mctx.base_va + 0x81000ULL;
            rt.shader_cache_.add_spirv_override(kVsHash, kVertSpv, sizeof(kVertSpv) / sizeof(kVertSpv[0]));
            rt.shader_cache_.add_spirv_override(kFsHash, kFragSpv, sizeof(kFragSpv) / sizeof(kFragSpv[0]));

            /* Mark SRGB RT as dirty on GPU directly in resident cache (simulating Pass 1 render). */
            {
                std::lock_guard<std::mutex> lk(rt.exec_mu_);
                ResidentSurfaceKey k{};
                k.as_nr = 0u;
                k.guest_va = rt_srgb_va;
                k.width = 16u;
                k.height = 16u;
                k.depth = 1u;
                k.mip_levels = 1u;
                k.array_layers = 1u;
                k.view_type = VK_IMAGE_VIEW_TYPE_2D;
                k.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
                k.vk_format = VK_FORMAT_R8G8B8A8_SRGB;
                k.block_format = static_cast<uint32_t>(VULKEND_BLOCK_LINEAR);
                k.samples = VK_SAMPLE_COUNT_1_BIT;
                vulkend_afbc_desc_t af{};
                ResidentSurfaceEntry *e = rt.acquire_resident_surface_locked(k, 4u, 64u, af);
                assert(e != nullptr);
                e->dirty_on_gpu = true;
                e->current_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                e->last_stage_mask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                e->last_access_mask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            }

            const uint64_t before_fmt_hits = rt.prof_totals_.fmt_alias_g2g_hits;
            const uint64_t before_pre_flushes = rt.prof_totals_.pre_tex_flushes;

            vulkend_graphics_pass_t pass{};
            pass.as_nr = 0u;
            pass.width = 16u;
            pass.height = 16u;
            pass.rt_count = 1u;
            pass.rts[0].guest_va = rt_out_va;
            pass.rts[0].mali_format = 187u; /* R8G8B8A8_UNORM (PAN_FORMAT_RGBA8_UNORM) */
            pass.rts[0].srgb = false;
            pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
            pass.rts[0].row_stride = 64u;
            pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
            pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

            vulkend_texture_desc_t tex{};
            tex.slot = 0u;
            tex.guest_va = rt_srgb_va;
            tex.width = 16u;
            tex.height = 16u;
            tex.depth = 1u;
            tex.mip_levels = 1u;
            tex.array_layers = 1u;
            tex.view_type = VK_IMAGE_VIEW_TYPE_2D;
            tex.mali_format = 187u; /* R8G8B8A8_UNORM */
            tex.srgb = false;
            tex.block_format = VULKEND_BLOCK_LINEAR;
            tex.row_stride = 64u;
            pass.texture_count = 1u;
            pass.textures = &tex;
            pass.vs_code_hash = kVsHash;
            pass.fs_code_hash = kFsHash;
            pass.vs_code_hash = kVsHash;
            pass.fs_code_hash = kFsHash;
            pass.vertex_count = 0u; /* Clear-only pass still runs rt_setup + tex_upload */
            (void)vs_va;
            (void)fs_va;

            vulkend_stats_t stats{};
            bool ok = rt.exec_graphics(&pass, &stats, nullptr, nullptr);
            assert(ok);
            assert(rt.prof_totals_.fmt_alias_g2g_hits == before_fmt_hits + 1u);
            assert(rt.prof_totals_.pre_tex_flushes == before_pre_flushes);
        }
        std::printf("[PASS] test_v237_srgb_rt_to_unorm_tex_g2g\n");

        /* --- Test 3B: Multi-mip surfaces_va G2G assembly from 2 dirty 1-mip resident RTs --- */
        {
            const uint64_t mip0_va = mctx.base_va + 0x100000ULL;
            const uint64_t mip1_va = mctx.base_va + 0x110000ULL;
            const uint64_t surfs_va = mctx.base_va + 0x120000ULL;
            const uint64_t rt_out_va = mctx.base_va + 0x130000ULL;

            /* Mark mip 0 (16x16) and mip 1 (8x8) as dirty 1-mip resident RTs. */
            {
                std::lock_guard<std::mutex> lk(rt.exec_mu_);
                vulkend_afbc_desc_t af{};
                for (uint32_t m = 0u; m < 2u; ++m) {
                    ResidentSurfaceKey k{};
                    k.as_nr = 0u;
                    k.guest_va = (m == 0u) ? mip0_va : mip1_va;
                    k.width = 16u >> m;
                    k.height = 16u >> m;
                    k.depth = 1u;
                    k.mip_levels = 1u;
                    k.array_layers = 1u;
                    k.view_type = VK_IMAGE_VIEW_TYPE_2D;
                    k.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
                    k.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
                    k.block_format = static_cast<uint32_t>(VULKEND_BLOCK_LINEAR);
                    k.samples = VK_SAMPLE_COUNT_1_BIT;
                    ResidentSurfaceEntry *e = rt.acquire_resident_surface_locked(k, 4u, k.width * 4u, af);
                    assert(e != nullptr);
                    e->dirty_on_gpu = true;
                    e->current_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    e->last_stage_mask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    e->last_access_mask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                }
            }

            /* Write 2-mip Mali plane descriptors (32 bytes each, linear ptype=2) at surfs_va. */
            uint32_t planes[2][8] = {};
            planes[0][0] = (2u << 4); /* ptype=2 (linear), cord=0 */
            planes[0][2] = static_cast<uint32_t>(mip0_va & 0xFFFFFFFFULL);
            planes[0][3] = static_cast<uint32_t>((mip0_va >> 32) & 0xFFFFULL);
            planes[0][4] = 16u * 4u;
            planes[1][0] = (2u << 4);
            planes[1][2] = static_cast<uint32_t>(mip1_va & 0xFFFFFFFFULL);
            planes[1][3] = static_cast<uint32_t>((mip1_va >> 32) & 0xFFFFULL);
            planes[1][4] = 8u * 4u;
            std::memcpy(mctx.ram.data() + 0x120000u, planes, sizeof(planes));

            const uint64_t before_mip_hits = rt.prof_totals_.mip_g2g_copy_hits;
            const uint64_t before_pre_flushes = rt.prof_totals_.pre_tex_flushes;

            vulkend_graphics_pass_t pass{};
            pass.as_nr = 0u;
            pass.width = 16u;
            pass.height = 16u;
            pass.rt_count = 1u;
            pass.rts[0].guest_va = rt_out_va;
            pass.rts[0].mali_format = 187u;
            pass.rts[0].srgb = false;
            pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
            pass.rts[0].row_stride = 64u;
            pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
            pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

            vulkend_texture_desc_t tex{};
            tex.slot = 0u;
            tex.guest_va = mip0_va;
            tex.surfaces_va = surfs_va;
            tex.width = 16u;
            tex.height = 16u;
            tex.depth = 1u;
            tex.mip_levels = 2u;
            tex.array_layers = 1u;
            tex.view_type = VK_IMAGE_VIEW_TYPE_2D;
            tex.mali_format = 187u;
            tex.srgb = false;
            tex.block_format = VULKEND_BLOCK_LINEAR;
            tex.row_stride = 64u;
            pass.texture_count = 1u;
            pass.textures = &tex;
            pass.vs_code_hash = kVsHash;
            pass.fs_code_hash = kFsHash;
            pass.vertex_count = 0u;

            vulkend_stats_t stats{};
            bool ok = rt.exec_graphics(&pass, &stats, nullptr, nullptr);
            assert(ok);
            assert(rt.prof_totals_.mip_g2g_copy_hits == before_mip_hits + 2u);
            assert(rt.prof_totals_.pre_tex_flushes == before_pre_flushes);
        }
        std::printf("[PASS] test_v237_multimip_surfaces_va_g2g_assembly\n");

        /* --- Test 3C: Combined D32_SFLOAT_S8_UINT resident DS sampled as D32_SFLOAT (zero pre_tex_flush) --- */
        {
            const uint64_t ds_va = mctx.base_va + 0x160000ULL;
            const uint64_t rt_out_va = mctx.base_va + 0x180000ULL;
            {
                std::lock_guard<std::mutex> lk(rt.exec_mu_);
                ResidentSurfaceKey dk{};
                dk.as_nr = 0u;
                dk.guest_va = ds_va;
                dk.width = 16u;
                dk.height = 16u;
                dk.depth = 1u;
                dk.mip_levels = 1u;
                dk.array_layers = 1u;
                dk.view_type = VK_IMAGE_VIEW_TYPE_2D;
                dk.aspect_mask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
                dk.vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
                dk.block_format = static_cast<uint32_t>(VULKEND_BLOCK_LINEAR);
                dk.samples = VK_SAMPLE_COUNT_1_BIT;
                vulkend_afbc_desc_t af{};
                ResidentSurfaceEntry *de = rt.acquire_resident_surface_locked(dk, 4u, 64u, af);
                assert(de != nullptr);
                de->dirty_on_gpu = true;
                de->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                de->last_stage_mask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
                de->last_access_mask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            }
            const uint64_t before_fmt_hits = rt.prof_totals_.fmt_alias_g2g_hits;
            const uint64_t before_pre_flushes = rt.prof_totals_.pre_tex_flushes;

            vulkend_graphics_pass_t pass{};
            pass.as_nr = 0u;
            pass.width = 16u;
            pass.height = 16u;
            pass.rt_count = 1u;
            pass.rts[0].guest_va = rt_out_va;
            pass.rts[0].mali_format = 187u;
            pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
            pass.rts[0].row_stride = 64u;
            pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
            pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

            vulkend_texture_desc_t tex{};
            tex.slot = 0u;
            tex.guest_va = ds_va;
            tex.width = 16u;
            tex.height = 16u;
            tex.depth = 1u;
            tex.mip_levels = 1u;
            tex.array_layers = 1u;
            tex.view_type = VK_IMAGE_VIEW_TYPE_2D;
            tex.mali_format = 76u; /* D32_SFLOAT */
            tex.block_format = VULKEND_BLOCK_LINEAR;
            tex.row_stride = 64u;
            pass.texture_count = 1u;
            pass.textures = &tex;
            pass.vs_code_hash = kVsHash;
            pass.fs_code_hash = kFsHash;
            pass.vertex_count = 0u;

            vulkend_stats_t stats{};
            bool ok = rt.exec_graphics(&pass, &stats, nullptr, nullptr);
            assert(ok);
            assert(rt.prof_totals_.fmt_alias_g2g_hits == before_fmt_hits + 1u);
            assert(rt.prof_totals_.pre_tex_flushes == before_pre_flushes);
        }
        std::printf("[PASS] test_v237_ds_depth_aspect_g2g\n");

        }
        vulkend_mem_destroy(mem);
    }
};

}  // namespace vulkend::rt

int main() {
    vulkend::rt::VulkanRuntimeTestPeer::run_all_v237_tests();
    std::printf("[PASS] test_vulkend_v237_g2g_persist (all checks)\n");
    return 0;
}

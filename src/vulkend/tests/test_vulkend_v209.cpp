/**
 * Unit tests for Checkpoint v209 (Runtime Performance Roadmap execution):
 *   1. Flat 8 KiB BdaL2Table in vulkend_mem: register, overwrite, probe,
 *      count_pages, fill_radix_l1 (direct memcpy), fill_hash_table,
 *      has_writable_overlap, clear_range, and clear_va_range.
 *   2. Resident texture swizzle-view cache: verifies non-identity VkComponentMapping
 *      swizzles (BGRA, RRR1) share a single resident VkImage, hit the resident
 *      texture cache on reuse (zero swizzle re-uploads), and destroy all cached
 *      swizzle VkImageViews cleanly on shutdown.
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

void test_flat_bda_l2_table() {
    FlatMemCtx mctx{};
    mctx.ram.resize(64u * 1024u, 0u);
    vulkend_mem_ops_t ops{};
    ops.lookup_page = mock_translate;
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &mctx);
    assert(mem != nullptr);

    /* Register pages in two distinct L1 chunks (4 MiB apart) with distinct perms. */
    const uint64_t va0 = 0x20000000ULL;        /* L1 chunk 0x80, L2 idx 0..3 */
    const uint64_t bda0 = 0x900000000ULL;
    const uint64_t va1 = 0x20403000ULL;        /* L1 chunk 0x81, L2 idx 3..4 */
    const uint64_t bda1 = 0x910000000ULL;

    assert(vulkend_mem_bda_register(mem, 0u, va0, 4u * 4096u, bda0,
                                    VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
    assert(vulkend_mem_bda_register(mem, 0u, va1, 2u * 4096u, bda1,
                                    VULKEND_ACCESS_READ));
    assert(vulkend_mem_bda_count_pages(mem, 0u, 0u) == 6u);
    assert(vulkend_mem_bda_count_pages(mem, 0u, 4u) == 4u);

    /* Probe valid pages, offsets, unmapped holes, and permission checks. */
    uint64_t out_bda = 0u;
    assert(vulkend_mem_bda_probe(mem, 0u, va0 + 0x1234u, VULKEND_ACCESS_READ, &out_bda));
    assert(out_bda == bda0 + 0x1234u);
    assert(vulkend_mem_bda_probe(mem, 0u, va0 + 0x2000u, VULKEND_ACCESS_WRITE, &out_bda));
    assert(out_bda == bda0 + 0x2000u);
    assert(!vulkend_mem_bda_probe(mem, 0u, va1 + 0x100u, VULKEND_ACCESS_WRITE, &out_bda));
    assert(vulkend_mem_bda_probe(mem, 0u, va1 + 0x100u, VULKEND_ACCESS_READ, &out_bda));
    assert(out_bda == bda1 + 0x100u);
    assert(!vulkend_mem_bda_probe(mem, 0u, va0 + 5u * 4096u, VULKEND_ACCESS_READ, &out_bda));

    /* Writable overlap checks. */
    assert(vulkend_mem_bda_has_writable_overlap(mem, 0u, va0, 4096u));
    assert(!vulkend_mem_bda_has_writable_overlap(mem, 0u, va1, 2u * 4096u));

    /* Overwrite page va0 + 0x1000 to read-only and verify writable tracking updates. */
    assert(vulkend_mem_bda_register(mem, 0u, va0 + 4096u, 4096u, bda0 + 4096u,
                                    VULKEND_ACCESS_READ));
    assert(!vulkend_mem_bda_has_writable_overlap(mem, 0u, va0 + 4096u, 4096u));
    assert(vulkend_mem_bda_has_writable_overlap(mem, 0u, va0, 4096u));
    assert(vulkend_mem_bda_count_pages(mem, 0u, 0u) == 6u);

    /* Verify fill_radix_l1 copies exact 8 KiB L2 tables. */
    struct L2Pool {
        std::vector<std::vector<uint64_t>> tables;
    } pool;
    auto alloc_cb = [](void *user, size_t bytes, void **out_cpu, uint64_t *out_bda) -> bool {
        auto *p = static_cast<L2Pool *>(user);
        assert(bytes == VULKEND_BDA_RADIX_L2_BYTES);
        p->tables.emplace_back(bytes / sizeof(uint64_t), 0xDEADULL);
        *out_cpu = p->tables.back().data();
        *out_bda = 0x50000000ULL + static_cast<uint64_t>(p->tables.size()) * 0x4000ULL;
        return true;
    };
    std::vector<vulkend_bda_hash_slot_t> l1(VULKEND_BDA_HASH_SLOTS);
    uint32_t l2_count = 0u, overflow = 0u;
    const uint32_t pages = vulkend_mem_bda_fill_radix_l1(
        mem, 0u, l1.data(), VULKEND_BDA_HASH_SLOTS, alloc_cb, &pool, &l2_count, &overflow);
    assert(pages == 6u);
    assert(l2_count == 2u);
    assert(overflow == 0u);
    assert(pool.tables.size() == 2u);

    /* Verify every expected leaf is present and all other slots are 0. */
    uint32_t non_zero_leaves = 0u;
    bool saw_va0_p0 = false, saw_va1_p3 = false;
    for (const auto &tbl : pool.tables) {
        for (size_t i = 0; i < tbl.size(); ++i) {
            if (tbl[i] != 0ULL) {
                ++non_zero_leaves;
                if (i == 0u && tbl[i] == bda0) saw_va0_p0 = true;
                if (i == 3u && tbl[i] == bda1) saw_va1_p3 = true;
            }
        }
    }
    assert(non_zero_leaves == 6u);
    assert(saw_va0_p0 && saw_va1_p3);

    /* Verify flat hash table fill + lookup. */
    std::vector<vulkend_bda_hash_slot_t> htbl(256u);
    uint32_t hovf = 0u;
    const uint32_t ins = vulkend_mem_bda_fill_hash_table_ex(mem, 0u, htbl.data(), 256u, &hovf);
    assert(ins == 6u && hovf == 0u);
    assert(vulkend_mem_bda_lookup_hash_table(htbl.data(), 256u, va0) == bda0);
    assert(vulkend_mem_bda_lookup_hash_table(htbl.data(), 256u, va1) == bda1);

    /* Clear by host BDA range (removes bda0[0..2*4096)). */
    vulkend_mem_bda_clear_range(mem, 0u, bda0, bda0 + 2u * 4096u);
    assert(vulkend_mem_bda_count_pages(mem, 0u, 0u) == 4u);
    assert(!vulkend_mem_bda_probe(mem, 0u, va0, VULKEND_ACCESS_READ, nullptr));
    assert(vulkend_mem_bda_probe(mem, 0u, va0 + 2u * 4096u, VULKEND_ACCESS_READ, nullptr));

    /* Clear by guest VA range (removes all remaining pages in both chunks). */
    vulkend_mem_bda_clear_va_range(mem, 0u, va0, 0x01000000u);
    assert(vulkend_mem_bda_count_pages(mem, 0u, 0u) == 0u);
    assert(!vulkend_mem_bda_has_writable_overlap(mem, 0u, va0, 0x01000000u));

    vulkend_mem_destroy(mem);
    std::printf("[PASS] test_flat_bda_l2_table\n");
}

}  // namespace

namespace vulkend::rt {
struct VulkanRuntimeTestPeer {
    static void run_swizzle_view_cache_test() {
        vulkend_config_t cfg{};
        cfg.host_icd_path = std::getenv("VULKEND_HOST_ICD");
        if (!cfg.host_icd_path || !cfg.host_icd_path[0]) {
            cfg.host_icd_path = "/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so";
        }
        VulkanRuntime rt;
        if (!rt.init(&cfg, nullptr)) {
            std::printf("[SKIP] test_resident_swizzle_view_cache (no host Vulkan ICD)\n");
            return;
        }
        assert(rt.device_ != VK_NULL_HANDLE);
        assert(rt.vk_.create_image != nullptr);
        assert(rt.vk_.create_image_view != nullptr);
        assert(rt.vk_.destroy_image != nullptr);
        assert(rt.vk_.destroy_image_view != nullptr);

        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {16u, 16u, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = 1u;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImage img = VK_NULL_HANDLE;
        assert(rt.vk_.create_image(rt.device_, &ici, nullptr, &img) == VK_SUCCESS);
        assert(img != VK_NULL_HANDLE);

        VkMemoryRequirements mr{};
        rt.vk_.get_img_mem_req(rt.device_, img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = 0u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            if ((mr.memoryTypeBits & (1u << i)) != 0u) {
                mai.memoryTypeIndex = i;
                break;
            }
        }
        VkDeviceMemory mem = VK_NULL_HANDLE;
        assert(rt.vk_.alloc_mem(rt.device_, &mai, nullptr, &mem) == VK_SUCCESS);
        assert(rt.vk_.bind_img_mem(rt.device_, img, mem, 0u) == VK_SUCCESS);

        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.subresourceRange.baseMipLevel = 0u;
        ivci.subresourceRange.levelCount = 1u;
        ivci.subresourceRange.baseArrayLayer = 0u;
        ivci.subresourceRange.layerCount = 1u;

        VkImageView id_view = VK_NULL_HANDLE;
        assert(rt.vk_.create_image_view(rt.device_, &ivci, nullptr, &id_view) == VK_SUCCESS);
        assert(id_view != VK_NULL_HANDLE);

        ResidentSurfaceEntry tre{};
        tre.key.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
        tre.key.view_type = VK_IMAGE_VIEW_TYPE_2D;
        tre.key.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
        tre.key.mip_levels = 1u;
        tre.key.array_layers = 1u;
        tre.image = img;
        tre.view = id_view;

        // Identity swizzles must hit fast path and return tre.view without inserting cache entries.
        const VkComponentMapping swz_ident = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                              VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
        const VkComponentMapping swz_rgba = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                                             VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};
        assert(rt.get_or_create_resident_tex_view_locked(&tre, swz_ident) == id_view);
        assert(rt.get_or_create_resident_tex_view_locked(&tre, swz_rgba) == id_view);
        assert(tre.swizzle_views.empty());

        // Non-identity swizzles create distinct cached VkImageViews and reuse on hit.
        const VkComponentMapping swz_bgra = {VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_G,
                                             VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_A};
        const VkComponentMapping swz_rrrr = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R,
                                             VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ONE};
        const VkImageView v_bgra1 = rt.get_or_create_resident_tex_view_locked(&tre, swz_bgra);
        assert(v_bgra1 != VK_NULL_HANDLE && v_bgra1 != id_view);
        assert(tre.swizzle_views.size() == 1u);

        const VkImageView v_bgra2 = rt.get_or_create_resident_tex_view_locked(&tre, swz_bgra);
        assert(v_bgra2 == v_bgra1);
        assert(tre.swizzle_views.size() == 1u);

        const VkImageView v_rrrr = rt.get_or_create_resident_tex_view_locked(&tre, swz_rrrr);
        assert(v_rrrr != VK_NULL_HANDLE && v_rrrr != id_view && v_rrrr != v_bgra1);
        assert(tre.swizzle_views.size() == 2u);

        // Deferred retirement must clear entry.view + swizzle_views and emit 3 view-only entries.
        std::vector<PooledImageEntry> deferred;
        rt.destroy_resident_entry_views_locked(tre, &deferred);
        assert(tre.view == VK_NULL_HANDLE);
        assert(tre.swizzle_views.empty());
        assert(deferred.size() == 3u);
        for (const auto &pe : deferred) {
            assert(pe.image == VK_NULL_HANDLE);
            assert(pe.view == id_view || pe.view == v_bgra1 || pe.view == v_rrrr);
            rt.vk_.destroy_image_view(rt.device_, pe.view, nullptr);
        }

        // Immediate destruction path (defer_list == nullptr) must also clear cleanly.
        const VkImageView v_bgra3 = rt.get_or_create_resident_tex_view_locked(&tre, swz_bgra);
        assert(v_bgra3 != VK_NULL_HANDLE && tre.swizzle_views.size() == 1u);
        rt.destroy_resident_entry_views_locked(tre, nullptr);
        assert(tre.swizzle_views.empty());
        rt.vk_.destroy_image(rt.device_, img, nullptr);
        rt.vk_.free_mem(rt.device_, mem, nullptr);
        rt.destroy();
        std::printf("[PASS] test_resident_swizzle_view_cache\n");
    }
};
}  // namespace vulkend::rt

namespace {

void test_resident_swizzle_view_cache() {
    vulkend::rt::VulkanRuntimeTestPeer::run_swizzle_view_cache_test();
}

}  // namespace

int main() {
    test_flat_bda_l2_table();
    test_resident_swizzle_view_cache();
    std::printf("ALL test_vulkend_v209 TESTS PASSED\n");
    return 0;
}

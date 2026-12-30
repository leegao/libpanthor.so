/**
 * Unit tests for Checkpoint v203:
 *  - AfbcSelfWrittenTracker range invalidation on vulkend_notify_va_unmap(), preventing
 *    false-positive AFBC_SELF_ROUNDTRIP_CORRUPT diagnostics when a freed AFBC VA is
 *    recycled for a non-AFBC allocation.
 *  - Flush mode visibility contract (VULKEND_FLUSH_WAIT_ONLY vs VULKEND_FLUSH_FULL_D2H
 *    and vulkend_flush_va_range), guarding against the f6b1ca6 D2H black-frame regression
 *    on HOST_COHERENT readbacks and kbase MEM_SYNC paths.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend_runtime_internal.h"

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

struct LinearSlab {
    std::vector<uint8_t> data;
    uint64_t gpu_va = 0x20000000ULL;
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

static void test_afbc_self_written_unmap_clears_range(struct vulkend_device *dev) {
    const uint64_t va_in_range = 0x7fffeb389000ULL;
    const uint64_t va_other_as = 0x7fffeb389000ULL;
    const uint64_t va_outside = 0x7fffec000000ULL;

    vulkend::rt::afbc_self_written_record_for_test(0u, va_in_range);
    vulkend::rt::afbc_self_written_record_for_test(1u, va_other_as);
    vulkend::rt::afbc_self_written_record_for_test(0u, va_outside);

    CHECK(vulkend::rt::afbc_self_written_contains_for_test(0u, va_in_range));
    CHECK(vulkend::rt::afbc_self_written_contains_for_test(1u, va_other_as));
    CHECK(vulkend::rt::afbc_self_written_contains_for_test(0u, va_outside));

    /* Scoped unmap on AS 0 must clear va_in_range without touching AS 1 or va_outside. */
    CHECK(vulkend_notify_va_unmap(dev, 0u, va_in_range, 0x10000u) == 0);
    CHECK(!vulkend::rt::afbc_self_written_contains_for_test(0u, va_in_range));
    CHECK(vulkend::rt::afbc_self_written_contains_for_test(1u, va_other_as));
    CHECK(vulkend::rt::afbc_self_written_contains_for_test(0u, va_outside));

    /* Wildcard AS (UINT32_MAX, used by mali_kbase MEM_FREE) clears matching VA across all AS. */
    CHECK(vulkend_notify_va_unmap(dev, UINT32_MAX, va_other_as, 0x10000u) == 0);
    CHECK(!vulkend::rt::afbc_self_written_contains_for_test(1u, va_other_as));
    CHECK(vulkend::rt::afbc_self_written_contains_for_test(0u, va_outside));

    /* Clean up remaining test entry. */
    CHECK(vulkend_notify_va_unmap(dev, 0u, va_outside, 0x10000u) == 0);
    CHECK(!vulkend::rt::afbc_self_written_contains_for_test(0u, va_outside));

    std::printf("[PASS] test_vulkend_v203: afbc_self_written_tracker cleared on notify_va_unmap\n");
}

static void test_d2h_flush_visibility_contract(struct vulkend_device *dev, LinearSlab &slab) {
    constexpr uint32_t kW = 16u;
    constexpr uint32_t kH = 16u;
    constexpr size_t kBytes = static_cast<size_t>(kW) * kH * 4u;

    std::memset(slab.data.data(), 0, kBytes);

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = kW;
    pass.height = kH;
    pass.sample_count = 1u;
    pass.clear_only = true;
    pass.rt_count = 1u;
    pass.rts[0].guest_va = slab.gpu_va;
    pass.rts[0].mali_format = 187u; /* VK_FORMAT_R8G8B8A8_UNORM */
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].row_stride = kW * 4u;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[0] = 0.25f;
    pass.rts[0].clear_color[1] = 0.50f;
    pass.rts[0].clear_color[2] = 0.75f;
    pass.rts[0].clear_color[3] = 1.00f;
    pass.rts[0].write_mask = 0xFu;

    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    /* Verify FULL_D2H wrote non-zero RGBA8 clear pixels back to guest RAM. */
    uint32_t non_zero = 0u;
    for (size_t i = 0; i < kBytes; i += 4u) {
        if (slab.data[i] != 0u || slab.data[i + 1u] != 0u || slab.data[i + 2u] != 0u) {
            ++non_zero;
        }
    }
    CHECK(non_zero == kW * kH);
    CHECK(slab.data[0] >= 62u && slab.data[0] <= 66u);
    CHECK(slab.data[1] >= 126u && slab.data[1] <= 130u);
    CHECK(slab.data[2] >= 190u && slab.data[2] <= 193u);
    CHECK(slab.data[3] == 255u);

    /* Second pass with a distinct clear color, verified via explicit VA-range flush (MEM_SYNC path). */
    std::memset(slab.data.data(), 0, kBytes);
    pass.rts[0].clear_color[0] = 1.0f;
    pass.rts[0].clear_color[1] = 0.0f;
    pass.rts[0].clear_color[2] = 0.5f;
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_WAIT_ONLY) == 0);
    CHECK(vulkend_flush_va_range(dev, 0u, slab.gpu_va, kBytes) == 0);
    CHECK(slab.data[0] == 255u);
    CHECK(slab.data[1] == 0u);
    CHECK(slab.data[2] >= 126u && slab.data[2] <= 130u);
    CHECK(slab.data[3] == 255u);

    std::printf("[PASS] test_vulkend_v203: FULL_D2H and VA-range flush visibility contract verified\n");
}

int main() {
    LinearSlab slab;
    slab.gpu_va = 0x20000000ULL;
    slab.data.assign(65536u, 0u);

    vulkend_config_t cfg{};
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.gpu_arch = 11u;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ctx = &slab;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    test_afbc_self_written_unmap_clears_range(dev);
    test_d2h_flush_visibility_contract(dev, slab);

    vulkend_device_destroy(dev);
    std::printf("ALL test_vulkend_v203 CHECKS PASSED\n");
    return 0;
}

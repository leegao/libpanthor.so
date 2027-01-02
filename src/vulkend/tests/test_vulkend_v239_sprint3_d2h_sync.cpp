/**
 * Unit tests for Checkpoint v239 (Sprint 3 — Eliminate Unnecessary D2H Readbacks & Zero-Readback Sync Stalls):
 *   1. S3.1 (NO_MMAP lazy D2H default ON + 4 KiB starting-page BO probe):
 *      - A NO_MMAP RT at the tail of a BO (where lookup_bo_gen succeeds for len <= 4096 but
 *        rejects padded AFBC sizes) stays dirty_on_gpu across VULKEND_FLUSH_SYNC_LAZY_MSAA
 *        with no_mmap_d2h_skipped >= 1 and zero guest-RAM writes.
 *      - Explicit VULKEND_FLUSH_FULL_D2H still flushes the NO_MMAP RT to guest RAM cleanly.
 *   2. S3.2 (Zero-readback, zero-UMA CSF SYNC_SET/SYNC_ADD async timeline promotion):
 *      - VULKEND_FLUSH_SYNC_LAZY_MSAA on a zero-readback, zero-UMA graphics batch promotes
 *        to an async timeline submit (async_zero_rb_submits >= 1, sync_submit_rb0_count == 0).
 *      - Subsequent VULKEND_FLUSH_FULL_D2H drains the async slot and writes the exact pixels.
 *   3. S3.3 (Overwrite+discard RT D2H skip):
 *      - Pass 1: CLEAR + STORE_OP_STORE marks a mappable RT dirty_on_gpu=true.
 *      - Pass 2a: LOAD_OP_LOAD + STORE_OP_DONT_CARE preserves dirty_on_gpu=true (read-only guard).
 *      - Pass 2b: LOAD_OP_CLEAR + STORE_OP_DONT_CARE clears dirty_on_gpu=false and increments
 *        discarded_rt_d2h_skipped.
 */

#include "vulkend/vulkend.h"
#define private public
#include "vulkend_runtime_internal.h"
#undef private
#include "vulkend/vulkend_mem.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

struct MockMemCtx {
    std::vector<uint8_t> ram;
    uint64_t base_va = 0x20000000ULL;
    uint64_t no_mmap_va = 0x20000000ULL;
    size_t no_mmap_len = 64u * 1024u;
    bool strict_4k_probe = false;
};

bool mock_lookup_page(void *ctx, uint32_t as_nr, uint64_t vpn,
                      vulkend_page_info_t *out_page) {
    (void)as_nr;
    auto *m = static_cast<MockMemCtx *>(ctx);
    const uint64_t va = vpn << 12;
    if (!m || va < m->base_va) return false;
    const uint64_t off = (va - m->base_va) & ~0xFFFULL;
    if (off + 4096ULL > m->ram.size()) return false;
    out_page->host_ptr = m->ram.data() + off;
    out_page->phys_addr = m->base_va + off;
    out_page->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out_page->valid = true;
    return true;
}

bool mock_lookup_bo_gen(void *ctx, uint32_t as_nr, uint64_t va, size_t len,
                        uint64_t *out_gen, bool *out_no_mmap) {
    (void)as_nr;
    auto *m = static_cast<MockMemCtx *>(ctx);
    if (!m || va < m->base_va || va >= m->base_va + m->ram.size()) return false;
    const bool in_no_mmap = (va >= m->no_mmap_va && va < m->no_mmap_va + m->no_mmap_len);
    if (in_no_mmap && m->strict_4k_probe && len > 4096u) {
        /* Simulate a tail-of-BO AFBC_TILED surface whose padded size spills past BO end. */
        return false;
    }
    if (out_gen) *out_gen = in_no_mmap ? 42ULL : 99ULL;
    if (out_no_mmap) *out_no_mmap = in_no_mmap;
    return true;
}

vulkend_graphics_pass_t make_clear_pass(uint64_t rt_va, uint32_t w, uint32_t h,
                                        float r, float g, float b, float a,
                                        VkAttachmentLoadOp load_op,
                                        VkAttachmentStoreOp store_op) {
    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = w;
    pass.height = h;
    pass.clear_only = true;
    pass.rt_count = 1u;
    pass.rts[0].guest_va = rt_va;
    pass.rts[0].mali_format = 187u; /* R8G8B8A8_UNORM */
    pass.rts[0].swizzle = 0x688u;
    pass.rts[0].row_stride = w * 4u;
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].load_op = load_op;
    pass.rts[0].store_op = store_op;
    pass.rts[0].clear_color[0] = r;
    pass.rts[0].clear_color[1] = g;
    pass.rts[0].clear_color[2] = b;
    pass.rts[0].clear_color[3] = a;
    return pass;
}

void test_s3_no_mmap_async_and_discard() {
    setenv("VULKEND_PROFILE", "1", 1);
    unsetenv("VULKEND_LAZY_NO_MMAP_D2H");
    unsetenv("VULKEND_ASYNC_ZERO_RB_SYNC");

    MockMemCtx mem{};
    mem.ram.assign(256u * 1024u, 0x5Au);
    mem.no_mmap_va = mem.base_va;
    mem.no_mmap_len = 64u * 1024u;
    mem.strict_4k_probe = true;
    const uint64_t mappable_va = mem.base_va + 64u * 1024u;

    vulkend_mem_ops_t mops{};
    mops.lookup_page = mock_lookup_page;
    mops.lookup_bo_gen = mock_lookup_bo_gen;
    struct vulkend_mem *vmem = vulkend_mem_create(&mops, &mem);
    CHECK(vmem != nullptr);

    vulkend::rt::VulkanRuntime rt;
    vulkend_config_t cfg{};
    cfg.mem_ops = mops;
    cfg.mem_ctx = &mem;
    cfg.enable_async_batching = true;
    CHECK(rt.init(&cfg, vmem));
    CHECK(rt.env_.lazy_no_mmap_d2h == true);
    CHECK(rt.env_.async_zero_rb_sync == true);

    vulkend_stats_t stats{};

    /* --- Test 1 & 2: S3.1 (NO_MMAP D2H skip + 4 KiB probe) + S3.2 (async zero-RB sync) --- */
    vulkend_graphics_pass_t p_nm = make_clear_pass(
        mem.no_mmap_va, 64u, 64u, 1.0f, 0.0f, 0.0f, 1.0f,
        VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
    CHECK(rt.exec_graphics(&p_nm, &stats, nullptr, nullptr));

    const uint64_t nm_skip_before = rt.prof_totals_.no_mmap_d2h_skipped;
    const uint64_t async_zrb_before = rt.prof_totals_.async_zero_rb_submits;
    const uint64_t sync_rb0_before = rt.prof_totals_.sync_submit_rb0_count;

    CHECK(rt.flush_pending_ex(VULKEND_FLUSH_SYNC_LAZY_MSAA, &stats) == 0);

    CHECK(rt.prof_totals_.no_mmap_d2h_skipped > nm_skip_before);
    /* Zero-readback, zero-UMA batch promoted to async timeline submit (no sync_submit_rb0 stall). */
    CHECK(rt.prof_totals_.async_zero_rb_submits > async_zrb_before);
    CHECK(rt.prof_totals_.sync_submit_rb0_count == sync_rb0_before);
    /* Guest RAM for NO_MMAP RT was NOT written yet (still sentinel 0x5A). */
    CHECK(mem.ram[0] == 0x5Au && mem.ram[1] == 0x5Au);

    /* Explicit FULL_D2H still drains and writes red (0xFF, 0x00, 0x00, 0xFF) to guest RAM. */
    CHECK(rt.flush_pending_ex(VULKEND_FLUSH_FULL_D2H, &stats) == 0);
    CHECK(mem.ram[0] == 0xFFu && mem.ram[1] == 0x00u && mem.ram[2] == 0x00u && mem.ram[3] == 0xFFu);

    /* --- Test 3: S3.3 (Overwrite+discard clears dirty_on_gpu; read-only LOAD+DONT_CARE preserves it) --- */
    vulkend_graphics_pass_t p_store = make_clear_pass(
        mappable_va, 64u, 64u, 0.0f, 1.0f, 0.0f, 1.0f,
        VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
    CHECK(rt.exec_graphics(&p_store, &stats, nullptr, nullptr));

    const uint64_t disc_before = rt.prof_totals_.discarded_rt_d2h_skipped;
    /* Pass 2a: LOAD + DONT_CARE must NOT clear dirty_on_gpu (read-only pass soundness guard). */
    vulkend_graphics_pass_t p_ro = make_clear_pass(
        mappable_va, 64u, 64u, 0.0f, 0.0f, 1.0f, 1.0f,
        VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE);
    CHECK(rt.exec_graphics(&p_ro, &stats, nullptr, nullptr));
    CHECK(rt.prof_totals_.discarded_rt_d2h_skipped == disc_before);

    /* Pass 2b: CLEAR + DONT_CARE overwrites & discards -> clears dirty_on_gpu and skips D2H. */
    vulkend_graphics_pass_t p_disc = make_clear_pass(
        mappable_va, 64u, 64u, 0.0f, 0.0f, 1.0f, 1.0f,
        VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE);
    CHECK(rt.exec_graphics(&p_disc, &stats, nullptr, nullptr));
    CHECK(rt.prof_totals_.discarded_rt_d2h_skipped == disc_before + 1u);

    /* Flushing now should NOT overwrite mappable_va in guest RAM (still sentinel 0x5A). */
    CHECK(rt.flush_pending_ex(VULKEND_FLUSH_FULL_D2H, &stats) == 0);
    const size_t map_off = 64u * 1024u;
    CHECK(mem.ram[map_off] == 0x5Au && mem.ram[map_off + 1u] == 0x5Au);

    rt.destroy();
    vulkend_mem_destroy(vmem);
    std::printf("PASS: test_vulkend_v239_sprint3_d2h_sync (S3.1 + S3.2 + S3.3)\n");
}

} // namespace

int main() {
    test_s3_no_mmap_async_and_discard();
    return 0;
}

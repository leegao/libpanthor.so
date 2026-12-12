#include "nterp/nterp_control_flow.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"
#include "lifted_csffw.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

struct MockPage {
    uint64_t vpn;
    std::vector<uint8_t> data;
    uint32_t perms;
};

struct MockMmu {
    std::vector<MockPage> pages;
    uint32_t fault_count = 0;
    uint64_t last_fault_va = 0;
    bool last_is_perm = false;
};

static bool mock_lookup(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
    auto *m = static_cast<MockMmu *>(ctx);
    for (auto &pg : m->pages) {
        if (pg.vpn == vpn) {
            out->host_ptr = pg.data.data();
            out->phys_addr = vpn << 12;
            out->perm_flags = pg.perms;
            out->valid = true;
            return true;
        }
    }
    return false;
}

static void mock_fault_cb(const vulkend_fault_info_t *f, void *ctx) {
    auto *m = static_cast<MockMmu *>(ctx);
    m->fault_count++;
    m->last_fault_va = f->fault_va;
    m->last_is_perm = (f->kind == VULKEND_FAULT_MMU_PERMISSION);
}

int main() {
    /* Verify 64-warp workgroup barrier scheduling (up to 1024 threads on Valhall v10-v13) */
    {
        std::vector<nterp::NterpWarpState> warps(64u);
        std::vector<nterp::NterpReconvStack> stacks(64u);
        for (uint32_t i = 0; i < 64u; ++i) {
            warps[i].num_lanes = 16u; warps[i].active_mask = 0xFFFFu; warps[i].pc = 0u;
            stacks[i].reset();
        }
        nterp::NterpWorkgroup wg{};
        wg.init(64u, warps.data(), stacks.data());
        CHECK(wg.num_warps == 64u);
        uint32_t phase_hits[2] = {0, 0};
        nterp::NterpFault f = wg.run([&](uint32_t /*wid*/, nterp::NterpWarpState &w,
                                         nterp::NterpReconvStack &/*stk*/, nterp::NterpFault *out_f) -> nterp::NterpCfStatus {
            (void)out_f;
            if (w.pc == 0u) {
                phase_hits[0]++;
                w.pc = 8u;
                return nterp::NterpCfStatus::BARRIER_WAIT;
            }
            CHECK(phase_hits[0] == 64u);
            phase_hits[1]++;
            return nterp::NterpCfStatus::END_WARP;
        });
        CHECK(f == nterp::NTERP_FAULT_NONE);
        CHECK(phase_hits[0] == 64u);
        CHECK(phase_hits[1] == 64u);
    }

    /* Verify real LPAE RO permission fault propagation through vulkend_mem */
    {
        MockMmu mmu{};
        MockPage ro_page{0x10u, std::vector<uint8_t>(4096u, 0x5Au), VULKEND_ACCESS_READ};
        mmu.pages.push_back(ro_page);

        vulkend_mem_ops_t ops{};
        ops.lookup_page = mock_lookup;
        struct vulkend_mem *mem = vulkend_mem_create(&ops, &mmu);
        CHECK(mem != nullptr);
        vulkend_mem_set_fault_cb(mem, mock_fault_cb, &mmu);

        uint32_t val = 0;
        CHECK(vulkend_mem_read(mem, 0u, 0x10000ULL, &val, 4u, VULKEND_ACCESS_READ).ok);
        CHECK(val == 0x5A5A5A5Au);

        uint32_t wval = 0xDEADBEEFu;
        vulkend_mem_status_t wst = vulkend_mem_write(mem, 0u, 0x10000ULL, &wval, 4u);
        CHECK(!wst.ok);
        CHECK(wst.fault_kind == VULKEND_FAULT_MMU_PERMISSION);
        CHECK(mmu.fault_count == 1u);
        CHECK(mmu.last_fault_va == 0x10000ULL);
        CHECK(mmu.last_is_perm);
        vulkend_mem_destroy(mem);
    }

    /* Verify csffw_emu_state LPAE page-lookup and MMU fault injector setters */
    {
        struct csffw_emu_state st;
        csffw_emu_state_init(&st);
        CHECK(st.lookup_page_fn == nullptr);
        CHECK(st.inject_mmu_fault_fn == nullptr);
    }


    /* Verify WS-2 vulkend_on_csf_gpu_run (RUN_FRAGMENT FBD+RTD clear) and vulkend_on_sync_wait */
    {
        MockMmu mmu{};
        /* Page 0x20: FBD (128B header + 64B RTD0) */
        MockPage fbd_page{0x20u, std::vector<uint8_t>(4096u, 0u), VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE};
        /* Page 0x21: 4x4 Linear R5G5B5A1 render target */
        MockPage rt_page{0x21u, std::vector<uint8_t>(4096u, 0u), VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE};
        /* Page 0x22: CSF sync object */
        MockPage sync_page{0x22u, std::vector<uint8_t>(4096u, 0u), VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE};

        uint32_t fbp[16] = {};
        fbp[8] = (4u - 1u) | ((4u - 1u) << 16);   /* 4x4 */
        fbp[9] = 0u;                              /* min=(0,0) */
        fbp[10] = 3u | (3u << 16);                /* max=(3,3) */
        fbp[11] = (1u - 1u) << 19;                /* rt_count=1 */
        fbp[12] = 0u;                             /* has_zs_ext=0 */
        std::memcpy(fbd_page.data.data(), fbp, sizeof(fbp));

        uint32_t rtd[16] = {};
        rtd[0] = (6u << 26);                      /* Internal Format = R5G5B5A1 (6) */
        rtd[1] = 1u | (28u << 3) | (2u << 8) | (0x688u << 16) | (1u << 31); /* write_en, R5G5B5A1, Linear, RGBA, clean_write */
        uint64_t rt_va = 0x21000ULL;
        rtd[8] = static_cast<uint32_t>(rt_va & 0xFFFFFFFFULL);
        rtd[9] = static_cast<uint32_t>(rt_va >> 32);
        rtd[10] = 8u;                             /* row_stride = 4 * 2B */
        rtd[12] = 0x92080060u;                    /* R=3, G=16, B=9, A=1 -> packed 0xA603 */
        std::memcpy(fbd_page.data.data() + 128u, rtd, sizeof(rtd));

        uint64_t sync_val = 42ULL;
        std::memcpy(sync_page.data.data(), &sync_val, sizeof(sync_val));

        mmu.pages.push_back(fbd_page);
        mmu.pages.push_back(rt_page);
        mmu.pages.push_back(sync_page);

        vulkend_config_t cfg{};
        cfg.gpu_arch = 11u;
        cfg.mode = VULKEND_MODE_NTERP_ONLY;
        cfg.mem_ops.lookup_page = mock_lookup;
        cfg.mem_ctx = &mmu;
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);

        uint32_t regs[96] = {};
        uint64_t fbd_va = 0x20001ULL; /* tag bit 0 set */
        regs[40] = static_cast<uint32_t>(fbd_va & 0xFFFFFFFFULL);
        regs[41] = static_cast<uint32_t>(fbd_va >> 32);
        CHECK(vulkend_on_csf_gpu_run(dev, 0u, 0x07u, regs, 96u) == 0);

        /* Verify all 16 pixels in the 4x4 RT received packed 0xA603 */
        for (size_t i = 0; i < 16u; ++i) {
            uint16_t px = 0;
            std::memcpy(&px, mmu.pages[1].data.data() + i * 2u, 2u);
            CHECK(px == 0xA603u);
        }

        /* Verify vulkend_on_sync_wait (GE=2, GT=1, EQ=3, LE=0) */
        CHECK(vulkend_on_sync_wait(dev, 0u, 0x22000ULL, 42ULL, 2u, true) == 0); /* 42 >= 42 */
        CHECK(vulkend_on_sync_wait(dev, 0u, 0x22000ULL, 43ULL, 2u, true) == 1); /* 42 >= 43 blocked */
        CHECK(vulkend_on_sync_wait(dev, 0u, 0x22000ULL, 42ULL, 3u, true) == 0); /* 42 == 42 */
        CHECK(vulkend_on_sync_wait(dev, 0u, 0x22000ULL, 41ULL, 1u, true) == 0); /* 42 > 41 */

        vulkend_stats_t stats{};
        vulkend_get_stats(dev, &stats);
        CHECK(stats.graphics_draws == 1u);
        vulkend_device_destroy(dev);
    }

    std::printf("test_nterp_v50_compute_lpae: ALL PASS\n");
    return 0;
}

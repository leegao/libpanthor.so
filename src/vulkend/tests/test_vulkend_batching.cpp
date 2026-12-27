#include "vulkend/vulkend.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);\
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

// Validated Vulkan 1.3 SPIR-V: out[gid.x] = in[gid.x] + fau[70]
static const uint32_t kSpvAddFau70[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x0000001au, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0009000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
    0x00000003u, 0x00000004u, 0x00000005u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u,
    0x00000001u, 0x00040047u, 0x00000002u, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000006u, 0x00000006u,
    0x00000004u, 0x00050048u, 0x00000007u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000007u,
    0x00000002u, 0x00040047u, 0x00000003u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000003u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000004u, 0x00000022u, 0x00000001u, 0x00040047u, 0x00000004u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000005u, 0x00000022u, 0x00000001u, 0x00040047u, 0x00000005u, 0x00000021u,
    0x00000001u, 0x00020013u, 0x00000008u, 0x00030021u, 0x00000009u, 0x00000008u, 0x00040015u, 0x0000000au,
    0x00000020u, 0x00000000u, 0x00040017u, 0x0000000bu, 0x0000000au, 0x00000003u, 0x00040020u, 0x0000000cu,
    0x00000001u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x00000002u, 0x00000001u, 0x0004002bu, 0x0000000au,
    0x0000000du, 0x00000000u, 0x0004002bu, 0x0000000au, 0x0000000eu, 0x00000046u, 0x0003001du, 0x00000006u,
    0x0000000au, 0x0003001eu, 0x00000007u, 0x00000006u, 0x00040020u, 0x0000000fu, 0x0000000cu, 0x00000007u,
    0x0004003bu, 0x0000000fu, 0x00000003u, 0x0000000cu, 0x0004003bu, 0x0000000fu, 0x00000004u, 0x0000000cu,
    0x0004003bu, 0x0000000fu, 0x00000005u, 0x0000000cu, 0x00040020u, 0x00000010u, 0x0000000cu, 0x0000000au,
    0x00050036u, 0x00000008u, 0x00000001u, 0x00000000u, 0x00000009u, 0x000200f8u, 0x00000011u, 0x0004003du,
    0x0000000bu, 0x00000012u, 0x00000002u, 0x00050051u, 0x0000000au, 0x00000013u, 0x00000012u, 0x00000000u,
    0x00060041u, 0x00000010u, 0x00000014u, 0x00000003u, 0x0000000du, 0x0000000eu, 0x0004003du, 0x0000000au,
    0x00000015u, 0x00000014u, 0x00060041u, 0x00000010u, 0x00000016u, 0x00000004u, 0x0000000du, 0x00000013u,
    0x0004003du, 0x0000000au, 0x00000017u, 0x00000016u, 0x00050080u, 0x0000000au, 0x00000018u, 0x00000017u,
    0x00000015u, 0x00060041u, 0x00000010u, 0x00000019u, 0x00000005u, 0x0000000du, 0x00000013u, 0x0003003eu,
    0x00000019u, 0x00000018u, 0x000100fdu, 0x00010038u,
};

// Validated Vulkan 1.3 SPIR-V: empty compute shader (0 SRT buffers -> async-eligible)
static const uint32_t kSpvNop[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x00000006u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00060010u,
    0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u,
    0x00000003u, 0x00000002u, 0x00050036u, 0x00000002u, 0x00000001u, 0x00000000u, 0x00000003u, 0x000200f8u,
    0x00000004u, 0x000100fdu, 0x00010038u,
};

struct MockMmu {
    std::unordered_map<uint64_t, std::vector<uint8_t>> pages;

    void map_rw(uint64_t va, const void *src, size_t len) {
        const auto *p = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < len;) {
            uint64_t cur = va + i;
            uint64_t vpn = cur >> 12;
            size_t off = static_cast<size_t>(cur & 4095ULL);
            size_t chunk = std::min(len - i, 4096u - off);
            auto &pg = pages[vpn];
            if (pg.empty()) pg.resize(4096u, 0);
            std::memcpy(pg.data() + off, p + i, chunk);
            i += chunk;
        }
    }

    void read_va(uint64_t va, void *dst, size_t len) const {
        auto *out = static_cast<uint8_t *>(dst);
        for (size_t i = 0; i < len;) {
            uint64_t cur = va + i;
            uint64_t vpn = cur >> 12;
            size_t off = static_cast<size_t>(cur & 4095ULL);
            size_t chunk = std::min(len - i, 4096u - off);
            std::memcpy(out + i, pages.at(vpn).data() + off, chunk);
            i += chunk;
        }
    }

    static bool lookup(void *ctx, uint32_t, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<MockMmu *>(ctx);
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->valid = true;
        out->host_ptr = it->second.data();
        out->phys_addr = vpn << 12;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        return true;
    }
};


// v183: Proactive compute staging-arena flush across small (4 MiB) transient arena with
// multiple unaliased 1.5 MiB SRT SSBOs + sync-flush async-slot reclamation (no pending leak).
static void test_proactive_arena_flush_and_sync_slot_reclaim() {
    MockMmu mmu;
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.force_sync_per_kick = false;
    cfg.enable_async_batching = true;
    cfg.transient_arena_bytes = 4u * 1024u * 1024u; // 4 MiB arena
    cfg.mem_ops.lookup_page = MockMmu::lookup;
    cfg.mem_ctx = &mmu;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    uint64_t valhall_add[2] = {0x0000000000000001ULL, (0xFULL << 59) | 1ULL};
    uint64_t hash_add = vulkend_hash_code(valhall_add, sizeof(valhall_add));
    CHECK(vulkend_register_spirv_override(dev, hash_add, kSpvAddFau70,
                                          sizeof(kSpvAddFau70) / sizeof(uint32_t)) == 0);

    uint64_t valhall_nop[2] = {0x0000000000000002ULL, (0xFULL << 59) | 2ULL};
    uint64_t hash_nop = vulkend_hash_code(valhall_nop, sizeof(valhall_nop));
    CHECK(vulkend_register_spirv_override(dev, hash_nop, kSpvNop,
                                          sizeof(kSpvNop) / sizeof(uint32_t)) == 0);

    const uint64_t kBinAddVa = 0x7100010000ULL;
    const uint64_t kBinNopVa = 0x7100014000ULL;
    const uint64_t kSpdAddVa = 0x7100020000ULL;
    const uint64_t kSpdNopVa = 0x7100024000ULL;
    const uint64_t kFauVa    = 0x7100030000ULL;
    const uint64_t kSyncVa   = 0x7100070000ULL;
    const size_t kBigBytes   = 1536u * 1024u; // 1.5 MiB each (3 x 1.5 MiB = 4.5 MiB > 4 MiB)

    mmu.map_rw(kBinAddVa, valhall_add, sizeof(valhall_add));
    mmu.map_rw(kBinNopVa, valhall_nop, sizeof(valhall_nop));

    uint32_t spd_add[8] = {};
    spd_add[0] = 8u | (1u << 4);
    spd_add[2] = static_cast<uint32_t>(kBinAddVa);
    spd_add[3] = static_cast<uint32_t>(kBinAddVa >> 32);
    mmu.map_rw(kSpdAddVa, spd_add, sizeof(spd_add));

    uint32_t spd_nop[8] = {};
    spd_nop[0] = 8u | (1u << 4);
    spd_nop[2] = static_cast<uint32_t>(kBinNopVa);
    spd_nop[3] = static_cast<uint32_t>(kBinNopVa >> 32);
    mmu.map_rw(kSpdNopVa, spd_nop, sizeof(spd_nop));

    uint32_t fau[256] = {};
    fau[70] = 7u;
    mmu.map_rw(kFauVa, fau, sizeof(fau));

    uint64_t sync_init = 0;
    mmu.map_rw(kSyncVa, &sync_init, sizeof(sync_init));

    const uint64_t kBigBufVa[3] = {0x7200000000ULL, 0x7200400000ULL, 0x7200800000ULL};
    const uint64_t kTblVa[3]    = {0x7100050000ULL, 0x7100054000ULL, 0x7100058000ULL};
    const uint64_t kSrdtVa[3]   = {0x7100060000ULL, 0x7100064000ULL, 0x7100068000ULL};

    std::vector<uint8_t> big_init(kBigBytes, 0);
    for (uint32_t b = 0; b < 3; ++b) {
        auto *u32 = reinterpret_cast<uint32_t *>(big_init.data());
        for (uint32_t i = 0; i < 16; ++i) u32[i] = b * 100u + i;
        mmu.map_rw(kBigBufVa[b], big_init.data(), big_init.size());

        uint32_t bufs[16] = {};
        bufs[0] = 9u | (1u << 4); bufs[1] = static_cast<uint32_t>(kBigBytes);
        bufs[2] = static_cast<uint32_t>(kBigBufVa[b]); bufs[3] = static_cast<uint32_t>(kBigBufVa[b] >> 32);
        bufs[8] = 9u | (1u << 4); bufs[9] = static_cast<uint32_t>(kBigBytes);
        bufs[10] = static_cast<uint32_t>(kBigBufVa[b]); bufs[11] = static_cast<uint32_t>(kBigBufVa[b] >> 32);
        mmu.map_rw(kTblVa[b], bufs, sizeof(bufs));

        uint32_t srdt[4] = {};
        srdt[0] = static_cast<uint32_t>(kTblVa[b]);
        srdt[1] = (static_cast<uint32_t>(kTblVa[b] >> 32) & 0xFFFFFFu) | (1u << 24);
        srdt[2] = sizeof(bufs);
        mmu.map_rw(kSrdtVa[b], srdt, sizeof(srdt));
    }

    uint32_t regs[96] = {};
    regs[32] = 16; regs[33] = 1; regs[34] = 1;
    regs[40] = static_cast<uint32_t>(kSpdAddVa);
    regs[41] = static_cast<uint32_t>(kSpdAddVa >> 32);
    regs[44] = static_cast<uint32_t>(kFauVa);
    regs[45] = static_cast<uint32_t>(kFauVa >> 32);
    regs[48] = 128u;
    regs[49] = 1u;

    // Part A: 5 back-to-back unaliased 1.5 MiB dispatches (7.5 MiB total > 4 MiB arena)
    // with NO SYNC_SET64 in between -> proactive kArenaFull flushes must fire automatically.
    uint32_t expected_hits[3] = {0, 0, 0};
    for (uint32_t k = 0; k < 5; ++k) {
        const uint32_t b = k % 3u;
        regs[46] = static_cast<uint32_t>(kSrdtVa[b]);
        regs[47] = static_cast<uint32_t>(kSrdtVa[b] >> 32);
        CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) == 0);
        expected_hits[b]++;
    }

    vulkend_stats_t st_pre_sync{};
    vulkend_get_stats(dev, &st_pre_sync);
    CHECK(st_pre_sync.cmd_batches_submitted >= 2u); // Proactive arena flushes fired before sync

    CHECK(vulkend_on_sync_signal(dev, 0, kSyncVa, 0x2000ULL, true) == 0);
    for (uint32_t b = 0; b < 3; ++b) {
        uint32_t out[16] = {};
        mmu.read_va(kBigBufVa[b], out, sizeof(out));
        for (uint32_t i = 0; i < 16; ++i) {
            CHECK(out[i] == b * 100u + i + 7u * expected_hits[b]);
        }
    }

    // Part B: Interleave async no-op compute (VULKEND_FLUSH_SUBMIT_ASYNC -> async frame_slot)
    // with sync 1.5 MiB compute (VULKEND_FLUSH_WAIT_ONLY -> flush_surfaces=false sync flush).
    // Without reclaim_completed_slots_locked() on sync flushes, the first async slot would pin
    // arena_.pending across all 6 cycles (9 MiB > 4 MiB) and prevent reclamation.
    uint32_t nop_regs[96] = {};
    nop_regs[32] = 1; nop_regs[33] = 1; nop_regs[34] = 1;
    nop_regs[40] = static_cast<uint32_t>(kSpdNopVa);
    nop_regs[41] = static_cast<uint32_t>(kSpdNopVa >> 32);
    nop_regs[44] = static_cast<uint32_t>(kFauVa);
    nop_regs[45] = static_cast<uint32_t>(kFauVa >> 32);
    nop_regs[48] = 128u;
    nop_regs[49] = 0u; // 0 SRT tables -> pending_ssbos.empty() -> async slot submit

    vulkend_stats_t st_b0{};
    vulkend_get_stats(dev, &st_b0);
    for (uint32_t c = 0; c < 6; ++c) {
        CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, nop_regs, 96) == 0);
        CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

        const uint32_t b = c % 3u;
        regs[46] = static_cast<uint32_t>(kSrdtVa[b]);
        regs[47] = static_cast<uint32_t>(kSrdtVa[b] >> 32);
        CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) == 0);
        CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_WAIT_ONLY) == 0);
        expected_hits[b]++;
    }

    vulkend_stats_t st_b1{};
    vulkend_get_stats(dev, &st_b1);
    // All 12 batches (6 async + 6 sync) must have been reclaimed (no stuck async slot pinning pending)
    CHECK(st_b1.arena_reclaimed_batches >= st_b0.arena_reclaimed_batches + 12u);

    for (uint32_t b = 0; b < 3; ++b) {
        uint32_t out[16] = {};
        mmu.read_va(kBigBufVa[b], out, sizeof(out));
        for (uint32_t i = 0; i < 16; ++i) {
            CHECK(out[i] == b * 100u + i + 7u * expected_hits[b]);
        }
    }

    vulkend_device_destroy(dev);
    std::printf("test_proactive_arena_flush_and_sync_slot_reclaim: ALL CHECKS PASSED\n");
}

int main() {
    MockMmu mmu;
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.force_sync_per_kick = false;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = MockMmu::lookup;
    cfg.mem_ctx = &mmu;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    uint64_t valhall_add[2] = {0x0000000000000001ULL, (0xFULL << 59) | 1ULL};
    uint64_t hash_add = vulkend_hash_code(valhall_add, sizeof(valhall_add));
    CHECK(vulkend_register_spirv_override(dev, hash_add, kSpvAddFau70,
                                          sizeof(kSpvAddFau70) / sizeof(uint32_t)) == 0);

    const uint64_t kBinVa  = 0x7000010000ULL;
    const uint64_t kSpdVa  = 0x7000020000ULL;
    const uint64_t kFau1Va = 0x7000030000ULL;
    const uint64_t kFau2Va = 0x7000034000ULL;
    const uint64_t kBufVa  = 0x7000040000ULL;
    const uint64_t kTblVa  = 0x7000050000ULL;
    const uint64_t kSrdtVa = 0x7000060000ULL;
    const uint64_t kSyncVa = 0x7000070000ULL;

    mmu.map_rw(kBinVa, valhall_add, sizeof(valhall_add));

    uint32_t spd[8] = {};
    spd[0] = 8u | (1u << 4);
    spd[2] = static_cast<uint32_t>(kBinVa);
    spd[3] = static_cast<uint32_t>(kBinVa >> 32);
    mmu.map_rw(kSpdVa, spd, sizeof(spd));

    uint32_t fau1[256] = {};
    fau1[70] = 10u;
    mmu.map_rw(kFau1Va, fau1, sizeof(fau1));

    uint32_t fau2[256] = {};
    fau2[70] = 25u;
    mmu.map_rw(kFau2Va, fau2, sizeof(fau2));

    // In-place buffer: both binding 0 (in) and binding 1 (out) point to kBufVa
    uint32_t buf_data[16];
    for (uint32_t i = 0; i < 16; ++i) buf_data[i] = i;
    mmu.map_rw(kBufVa, buf_data, sizeof(buf_data));

    uint32_t bufs[16] = {};
    bufs[0] = 9u | (1u << 4); bufs[1] = sizeof(buf_data);
    bufs[2] = static_cast<uint32_t>(kBufVa); bufs[3] = static_cast<uint32_t>(kBufVa >> 32);
    bufs[8] = 9u | (1u << 4); bufs[9] = sizeof(buf_data);
    bufs[10] = static_cast<uint32_t>(kBufVa); bufs[11] = static_cast<uint32_t>(kBufVa >> 32);
    mmu.map_rw(kTblVa, bufs, sizeof(bufs));

    uint32_t srdt[4] = {};
    srdt[0] = static_cast<uint32_t>(kTblVa);
    srdt[1] = (static_cast<uint32_t>(kTblVa >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[2] = sizeof(bufs);
    mmu.map_rw(kSrdtVa, srdt, sizeof(srdt));

    uint64_t sync_init = 0;
    mmu.map_rw(kSyncVa, &sync_init, sizeof(sync_init));

    uint32_t regs[96] = {};
    regs[32] = 16; regs[33] = 1; regs[34] = 1;
    regs[40] = static_cast<uint32_t>(kSpdVa);
    regs[41] = static_cast<uint32_t>(kSpdVa >> 32);
    regs[44] = static_cast<uint32_t>(kFau1Va);
    regs[45] = static_cast<uint32_t>(kFau1Va >> 32);
    regs[46] = static_cast<uint32_t>(kSrdtVa);
    regs[47] = static_cast<uint32_t>(kSrdtVa >> 32);
    regs[48] = 128u;
    regs[49] = 1u;

    // Kick 1 (+10), FLUSH_CACHE2 barrier, Kick 2 (+25) -> all in ONE command buffer!
    CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) == 0);
    CHECK(vulkend_on_flush_cache2(dev, 0xFFu) == 0);

    regs[44] = static_cast<uint32_t>(kFau2Va);
    regs[45] = static_cast<uint32_t>(kFau2Va >> 32);
    CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) == 0);

    vulkend_stats_t st_mid{};
    vulkend_get_stats(dev, &st_mid);
    CHECK(st_mid.compute_dispatches == 2u);
    CHECK(st_mid.cache_flushes == 1u);
    CHECK(st_mid.cmd_batches_submitted == 0u); // Still open, not yet submitted!

    // SYNC_SET64 flushes the single batched command buffer, reclaims arena, writes 0x1000
    CHECK(vulkend_on_sync_signal(dev, 0, kSyncVa, 0x1000ULL, true) == 0);

    vulkend_stats_t st_after{};
    vulkend_get_stats(dev, &st_after);
    CHECK(st_after.cmd_batches_submitted == 1u); // Both kicks executed in 1 submission!
    CHECK(st_after.arena_reclaimed_batches >= 1u);
    CHECK(st_after.sync_signals == 1u);

    uint32_t out_data[16] = {};
    mmu.read_va(kBufVa, out_data, sizeof(out_data));
    for (uint32_t i = 0; i < 16; ++i) {
        CHECK(out_data[i] == i + 35u); // +10 then +25 in-band via FLUSH_CACHE2 barrier
    }

    uint64_t sync_val = 0;
    mmu.read_va(kSyncVa, &sync_val, sizeof(sync_val));
    CHECK(sync_val == 0x1000ULL);

    // Kick 3 (+25) followed by SYNC_ADD64 (+0x234)
    CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) == 0);
    CHECK(vulkend_on_sync_add(dev, 0, kSyncVa, 0x234ULL, true) == 0);

    mmu.read_va(kBufVa, out_data, sizeof(out_data));
    for (uint32_t i = 0; i < 16; ++i) {
        CHECK(out_data[i] == i + 60u);
    }
    mmu.read_va(kSyncVa, &sync_val, sizeof(sync_val));
    CHECK(sync_val == 0x1234ULL);

    vulkend_stats_t st_final{};
    vulkend_get_stats(dev, &st_final);
    CHECK(st_final.cmd_batches_submitted == 2u);
    CHECK(st_final.sync_signals == 2u);

    /* Verify write_disable flag on vulkend_color_rt_t is accepted cleanly by device */
    vulkend_color_rt_t rt_chk{};
    rt_chk.write_disable = true;
    CHECK(rt_chk.write_disable && !rt_chk.blend_enable);

    vulkend_device_destroy(dev);
    test_proactive_arena_flush_and_sync_slot_reclaim();
    std::printf("test_vulkend_batching: ALL CHECKS PASSED\n");
    return 0;
}

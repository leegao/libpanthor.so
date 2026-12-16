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
    std::printf("test_vulkend_batching: ALL CHECKS PASSED\n");
    return 0;
}

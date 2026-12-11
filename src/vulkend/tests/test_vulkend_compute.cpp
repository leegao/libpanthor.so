#include "vulkend/vulkend.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

/* Validated Vulkan 1.3 SPIR-V: out[gid.x] = in[gid.x] + fau[70] */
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

/* Validated Vulkan 1.3 SPIR-V: writes FaultFeedbackHeader to Set 0 Binding 1 */
static const uint32_t kSpvFaultFeedback[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x00000015u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0006000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
    0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00040047u, 0x00000003u,
    0x00000006u, 0x00000004u, 0x00050048u, 0x00000004u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u,
    0x00000004u, 0x00000002u, 0x00040047u, 0x00000002u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000002u,
    0x00000021u, 0x00000001u, 0x00020013u, 0x00000005u, 0x00030021u, 0x00000006u, 0x00000005u, 0x00040015u,
    0x00000007u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000007u, 0x00000008u, 0x00000000u, 0x0004002bu,
    0x00000007u, 0x00000009u, 0x00000001u, 0x0004002bu, 0x00000007u, 0x0000000au, 0x00000002u, 0x0004002bu,
    0x00000007u, 0x0000000bu, 0x00000003u, 0x0004002bu, 0x00000007u, 0x0000000cu, 0x00005000u, 0x0004002bu,
    0x00000007u, 0x0000000du, 0x00000040u, 0x0003001du, 0x00000003u, 0x00000007u, 0x0003001eu, 0x00000004u,
    0x00000003u, 0x00040020u, 0x0000000eu, 0x0000000cu, 0x00000004u, 0x0004003bu, 0x0000000eu, 0x00000002u,
    0x0000000cu, 0x00040020u, 0x0000000fu, 0x0000000cu, 0x00000007u, 0x00050036u, 0x00000005u, 0x00000001u,
    0x00000000u, 0x00000006u, 0x000200f8u, 0x00000010u, 0x00060041u, 0x0000000fu, 0x00000011u, 0x00000002u,
    0x00000008u, 0x00000008u, 0x0003003eu, 0x00000011u, 0x00000009u, 0x00060041u, 0x0000000fu, 0x00000012u,
    0x00000002u, 0x00000008u, 0x00000009u, 0x0003003eu, 0x00000012u, 0x0000000au, 0x00060041u, 0x0000000fu,
    0x00000013u, 0x00000002u, 0x00000008u, 0x0000000au, 0x0003003eu, 0x00000013u, 0x0000000cu, 0x00060041u,
    0x0000000fu, 0x00000014u, 0x00000002u, 0x00000008u, 0x0000000bu, 0x0003003eu, 0x00000014u, 0x0000000du,
    0x000100fdu, 0x00010038u,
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

    void read_va(uint64_t va, void *dst, size_t len) {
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

struct FaultTracker {
    int count = 0;
    vulkend_fault_info_t last{};
};

void fault_cb(const vulkend_fault_info_t *f, void *u) {
    auto *ft = static_cast<FaultTracker *>(u);
    ft->count++;
    ft->last = *f;
}

} // namespace

int main() {
    MockMmu mmu;
    FaultTracker ft{};

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.mem_ops.lookup_page = MockMmu::lookup;
    cfg.mem_ctx = &mmu;
    cfg.on_fault = fault_cb;
    cfg.on_fault_user = &ft;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    assert(dev != nullptr);

    /* Dummy Valhall binary 1 (2 instructions, ending with END flow=0xF) */
    uint64_t valhall_add[2] = {0x0000000000000001ULL, (0xFULL << 59) | 1ULL};
    uint64_t valhall_fault[1] = {(0xFULL << 59) | 2ULL};
    uint64_t hash_add = vulkend_hash_code(valhall_add, sizeof(valhall_add));
    uint64_t hash_fault = vulkend_hash_code(valhall_fault, sizeof(valhall_fault));

    assert(vulkend_register_spirv_override(dev, hash_add, kSpvAddFau70,
                                           sizeof(kSpvAddFau70) / sizeof(uint32_t)) == 0);
    assert(vulkend_register_spirv_override(dev, hash_fault, kSpvFaultFeedback,
                                           sizeof(kSpvFaultFeedback) / sizeof(uint32_t)) == 0);

    const uint64_t kBinAddVa = 0x6000010000ULL;
    const uint64_t kSpdAddVa = 0x6000020000ULL;
    const uint64_t kFauVa = 0x6000030000ULL;
    const uint64_t kInVa = 0x6000040000ULL;
    const uint64_t kOutVa = 0x6000050000ULL;
    const uint64_t kTblVa = 0x6000060000ULL;
    const uint64_t kSrdtVa = 0x6000070000ULL;
    const uint64_t kIndVa = 0x6000080000ULL;

    mmu.map_rw(kBinAddVa, valhall_add, sizeof(valhall_add));

    uint32_t spd[8] = {};
    spd[0] = 8u | (1u << 4);
    spd[2] = static_cast<uint32_t>(kBinAddVa);
    spd[3] = static_cast<uint32_t>(kBinAddVa >> 32);
    mmu.map_rw(kSpdAddVa, spd, sizeof(spd));

    uint32_t fau[256] = {};
    fau[70] = 100u; /* FAU Page 1 word 70! */
    mmu.map_rw(kFauVa, fau, sizeof(fau));

    uint32_t in_data[16];
    uint32_t out_data[16] = {};
    for (uint32_t i = 0; i < 16; ++i) in_data[i] = i * 3u;
    mmu.map_rw(kInVa, in_data, sizeof(in_data));
    mmu.map_rw(kOutVa, out_data, sizeof(out_data));

    uint32_t bufs[16] = {};
    bufs[0] = 9u | (1u << 4); bufs[1] = sizeof(in_data);
    bufs[2] = static_cast<uint32_t>(kInVa); bufs[3] = static_cast<uint32_t>(kInVa >> 32);
    bufs[8] = 9u | (1u << 4); bufs[9] = sizeof(out_data);
    bufs[10] = static_cast<uint32_t>(kOutVa); bufs[11] = static_cast<uint32_t>(kOutVa >> 32);
    mmu.map_rw(kTblVa, bufs, sizeof(bufs));

    uint32_t srdt[4] = {};
    srdt[0] = static_cast<uint32_t>(kTblVa);
    srdt[1] = (static_cast<uint32_t>(kTblVa >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[2] = sizeof(bufs);
    mmu.map_rw(kSrdtVa, srdt, sizeof(srdt));

    uint32_t regs[96] = {};
    regs[32] = 16; regs[33] = 1; regs[34] = 1;
    regs[40] = static_cast<uint32_t>(kSpdAddVa);
    regs[41] = static_cast<uint32_t>(kSpdAddVa >> 32);
    regs[44] = static_cast<uint32_t>(kFauVa);
    regs[45] = static_cast<uint32_t>(kFauVa >> 32);
    regs[46] = static_cast<uint32_t>(kSrdtVa);
    regs[47] = static_cast<uint32_t>(kSrdtVa >> 32);
    regs[48] = 128u;
    regs[49] = 1u;

    /* 1. Direct RUN_COMPUTE */
    assert(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) == 0);
    mmu.read_va(kOutVa, out_data, sizeof(out_data));
    for (uint32_t i = 0; i < 16; ++i) {
        assert(out_data[i] == i * 3u + 100u);
    }

    /* 2. RUN_COMPUTE_INDIRECT with updated FAU[70] = 250 */
    fau[70] = 250u;
    mmu.map_rw(kFauVa, fau, sizeof(fau));
    uint32_t ind_wg[3] = {16, 1, 1};
    mmu.map_rw(kIndVa, ind_wg, sizeof(ind_wg));
    regs[32] = static_cast<uint32_t>(kIndVa);
    regs[33] = static_cast<uint32_t>(kIndVa >> 32);
    assert(vulkend_exec_cs_compute(dev, 0, 0x2C, regs, 96) == 0);
    mmu.read_va(kOutVa, out_data, sizeof(out_data));
    for (uint32_t i = 0; i < 16; ++i) {
        assert(out_data[i] == i * 3u + 250u);
    }

    /* 3. PSO cache reuse: 98 more dispatches -> 99 hits, 1 miss */
    regs[32] = 16; regs[33] = 1; regs[34] = 1;
    for (int i = 0; i < 98; ++i) {
        assert(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) == 0);
    }
    vulkend_stats_t stats{};
    vulkend_get_stats(dev, &stats);
    assert(stats.pso_cache_misses == 1u);
    assert(stats.pso_cache_hits == 99u);

    /* 4. Fault Feedback SSBO -> MMU_PERMISSION fault */
    const uint64_t kBinFaultVa = 0x6000090000ULL;
    const uint64_t kSpdFaultVa = 0x60000A0000ULL;
    mmu.map_rw(kBinFaultVa, valhall_fault, sizeof(valhall_fault));
    spd[2] = static_cast<uint32_t>(kBinFaultVa);
    spd[3] = static_cast<uint32_t>(kBinFaultVa >> 32);
    mmu.map_rw(kSpdFaultVa, spd, sizeof(spd));
    regs[40] = static_cast<uint32_t>(kSpdFaultVa);
    regs[41] = static_cast<uint32_t>(kSpdFaultVa >> 32);
    assert(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) != 0);
    assert(ft.count == 1);
    assert(ft.last.kind == VULKEND_FAULT_MMU_PERMISSION);
    assert(ft.last.fault_va == 0x4000005000ULL);

    vulkend_device_destroy(dev);
    std::printf("PASS: test_vulkend_compute (RUN_COMPUTE, INDIRECT, FAU Pg1, PSO cache 99/100, BDA fault)\n");
    return 0;
}

#include "vulkend/vulkend.h"
#include "vulkend_write_watch.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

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

struct ComputeFixture {
    MockMmu mmu;
    struct vulkend_device *dev = nullptr;
    uint32_t regs[96]{};
    uint32_t in_data[16]{};
    uint32_t out_data[16]{};
    uint64_t kFauVa = 0x6000030000ULL;
    uint64_t kOutVa = 0x6000050000ULL;

    void init(bool large_tsd_scratch) {
        vulkend_config_t cfg{};
        cfg.gpu_arch = 11;
        cfg.gpu_id = 0xB8A20000u;
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.mem_ops.lookup_page = MockMmu::lookup;
        cfg.mem_ctx = &mmu;

        dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);

        uint64_t valhall_add[2] = {0x0000000000000001ULL, (0xFULL << 59) | 1ULL};
        uint64_t hash_add = vulkend_hash_code(valhall_add, sizeof(valhall_add));
        CHECK(vulkend_register_spirv_override(dev, hash_add, kSpvAddFau70,
                                              sizeof(kSpvAddFau70) / sizeof(uint32_t)) == 0);

        const uint64_t kBinAddVa = 0x6000010000ULL;
        const uint64_t kSpdAddVa = 0x6000020000ULL;
        const uint64_t kInVa = 0x6000040000ULL;
        const uint64_t kTblVa = 0x6000060000ULL;
        const uint64_t kSrdtVa = 0x6000070000ULL;
        const uint64_t kTsdVa = 0x6000080000ULL;

        mmu.map_rw(kBinAddVa, valhall_add, sizeof(valhall_add));

        uint32_t spd[8]{};
        spd[0] = 8u | (1u << 4);
        spd[2] = static_cast<uint32_t>(kBinAddVa);
        spd[3] = static_cast<uint32_t>(kBinAddVa >> 32);
        mmu.map_rw(kSpdAddVa, spd, sizeof(spd));

        uint32_t fau[256]{};
        fau[70] = 100u;
        mmu.map_rw(kFauVa, fau, sizeof(fau));

        for (uint32_t i = 0; i < 16; ++i) in_data[i] = i * 3u;
        std::memset(out_data, 0, sizeof(out_data));
        mmu.map_rw(kInVa, in_data, sizeof(in_data));
        mmu.map_rw(kOutVa, out_data, sizeof(out_data));

        uint32_t bufs[16]{};
        bufs[0] = 9u | (1u << 4);
        bufs[1] = sizeof(in_data);
        bufs[2] = static_cast<uint32_t>(kInVa);
        bufs[3] = static_cast<uint32_t>(kInVa >> 32);
        bufs[8] = 9u | (1u << 4);
        bufs[9] = sizeof(out_data);
        bufs[10] = static_cast<uint32_t>(kOutVa);
        bufs[11] = static_cast<uint32_t>(kOutVa >> 32);
        mmu.map_rw(kTblVa, bufs, sizeof(bufs));

        uint32_t srdt[4]{};
        srdt[0] = static_cast<uint32_t>(kTblVa);
        srdt[1] = (static_cast<uint32_t>(kTblVa >> 32) & 0xFFFFFFu) | (1u << 24);
        srdt[2] = sizeof(bufs);
        mmu.map_rw(kSrdtVa, srdt, sizeof(srdt));

        /* Thread Storage Descriptor (type 0x05): request 64 KiB TLS + 64 KiB WLS if requested. */
        uint32_t tsd[8]{};
        tsd[0] = 5u;
        if (large_tsd_scratch) {
            /* tls_log2_size = 16 (64 KiB) in word 0 bits [12:8], wls_log2_size = 16 in word 1 bits [4:0] */
            tsd[0] |= (16u << 8);
            tsd[1] = 16u;
        }
        mmu.map_rw(kTsdVa, tsd, sizeof(tsd));

        std::memset(regs, 0, sizeof(regs));
        regs[32] = 16;
        regs[33] = 1;
        regs[34] = 1;
        regs[40] = static_cast<uint32_t>(kSpdAddVa);
        regs[41] = static_cast<uint32_t>(kSpdAddVa >> 32);
        regs[42] = static_cast<uint32_t>(kTsdVa);
        regs[43] = static_cast<uint32_t>(kTsdVa >> 32);
        regs[44] = static_cast<uint32_t>(kFauVa);
        regs[45] = static_cast<uint32_t>(kFauVa >> 32);
        regs[46] = static_cast<uint32_t>(kSrdtVa);
        regs[47] = static_cast<uint32_t>(kSrdtVa >> 32);
        regs[48] = 128u;
        regs[49] = 1u;
    }

    void set_fau70(uint32_t val) {
        uint32_t fau[256]{};
        fau[70] = val;
        mmu.map_rw(kFauVa, fau, sizeof(fau));
    }

    void destroy() {
        if (dev) {
            vulkend_device_destroy(dev);
            dev = nullptr;
        }
    }
};

/* Test 1 (P4.9b): O(1) dirty-slot bitmap & direct slot check parity under concurrent writers. */
static void test_write_watch_o1_bitmap_and_slot() {
    vulkend::rt::WriteWatchManager ww;
    ww.set_mode(vulkend::rt::WriteWatchMode::kMprotect);
    ww.set_enabled(true);

    constexpr size_t kRegions = 32;
    const size_t page_sz = 4096u;
    void *ptrs[kRegions]{};
    uint64_t gens[kRegions]{};
    int32_t slots[kRegions]{};

    for (size_t i = 0; i < kRegions; ++i) {
        ptrs[i] = mmap(nullptr, page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(ptrs[i] != MAP_FAILED);
        static_cast<uint8_t *>(ptrs[i])[0] = static_cast<uint8_t>(i + 1u);
        slots[i] = -1;
        CHECK(ww.arm_region(ptrs[i], page_sz, 10u + i, &gens[i], &slots[i]));
        CHECK(gens[i] != 0u);
        CHECK(slots[i] >= 0);
        CHECK(ww.is_clean_slot(slots[i], ptrs[i], page_sz, gens[i]));
        CHECK(ww.is_clean(ptrs[i], page_sz, gens[i]));
    }

    /* Re-arming an already-armed clean slot must reuse the exact same slot and generation. */
    uint64_t gen_reuse = 0u;
    int32_t slot_reuse = -1;
    CHECK(ww.arm_region(ptrs[0], page_sz, 99u, &gen_reuse, &slot_reuse));
    CHECK(gen_reuse == gens[0]);
    CHECK(slot_reuse == slots[0]);

    /* 4 concurrent writer threads dirty all even-indexed regions while main thread queries odd regions. */
    std::atomic<bool> start{false};
    std::vector<std::thread> writers;
    for (int t = 0; t < 4; ++t) {
        writers.emplace_back([&, t]() {
            while (!start.load(std::memory_order_acquire)) {}
            for (size_t i = static_cast<size_t>(t) * 2u; i < kRegions; i += 8u) {
                static_cast<volatile uint8_t *>(ptrs[i])[0] = 0xA5u;
            }
        });
    }
    start.store(true, std::memory_order_release);
    for (int round = 0; round < 50; ++round) {
        for (size_t i = 1; i < kRegions; i += 2) {
            CHECK(ww.is_clean_slot(slots[i], ptrs[i], page_sz, gens[i]));
            CHECK(ww.is_clean(ptrs[i], page_sz, gens[i]));
        }
    }
    for (auto &th : writers) th.join();

    /* Verify exact parity between is_clean_slot() and bitmap-accelerated is_clean(). */
    for (size_t i = 0; i < kRegions; ++i) {
        const bool expected_clean = (i % 2u) == 1u;
        const bool c_slot = ww.is_clean_slot(slots[i], ptrs[i], page_sz, gens[i]);
        const bool c_scan = ww.is_clean(ptrs[i], page_sz, gens[i]);
        CHECK(c_slot == expected_clean);
        CHECK(c_scan == expected_clean);
    }

    /* Re-arm dirty even regions and verify clean again, then unarm and verify not clean. */
    for (size_t i = 0; i < kRegions; i += 2) {
        uint64_t g2 = 0u;
        int32_t s2 = -1;
        CHECK(ww.arm_region(ptrs[i], page_sz, 200u + i, &g2, &s2));
        CHECK(g2 > gens[i]);
        CHECK(s2 >= 0);
        CHECK(ww.is_clean_slot(s2, ptrs[i], page_sz, g2));
        CHECK(ww.is_clean(ptrs[i], page_sz, g2));
        ww.unarm_region(ptrs[i], page_sz);
        CHECK(!ww.is_clean_slot(s2, ptrs[i], page_sz, g2));
        CHECK(!ww.is_clean(ptrs[i], page_sz, g2));
    }

    for (size_t i = 0; i < kRegions; ++i) {
        ww.unarm_region(ptrs[i], page_sz);
        munmap(ptrs[i], page_sz);
    }
    std::printf("[v148] PASS: P4.9b WriteWatchManager O(1) bitmap & slot parity\n");
}

/* Test 2 (P4.9a): exec_compute skips WLS/TLS arena allocation & memset when uses_wls/uses_tls are false. */
static void test_compute_wls_tls_skip_zero_wraps() {
    auto run_dispatches = [](bool large_tsd_scratch) -> uint64_t {
        ComputeFixture fx;
        fx.init(large_tsd_scratch);
        for (uint32_t i = 1; i <= 50; ++i) {
            fx.set_fau70(i);
            CHECK(vulkend_exec_cs_compute(fx.dev, 0, 0x04, fx.regs, 96) == 0);
        }
        CHECK(vulkend_flush_pending(fx.dev) == 0);
        uint32_t got[16]{};
        fx.mmu.read_va(fx.kOutVa, got, sizeof(got));
        for (uint32_t i = 0; i < 16; ++i) {
            CHECK(got[i] == fx.in_data[i] + 50u);
        }
        vulkend_stats_t stats{};
        vulkend_get_stats(fx.dev, &stats);
        CHECK(stats.pso_cache_misses == 1u);
        CHECK(stats.pso_cache_hits == 49u);
        fx.destroy();
        return stats.arena_alloc_bytes;
    };

    const uint64_t base_bytes = run_dispatches(/*large_tsd_scratch=*/false);
    const uint64_t large_bytes = run_dispatches(/*large_tsd_scratch=*/true);
    /* With P4.9a, 64 KiB WLS + 64 KiB TLS in TSD must allocate 0 extra arena bytes when !uses_wls && !uses_tls. */
    CHECK(large_bytes == base_bytes);
    std::printf("[v148] PASS: P4.9a exec_compute WLS/TLS skip (50 dispatches, base=%llu == large=%llu bytes)\n",
                static_cast<unsigned long long>(base_bytes),
                static_cast<unsigned long long>(large_bytes));
}

/* Test 3 (P2.5 + P2.4): Hybrid spin-poll timeline wait (hit, fallback, disable) + non-blocking timeout=0 poll. */
static void test_timeline_spin_poll_and_nonblocking() {
    auto run_case = [](const char *spin_us_env, uint32_t delay_ms) {
        setenv("VULKEND_TIMELINE_SPIN_US", spin_us_env, 1);
        setenv("VULKEND_BATCH", "1", 1);

        ComputeFixture fx;
        fx.init(/*large_tsd_scratch=*/false);

        /* Warm up pipeline creation on first dispatch. */
        CHECK(vulkend_exec_cs_compute(fx.dev, 0, 0x04, fx.regs, 96) == 0);
        uint64_t tl0 = 0u;
        CHECK(vulkend_submit_async_timeline_fence(fx.dev, &tl0) == 0);
        CHECK(vulkend_wait_timeline_value(fx.dev, tl0, 5000000000ULL) == 0);

        /* Non-blocking poll on a future timeline value must return 1 (timeout) immediately. */
        const uint64_t next_tl = tl0 + 1u;
        CHECK(vulkend_wait_timeline_value(fx.dev, next_tl, 0ULL) == 1);

        /* Background thread submits next batch after delay_ms; main thread waits with spin-poll. */
        std::thread submitter([&]() {
            if (delay_ms > 0u) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            fx.set_fau70(77u);
            CHECK(vulkend_exec_cs_compute(fx.dev, 0, 0x04, fx.regs, 96) == 0);
            uint64_t tl1 = 0u;
            CHECK(vulkend_submit_async_timeline_fence(fx.dev, &tl1) == 0);
            CHECK(tl1 >= next_tl);
        });

        CHECK(vulkend_wait_timeline_value(fx.dev, next_tl, 5000000000ULL) == 0);
        submitter.join();

        /* After completion, non-blocking poll must return 0 immediately (cached in last_completed_tl_). */
        CHECK(vulkend_wait_timeline_value(fx.dev, next_tl, 0ULL) == 0);

        fx.destroy();
    };

    /* Case A: spin budget 50 ms > 50 us signal delay -> exercises spin-poll hit path. */
    run_case("50000", 0u);
    /* Case B: spin budget 10 us < 5 ms signal delay -> exercises spin-poll fallback to vkWaitSemaphores. */
    run_case("10", 5u);
    /* Case C: spin budget 0 -> disables spin-poll cleanly. */
    run_case("0", 1u);
    unsetenv("VULKEND_TIMELINE_SPIN_US");
    unsetenv("VULKEND_BATCH");
    std::printf("[v148] PASS: P2.5/P2.4 hybrid spin-poll timeline wait (hit, fallback, disable, timeout=0)\n");
}

} // namespace

int main() {
    test_write_watch_o1_bitmap_and_slot();
    test_compute_wls_tls_skip_zero_wraps();
    test_timeline_spin_poll_and_nonblocking();
    std::printf("[v148] ALL TESTS PASSED\n");
    return 0;
}

#include "nterp/nterp_control_flow.h"
#include "nterp/nterp_mem.h"
#include "nterp/nterp_scoreboard.h"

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

struct MockLpaeMmu {
    struct Page {
        std::vector<uint8_t> data;
        uint32_t perms;
    };
    std::unordered_map<uint64_t, Page> pages;

    void map(uint64_t va, size_t bytes, uint32_t perms) {
        for (uint64_t off = 0; off < bytes; off += 4096ull) {
            uint64_t vpn = (va + off) >> 12;
            pages[vpn] = {std::vector<uint8_t>(4096u, 0), perms};
        }
    }

    static bool lookup(void* ctx, uint32_t /*as_nr*/, uint64_t vpn, nterp::NterpPageInfo* out) {
        auto* self = static_cast<MockLpaeMmu*>(ctx);
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) {
            *out = {};
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->host_ptr = it->second.data.data();
        out->phys_addr = vpn << 12;
        out->perm_flags = it->second.perms;
        out->valid = true;
        out->fault_level = 0;
        return true;
    }

    nterp::NterpMemOps ops() { return {&MockLpaeMmu::lookup, this}; }
};

static void test_load_store_widths_sext_sublane_and_cross_page() {
    using namespace nterp;
    MockLpaeMmu mmu;
    const uint64_t kBase = 0x10000ull;
    mmu.map(kBase, 8192, NTERP_PERM_READ | NTERP_PERM_WRITE);
    auto ops = mmu.ops();

    NterpWarpState w{};
    w.init(10, 16);
    w.active_mask = 0x0003u; // lanes 0 & 1

    // Write 16-byte pattern straddling the 4 KiB page boundary (0x10FF8..0x11007)
    const uint64_t cross_va = kBase + 4096ull - 8ull;
    uint64_t vas[kNterpMaxLanes] = {cross_va, cross_va + 32ull};

    w.gpr[0][0] = 0x11223344u;
    w.gpr[0][1] = 0x55667788u;
    w.gpr[0][2] = 0x99AABBCCu;
    w.gpr[0][3] = 0xDDEEFF00u;
    w.gpr[1][0] = 0xCAFEBABEu;
    w.gpr[1][1] = 0xDEADBEEFu;
    w.gpr[1][2] = 0x12345678u;
    w.gpr[1][3] = 0x9ABCDEF0u;

    CHECK(nterp_exec_store(w, ops, 0, 0, NterpMemWidth::I128, -1, vas, 0) == NTERP_FAULT_NONE);
    CHECK(nterp_exec_load(w, ops, 0, 10, NterpMemWidth::I128, false, -1, vas, 0) == NTERP_FAULT_NONE);
    for (int r = 0; r < 4; ++r) {
        CHECK(w.gpr[0][10 + r] == w.gpr[0][r]);
        CHECK(w.gpr[1][10 + r] == w.gpr[1][r]);
    }

    // Test i8, i16, i24 sign-extension (sext)
    uint8_t neg_bytes[4] = {0xFEu, 0xFFu, 0x80u, 0x00u}; // i8=-2, i16=-2, i24=0x80FFFE (-8323074)
    CHECK(nterp_mem_write(ops, 0, kBase + 64, neg_bytes, 4) == NTERP_FAULT_NONE);
    uint64_t va_neg[kNterpMaxLanes] = {kBase + 64};
    w.active_mask = 1u;

    CHECK(nterp_exec_load(w, ops, 0, 20, NterpMemWidth::I8, true, -1, va_neg, 0) == NTERP_FAULT_NONE);
    CHECK(w.gpr[0][20] == 0xFFFFFFFEu);
    CHECK(nterp_exec_load(w, ops, 0, 21, NterpMemWidth::I16, true, -1, va_neg, 0) == NTERP_FAULT_NONE);
    CHECK(w.gpr[0][21] == 0xFFFFFFFEu);
    CHECK(nterp_exec_load(w, ops, 0, 22, NterpMemWidth::I24, true, -1, va_neg, 0) == NTERP_FAULT_NONE);
    CHECK(w.gpr[0][22] == 0xFF80FFFEu);

    // Test sub-register lane load/store (NEW-3): b2 preserves bytes 0,1,3; h1 preserves low half
    w.gpr[0][25] = 0x11223344u;
    CHECK(nterp_exec_load(w, ops, 0, 25, NterpMemWidth::I8, false, 2, va_neg, 0) == NTERP_FAULT_NONE);
    CHECK(w.gpr[0][25] == 0x11FE3344u);
    CHECK(nterp_exec_load(w, ops, 0, 25, NterpMemWidth::I16, false, 1, va_neg, 0) == NTERP_FAULT_NONE);
    CHECK(w.gpr[0][25] == 0xFFFE3344u);

    // Helper-lane suppression on STORE: lane 1 discarded (still active as helper in Quad 0)
    w.active_mask = 0x000Fu;
    CHECK(nterp_exec_discard(w, (1u << 1)) == NterpCfStatus::CONTINUE);
    uint32_t sentinel = 0x5A5A5A5Au;
    CHECK(nterp_mem_write(ops, 0, kBase + 128, &sentinel, 4) == NTERP_FAULT_NONE);
    uint64_t va_hlp[kNterpMaxLanes] = {kBase + 124, kBase + 128, kBase + 132, kBase + 136};
    w.gpr[1][30] = 0xBAD0BAD0u;
    CHECK(nterp_exec_store(w, ops, 0, 30, NterpMemWidth::I32, -1, va_hlp, 0) == NTERP_FAULT_NONE);
    uint32_t after = 0;
    CHECK(nterp_mem_read(ops, 0, kBase + 128, &after, 4) == NTERP_FAULT_NONE);
    CHECK(after == sentinel); // Helper lane 1 write was suppressed!

    std::printf("  [OK] LOAD/STORE (i8..i128, cross-page, sext, NEW-3 sub-lane, helper suppression) verified\n");
}

static void test_ld_st_checked_oob() {
    using namespace nterp;
    MockLpaeMmu mmu;
    const uint64_t kBuf = 0x20000ull;
    mmu.map(kBuf, 4096, NTERP_PERM_READ | NTERP_PERM_WRITE);
    auto ops = mmu.ops();

    uint32_t vals[4] = {10, 20, 30, 40};
    CHECK(nterp_mem_write(ops, 0, kBuf, vals, sizeof(vals)) == NTERP_FAULT_NONE);

    NterpWarpState w{};
    w.init(10, 16);
    w.active_mask = 0x000Fu;
    // Lane 0: in-bounds (offset 4 -> 20)
    // Lane 1: negative OOB (-4 -> 0, no fault)
    // Lane 2: partially OOB (offset 14 + 4 > 16 -> 0, no fault)
    // Lane 3: far OOB into unmapped page (offset 0x10000 -> 0, no fault)
    int64_t offs[kNterpMaxLanes] = {4, -4, 14, 0x10000};
    w.gpr[1][5] = 0xFFFFFFFFu;
    w.gpr[2][5] = 0xFFFFFFFFu;
    w.gpr[3][5] = 0xFFFFFFFFu;

    CHECK(nterp_exec_ld_checked(w, ops, 0, 5, NterpMemWidth::I32, false, kBuf, 16, offs) == NTERP_FAULT_NONE);
    CHECK(w.gpr[0][5] == 20u);
    CHECK(w.gpr[1][5] == 0u);
    CHECK(w.gpr[2][5] == 0u);
    CHECK(w.gpr[3][5] == 0u);

    // ST_CHECKED: only lane 0 writes; OOB lanes drop silently without faulting
    for (int i = 0; i < 4; ++i) w.gpr[i][6] = 0x77770000u + i;
    CHECK(nterp_exec_st_checked(w, ops, 0, 6, NterpMemWidth::I32, kBuf, 16, offs) == NTERP_FAULT_NONE);
    uint32_t got = 0;
    CHECK(nterp_mem_read(ops, 0, kBuf + 4, &got, 4) == NTERP_FAULT_NONE);
    CHECK(got == 0x77770000u);

    std::printf("  [OK] LD_CHECKED / ST_CHECKED (NEW-2) robustBufferAccess OOB semantics verified\n");
}

static void test_atomics_acmpxchg_and_wls_tls() {
    using namespace nterp;
    MockLpaeMmu mmu;
    const uint64_t kData = 0x30000ull;
    const uint64_t kRo   = 0x31000ull;
    const uint64_t kWls  = 0x40000ull;
    const uint64_t kTls  = 0x50000ull;
    mmu.map(kData, 4096, NTERP_PERM_READ | NTERP_PERM_WRITE);
    mmu.map(kRo,   4096, NTERP_PERM_READ);
    mmu.map(kWls,  4096, NTERP_PERM_READ | NTERP_PERM_WRITE);
    mmu.map(kTls,  4096, NTERP_PERM_READ | NTERP_PERM_WRITE);
    auto ops = mmu.ops();

    NterpWarpState w{};
    w.init(10, 16);
    w.active_mask = 0x00FFu; // 8 lanes contending on the same counter

    uint64_t addrs[kNterpMaxLanes] = {};
    uint64_t ones[kNterpMaxLanes] = {};
    for (int i = 0; i < 8; ++i) {
        addrs[i] = kData;
        ones[i] = 1ull;
    }
    CHECK(nterp_exec_atomic(w, ops, 0, NterpAtomOp::ADD, false, true, 0, addrs, ones) == NTERP_FAULT_NONE);
    uint32_t cnt = 0;
    CHECK(nterp_mem_read(ops, 0, kData, &cnt, 4) == NTERP_FAULT_NONE);
    CHECK(cnt == 8u);
    for (int i = 0; i < 8; ++i) CHECK(w.gpr[i][0] == static_cast<uint32_t>(i));

    // 64-bit ACMPXCHG (BUG-007): lane 0 compares 0x1122334455667788 (matches -> swaps to 0xAABB...),
    // lane 1 compares wrong value (mismatches -> leaves 0xAABB... untouched, returns old)
    uint64_t init64 = 0x1122334455667788ull;
    uint64_t swap64 = 0xAABBCCDDEEFF0011ull;
    CHECK(nterp_mem_write(ops, 0, kData + 16, &init64, 8) == NTERP_FAULT_NONE);
    w.active_mask = 0x0003u;
    uint64_t a64[kNterpMaxLanes]   = {kData + 16, kData + 16};
    uint64_t cmp64[kNterpMaxLanes] = {init64, 0x9999999999999999ull};
    uint64_t swp64[kNterpMaxLanes] = {swap64, 0xDEADDEADDEADDEADull};
    CHECK(nterp_exec_atomic(w, ops, 0, NterpAtomOp::CMPXCHG, true, true, 4, a64, swp64, cmp64) == NTERP_FAULT_NONE);
    uint64_t final64 = 0;
    CHECK(nterp_mem_read(ops, 0, kData + 16, &final64, 8) == NTERP_FAULT_NONE);
    CHECK(final64 == swap64);
    uint64_t old0 = static_cast<uint64_t>(w.gpr[0][4]) | (static_cast<uint64_t>(w.gpr[0][5]) << 32);
    uint64_t old1 = static_cast<uint64_t>(w.gpr[1][4]) | (static_cast<uint64_t>(w.gpr[1][5]) << 32);
    CHECK(old0 == init64 && old1 == swap64);

    // Atomic on RO page must trap with NTERP_FAULT_MMU_PERMISSION (AS_FAULTSTATUS = 0x2C8|lvl)
    NterpMemFaultInfo fi{};
    uint64_t a_ro[kNterpMaxLanes] = {kRo};
    w.active_mask = 1u;
    CHECK(nterp_exec_atomic(w, ops, 0, NterpAtomOp::ADD, false, false, 0, a_ro, ones, nullptr, &fi)
          == NTERP_FAULT_MMU_PERMISSION);
    CHECK(fi.fault == NTERP_FAULT_MMU_PERMISSION && fi.fault_va == kRo && (fi.as_faultstatus & 0x3F8u) == 0x2C8u);

    // Unmapped page must trap with NTERP_FAULT_MMU_TRANSLATION (AS_FAULTSTATUS = 0x1C3)
    uint32_t dummy = 0;
    CHECK(nterp_mem_read(ops, 0, 0x999000ull, &dummy, 4, &fi) == NTERP_FAULT_MMU_TRANSLATION);
    CHECK(fi.as_faultstatus == 0x1C3u && fi.fault_va == 0x999000ull);

    // WLS/TLS binding & per-lane TLS isolation
    w.active_mask = 0x000Fu;
    nterp_bind_wls_tls(w, kWls, kTls);
    CHECK(w.specials.workgroup_local_pointer == kWls);
    CHECK(w.specials.thread_local_pointer == kTls);
    uint64_t tls_vas[kNterpMaxLanes] = {};
    for (uint8_t lane = 0; lane < 4; ++lane) {
        tls_vas[lane] = nterp_tls_lane_va(w, lane, 64, 8);
        w.gpr[lane][12] = 0xF000u + lane;
    }
    CHECK(nterp_exec_store(w, ops, 0, 12, NterpMemWidth::I32, -1, tls_vas, 0) == NTERP_FAULT_NONE);
    CHECK(nterp_exec_load(w, ops, 0, 13, NterpMemWidth::I32, false, -1, tls_vas, 0) == NTERP_FAULT_NONE);
    for (uint8_t lane = 0; lane < 4; ++lane) CHECK(w.gpr[lane][13] == 0xF000u + lane);

    std::printf("  [OK] 32/64-bit ATOM, ACMPXCHG (BUG-007), LPAE MMU_IRQ faults, and WLS/TLS verified\n");
}

static void test_scoreboard_hazards_and_20seed_reorder_fuzz() {
    using namespace nterp;
    NterpWarpState w{};
    w.init(10, 16);
    NterpScoreboard sb{};
    sb.reset(0);

    // Issue async load on slot 0 writing r4, reading r2 (address)
    CHECK(sb.issue(w, 0, {(1ull << 2), (1ull << 4), 0x100, nullptr}));
    CHECK(sb.pending_mask() == 0x01u && w.scoreboard_pending == 0x01u);

    // RAW hazard: consumer reads r4 before WAIT(slot 0)
    auto st = sb.check_hazard((1ull << 4), (1ull << 5), 0x108);
    CHECK(!st.ok && st.hazard == NterpHazardKind::RAW && st.slot == 0 && st.reg == 4 && st.producer_pc == 0x100);

    // WAR hazard: consumer overwrites r2 before WAIT(slot 0)
    st = sb.check_hazard(0, (1ull << 2), 0x110);
    CHECK(!st.ok && st.hazard == NterpHazardKind::WAR && st.slot == 0 && st.reg == 2);

    // WAW hazard: consumer writes r4 before WAIT(slot 0)
    st = sb.check_hazard(0, (1ull << 4), 0x118);
    CHECK(!st.ok && st.hazard == NterpHazardKind::WAW && st.slot == 0 && st.reg == 4);

    // Unrelated register r8 has no hazard
    CHECK(sb.check_hazard((1ull << 8), (1ull << 9), 0x120).ok);

    // WAIT(slot 0) retires the op and clears hazards
    sb.wait(w, 0x01u);
    CHECK(sb.pending_mask() == 0 && w.scoreboard_pending == 0);
    CHECK(sb.check_hazard((1ull << 4), (1ull << 2), 0x128).ok);

    // 20-seed deterministic cross-slot reorder fuzz:
    // Issue 2 FIFO ops per slot across 4 slots (0..3); verify:
    //  (a) within every single slot, op 0 ALWAYS retires before op 1 (Valhall per-slot FIFO invariant)
    //  (b) across 20 seeds, multiple distinct cross-slot retirement orders are exercised
    uint64_t first_sig = 0;
    uint32_t distinct_orders = 0;
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        sb.reset(seed * 0x9E3779B97F4A7C15ULL);
        std::vector<uint32_t> order;
        for (uint8_t s = 0; s < 4; ++s) {
            for (uint32_t seq = 0; seq < 2; ++seq) {
                uint32_t tag = (static_cast<uint32_t>(s) << 4) | seq;
                CHECK(sb.issue(w, s, {0, (1ull << (s * 2 + seq)), 0x200 + tag,
                                      [&order, tag]() { order.push_back(tag); }}));
            }
        }
        sb.wait(w, 0x0Fu);
        CHECK(order.size() == 8u && sb.pending_mask() == 0);

        // Verify per-slot FIFO invariant
        uint32_t seen_seq[4] = {};
        uint64_t sig = 14695981039346656037ULL;
        for (uint32_t tag : order) {
            uint32_t s = tag >> 4;
            uint32_t seq = tag & 0xFu;
            CHECK(seq == seen_seq[s]);
            seen_seq[s]++;
            sig = (sig ^ tag) * 1099511628211ULL;
        }
        if (seed == 1) first_sig = sig;
        else if (sig != first_sig) ++distinct_orders;
    }
    CHECK(distinct_orders >= 10u);

    std::printf("  [OK] 8-slot scoreboard RAW/WAR/WAW hazards & 20-seed reorder fuzz verified (distinct=%u/19)\n",
                distinct_orders);
}

static void test_tsd_local_storage_decode_v175() {
    // Valhall TSD local storage decoding (PanVK & ARM DDK r54p3):
    // Mode 1 (Packed): VA = ((w3[15:0] << 32) | w2) << 8; stride = 16 << w0[4:0].
    {
        const uint32_t tsd_panvk[8] = {0x00000002u, 0x0000001fu, 0xfffb9c20u, 0x1000007fu,
                                       0x12345678u, 0x0000000au, 0u, 0u};
        uint64_t tls_base = 0, wls_base = 0;
        uint32_t tls_stride = 0;
        nterp::nterp_decode_tsd_local_storage(tsd_panvk, &tls_base, &tls_stride, &wls_base);
        CHECK(tls_base == 0x7ffffb9c2000ULL);
        CHECK(tls_stride == 64u);
        CHECK(wls_base == 0x0000000a12345678ULL);
    }
    {
        const uint32_t tsd_ddk[8] = {0x00000003u, 0x0000001fu, 0xffffe040u, 0x1000000eu,
                                     0u, 0u, 0u, 0u};
        uint64_t tls_base = 0;
        uint32_t tls_stride = 0;
        nterp::nterp_decode_tsd_local_storage(tsd_ddk, &tls_base, &tls_stride, nullptr);
        CHECK(tls_base == 0xeffffe04000ULL);
        CHECK(tls_stride == 128u);
    }
    {
        const uint32_t tsd_flat[8] = {0x00000000u, 0u, 0x10000000u, 0x00000001u, 0u, 0u, 0u, 0u};
        uint64_t tls_base = 0;
        uint32_t tls_stride = 99u;
        nterp::nterp_decode_tsd_local_storage(tsd_flat, &tls_base, &tls_stride, nullptr);
        CHECK(tls_base == 0x0000000110000000ULL);
        CHECK(tls_stride == 0u);
    }
    {
        const uint32_t tsd_bad[8] = {0x00000004u, 0u, 0x10000000u, 0x20000001u, 0u, 0u, 0u, 0u};
        uint64_t tls_base = 1u;
        uint32_t tls_stride = 0u;
        nterp::nterp_decode_tsd_local_storage(tsd_bad, &tls_base, &tls_stride, nullptr);
        CHECK(tls_base == 0ULL);
        CHECK(tls_stride == 256u);
    }
    std::printf("  [OK] v175 TSD Packed/Flat/Invalid base & 16<<tls_size stride verified\n");
}

int main() {
    test_load_store_widths_sext_sublane_and_cross_page();
    test_ld_st_checked_oob();
    test_atomics_acmpxchg_and_wls_tls();
    test_scoreboard_hazards_and_20seed_reorder_fuzz();
    test_tsd_local_storage_decode_v175();
    std::printf("[PASS] test_nterp_mem_scoreboard\n");
    return 0;
}

#include "vulkend/vulkend.h"
#include "vulkend/vulkend_faults.h"
#include "vulkend/vulkend_mem.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

struct MockPage {
    std::vector<uint8_t> data = std::vector<uint8_t>(4096u, 0);
    uint64_t phys_addr = 0;
    uint32_t perm_flags = 0;
    bool valid = true;
};

struct MockMmu {
    std::unordered_map<uint64_t, MockPage> pages; /* key: (as_nr << 40) | vpn */

    static uint64_t key(uint32_t as_nr, uint64_t vpn) {
        return (static_cast<uint64_t>(as_nr) << 40) | vpn;
    }

    void map(uint32_t as_nr, uint64_t gpu_va, uint64_t phys, uint32_t perms) {
        MockPage p{};
        p.phys_addr = phys & ~4095ULL;
        p.perm_flags = perms;
        p.valid = true;
        pages[key(as_nr, gpu_va >> 12)] = std::move(p);
    }

    static bool lookup(void *ctx, uint32_t as_nr, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<MockMmu *>(ctx);
        auto it = self->pages.find(key(as_nr, vpn));
        if (it == self->pages.end() || !it->second.valid) {
            out->valid = false;
            out->fault_level = 3;
            out->host_ptr = nullptr;
            return false;
        }
        out->valid = true;
        out->host_ptr = it->second.data.data();
        out->phys_addr = it->second.phys_addr;
        out->perm_flags = it->second.perm_flags;
        out->cache_attr = 1;
        out->fault_level = 0;
        return true;
    }
};

struct RecordedFault {
    int count = 0;
    vulkend_fault_info_t last{};
};

void record_fault(const vulkend_fault_info_t *fault, void *user) {
    auto *rf = static_cast<RecordedFault *>(user);
    rf->count++;
    rf->last = *fault;
}

} // namespace

int main() {
    MockMmu mmu;
    vulkend_mem_ops_t ops{};
    ops.lookup_page = MockMmu::lookup;

    struct vulkend_mem *mem = vulkend_mem_create(&ops, &mmu);
    assert(mem != nullptr);

    RecordedFault rf{};
    vulkend_mem_set_fault_cb(mem, record_fault, &rf);

    /* Non-SAME_VA cross-page buffer: GPU VA 0x40_0001_0FF0 spans pages 0x4000010 and 0x4000011 */
    mmu.map(1, 0x4000010000ULL, 0x80000000ULL, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    mmu.map(1, 0x4000011000ULL, 0x90005000ULL, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);

    uint8_t tx[64];
    uint8_t rx[64] = {};
    for (uint8_t i = 0; i < 64; ++i) tx[i] = static_cast<uint8_t>(i ^ 0xA5u);

    assert(vulkend_mem_write(mem, 1, 0x4000010FF0ULL, tx, sizeof(tx)).ok);
    assert(vulkend_mem_read(mem, 1, 0x4000010FF0ULL, rx, sizeof(rx), VULKEND_ACCESS_READ).ok);
    assert(std::memcmp(tx, rx, sizeof(tx)) == 0);
    assert(rf.count == 0);

    /* Unmapped page -> TRANSLATION_FAULT_L3 (0xC3 | (READ<<8) = 0x1C3) */
    vulkend_mem_status_t st =
        vulkend_mem_read(mem, 1, 0x4000099000ULL, rx, 16, VULKEND_ACCESS_READ);
    assert(!st.ok);
    assert(st.fault_kind == VULKEND_FAULT_MMU_TRANSLATION);
    assert(rf.count == 1);
    assert(rf.last.as_faultstatus == 0x1C3u);
    assert(rf.last.fault_va == 0x4000099000ULL);

    /* RO page write -> PERMISSION_FAULT_L3 (0xC8|3 | (WRITE<<8) = 0x2CB) */
    mmu.map(1, 0x4000050000ULL, 0xA0000000ULL, VULKEND_ACCESS_READ);
    st = vulkend_mem_write(mem, 1, 0x4000050010ULL, tx, 4);
    assert(!st.ok);
    assert(st.fault_kind == VULKEND_FAULT_MMU_PERMISSION);
    assert(rf.count == 2);
    assert(rf.last.as_faultstatus == 0x2CBu);
    assert(rf.last.fault_va == 0x4000050010ULL);

    /* XN page exec -> PERMISSION_FAULT_L3 (0xC8|3 | (EXEC<<8) = 0x3CB) */
    st = vulkend_mem_read(mem, 1, 0x4000050000ULL, rx, 8, VULKEND_ACCESS_EXEC);
    assert(!st.ok);
    assert(st.fault_kind == VULKEND_FAULT_MMU_PERMISSION);
    assert(rf.count == 3);
    assert(rf.last.as_faultstatus == 0x3CBu);

    /* 2-level BDA radix table registration, translation, and RO write fault */
    assert(vulkend_mem_bda_register(mem, 1, 0x4000050000ULL, 4096,
                                    0xDEAD00001000ULL, VULKEND_ACCESS_READ));
    uint64_t host_bda = 0;
    assert(vulkend_mem_bda_translate(mem, 1, 0x4000050120ULL, VULKEND_ACCESS_READ,
                                     &host_bda, &st));
    assert(host_bda == 0xDEAD00001120ULL);

    assert(!vulkend_mem_bda_translate(mem, 1, 0x4000050120ULL, VULKEND_ACCESS_WRITE,
                                      &host_bda, &st));
    assert(st.fault_kind == VULKEND_FAULT_MMU_PERMISSION);
    assert(rf.count == 4);
    assert(rf.last.as_faultstatus == 0x2CBu);

    auto check_eq = [](uint32_t got, uint32_t exp, const char *label) {
        if (got != exp) {
            std::fprintf(stderr, "FAIL %s: got=0x%x expected=0x%x\n", label, got, exp);
            std::abort();
        }
    };
    check_eq(vulkend_encode_as_faultstatus(VULKEND_FAULT_TILER_OOM, 0, VULKEND_FAULT_ACCESS_WRITE),
             0x260u, "TILER_OOM");
    check_eq(vulkend_encode_as_faultstatus(VULKEND_FAULT_CS_INVALID, 0, VULKEND_FAULT_ACCESS_READ),
             0x149u, "CS_INVALID");
    check_eq(vulkend_encode_as_faultstatus(VULKEND_FAULT_GPU_INTERNAL, 0, static_cast<vulkend_fault_access_t>(0)),
             0x068u, "GPU_INTERNAL");
    check_eq(vulkend_encode_as_faultstatus(VULKEND_FAULT_DATA_INVALID, 0, VULKEND_FAULT_ACCESS_READ),
             0x158u, "DATA_INVALID");
    check_eq(vulkend_encode_as_faultstatus(VULKEND_FAULT_INSTR_INVALID_ENC, 0, VULKEND_FAULT_ACCESS_EXEC),
             0x350u, "INSTR_INVALID_ENC");

    /* Workstream 4B: 4,096-slot (64 KiB) open-addressed 48-bit BDA hash table aliasing test */
    const uint64_t va_alias_a = 0x0000A50012340000ULL;
    const uint64_t va_alias_b = 0x00005A0012340000ULL;
    const uint64_t bda_a = 0x00007F1100010000ULL;
    const uint64_t bda_b = 0x00007F2200020000ULL;
    if (!vulkend_mem_bda_register(mem, 1, va_alias_a, 8192u, bda_a,
                                  VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE) ||
        !vulkend_mem_bda_register(mem, 1, va_alias_b, 4096u, bda_b,
                                  VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) {
        std::fprintf(stderr, "FAIL: 48-bit BDA sparse register failed\n");
        std::abort();
    }

    std::vector<vulkend_bda_hash_slot_t> bda_tbl(VULKEND_BDA_HASH_SLOTS);
    const uint32_t populated = vulkend_mem_bda_fill_hash_table(mem, 1, bda_tbl.data(),
                                                               VULKEND_BDA_HASH_SLOTS);
    if (populated < 4u) {
        std::fprintf(stderr, "FAIL: expected >=4 BDA hash entries, got %u\n", populated);
        std::abort();
    }

    auto check_u64 = [](uint64_t got, uint64_t exp, const char *label) {
        if (got != exp) {
            std::fprintf(stderr, "FAIL %s: got=0x%llx expected=0x%llx\n", label,
                         (unsigned long long)got, (unsigned long long)exp);
            std::abort();
        }
    };
    check_u64(vulkend_mem_bda_lookup_hash_table(bda_tbl.data(), VULKEND_BDA_HASH_SLOTS,
                                                va_alias_a + 0x124u),
              bda_a + 0x124u, "48-bit alias A page 0");
    check_u64(vulkend_mem_bda_lookup_hash_table(bda_tbl.data(), VULKEND_BDA_HASH_SLOTS,
                                                va_alias_a + 0x1340u),
              bda_a + 0x1340u, "48-bit alias A page 1");
    check_u64(vulkend_mem_bda_lookup_hash_table(bda_tbl.data(), VULKEND_BDA_HASH_SLOTS,
                                                va_alias_b + 0x124u),
              bda_b + 0x124u, "48-bit alias B (distinct upper 16 bits)");
    check_u64(vulkend_mem_bda_lookup_hash_table(bda_tbl.data(), VULKEND_BDA_HASH_SLOTS,
                                                0x0000DEADBEEF0040ULL),
              0ULL, "unmapped 48-bit VA returns 0");

    /* Verify 16,384-slot BDA hash capacity (>4,096 pages = 24 MiB) and graceful overflow handling. */
    static_assert(VULKEND_BDA_HASH_SLOTS == 16384u, "expected 16,384 BDA hash slots");
    constexpr uint32_t kStressPages = 6000u;
    const uint64_t kStressVaBase = 0x0000200000000000ULL;
    const uint64_t kStressBdaBase = 0x0000000800000000ULL;
    if (!vulkend_mem_bda_register(mem, 2, kStressVaBase,
                                  static_cast<size_t>(kStressPages) * 4096u,
                                  kStressBdaBase,
                                  VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) {
        std::fprintf(stderr, "FAIL: 6,000-page BDA register failed\n");
        std::abort();
    }
    const uint32_t stress_pop = vulkend_mem_bda_fill_hash_table(mem, 2, bda_tbl.data(),
                                                                VULKEND_BDA_HASH_SLOTS);
    if (stress_pop != kStressPages) {
        std::fprintf(stderr, "FAIL: expected %u BDA hash entries, got %u\n", kStressPages, stress_pop);
        std::abort();
    }
    for (uint32_t pg = 0u; pg < kStressPages; pg += 37u) {
        const uint64_t off = static_cast<uint64_t>(pg) * 4096u + 0x200u;
        check_u64(vulkend_mem_bda_lookup_hash_table(bda_tbl.data(), VULKEND_BDA_HASH_SLOTS,
                                                    kStressVaBase + off),
                  kStressBdaBase + off, "16K BDA hash stress lookup");
    }
    /* Small 16-slot table must fill 16 entries and drop excess cleanly without hanging. */
    std::vector<vulkend_bda_hash_slot_t> tiny_tbl(16u);
    const uint32_t tiny_pop = vulkend_mem_bda_fill_hash_table(mem, 2, tiny_tbl.data(), 16u);
    if (tiny_pop != 16u) {
        std::fprintf(stderr, "FAIL: expected 16 filled entries on tiny overflow table, got %u\n", tiny_pop);
        std::abort();
    }

    /* Silent BDA probe: must return false without invoking fault_cb on unmapped VA, and true on mapped VA. */
    const uint32_t faults_before_probe = rf.count;
    uint64_t probed_bda = 0xDEADBEEFULL;
    if (vulkend_mem_bda_probe(mem, 2, 0x00007F0099990000ULL, VULKEND_ACCESS_READ, &probed_bda)) {
        std::fprintf(stderr, "FAIL: vulkend_mem_bda_probe unexpectedly succeeded on unmapped VA\n");
        std::abort();
    }
    if (rf.count != faults_before_probe || probed_bda != 0ULL) {
        std::fprintf(stderr, "FAIL: vulkend_mem_bda_probe triggered fault_cb (delta=%u) or non-zero out (0x%llx)\n",
                     rf.count - faults_before_probe, static_cast<unsigned long long>(probed_bda));
        std::abort();
    }
    if (!vulkend_mem_bda_probe(mem, 2, kStressVaBase, VULKEND_ACCESS_READ, &probed_bda) ||
        probed_bda != kStressBdaBase) {
        std::fprintf(stderr, "FAIL: vulkend_mem_bda_probe missed registered VA (got 0x%llx)\n",
                     static_cast<unsigned long long>(probed_bda));
        std::abort();
    }
    if (rf.count != faults_before_probe) {
        std::fprintf(stderr, "FAIL: vulkend_mem_bda_probe hit altered fault count\n");
        std::abort();
    }

    /* v234 S4C.2: Range-based BDA probe_run (O(1) 4 MiB L2 jump, arena exclusion,
     * perm boundary, clear_va_range readable_count consistency) & is_contig_registered. */
    {
        constexpr uint32_t kRunAs = 7u;
        constexpr uint64_t kRunVa = 0x0000500000000000ULL;
        constexpr uint64_t kRunBda = 0x0000008000000000ULL;
        constexpr size_t kTwoL2Plus = (2u * 1024u + 17u) * 4096u; /* 8 MiB + 68 KiB */
        if (!vulkend_mem_bda_register(mem, kRunAs, kRunVa, kTwoL2Plus, kRunBda,
                                      VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) {
            std::fprintf(stderr, "FAIL: v234 BDA register failed\n");
            std::abort();
        }
        uint64_t first_bda = 0ULL;
        size_t got_run = vulkend_mem_bda_probe_run(
            mem, kRunAs, kRunVa, 16u * 1024u * 1024u, VULKEND_ACCESS_READ, 0ULL, 0ULL, &first_bda);
        if (got_run != kTwoL2Plus || first_bda != kRunBda) {
            std::fprintf(stderr, "FAIL: v234 probe_run expected %zu got %zu (bda=0x%llx)\n",
                         kTwoL2Plus, got_run, static_cast<unsigned long long>(first_bda));
            std::abort();
        }
        if (!vulkend_mem_bda_is_contig_registered(
                mem, kRunAs, kRunVa, kTwoL2Plus, kRunBda,
                VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) {
            std::fprintf(stderr, "FAIL: v234 is_contig_registered missed full range\n");
            std::abort();
        }
        /* Arena exclusion stops right before excluded BDA page. */
        const uint64_t excl_lo = kRunBda + 4096ULL * 10u;
        const uint64_t excl_hi = excl_lo + 4096ULL * 4u;
        got_run = vulkend_mem_bda_probe_run(
            mem, kRunAs, kRunVa, kTwoL2Plus, VULKEND_ACCESS_READ, excl_lo, excl_hi, nullptr);
        if (got_run != 4096u * 10u) {
            std::fprintf(stderr, "FAIL: v234 probe_run arena exclusion expected 40960 got %zu\n", got_run);
            std::abort();
        }
        /* Clear one page inside L2 #0 and verify readable_count prevents false O(1) 4 MiB jump. */
        vulkend_mem_bda_clear_va_range(mem, kRunAs, kRunVa + 4096ULL * 500u, 4096u);
        got_run = vulkend_mem_bda_probe_run(
            mem, kRunAs, kRunVa, kTwoL2Plus, VULKEND_ACCESS_READ, 0ULL, 0ULL, nullptr);
        if (got_run != 4096u * 500u) {
            std::fprintf(stderr, "FAIL: v234 probe_run post-clear expected %u got %zu\n",
                         4096u * 500u, got_run);
            std::abort();
        }
        if (vulkend_mem_bda_is_contig_registered(
                mem, kRunAs, kRunVa, kTwoL2Plus, kRunBda, VULKEND_ACCESS_READ)) {
            std::fprintf(stderr, "FAIL: v234 is_contig_registered false-positive after clear\n");
            std::abort();
        }
        vulkend_mem_bda_clear_as(mem, kRunAs);
    }

    /* Phase 2A.2: >128 MiB (144 MiB = 36,864 pages across 36 scattered 4 MiB L2 chunks)
     * 2-level GPU radix page table + 3-level 64-bit BDA linked-list pointer chasing. */
    constexpr uint32_t kNumChunks = 36u;
    constexpr uint32_t kPagesPerChunk = VULKEND_BDA_RADIX_L2_ENTRIES; /* 1024 pages = 4 MiB */
    constexpr uint32_t kTotalPages = kNumChunks * kPagesPerChunk;      /* 36,864 pages = 144 MiB */
    for (uint32_t c = 0u; c < kNumChunks; ++c) {
        const uint64_t chunk_va = 0x0000300000000000ULL + static_cast<uint64_t>(c) * 0x0000000040000000ULL;
        const uint64_t chunk_bda = 0x0000001000000000ULL + static_cast<uint64_t>(c) * 0x0000000001000000ULL;
        if (!vulkend_mem_bda_register(mem, 3, chunk_va,
                                      static_cast<size_t>(kPagesPerChunk) * 4096u,
                                      chunk_bda,
                                      VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) {
            std::fprintf(stderr, "FAIL: 144 MiB scattered chunk %u BDA register failed\n", c);
            std::abort();
        }
    }

    struct L2Slab {
        std::vector<std::vector<uint64_t>> leaves;
    } l2_slab;
    auto alloc_l2 = [](void *ctx, size_t bytes, void **out_cpu_ptr, uint64_t *out_host_bda) -> bool {
        auto *slab = static_cast<L2Slab *>(ctx);
        slab->leaves.emplace_back(bytes / sizeof(uint64_t), 0ULL);
        uint64_t *ptr = slab->leaves.back().data();
        *out_cpu_ptr = ptr;
        *out_host_bda = reinterpret_cast<uintptr_t>(ptr);
        return true;
    };
    auto bda_to_cpu = [](void *, uint64_t bda) -> const uint64_t * {
        return reinterpret_cast<const uint64_t *>(static_cast<uintptr_t>(bda));
    };

    std::vector<vulkend_bda_hash_slot_t> radix_l1(VULKEND_BDA_HASH_SLOTS);
    uint32_t radix_l2_tables = 0u;
    uint32_t radix_overflow = 0u;
    const uint32_t radix_pages = vulkend_mem_bda_fill_radix_l1(
        mem, 3, radix_l1.data(), VULKEND_BDA_HASH_SLOTS, alloc_l2, &l2_slab,
        &radix_l2_tables, &radix_overflow);
    if (radix_overflow != 0u || radix_pages != kTotalPages || radix_l2_tables != kNumChunks ||
        l2_slab.leaves.size() != kNumChunks) {
        std::fprintf(stderr, "FAIL: 2-level radix build pages=%u l2=%u leaves=%zu overflow=%u\n",
                     radix_pages, radix_l2_tables, l2_slab.leaves.size(), radix_overflow);
        std::abort();
    }
    for (uint32_t c = 0u; c < kNumChunks; ++c) {
        const uint64_t chunk_va = 0x0000300000000000ULL + static_cast<uint64_t>(c) * 0x0000000040000000ULL;
        const uint64_t chunk_bda = 0x0000001000000000ULL + static_cast<uint64_t>(c) * 0x0000000001000000ULL;
        for (uint32_t pg = 0u; pg < kPagesPerChunk; pg += 113u) {
            const uint64_t off = static_cast<uint64_t>(pg) * 4096u + 0x380u;
            check_u64(vulkend_mem_bda_lookup_radix_l1(radix_l1.data(), VULKEND_BDA_HASH_SLOTS,
                                                      bda_to_cpu, nullptr, chunk_va + off),
                      chunk_bda + off, "144 MiB 2-level radix lookup");
        }
    }
    check_u64(vulkend_mem_bda_lookup_radix_l1(radix_l1.data(), VULKEND_BDA_HASH_SLOTS,
                                              bda_to_cpu, nullptr, 0x0000300000400000ULL),
              0ULL, "144 MiB 2-level radix unmapped gap returns 0");

    /* 3-level linked-list pointer chasing across scattered 4 MiB L2 chunks (AS 4). */
    struct ListNode {
        uint64_t next_va;
        uint32_t payload;
        uint32_t pad;
    };
    ListNode nodes[4] = {};
    const uint64_t node_vas[4] = {
        0x0000410000000000ULL,
        0x0000410018000000ULL,
        0x0000410052000000ULL,
        0x000041009C000000ULL,
    };
    nodes[0] = {node_vas[1], 11u, 0u};
    nodes[1] = {node_vas[2], 22u, 0u};
    nodes[2] = {node_vas[3], 33u, 0u};
    nodes[3] = {0ULL, 44u, 0u};
    for (int i = 0; i < 4; ++i) {
        if (!vulkend_mem_bda_register(mem, 4, node_vas[i], 4096u,
                                      reinterpret_cast<uintptr_t>(&nodes[i]),
                                      VULKEND_ACCESS_READ)) {
            std::fprintf(stderr, "FAIL: linked-list node %d BDA register failed\n", i);
            std::abort();
        }
    }
    L2Slab list_slab;
    uint32_t list_l2_tables = 0u;
    uint32_t list_overflow = 0u;
    const uint32_t list_pages = vulkend_mem_bda_fill_radix_l1(
        mem, 4, radix_l1.data(), VULKEND_BDA_HASH_SLOTS, alloc_l2, &list_slab,
        &list_l2_tables, &list_overflow);
    if (list_overflow != 0u || list_pages != 4u || list_l2_tables != 4u) {
        std::fprintf(stderr, "FAIL: linked-list radix build pages=%u l2=%u overflow=%u\n",
                     list_pages, list_l2_tables, list_overflow);
        std::abort();
    }
    uint64_t cur_va = node_vas[0];
    uint32_t sum = 0u;
    int hops = 0;
    while (cur_va != 0ULL && hops < 8) {
        const uint64_t host_bda = vulkend_mem_bda_lookup_radix_l1(
            radix_l1.data(), VULKEND_BDA_HASH_SLOTS, bda_to_cpu, nullptr, cur_va);
        if (host_bda == 0ULL) {
            std::fprintf(stderr, "FAIL: linked-list hop %d failed radix translation\n", hops);
            std::abort();
        }
        const auto *n = reinterpret_cast<const ListNode *>(static_cast<uintptr_t>(host_bda));
        sum += n->payload;
        cur_va = n->next_va;
        hops++;
    }
    if (hops != 4 || sum != 110u) {
        std::fprintf(stderr, "FAIL: 3-level linked-list chase hops=%d sum=%u (expected 4, 110)\n",
                     hops, sum);
        std::abort();
    }
    (void)kTotalPages;

    vulkend_mem_destroy(mem);
    std::printf("PASS: test_vulkend_mem_faults (cross-page LPAE, RO/XN/BDA faults, 16K 48-bit BDA hash)\n");
    return 0;
}

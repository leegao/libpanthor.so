#include "vulkend_csf_internal.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <unordered_map>

namespace {

constexpr uint64_t kPageSize = 4096ULL;
constexpr uint64_t kPageMask = kPageSize - 1ULL;
constexpr uint64_t kL1Bits = 10ULL;
constexpr uint64_t kL1Mask = (1ULL << kL1Bits) - 1ULL;

struct BdaL2Table {
    static constexpr size_t kL2Entries = 1u << kL1Bits;
    static constexpr size_t kWritableWords = kL2Entries / 64u;
    /* v209: Flat 8 KiB host_bdas array matches the exact GPU L2 page-table layout
     * (0 == unmapped), turning fill_radix_l1 into a single memcpy and eliminating
     * per-page std::unordered_map heap allocations and pointer chasing. */
    uint64_t host_bdas[kL2Entries] = {};
    uint32_t perm_flags[kL2Entries] = {};
    uint64_t writable_bits[kWritableWords] = {};
    uint32_t valid_count = 0u;
    uint32_t readable_count = 0u;
    uint32_t writable_count = 0u;

    int32_t set_writable(uint64_t l2_idx, bool writable) {
        const uint64_t word = l2_idx >> 6;
        const uint64_t bit = 1ULL << (l2_idx & 63u);
        const bool was = (writable_bits[word] & bit) != 0ULL;
        if (writable && !was) {
            writable_bits[word] |= bit;
            ++writable_count;
            return 1;
        }
        if (!writable && was) {
            writable_bits[word] &= ~bit;
            --writable_count;
            return -1;
        }
        return 0;
    }

    bool has_writable_in_range(uint64_t lo_idx, uint64_t hi_idx) const {
        if (writable_count == 0u || lo_idx > hi_idx) return false;
        const uint64_t lo_word = lo_idx >> 6;
        const uint64_t hi_word = hi_idx >> 6;
        const uint64_t lo_mask = ~0ULL << (lo_idx & 63u);
        const uint64_t hi_bit = hi_idx & 63u;
        const uint64_t hi_mask = (hi_bit == 63u) ? ~0ULL : ((1ULL << (hi_bit + 1u)) - 1ULL);
        if (lo_word == hi_word) {
            return (writable_bits[lo_word] & lo_mask & hi_mask) != 0ULL;
        }
        if ((writable_bits[lo_word] & lo_mask) != 0ULL) return true;
        for (uint64_t w = lo_word + 1u; w < hi_word; ++w) {
            if (writable_bits[w] != 0ULL) return true;
        }
        return (writable_bits[hi_word] & hi_mask) != 0ULL;
    }
};

struct BdaAsRadix {
    std::unordered_map<uint64_t, BdaL2Table> l1;
    uint32_t total_writable_pages = 0u;
};

} // namespace

struct VulkendTlbEntry {
    uint64_t mem_id = 0;
    uint64_t vpn = ~0ULL;
    uint32_t as_nr = ~0u;
    vulkend_page_info_t page = {};
};

constexpr size_t kTlbSize = 1024u;
constexpr size_t kTlbMask = kTlbSize - 1u;
static std::atomic<uint64_t> g_vulkend_mem_next_id{1u};
static thread_local VulkendTlbEntry g_vulkend_tlb[kTlbSize];

struct vulkend_mem {
    vulkend_mem_ops_t ops = {};
    void *ops_ctx = nullptr;
    vulkend_fault_cb_t fault_cb = nullptr;
    void *fault_user = nullptr;
    uint64_t mem_id = 0;
    /* Phase 8D: 64-entry direct-mapped per-BO write_gen TLB cache */
    struct BoGenTlbEntry {
        uint64_t epoch = 0;
        uint32_t as_nr = ~0u;
        uint64_t vpn = ~0ULL;
        size_t len = 0;
        uint64_t gen = 0;
        bool no_mmap = false;
    };
    static constexpr size_t kBoGenTlbSize = 64u;
    uint64_t bo_gen_tlb_epoch = 1u;
    BoGenTlbEntry bo_gen_tlb[kBoGenTlbSize];
    std::unordered_map<uint32_t, BdaAsRadix> bda_radix;
    uint64_t bda_gen = 1;
    uint32_t cached_hash_as = UINT32_MAX;
    uint64_t cached_hash_gen = 0;
    uint32_t cached_hash_slots_n = 0;
    uint32_t cached_hash_overflow = 0;
    uint32_t cached_hash_inserted = 0;
    std::vector<vulkend_bda_hash_slot_t> cached_hash_table;
};

static vulkend_mem_status_t make_fault_status(struct vulkend_mem *mem,
                                              vulkend_fault_kind_t kind,
                                              vulkend_fault_access_t access,
                                              uint32_t as_nr,
                                              uint32_t level,
                                              uint64_t fault_va,
                                              const char *detail) {
    vulkend_mem_status_t st{};
    st.ok = false;
    st.fault_kind = kind;
    st.mali_fault_status = vulkend_encode_as_faultstatus(kind, level, access);
    st.fault_va = fault_va;
    vulkend::gpu::raise_fault(mem, mem->fault_cb, mem->fault_user, kind, access,
                              as_nr, level, fault_va, 0, 0, detail);
    return st;
}

static vulkend_fault_access_t to_fault_access(vulkend_mem_access_t access) {
    if (access & VULKEND_ACCESS_EXEC) return VULKEND_FAULT_ACCESS_EXEC;
    if (access & VULKEND_ACCESS_WRITE) return VULKEND_FAULT_ACCESS_WRITE;
    return VULKEND_FAULT_ACCESS_READ;
}

extern "C" {

struct vulkend_mem *vulkend_mem_create(const vulkend_mem_ops_t *ops, void *ops_ctx) {
    auto *mem = new vulkend_mem();
    if (ops) {
        mem->ops = *ops;
    }
    mem->ops_ctx = ops_ctx;
    mem->mem_id = g_vulkend_mem_next_id.fetch_add(1u, std::memory_order_relaxed);
    return mem;
}

void vulkend_mem_invalidate_bo_gen_tlb(struct vulkend_mem *mem) {
    if (!mem) return;
    mem->bo_gen_tlb_epoch++;
    if (mem->bo_gen_tlb_epoch == 0u) mem->bo_gen_tlb_epoch = 1u;
}

bool vulkend_mem_lookup_bo_gen(struct vulkend_mem *mem,
                               uint32_t as_nr,
                               uint64_t gpu_va,
                               size_t len,
                               uint64_t *out_gen,
                               bool *out_no_mmap) {
    if (!mem || !mem->ops.lookup_bo_gen || !out_gen || len == 0u) return false;
    const uint64_t vpn = gpu_va >> 12;
    const size_t slot = static_cast<size_t>((vpn ^ (static_cast<uint64_t>(as_nr) * 1315423911ULL)) &
                                            (vulkend_mem::kBoGenTlbSize - 1u));
    auto &ent = mem->bo_gen_tlb[slot];
    if (ent.epoch == mem->bo_gen_tlb_epoch && ent.as_nr == as_nr &&
        ent.vpn == vpn && ent.len == len) {
        *out_gen = ent.gen;
        if (out_no_mmap) *out_no_mmap = ent.no_mmap;
        return true;
    }
    bool no_mmap = false;
    uint64_t gen = 0u;
    if (!mem->ops.lookup_bo_gen(mem->ops_ctx, as_nr, gpu_va, len, &gen, &no_mmap)) {
        return false;
    }
    ent.epoch = mem->bo_gen_tlb_epoch;
    ent.as_nr = as_nr;
    ent.vpn = vpn;
    ent.len = len;
    ent.gen = gen;
    ent.no_mmap = no_mmap;
    *out_gen = gen;
    if (out_no_mmap) *out_no_mmap = no_mmap;
    return true;
}

bool vulkend_mem_lookup_host_range(struct vulkend_mem *mem,
                                   uint32_t as_nr,
                                   uint64_t gpu_va,
                                   size_t len,
                                   void **out_host_ptr) {
    if (!mem || !out_host_ptr || len == 0u) return false;
    const size_t page_off = static_cast<size_t>(gpu_va & kPageMask);
    if (page_off + len <= static_cast<size_t>(kPageSize)) {
        const uint64_t vpn = gpu_va >> 12;
        const VulkendTlbEntry &te = g_vulkend_tlb[vpn & kTlbMask];
        if (te.mem_id == mem->mem_id && te.vpn == vpn && te.as_nr == as_nr &&
            te.page.valid && te.page.host_ptr &&
            (te.page.perm_flags & VULKEND_ACCESS_READ) == VULKEND_ACCESS_READ) {
            *out_host_ptr = static_cast<uint8_t *>(te.page.host_ptr) + page_off;
            return true;
        }
    }
    if (mem->ops.lookup_range) {
        void *hp = nullptr;
        uint32_t perms = 0u;
        if (mem->ops.lookup_range(mem->ops_ctx, as_nr, gpu_va, len, &hp, &perms) && hp) {
            *out_host_ptr = hp;
            return true;
        }
    }
    /* Multi-page contiguous host-pointer fallback via page table walk */
    return vulkend_mem_try_contiguous_host_ptr(mem, as_nr, gpu_va, len,
                                               VULKEND_ACCESS_READ, out_host_ptr);
}

void vulkend_mem_invalidate_tlb(struct vulkend_mem *mem) {
    if (!mem) return;
    mem->mem_id = g_vulkend_mem_next_id.fetch_add(1u, std::memory_order_relaxed);
    vulkend_mem_invalidate_bo_gen_tlb(mem);
    if (!mem->bda_radix.empty()) {
        mem->bda_radix.clear();
        mem->bda_gen++;
    }
}

void vulkend_mem_destroy(struct vulkend_mem *mem) {
    delete mem;
}

void vulkend_mem_set_fault_cb(struct vulkend_mem *mem,
                              vulkend_fault_cb_t cb,
                              void *user_data) {
    if (!mem) return;
    mem->fault_cb = cb;
    mem->fault_user = user_data;
}

vulkend_mem_status_t vulkend_mem_check_page(struct vulkend_mem *mem,
                                            uint32_t as_nr,
                                            uint64_t gpu_va,
                                            vulkend_mem_access_t required_access,
                                            vulkend_page_info_t *out_info) {
    vulkend_mem_status_t st{};
    if (!mem || !mem->ops.lookup_page) {
        return make_fault_status(mem, VULKEND_FAULT_MMU_TRANSLATION,
                                 to_fault_access(required_access), as_nr, 3, gpu_va,
                                 "vulkend_mem lookup_page callback not configured");
    }

    uint64_t vpn = gpu_va >> 12;
    VulkendTlbEntry &te = g_vulkend_tlb[vpn & kTlbMask];
    vulkend_page_info_t page{};
    if (te.mem_id == mem->mem_id && te.vpn == vpn && te.as_nr == as_nr && te.page.valid && te.page.host_ptr) {
        page = te.page;
    } else {
        bool found = mem->ops.lookup_page(mem->ops_ctx, as_nr, vpn, &page);
        if (!found || !page.valid || !page.host_ptr) {
            return make_fault_status(mem, VULKEND_FAULT_MMU_TRANSLATION,
                                     to_fault_access(required_access), as_nr,
                                     page.fault_level & 3u, gpu_va,
                                     "LPAE translation fault (unmapped page)");
        }
        te.mem_id = mem->mem_id;
        te.vpn = vpn;
        te.as_nr = as_nr;
        te.page = page;
    }

    if ((page.perm_flags & static_cast<uint32_t>(required_access)) !=
        static_cast<uint32_t>(required_access)) {
        return make_fault_status(mem, VULKEND_FAULT_MMU_PERMISSION,
                                 to_fault_access(required_access), as_nr, 3, gpu_va,
                                 "LPAE permission fault (RO write or XN exec)");
    }

    if (out_info) {
        *out_info = page;
    }
    st.ok = true;
    return st;
}

bool vulkend_mem_probe_page(struct vulkend_mem *mem,
                            uint32_t as_nr,
                            uint64_t gpu_va,
                            vulkend_page_info_t *out_info) {
    if (!mem || !mem->ops.lookup_page) return false;
    const uint64_t vpn = gpu_va >> 12;
    VulkendTlbEntry &te = g_vulkend_tlb[vpn & kTlbMask];
    vulkend_page_info_t page{};
    if (te.mem_id == mem->mem_id && te.vpn == vpn && te.as_nr == as_nr &&
        te.page.valid && te.page.host_ptr) {
        page = te.page;
    } else {
        bool found = mem->ops.lookup_page(mem->ops_ctx, as_nr, vpn, &page);
        if (!found || !page.valid || !page.host_ptr) {
            return false;
        }
        te.mem_id = mem->mem_id;
        te.vpn = vpn;
        te.as_nr = as_nr;
        te.page = page;
    }
    if (out_info) {
        *out_info = page;
    }
    return true;
}

vulkend_mem_status_t vulkend_mem_read(struct vulkend_mem *mem,
                                      uint32_t as_nr,
                                      uint64_t gpu_va,
                                      void *dst,
                                      size_t len,
                                      vulkend_mem_access_t access) {
    vulkend_mem_status_t ok_st{};
    ok_st.ok = true;
    if (len == 0) return ok_st;
    if (!dst) {
        return make_fault_status(mem, VULKEND_FAULT_DATA_INVALID,
                                 to_fault_access(access), as_nr, 3, gpu_va,
                                 "NULL host destination buffer");
    }

    if (mem && ((gpu_va & kPageMask) + len) <= static_cast<size_t>(kPageSize)) {
        const uint64_t vpn = gpu_va >> 12;
        const VulkendTlbEntry &te = g_vulkend_tlb[vpn & kTlbMask];
        if (te.mem_id == mem->mem_id && te.vpn == vpn && te.as_nr == as_nr &&
            te.page.valid && te.page.host_ptr &&
            (te.page.perm_flags & static_cast<uint32_t>(access)) == static_cast<uint32_t>(access)) {
            std::memcpy(dst, static_cast<const uint8_t *>(te.page.host_ptr) + (gpu_va & kPageMask), len);
            return ok_st;
        }
    }

    if (mem && mem->ops.lookup_range) {
        void *host_ptr = nullptr;
        uint32_t perms = 0;
        if (mem->ops.lookup_range(mem->ops_ctx, as_nr, gpu_va, len, &host_ptr, &perms) &&
            host_ptr && (perms & static_cast<uint32_t>(access)) == static_cast<uint32_t>(access)) {
            std::memcpy(dst, host_ptr, len);
            return ok_st;
        }
    }

    auto *out = static_cast<uint8_t *>(dst);
    size_t remaining = len;
    uint64_t cur_va = gpu_va;

    while (remaining > 0) {
        vulkend_page_info_t page{};
        vulkend_mem_status_t st = vulkend_mem_check_page(mem, as_nr, cur_va, access, &page);
        if (!st.ok) {
            return st;
        }
        size_t page_off = static_cast<size_t>(cur_va & kPageMask);
        size_t chunk = std::min(remaining, static_cast<size_t>(kPageSize) - page_off);
        std::memcpy(out, static_cast<const uint8_t *>(page.host_ptr) + page_off, chunk);
        out += chunk;
        cur_va += chunk;
        remaining -= chunk;
    }
    return ok_st;
}

vulkend_mem_status_t vulkend_mem_write(struct vulkend_mem *mem,
                                       uint32_t as_nr,
                                       uint64_t gpu_va,
                                       const void *src,
                                       size_t len) {
    vulkend_mem_status_t ok_st{};
    ok_st.ok = true;
    if (len == 0) return ok_st;
    if (!src) {
        return make_fault_status(mem, VULKEND_FAULT_DATA_INVALID,
                                 VULKEND_FAULT_ACCESS_WRITE, as_nr, 3, gpu_va,
                                 "NULL host source buffer");
    }

    if (mem && ((gpu_va & kPageMask) + len) <= static_cast<size_t>(kPageSize)) {
        const uint64_t vpn = gpu_va >> 12;
        const VulkendTlbEntry &te = g_vulkend_tlb[vpn & kTlbMask];
        if (te.mem_id == mem->mem_id && te.vpn == vpn && te.as_nr == as_nr &&
            te.page.valid && te.page.host_ptr &&
            (te.page.perm_flags & VULKEND_ACCESS_WRITE) == VULKEND_ACCESS_WRITE) {
            std::memcpy(static_cast<uint8_t *>(te.page.host_ptr) + (gpu_va & kPageMask), src, len);
            return ok_st;
        }
    }

    if (mem && mem->ops.lookup_range) {
        void *host_ptr = nullptr;
        uint32_t perms = 0;
        if (mem->ops.lookup_range(mem->ops_ctx, as_nr, gpu_va, len, &host_ptr, &perms) &&
            host_ptr && (perms & VULKEND_ACCESS_WRITE) == VULKEND_ACCESS_WRITE) {
            std::memcpy(host_ptr, src, len);
            return ok_st;
        }
    }

    const auto *in = static_cast<const uint8_t *>(src);
    size_t remaining = len;
    uint64_t cur_va = gpu_va;

    while (remaining > 0) {
        vulkend_page_info_t page{};
        vulkend_mem_status_t st =
            vulkend_mem_check_page(mem, as_nr, cur_va, VULKEND_ACCESS_WRITE, &page);
        if (!st.ok) {
            return st;
        }
        size_t page_off = static_cast<size_t>(cur_va & kPageMask);
        size_t chunk = std::min(remaining, static_cast<size_t>(kPageSize) - page_off);
        std::memcpy(static_cast<uint8_t *>(page.host_ptr) + page_off, in, chunk);
        in += chunk;
        cur_va += chunk;
        remaining -= chunk;
    }
    return ok_st;
}

bool vulkend_mem_bda_register(struct vulkend_mem *mem,
                              uint32_t as_nr,
                              uint64_t guest_va,
                              size_t len,
                              uint64_t host_bda,
                              uint32_t perm_flags) {
    if (!mem || len == 0) return false;
    BdaAsRadix &radix = mem->bda_radix[as_nr];

    uint64_t start_vpn = guest_va >> 12;
    uint64_t end_vpn = (guest_va + len - 1ULL) >> 12;
    uint64_t page_offset = guest_va & kPageMask;
    uint64_t host_base_page = host_bda - page_offset;

    bool changed = false;
    uint64_t cur_l1 = UINT64_MAX;
    BdaL2Table *l2_ptr = nullptr;
    const bool is_writable = (perm_flags & VULKEND_ACCESS_WRITE) != 0u;
    for (uint64_t vpn = start_vpn; vpn <= end_vpn; ++vpn) {
        uint64_t l1_idx = (vpn >> kL1Bits);
        uint64_t l2_idx = (vpn & kL1Mask);
        if (l1_idx != cur_l1) {
            cur_l1 = l1_idx;
            l2_ptr = &radix.l1[l1_idx];
        }
        uint64_t delta_bytes = (vpn - start_vpn) * kPageSize;
        const uint64_t h_bda = host_base_page + delta_bytes;
        const uint64_t prev_bda = l2_ptr->host_bdas[l2_idx];
        const uint32_t prev_perms = l2_ptr->perm_flags[l2_idx];
        if (prev_bda != 0ULL && prev_bda == h_bda && prev_perms == perm_flags) {
            continue;
        }
        if (prev_bda == 0ULL && h_bda != 0ULL) {
            l2_ptr->valid_count++;
        } else if (prev_bda != 0ULL && h_bda == 0ULL) {
            l2_ptr->valid_count--;
        }
        const bool was_readable = (prev_bda != 0ULL) && ((prev_perms & VULKEND_ACCESS_READ) != 0u);
        const bool now_readable = (h_bda != 0ULL) && ((perm_flags & VULKEND_ACCESS_READ) != 0u);
        if (!was_readable && now_readable) {
            l2_ptr->readable_count++;
        } else if (was_readable && !now_readable) {
            l2_ptr->readable_count--;
        }
        l2_ptr->host_bdas[l2_idx] = h_bda;
        l2_ptr->perm_flags[l2_idx] = perm_flags;
        const int32_t wdelta = l2_ptr->set_writable(l2_idx, is_writable && h_bda != 0ULL);
        if (wdelta > 0) radix.total_writable_pages++;
        else if (wdelta < 0) radix.total_writable_pages--;
        changed = true;
    }
    if (changed) {
        mem->bda_gen++;
    }
    return true;
}

bool vulkend_mem_bda_probe(struct vulkend_mem *mem,
                           uint32_t as_nr,
                           uint64_t guest_va,
                           vulkend_mem_access_t access,
                           uint64_t *out_host_bda) {
    if (out_host_bda) *out_host_bda = 0;
    if (!mem) return false;
    uint64_t vpn = guest_va >> 12;
    uint64_t off = guest_va & kPageMask;

    auto as_it = mem->bda_radix.find(as_nr);
    if (as_it == mem->bda_radix.end()) return false;
    auto l1_it = as_it->second.l1.find(vpn >> kL1Bits);
    if (l1_it == as_it->second.l1.end()) return false;
    const uint64_t l2_idx = vpn & kL1Mask;
    const uint64_t h_bda = l1_it->second.host_bdas[l2_idx];
    if (h_bda == 0ULL) return false;
    if ((l1_it->second.perm_flags[l2_idx] & static_cast<uint32_t>(access)) != static_cast<uint32_t>(access)) {
        return false;
    }
    if (out_host_bda) *out_host_bda = h_bda + off;
    return true;
}

size_t vulkend_mem_bda_probe_run(struct vulkend_mem *mem,
                                 uint32_t as_nr,
                                 uint64_t start_va,
                                 size_t max_bytes,
                                 vulkend_mem_access_t access,
                                 uint64_t exclude_bda_lo,
                                 uint64_t exclude_bda_hi,
                                 uint64_t *out_first_bda) {
    if (out_first_bda) *out_first_bda = 0ULL;
    if (!mem || max_bytes < kPageSize) return 0u;
    auto as_it = mem->bda_radix.find(as_nr);
    if (as_it == mem->bda_radix.end()) return 0u;
    const BdaAsRadix &radix = as_it->second;
    if (radix.l1.empty()) return 0u;

    const uint32_t req_mask = static_cast<uint32_t>(access);
    const bool want_read = (req_mask & VULKEND_ACCESS_READ) != 0u;
    const bool want_write = (req_mask & VULKEND_ACCESS_WRITE) != 0u;
    const bool simple_rw = (req_mask & ~(VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) == 0u;
    const bool has_exclude = (exclude_bda_hi > exclude_bda_lo);
    const uint64_t page_off = start_va & kPageMask;

    uint64_t cur_vpn = start_va >> 12;
    uint64_t rem_pages = static_cast<uint64_t>(max_bytes >> 12);
    uint64_t total_pages = 0ULL;

    while (rem_pages > 0ULL) {
        const uint64_t l1_idx = cur_vpn >> kL1Bits;
        const uint64_t l2_idx = cur_vpn & kL1Mask;
        auto l1_it = radix.l1.find(l1_idx);
        if (l1_it == radix.l1.end()) break;
        const BdaL2Table &l2 = l1_it->second;
        if (l2.valid_count == 0u ||
            (want_read && l2.readable_count == 0u) ||
            (want_write && l2.writable_count == 0u)) {
            break;
        }
        const uint64_t chunk_pages =
            std::min<uint64_t>(BdaL2Table::kL2Entries - l2_idx, rem_pages);
        if (!has_exclude && simple_rw && l2_idx == 0ULL &&
            chunk_pages == BdaL2Table::kL2Entries &&
            l2.valid_count == BdaL2Table::kL2Entries &&
            (!want_read || l2.readable_count == BdaL2Table::kL2Entries) &&
            (!want_write || l2.writable_count == BdaL2Table::kL2Entries)) {
            if (total_pages == 0ULL && out_first_bda) {
                *out_first_bda = l2.host_bdas[0] + page_off;
            }
            total_pages += chunk_pages;
            cur_vpn += chunk_pages;
            rem_pages -= chunk_pages;
            continue;
        }
        bool stopped = false;
        for (uint64_t i = 0ULL; i < chunk_pages; ++i) {
            const uint64_t idx = l2_idx + i;
            const uint64_t h_bda = l2.host_bdas[idx];
            if (h_bda == 0ULL || (l2.perm_flags[idx] & req_mask) != req_mask) {
                stopped = true;
                break;
            }
            if (has_exclude && h_bda >= exclude_bda_lo && h_bda < exclude_bda_hi) {
                stopped = true;
                break;
            }
            if (total_pages == 0ULL && out_first_bda) {
                *out_first_bda = h_bda + page_off;
            }
            ++total_pages;
        }
        if (stopped) break;
        cur_vpn += chunk_pages;
        rem_pages -= chunk_pages;
    }
    return static_cast<size_t>(total_pages * kPageSize);
}

bool vulkend_mem_bda_is_contig_registered(struct vulkend_mem *mem,
                                          uint32_t as_nr,
                                          uint64_t start_va,
                                          size_t len,
                                          uint64_t expected_host_bda,
                                          uint32_t required_perms) {
    if (!mem || len == 0u || expected_host_bda == 0ULL) return false;
    auto as_it = mem->bda_radix.find(as_nr);
    if (as_it == mem->bda_radix.end()) return false;
    const BdaAsRadix &radix = as_it->second;
    if (radix.l1.empty()) return false;

    const uint64_t start_vpn = start_va >> 12;
    const uint64_t end_vpn = (start_va + static_cast<uint64_t>(len) - 1ULL) >> 12;
    const uint64_t page_offset = start_va & kPageMask;
    const uint64_t host_base_page = expected_host_bda - page_offset;
    const bool want_read = (required_perms & VULKEND_ACCESS_READ) != 0u;
    const bool want_write = (required_perms & VULKEND_ACCESS_WRITE) != 0u;

    uint64_t cur_vpn = start_vpn;
    while (cur_vpn <= end_vpn) {
        const uint64_t l1_idx = cur_vpn >> kL1Bits;
        const uint64_t l2_idx = cur_vpn & kL1Mask;
        auto l1_it = radix.l1.find(l1_idx);
        if (l1_it == radix.l1.end()) return false;
        const BdaL2Table &l2 = l1_it->second;
        if (l2.valid_count == 0u ||
            (want_read && l2.readable_count == 0u) ||
            (want_write && l2.writable_count == 0u)) {
            return false;
        }
        const uint64_t chunk_pages =
            std::min<uint64_t>(BdaL2Table::kL2Entries - l2_idx, (end_vpn - cur_vpn) + 1ULL);
        for (uint64_t i = 0ULL; i < chunk_pages; ++i) {
            const uint64_t idx = l2_idx + i;
            const uint64_t exp_bda = host_base_page + ((cur_vpn - start_vpn) + i) * kPageSize;
            if (l2.host_bdas[idx] != exp_bda ||
                (l2.perm_flags[idx] & required_perms) != required_perms) {
                return false;
            }
        }
        cur_vpn += chunk_pages;
    }
    return true;
}

bool vulkend_mem_bda_has_writable_overlap(struct vulkend_mem *mem,
                                          uint32_t as_nr,
                                          uint64_t guest_va,
                                          size_t len) {
    if (!mem || len == 0u) return false;
    const uint64_t start_vpn = guest_va >> 12;
    const uint64_t end_vpn = (guest_va <= UINT64_MAX - static_cast<uint64_t>(len) + 1ULL)
                                 ? ((guest_va + static_cast<uint64_t>(len) - 1ULL) >> 12)
                                 : (UINT64_MAX >> 12);
    const uint64_t start_l1 = start_vpn >> kL1Bits;
    const uint64_t end_l1 = end_vpn >> kL1Bits;
    auto check_radix = [&](const BdaAsRadix &radix) -> bool {
        if (radix.total_writable_pages == 0u || radix.l1.empty()) return false;
        if (end_l1 - start_l1 <= 64ULL) {
            for (uint64_t l1_idx = start_l1; l1_idx <= end_l1; ++l1_idx) {
                auto l1_it = radix.l1.find(l1_idx);
                if (l1_it == radix.l1.end() || l1_it->second.writable_count == 0u) continue;
                const uint64_t lo_idx = (l1_idx == start_l1) ? (start_vpn & kL1Mask) : 0ULL;
                const uint64_t hi_idx = (l1_idx == end_l1) ? (end_vpn & kL1Mask) : kL1Mask;
                if (l1_it->second.has_writable_in_range(lo_idx, hi_idx)) return true;
            }
            return false;
        }
        for (const auto &l1_kv : radix.l1) {
            if (l1_kv.first < start_l1 || l1_kv.first > end_l1) continue;
            if (l1_kv.second.writable_count == 0u) continue;
            const uint64_t lo_idx = (l1_kv.first == start_l1) ? (start_vpn & kL1Mask) : 0ULL;
            const uint64_t hi_idx = (l1_kv.first == end_l1) ? (end_vpn & kL1Mask) : kL1Mask;
            if (l1_kv.second.has_writable_in_range(lo_idx, hi_idx)) return true;
        }
        return false;
    };
    if (as_nr == UINT32_MAX) {
        for (const auto &as_kv : mem->bda_radix) {
            if (check_radix(as_kv.second)) return true;
        }
        return false;
    }
    auto as_it = mem->bda_radix.find(as_nr);
    if (as_it == mem->bda_radix.end()) return false;
    return check_radix(as_it->second);
}

bool vulkend_mem_bda_translate(struct vulkend_mem *mem,
                               uint32_t as_nr,
                               uint64_t guest_va,
                               vulkend_mem_access_t access,
                               uint64_t *out_host_bda,
                               vulkend_mem_status_t *out_status) {
    if (!mem) return false;
    uint64_t vpn = guest_va >> 12;
    uint64_t off = guest_va & kPageMask;

    auto as_it = mem->bda_radix.find(as_nr);
    if (as_it != mem->bda_radix.end()) {
        auto l1_it = as_it->second.l1.find(vpn >> kL1Bits);
        if (l1_it != as_it->second.l1.end()) {
            const uint64_t l2_idx = vpn & kL1Mask;
            const uint64_t h_bda = l1_it->second.host_bdas[l2_idx];
            if (h_bda != 0ULL) {
                if ((l1_it->second.perm_flags[l2_idx] & static_cast<uint32_t>(access)) !=
                    static_cast<uint32_t>(access)) {
                    vulkend_mem_status_t st = make_fault_status(
                        mem, VULKEND_FAULT_MMU_PERMISSION, to_fault_access(access),
                        as_nr, 3, guest_va, "BDA radix permission fault");
                    if (out_status) *out_status = st;
                    return false;
                }
                if (out_host_bda) *out_host_bda = h_bda + off;
                if (out_status) {
                    out_status->ok = true;
                    out_status->fault_kind = VULKEND_FAULT_NONE;
                    out_status->mali_fault_status = 0;
                    out_status->fault_va = 0;
                }
                return true;
            }
        }
    }

    vulkend_mem_status_t st = make_fault_status(
        mem, VULKEND_FAULT_MMU_TRANSLATION, to_fault_access(access),
        as_nr, 3, guest_va, "BDA radix translation fault (unmapped guest VA)");
    if (out_status) *out_status = st;
    return false;
}

void vulkend_mem_bda_clear_as(struct vulkend_mem *mem, uint32_t as_nr) {
    if (!mem) return;
    if (mem->bda_radix.erase(as_nr) > 0u) {
        mem->bda_gen++;
    }
}

void vulkend_mem_bda_clear_range(struct vulkend_mem *mem, uint32_t as_nr,
                                 uint64_t bda_lo, uint64_t bda_hi) {
    if (!mem || bda_lo >= bda_hi) return;
    auto it = mem->bda_radix.find(as_nr);
    if (it == mem->bda_radix.end()) return;
    bool erased_any = false;
    auto &radix = it->second;
    for (auto l1_it = radix.l1.begin(); l1_it != radix.l1.end(); ) {
        auto &l2 = l1_it->second;
        for (uint64_t l2_idx = 0u; l2_idx < BdaL2Table::kL2Entries && l2.valid_count > 0u; ++l2_idx) {
            const uint64_t h_bda = l2.host_bdas[l2_idx];
            if (h_bda >= bda_lo && h_bda < bda_hi) {
                if ((l2.perm_flags[l2_idx] & VULKEND_ACCESS_READ) != 0u) {
                    l2.readable_count--;
                }
                l2.host_bdas[l2_idx] = 0ULL;
                l2.perm_flags[l2_idx] = 0u;
                l2.valid_count--;
                if (l2.set_writable(l2_idx, false) < 0) {
                    radix.total_writable_pages--;
                }
                erased_any = true;
            }
        }
        if (l2.valid_count == 0u) {
            l1_it = radix.l1.erase(l1_it);
        } else {
            ++l1_it;
        }
    }
    if (radix.l1.empty()) {
        mem->bda_radix.erase(it);
    }
    if (erased_any) {
        mem->bda_gen++;
    }
}

void vulkend_mem_bda_clear_va_range(struct vulkend_mem *mem, uint32_t as_nr,
                                    uint64_t guest_va, size_t size_bytes) {
    if (!mem || size_bytes == 0u) return;
    const bool is_clear_all = (guest_va == 0ULL && size_bytes == SIZE_MAX);
    if (is_clear_all) {
        if (as_nr == UINT32_MAX) {
            if (!mem->bda_radix.empty()) {
                mem->bda_radix.clear();
                mem->bda_gen++;
            }
        } else {
            vulkend_mem_bda_clear_as(mem, as_nr);
        }
        return;
    }

    const uint64_t last_byte = (static_cast<uint64_t>(size_bytes - 1u) >= UINT64_MAX - guest_va)
                                   ? UINT64_MAX
                                   : (guest_va + static_cast<uint64_t>(size_bytes - 1u));
    const uint64_t start_vpn = guest_va >> 12;
    const uint64_t end_vpn = last_byte >> 12;
    const uint64_t start_l1 = start_vpn >> kL1Bits;
    const uint64_t end_l1 = end_vpn >> kL1Bits;

    bool erased_any = false;
    auto clear_l2 = [&](BdaAsRadix &radix, BdaL2Table &l2, uint64_t l1_idx) {
        const uint64_t l2_lo = (l1_idx == start_l1) ? (start_vpn & kL1Mask) : 0ULL;
        const uint64_t l2_hi = (l1_idx == end_l1) ? (end_vpn & kL1Mask) : kL1Mask;
        for (uint64_t l2_idx = l2_lo; l2_idx <= l2_hi && l2.valid_count > 0u; ++l2_idx) {
            if (l2.host_bdas[l2_idx] == 0ULL) continue;
            if ((l2.perm_flags[l2_idx] & VULKEND_ACCESS_READ) != 0u) {
                l2.readable_count--;
            }
            l2.host_bdas[l2_idx] = 0ULL;
            l2.perm_flags[l2_idx] = 0u;
            l2.valid_count--;
            if (l2.set_writable(l2_idx, false) < 0) radix.total_writable_pages--;
            erased_any = true;
        }
    };
    auto clear_radix = [&](BdaAsRadix &radix) {
        if (end_l1 - start_l1 <= 64ULL) {
            for (uint64_t l1_idx = start_l1; l1_idx <= end_l1; ++l1_idx) {
                auto l1_it = radix.l1.find(l1_idx);
                if (l1_it == radix.l1.end()) continue;
                clear_l2(radix, l1_it->second, l1_idx);
                if (l1_it->second.valid_count == 0u) {
                    radix.l1.erase(l1_it);
                }
            }
        } else {
            for (auto l1_it = radix.l1.begin(); l1_it != radix.l1.end(); ) {
                if (l1_it->first >= start_l1 && l1_it->first <= end_l1) {
                    clear_l2(radix, l1_it->second, l1_it->first);
                    if (l1_it->second.valid_count == 0u) {
                        l1_it = radix.l1.erase(l1_it);
                        continue;
                    }
                }
                ++l1_it;
            }
        }
    };

    if (as_nr == UINT32_MAX) {
        for (auto it = mem->bda_radix.begin(); it != mem->bda_radix.end(); ) {
            clear_radix(it->second);
            if (it->second.l1.empty()) {
                it = mem->bda_radix.erase(it);
            } else {
                ++it;
            }
        }
    } else {
        auto it = mem->bda_radix.find(as_nr);
        if (it != mem->bda_radix.end()) {
            clear_radix(it->second);
            if (it->second.l1.empty()) {
                mem->bda_radix.erase(it);
            }
        }
    }
    if (erased_any) {
        mem->bda_gen++;
    }
}

static inline uint32_t bda_hash_slot_index(uint64_t guest_vpn, uint32_t slot_count) {
    /* Power-of-two Fibonacci hash matching SPIR-V %fn_bda_translate (shift = 64 - log2(slot_count)). */
    const uint32_t shift = 64u - static_cast<uint32_t>(__builtin_ctz(slot_count));
    uint32_t h = static_cast<uint32_t>((guest_vpn * VULKEND_BDA_HASH_MULT) >> shift);
    return h & (slot_count - 1u);
}

uint32_t vulkend_mem_bda_fill_hash_table_ex(struct vulkend_mem *mem,
                                            uint32_t as_nr,
                                            vulkend_bda_hash_slot_t *slots,
                                            uint32_t slot_count,
                                            uint32_t *out_overflowed) {
    if (out_overflowed) *out_overflowed = 0u;
    if (!slots || slot_count == 0u || (slot_count & (slot_count - 1u)) != 0u) return 0u;
    if (mem && mem->cached_hash_as == as_nr &&
        mem->cached_hash_gen == mem->bda_gen &&
        mem->cached_hash_slots_n == slot_count &&
        mem->cached_hash_table.size() == slot_count) {
        std::memcpy(slots, mem->cached_hash_table.data(),
                    static_cast<size_t>(slot_count) * sizeof(vulkend_bda_hash_slot_t));
        if (out_overflowed) *out_overflowed = mem->cached_hash_overflow;
        return mem->cached_hash_inserted;
    }
    const size_t table_bytes = static_cast<size_t>(slot_count) * sizeof(vulkend_bda_hash_slot_t);
    if (!mem) {
        std::memset(slots, 0, table_bytes);
        return 0u;
    }

    auto as_it = mem->bda_radix.find(as_nr);
    if (as_it == mem->bda_radix.end()) {
        std::memset(slots, 0, table_bytes);
        return 0u;
    }

    /* Build in cached host RAM rather than probing/reading back from WC device memory. */
    const bool use_cache_buf = (slot_count <= VULKEND_BDA_HASH_SLOTS);
    std::vector<vulkend_bda_hash_slot_t> scratch;
    vulkend_bda_hash_slot_t *build_slots = nullptr;
    if (use_cache_buf) {
        mem->cached_hash_table.assign(slot_count, vulkend_bda_hash_slot_t{});
        build_slots = mem->cached_hash_table.data();
    } else {
        scratch.assign(slot_count, vulkend_bda_hash_slot_t{});
        build_slots = scratch.data();
    }

    uint32_t inserted = 0u;
    uint32_t overflowed = 0u;
    const uint32_t mask = slot_count - 1u;
    for (const auto &l1_kv : as_it->second.l1) {
        const BdaL2Table &l2 = l1_kv.second;
        if (l2.valid_count == 0u) continue;
        const uint64_t l1_base_vpn = l1_kv.first << kL1Bits;
        for (uint64_t l2_idx = 0u; l2_idx < BdaL2Table::kL2Entries; ++l2_idx) {
            const uint64_t h_bda = l2.host_bdas[l2_idx];
            if (h_bda == 0ULL) continue;
            const uint64_t vpn = (l1_base_vpn | l2_idx) & 0x0000000FFFFFFFFFULL;
            if (inserted >= slot_count) {
                /* Table is full; avoid O(N) full-table linear probing per overflowing page. */
                ++overflowed;
                continue;
            }
            uint32_t idx = bda_hash_slot_index(vpn, slot_count);
            bool placed = false;
            for (uint32_t probe = 0u; probe < slot_count; ++probe) {
                vulkend_bda_hash_slot_t &dst = build_slots[(idx + probe) & mask];
                if (dst.host_bda == 0ULL) {
                    dst.guest_vpn = vpn;
                    dst.host_bda = h_bda;
                    ++inserted;
                    placed = true;
                    break;
                }
                if (dst.guest_vpn == vpn) {
                    dst.host_bda = h_bda;
                    placed = true;
                    break;
                }
            }
            if (!placed) ++overflowed;
        }
    }
    if (out_overflowed) *out_overflowed = overflowed;
    if (overflowed > 0u) {
        std::fprintf(stderr,
                     "[EMU_FAIL_LOUD] [BDA_HASH_OVERFLOW] as=%u dropped=%u capacity=%u\n",
                     as_nr, overflowed, slot_count);
    }
    std::memcpy(slots, build_slots, table_bytes);
    if (use_cache_buf) {
        mem->cached_hash_as = as_nr;
        mem->cached_hash_gen = mem->bda_gen;
        mem->cached_hash_slots_n = slot_count;
        mem->cached_hash_overflow = overflowed;
        mem->cached_hash_inserted = inserted;
    }
    return inserted;
}

uint64_t vulkend_mem_bda_get_gen(const struct vulkend_mem *mem) {
    return mem ? mem->bda_gen : 0ULL;
}

uint32_t vulkend_mem_bda_count_pages(const struct vulkend_mem *mem,
                                     uint32_t as_nr,
                                     uint32_t stop_after) {
    if (!mem) return 0u;
    auto as_it = mem->bda_radix.find(as_nr);
    if (as_it == mem->bda_radix.end()) return 0u;
    uint32_t total = 0u;
    for (const auto &l1_kv : as_it->second.l1) {
        const size_t n = l1_kv.second.valid_count;
        if (stop_after > 0u && (n >= stop_after || total >= stop_after - static_cast<uint32_t>(n))) {
            return stop_after;
        }
        total += static_cast<uint32_t>(n);
    }
    return total;
}

uint32_t vulkend_mem_bda_fill_hash_table(struct vulkend_mem *mem,
                                         uint32_t as_nr,
                                         vulkend_bda_hash_slot_t *slots,
                                         uint32_t slot_count) {
    return vulkend_mem_bda_fill_hash_table_ex(mem, as_nr, slots, slot_count, nullptr);
}

uint64_t vulkend_mem_bda_lookup_hash_table(const vulkend_bda_hash_slot_t *slots,
                                           uint32_t slot_count,
                                           uint64_t guest_va) {
    if (!slots || slot_count == 0u || (slot_count & (slot_count - 1u)) != 0u) return 0ULL;
    const uint64_t vpn = (guest_va & 0x0000FFFFFFFFFFFFULL) >> 12;
    const uint64_t off = guest_va & 0xFFFULL;
    const uint32_t mask = slot_count - 1u;
    const uint32_t base = bda_hash_slot_index(vpn, slot_count);
    for (uint32_t probe = 0u; probe < slot_count; ++probe) {
        const vulkend_bda_hash_slot_t &s = slots[(base + probe) & mask];
        if (s.host_bda == 0ULL) return 0ULL;
        if (s.guest_vpn == vpn) return s.host_bda + off;
    }
    return 0ULL;
}

uint32_t vulkend_mem_bda_fill_radix_l1(struct vulkend_mem *mem,
                                       uint32_t as_nr,
                                       vulkend_bda_hash_slot_t *l1_slots,
                                       uint32_t l1_slot_count,
                                       vulkend_bda_l2_alloc_fn_t alloc_l2_cb,
                                       void *alloc_l2_user,
                                       uint32_t *out_l2_tables,
                                       uint32_t *out_overflowed) {
    if (out_l2_tables) *out_l2_tables = 0u;
    if (out_overflowed) *out_overflowed = 0u;
    if (!l1_slots || l1_slot_count == 0u || (l1_slot_count & (l1_slot_count - 1u)) != 0u || !alloc_l2_cb) {
        return 0u;
    }
    const size_t l1_bytes = static_cast<size_t>(l1_slot_count) * sizeof(vulkend_bda_hash_slot_t);
    if (!mem) {
        std::memset(l1_slots, 0, l1_bytes);
        return 0u;
    }

    auto as_it = mem->bda_radix.find(as_nr);
    if (as_it == mem->bda_radix.end()) {
        std::memset(l1_slots, 0, l1_bytes);
        return 0u;
    }

    /* Stage L1 table in cached host RAM rather than probing/reading back from WC device memory. */
    static thread_local std::vector<vulkend_bda_hash_slot_t> s_l1_staging;
    s_l1_staging.assign(l1_slot_count, vulkend_bda_hash_slot_t{});
    vulkend_bda_hash_slot_t *build_l1 = s_l1_staging.data();

    uint32_t total_pages = 0u;
    uint32_t l2_tables = 0u;
    uint32_t overflowed = 0u;
    const uint32_t mask = l1_slot_count - 1u;

    for (const auto &l1_kv : as_it->second.l1) {
        const BdaL2Table &l2 = l1_kv.second;
        const uint32_t valid_in_chunk = l2.valid_count;
        if (valid_in_chunk == 0u) continue;

        void *l2_cpu = nullptr;
        uint64_t l2_bda = 0ULL;
        if (!alloc_l2_cb(alloc_l2_user, VULKEND_BDA_RADIX_L2_BYTES, &l2_cpu, &l2_bda) ||
            !l2_cpu || l2_bda == 0ULL || (l2_bda & VULKEND_BDA_RADIX_L1_PTR_BIT) != 0ULL) {
            overflowed += valid_in_chunk;
            continue;
        }
        static_assert(sizeof(l2.host_bdas) == VULKEND_BDA_RADIX_L2_BYTES,
                      "BdaL2Table::host_bdas must match GPU L2 table size");
        std::memcpy(l2_cpu, l2.host_bdas, VULKEND_BDA_RADIX_L2_BYTES);

        const uint64_t l1_chunk = l1_kv.first & 0x0000000003FFFFFFULL;
        const uint64_t l1_key = l1_chunk | VULKEND_BDA_RADIX_L1_TAG_BIT;
        const uint32_t base = bda_hash_slot_index(l1_key, l1_slot_count);
        bool placed = false;
        for (uint32_t probe = 0u; probe < l1_slot_count; ++probe) {
            vulkend_bda_hash_slot_t &dst = build_l1[(base + probe) & mask];
            if (dst.host_bda == 0ULL || dst.guest_vpn == l1_key) {
                dst.guest_vpn = l1_key;
                dst.host_bda = l2_bda | VULKEND_BDA_RADIX_L1_PTR_BIT;
                placed = true;
                break;
            }
        }
        if (placed) {
            total_pages += valid_in_chunk;
            ++l2_tables;
        } else {
            overflowed += valid_in_chunk;
        }
    }

    std::memcpy(l1_slots, build_l1, l1_bytes);

    if (out_l2_tables) *out_l2_tables = l2_tables;
    if (out_overflowed) *out_overflowed = overflowed;
    if (overflowed > 0u) {
        std::fprintf(stderr,
                     "[EMU_FAIL_LOUD] [BDA_RADIX_OVERFLOW] as=%u dropped=%u l1_capacity=%u\n",
                     as_nr, overflowed, l1_slot_count);
    }
    return total_pages;
}

uint64_t vulkend_mem_bda_lookup_radix_l1(const vulkend_bda_hash_slot_t *l1_slots,
                                         uint32_t l1_slot_count,
                                         vulkend_bda_l2_resolve_fn_t resolve_l2_cb,
                                         void *resolve_l2_user,
                                         uint64_t guest_va) {
    if (!l1_slots || l1_slot_count == 0u || (l1_slot_count & (l1_slot_count - 1u)) != 0u) return 0ULL;
    const uint64_t vpn = (guest_va & 0x0000FFFFFFFFFFFFULL) >> 12;
    const uint64_t off = guest_va & 0xFFFULL;
    const uint32_t mask = l1_slot_count - 1u;

    /* 2-level radix L1 chunk lookup first. */
    if (resolve_l2_cb) {
        const uint64_t l1_key = (vpn >> VULKEND_BDA_RADIX_L2_BITS) | VULKEND_BDA_RADIX_L1_TAG_BIT;
        const uint32_t base = bda_hash_slot_index(l1_key, l1_slot_count);
        for (uint32_t probe = 0u; probe < l1_slot_count; ++probe) {
            const vulkend_bda_hash_slot_t &s = l1_slots[(base + probe) & mask];
            if (s.host_bda == 0ULL) break;
            if (s.guest_vpn == l1_key && (s.host_bda & VULKEND_BDA_RADIX_L1_PTR_BIT) != 0ULL) {
                const uint64_t l2_bda = s.host_bda & ~VULKEND_BDA_RADIX_L1_PTR_BIT;
                const uint64_t *l2_arr = resolve_l2_cb(resolve_l2_user, l2_bda);
                if (!l2_arr) return 0ULL;
                const uint64_t leaf_bda = l2_arr[vpn & VULKEND_BDA_RADIX_L2_MASK];
                return leaf_bda ? (leaf_bda + off) : 0ULL;
            }
        }
    }

    /* Backward-compatible 1-level direct VPN fallback. */
    return vulkend_mem_bda_lookup_hash_table(l1_slots, l1_slot_count, guest_va);
}


bool vulkend_mem_try_contiguous_host_ptr(struct vulkend_mem *mem,
                                         uint32_t as_nr,
                                         uint64_t gpu_va,
                                         size_t size,
                                         uint32_t required_perms,
                                         void **out_host_ptr) {
    if (!mem || !out_host_ptr || size == 0 || gpu_va == 0) return false;
    *out_host_ptr = nullptr;
    uint64_t start_vpn = gpu_va >> 12;
    uint64_t end_vpn = (gpu_va + size - 1u) >> 12;
    size_t first_off = static_cast<size_t>(gpu_va & 4095ULL);
    uint8_t *expected_base = nullptr;
    for (uint64_t vpn = start_vpn; vpn <= end_vpn; ++vpn) {
        vulkend_page_info_t pg{};
        if (!mem->ops.lookup_page || !mem->ops.lookup_page(mem->ops_ctx, as_nr, vpn, &pg)) return false;
        if (!pg.valid || !pg.host_ptr) return false;
        if ((pg.perm_flags & required_perms) != required_perms) return false;
        auto *cur = static_cast<uint8_t *>(pg.host_ptr);
        if (vpn == start_vpn) {
            expected_base = cur;
        } else if (cur != expected_base + (vpn - start_vpn) * 4096ULL) {
            return false;
        }
    }
    *out_host_ptr = expected_base + first_off;
    return true;
}

} // extern "C"

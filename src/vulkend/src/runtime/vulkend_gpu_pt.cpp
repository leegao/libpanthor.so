#include "vulkend_gpu_pt.h"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace vulkend::runtime {

bool PersistentGpuScratchPage::init(const GpuPtBufferOps &ops) {
    if (valid()) return true;
    if (!ops.alloc_coherent_bda) return false;
    if (!ops.alloc_coherent_bda(kGpuPtScratchBytes, &buf_)) {
        return false;
    }
    if (!buf_.mapped || buf_.bda == 0ULL || (buf_.bda & 0xFFFULL) != 0ULL) {
        destroy(ops);
        return false;
    }
    std::memset(buf_.mapped, 0, kGpuPtScratchBytes);
    std::atomic_thread_fence(std::memory_order_release);
    return true;
}

void PersistentGpuScratchPage::destroy(const GpuPtBufferOps &ops) {
    if (ops.free_buffer && (buf_.buf != VK_NULL_HANDLE || buf_.mem != VK_NULL_HANDLE)) {
        ops.free_buffer(&buf_);
    }
    buf_ = GpuPtBuffer{};
}

uint32_t PersistentGpuPageTable::l1_hash_index(uint64_t l1_key, uint32_t slot_count) {
    const uint32_t shift = 64u - static_cast<uint32_t>(__builtin_ctz(slot_count));
    const uint32_t h = static_cast<uint32_t>((l1_key * VULKEND_BDA_HASH_MULT) >> shift);
    return h & (slot_count - 1u);
}

uint64_t PersistentGpuPageTable::encode_pte(uint64_t host_bda,
                                            uint32_t perm_flags,
                                            uint64_t generation) {
    uint64_t pte = (host_bda & kGpuPtPteAddrMask) | kGpuPtPteValid;
    if ((perm_flags & VULKEND_ACCESS_READ) != 0u) pte |= kGpuPtPteRead;
    if ((perm_flags & VULKEND_ACCESS_WRITE) != 0u) pte |= kGpuPtPteWrite;
    if ((perm_flags & VULKEND_ACCESS_EXEC) != 0u) pte |= kGpuPtPteExec;
    pte |= ((generation & 0xFFULL) << kGpuPtPteGenShift);
    return pte;
}

bool PersistentGpuPageTable::pte_perm_ok(uint64_t pte, uint32_t required_perm) {
    if ((pte & kGpuPtPteValid) == 0ULL) return false;
    if ((required_perm & VULKEND_ACCESS_READ) != 0u && (pte & kGpuPtPteRead) == 0ULL) return false;
    if ((required_perm & VULKEND_ACCESS_WRITE) != 0u && (pte & kGpuPtPteWrite) == 0ULL) return false;
    if ((required_perm & VULKEND_ACCESS_EXEC) != 0u && (pte & kGpuPtPteExec) == 0ULL) return false;
    return true;
}

bool PersistentGpuPageTable::init(const GpuPtBufferOps &ops,
                                  uint64_t scratch_page_bda,
                                  uint32_t l1_slots) {
    if (initialized_) return true;
    if (!ops.alloc_coherent_bda || scratch_page_bda == 0ULL || (scratch_page_bda & 0xFFFULL) != 0ULL) {
        return false;
    }
    if (l1_slots == 0u || (l1_slots & (l1_slots - 1u)) != 0u) {
        return false;
    }

    const size_t l1_bytes = static_cast<size_t>(l1_slots) * sizeof(vulkend_bda_hash_slot_t);
    if (!ops.alloc_coherent_bda(l1_bytes, &l1_buf_)) {
        return false;
    }
    if (!l1_buf_.mapped || l1_buf_.bda == 0ULL) {
        destroy(ops);
        return false;
    }

    std::memset(l1_buf_.mapped, 0, l1_bytes);
    std::atomic_thread_fence(std::memory_order_release);

    l1_slots_ = l1_slots;
    scratch_page_bda_ = scratch_page_bda;
    l1_shadow_.assign(l1_slots, vulkend_bda_hash_slot_t{0ULL, 0ULL});
    next_chunk_leaf_ = kGpuPtL2ChunkLeaves;
    stats_ = GpuPtStats{};
    stats_.generation = 1u;
    initialized_ = true;
    return true;
}

void PersistentGpuPageTable::destroy(const GpuPtBufferOps &ops) {
    if (ops.free_buffer) {
        for (auto &chunk : l2_chunks_) {
            if (chunk.buf != VK_NULL_HANDLE || chunk.mem != VK_NULL_HANDLE) {
                ops.free_buffer(&chunk);
            }
        }
        if (l1_buf_.buf != VK_NULL_HANDLE || l1_buf_.mem != VK_NULL_HANDLE) {
            ops.free_buffer(&l1_buf_);
        }
    }
    l2_chunks_.clear();
    leaves_.clear();
    l1_shadow_.clear();
    l1_buf_ = GpuPtBuffer{};
    l1_slots_ = 0u;
    scratch_page_bda_ = 0ULL;
    next_chunk_leaf_ = 0u;
    stats_ = GpuPtStats{};
    initialized_ = false;
}

bool PersistentGpuPageTable::alloc_l2_chunk(const GpuPtBufferOps &ops) {
    if (!ops.alloc_coherent_bda) return false;
    GpuPtBuffer chunk{};
    const size_t chunk_bytes = static_cast<size_t>(kGpuPtL2ChunkLeaves) * kGpuPtL2Bytes;
    if (!ops.alloc_coherent_bda(chunk_bytes, &chunk)) {
        return false;
    }
    if (!chunk.mapped || chunk.bda == 0ULL || (chunk.bda & VULKEND_BDA_RADIX_L1_PTR_BIT) != 0ULL) {
        if (ops.free_buffer) ops.free_buffer(&chunk);
        return false;
    }
    std::memset(chunk.mapped, 0, chunk_bytes);
    std::atomic_thread_fence(std::memory_order_release);
    l2_chunks_.push_back(chunk);
    next_chunk_leaf_ = 0u;
    stats_.l2_chunks_allocated++;
    return true;
}

bool PersistentGpuPageTable::publish_l1_slot(uint64_t l1_key, uint64_t l2_bda) {
    const uint32_t mask = l1_slots_ - 1u;
    const uint32_t base = l1_hash_index(l1_key, l1_slots_);
    const uint64_t tagged_bda = l2_bda | VULKEND_BDA_RADIX_L1_PTR_BIT;
    auto *gpu_l1 = static_cast<vulkend_bda_hash_slot_t *>(l1_buf_.mapped);

    for (uint32_t probe = 0u; probe < l1_slots_; ++probe) {
        const uint32_t idx = (base + probe) & mask;
        vulkend_bda_hash_slot_t &shadow = l1_shadow_[idx];
        if (shadow.host_bda == 0ULL || shadow.guest_vpn == l1_key) {
            shadow.guest_vpn = l1_key;
            shadow.host_bda = tagged_bda;
            /* Write guest_vpn tag before publishing host_bda pointer bit so a
             * concurrent GPU reader never observes a valid L2 pointer with a stale tag. */
            gpu_l1[idx].guest_vpn = l1_key;
            std::atomic_thread_fence(std::memory_order_release);
            gpu_l1[idx].host_bda = tagged_bda;
            std::atomic_thread_fence(std::memory_order_release);
            return true;
        }
    }
    return false;
}

PersistentGpuPageTable::L2LeafRecord *PersistentGpuPageTable::get_or_alloc_leaf(
    const GpuPtBufferOps &ops, uint64_t l1_tag, bool *out_newly_allocated) {
    if (out_newly_allocated) *out_newly_allocated = false;
    auto it = leaves_.find(l1_tag);
    if (it != leaves_.end()) {
        return &it->second;
    }

    if (l2_chunks_.empty() || next_chunk_leaf_ >= kGpuPtL2ChunkLeaves) {
        if (!alloc_l2_chunk(ops)) {
            return nullptr;
        }
    }

    const uint32_t chunk_idx = static_cast<uint32_t>(l2_chunks_.size() - 1u);
    const uint32_t leaf_in_chunk = next_chunk_leaf_;
    const size_t byte_off = static_cast<size_t>(leaf_in_chunk) * kGpuPtL2Bytes;
    const uint64_t l2_bda = l2_chunks_[chunk_idx].bda + static_cast<uint64_t>(byte_off);
    auto *gpu_ptes = reinterpret_cast<uint64_t *>(
        static_cast<uint8_t *>(l2_chunks_[chunk_idx].mapped) + byte_off);

    const uint64_t l1_key = (l1_tag & 0x0000000003FFFFFFULL) | VULKEND_BDA_RADIX_L1_TAG_BIT;
    if (!publish_l1_slot(l1_key, l2_bda)) {
        return nullptr;
    }

    next_chunk_leaf_++;
    stats_.l2_leaves_allocated++;

    L2LeafRecord rec{};
    rec.chunk_idx = chunk_idx;
    rec.leaf_in_chunk = leaf_in_chunk;
    rec.l2_bda = l2_bda;
    rec.gpu_ptes = gpu_ptes;
    rec.cpu_ptes.assign(kGpuPtL2Entries, 0ULL);
    rec.valid_count = 0u;
    auto [ins_it, _] = leaves_.emplace(l1_tag, std::move(rec));
    if (out_newly_allocated) *out_newly_allocated = true;
    return &ins_it->second;
}

bool PersistentGpuPageTable::map_range(const GpuPtBufferOps &ops,
                                       uint64_t guest_va,
                                       uint64_t host_bda,
                                       size_t size_bytes,
                                       uint32_t perm_flags,
                                       uint32_t *out_new_l2_leaves) {
    if (out_new_l2_leaves) *out_new_l2_leaves = 0u;
    if (!initialized_ || size_bytes == 0u || host_bda == 0ULL) return false;
    if ((guest_va & 0xFFFULL) != 0ULL || (host_bda & 0xFFFULL) != 0ULL) return false;

    const uint64_t page_count = (static_cast<uint64_t>(size_bytes) + 0xFFFULL) >> 12;
    if (page_count == 0u) return false;

    const uint64_t gen = stats_.generation;
    uint32_t new_leaves = 0u;
    uint64_t cur_va = guest_va;
    uint64_t cur_bda = host_bda;
    uint64_t rem = page_count;

    while (rem > 0u) {
        const uint64_t vpn = (cur_va >> 12) & 0x0000000FFFFFFFFFULL;
        const uint64_t l1_tag = vpn >> VULKEND_BDA_RADIX_L2_BITS;
        const uint32_t leaf_idx = static_cast<uint32_t>(vpn & VULKEND_BDA_RADIX_L2_MASK);

        bool newly_alloc = false;
        L2LeafRecord *leaf = get_or_alloc_leaf(ops, l1_tag, &newly_alloc);
        if (!leaf) {
            if (out_new_l2_leaves) *out_new_l2_leaves = new_leaves;
            return false;
        }
        if (newly_alloc) new_leaves++;

        const uint64_t chunk_pages = std::min<uint64_t>(
            rem, static_cast<uint64_t>(kGpuPtL2Entries - leaf_idx));
        for (uint64_t i = 0u; i < chunk_pages; ++i) {
            const uint32_t idx = leaf_idx + static_cast<uint32_t>(i);
            const uint64_t pte = encode_pte(cur_bda + (i << 12), perm_flags, gen);
            const bool was_valid = (leaf->cpu_ptes[idx] & kGpuPtPteValid) != 0ULL;
            leaf->cpu_ptes[idx] = pte;
            leaf->gpu_ptes[idx] = pte;
            if (!was_valid) {
                leaf->valid_count++;
                stats_.mapped_pages++;
            }
        }
        cur_va += chunk_pages << 12;
        cur_bda += chunk_pages << 12;
        rem -= chunk_pages;
    }

    std::atomic_thread_fence(std::memory_order_release);
    stats_.map_calls++;
    if (out_new_l2_leaves) *out_new_l2_leaves = new_leaves;
    return true;
}

uint64_t PersistentGpuPageTable::unmap_range(uint64_t guest_va, size_t size_bytes) {
    if (!initialized_ || size_bytes == 0u) return 0u;

    const uint64_t page_base = guest_va & ~0xFFFULL;
    const uint64_t page_end = (guest_va + static_cast<uint64_t>(size_bytes) + 0xFFFULL) & ~0xFFFULL;
    if (page_end <= page_base) return 0u;

    uint64_t cleared = 0u;
    uint64_t cur_va = page_base;
    while (cur_va < page_end) {
        const uint64_t vpn = (cur_va >> 12) & 0x0000000FFFFFFFFFULL;
        const uint64_t l1_tag = vpn >> VULKEND_BDA_RADIX_L2_BITS;
        const uint32_t leaf_idx = static_cast<uint32_t>(vpn & VULKEND_BDA_RADIX_L2_MASK);
        const uint64_t rem_pages = (page_end - cur_va) >> 12;
        const uint64_t chunk_pages = std::min<uint64_t>(
            rem_pages, static_cast<uint64_t>(kGpuPtL2Entries - leaf_idx));

        auto it = leaves_.find(l1_tag);
        if (it != leaves_.end()) {
            L2LeafRecord &leaf = it->second;
            for (uint64_t i = 0u; i < chunk_pages; ++i) {
                const uint32_t idx = leaf_idx + static_cast<uint32_t>(i);
                if ((leaf.cpu_ptes[idx] & kGpuPtPteValid) != 0ULL) {
                    leaf.cpu_ptes[idx] = 0ULL;
                    leaf.gpu_ptes[idx] = 0ULL;
                    if (leaf.valid_count > 0u) leaf.valid_count--;
                    if (stats_.mapped_pages > 0u) stats_.mapped_pages--;
                    cleared++;
                }
            }
        }
        cur_va += chunk_pages << 12;
    }

    if (cleared > 0u) {
        std::atomic_thread_fence(std::memory_order_release);
        stats_.generation++;
    }
    stats_.unmap_calls++;
    return cleared;
}

uint64_t PersistentGpuPageTable::clear_all() {
    if (!initialized_) return 0u;
    uint64_t cleared = 0u;
    for (auto &kv : leaves_) {
        L2LeafRecord &leaf = kv.second;
        if (leaf.valid_count == 0u) continue;
        for (uint32_t i = 0u; i < kGpuPtL2Entries; ++i) {
            if ((leaf.cpu_ptes[i] & kGpuPtPteValid) != 0ULL) {
                leaf.cpu_ptes[i] = 0ULL;
                leaf.gpu_ptes[i] = 0ULL;
                cleared++;
            }
        }
        leaf.valid_count = 0u;
    }
    stats_.mapped_pages = 0u;
    if (cleared > 0u) {
        std::atomic_thread_fence(std::memory_order_release);
        stats_.generation++;
    }
    stats_.unmap_calls++;
    return cleared;
}

uint64_t PersistentGpuPageTable::translate_cpu(uint64_t guest_va,
                                               uint32_t required_perm,
                                               bool *out_faulted) const {
    const uint64_t page_off = guest_va & 0xFFFULL;
    const uint64_t fallback = scratch_page_bda_ + page_off;
    if (!initialized_ || guest_va == 0ULL) {
        if (out_faulted) *out_faulted = true;
        return fallback;
    }

    const uint64_t vpn = (guest_va >> 12) & 0x0000000FFFFFFFFFULL;
    const uint64_t l1_tag = vpn >> VULKEND_BDA_RADIX_L2_BITS;
    const uint64_t l1_key = l1_tag | VULKEND_BDA_RADIX_L1_TAG_BIT;
    const uint32_t mask = l1_slots_ - 1u;
    const uint32_t base = l1_hash_index(l1_key, l1_slots_);

    bool found_l1 = false;
    for (uint32_t probe = 0u; probe < l1_slots_; ++probe) {
        const vulkend_bda_hash_slot_t &slot = l1_shadow_[(base + probe) & mask];
        if (slot.host_bda == 0ULL) break;
        if (slot.guest_vpn == l1_key && (slot.host_bda & VULKEND_BDA_RADIX_L1_PTR_BIT) != 0ULL) {
            found_l1 = true;
            break;
        }
    }
    if (!found_l1) {
        if (out_faulted) *out_faulted = true;
        return fallback;
    }

    auto it = leaves_.find(l1_tag);
    if (it == leaves_.end()) {
        if (out_faulted) *out_faulted = true;
        return fallback;
    }
    const uint32_t leaf_idx = static_cast<uint32_t>(vpn & VULKEND_BDA_RADIX_L2_MASK);
    const uint64_t pte = it->second.cpu_ptes[leaf_idx];
    if (!pte_perm_ok(pte, required_perm)) {
        if (out_faulted) *out_faulted = true;
        return fallback;
    }

    if (out_faulted) *out_faulted = false;
    return (pte & kGpuPtPteAddrMask) + page_off;
}

bool PersistentGpuPageTable::lookup_contig_run(uint64_t page_va,
                                               uint64_t page_end,
                                               uint32_t required_perm,
                                               uint64_t *out_host_bda,
                                               size_t *out_bytes) const {
    if (!initialized_ || page_va >= page_end || (page_va & 0xFFFULL) != 0ULL) {
        return false;
    }
    uint64_t cur_va = page_va;
    uint64_t base_bda = 0ULL;
    size_t total_bytes = 0u;

    while (cur_va < page_end) {
        const uint64_t vpn = (cur_va >> 12) & 0x0000000FFFFFFFFFULL;
        const uint64_t l1_tag = vpn >> VULKEND_BDA_RADIX_L2_BITS;
        auto it = leaves_.find(l1_tag);
        if (it == leaves_.end()) break;

        const L2LeafRecord &leaf = it->second;
        uint32_t idx = static_cast<uint32_t>(vpn & VULKEND_BDA_RADIX_L2_MASK);
        while (cur_va < page_end && idx < kGpuPtL2Entries) {
            const uint64_t pte = leaf.cpu_ptes[idx];
            if (!pte_perm_ok(pte, required_perm)) {
                cur_va = page_end;
                break;
            }
            const uint64_t page_bda = pte & kGpuPtPteAddrMask;
            if (total_bytes == 0u) {
                base_bda = page_bda;
            } else if (page_bda != base_bda + static_cast<uint64_t>(total_bytes)) {
                cur_va = page_end;
                break;
            }
            total_bytes += 4096u;
            cur_va += 4096ULL;
            idx++;
        }
    }

    if (total_bytes == 0u) return false;
    if (out_host_bda) *out_host_bda = base_bda;
    if (out_bytes) *out_bytes = total_bytes;
    return true;
}

bool PersistentGpuPageTable::verify_gpu_walk(uint64_t guest_va,
                                             uint32_t required_perm,
                                             uint64_t *out_bda,
                                             bool *out_faulted) const {
    const uint64_t page_off = guest_va & 0xFFFULL;
    const uint64_t fallback = scratch_page_bda_ + page_off;
    if (!initialized_ || !l1_buf_.mapped || guest_va == 0ULL) {
        if (out_bda) *out_bda = fallback;
        if (out_faulted) *out_faulted = true;
        return false;
    }

    const auto *gpu_l1 = static_cast<const vulkend_bda_hash_slot_t *>(l1_buf_.mapped);
    const uint64_t vpn = (guest_va >> 12) & 0x0000000FFFFFFFFFULL;
    const uint64_t l1_key = (vpn >> VULKEND_BDA_RADIX_L2_BITS) | VULKEND_BDA_RADIX_L1_TAG_BIT;
    const uint32_t mask = l1_slots_ - 1u;
    const uint32_t base = l1_hash_index(l1_key, l1_slots_);

    uint64_t l2_bda = 0ULL;
    for (uint32_t probe = 0u; probe < l1_slots_; ++probe) {
        const vulkend_bda_hash_slot_t &slot = gpu_l1[(base + probe) & mask];
        if (slot.host_bda == 0ULL) break;
        if (slot.guest_vpn == l1_key && (slot.host_bda & VULKEND_BDA_RADIX_L1_PTR_BIT) != 0ULL) {
            l2_bda = slot.host_bda & ~VULKEND_BDA_RADIX_L1_PTR_BIT;
            break;
        }
    }
    if (l2_bda == 0ULL) {
        if (out_bda) *out_bda = fallback;
        if (out_faulted) *out_faulted = true;
        return true;
    }

    const uint64_t *gpu_l2 = nullptr;
    for (const auto &chunk : l2_chunks_) {
        if (l2_bda >= chunk.bda && l2_bda + kGpuPtL2Bytes <= chunk.bda + chunk.size) {
            gpu_l2 = reinterpret_cast<const uint64_t *>(
                static_cast<const uint8_t *>(chunk.mapped) + (l2_bda - chunk.bda));
            break;
        }
    }
    if (!gpu_l2) {
        if (out_bda) *out_bda = fallback;
        if (out_faulted) *out_faulted = true;
        return false;
    }

    const uint64_t pte = gpu_l2[vpn & VULKEND_BDA_RADIX_L2_MASK];
    if (!pte_perm_ok(pte, required_perm)) {
        if (out_bda) *out_bda = fallback;
        if (out_faulted) *out_faulted = true;
        return true;
    }

    if (out_bda) *out_bda = (pte & kGpuPtPteAddrMask) + page_off;
    if (out_faulted) *out_faulted = false;
    return true;
}

} // namespace vulkend::runtime

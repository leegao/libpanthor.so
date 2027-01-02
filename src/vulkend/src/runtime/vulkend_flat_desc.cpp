#include "vulkend_flat_desc.h"

#include <algorithm>

namespace vulkend::runtime {

void FlatDescriptorResolver::invalidate_mru(uint32_t as_nr) noexcept {
    if (as_nr >= kMaxAs) return;
    for (auto &slot : mru_[as_nr]) {
        slot.va_start = 0ULL;
        slot.va_end = 0ULL;
        slot.span_index = SIZE_MAX;
    }
    mru_next_[as_nr] = 0u;
}

void FlatDescriptorResolver::erase_desc_bind_for_as(uint32_t as_nr) {
    if (as_nr >= kMaxAs || desc_bind_cache_.empty()) return;
    const uint64_t cur_gen = as_gen_[as_nr];
    for (auto it = desc_bind_cache_.begin(); it != desc_bind_cache_.end(); ) {
        if (it->second.as_gen != cur_gen) {
            it = desc_bind_cache_.erase(it);
        } else {
            ++it;
        }
    }
}

void FlatDescriptorResolver::map_span(uint32_t as_nr,
                                      uint64_t va_start,
                                      size_t size_bytes,
                                      void *host_ptr,
                                      VkBuffer vk_buffer,
                                      uint64_t vk_bda,
                                      VkDeviceSize slab_offset,
                                      uint64_t bo_id,
                                      uint32_t perm_flags,
                                      uint64_t bo_base_offset) {
    if (as_nr >= kMaxAs || size_bytes == 0u) return;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t va_end = (static_cast<uint64_t>(size_bytes) >= UINT64_MAX - va_start)
                                ? UINT64_MAX
                                : (va_start + static_cast<uint64_t>(size_bytes));
    if (va_end <= va_start) return;

    auto &vec = spans_[as_nr];

    /* Find first span with existing.va_end > va_start. */
    auto it = std::lower_bound(
        vec.begin(), vec.end(), va_start,
        [](const FlatDescSpan &s, uint64_t target) { return s.va_end <= target; });

    std::vector<FlatDescSpan> replacements;
    auto erase_begin = it;
    auto erase_end = it;

    while (erase_end != vec.end() && erase_end->va_start < va_end) {
        const FlatDescSpan &old = *erase_end;
        /* Preserve left fragment [old.va_start, va_start) if any. */
        if (old.va_start < va_start) {
            FlatDescSpan left = old;
            left.va_end = va_start;
            replacements.push_back(left);
        }
        /* Preserve right fragment [va_end, old.va_end) if any (inserted after new span). */
        ++erase_end;
    }

    FlatDescSpan right_frag{};
    bool has_right_frag = false;
    if (erase_end != erase_begin) {
        const FlatDescSpan &last = *(erase_end - 1);
        if (last.va_end > va_end) {
            const uint64_t shift = va_end - last.va_start;
            right_frag = last;
            right_frag.va_start = va_end;
            if (right_frag.host_ptr != nullptr) {
                right_frag.host_ptr = static_cast<uint8_t *>(right_frag.host_ptr) + shift;
            }
            if (right_frag.vk_bda != 0ULL) {
                right_frag.vk_bda += shift;
            }
            if (right_frag.vk_buffer != VK_NULL_HANDLE) {
                right_frag.slab_offset += static_cast<VkDeviceSize>(shift);
            }
            right_frag.bo_base_offset += shift;
            has_right_frag = true;
        }
    }

    FlatDescSpan inserted{};
    inserted.va_start = va_start;
    inserted.va_end = va_end;
    inserted.host_ptr = host_ptr;
    inserted.vk_buffer = vk_buffer;
    inserted.vk_bda = vk_bda;
    inserted.slab_offset = slab_offset;
    inserted.bo_id = (bo_id != 0ULL) ? bo_id : static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host_ptr));
    inserted.bo_base_offset = bo_base_offset;
    inserted.write_gen = 1ULL;
    inserted.perm_flags = perm_flags;

    replacements.push_back(inserted);
    if (has_right_frag) {
        replacements.push_back(right_frag);
    }

    const auto insert_pos = vec.erase(erase_begin, erase_end);
    vec.insert(insert_pos, replacements.begin(), replacements.end());

    as_gen_[as_nr]++;
    invalidate_mru(as_nr);
}

bool FlatDescriptorResolver::update_span_vk_backing(uint32_t as_nr,
                                                    uint64_t va_start,
                                                    size_t size_bytes,
                                                    VkBuffer vk_buffer,
                                                    uint64_t vk_bda,
                                                    VkDeviceSize slab_offset,
                                                    uint64_t bo_id,
                                                    uint64_t bo_base_offset) {
    if (as_nr >= kMaxAs || size_bytes == 0u || vk_bda == 0ULL) return false;
    const uint64_t va_end = (static_cast<uint64_t>(size_bytes) >= UINT64_MAX - va_start)
                                ? UINT64_MAX
                                : (va_start + static_cast<uint64_t>(size_bytes));
    if (va_end <= va_start) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto &vec = spans_[as_nr];
    auto it = std::lower_bound(
        vec.begin(), vec.end(), va_start,
        [](const FlatDescSpan &s, uint64_t target) { return s.va_end <= target; });
    bool updated = false;
    while (it != vec.end() && it->va_start < va_end) {
        if (it->va_start >= va_start && it->va_end <= va_end) {
            const uint64_t delta = it->va_start - va_start;
            it->vk_buffer = vk_buffer;
            it->vk_bda = vk_bda + delta;
            it->slab_offset = slab_offset + static_cast<VkDeviceSize>(delta);
            if (bo_id != 0ULL) {
                it->bo_id = bo_id;
                it->bo_base_offset = bo_base_offset + delta;
            }
            updated = true;
        } else if (it->va_start <= va_start && it->va_end >= va_end && it->vk_bda == 0ULL) {
            /* Split partial coverage if a lazy UMA chunk covers a sub-range of a large span. */
            const FlatDescSpan orig = *it;
            std::vector<FlatDescSpan> repl;
            if (orig.va_start < va_start) {
                FlatDescSpan left = orig;
                left.va_end = va_start;
                repl.push_back(left);
            }
            FlatDescSpan mid = orig;
            const uint64_t mid_shift = va_start - orig.va_start;
            mid.va_start = va_start;
            mid.va_end = va_end;
            if (mid.host_ptr != nullptr) {
                mid.host_ptr = static_cast<uint8_t *>(mid.host_ptr) + mid_shift;
            }
            mid.vk_buffer = vk_buffer;
            mid.vk_bda = vk_bda;
            mid.slab_offset = slab_offset;
            if (bo_id != 0ULL) {
                mid.bo_id = bo_id;
                mid.bo_base_offset = bo_base_offset;
            }
            repl.push_back(mid);
            if (orig.va_end > va_end) {
                const uint64_t r_shift = va_end - orig.va_start;
                FlatDescSpan right = orig;
                right.va_start = va_end;
                if (right.host_ptr != nullptr) {
                    right.host_ptr = static_cast<uint8_t *>(right.host_ptr) + r_shift;
                }
                right.bo_base_offset += r_shift;
                repl.push_back(right);
            }
            const auto pos = vec.erase(it);
            vec.insert(pos, repl.begin(), repl.end());
            updated = true;
            break;
        }
        ++it;
    }
    if (updated) {
        as_gen_[as_nr]++;
        invalidate_mru(as_nr);
    }
    return updated;
}

void FlatDescriptorResolver::unmap_range(uint32_t as_nr, uint64_t va_start, size_t size_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (as_nr == UINT32_MAX) {
        for (uint32_t a = 0u; a < kMaxAs; ++a) {
            unmap_range_locked(a, va_start, size_bytes);
        }
        return;
    }
    unmap_range_locked(as_nr, va_start, size_bytes);
}

void FlatDescriptorResolver::unmap_range_locked(uint32_t as_nr, uint64_t va_start, size_t size_bytes) {
    const bool is_clear_all = (va_start == 0ULL && size_bytes == SIZE_MAX);
    if (as_nr >= kMaxAs || size_bytes == 0u) return;

    auto &vec = spans_[as_nr];
    if (is_clear_all) {
        if (!vec.empty()) {
            vec.clear();
            as_gen_[as_nr]++;
            invalidate_mru(as_nr);
            erase_desc_bind_for_as(as_nr);
        }
        return;
    }

    const uint64_t va_end = (static_cast<uint64_t>(size_bytes) >= UINT64_MAX - va_start)
                                ? UINT64_MAX
                                : (va_start + static_cast<uint64_t>(size_bytes));
    if (va_end <= va_start) return;

    auto it = std::lower_bound(
        vec.begin(), vec.end(), va_start,
        [](const FlatDescSpan &s, uint64_t target) { return s.va_end <= target; });

    auto erase_begin = it;
    auto erase_end = it;
    std::vector<FlatDescSpan> fragments;

    while (erase_end != vec.end() && erase_end->va_start < va_end) {
        const FlatDescSpan &old = *erase_end;
        if (old.va_start < va_start) {
            FlatDescSpan left = old;
            left.va_end = va_start;
            fragments.push_back(left);
        }
        if (old.va_end > va_end) {
            const uint64_t shift = va_end - old.va_start;
            FlatDescSpan right = old;
            right.va_start = va_end;
            if (right.host_ptr != nullptr) {
                right.host_ptr = static_cast<uint8_t *>(right.host_ptr) + shift;
            }
            if (right.vk_bda != 0ULL) {
                right.vk_bda += shift;
            }
            if (right.vk_buffer != VK_NULL_HANDLE) {
                right.slab_offset += static_cast<VkDeviceSize>(shift);
            }
            right.bo_base_offset += shift;
            fragments.push_back(right);
        }
        ++erase_end;
    }

    if (erase_begin == erase_end) return;

    const auto insert_pos = vec.erase(erase_begin, erase_end);
    if (!fragments.empty()) {
        vec.insert(insert_pos, fragments.begin(), fragments.end());
    }

    as_gen_[as_nr]++;
    invalidate_mru(as_nr);
    erase_desc_bind_for_as(as_nr);
}

void FlatDescriptorResolver::clear_all() {
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t a = 0u; a < kMaxAs; ++a) {
        spans_[a].clear();
        as_gen_[a]++;
        invalidate_mru(a);
    }
    desc_bind_cache_.clear();
}

void FlatDescriptorResolver::bump_write_gen(uint32_t as_nr, uint64_t va_start, size_t size_bytes) {
    if (as_nr >= kMaxAs || size_bytes == 0u) return;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t va_end = (static_cast<uint64_t>(size_bytes) >= UINT64_MAX - va_start)
                                ? UINT64_MAX
                                : (va_start + static_cast<uint64_t>(size_bytes));
    auto &vec = spans_[as_nr];
    auto it = std::lower_bound(
        vec.begin(), vec.end(), va_start,
        [](const FlatDescSpan &s, uint64_t target) { return s.va_end <= target; });
    while (it != vec.end() && it->va_start < va_end) {
        it->write_gen++;
        write_gen_bumps_++;
        ++it;
    }
}

void FlatDescriptorResolver::bump_bo_write_gen(uint64_t bo_id) {
    if (bo_id == 0ULL) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t a = 0u; a < kMaxAs; ++a) {
        for (auto &span : spans_[a]) {
            if (span.bo_id == bo_id) {
                span.write_gen++;
                write_gen_bumps_++;
            }
        }
    }
}

size_t FlatDescriptorResolver::find_span_index(uint32_t as_nr, uint64_t va) const {
    if (as_nr >= kMaxAs) {
        misses_++;
        return SIZE_MAX;
    }
    const auto &vec = spans_[as_nr];
    if (vec.empty()) {
        misses_++;
        return SIZE_MAX;
    }

    /* Fast O(1) 4-entry MRU probe. */
    const auto &mru = mru_[as_nr];
    for (size_t i = 0; i < kMruSize; ++i) {
        const auto &slot = mru[i];
        if (slot.span_index < vec.size() && va >= slot.va_start && va < slot.va_end) {
            mru_hits_++;
            return slot.span_index;
        }
    }

    /* O(log N) binary search for first span with va_end > va. */
    auto it = std::lower_bound(
        vec.begin(), vec.end(), va,
        [](const FlatDescSpan &s, uint64_t target) { return s.va_end <= target; });
    if (it == vec.end() || va < it->va_start) {
        misses_++;
        return SIZE_MAX;
    }

    const size_t idx = static_cast<size_t>(it - vec.begin());
    const uint32_t slot_idx = mru_next_[as_nr]++ & (kMruSize - 1u);
    mru_[as_nr][slot_idx] = MruSlot{it->va_start, it->va_end, idx};
    binary_hits_++;
    return idx;
}

bool FlatDescriptorResolver::resolve_buffer_info(uint32_t as_nr,
                                                 uint64_t guest_va,
                                                 size_t size_bytes,
                                                 uint32_t required_perms,
                                                 FlatBufferBinding *out) const {
    if (!out || size_bytes == 0u) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = find_span_index(as_nr, guest_va);
    if (idx == SIZE_MAX) return false;

    const auto &vec = spans_[as_nr];
    const FlatDescSpan &s0 = vec[idx];
    if (s0.vk_buffer == VK_NULL_HANDLE || s0.vk_bda == 0ULL) return false;
    if ((s0.perm_flags & required_perms) != required_perms) return false;

    const uint64_t rel = guest_va - s0.va_start;
    size_t avail = static_cast<size_t>(s0.va_end - guest_va);

    /* Coalesce contiguous adjacent spans backed by the same VkBuffer & sequential BDA. */
    size_t cur_idx = idx;
    while (avail < size_bytes && (cur_idx + 1u) < vec.size()) {
        const FlatDescSpan &prev = vec[cur_idx];
        const FlatDescSpan &next = vec[cur_idx + 1u];
        if (next.va_start != prev.va_end) break;
        if (next.vk_buffer != s0.vk_buffer) break;
        if ((next.perm_flags & required_perms) != required_perms) break;
        const uint64_t expected_bda = prev.vk_bda + (prev.va_end - prev.va_start);
        const VkDeviceSize expected_off =
            prev.slab_offset + static_cast<VkDeviceSize>(prev.va_end - prev.va_start);
        if (next.vk_bda != expected_bda || next.slab_offset != expected_off) break;
        avail += static_cast<size_t>(next.va_end - next.va_start);
        ++cur_idx;
    }

    if (avail < size_bytes) return false;

    out->desc_info.buffer = s0.vk_buffer;
    out->desc_info.offset = s0.slab_offset + static_cast<VkDeviceSize>(rel);
    out->desc_info.range = static_cast<VkDeviceSize>(size_bytes);
    out->vk_bda = s0.vk_bda + rel;
    out->host_ptr = s0.host_ptr ? (static_cast<uint8_t *>(s0.host_ptr) + rel) : nullptr;
    out->bo_id = s0.bo_id;
    out->bo_offset = s0.bo_base_offset + rel;
    out->write_gen = s0.write_gen;
    out->perm_flags = s0.perm_flags;
    out->contig_bytes = avail;
    return true;
}

bool FlatDescriptorResolver::lookup_contig_run(uint32_t as_nr,
                                               uint64_t start_va,
                                               uint64_t max_end_va,
                                               uint32_t required_perms,
                                               uint64_t *out_bda,
                                               size_t *out_bytes,
                                               void **out_host_ptr) const {
    if (!out_bda || !out_bytes || max_end_va <= start_va) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = find_span_index(as_nr, start_va);
    if (idx == SIZE_MAX) return false;

    const auto &vec = spans_[as_nr];
    const FlatDescSpan &s0 = vec[idx];
    if (s0.vk_bda == 0ULL) return false;
    if ((s0.perm_flags & required_perms) != required_perms) return false;

    const uint64_t rel = start_va - s0.va_start;
    uint64_t run_end = std::min(s0.va_end, max_end_va);
    size_t cur_idx = idx;

    while (run_end < max_end_va && (cur_idx + 1u) < vec.size()) {
        const FlatDescSpan &prev = vec[cur_idx];
        const FlatDescSpan &next = vec[cur_idx + 1u];
        if (next.va_start != prev.va_end) break;
        if ((next.perm_flags & required_perms) != required_perms) break;
        if (next.vk_bda != prev.vk_bda + (prev.va_end - prev.va_start)) break;
        run_end = std::min(next.va_end, max_end_va);
        ++cur_idx;
    }

    *out_bda = s0.vk_bda + rel;
    *out_bytes = static_cast<size_t>(run_end - start_va);
    if (out_host_ptr) {
        *out_host_ptr = s0.host_ptr ? (static_cast<uint8_t *>(s0.host_ptr) + rel) : nullptr;
    }
    contig_run_hits_++;
    return (*out_bytes > 0u);
}

bool FlatDescriptorResolver::resolve_host_span(uint32_t as_nr,
                                               uint64_t guest_va,
                                               size_t min_bytes,
                                               uint32_t required_perms,
                                               void **out_host_ptr,
                                               size_t *out_avail_bytes) const {
    if (!out_host_ptr || !out_avail_bytes) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = find_span_index(as_nr, guest_va);
    if (idx == SIZE_MAX) return false;

    const auto &vec = spans_[as_nr];
    const FlatDescSpan &s0 = vec[idx];
    if (s0.host_ptr == nullptr) return false;
    if ((s0.perm_flags & required_perms) != required_perms) return false;

    const uint64_t rel = guest_va - s0.va_start;
    size_t avail = static_cast<size_t>(s0.va_end - guest_va);
    size_t cur_idx = idx;

    while ((min_bytes == 0u || avail < min_bytes) && (cur_idx + 1u) < vec.size()) {
        const FlatDescSpan &prev = vec[cur_idx];
        const FlatDescSpan &next = vec[cur_idx + 1u];
        if (next.va_start != prev.va_end) break;
        if (next.host_ptr == nullptr) break;
        if ((next.perm_flags & required_perms) != required_perms) break;
        const uint8_t *expected_hp =
            static_cast<const uint8_t *>(prev.host_ptr) + (prev.va_end - prev.va_start);
        if (static_cast<const uint8_t *>(next.host_ptr) != expected_hp) break;
        avail += static_cast<size_t>(next.va_end - next.va_start);
        ++cur_idx;
    }

    if (min_bytes > 0u && avail < min_bytes) return false;

    *out_host_ptr = static_cast<uint8_t *>(s0.host_ptr) + rel;
    *out_avail_bytes = avail;
    host_span_hits_++;
    return true;
}

bool FlatDescriptorResolver::resolve_mapped_va_span(uint32_t as_nr,
                                                    uint64_t start_va,
                                                    size_t max_bytes,
                                                    uint32_t required_perms,
                                                    bool exact_rw_match,
                                                    uint32_t *out_perm_flags,
                                                    void **out_host_ptr,
                                                    size_t *out_span_bytes) const {
    if (!out_span_bytes || max_bytes == 0u) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = find_span_index(as_nr, start_va);
    if (idx == SIZE_MAX) return false;

    const auto &vec = spans_[as_nr];
    const FlatDescSpan &s0 = vec[idx];
    if (s0.host_ptr == nullptr) return false;
    if ((s0.perm_flags & required_perms) != required_perms) return false;

    const uint64_t max_end = (static_cast<uint64_t>(max_bytes) >= UINT64_MAX - start_va)
                                 ? UINT64_MAX
                                 : (start_va + static_cast<uint64_t>(max_bytes));
    const uint32_t rw_mask = required_perms | 0x3u; /* READ(1) | WRITE(2) */
    const uint32_t base_rw = s0.perm_flags & rw_mask;

    uint64_t run_end = std::min(s0.va_end, max_end);
    size_t cur_idx = idx;
    while (run_end < max_end && (cur_idx + 1u) < vec.size()) {
        const FlatDescSpan &prev = vec[cur_idx];
        const FlatDescSpan &next = vec[cur_idx + 1u];
        if (next.va_start != prev.va_end) break;
        if (next.host_ptr == nullptr) break;
        if ((next.perm_flags & required_perms) != required_perms) break;
        if (exact_rw_match && (next.perm_flags & rw_mask) != base_rw) break;
        run_end = std::min(next.va_end, max_end);
        ++cur_idx;
    }

    const uint64_t rel = start_va - s0.va_start;
    if (out_perm_flags) *out_perm_flags = s0.perm_flags;
    if (out_host_ptr) *out_host_ptr = static_cast<uint8_t *>(s0.host_ptr) + rel;
    *out_span_bytes = static_cast<size_t>(run_end - start_va);
    mapped_va_span_hits_++;
    return (*out_span_bytes > 0u);
}

bool FlatDescriptorResolver::lookup_bo_identity(uint32_t as_nr,
                                                uint64_t guest_va,
                                                uint64_t *out_bo_id,
                                                uint64_t *out_bo_offset,
                                                uint64_t *out_write_gen,
                                                void **out_host_ptr) const {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = find_span_index(as_nr, guest_va);
    if (idx == SIZE_MAX) return false;
    const FlatDescSpan &s0 = spans_[as_nr][idx];
    if (s0.bo_id == 0ULL) return false;
    const uint64_t rel = guest_va - s0.va_start;
    if (out_bo_id) *out_bo_id = s0.bo_id;
    if (out_bo_offset) *out_bo_offset = s0.bo_base_offset + rel;
    if (out_write_gen) *out_write_gen = s0.write_gen;
    if (out_host_ptr) {
        *out_host_ptr = s0.host_ptr ? (static_cast<uint8_t *>(s0.host_ptr) + rel) : nullptr;
    }
    bo_id_hits_++;
    return true;
}

const FlatDescBindEntry *FlatDescriptorResolver::lookup_desc_binding(uint32_t as_nr,
                                                                     const FlatDescBindKey &key) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (as_nr >= kMaxAs) {
        desc_bind_misses_++;
        return nullptr;
    }
    auto it = desc_bind_cache_.find(key);
    if (it == desc_bind_cache_.end() || it->second.as_gen != as_gen_[as_nr]) {
        desc_bind_misses_++;
        return nullptr;
    }
    it->second.lru_tick = ++desc_bind_lru_clock_;
    desc_bind_hits_++;
    return &it->second;
}

bool FlatDescriptorResolver::lookup_desc_binding_copy(uint32_t as_nr,
                                                      const FlatDescBindKey &key,
                                                      FlatDescBindEntry *out) const {
    if (!out) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (as_nr >= kMaxAs) {
        desc_bind_misses_++;
        return false;
    }
    auto it = desc_bind_cache_.find(key);
    if (it == desc_bind_cache_.end() || it->second.as_gen != as_gen_[as_nr]) {
        desc_bind_misses_++;
        return false;
    }
    it->second.lru_tick = ++desc_bind_lru_clock_;
    desc_bind_hits_++;
    *out = it->second;
    return true;
}

void FlatDescriptorResolver::store_desc_binding(uint32_t as_nr, FlatDescBindEntry entry) {
    if (as_nr >= kMaxAs) return;
    std::lock_guard<std::mutex> lk(mu_);
    entry.as_gen = as_gen_[as_nr];
    entry.lru_tick = ++desc_bind_lru_clock_;
    auto it = desc_bind_cache_.find(entry.key);
    if (it != desc_bind_cache_.end()) {
        it->second = std::move(entry);
        return;
    }
    if (desc_bind_cache_.size() >= kMaxDescBindCacheEntries) {
        auto victim = desc_bind_cache_.begin();
        for (auto cur = desc_bind_cache_.begin(); cur != desc_bind_cache_.end(); ++cur) {
            if (cur->second.lru_tick < victim->second.lru_tick) {
                victim = cur;
            }
        }
        desc_bind_cache_.erase(victim);
    }
    desc_bind_cache_.emplace(entry.key, std::move(entry));
}

FlatDescResolverStats FlatDescriptorResolver::get_stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    FlatDescResolverStats st{};
    st.mru_hits = mru_hits_;
    st.binary_hits = binary_hits_;
    st.misses = misses_;
    st.contig_run_hits = contig_run_hits_;
    st.host_span_hits = host_span_hits_;
    st.mapped_va_span_hits = mapped_va_span_hits_;
    st.bo_id_hits = bo_id_hits_;
    st.write_gen_bumps = write_gen_bumps_;
    st.desc_bind_hits = desc_bind_hits_;
    st.desc_bind_misses = desc_bind_misses_;
    size_t total = 0u;
    for (const auto &v : spans_) total += v.size();
    st.active_spans = total;
    st.desc_bind_entries = desc_bind_cache_.size();
    st.surf_zc_reads = surf_zc_reads_.load(std::memory_order_relaxed);
    st.surf_zc_writes = surf_zc_writes_.load(std::memory_order_relaxed);
    return st;
}

namespace {
thread_local const FlatDescriptorResolver *g_tls_flat_desc_resolver = nullptr;
}  // namespace

const FlatDescriptorResolver *get_tls_flat_desc_resolver() noexcept {
    return g_tls_flat_desc_resolver;
}

ScopedFlatDescResolver::ScopedFlatDescResolver(const FlatDescriptorResolver *r) noexcept
    : prev_(g_tls_flat_desc_resolver) {
    g_tls_flat_desc_resolver = r;
}

ScopedFlatDescResolver::~ScopedFlatDescResolver() noexcept {
    g_tls_flat_desc_resolver = prev_;
}

}  // namespace vulkend::runtime

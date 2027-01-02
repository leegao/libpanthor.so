#ifndef VULKEND_FLAT_DESC_H
#define VULKEND_FLAT_DESC_H

#include <array>
#include <atomic>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES 1
#endif
#include <vulkan/vulkan.h>

namespace vulkend::runtime {

/**
 * Single page-aligned guest VA span backed directly by a host pointer and
 * (optionally) a 1:1 Vulkan VkBuffer + BDA from FlatSlabPool or an imported UMA slab.
 *
 * Maintained in sorted, non-overlapping order per address space inside
 * FlatDescriptorResolver (Sprint 3 S3.1).
 */
struct FlatDescSpan {
    uint64_t va_start = 0ULL;
    uint64_t va_end = 0ULL;
    void *host_ptr = nullptr;
    VkBuffer vk_buffer = VK_NULL_HANDLE;
    uint64_t vk_bda = 0ULL;
    VkDeviceSize slab_offset = 0;
    uint64_t bo_id = 0ULL;
    uint64_t bo_base_offset = 0ULL;
    uint64_t write_gen = 1ULL;
    uint32_t perm_flags = 0u;
};

/**
 * Direct API-directed buffer binding returned by FlatDescriptorResolver::resolve_buffer_info().
 * Supplies VkDescriptorBufferInfo, device BDA, host pointer, and BO identity in one O(1)/O(log N) lookup.
 */
struct FlatBufferBinding {
    VkDescriptorBufferInfo desc_info{};
    uint64_t vk_bda = 0ULL;
    void *host_ptr = nullptr;
    uint64_t bo_id = 0ULL;
    uint64_t bo_offset = 0ULL;
    uint64_t write_gen = 0ULL;
    uint32_t perm_flags = 0u;
    size_t contig_bytes = 0u;
};

/**
 * S3.4: Cache key for pre-resolved flat SRDT buffer bindings.
 * Keyed by (pipeline_layout_hash, srdt_bo_id, srdt_bo_gen, surface_gen_hash).
 */
struct FlatDescBindKey {
    uint64_t pipeline_layout_hash = 0ULL;
    uint64_t srdt_bo_id = 0ULL;
    uint64_t srdt_bo_gen = 0ULL;
    uint64_t surface_gen_hash = 0ULL;

    bool operator==(const FlatDescBindKey &o) const noexcept {
        return pipeline_layout_hash == o.pipeline_layout_hash &&
               srdt_bo_id == o.srdt_bo_id &&
               srdt_bo_gen == o.srdt_bo_gen &&
               surface_gen_hash == o.surface_gen_hash;
    }
};

struct FlatDescBindKeyHash {
    size_t operator()(const FlatDescBindKey &k) const noexcept {
        uint64_t h = k.pipeline_layout_hash ^ (k.srdt_bo_id * 0x9E3779B97F4A7C15ULL);
        h ^= (k.srdt_bo_gen * 0xBF58476D1CE4E5B9ULL);
        h ^= (k.surface_gen_hash * 0x94D049BB133111EBULL);
        h ^= (h >> 33);
        return static_cast<size_t>(h);
    }
};

/**
 * S3.4: Cached set of resolved VkDescriptorBufferInfo entries for a flat SRDT table.
 */
struct FlatDescBindEntry {
    FlatDescBindKey key{};
    std::vector<VkDescriptorBufferInfo> buffer_infos;
    std::vector<uint64_t> bdas;
    std::vector<void *> host_ptrs;
    uint32_t valid_mask = 0u;
    uint64_t as_gen = 0ULL;
    uint64_t lru_tick = 0ULL;
};

struct FlatDescResolverStats {
    uint64_t mru_hits = 0ULL;
    uint64_t binary_hits = 0ULL;
    uint64_t misses = 0ULL;
    uint64_t contig_run_hits = 0ULL;
    uint64_t host_span_hits = 0ULL;
    uint64_t mapped_va_span_hits = 0ULL;
    uint64_t bo_id_hits = 0ULL;
    uint64_t write_gen_bumps = 0ULL;
    uint64_t desc_bind_hits = 0ULL;
    uint64_t desc_bind_misses = 0ULL;
    size_t active_spans = 0u;
    size_t desc_bind_entries = 0u;
    uint64_t surf_zc_reads = 0ULL;
    uint64_t surf_zc_writes = 0ULL;
};

/**
 * Sprint 3 (S3.1 + S3.4): API-Directed Flat Descriptor & Span Resolver.
 *
 * Replaces PersistentGpuPageTable (gpu_pts_) lookups and linear RelaxedVaBacking
 * scans in PANTHOR_MMU_MODE=relaxed with a per-AS sorted non-overlapping span
 * table + 4-entry MRU cache and a 256-entry flat SRDT descriptor binding cache.
 *
 * Threading: Internally synchronized via a lightweight mutex (mu_) so
 * notify_va_map() on the application thread (DRM_PANTHOR_VM_BIND) never
 * contends with VulkanRuntime::exec_mu_ during shader compilation or draw
 * recording (v232 Sprint 4B.2).
 */
class FlatDescriptorResolver {
public:
    static constexpr uint32_t kMaxAs = 16u;
    static constexpr size_t kMruSize = 4u;
    static constexpr size_t kMaxDescBindCacheEntries = 256u;

    FlatDescriptorResolver() = default;

    /** Maps [va_start, va_start + size_bytes) in `as_nr`, splitting any overlapping spans. */
    void map_span(uint32_t as_nr,
                  uint64_t va_start,
                  size_t size_bytes,
                  void *host_ptr,
                  VkBuffer vk_buffer,
                  uint64_t vk_bda,
                  VkDeviceSize slab_offset,
                  uint64_t bo_id,
                  uint32_t perm_flags,
                  uint64_t bo_base_offset = 0ULL);

    /**
     * S4B.2: Backfills Vulkan buffer / BDA backing on an already-mapped span
     * (e.g. after lazy udmabuf chunk import on first GPU BDA demand) while
     * preserving existing perm_flags and write_gen.
     */
    bool update_span_vk_backing(uint32_t as_nr,
                                uint64_t va_start,
                                size_t size_bytes,
                                VkBuffer vk_buffer,
                                uint64_t vk_bda,
                                VkDeviceSize slab_offset,
                                uint64_t bo_id,
                                uint64_t bo_base_offset);

    /**
     * Unmaps [va_start, va_start + size_bytes) in `as_nr` (splitting partial overlaps).
     * Passing as_nr == UINT32_MAX clears across all ASes; va_start == 0 && size_bytes == SIZE_MAX
     * clears the entire AS.
     */
    void unmap_range(uint32_t as_nr, uint64_t va_start, size_t size_bytes);

    /** Clears all AS spans, MRU caches, and descriptor binding caches. */
    void clear_all();

    /** Increments write_gen on all spans overlapping [va_start, va_start + size_bytes). */
    void bump_write_gen(uint32_t as_nr, uint64_t va_start, size_t size_bytes);

    /** Increments write_gen on all spans across all ASes sharing `bo_id`. */
    void bump_bo_write_gen(uint64_t bo_id);

    /**
     * S3.1: Resolves a guest VA range directly into a VkDescriptorBufferInfo + BDA + host_ptr
     * in O(1) MRU / O(log N) binary search. Returns false if unmapped, missing permissions,
     * not backed by a VkBuffer, or spanning across non-contiguous Vulkan buffers.
     */
    bool resolve_buffer_info(uint32_t as_nr,
                             uint64_t guest_va,
                             size_t size_bytes,
                             uint32_t required_perms,
                             FlatBufferBinding *out) const;

    /**
     * Drop-in O(1)/O(log N) replacement for PersistentGpuPageTable::lookup_contig_run().
     * Resolves the longest contiguous BDA run starting at `start_va` up to `max_end_va`
     * with at least `required_perms`.
     */
    bool lookup_contig_run(uint32_t as_nr,
                           uint64_t start_va,
                           uint64_t max_end_va,
                           uint32_t required_perms,
                           uint64_t *out_bda,
                           size_t *out_bytes,
                           void **out_host_ptr = nullptr) const;

    /**
     * S3.5: Resolves a contiguous host-memory span starting at `guest_va` for direct
     * AFBC/linear/tiled readback and writeback without per-page vulkend_mem_read/write.
     * Succeeds even for non-UMA host-only mappings (vk_buffer == VK_NULL_HANDLE).
     * Returns true if at least `min_bytes` (or >= 1 byte when min_bytes == 0) are contiguous.
     */
    bool resolve_host_span(uint32_t as_nr,
                           uint64_t guest_va,
                           size_t min_bytes,
                           uint32_t required_perms,
                           void **out_host_ptr,
                           size_t *out_avail_bytes) const;

    /**
     * v234 S4C.1: Resolves the contiguous mapped guest-VA span starting at
     * `start_va` (up to `max_bytes`), coalescing adjacent spans whose
     * permissions satisfy `required_perms` (and optionally match the first
     * span's READ|WRITE permission mask when `exact_rw_match` is true).
     * Replaces 4 KiB per-page vulkend_mem_probe_page() loops in relaxed mode.
     */
    bool resolve_mapped_va_span(uint32_t as_nr,
                                uint64_t start_va,
                                size_t max_bytes,
                                uint32_t required_perms,
                                bool exact_rw_match,
                                uint32_t *out_perm_flags,
                                void **out_host_ptr,
                                size_t *out_span_bytes) const;

    /**
     * S3.2 / S3.3: Resolves stable BO identity (bo_id, bo_offset, write_gen) for a guest VA.
     */
    bool lookup_bo_identity(uint32_t as_nr,
                            uint64_t guest_va,
                            uint64_t *out_bo_id,
                            uint64_t *out_bo_offset,
                            uint64_t *out_write_gen,
                            void **out_host_ptr = nullptr) const;

    /** Returns the current mapping generation for `as_nr` (bumped on every map/unmap). */
    uint64_t as_generation(uint32_t as_nr) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return (as_nr < kMaxAs) ? as_gen_[as_nr] : 0ULL;
    }

    /** S3.4: Looks up a cached flat descriptor binding set for `as_nr`. */
    const FlatDescBindEntry *lookup_desc_binding(uint32_t as_nr, const FlatDescBindKey &key) const;

    /** v236 S4C.3a: Thread-safe by-value lookup copy of a cached flat descriptor binding set. */
    bool lookup_desc_binding_copy(uint32_t as_nr, const FlatDescBindKey &key, FlatDescBindEntry *out) const;

    /** S3.4: Stores/replaces a flat descriptor binding set for `as_nr` (LRU-bounded to 256). */
    void store_desc_binding(uint32_t as_nr, FlatDescBindEntry entry);

    /** Records a zero-copy surface readback or writeback via resolve_host_span(). */
    void note_surf_zc_read() const noexcept { surf_zc_reads_.fetch_add(1ULL, std::memory_order_relaxed); }
    void note_surf_zc_write() const noexcept { surf_zc_writes_.fetch_add(1ULL, std::memory_order_relaxed); }

    /** Returns telemetry snapshot. */
    FlatDescResolverStats get_stats() const;

private:
    struct MruSlot {
        uint64_t va_start = 0ULL;
        uint64_t va_end = 0ULL;
        size_t span_index = SIZE_MAX;
    };

    /** Finds index into spans_[as_nr] containing `va`, or SIZE_MAX if unmapped. Caller holds mu_. */
    size_t find_span_index(uint32_t as_nr, uint64_t va) const;
    void unmap_range_locked(uint32_t as_nr, uint64_t va_start, size_t size_bytes);
    void invalidate_mru(uint32_t as_nr) noexcept;
    void erase_desc_bind_for_as(uint32_t as_nr);

    mutable std::mutex mu_{};
    std::array<std::vector<FlatDescSpan>, kMaxAs> spans_{};
    std::array<uint64_t, kMaxAs> as_gen_{};
    mutable std::array<std::array<MruSlot, kMruSize>, kMaxAs> mru_{};
    mutable std::array<uint32_t, kMaxAs> mru_next_{};

    /* S3.4: Flat SRDT descriptor binding cache */
    mutable std::unordered_map<FlatDescBindKey, FlatDescBindEntry, FlatDescBindKeyHash> desc_bind_cache_{};
    mutable uint64_t desc_bind_lru_clock_ = 0ULL;

    /* Telemetry counters */
    mutable uint64_t mru_hits_ = 0ULL;
    mutable uint64_t binary_hits_ = 0ULL;
    mutable uint64_t misses_ = 0ULL;
    mutable uint64_t contig_run_hits_ = 0ULL;
    mutable uint64_t host_span_hits_ = 0ULL;
    mutable uint64_t mapped_va_span_hits_ = 0ULL;
    mutable uint64_t bo_id_hits_ = 0ULL;
    uint64_t write_gen_bumps_ = 0ULL;
    mutable uint64_t desc_bind_hits_ = 0ULL;
    mutable uint64_t desc_bind_misses_ = 0ULL;
    mutable std::atomic<uint64_t> surf_zc_reads_{0ULL};
    mutable std::atomic<uint64_t> surf_zc_writes_{0ULL};
};

/**
 * Thread-local accessor & RAII guard for the active FlatDescriptorResolver.
 * Scoped across exec_graphics_locked, exec_graphics_batch, exec_compute,
 * flush_batch_locked, and parse_srdt_locked so all relaxed-mode surface
 * readbacks, writebacks, and SRDT hashes share the same zero-copy host-span
 * fast path across translation units.
 */
const FlatDescriptorResolver *get_tls_flat_desc_resolver() noexcept;

class ScopedFlatDescResolver {
public:
    explicit ScopedFlatDescResolver(const FlatDescriptorResolver *r) noexcept;
    ~ScopedFlatDescResolver() noexcept;
    ScopedFlatDescResolver(const ScopedFlatDescResolver &) = delete;
    ScopedFlatDescResolver &operator=(const ScopedFlatDescResolver &) = delete;
private:
    const FlatDescriptorResolver *prev_ = nullptr;
};

}  // namespace vulkend::runtime

#endif /* VULKEND_FLAT_DESC_H */

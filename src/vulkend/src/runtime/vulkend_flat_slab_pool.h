#ifndef VULKEND_FLAT_SLAB_POOL_H_
#define VULKEND_FLAT_SLAB_POOL_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

namespace vulkend::runtime {

constexpr size_t kFlatSlabDefaultBytes = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kFlatRetiredDefaultMaxBytes = 256ULL * 1024ULL * 1024ULL;
constexpr size_t kFlatSlabPageBytes = 4096ULL;

/** Backing mode used when importing a 64 MiB memfd slab into Vulkan. */
enum class FlatSlabBackingKind : uint32_t {
    kNone = 0,
    kExtMemoryHost = 1,   /* VK_EXT_external_memory_host (zero-copy mmap import) */
    kExtMemoryFd = 2,     /* VK_KHR_external_memory_fd fallback */
    kHostVisibleFallback = 3, /* vkAllocateMemory + vkMapMemory fallback */
};

/** Vulkan allocation descriptor returned by FlatSlabVkOps for one slab. */
struct FlatSlabVkHandle {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize buf_offset_base = 0;
    uint64_t bda_base = 0ULL;
    void *fallback_host_ptr = nullptr; /* Non-null only for kHostVisibleFallback. */
    FlatSlabBackingKind kind = FlatSlabBackingKind::kNone;
    bool coherent = true;
};

/**
 * Decoupled Vulkan ops table for FlatSlabPool (mirrors GpuPtBufferOps).
 * Allows live VulkanRuntime wiring (VK_EXT_external_memory_host ->
 * VK_KHR_external_memory_fd -> host-visible fallback) and deterministic
 * unit tests without mocking all of VulkanRuntime.
 */
struct FlatSlabVkOps {
    /* Primary: zero-copy import of an mmap'd memfd host pointer. */
    std::function<bool(void *host_ptr, size_t size_bytes, FlatSlabVkHandle *out)>
        import_host_ptr;
    /* Secondary fallback: import dup'd memfd via VK_KHR_external_memory_fd. */
    std::function<bool(int memfd, size_t size_bytes, FlatSlabVkHandle *out)>
        import_ext_fd;
    /* Tertiary fallback: standard host-visible VkBuffer + vkMapMemory. */
    std::function<bool(size_t size_bytes, FlatSlabVkHandle *out)>
        alloc_host_visible;
    /* Destroy VkBuffer + VkDeviceMemory on slab teardown. */
    std::function<void(FlatSlabVkHandle *handle)>
        destroy_slab;
};

/** Per-BO suballocation descriptor exposing 1:1 CPU + GPU handles. */
struct FlatBoAlloc {
    uint64_t bo_id = 0ULL;
    void *host_ptr = nullptr;
    VkBuffer vk_buffer = VK_NULL_HANDLE;
    uint64_t vk_bda = 0ULL;
    VkDeviceSize slab_offset = 0;
    size_t size_bytes = 0u;
    uint32_t slab_index = 0u;
    int memfd = -1;            /* Borrowed slab memfd (owned by slab; do NOT close). */
    size_t memfd_offset = 0u;  /* Byte offset into slab memfd for guest mmap(). */
    FlatSlabBackingKind backing_kind = FlatSlabBackingKind::kNone;
};

/** Telemetry counters for FlatSlabPool and deferred epoch reclamation. */
struct FlatSlabPoolStats {
    uint64_t slabs_allocated = 0u;
    uint64_t total_slab_bytes = 0u;
    uint64_t active_bo_count = 0u;
    uint64_t active_bo_bytes = 0u;
    uint64_t alloc_count = 0u;
    uint64_t free_immediate_count = 0u;
    uint64_t deferred_retire_count = 0u;
    uint64_t reclaimed_count = 0u;
    uint64_t retired_queue_depth = 0u;
    uint64_t retired_bytes = 0u;
    uint64_t max_retired_bytes = 0u;
    uint64_t backpressure_hits = 0u;
    uint64_t ext_mem_host_slabs = 0u;
    uint64_t ext_mem_fd_slabs = 0u;
    uint64_t fallback_slabs = 0u;
};

/**
 * 64 MiB memfd + VK_EXT_external_memory_host (with VK_KHR_external_memory_fd
 * fallback) slab allocator and FIFO timeline-epoch deferred reclamation queue
 * for Relaxed ("API-Directed") MMU Mode (Sprint 2).
 */
class FlatSlabPool {
public:
    FlatSlabPool() = default;
    ~FlatSlabPool();

    FlatSlabPool(const FlatSlabPool &) = delete;
    FlatSlabPool &operator=(const FlatSlabPool &) = delete;

    /** Initialize pool with Vulkan callbacks, slab size, and backpressure cap. */
    bool init(const FlatSlabVkOps &ops,
              size_t slab_size_bytes = kFlatSlabDefaultBytes,
              size_t max_retired_bytes = kFlatRetiredDefaultMaxBytes);

    /** Drain all pending retired entries (invoking callbacks) and free all slabs. */
    void destroy();

    bool initialized() const;

    /** Allocate a page-aligned BO backed 1:1 by a host-visible VkBuffer slab. */
    bool alloc_bo(size_t size_bytes, FlatBoAlloc *out);

    /** Immediately return a BO to its slab free-list (caller guarantees GPU idle). */
    bool free_bo_immediate(uint64_t bo_id);

    /** Look up an active BO allocation by bo_id. */
    bool lookup_bo(uint64_t bo_id, FlatBoAlloc *out) const;

    /**
     * Resolve a host pointer inside any pool slab to its contiguous Vulkan
     * (VkBuffer, offset, BDA, run_bytes) span.
     */
    bool lookup_host_ptr(const void *ptr, size_t max_bytes,
                         VkBuffer *out_buf, VkDeviceSize *out_off,
                         uint64_t *out_bda, size_t *out_run_bytes) const;

    /**
     * Enqueue a BO for deferred reclamation once the host Vulkan timeline
     * semaphore reaches `retire_epoch`. If `retire_epoch == 0`, reclaims
     * immediately without waiting.
     */
    void retire_bo(uint64_t bo_id, uint64_t retire_epoch,
                   std::function<void()> on_reclaim = nullptr);

    /**
     * Enqueue an unmapped VA range (e.g. from ukshim_phys_arena or external BO)
     * for epoch-tracked deferred retirement so backpressure and deferred cleanup
     * callbacks work uniformly across both slab-pool and arena-backed BOs.
     */
    void retire_range(uint32_t as_nr, uint64_t guest_va, size_t size_bytes,
                      uint64_t retire_epoch,
                      std::function<void()> on_reclaim = nullptr);

    /**
     * Drain all FIFO entries whose `retire_epoch <= completed_epoch`.
     * Returns the number of entries reclaimed.
     */
    size_t reclaim_up_to_epoch(uint64_t completed_epoch);

    /** True when retired_bytes >= max_retired_bytes (backpressure watermark). */
    bool needs_backpressure() const;

    /** Record a backpressure stall event in telemetry. */
    void record_backpressure_hit();

    /**
     * Returns the retire_epoch of the oldest pending entry in the FIFO queue,
     * or 0 if the queue is empty.
     */
    uint64_t oldest_retired_epoch() const;

    void set_max_retired_bytes(size_t max_bytes);
    size_t max_retired_bytes() const;
    size_t retired_bytes() const;
    size_t retired_count() const;

    FlatSlabPoolStats get_stats() const;

private:
    struct FreeSpan {
        size_t offset = 0u;
        size_t size = 0u;
    };

    struct Slab {
        uint32_t index = 0u;
        int memfd = -1;
        void *host_base = nullptr;
        size_t size_bytes = 0u;
        bool host_base_is_mmap = false;
        FlatSlabVkHandle vk{};
        std::vector<FreeSpan> free_list;
    };

    struct RetiredEntry {
        uint64_t bo_id = 0ULL;      /* 0 for external/VA-range retirement */
        uint32_t as_nr = 0u;
        uint64_t guest_va = 0ULL;
        size_t size_bytes = 0u;
        uint64_t retire_epoch = 0ULL;
        std::function<void()> on_reclaim;
    };

    bool create_slab_locked(size_t min_bytes);
    bool release_bo_locked(uint64_t bo_id);
    static void insert_free_span_coalesced(std::vector<FreeSpan> &list,
                                           size_t offset, size_t size);

    mutable std::mutex mu_;
    bool initialized_ = false;
    FlatSlabVkOps ops_{};
    size_t slab_size_bytes_ = kFlatSlabDefaultBytes;
    size_t max_retired_bytes_ = kFlatRetiredDefaultMaxBytes;
    uint64_t next_bo_id_ = 1ULL;

    std::vector<Slab> slabs_;
    std::unordered_map<uint64_t, FlatBoAlloc> active_bos_;
    std::deque<RetiredEntry> retired_queue_;

    uint64_t active_bo_bytes_ = 0u;
    uint64_t retired_bytes_ = 0u;
    uint64_t alloc_count_ = 0u;
    uint64_t free_immediate_count_ = 0u;
    uint64_t deferred_retire_count_ = 0u;
    uint64_t reclaimed_count_ = 0u;
    uint64_t backpressure_hits_ = 0u;
    uint64_t ext_mem_host_slabs_ = 0u;
    uint64_t ext_mem_fd_slabs_ = 0u;
    uint64_t fallback_slabs_ = 0u;
};

/** Parse VULKEND_RETIRED_BO_MAX_MB (default 256 MiB, clamped >= 1 MiB). */
size_t flat_slab_parse_max_retired_bytes_env();

} // namespace vulkend::runtime

#endif /* VULKEND_FLAT_SLAB_POOL_H_ */

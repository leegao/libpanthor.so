#ifndef VULKEND_GPU_PT_H_
#define VULKEND_GPU_PT_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

#include "vulkend/vulkend_mem.h"

namespace vulkend::runtime {

constexpr uint32_t kGpuPtL1DefaultSlots = 16384u;
constexpr uint32_t kGpuPtL2Entries = VULKEND_BDA_RADIX_L2_ENTRIES;
constexpr size_t kGpuPtL2Bytes = VULKEND_BDA_RADIX_L2_BYTES;
constexpr uint32_t kGpuPtL2ChunkLeaves = 512u;
constexpr size_t kGpuPtScratchBytes = 4096u;

constexpr uint64_t kGpuPtPteValid = 1ULL << 0;
constexpr uint64_t kGpuPtPteRead = 1ULL << 1;
constexpr uint64_t kGpuPtPteWrite = 1ULL << 2;
constexpr uint64_t kGpuPtPteExec = 1ULL << 3;
constexpr uint64_t kGpuPtPteGenShift = 4u;
constexpr uint64_t kGpuPtPteGenMask = 0xFFULL << kGpuPtPteGenShift;
constexpr uint64_t kGpuPtPteAddrMask = ~0xFFFULL;

/** GPU-visible host-coherent buffer with 64-bit buffer device address. */
struct GpuPtBuffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *mapped = nullptr;
    uint64_t bda = 0ULL;
    size_t size = 0u;
};

/** Allocator callbacks decoupling page table storage from VulkanRuntime. */
struct GpuPtBufferOps {
    std::function<bool(size_t bytes, GpuPtBuffer *out)> alloc_coherent_bda;
    std::function<void(GpuPtBuffer *buf)> free_buffer;
};

/** Snapshot of persistent GPU page table metrics for diagnostics and tests. */
struct GpuPtStats {
    uint64_t mapped_pages = 0u;
    uint64_t l2_leaves_allocated = 0u;
    uint64_t l2_chunks_allocated = 0u;
    uint64_t generation = 0u;
    uint64_t map_calls = 0u;
    uint64_t unmap_calls = 0u;
};

/**
 * Per-device 4 KiB zero-filled readable/writable blackhole page.
 * Unmapped or permission-denied GPU translations redirect here so a bad
 * guest VA can never trigger a host GPU VM fault or VK_ERROR_DEVICE_LOST.
 */
class PersistentGpuScratchPage {
public:
    bool init(const GpuPtBufferOps &ops);
    void destroy(const GpuPtBufferOps &ops);

    bool valid() const { return buf_.bda != 0ULL && buf_.mapped != nullptr; }
    uint64_t bda() const { return buf_.bda; }
    void *mapped() const { return buf_.mapped; }

private:
    GpuPtBuffer buf_{};
};

/**
 * VM_BIND-synchronized persistent 2-level GPU radix page table for one
 * guest address space (as_nr).
 *
 * L1 is a power-of-two open-addressed hash directory (default 16,384 x 16B =
 * 256 KiB) mapping a 26-bit 4 MiB region tag (vpn >> 10) to the 64-bit BDA
 * of an 8 KiB L2 leaf table. L2 leaves are slab-allocated from persistent
 * 4 MiB chunks (512 leaves per chunk = 2 GiB coverage per chunk).
 *
 * All CPU probes and lookups read only cached host shadow copies; the GPU
 * HOST_VISIBLE | HOST_COHERENT buffers are write-only from the CPU to avoid
 * uncached/WC read stalls on discrete GPUs.
 */
class PersistentGpuPageTable {
public:
    bool init(const GpuPtBufferOps &ops,
              uint64_t scratch_page_bda,
              uint32_t l1_slots = kGpuPtL1DefaultSlots);
    void destroy(const GpuPtBufferOps &ops);

    bool initialized() const { return initialized_; }
    uint64_t l1_bda() const { return l1_buf_.bda; }
    uint64_t scratch_page_bda() const { return scratch_page_bda_; }
    uint32_t l1_slots() const { return l1_slots_; }
    GpuPtStats stats() const { return stats_; }

    /**
     * Maps a contiguous [guest_va, guest_va + size_bytes) range to contiguous
     * host UMA BDA [host_bda, host_bda + size_bytes). Both addresses must be
     * 4 KiB aligned. Returns false on invalid arguments or pool exhaustion.
     */
    bool map_range(const GpuPtBufferOps &ops,
                   uint64_t guest_va,
                   uint64_t host_bda,
                   size_t size_bytes,
                   uint32_t perm_flags,
                   uint32_t *out_new_l2_leaves = nullptr);

    /**
     * Clears PTEs covering [guest_va, guest_va + size_bytes). Callers must
     * drain any in-flight GPU batches before invoking unmap_range() to avoid
     * use-after-free in active shaders. Returns the number of valid pages
     * cleared.
     */
    uint64_t unmap_range(uint64_t guest_va, size_t size_bytes);

    /**
     * Clears every valid PTE in this address space (used when an AS slot is
     * unmapped or re-bound to a different VM on AS_COMMAND_UPDATE).
     */
    uint64_t clear_all();

    /**
     * Translates guest_va using the CPU shadow tables with the exact 2-level
     * radix walk formula used by shaders. Returns scratch_page_bda + offset
     * (never 0) and sets *out_faulted = true if unmapped or lacking permissions.
     */
    uint64_t translate_cpu(uint64_t guest_va,
                           uint32_t required_perm,
                           bool *out_faulted = nullptr) const;

    /**
     * Fast-path lookup for contiguous mapped host UMA BDA runs starting at
     * page_va (up to page_end) with required_perm satisfied. Reads only CPU
     * shadow PTEs. Returns false if page_va is not mapped or lacks permissions.
     */
    bool lookup_contig_run(uint64_t page_va,
                           uint64_t page_end,
                           uint32_t required_perm,
                           uint64_t *out_host_bda,
                           size_t *out_bytes) const;

    /**
     * Diagnostic/test verifier that performs the 2-level walk directly against
     * the GPU-visible mapped L1 and L2 VkBuffers.
     */
    bool verify_gpu_walk(uint64_t guest_va,
                         uint32_t required_perm,
                         uint64_t *out_bda,
                         bool *out_faulted = nullptr) const;

    static uint32_t l1_hash_index(uint64_t l1_key, uint32_t slot_count);
    static uint64_t encode_pte(uint64_t host_bda, uint32_t perm_flags, uint64_t generation);

private:
    struct L2LeafRecord {
        uint32_t chunk_idx = 0u;
        uint32_t leaf_in_chunk = 0u;
        uint64_t l2_bda = 0ULL;
        uint64_t *gpu_ptes = nullptr;
        std::vector<uint64_t> cpu_ptes;
        uint32_t valid_count = 0u;
    };

    L2LeafRecord *get_or_alloc_leaf(const GpuPtBufferOps &ops,
                                    uint64_t l1_tag,
                                    bool *out_newly_allocated);
    bool alloc_l2_chunk(const GpuPtBufferOps &ops);
    bool publish_l1_slot(uint64_t l1_key, uint64_t l2_bda);
    static bool pte_perm_ok(uint64_t pte, uint32_t required_perm);

    bool initialized_ = false;
    uint32_t l1_slots_ = 0u;
    uint64_t scratch_page_bda_ = 0ULL;
    GpuPtBuffer l1_buf_{};
    std::vector<vulkend_bda_hash_slot_t> l1_shadow_;
    std::vector<GpuPtBuffer> l2_chunks_;
    uint32_t next_chunk_leaf_ = 0u;
    std::unordered_map<uint64_t, L2LeafRecord> leaves_;
    GpuPtStats stats_{};
};

} // namespace vulkend::runtime

#endif // VULKEND_GPU_PT_H_

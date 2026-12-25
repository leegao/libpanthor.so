#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace vulkend::rt {

/**
 * Callback invoked on the dedicated fault-broker thread when a guest CPU
 * read/write traps on a PROT_NONE demand-paged surface.
 *
 * The callback must flush the single dirty resident surface identified by
 * (as_nr, guest_va) from host GPU VRAM into [host_ptr, host_ptr + size_bytes),
 * calling mprotect(host_ptr, size_bytes, PROT_READ | PROT_WRITE) immediately
 * before writing the final bytes.
 */
using DemandD2HCallback = bool (*)(void *user, uint32_t as_nr, uint64_t guest_va,
                                   void *host_ptr, size_t size_bytes);

/**
 * Phase 7B: Demand-paged lazy D2H manager using PROT_NONE + fault-broker thread.
 *
 * Design invariants:
 *  - Only page-aligned regions (length >= host_page_size, aligned to page size)
 *    are armed so unrelated guest CPU allocations sharing a page are unaffected.
 *  - The SIGSEGV handler is strictly async-signal-safe: it CASes the matching
 *    slot to FAULTING, writes the slot index to an internal pipe, and waits for
 *    the dedicated fault-broker thread to complete the Vulkan D2H copy and
 *    restore PROT_READ | PROT_WRITE.
 *  - Unmatched SIGSEGV addresses chain directly to the previously installed
 *    handler (WriteWatchManager and Wine SEH safe).
 *  - Kill-switch: VULKEND_DEMAND_D2H=0 disables all PROT_NONE arming.
 */
class DemandD2HManager {
public:
    DemandD2HManager() = default;
    ~DemandD2HManager();

    DemandD2HManager(const DemandD2HManager &) = delete;
    DemandD2HManager &operator=(const DemandD2HManager &) = delete;

    void set_enabled(bool enabled) { enabled_ = enabled; }
    bool enabled() const { return enabled_; }
    bool self_test_passed() const { return self_test_ok_; }

    void set_callback(DemandD2HCallback cb, void *user) {
        cb_ = cb;
        cb_user_ = user;
    }

    /**
     * Arms mprotect(PROT_NONE) on [host_ptr, host_ptr + size_bytes).
     * Returns false if disabled, unaligned, too small, table full, or self-test failed.
     */
    bool arm_region(uint32_t as_nr, uint64_t guest_va, void *host_ptr, size_t size_bytes);

    /** Restores PROT_READ | PROT_WRITE and clears any armed slot matching (as_nr, guest_va). */
    void disarm_by_va(uint32_t as_nr, uint64_t guest_va);

    /** Restores PROT_READ | PROT_WRITE and clears any armed slot matching host_ptr. */
    void disarm_region(void *host_ptr, size_t size_bytes);

    /** Restores PROT_READ | PROT_WRITE on all slots owned by this manager. */
    void disarm_all();

    /** Returns true if (as_nr, guest_va) is currently armed in this manager. */
    bool is_armed(uint32_t as_nr, uint64_t guest_va) const;

    /** Returns true if any slot owned by this manager is currently armed or faulting. */
    bool has_armed() const { return armed_count_.load(std::memory_order_acquire) != 0u; }

    uint64_t fault_count() const { return fault_count_.load(std::memory_order_relaxed); }

private:
    bool ensure_initialized();
    friend void demand_d2h_handle_slot_on_broker(size_t idx);

    bool enabled_ = false;
    bool init_attempted_ = false;
    bool self_test_ok_ = false;
    DemandD2HCallback cb_ = nullptr;
    void *cb_user_ = nullptr;
    std::atomic<uint64_t> fault_count_{0};
    std::atomic<uint32_t> armed_count_{0};
};

} // namespace vulkend::rt

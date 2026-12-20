#pragma once

#include <cstddef>
#include <cstdint>

namespace vulkend::rt {

/**
 * Phase 6D (Workstream P3): Async-signal-safe mprotect(PROT_READ) write-watch
 * dirty tracker for CPU-mmapped guest BOs.
 *
 * Design invariants:
 *  - Only page-aligned regions (length >= 4096, aligned to page size) are
 *    ever write-protected so unrelated CPU data sharing a 4 KiB page is never
 *    affected.
 *  - SIGSEGV handler is installed lazily with SA_SIGINFO and chains directly
 *    to any previously installed handler (Wine SEH safe) when si_addr is not
 *    in an armed slot.
 *  - Regions that fault > 2 times within 4 frames are automatically promoted
 *    to DYNAMIC and skipped for future mprotect calls to prevent fault storms.
 *  - Kill-switch: VULKEND_WRITE_WATCH=0 disables all mprotect calls.
 */
class WriteWatchManager {
public:
    WriteWatchManager() = default;
    ~WriteWatchManager();

    void set_enabled(bool enabled) { enabled_ = enabled; }
    bool enabled() const { return enabled_; }
    bool self_test_passed() const { return self_test_ok_; }

    /**
     * Attempts to arm mprotect(PROT_READ) on [host_ptr, host_ptr + size_bytes).
     * Returns true and writes *out_gen on success. Returns false if disabled,
     * unaligned, too small, table full, self-test failed, or promoted DYNAMIC.
     */
    bool arm_region(void *host_ptr, size_t size_bytes, uint64_t frame_seq, uint64_t *out_gen);

    /**
     * O(1) lock-free dirty check: returns true iff [host_ptr, host_ptr + size_bytes)
     * is still ARMED with generation == expected_gen (zero guest bytes read).
     */
    bool is_clean(const void *host_ptr, size_t size_bytes, uint64_t expected_gen) const;

    /** Restores PROT_READ | PROT_WRITE on a specific region (if armed) and clears its slot. */
    void unarm_region(void *host_ptr, size_t size_bytes);

    /** Restores PROT_READ | PROT_WRITE on all armed regions owned by this manager. */
    void unarm_all();

    /** Diagnostic counters for tests & VULKEND_PROFILE. */
    uint64_t dynamic_promotions() const { return dynamic_promotions_; }

private:
    bool ensure_handler_installed();

    bool enabled_ = false;
    bool init_attempted_ = false;
    bool self_test_ok_ = false;
    uint64_t dynamic_promotions_ = 0;
};

} // namespace vulkend::rt

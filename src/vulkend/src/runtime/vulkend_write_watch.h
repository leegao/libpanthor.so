#pragma once

#include <cstddef>
#include <cstdint>

namespace vulkend::rt {

enum class WriteWatchMode {
    kMprotect = 0,
    kUffd = 1,
    kAuto = 2,
};

/**
 * Dirty-page write-watch tracker for CPU-mmapped guest BOs and resident RTs/textures.
 *
 * Supports two backends:
 *  - kMprotect (default): async-signal-safe mprotect(PROT_READ) + SA_SIGINFO
 *    SIGSEGV handler that chains to any prior handler (Wine SEH safe).
 *  - kUffd (opt-in / auto): Linux userfaultfd UFFDIO_WRITEPROTECT handled on a
 *    dedicated background thread (zero SIGSEGV delivery to Wine SEH), falling
 *    back cleanly to kMprotect if userfaultfd WP is unavailable in the kernel.
 *
 * Design invariants:
 *  - Only page-aligned regions (length >= page_size, aligned to page_size) are
 *    ever write-protected so unrelated CPU data sharing a page is never touched.
 *  - Regions that fault >= 2 times within 4 frames are promoted to DYNAMIC and
 *    skipped for future arming to prevent fault storms.
 *  - Callers doing internal CPU writebacks (e.g. D2H memcpy) must call
 *    unarm_region() first so internal writes do not trigger false DYNAMIC promotion.
 */
class WriteWatchManager {
public:
    WriteWatchManager() = default;
    ~WriteWatchManager();

    void set_enabled(bool enabled) { enabled_ = enabled; }
    bool enabled() const { return enabled_; }
    void set_mode(WriteWatchMode mode) { requested_mode_ = mode; }
    WriteWatchMode active_mode() const { return active_mode_; }
    bool self_test_passed() const { return self_test_ok_; }

    /**
     * Attempts to arm write-protection on [host_ptr, host_ptr + size_bytes).
     * Returns true and writes *out_gen on success. Returns false if disabled,
     * unaligned, too small, table full, self-test failed, or promoted DYNAMIC.
     */
    bool arm_region(void *host_ptr, size_t size_bytes, uint64_t frame_seq, uint64_t *out_gen,
                    int32_t *out_slot_idx = nullptr);

    /**
     * Lock-free dirty check using armed-slot bitmap: returns true iff [host_ptr, host_ptr + size_bytes)
     * is still ARMED with generation == expected_gen (zero guest bytes read).
     */
    bool is_clean(const void *host_ptr, size_t size_bytes, uint64_t expected_gen) const;

    /**
     * Direct O(1) lock-free dirty check using cached slot index from arm_region().
     * Falls back to is_clean() if slot_idx is out of range.
     */
    bool is_clean_slot(int32_t slot_idx, const void *host_ptr, size_t size_bytes,
                       uint64_t expected_gen) const;

    /** Restores read-write access on a specific region (if armed) and clears its slot. */
    void unarm_region(void *host_ptr, size_t size_bytes);

    /** Restores read-write access on all armed regions owned by this manager. */
    void unarm_all();

    /** Diagnostic helpers for tests & VULKEND_PROFILE. */
    uint64_t dynamic_promotions() const { return dynamic_promotions_; }
    bool is_dynamic(const void *host_ptr, size_t size_bytes) const;

private:
    bool ensure_backend_ready();

    bool enabled_ = false;
    bool init_attempted_ = false;
    bool self_test_ok_ = false;
    WriteWatchMode requested_mode_ = WriteWatchMode::kMprotect;
    WriteWatchMode active_mode_ = WriteWatchMode::kMprotect;
    uint64_t dynamic_promotions_ = 0;
};

} // namespace vulkend::rt

#include "vulkend_write_watch.h"

#include <atomic>
#include <csignal>
#include <cstring>
#include <mutex>
#include <sys/mman.h>
#include <unistd.h>

namespace vulkend::rt {

namespace {

static constexpr size_t kMaxWatchSlots = 256u;
static constexpr uint32_t kSlotFree = 0u;
static constexpr uint32_t kSlotArmed = 1u;
static constexpr uint32_t kSlotTripped = 2u;
static constexpr uint32_t kSlotBusy = 3u;

struct WatchSlot {
    std::atomic<uint32_t> state{kSlotFree};
    std::atomic<uintptr_t> lo{0};
    std::atomic<uintptr_t> hi{0};
    std::atomic<uint64_t> gen{1};
    const void *owner = nullptr;
    uint32_t fault_count_window = 0;
    uint64_t window_start_frame = 0;
    bool is_dynamic = false;
};

static WatchSlot g_slots[kMaxWatchSlots];
static std::mutex g_ww_mu;
static std::atomic<bool> g_handler_installed{false};
static bool g_handler_verified = false;
static struct sigaction g_old_sa{};

static size_t host_page_size() {
    static const size_t ps = []() {
        long v = sysconf(_SC_PAGESIZE);
        return (v > 0) ? static_cast<size_t>(v) : 4096u;
    }();
    return ps;
}

static void write_watch_segv_handler(int sig, siginfo_t *si, void *ucontext) {
    if (si && si->si_code == SEGV_ACCERR && si->si_addr != nullptr) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(si->si_addr);
        bool handled = false;
        for (size_t i = 0; i < kMaxWatchSlots; ++i) {
            if (g_slots[i].state.load(std::memory_order_acquire) != kSlotArmed) {
                continue;
            }
            const uintptr_t lo = g_slots[i].lo.load(std::memory_order_relaxed);
            const uintptr_t hi = g_slots[i].hi.load(std::memory_order_relaxed);
            if (addr >= lo && addr < hi) {
                /* Async-signal-safe mprotect restore; scan all slots sharing this host page. */
                (void)mprotect(reinterpret_cast<void *>(lo), hi - lo, PROT_READ | PROT_WRITE);
                g_slots[i].gen.fetch_add(1u, std::memory_order_release);
                g_slots[i].state.store(kSlotTripped, std::memory_order_release);
                handled = true;
            }
        }
        if (handled) return;
    }

    /* Not one of our watched pages: chain to prior SIGSEGV handler (Wine SEH safe). */
    if ((g_old_sa.sa_flags & SA_SIGINFO) && g_old_sa.sa_sigaction) {
        g_old_sa.sa_sigaction(sig, si, ucontext);
        return;
    }
    if (g_old_sa.sa_handler != SIG_DFL && g_old_sa.sa_handler != SIG_IGN && g_old_sa.sa_handler != nullptr) {
        g_old_sa.sa_handler(sig);
        return;
    }
    struct sigaction dfl{};
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    sigaction(sig, &dfl, nullptr);
    raise(sig);
}

static bool install_and_self_test_global() {
    std::lock_guard<std::mutex> lock(g_ww_mu);
    if (g_handler_installed.load(std::memory_order_acquire)) {
        return g_handler_verified;
    }

    struct sigaction sa{};
    sa.sa_sigaction = write_watch_segv_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    if (sigaction(SIGSEGV, &sa, &g_old_sa) != 0) {
        g_handler_installed.store(true, std::memory_order_release);
        g_handler_verified = false;
        return false;
    }
    g_handler_installed.store(true, std::memory_order_release);

    /* One-time self-test: verify our SIGSEGV handler catches SEGV_ACCERR and restores R/W. */
    const size_t ps = host_page_size();
    void *test_page = mmap(nullptr, ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (test_page == MAP_FAILED) {
        g_handler_verified = false;
        return false;
    }

    /* Use slot 0 temporarily (still under g_ww_mu before any user armed a slot). */
    size_t test_idx = kMaxWatchSlots;
    for (size_t i = 0; i < kMaxWatchSlots; ++i) {
        if (g_slots[i].state.load(std::memory_order_relaxed) == kSlotFree) {
            test_idx = i;
            break;
        }
    }
    if (test_idx == kMaxWatchSlots) {
        munmap(test_page, ps);
        g_handler_verified = false;
        return false;
    }

    const uintptr_t lo = reinterpret_cast<uintptr_t>(test_page);
    g_slots[test_idx].state.store(kSlotBusy, std::memory_order_relaxed);
    g_slots[test_idx].lo.store(lo, std::memory_order_relaxed);
    g_slots[test_idx].hi.store(lo + ps, std::memory_order_relaxed);
    const uint64_t before_gen = g_slots[test_idx].gen.load(std::memory_order_relaxed);
    g_slots[test_idx].state.store(kSlotArmed, std::memory_order_release);

    bool ok = false;
    if (mprotect(test_page, ps, PROT_READ) == 0) {
        auto *vp = static_cast<volatile uint32_t *>(test_page);
        *vp = 0x5A5A5A5Au;
        const uint32_t st = g_slots[test_idx].state.load(std::memory_order_acquire);
        const uint64_t after_gen = g_slots[test_idx].gen.load(std::memory_order_acquire);
        ok = (st == kSlotTripped && after_gen == before_gen + 1u && *vp == 0x5A5A5A5Au);
    }

    g_slots[test_idx].state.store(kSlotFree, std::memory_order_release);
    g_slots[test_idx].lo.store(0, std::memory_order_relaxed);
    g_slots[test_idx].hi.store(0, std::memory_order_relaxed);
    munmap(test_page, ps);

    g_handler_verified = ok;
    return ok;
}

} // namespace

WriteWatchManager::~WriteWatchManager() {
    unarm_all();
}

bool WriteWatchManager::ensure_handler_installed() {
    if (init_attempted_) return self_test_ok_;
    init_attempted_ = true;
    self_test_ok_ = install_and_self_test_global();
    return self_test_ok_;
}

bool WriteWatchManager::arm_region(void *host_ptr, size_t size_bytes,
                                   uint64_t frame_seq, uint64_t *out_gen) {
    if (!enabled_ || !host_ptr || !out_gen) return false;
    const size_t ps = host_page_size();
    const uintptr_t lo = reinterpret_cast<uintptr_t>(host_ptr);
    if (size_bytes < ps || (lo & (ps - 1u)) != 0u || (size_bytes & (ps - 1u)) != 0u) {
        /* Never mprotect sub-page or unaligned regions that might share a page
         * with unrelated CPU data structures. */
        return false;
    }
    if (!ensure_handler_installed()) return false;

    const uintptr_t hi = lo + size_bytes;
    std::lock_guard<std::mutex> lock(g_ww_mu);

    /* Find existing slot for this exact region, or an empty slot. */
    size_t idx = kMaxWatchSlots;
    size_t free_idx = kMaxWatchSlots;
    for (size_t i = 0; i < kMaxWatchSlots; ++i) {
        const uint32_t st = g_slots[i].state.load(std::memory_order_acquire);
        if (st == kSlotFree) {
            if (free_idx == kMaxWatchSlots) free_idx = i;
            continue;
        }
        const uintptr_t slo = g_slots[i].lo.load(std::memory_order_relaxed);
        const uintptr_t shi = g_slots[i].hi.load(std::memory_order_relaxed);
        if (slo == lo && shi == hi && g_slots[i].owner == this) {
            idx = i;
            break;
        }
        /* Reject overlapping watched ranges to avoid conflicting mprotect states. */
        if (lo < shi && hi > slo) {
            return false;
        }
    }

    if (idx != kMaxWatchSlots) {
        WatchSlot &s = g_slots[idx];
        if (s.is_dynamic) {
            return false;
        }
        const uint32_t st = s.state.load(std::memory_order_acquire);
        if (st == kSlotArmed) {
            *out_gen = s.gen.load(std::memory_order_acquire);
            return true;
        }
        if (st == kSlotTripped) {
            /* Phase 8D: DXVK ring-buffer fast-promotion: >= 2 faults within <= 4 frames -> DYNAMIC. */
            if (s.fault_count_window == 0u || frame_seq > s.window_start_frame + 4u) {
                s.window_start_frame = frame_seq;
                s.fault_count_window = 1u;
            } else {
                s.fault_count_window++;
                if (s.fault_count_window >= 2u) {
                    s.is_dynamic = true;
                    dynamic_promotions_++;
                    return false;
                }
            }
        }
    } else {
        if (free_idx == kMaxWatchSlots) return false;
        idx = free_idx;
        WatchSlot &s = g_slots[idx];
        s.owner = this;
        s.fault_count_window = 0u;
        s.window_start_frame = frame_seq;
        s.is_dynamic = false;
    }

    WatchSlot &s = g_slots[idx];
    s.state.store(kSlotBusy, std::memory_order_relaxed);
    s.lo.store(lo, std::memory_order_relaxed);
    s.hi.store(hi, std::memory_order_relaxed);
    const uint64_t new_gen = s.gen.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    s.state.store(kSlotArmed, std::memory_order_release);

    if (mprotect(host_ptr, size_bytes, PROT_READ) != 0) {
        s.state.store(kSlotFree, std::memory_order_release);
        s.lo.store(0, std::memory_order_relaxed);
        s.hi.store(0, std::memory_order_relaxed);
        s.owner = nullptr;
        return false;
    }

    *out_gen = new_gen;
    return true;
}

bool WriteWatchManager::is_clean(const void *host_ptr, size_t size_bytes, uint64_t expected_gen) const {
    if (!enabled_ || !host_ptr || expected_gen == 0u) return false;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(host_ptr);
    const uintptr_t hi = lo + size_bytes;
    for (size_t i = 0; i < kMaxWatchSlots; ++i) {
        if (g_slots[i].state.load(std::memory_order_acquire) != kSlotArmed) {
            continue;
        }
        if (g_slots[i].lo.load(std::memory_order_relaxed) == lo &&
            g_slots[i].hi.load(std::memory_order_relaxed) == hi &&
            g_slots[i].gen.load(std::memory_order_acquire) == expected_gen) {
            return true;
        }
    }
    return false;
}

void WriteWatchManager::unarm_region(void *host_ptr, size_t size_bytes) {
    if (!host_ptr || size_bytes == 0u) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(host_ptr);
    const uintptr_t hi = lo + size_bytes;
    std::lock_guard<std::mutex> lock(g_ww_mu);
    for (size_t i = 0; i < kMaxWatchSlots; ++i) {
        const uint32_t st = g_slots[i].state.load(std::memory_order_acquire);
        if (st == kSlotFree) continue;
        if (g_slots[i].owner == this &&
            g_slots[i].lo.load(std::memory_order_relaxed) == lo &&
            g_slots[i].hi.load(std::memory_order_relaxed) == hi) {
            if (st == kSlotArmed) {
                (void)mprotect(reinterpret_cast<void *>(lo), hi - lo, PROT_READ | PROT_WRITE);
            }
            g_slots[i].state.store(kSlotFree, std::memory_order_release);
            g_slots[i].lo.store(0, std::memory_order_relaxed);
            g_slots[i].hi.store(0, std::memory_order_relaxed);
            g_slots[i].owner = nullptr;
            g_slots[i].is_dynamic = false;
            return;
        }
    }
}

void WriteWatchManager::unarm_all() {
    std::lock_guard<std::mutex> lock(g_ww_mu);
    for (size_t i = 0; i < kMaxWatchSlots; ++i) {
        const uint32_t st = g_slots[i].state.load(std::memory_order_acquire);
        if (st == kSlotFree || g_slots[i].owner != this) continue;
        if (st == kSlotArmed) {
            const uintptr_t lo = g_slots[i].lo.load(std::memory_order_relaxed);
            const uintptr_t hi = g_slots[i].hi.load(std::memory_order_relaxed);
            if (lo != 0u && hi > lo) {
                (void)mprotect(reinterpret_cast<void *>(lo), hi - lo, PROT_READ | PROT_WRITE);
            }
        }
        g_slots[i].state.store(kSlotFree, std::memory_order_release);
        g_slots[i].lo.store(0, std::memory_order_relaxed);
        g_slots[i].hi.store(0, std::memory_order_relaxed);
        g_slots[i].owner = nullptr;
        g_slots[i].is_dynamic = false;
    }
}

} // namespace vulkend::rt

#include "vulkend_write_watch.h"

#include <atomic>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <linux/userfaultfd.h>
#include <mutex>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

namespace vulkend::rt {

namespace {

static constexpr size_t kMaxWatchSlots = 1024u;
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
    bool uses_uffd = false;
};

static WatchSlot g_slots[kMaxWatchSlots];
static constexpr size_t kArmedBitmapWords = kMaxWatchSlots / 64u;
static std::atomic<uint64_t> g_armed_bitmap[kArmedBitmapWords];
static std::mutex g_ww_mu;

static inline void armed_bitmap_set(size_t idx) {
    g_armed_bitmap[idx >> 6].fetch_or(1ULL << (idx & 63u), std::memory_order_release);
}

static inline void armed_bitmap_clear(size_t idx) {
    g_armed_bitmap[idx >> 6].fetch_and(~(1ULL << (idx & 63u)), std::memory_order_release);
}

/* mprotect + SIGSEGV backend state */
static std::atomic<bool> g_handler_installed{false};
static bool g_handler_verified = false;
static struct sigaction g_old_sa{};

/* userfaultfd UFFDIO_WRITEPROTECT backend state */
static std::atomic<bool> g_uffd_attempted{false};
static bool g_uffd_verified = false;
static int g_uffd_fd = -1;
static std::atomic<bool> g_uffd_thread_running{false};
static std::thread g_uffd_thread;

static size_t host_page_size() {
    static const size_t ps = []() {
        long v = sysconf(_SC_PAGESIZE);
        return (v > 0) ? static_cast<size_t>(v) : 4096u;
    }();
    return ps;
}

static bool uffd_set_wp(uintptr_t lo, size_t len, bool enable_wp) {
    if (g_uffd_fd < 0 || len == 0u) return false;
    struct uffdio_writeprotect wp{};
    wp.range.start = static_cast<__u64>(lo);
    wp.range.len = static_cast<__u64>(len);
    wp.mode = enable_wp ? UFFDIO_WRITEPROTECT_MODE_WP : 0u;
    return ioctl(g_uffd_fd, UFFDIO_WRITEPROTECT, &wp) == 0;
}

static bool uffd_register_range(uintptr_t lo, size_t len) {
    if (g_uffd_fd < 0 || len == 0u) return false;
    struct uffdio_register reg{};
    reg.range.start = static_cast<__u64>(lo);
    reg.range.len = static_cast<__u64>(len);
    reg.mode = UFFDIO_REGISTER_MODE_WP;
    if (ioctl(g_uffd_fd, UFFDIO_REGISTER, &reg) != 0) {
        return false;
    }
    return (reg.ioctls & (1ULL << _UFFDIO_WRITEPROTECT)) != 0ULL;
}

static void uffd_unregister_range(uintptr_t lo, size_t len) {
    if (g_uffd_fd < 0 || len == 0u) return;
    struct uffdio_range r{};
    r.start = static_cast<__u64>(lo);
    r.len = static_cast<__u64>(len);
    (void)ioctl(g_uffd_fd, UFFDIO_UNREGISTER, &r);
}

static void uffd_handler_loop() {
    const size_t ps = host_page_size();
    struct pollfd pfd{};
    pfd.fd = g_uffd_fd;
    pfd.events = POLLIN;
    while (g_uffd_thread_running.load(std::memory_order_acquire)) {
        int prc = poll(&pfd, 1, 50);
        if (prc <= 0) continue;
        struct uffd_msg msg{};
        ssize_t n = read(g_uffd_fd, &msg, sizeof(msg));
        if (n != static_cast<ssize_t>(sizeof(msg))) continue;
        if (msg.event != UFFD_EVENT_PAGEFAULT) continue;
        const uintptr_t addr = static_cast<uintptr_t>(msg.arg.pagefault.address);
        bool matched = false;
        for (size_t i = 0; i < kMaxWatchSlots; ++i) {
            if (g_slots[i].state.load(std::memory_order_acquire) != kSlotArmed) {
                continue;
            }
            if (!g_slots[i].uses_uffd) continue;
            const uintptr_t lo = g_slots[i].lo.load(std::memory_order_relaxed);
            const uintptr_t hi = g_slots[i].hi.load(std::memory_order_relaxed);
            if (addr >= lo && addr < hi) {
                /* Update slot state/gen/bitmap BEFORE unprotecting so the woken
                 * faulting thread never observes stale kSlotArmed/old gen. */
                g_slots[i].gen.fetch_add(1u, std::memory_order_release);
                g_slots[i].state.store(kSlotTripped, std::memory_order_release);
                armed_bitmap_clear(i);
                (void)uffd_set_wp(lo, hi - lo, false);
                matched = true;
            }
        }
        if (!matched) {
            /* Always unprotect the faulting page so no thread ever deadlocks. */
            const uintptr_t page = addr & ~(ps - 1u);
            (void)uffd_set_wp(page, ps, false);
        }
    }
}

static bool init_and_self_test_uffd_global() {
    std::lock_guard<std::mutex> lock(g_ww_mu);
    if (g_uffd_attempted.load(std::memory_order_acquire)) {
        return g_uffd_verified;
    }
    g_uffd_attempted.store(true, std::memory_order_release);

    int fd = static_cast<int>(syscall(__NR_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY));
    if (fd < 0) {
        fd = static_cast<int>(syscall(__NR_userfaultfd, O_CLOEXEC | O_NONBLOCK));
    }
    if (fd < 0) {
        g_uffd_verified = false;
        return false;
    }

    struct uffdio_api api{};
    api.api = UFFD_API;
    api.features = UFFD_FEATURE_PAGEFAULT_FLAG_WP;
    if (ioctl(fd, UFFDIO_API, &api) != 0 ||
        (api.features & UFFD_FEATURE_PAGEFAULT_FLAG_WP) == 0u) {
        close(fd);
        g_uffd_verified = false;
        return false;
    }

    const size_t ps = host_page_size();
    void *test_page = mmap(nullptr, ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (test_page == MAP_FAILED) {
        close(fd);
        g_uffd_verified = false;
        return false;
    }
    /* Fault the anonymous page in before WP registration. */
    std::memset(test_page, 0, ps);

    size_t test_idx = kMaxWatchSlots;
    for (size_t i = 0; i < kMaxWatchSlots; ++i) {
        if (g_slots[i].state.load(std::memory_order_relaxed) == kSlotFree) {
            test_idx = i;
            break;
        }
    }
    if (test_idx == kMaxWatchSlots) {
        munmap(test_page, ps);
        close(fd);
        g_uffd_verified = false;
        return false;
    }

    g_uffd_fd = fd;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(test_page);
    if (!uffd_register_range(lo, ps)) {
        g_uffd_fd = -1;
        munmap(test_page, ps);
        close(fd);
        g_uffd_verified = false;
        return false;
    }

    g_slots[test_idx].state.store(kSlotBusy, std::memory_order_relaxed);
    g_slots[test_idx].lo.store(lo, std::memory_order_relaxed);
    g_slots[test_idx].hi.store(lo + ps, std::memory_order_relaxed);
    g_slots[test_idx].uses_uffd = true;
    const uint64_t before_gen = g_slots[test_idx].gen.load(std::memory_order_relaxed);
    g_slots[test_idx].state.store(kSlotArmed, std::memory_order_release);

    g_uffd_thread_running.store(true, std::memory_order_release);
    g_uffd_thread = std::thread(uffd_handler_loop);
    g_uffd_thread.detach();

    bool ok = false;
    if (uffd_set_wp(lo, ps, true)) {
        auto *vp = static_cast<volatile uint32_t *>(test_page);
        *vp = 0x5A5A5A5Au;
        const uint32_t st = g_slots[test_idx].state.load(std::memory_order_acquire);
        const uint64_t after_gen = g_slots[test_idx].gen.load(std::memory_order_acquire);
        ok = (st == kSlotTripped && after_gen == before_gen + 1u && *vp == 0x5A5A5A5Au);
    }

    uffd_unregister_range(lo, ps);
    g_slots[test_idx].state.store(kSlotFree, std::memory_order_release);
    g_slots[test_idx].lo.store(0, std::memory_order_relaxed);
    g_slots[test_idx].hi.store(0, std::memory_order_relaxed);
    g_slots[test_idx].uses_uffd = false;
    munmap(test_page, ps);

    if (!ok) {
        g_uffd_thread_running.store(false, std::memory_order_release);
        close(g_uffd_fd);
        g_uffd_fd = -1;
    }
    g_uffd_verified = ok;
    return ok;
}

static void write_watch_segv_handler(int sig, siginfo_t *si, void *ucontext) {
    if (si && si->si_code == SEGV_ACCERR && si->si_addr != nullptr) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(si->si_addr);
        bool handled = false;
        for (size_t i = 0; i < kMaxWatchSlots; ++i) {
            if (g_slots[i].state.load(std::memory_order_acquire) != kSlotArmed) {
                continue;
            }
            if (g_slots[i].uses_uffd) continue;
            const uintptr_t lo = g_slots[i].lo.load(std::memory_order_relaxed);
            const uintptr_t hi = g_slots[i].hi.load(std::memory_order_relaxed);
            if (addr >= lo && addr < hi) {
                /* Async-signal-safe mprotect restore; scan all slots sharing this host page. */
                (void)mprotect(reinterpret_cast<void *>(lo), hi - lo, PROT_READ | PROT_WRITE);
                g_slots[i].gen.fetch_add(1u, std::memory_order_release);
                g_slots[i].state.store(kSlotTripped, std::memory_order_release);
                armed_bitmap_clear(i);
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

static bool install_and_self_test_mprotect_locked() {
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
    g_slots[test_idx].uses_uffd = false;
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

static bool install_and_self_test_mprotect_global() {
    std::lock_guard<std::mutex> lock(g_ww_mu);
    return install_and_self_test_mprotect_locked();
}

} // namespace

WriteWatchManager::~WriteWatchManager() {
    unarm_all();
}

bool WriteWatchManager::ensure_backend_ready() {
    if (init_attempted_) return self_test_ok_;
    init_attempted_ = true;
    if (requested_mode_ == WriteWatchMode::kUffd || requested_mode_ == WriteWatchMode::kAuto) {
        if (init_and_self_test_uffd_global()) {
            active_mode_ = WriteWatchMode::kUffd;
            self_test_ok_ = true;
            return true;
        }
    }
    if (install_and_self_test_mprotect_global()) {
        active_mode_ = WriteWatchMode::kMprotect;
        self_test_ok_ = true;
        return true;
    }
    self_test_ok_ = false;
    return false;
}

bool WriteWatchManager::arm_region(void *host_ptr, size_t size_bytes,
                                   uint64_t frame_seq, uint64_t *out_gen,
                                   int32_t *out_slot_idx) {
    if (!enabled_ || !host_ptr || !out_gen) return false;
    const size_t ps = host_page_size();
    const uintptr_t lo = reinterpret_cast<uintptr_t>(host_ptr);
    if (size_bytes < ps || (lo & (ps - 1u)) != 0u || (size_bytes & (ps - 1u)) != 0u) {
        /* Never write-protect sub-page or unaligned regions that might share a page
         * with unrelated CPU data structures. */
        return false;
    }
    if (!ensure_backend_ready()) return false;

    const uintptr_t hi = lo + size_bytes;
    std::lock_guard<std::mutex> lock(g_ww_mu);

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
        /* Reject overlapping watched ranges to avoid conflicting protection states. */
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
            if (out_slot_idx) *out_slot_idx = static_cast<int32_t>(idx);
            return true;
        }
        if (st == kSlotTripped) {
            /* DXVK ring-buffer fast-promotion: >= 2 faults within <= 4 frames -> DYNAMIC. */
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
        s.uses_uffd = false;
    }

    WatchSlot &s = g_slots[idx];
    const bool try_uffd = (active_mode_ == WriteWatchMode::kUffd && g_uffd_fd >= 0);
    s.state.store(kSlotBusy, std::memory_order_relaxed);
    s.lo.store(lo, std::memory_order_relaxed);
    s.hi.store(hi, std::memory_order_relaxed);
    s.uses_uffd = try_uffd;
    const uint64_t new_gen = s.gen.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    s.state.store(kSlotArmed, std::memory_order_release);
    armed_bitmap_set(idx);

    bool armed_ok = false;
    if (try_uffd) {
        if (uffd_register_range(lo, size_bytes) && uffd_set_wp(lo, size_bytes, true)) {
            armed_ok = true;
        } else {
            /* Some VMAs (e.g. older-kernel shmem) reject UFFDIO_REGISTER_MODE_WP;
             * fall back seamlessly to mprotect on this slot if SIGSEGV handler is ready. */
            uffd_unregister_range(lo, size_bytes);
            if (g_handler_verified || install_and_self_test_mprotect_locked()) {
                s.uses_uffd = false;
                armed_ok = (mprotect(host_ptr, size_bytes, PROT_READ) == 0);
            }
        }
    } else {
        armed_ok = (mprotect(host_ptr, size_bytes, PROT_READ) == 0);
    }

    if (!armed_ok) {
        armed_bitmap_clear(idx);
        s.state.store(kSlotFree, std::memory_order_release);
        s.lo.store(0, std::memory_order_relaxed);
        s.hi.store(0, std::memory_order_relaxed);
        s.owner = nullptr;
        s.uses_uffd = false;
        return false;
    }

    *out_gen = new_gen;
    if (out_slot_idx) *out_slot_idx = static_cast<int32_t>(idx);
    return true;
}

bool WriteWatchManager::is_clean_slot(int32_t slot_idx, const void *host_ptr, size_t size_bytes,
                                      uint64_t expected_gen) const {
    if (!enabled_ || !host_ptr || expected_gen == 0u) return false;
    if (slot_idx >= 0 && static_cast<size_t>(slot_idx) < kMaxWatchSlots) {
        const WatchSlot &s = g_slots[static_cast<size_t>(slot_idx)];
        const uintptr_t lo = reinterpret_cast<uintptr_t>(host_ptr);
        const uintptr_t hi = lo + size_bytes;
        if (s.state.load(std::memory_order_acquire) == kSlotArmed &&
            s.lo.load(std::memory_order_relaxed) == lo &&
            s.hi.load(std::memory_order_relaxed) == hi &&
            s.gen.load(std::memory_order_acquire) == expected_gen) {
            return true;
        }
        return false;
    }
    return is_clean(host_ptr, size_bytes, expected_gen);
}

bool WriteWatchManager::is_clean(const void *host_ptr, size_t size_bytes, uint64_t expected_gen) const {
    if (!enabled_ || !host_ptr || expected_gen == 0u) return false;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(host_ptr);
    const uintptr_t hi = lo + size_bytes;
    for (size_t w = 0; w < kArmedBitmapWords; ++w) {
        uint64_t mask = g_armed_bitmap[w].load(std::memory_order_acquire);
        while (mask != 0ULL) {
            const unsigned bit = static_cast<unsigned>(__builtin_ctzll(mask));
            mask &= (mask - 1ULL);
            const size_t i = (w << 6) + bit;
            if (g_slots[i].state.load(std::memory_order_acquire) != kSlotArmed) {
                continue;
            }
            if (g_slots[i].lo.load(std::memory_order_relaxed) == lo &&
                g_slots[i].hi.load(std::memory_order_relaxed) == hi &&
                g_slots[i].gen.load(std::memory_order_acquire) == expected_gen) {
                return true;
            }
        }
    }
    return false;
}

bool WriteWatchManager::is_dynamic(const void *host_ptr, size_t size_bytes) const {
    if (!host_ptr || size_bytes == 0u) return false;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(host_ptr);
    const uintptr_t hi = lo + size_bytes;
    std::lock_guard<std::mutex> lock(g_ww_mu);
    for (size_t i = 0; i < kMaxWatchSlots; ++i) {
        if (g_slots[i].state.load(std::memory_order_acquire) == kSlotFree) continue;
        if (g_slots[i].owner == this &&
            g_slots[i].lo.load(std::memory_order_relaxed) == lo &&
            g_slots[i].hi.load(std::memory_order_relaxed) == hi) {
            return g_slots[i].is_dynamic;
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
            if (g_slots[i].uses_uffd) {
                if (st == kSlotArmed) {
                    (void)uffd_set_wp(lo, hi - lo, false);
                }
                uffd_unregister_range(lo, hi - lo);
            } else if (st == kSlotArmed) {
                (void)mprotect(reinterpret_cast<void *>(lo), hi - lo, PROT_READ | PROT_WRITE);
            }
            armed_bitmap_clear(i);
            g_slots[i].state.store(kSlotFree, std::memory_order_release);
            g_slots[i].lo.store(0, std::memory_order_relaxed);
            g_slots[i].hi.store(0, std::memory_order_relaxed);
            g_slots[i].owner = nullptr;
            g_slots[i].is_dynamic = false;
            g_slots[i].uses_uffd = false;
            return;
        }
    }
}

void WriteWatchManager::unarm_all() {
    std::lock_guard<std::mutex> lock(g_ww_mu);
    for (size_t i = 0; i < kMaxWatchSlots; ++i) {
        const uint32_t st = g_slots[i].state.load(std::memory_order_acquire);
        if (st == kSlotFree || g_slots[i].owner != this) continue;
        const uintptr_t lo = g_slots[i].lo.load(std::memory_order_relaxed);
        const uintptr_t hi = g_slots[i].hi.load(std::memory_order_relaxed);
        if (lo != 0u && hi > lo) {
            if (g_slots[i].uses_uffd) {
                if (st == kSlotArmed) {
                    (void)uffd_set_wp(lo, hi - lo, false);
                }
                uffd_unregister_range(lo, hi - lo);
            } else if (st == kSlotArmed) {
                (void)mprotect(reinterpret_cast<void *>(lo), hi - lo, PROT_READ | PROT_WRITE);
            }
        }
        armed_bitmap_clear(i);
        g_slots[i].state.store(kSlotFree, std::memory_order_release);
        g_slots[i].lo.store(0, std::memory_order_relaxed);
        g_slots[i].hi.store(0, std::memory_order_relaxed);
        g_slots[i].owner = nullptr;
        g_slots[i].is_dynamic = false;
        g_slots[i].uses_uffd = false;
    }
}

} // namespace vulkend::rt

#include "vulkend_demand_d2h.h"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace vulkend::rt {

void demand_d2h_handle_slot_on_broker(size_t idx);

namespace {

static constexpr size_t kMaxDemandSlots = 64u;
static constexpr uint32_t kSlotFree = 0u;
static constexpr uint32_t kSlotArmed = 1u;
static constexpr uint32_t kSlotFaulting = 2u;
static constexpr uint32_t kSlotBusy = 3u;

struct DemandSlot {
    std::atomic<uint32_t> state{kSlotFree};
    std::atomic<uintptr_t> lo{0};
    std::atomic<uintptr_t> hi{0};
    uint32_t as_nr = 0;
    uint64_t guest_va = 0;
    DemandD2HManager *owner = nullptr;
};

static DemandSlot g_slots[kMaxDemandSlots];
static std::mutex g_dd_mu;
static std::atomic<bool> g_installed{false};
static bool g_verified = false;
static struct sigaction g_old_sa{};
static int g_req_pipe[2] = {-1, -1};
static std::atomic<bool> g_broker_started{false};

static size_t host_page_size() {
    static const size_t ps = []() {
        long v = sysconf(_SC_PAGESIZE);
        return (v > 0) ? static_cast<size_t>(v) : 4096u;
    }();
    return ps;
}

static void demand_d2h_segv_handler(int sig, siginfo_t *si, void *ucontext) {
    if (si && si->si_code == SEGV_ACCERR && si->si_addr != nullptr) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(si->si_addr);
        for (size_t i = 0; i < kMaxDemandSlots; ++i) {
            uint32_t st = g_slots[i].state.load(std::memory_order_acquire);
            if (st != kSlotArmed && st != kSlotFaulting) continue;
            const uintptr_t lo = g_slots[i].lo.load(std::memory_order_relaxed);
            const uintptr_t hi = g_slots[i].hi.load(std::memory_order_relaxed);
            if (addr < lo || addr >= hi) continue;

            if (st == kSlotArmed) {
                uint32_t expected = kSlotArmed;
                if (g_slots[i].state.compare_exchange_strong(
                        expected, kSlotFaulting, std::memory_order_acq_rel)) {
                    const uint8_t idx = static_cast<uint8_t>(i);
                    ssize_t wr = 0;
                    do {
                        wr = ::write(g_req_pipe[1], &idx, 1u);
                    } while (wr < 0 && errno == EINTR);
                }
            }
            /* Async-signal-safe wait until the fault-broker thread resolves the page. */
            struct timespec ts{};
            ts.tv_sec = 0;
            ts.tv_nsec = 50000; /* 50 us */
            while (g_slots[i].state.load(std::memory_order_acquire) == kSlotFaulting) {
                (void)::nanosleep(&ts, nullptr);
            }
            return;
        }
    }

    /* Not one of our demand-paged surfaces: chain to prior handler (WriteWatch / Wine SEH). */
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

static void broker_thread_main() {
    for (;;) {
        uint8_t idx = 0xFFu;
        ssize_t n = ::read(g_req_pipe[0], &idx, 1u);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        if (idx >= kMaxDemandSlots) continue;
        demand_d2h_handle_slot_on_broker(static_cast<size_t>(idx));
    }
}

static bool self_test_cb(void *user, uint32_t /*as_nr*/, uint64_t /*guest_va*/,
                         void *host_ptr, size_t size_bytes) {
    (void)mprotect(host_ptr, size_bytes, PROT_READ | PROT_WRITE);
    auto *p = static_cast<uint32_t *>(host_ptr);
    *p = 0xCAFEBABEu;
    auto *hit = static_cast<std::atomic<bool> *>(user);
    if (hit) hit->store(true, std::memory_order_release);
    return true;
}

static bool install_and_self_test_global() {
    std::lock_guard<std::mutex> lock(g_dd_mu);
    if (g_installed.load(std::memory_order_acquire)) {
        return g_verified;
    }

    if (::pipe(g_req_pipe) != 0) {
        g_installed.store(true, std::memory_order_release);
        g_verified = false;
        return false;
    }
    (void)::fcntl(g_req_pipe[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(g_req_pipe[1], F_SETFD, FD_CLOEXEC);

    if (!g_broker_started.exchange(true, std::memory_order_acq_rel)) {
        std::thread(broker_thread_main).detach();
    }

    struct sigaction sa{};
    sa.sa_sigaction = demand_d2h_segv_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    if (sigaction(SIGSEGV, &sa, &g_old_sa) != 0) {
        g_installed.store(true, std::memory_order_release);
        g_verified = false;
        return false;
    }
    g_installed.store(true, std::memory_order_release);

    /* One-time self-test: PROT_NONE read traps -> broker fills magic -> reader sees magic. */
    const size_t ps = host_page_size();
    void *test_page = mmap(nullptr, ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (test_page == MAP_FAILED) {
        g_verified = false;
        return false;
    }
    std::memset(test_page, 0, ps);

    DemandD2HManager dummy_mgr;
    std::atomic<bool> cb_hit{false};
    dummy_mgr.set_callback(self_test_cb, &cb_hit);

    const uintptr_t lo = reinterpret_cast<uintptr_t>(test_page);
    g_slots[0].state.store(kSlotBusy, std::memory_order_relaxed);
    g_slots[0].lo.store(lo, std::memory_order_relaxed);
    g_slots[0].hi.store(lo + ps, std::memory_order_relaxed);
    g_slots[0].as_nr = 0;
    g_slots[0].guest_va = 0x1000u;
    g_slots[0].owner = &dummy_mgr;
    g_slots[0].state.store(kSlotArmed, std::memory_order_release);

    bool ok = false;
    if (mprotect(test_page, ps, PROT_NONE) == 0) {
        const volatile uint32_t *vp = static_cast<const volatile uint32_t *>(test_page);
        uint32_t val = *vp;
        ok = cb_hit.load(std::memory_order_acquire) && (val == 0xCAFEBABEu);
    }

    (void)mprotect(test_page, ps, PROT_READ | PROT_WRITE);
    g_slots[0].state.store(kSlotFree, std::memory_order_release);
    g_slots[0].lo.store(0, std::memory_order_relaxed);
    g_slots[0].hi.store(0, std::memory_order_relaxed);
    g_slots[0].owner = nullptr;
    munmap(test_page, ps);

    g_verified = ok;
    return ok;
}

} // namespace

void demand_d2h_handle_slot_on_broker(size_t idx) {
    DemandSlot &s = g_slots[idx];
    if (s.state.load(std::memory_order_acquire) != kSlotFaulting) return;

    const uintptr_t lo = s.lo.load(std::memory_order_relaxed);
    const uintptr_t hi = s.hi.load(std::memory_order_relaxed);
    void *ptr = reinterpret_cast<void *>(lo);
    const size_t len = (hi > lo) ? (hi - lo) : 0u;
    DemandD2HManager *owner = s.owner;
    const uint32_t as_nr = s.as_nr;
    const uint64_t guest_va = s.guest_va;

    if (owner && owner->cb_ && ptr && len > 0u) {
        (void)owner->cb_(owner->cb_user_, as_nr, guest_va, ptr, len);
        owner->fault_count_.fetch_add(1u, std::memory_order_relaxed);
        owner->armed_count_.fetch_sub(1u, std::memory_order_acq_rel);
    }
    /* Always guarantee R/W is restored so the faulting thread can never re-trap. */
    if (ptr && len > 0u) {
        (void)mprotect(ptr, len, PROT_READ | PROT_WRITE);
    }
    s.lo.store(0, std::memory_order_relaxed);
    s.hi.store(0, std::memory_order_relaxed);
    s.owner = nullptr;
    s.state.store(kSlotFree, std::memory_order_release);
}

DemandD2HManager::~DemandD2HManager() {
    disarm_all();
}

bool DemandD2HManager::ensure_initialized() {
    if (init_attempted_) return self_test_ok_;
    init_attempted_ = true;
    self_test_ok_ = install_and_self_test_global();
    return self_test_ok_;
}

bool DemandD2HManager::arm_region(uint32_t as_nr, uint64_t guest_va,
                                  void *host_ptr, size_t size_bytes) {
    if (!enabled_ || !cb_ || !host_ptr) return false;
    const size_t ps = host_page_size();
    const uintptr_t lo = reinterpret_cast<uintptr_t>(host_ptr);
    if (size_bytes < ps || (lo & (ps - 1u)) != 0u || (size_bytes & (ps - 1u)) != 0u) {
        return false;
    }
    if (!ensure_initialized()) return false;

    const uintptr_t hi = lo + size_bytes;
    std::lock_guard<std::mutex> lock(g_dd_mu);

    size_t free_idx = kMaxDemandSlots;
    for (size_t i = 0; i < kMaxDemandSlots; ++i) {
        const uint32_t st = g_slots[i].state.load(std::memory_order_acquire);
        if (st == kSlotFree) {
            if (free_idx == kMaxDemandSlots) free_idx = i;
            continue;
        }
        const uintptr_t slo = g_slots[i].lo.load(std::memory_order_relaxed);
        const uintptr_t shi = g_slots[i].hi.load(std::memory_order_relaxed);
        if (slo == lo && shi == hi && g_slots[i].owner == this && st == kSlotArmed) {
            return true;
        }
        if (lo < shi && hi > slo) {
            return false;
        }
    }
    if (free_idx == kMaxDemandSlots) return false;

    DemandSlot &s = g_slots[free_idx];
    s.state.store(kSlotBusy, std::memory_order_relaxed);
    s.lo.store(lo, std::memory_order_relaxed);
    s.hi.store(hi, std::memory_order_relaxed);
    s.as_nr = as_nr;
    s.guest_va = guest_va;
    s.owner = this;
    s.state.store(kSlotArmed, std::memory_order_release);

    armed_count_.fetch_add(1u, std::memory_order_acq_rel);
    if (mprotect(host_ptr, size_bytes, PROT_NONE) != 0) {
        armed_count_.fetch_sub(1u, std::memory_order_acq_rel);
        s.state.store(kSlotFree, std::memory_order_release);
        s.lo.store(0, std::memory_order_relaxed);
        s.hi.store(0, std::memory_order_relaxed);
        s.owner = nullptr;
        return false;
    }
    return true;
}

void DemandD2HManager::disarm_by_va(uint32_t as_nr, uint64_t guest_va) {
    if (!init_attempted_ || armed_count_.load(std::memory_order_acquire) == 0u) return;
    uint8_t faulting[kMaxDemandSlots];
    size_t n_faulting = 0u;
    {
        std::lock_guard<std::mutex> lock(g_dd_mu);
        for (size_t i = 0; i < kMaxDemandSlots; ++i) {
            if (g_slots[i].owner != this) continue;
            if ((as_nr != UINT32_MAX && g_slots[i].as_nr != as_nr) || g_slots[i].guest_va != guest_va) continue;
            uint32_t expected = kSlotArmed;
            if (g_slots[i].state.compare_exchange_strong(expected, kSlotBusy, std::memory_order_acq_rel)) {
                const uintptr_t lo = g_slots[i].lo.load(std::memory_order_relaxed);
                const uintptr_t hi = g_slots[i].hi.load(std::memory_order_relaxed);
                if (lo && hi > lo) {
                    (void)mprotect(reinterpret_cast<void *>(lo), hi - lo, PROT_READ | PROT_WRITE);
                }
                g_slots[i].lo.store(0, std::memory_order_relaxed);
                g_slots[i].hi.store(0, std::memory_order_relaxed);
                g_slots[i].owner = nullptr;
                g_slots[i].state.store(kSlotFree, std::memory_order_release);
                armed_count_.fetch_sub(1u, std::memory_order_acq_rel);
            } else if (expected == kSlotFaulting) {
                faulting[n_faulting++] = static_cast<uint8_t>(i);
            }
        }
    }
    /* Wait outside g_dd_mu so arm_region() under exec_mu_ cannot form a 3-way deadlock
     * with the broker thread (broker waits for exec_mu_, arm_region waits for g_dd_mu). */
    for (size_t k = 0; k < n_faulting; ++k) {
        DemandSlot &s = g_slots[faulting[k]];
        while (s.state.load(std::memory_order_acquire) == kSlotFaulting) {
            struct timespec ts{0, 50000};
            (void)::nanosleep(&ts, nullptr);
        }
    }
}

void DemandD2HManager::disarm_region(void *host_ptr, size_t size_bytes) {
    if (!init_attempted_ || !host_ptr || size_bytes == 0u || armed_count_.load(std::memory_order_acquire) == 0u) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(host_ptr);
    const uintptr_t hi = lo + size_bytes;
    uint8_t faulting[kMaxDemandSlots];
    size_t n_faulting = 0u;
    {
        std::lock_guard<std::mutex> lock(g_dd_mu);
        for (size_t i = 0; i < kMaxDemandSlots; ++i) {
            if (g_slots[i].owner != this) continue;
            const uintptr_t slo = g_slots[i].lo.load(std::memory_order_relaxed);
            const uintptr_t shi = g_slots[i].hi.load(std::memory_order_relaxed);
            if (lo >= shi || hi <= slo) continue;
            uint32_t expected = kSlotArmed;
            if (g_slots[i].state.compare_exchange_strong(expected, kSlotBusy, std::memory_order_acq_rel)) {
                if (slo && shi > slo) {
                    (void)mprotect(reinterpret_cast<void *>(slo), shi - slo, PROT_READ | PROT_WRITE);
                }
                g_slots[i].lo.store(0, std::memory_order_relaxed);
                g_slots[i].hi.store(0, std::memory_order_relaxed);
                g_slots[i].owner = nullptr;
                g_slots[i].state.store(kSlotFree, std::memory_order_release);
                armed_count_.fetch_sub(1u, std::memory_order_acq_rel);
            } else if (expected == kSlotFaulting) {
                faulting[n_faulting++] = static_cast<uint8_t>(i);
            }
        }
    }
    for (size_t k = 0; k < n_faulting; ++k) {
        DemandSlot &s = g_slots[faulting[k]];
        while (s.state.load(std::memory_order_acquire) == kSlotFaulting) {
            struct timespec ts{0, 50000};
            (void)::nanosleep(&ts, nullptr);
        }
    }
}

void DemandD2HManager::disarm_all() {
    if (!init_attempted_ || armed_count_.load(std::memory_order_acquire) == 0u) return;
    uint8_t faulting[kMaxDemandSlots];
    size_t n_faulting = 0u;
    {
        std::lock_guard<std::mutex> lock(g_dd_mu);
        for (size_t i = 0; i < kMaxDemandSlots; ++i) {
            if (g_slots[i].owner != this) continue;
            uint32_t expected = kSlotArmed;
            if (g_slots[i].state.compare_exchange_strong(expected, kSlotBusy, std::memory_order_acq_rel)) {
                const uintptr_t lo = g_slots[i].lo.load(std::memory_order_relaxed);
                const uintptr_t hi = g_slots[i].hi.load(std::memory_order_relaxed);
                if (lo && hi > lo) {
                    (void)mprotect(reinterpret_cast<void *>(lo), hi - lo, PROT_READ | PROT_WRITE);
                }
                g_slots[i].lo.store(0, std::memory_order_relaxed);
                g_slots[i].hi.store(0, std::memory_order_relaxed);
                g_slots[i].owner = nullptr;
                g_slots[i].state.store(kSlotFree, std::memory_order_release);
                armed_count_.fetch_sub(1u, std::memory_order_acq_rel);
            } else if (expected == kSlotFaulting) {
                faulting[n_faulting++] = static_cast<uint8_t>(i);
            }
        }
    }
    for (size_t k = 0; k < n_faulting; ++k) {
        DemandSlot &s = g_slots[faulting[k]];
        while (s.state.load(std::memory_order_acquire) == kSlotFaulting) {
            struct timespec ts{0, 50000};
            (void)::nanosleep(&ts, nullptr);
        }
    }
}

bool DemandD2HManager::is_armed(uint32_t as_nr, uint64_t guest_va) const {
    if (!init_attempted_) return false;
    for (size_t i = 0; i < kMaxDemandSlots; ++i) {
        if (g_slots[i].owner == this &&
            g_slots[i].state.load(std::memory_order_acquire) == kSlotArmed &&
            g_slots[i].as_nr == as_nr && g_slots[i].guest_va == guest_va) {
            return true;
        }
    }
    return false;
}

} // namespace vulkend::rt

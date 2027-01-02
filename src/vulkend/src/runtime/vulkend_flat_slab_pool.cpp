#include "vulkend_flat_slab_pool.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace vulkend::runtime {

static inline size_t align_up_page(size_t sz) {
    if (sz == 0u) return kFlatSlabPageBytes;
    return (sz + kFlatSlabPageBytes - 1u) & ~(kFlatSlabPageBytes - 1u);
}

size_t flat_slab_parse_max_retired_bytes_env() {
    const char *env = std::getenv("VULKEND_RETIRED_BO_MAX_MB");
    if (!env || env[0] == '\0') return kFlatRetiredDefaultMaxBytes;
    char *end = nullptr;
    unsigned long long mb = std::strtoull(env, &end, 10);
    if (!end || *end != '\0' || mb == 0ULL) return kFlatRetiredDefaultMaxBytes;
    if (mb > 16384ULL) mb = 16384ULL;
    return static_cast<size_t>(mb) * 1024ULL * 1024ULL;
}

FlatSlabPool::~FlatSlabPool() {
    destroy();
}

bool FlatSlabPool::init(const FlatSlabVkOps &ops,
                        size_t slab_size_bytes,
                        size_t max_retired_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    if (initialized_) return true;
    ops_ = ops;
    slab_size_bytes_ = align_up_page(slab_size_bytes ? slab_size_bytes : kFlatSlabDefaultBytes);
    max_retired_bytes_ = (max_retired_bytes >= kFlatSlabPageBytes)
                             ? max_retired_bytes
                             : kFlatRetiredDefaultMaxBytes;
    initialized_ = true;
    return true;
}

void FlatSlabPool::destroy() {
    std::vector<std::function<void()>> callbacks;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!initialized_ && slabs_.empty() && retired_queue_.empty()) return;

        while (!retired_queue_.empty()) {
            RetiredEntry e = std::move(retired_queue_.front());
            retired_queue_.pop_front();
            if (e.bo_id != 0ULL) {
                (void)release_bo_locked(e.bo_id);
            }
            if (e.size_bytes <= retired_bytes_)
                retired_bytes_ -= e.size_bytes;
            else
                retired_bytes_ = 0u;
            reclaimed_count_++;
            if (e.on_reclaim) callbacks.push_back(std::move(e.on_reclaim));
        }

        active_bos_.clear();
        active_bo_bytes_ = 0u;

        for (auto &slab : slabs_) {
            if (ops_.destroy_slab &&
                (slab.vk.buffer != VK_NULL_HANDLE || slab.vk.memory != VK_NULL_HANDLE)) {
                ops_.destroy_slab(&slab.vk);
            }
#if defined(__linux__)
            if (slab.host_base && slab.host_base_is_mmap) {
                munmap(slab.host_base, slab.size_bytes);
            }
            if (slab.memfd >= 0) {
                close(slab.memfd);
            }
#endif
            slab.host_base = nullptr;
            slab.memfd = -1;
        }
        slabs_.clear();
        initialized_ = false;
    }
    for (auto &cb : callbacks) {
        cb();
    }
}

bool FlatSlabPool::initialized() const {
    std::lock_guard<std::mutex> lock(mu_);
    return initialized_;
}

void FlatSlabPool::insert_free_span_coalesced(std::vector<FreeSpan> &list,
                                              size_t offset, size_t size) {
    if (size == 0u) return;
    auto it = std::lower_bound(
        list.begin(), list.end(), offset,
        [](const FreeSpan &s, size_t off) { return s.offset < off; });

    it = list.insert(it, FreeSpan{offset, size});

    /* Coalesce with next span if contiguous. */
    if (it + 1 != list.end() && it->offset + it->size == (it + 1)->offset) {
        it->size += (it + 1)->size;
        list.erase(it + 1);
    }
    /* Coalesce with previous span if contiguous. */
    if (it != list.begin()) {
        auto prev = it - 1;
        if (prev->offset + prev->size == it->offset) {
            prev->size += it->size;
            list.erase(it);
        }
    }
}

bool FlatSlabPool::create_slab_locked(size_t min_bytes) {
    const size_t slab_sz = std::max(slab_size_bytes_, align_up_page(min_bytes));
    int fd = -1;
    void *mapped = nullptr;
    bool is_mmap = false;

#if defined(__linux__)
    fd = memfd_create("vulkend_flat_slab", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (fd < 0) {
        fd = memfd_create("vulkend_flat_slab", MFD_CLOEXEC);
    }
    if (fd >= 0) {
        if (ftruncate(fd, static_cast<off_t>(slab_sz)) != 0) {
            close(fd);
            fd = -1;
        } else {
            (void)fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK);
            void *p = mmap(nullptr, slab_sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (p != MAP_FAILED) {
                mapped = p;
                is_mmap = true;
            } else {
                close(fd);
                fd = -1;
            }
        }
    }
#endif

    FlatSlabVkHandle vkh{};
    bool vk_ok = false;

    /* 1. Primary path: VK_EXT_external_memory_host (zero-copy mmap import). */
    if (!vk_ok && mapped && ops_.import_host_ptr) {
        if (ops_.import_host_ptr(mapped, slab_sz, &vkh)) {
            vkh.kind = FlatSlabBackingKind::kExtMemoryHost;
            ext_mem_host_slabs_++;
            vk_ok = true;
        }
    }

    /* 2. Secondary fallback: VK_KHR_external_memory_fd (dup'd memfd). */
    if (!vk_ok && fd >= 0 && ops_.import_ext_fd) {
        if (ops_.import_ext_fd(fd, slab_sz, &vkh)) {
            vkh.kind = FlatSlabBackingKind::kExtMemoryFd;
            ext_mem_fd_slabs_++;
            vk_ok = true;
        }
    }

    /* 3. Tertiary fallback: host-visible VkBuffer + vkMapMemory. */
    if (!vk_ok && ops_.alloc_host_visible) {
        if (ops_.alloc_host_visible(slab_sz, &vkh)) {
            vkh.kind = FlatSlabBackingKind::kHostVisibleFallback;
            fallback_slabs_++;
            vk_ok = true;
            if (vkh.fallback_host_ptr) {
#if defined(__linux__)
                if (mapped && is_mmap) munmap(mapped, slab_sz);
                if (fd >= 0) close(fd);
#endif
                mapped = vkh.fallback_host_ptr;
                is_mmap = false;
                fd = -1;
            }
        }
    }

    /* 4. Pure CPU/mock fallback if no Vulkan ops were supplied (unit tests). */
    if (!vk_ok && !ops_.import_host_ptr && !ops_.import_ext_fd && !ops_.alloc_host_visible &&
        mapped != nullptr) {
        vkh.kind = FlatSlabBackingKind::kExtMemoryHost;
        vkh.bda_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mapped));
        ext_mem_host_slabs_++;
        vk_ok = true;
    }

    if (!vk_ok || !mapped) {
#if defined(__linux__)
        if (mapped && is_mmap) munmap(mapped, slab_sz);
        if (fd >= 0) close(fd);
#endif
        return false;
    }

    Slab slab{};
    slab.index = static_cast<uint32_t>(slabs_.size());
    slab.memfd = fd;
    slab.host_base = mapped;
    slab.size_bytes = slab_sz;
    slab.host_base_is_mmap = is_mmap;
    slab.vk = vkh;
    slab.free_list.push_back(FreeSpan{0u, slab_sz});
    slabs_.push_back(std::move(slab));
    return true;
}

bool FlatSlabPool::alloc_bo(size_t size_bytes, FlatBoAlloc *out) {
    if (!out) return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) return false;

    const size_t aligned = align_up_page(size_bytes);
    auto try_fit = [&](Slab &slab, size_t *out_off) -> bool {
        for (auto it = slab.free_list.begin(); it != slab.free_list.end(); ++it) {
            if (it->size >= aligned) {
                *out_off = it->offset;
                if (it->size == aligned) {
                    slab.free_list.erase(it);
                } else {
                    it->offset += aligned;
                    it->size -= aligned;
                }
                return true;
            }
        }
        return false;
    };

    size_t off = 0u;
    Slab *chosen = nullptr;
    for (auto &slab : slabs_) {
        if (try_fit(slab, &off)) {
            chosen = &slab;
            break;
        }
    }
    if (!chosen) {
        if (!create_slab_locked(aligned)) return false;
        chosen = &slabs_.back();
        if (!try_fit(*chosen, &off)) return false;
    }

    FlatBoAlloc alloc{};
    alloc.bo_id = next_bo_id_++;
    alloc.host_ptr = static_cast<uint8_t *>(chosen->host_base) + off;
    alloc.vk_buffer = chosen->vk.buffer;
    alloc.vk_bda = chosen->vk.bda_base ? (chosen->vk.bda_base + static_cast<uint64_t>(off)) : 0ULL;
    alloc.slab_offset = chosen->vk.buf_offset_base + static_cast<VkDeviceSize>(off);
    alloc.size_bytes = aligned;
    alloc.slab_index = chosen->index;
    alloc.memfd = chosen->memfd;
    alloc.memfd_offset = off;
    alloc.backing_kind = chosen->vk.kind;

    active_bos_[alloc.bo_id] = alloc;
    active_bo_bytes_ += aligned;
    alloc_count_++;
    *out = alloc;
    return true;
}

bool FlatSlabPool::release_bo_locked(uint64_t bo_id) {
    auto it = active_bos_.find(bo_id);
    if (it == active_bos_.end()) return false;
    const FlatBoAlloc alloc = it->second;
    active_bos_.erase(it);
    if (alloc.size_bytes <= active_bo_bytes_)
        active_bo_bytes_ -= alloc.size_bytes;
    else
        active_bo_bytes_ = 0u;

    if (alloc.slab_index < slabs_.size()) {
        insert_free_span_coalesced(slabs_[alloc.slab_index].free_list,
                                   alloc.memfd_offset, alloc.size_bytes);
    }
    return true;
}

bool FlatSlabPool::free_bo_immediate(uint64_t bo_id) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!release_bo_locked(bo_id)) return false;
    free_immediate_count_++;
    return true;
}

bool FlatSlabPool::lookup_bo(uint64_t bo_id, FlatBoAlloc *out) const {
    if (!out) return false;
    std::lock_guard<std::mutex> lock(mu_);
    auto it = active_bos_.find(bo_id);
    if (it == active_bos_.end()) return false;
    *out = it->second;
    return true;
}

bool FlatSlabPool::lookup_host_ptr(const void *ptr, size_t max_bytes,
                                   VkBuffer *out_buf, VkDeviceSize *out_off,
                                   uint64_t *out_bda, size_t *out_run_bytes) const {
    if (!ptr || max_bytes == 0u) return false;
    std::lock_guard<std::mutex> lock(mu_);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    for (const auto &slab : slabs_) {
        if (!slab.host_base) continue;
        const uintptr_t base = reinterpret_cast<uintptr_t>(slab.host_base);
        if (addr >= base && (addr - base) < slab.size_bytes) {
            const size_t rel = static_cast<size_t>(addr - base);
            const size_t avail = slab.size_bytes - rel;
            const size_t run = std::min(avail, max_bytes);
            if (out_buf) *out_buf = slab.vk.buffer;
            if (out_off) *out_off = slab.vk.buf_offset_base + static_cast<VkDeviceSize>(rel);
            if (out_bda) {
                *out_bda = slab.vk.bda_base ? (slab.vk.bda_base + static_cast<uint64_t>(rel)) : 0ULL;
            }
            if (out_run_bytes) *out_run_bytes = run;
            return true;
        }
    }
    return false;
}

void FlatSlabPool::retire_bo(uint64_t bo_id, uint64_t retire_epoch,
                             std::function<void()> on_reclaim) {
    std::function<void()> immediate_cb;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = active_bos_.find(bo_id);
        if (it == active_bos_.end()) return;
        const size_t sz = it->second.size_bytes;

        if (retire_epoch == 0ULL) {
            (void)release_bo_locked(bo_id);
            reclaimed_count_++;
            immediate_cb = std::move(on_reclaim);
        } else {
            RetiredEntry e{};
            e.bo_id = bo_id;
            e.size_bytes = sz;
            e.retire_epoch = retire_epoch;
            e.on_reclaim = std::move(on_reclaim);
            retired_queue_.push_back(std::move(e));
            retired_bytes_ += sz;
            deferred_retire_count_++;
        }
    }
    if (immediate_cb) immediate_cb();
}

void FlatSlabPool::retire_range(uint32_t as_nr, uint64_t guest_va, size_t size_bytes,
                                uint64_t retire_epoch,
                                std::function<void()> on_reclaim) {
    std::function<void()> immediate_cb;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (retire_epoch == 0ULL) {
            reclaimed_count_++;
            immediate_cb = std::move(on_reclaim);
        } else {
            RetiredEntry e{};
            e.bo_id = 0ULL;
            e.as_nr = as_nr;
            e.guest_va = guest_va;
            e.size_bytes = size_bytes;
            e.retire_epoch = retire_epoch;
            e.on_reclaim = std::move(on_reclaim);
            retired_queue_.push_back(std::move(e));
            retired_bytes_ += size_bytes;
            deferred_retire_count_++;
        }
    }
    if (immediate_cb) immediate_cb();
}

size_t FlatSlabPool::reclaim_up_to_epoch(uint64_t completed_epoch) {
    std::vector<std::function<void()>> callbacks;
    size_t count = 0u;
    {
        std::lock_guard<std::mutex> lock(mu_);
        while (!retired_queue_.empty() &&
               retired_queue_.front().retire_epoch <= completed_epoch) {
            RetiredEntry e = std::move(retired_queue_.front());
            retired_queue_.pop_front();
            if (e.bo_id != 0ULL) {
                (void)release_bo_locked(e.bo_id);
            }
            if (e.size_bytes <= retired_bytes_)
                retired_bytes_ -= e.size_bytes;
            else
                retired_bytes_ = 0u;
            reclaimed_count_++;
            count++;
            if (e.on_reclaim) callbacks.push_back(std::move(e.on_reclaim));
        }
    }
    for (auto &cb : callbacks) {
        cb();
    }
    return count;
}

bool FlatSlabPool::needs_backpressure() const {
    std::lock_guard<std::mutex> lock(mu_);
    return retired_bytes_ >= max_retired_bytes_;
}

void FlatSlabPool::record_backpressure_hit() {
    std::lock_guard<std::mutex> lock(mu_);
    backpressure_hits_++;
}

uint64_t FlatSlabPool::oldest_retired_epoch() const {
    std::lock_guard<std::mutex> lock(mu_);
    if (retired_queue_.empty()) return 0ULL;
    return retired_queue_.front().retire_epoch;
}

void FlatSlabPool::set_max_retired_bytes(size_t max_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    max_retired_bytes_ = (max_bytes >= kFlatSlabPageBytes) ? max_bytes : kFlatSlabPageBytes;
}

size_t FlatSlabPool::max_retired_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return max_retired_bytes_;
}

size_t FlatSlabPool::retired_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<size_t>(retired_bytes_);
}

size_t FlatSlabPool::retired_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return retired_queue_.size();
}

FlatSlabPoolStats FlatSlabPool::get_stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    FlatSlabPoolStats st{};
    st.slabs_allocated = slabs_.size();
    for (const auto &s : slabs_) st.total_slab_bytes += s.size_bytes;
    st.active_bo_count = active_bos_.size();
    st.active_bo_bytes = active_bo_bytes_;
    st.alloc_count = alloc_count_;
    st.free_immediate_count = free_immediate_count_;
    st.deferred_retire_count = deferred_retire_count_;
    st.reclaimed_count = reclaimed_count_;
    st.retired_queue_depth = retired_queue_.size();
    st.retired_bytes = retired_bytes_;
    st.max_retired_bytes = max_retired_bytes_;
    st.backpressure_hits = backpressure_hits_;
    st.ext_mem_host_slabs = ext_mem_host_slabs_;
    st.ext_mem_fd_slabs = ext_mem_fd_slabs_;
    st.fallback_slabs = fallback_slabs_;
    return st;
}

} // namespace vulkend::runtime

/* Weak fallback definitions of panthor_get_mmu_mode() for standalone vulkend
 * binaries/tests that do not link panthor_vgpu.a. When linked into
 * libpanthor_emu.so, the strong definitions in panthor_flat_mmu.c take over
 * so the entire process shares one single mode state. */
#include "panthor_mmu_mode.h"
#include <atomic>
#include <cstdio>
#include <pthread.h>

namespace {
std::atomic<int> g_vulkend_mmu_mode_override{-1};
enum panthor_mmu_mode g_vulkend_mmu_mode_env = PANTHOR_MMU_MODE_RELAXED;
pthread_once_t g_vulkend_mmu_mode_once = PTHREAD_ONCE_INIT;

int vulkend_parse_mmu_mode_str(const char *val, enum panthor_mmu_mode *out) {
    if (!val || val[0] == '\0') return 0;
    if (std::strcmp(val, "strict") == 0 || std::strcmp(val, "0") == 0) {
        *out = PANTHOR_MMU_MODE_STRICT;
        return 1;
    }
    if (std::strcmp(val, "relaxed") == 0 || std::strcmp(val, "1") == 0) {
        *out = PANTHOR_MMU_MODE_RELAXED;
        return 1;
    }
    return -1;
}

void vulkend_init_mmu_mode_once() {
    const char *e1 = std::getenv("PANTHOR_MMU_MODE");
    const char *e2 = std::getenv("VULKEND_MMU_MODE");
    enum panthor_mmu_mode m1 = PANTHOR_MMU_MODE_RELAXED;
    enum panthor_mmu_mode m2 = PANTHOR_MMU_MODE_RELAXED;
    int r1 = vulkend_parse_mmu_mode_str(e1, &m1);
    int r2 = vulkend_parse_mmu_mode_str(e2, &m2);
    if (r1 < 0) {
        std::fprintf(stderr, "[panthor_mmu] FATAL: invalid PANTHOR_MMU_MODE='%s' (expected 'strict' or 'relaxed')\n", e1);
        std::abort();
    }
    if (r2 < 0) {
        std::fprintf(stderr, "[panthor_mmu] FATAL: invalid VULKEND_MMU_MODE='%s' (expected 'strict' or 'relaxed')\n", e2);
        std::abort();
    }
    if (r1 > 0 && r2 > 0 && m1 != m2) {
        std::fprintf(stderr, "[panthor_mmu] FATAL: conflicting PANTHOR_MMU_MODE='%s' vs VULKEND_MMU_MODE='%s'\n", e1, e2);
        std::abort();
    }
    g_vulkend_mmu_mode_env = (r1 > 0) ? m1 : ((r2 > 0) ? m2 : PANTHOR_MMU_MODE_RELAXED);
}
} // namespace

extern "C" __attribute__((weak)) enum panthor_mmu_mode panthor_get_mmu_mode(void) {
    int ov = g_vulkend_mmu_mode_override.load(std::memory_order_acquire);
    if (ov >= 0) return static_cast<enum panthor_mmu_mode>(ov);
    pthread_once(&g_vulkend_mmu_mode_once, vulkend_init_mmu_mode_once);
    return g_vulkend_mmu_mode_env;
}

extern "C" __attribute__((weak)) void panthor_set_mmu_mode_for_test(enum panthor_mmu_mode mode) {
    g_vulkend_mmu_mode_override.store(static_cast<int>(mode), std::memory_order_release);
}

extern "C" __attribute__((weak)) const char *panthor_mmu_mode_name(enum panthor_mmu_mode mode) {
    return (mode == PANTHOR_MMU_MODE_RELAXED) ? "relaxed" : "strict";
}

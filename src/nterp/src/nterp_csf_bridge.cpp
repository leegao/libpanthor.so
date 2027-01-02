#include "nterp/nterp_csf_bridge.h"
#include "nterp_csf_gfx.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "nterp/nterp_mem.h"
#include "nterp_decode_gen.h"
#include "nterp_isa_tables_gen.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend/vulkend_format_tile.h"
#include "valhall_to_spirv_vulkend.h"
#include <condition_variable>
#include <mutex>
#include <thread>
#include "valhall_exec.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <vector>


namespace nterp {

void nterp_fuzz_tap_dump_shader(const char *stage,
                                uint8_t gpu_arch,
                                const uint8_t *code,
                                size_t code_bytes,
                                const uint32_t *fau_words,
                                uint32_t fau_count) noexcept {
    static const char *tap_dir = []() -> const char * {
        const char *env = std::getenv("PANTHOR_FUZZ_TAP_DIR");
        return (env && env[0] != '\0') ? env : nullptr;
    }();
    if (!tap_dir || !stage || !code || code_bytes == 0u || (code_bytes % 8u) != 0u) return;

    uint64_t h = 14695981039346656037ULL;
    for (const char *c = stage; *c; ++c) {
        h ^= static_cast<uint8_t>(*c);
        h *= 1099511628211ULL;
    }
    h ^= gpu_arch;
    h *= 1099511628211ULL;
    for (size_t i = 0; i < code_bytes; ++i) {
        h ^= code[i];
        h *= 1099511628211ULL;
    }

    char base[512];
    std::snprintf(base, sizeof(base), "%s/%s_a%u_%016llx",
                  tap_dir, stage, static_cast<unsigned>(gpu_arch),
                  static_cast<unsigned long long>(h));
    char bin_path[540];
    std::snprintf(bin_path, sizeof(bin_path), "%s.bin", base);

    // Atomic O_CREAT | O_EXCL deduplicates across concurrent processes without races.
    int fd = ::open(bin_path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return;
    size_t written = 0;
    while (written < code_bytes) {
        ssize_t n = ::write(fd, code + written, code_bytes - written);
        if (n <= 0) break;
        written += static_cast<size_t>(n);
    }
    ::close(fd);

    char meta_path[540];
    std::snprintf(meta_path, sizeof(meta_path), "%s.meta", base);
    FILE *mf = std::fopen(meta_path, "wb");
    if (mf) {
        std::fprintf(mf, "stage=%s\ngpu_arch=%u\ncode_bytes=%zu\nfau_count=%u\n",
                     stage, static_cast<unsigned>(gpu_arch), code_bytes, fau_count);
        if (fau_words && fau_count > 0u) {
            std::fprintf(mf, "fau_hex=");
            for (uint32_t i = 0; i < fau_count && i < 64u; ++i) {
                std::fprintf(mf, "%08x%s", fau_words[i], (i + 1u < fau_count && i + 1u < 64u) ? "," : "");
            }
            std::fprintf(mf, "\n");
        }
        std::fclose(mf);
    }
}

/**
 * Optionally dumps compact compute execution snapshots (workgroup dims + up to 4
 * readable 4 KB guest pages referenced by 48-bit pointers in FAU) alongside the
 * shader binary when PANTHOR_FUZZ_TAP_DIR is set.
 */
void nterp_fuzz_tap_dump_graphics_pair(uint8_t gpu_arch,
                                       const uint8_t *vs_code,
                                       size_t vs_bytes,
                                       const uint8_t *fs_code,
                                       size_t fs_bytes) noexcept {
    static const char *tap_dir = []() -> const char * {
        const char *env = std::getenv("PANTHOR_FUZZ_TAP_DIR");
        return (env && env[0] != '\0') ? env : nullptr;
    }();
    if (!tap_dir || !vs_code || vs_bytes == 0u || (vs_bytes % 8u) != 0u ||
        !fs_code || fs_bytes == 0u || (fs_bytes % 8u) != 0u) {
        return;
    }

    const char *stage = "vertex";
    uint64_t h = 14695981039346656037ULL;
    for (const char *c = stage; *c; ++c) {
        h ^= static_cast<uint8_t>(*c);
        h *= 1099511628211ULL;
    }
    h ^= gpu_arch;
    h *= 1099511628211ULL;
    for (size_t i = 0; i < vs_bytes; ++i) {
        h ^= vs_code[i];
        h *= 1099511628211ULL;
    }

    char sec_path[550];
    std::snprintf(sec_path, sizeof(sec_path), "%s/%s_a%u_%016llx.sec.bin",
                  tap_dir, stage, static_cast<unsigned>(gpu_arch),
                  static_cast<unsigned long long>(h));
    int fd = ::open(sec_path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return;
    size_t written = 0;
    while (written < fs_bytes) {
        ssize_t n = ::write(fd, fs_code + written, fs_bytes - written);
        if (n <= 0) break;
        written += static_cast<size_t>(n);
    }
    ::close(fd);
}

void nterp_fuzz_tap_dump_compute_snapshot(uint8_t gpu_arch,
                                          const uint8_t *code,
                                          size_t code_bytes,
                                          const uint32_t *fau_words,
                                          uint32_t fau_count,
                                          uint32_t lsx, uint32_t lsy, uint32_t lsz,
                                          uint32_t wgx, uint32_t wgy, uint32_t wgz,
                                          uint64_t srt_va,
                                          uint32_t srt_count,
                                          struct vulkend_mem *mem) noexcept {
    static const char *tap_dir = []() -> const char * {
        const char *env = std::getenv("PANTHOR_FUZZ_TAP_DIR");
        return (env && env[0] != '\0') ? env : nullptr;
    }();
    if (!tap_dir || !code || code_bytes == 0u || (code_bytes % 8u) != 0u) return;

    const char *stage = "compute";
    uint64_t h = 14695981039346656037ULL;
    for (const char *c = stage; *c; ++c) {
        h ^= static_cast<uint8_t>(*c);
        h *= 1099511628211ULL;
    }
    h ^= gpu_arch;
    h *= 1099511628211ULL;
    for (size_t i = 0; i < code_bytes; ++i) {
        h ^= code[i];
        h *= 1099511628211ULL;
    }

    char base[512];
    std::snprintf(base, sizeof(base), "%s/%s_a%u_%016llx",
                  tap_dir, stage, static_cast<unsigned>(gpu_arch),
                  static_cast<unsigned long long>(h));

    // Only dump snapshots once per unique shader hash.
    char ssbo0_path[550];
    std::snprintf(ssbo0_path, sizeof(ssbo0_path), "%s.ssbo0.bin", base);
    struct stat st_buf{};
    if (::stat(ssbo0_path, &st_buf) == 0) return;

    char meta_path[540];
    std::snprintf(meta_path, sizeof(meta_path), "%s.meta", base);
    FILE *mf = std::fopen(meta_path, "ab");
    if (!mf) return;
    std::fprintf(mf, "wg_size=%u,%u,%u\nwg_count=%u,%u,%u\n",
                 lsx, lsy, lsz, wgx, wgy, wgz);

    if (mem) {
        uint64_t dumped_vas[4] = {};
        uint32_t dumped = 0u;
        uint8_t page_buf[4096];

        auto try_dump_va = [&](uint64_t raw_va) {
            if (dumped >= 4u) return;
            const uint64_t va = raw_va & 0x0000FFFFFFFFFFFFULL;
            if (va < 0x10000ULL || va >= 0x0000FFFFFFFF0000ULL || (va & 0x3ULL) != 0ULL) return;
            const uint64_t page_va = va & ~0xFFFULL;
            for (uint32_t j = 0; j < dumped; ++j) {
                if (dumped_vas[j] == page_va) return;
            }
            if (!vulkend_mem_read(mem, 0u, page_va, page_buf, sizeof(page_buf),
                                  VULKEND_ACCESS_READ).ok) {
                return;
            }
            char spath[560];
            std::snprintf(spath, sizeof(spath), "%s.ssbo%u.bin", base, dumped);
            int fd = ::open(spath, O_WRONLY | O_CREAT | O_EXCL, 0644);
            if (fd >= 0) {
                size_t wr = 0;
                while (wr < sizeof(page_buf)) {
                    ssize_t n = ::write(fd, page_buf + wr, sizeof(page_buf) - wr);
                    if (n <= 0) break;
                    wr += static_cast<size_t>(n);
                }
                ::close(fd);
                std::fprintf(mf, "ssbo_va_%u=%016llx\n",
                             dumped, static_cast<unsigned long long>(page_va));
                dumped_vas[dumped++] = page_va;
            }
        };

        auto scan_desc_table = [&](uint64_t table_va, uint32_t scan_cnt) {
            if (table_va < 0x10000ULL) return;
            for (uint32_t d = 0; d < scan_cnt && dumped < 4u; ++d) {
                uint32_t dw[4] = {};
                if (!vulkend_mem_read(mem, 0u, table_va + static_cast<uint64_t>(d) * 16ULL,
                                      dw, sizeof(dw), VULKEND_ACCESS_READ).ok) {
                    break;
                }
                const uint32_t dtype = dw[0] & 0xFu;
                // Valhall Buffer Descriptor (type 1 = buffer/attr, type 8 = storage/uniform buffer)
                if ((dtype == 1u || dtype == 8u) && dw[1] > 0u) {
                    const uint64_t buf_va = (static_cast<uint64_t>(dw[3]) << 32) | dw[2];
                    try_dump_va(buf_va);
                } else {
                    // PanVK/DDK descriptor-set buffer entries often store {uint64_t va, uint32_t size}
                    // directly in dw[0..1] (or dw[2..3]).
                    const uint64_t va0 = (static_cast<uint64_t>(dw[1]) << 32) | dw[0];
                    try_dump_va(va0);
                    if (dumped < 4u) {
                        const uint64_t va2 = (static_cast<uint64_t>(dw[3]) << 32) | dw[2];
                        try_dump_va(va2);
                    }
                }
            }
        };

        // 1. Primary path: walk Valhall Shader Resource Table (SRDT) buffer descriptors.
        // Valhall resource table entries are 64-byte aligned (bits [47:6]) with count in [5:0].
        const uint32_t ntables = (srt_va >= 0x10000ULL) ? std::min<uint32_t>(srt_count ? srt_count : 4u, 8u) : 0u;
        for (uint32_t t = 0; t < ntables && dumped < 4u; ++t) {
            uint64_t entry = 0;
            if (!vulkend_mem_read(mem, 0u, srt_va + static_cast<uint64_t>(t) * 8ULL,
                                  &entry, sizeof(entry), VULKEND_ACCESS_READ).ok) {
                break;
            }
            const uint64_t table_va = entry & 0x0000FFFFFFFFFFC0ULL;
            const uint32_t desc_cnt = std::min<uint32_t>(static_cast<uint32_t>(entry & 0x3Fu), 16u);
            scan_desc_table(table_va, desc_cnt > 0u ? desc_cnt : 4u);
        }

        // 2. Secondary path: FAU 64-bit slots may carry either a Resource Table pointer
        // ((table_va & ~0x3F) | count, used by PanVK/DDK push-descriptor UBOs/SSBOs)
        // or a direct 48-bit buffer pointer (BDA / direct SSBO VA).
        if (fau_words && fau_count >= 2u) {
            for (uint32_t i = 0; i + 1u < fau_count && i < 64u && dumped < 4u; i += 2u) {
                const uint64_t raw_va =
                    (static_cast<uint64_t>(fau_words[i + 1u]) << 32) | fau_words[i];
                const uint64_t tbl_va = raw_va & 0x0000FFFFFFFFFFC0ULL;
                const uint32_t cnt = static_cast<uint32_t>(raw_va & 0x3Fu);
                if (tbl_va >= 0x10000ULL && cnt > 0u && cnt <= 16u) {
                    scan_desc_table(tbl_va, cnt);
                }
                if (dumped < 4u) {
                    try_dump_va(raw_va);
                }
            }
        }
    }
    std::fclose(mf);
}

} // namespace nterp

namespace {

std::atomic<uint64_t> g_compute_dispatches{0};
std::atomic<uint64_t> g_compute_ok{0};
std::atomic<uint64_t> g_compute_fallbacks{0};
std::atomic<uint64_t> g_graphics_skipped{0};
std::atomic<uint64_t> g_compute_budget_skipped{0};
std::atomic<uint64_t> g_compute_vulkend_routed{0};
std::atomic<uint64_t> g_graphics_vulkend_routed{0};
std::atomic<uint64_t> g_graphics_fallbacks{0};
std::atomic<uint64_t> g_graphics_lockstep_checks{0};
std::atomic<uint64_t> g_graphics_lockstep_diffs{0};
std::atomic<uint64_t> g_max_threads{32768u};
std::atomic<int> g_debug_log{0};
enum class ExecBackendMode : int {
    Off = 0,
    Valhall2Spirv = 1,
    Nterp = 2,
};
std::atomic<int> g_exec_backend_mode{static_cast<int>(ExecBackendMode::Valhall2Spirv)};
/* Opt-in fallback to software nterp when valhall2spirv/vulkend rejects a dispatch (default: off / fail early). */
std::atomic<int> g_allow_nterp_fallback{-1};

static bool is_allow_nterp_fallback_enabled() noexcept {
    int explicit_val = g_allow_nterp_fallback.load(std::memory_order_relaxed);
    if (explicit_val >= 0) {
        return explicit_val != 0;
    }
    static const bool s_env_fallback = []() {
        const char *env = std::getenv("PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK");
        if (!env || !env[0]) return false;
        return env[0] == '1' || env[0] == 'y' || env[0] == 'Y' || env[0] == 't' || env[0] == 'T';
    }();
    return s_env_fallback;
}

std::atomic<uint64_t> g_csf_mmu_tlb_gen{1u};

struct CsfMemCtx {
    const struct csffw_emu_state *st = nullptr;
    uint64_t gen = 0;

    explicit CsfMemCtx(const struct csffw_emu_state *s)
        : st(s), gen(g_csf_mmu_tlb_gen.load(std::memory_order_acquire)) {}
};

static uint32_t map_csf_perms_to_vulkend(uint32_t csf_perms) {
    uint32_t vp = 0;
    if (csf_perms & CSFFW_PERM_READ)  vp |= VULKEND_ACCESS_READ;
    if (csf_perms & CSFFW_PERM_WRITE) vp |= VULKEND_ACCESS_WRITE;
    if (csf_perms & CSFFW_PERM_EXEC)  vp |= VULKEND_ACCESS_EXEC;
    return vp;
}

static bool csf_lookup_page(void *ctx, uint32_t as_nr, uint64_t vpn,
                            vulkend_page_info_t *out_info) {
    auto *mctx = static_cast<CsfMemCtx *>(ctx);
    if (!mctx || !mctx->st || !out_info) {
        return false;
    }
    struct CsfTlTlbEntry {
        const void *st = nullptr;
        const void *user = nullptr;
        uint32_t as_nr = ~0u;
        uint64_t gen = 0;
        uint64_t vpn = ~0ULL;
        void *host = nullptr;
        uint64_t phys = 0;
        uint32_t perm = 0;
    };
    static thread_local CsfTlTlbEntry tl_tlb[1024];
    const void *cur_user = mctx->st->lookup_page_user ? mctx->st->lookup_page_user
                                                      : mctx->st->translate_va_user;
    size_t slot = static_cast<size_t>((vpn ^ (static_cast<uint64_t>(as_nr) * 1315423911ULL)) & 1023u);
    if (tl_tlb[slot].st == mctx->st && tl_tlb[slot].user == cur_user &&
        tl_tlb[slot].as_nr == as_nr && tl_tlb[slot].gen == mctx->gen &&
        tl_tlb[slot].vpn == vpn) {
        out_info->host_ptr = tl_tlb[slot].host;
        out_info->phys_addr = tl_tlb[slot].phys;
        out_info->perm_flags = tl_tlb[slot].perm;
        out_info->valid = true;
        return true;
    }
    if (mctx->st->lookup_page_fn) {
        MaliCsfPageInfo pinfo{};
        if (!mctx->st->lookup_page_fn(vpn << 12, &pinfo, mctx->st->lookup_page_user) ||
            !pinfo.valid || !pinfo.host_ptr) {
            return false;
        }
        uint32_t perms = map_csf_perms_to_vulkend(pinfo.perm_flags);
        tl_tlb[slot].st = mctx->st;
        tl_tlb[slot].user = cur_user;
        tl_tlb[slot].as_nr = as_nr;
        tl_tlb[slot].gen = mctx->gen;
        tl_tlb[slot].vpn = vpn;
        tl_tlb[slot].host = pinfo.host_ptr;
        tl_tlb[slot].phys = pinfo.phys_addr;
        tl_tlb[slot].perm = perms;
        out_info->host_ptr = pinfo.host_ptr;
        out_info->phys_addr = pinfo.phys_addr;
        out_info->perm_flags = perms;
        out_info->valid = true;
        return true;
    }
    if (!mctx->st->translate_va_fn) {
        return false;
    }
    void *hp = mctx->st->translate_va_fn(vpn << 12, 4096u, mctx->st->translate_va_user);
    if (!hp) {
        return false;
    }
    uint32_t fallback_perms = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    tl_tlb[slot].st = mctx->st;
    tl_tlb[slot].user = cur_user;
    tl_tlb[slot].as_nr = as_nr;
    tl_tlb[slot].gen = mctx->gen;
    tl_tlb[slot].vpn = vpn;
    tl_tlb[slot].host = hp;
    tl_tlb[slot].phys = vpn << 12;
    tl_tlb[slot].perm = fallback_perms;
    out_info->host_ptr = hp;
    out_info->phys_addr = vpn << 12;
    out_info->perm_flags = fallback_perms;
    out_info->valid = true;
    return true;
}

static void csf_on_vulkend_fault(const vulkend_fault_info_t *fault, void *user_data) {
    /* When opt-in nterp fallback is enabled, let the nterp fallback path validate and
     * inject any genuine guest MMU fault rather than poisoning the queue on a vulkend
     * routing/SRT translation miss. */
    if (nterp_csf_bridge_get_allow_nterp_fallback()) {
        return;
    }
    auto *mctx = static_cast<CsfMemCtx *>(user_data);
    if (!fault || !mctx || !mctx->st || !mctx->st->inject_mmu_fault_fn) {
        return;
    }
    if (fault->kind == VULKEND_FAULT_MMU_TRANSLATION ||
        fault->kind == VULKEND_FAULT_MMU_PERMISSION) {
        uint32_t access = (fault->access == 2u) ? CSFFW_PERM_WRITE : CSFFW_PERM_READ;
        mctx->st->inject_mmu_fault_fn(fault->fault_va, access,
                                      fault->kind == VULKEND_FAULT_MMU_PERMISSION,
                                      mctx->st->inject_mmu_fault_user);
    }
}

static size_t scan_shader_bytes(struct vulkend_mem *mem, uint32_t as_nr, uint64_t shader_va,
                                std::vector<uint8_t> &out_code) {
    out_code.clear();
    if (!mem || shader_va == 0 || (shader_va & 7ULL) != 0) {
        return 0;
    }
    size_t max_reachable = 1u;
    for (size_t i = 0; ; ++i) {
        uint64_t raw = 0;
        vulkend_mem_status_t st = vulkend_mem_read(mem, as_nr, shader_va + i * 8ULL,
                                                   &raw, 8u, VULKEND_ACCESS_READ);
        if (!st.ok || (raw == 0ULL && i >= max_reachable)) {
            break;
        }
        uint8_t bytes[8];
        std::memcpy(bytes, &raw, 8u);
        out_code.insert(out_code.end(), bytes, bytes + 8u);

        /* Track forward Valhall BRANCH targets so early-exit END doesn't truncate shader */
        uint32_t iclass = static_cast<uint32_t>((raw >> 52) & 0x1Fu);
        uint32_t op1 = static_cast<uint32_t>((raw >> 48) & 0x0Fu);
        if (iclass == 0x01u && op1 == 0x0Fu) { /* N1 BRANCH */
            int32_t off = static_cast<int32_t>((raw >> 8) & 0x07FFFFFFu);
            if (off & 0x04000000) off |= ~0x07FFFFFF;
            int64_t target = static_cast<int64_t>(i) + 1LL + static_cast<int64_t>(off);
            if (target >= 0 && static_cast<size_t>(target) + 1u > max_reachable) {
                max_reachable = static_cast<size_t>(target) + 1u;
            }
        }

        uint32_t flow = static_cast<uint32_t>((raw >> 59) & 0x0Fu);
        if (flow == 15u && (i + 1u) >= max_reachable) {
            break;
        }
    }
    return out_code.size();
}

extern "C" uint64_t panthor_emu_get_bo_write_gen(void) __attribute__((weak));
extern "C" bool panthor_emu_lookup_bo_gen(uint64_t gpu_va, size_t len,
                                          uint64_t *out_gen, bool *out_no_mmap) __attribute__((weak));
extern "C" bool kbase_emu_lookup_bo_gen(uint64_t gpu_va, size_t len,
                                        uint64_t *out_gen, bool *out_no_mmap) __attribute__((weak));

static bool csf_lookup_bo_gen(void * /*ctx*/, uint32_t /*as_nr*/, uint64_t gpu_va,
                              size_t len, uint64_t *out_gen, bool *out_no_mmap) {
    if (!out_gen || len == 0u) return false;
    if (panthor_emu_lookup_bo_gen &&
        panthor_emu_lookup_bo_gen(gpu_va, len, out_gen, out_no_mmap)) {
        return (*out_gen != 0u);
    }
    if (kbase_emu_lookup_bo_gen &&
        kbase_emu_lookup_bo_gen(gpu_va, len, out_gen, out_no_mmap)) {
        return (*out_gen != 0u);
    }
    if (!panthor_emu_get_bo_write_gen) return false;
    *out_gen = panthor_emu_get_bo_write_gen();
    if (out_no_mmap) *out_no_mmap = false;
    return (*out_gen != 0u);
}

static bool csf_lookup_range(void *ctx, uint32_t as_nr, uint64_t gpu_va,
                             size_t len, void **out_host_ptr,
                             uint32_t *out_perm_flags) {
    if (!ctx || len == 0 || !out_host_ptr || !out_perm_flags) {
        return false;
    }
    const uint64_t first_vpn = gpu_va >> 12;
    const uint64_t last_vpn = (gpu_va + len - 1u) >> 12;
    vulkend_page_info_t first{};
    if (!csf_lookup_page(ctx, as_nr, first_vpn, &first) || !first.valid || !first.host_ptr) {
        return false;
    }
    auto *base_ptr = static_cast<uint8_t *>(first.host_ptr);
    const uint32_t base_perms = first.perm_flags;
    for (uint64_t vpn = first_vpn + 1u; vpn <= last_vpn; ++vpn) {
        vulkend_page_info_t cur{};
        if (!csf_lookup_page(ctx, as_nr, vpn, &cur) || !cur.valid || !cur.host_ptr) {
            return false;
        }
        const ptrdiff_t expected_off = static_cast<ptrdiff_t>((vpn - first_vpn) << 12);
        if (static_cast<uint8_t *>(cur.host_ptr) != base_ptr + expected_off ||
            cur.perm_flags != base_perms) {
            return false;
        }
    }
    *out_host_ptr = base_ptr + (gpu_va & 4095u);
    *out_perm_flags = base_perms;
    return true;
}

static std::atomic<int> g_lockstep_env_cache{-1};

static bool is_vulkend_lockstep_env() {
    int c = g_lockstep_env_cache.load(std::memory_order_relaxed);
    if (c >= 0) return c != 0;
    const char *ls_env = std::getenv("PANTHOR_VULKEND_LOCKSTEP");
    bool v = (ls_env && std::strcmp(ls_env, "1") == 0);
    if (!v) {
        const char *ls2 = std::getenv("PANTHOR_LOCKSTEP");
        v = (ls2 && std::strcmp(ls2, "1") == 0);
    }
    g_lockstep_env_cache.store(v ? 1 : 0, std::memory_order_relaxed);
    return v;
}

typedef struct ukshim_phys_slab_info_bridge {
    void *host_base;
    uint64_t phys_base;
    size_t size_bytes;
    int memfd;
} ukshim_phys_slab_info_bridge_t;

extern "C" bool ukshim_phys_arena_get_slab(ukshim_phys_slab_info_bridge_t *out_info) __attribute__((weak));

static void try_register_phys_slab_on_dev(struct vulkend_device *dev) {
    if (!dev || !ukshim_phys_arena_get_slab) return;
    ukshim_phys_slab_info_bridge_t slab_info{};
    if (ukshim_phys_arena_get_slab(&slab_info) && slab_info.host_base && slab_info.size_bytes > 0) {
        (void)vulkend_register_phys_slab_fd(dev, slab_info.host_base, slab_info.size_bytes, slab_info.phys_base, slab_info.memfd);
    }
}

static bool is_vulkend_async_batch_env() {
    static const bool enabled = []() {
        const char *env = std::getenv("VULKEND_ASYNC_BATCH");
        if (env && (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
            return false;
        }
        return true;
    }();
    return enabled;
}

static uint64_t get_vulkend_lockstep_max_draws() {
    static const uint64_t max_draws = []() -> uint64_t {
        const char *env = std::getenv("PANTHOR_VULKEND_LOCKSTEP_MAX_DRAWS");
        if (!env || !*env) return 0u;
        unsigned long long v = std::strtoull(env, nullptr, 10);
        return static_cast<uint64_t>(v);
    }();
    return max_draws;
}

static uint64_t get_vulkend_lockstep_max_pixels() {
    const char *env = std::getenv("PANTHOR_VULKEND_LOCKSTEP_MAX_PIXELS");
    if (!env || !*env) return 0u;
    unsigned long long v = std::strtoull(env, nullptr, 10);
    return static_cast<uint64_t>(v);
}

static const std::vector<uint64_t> &get_vulkend_lockstep_hashes() {
    static const std::vector<uint64_t> hashes = []() {
        std::vector<uint64_t> out;
        const char *env = std::getenv("PANTHOR_VULKEND_LOCKSTEP_HASH");
        if (!env || !*env) return out;
        const char *p = env;
        while (*p) {
            while (*p == ',' || *p == ' ' || *p == ';') ++p;
            if (!*p) break;
            char *end = nullptr;
            unsigned long long h = std::strtoull(p, &end, 16);
            if (end == p) break;
            if (h != 0ULL) out.push_back(static_cast<uint64_t>(h));
            p = end;
        }
        return out;
    }();
    return hashes;
}

static bool lockstep_hash_matches(const nterp::PreparedVulkendGfxPass &prep) {
    const auto &targets = get_vulkend_lockstep_hashes();
    if (targets.empty()) return true;
    for (const auto &pass : prep.passes) {
        for (uint64_t h : targets) {
            if (pass.fs_code_hash == h || pass.vs_code_hash == h) {
                return true;
            }
        }
    }
    return false;
}

static void maybe_dump_lockstep_shaders(const nterp::PreparedVulkendGfxPass &prep) {
    const char *dir = std::getenv("PANTHOR_VULKEND_LOCKSTEP_DUMP_SHADER_DIR");
    if (!dir || !*dir) return;
    const auto &targets = get_vulkend_lockstep_hashes();
    for (size_t i = 0; i < prep.passes.size(); ++i) {
        const auto &pass = prep.passes[i];
        bool match = targets.empty();
        for (uint64_t h : targets) {
            if (pass.fs_code_hash == h || pass.vs_code_hash == h) match = true;
        }
        if (!match) continue;
        if (i < prep.fs_codes.size() && !prep.fs_codes[i].empty()) {
            char path[512];
            std::snprintf(path, sizeof(path), "%s/fs_0x%016llx.bin",
                          dir, static_cast<unsigned long long>(pass.fs_code_hash));
            if (FILE *fp = std::fopen(path, "wb")) {
                std::fwrite(prep.fs_codes[i].data(), 1, prep.fs_codes[i].size(), fp);
                std::fclose(fp);
            }
        }
    }
}

static uint32_t compute_lockstep_quad_stride(const nterp::PreparedVulkendGfxPass &prep,
                                             uint64_t max_pixels) {
    if (max_pixels == 0u || prep.passes.empty()) return 1u;
    uint32_t max_w = 0u, max_h = 0u;
    uint64_t max_fs_insns = 0u;
    for (const auto &pass : prep.passes) {
        if (pass.width > max_w) max_w = pass.width;
        if (pass.height > max_h) max_h = pass.height;
        uint64_t insns = pass.fs_code_bytes / 8u;
        if (insns > max_fs_insns) max_fs_insns = insns;
    }
    if (max_w == 0u || max_h == 0u) return 1u;
    uint64_t eff_pixels = max_pixels;
    if (max_fs_insns > 256u) {
        eff_pixels = std::max<uint64_t>(64u, (max_pixels * 256u) / max_fs_insns);
    }
    const uint64_t qx_cnt = (static_cast<uint64_t>(max_w) + 1u) / 2u;
    const uint64_t qy_cnt = (static_cast<uint64_t>(max_h) + 1u) / 2u;
    const uint64_t total_quads = qx_cnt * qy_cnt;
    const uint64_t budget_quads = std::max<uint64_t>(16u, eff_pixels / 4u);
    if (total_quads <= budget_quads) return 1u;
    double ratio = static_cast<double>(total_quads) / static_cast<double>(budget_quads);
    uint32_t qstep = static_cast<uint32_t>(std::ceil(std::sqrt(ratio)));
    return (qstep < 2u) ? 2u : qstep;
}

static bool is_vulkend_lockstep_raw_afbc_env() {
    static const bool raw_afbc = []() -> bool {
        const char *env = std::getenv("PANTHOR_VULKEND_LOCKSTEP_RAW_AFBC");
        return env && std::strcmp(env, "1") == 0;
    }();
    return raw_afbc;
}

struct RtSnapshotRegion {
    uint32_t rt_index = 0;
    uint32_t as_nr = 0;
    uint64_t va = 0;
    size_t size = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t bpp = 0;
    uint32_t row_stride = 0;
    vulkend_block_format_t block_format = VULKEND_BLOCK_LINEAR;
    bool is_afbc_part = false;
    std::vector<uint8_t> bytes;
};

struct RtAfbcCompareTarget {
    uint32_t rt_index = 0;
    uint32_t as_nr = 0;
    uint64_t hdr_va = 0;
    size_t hdr_snap_idx = 0;
    size_t body_snap_idx = 0;
    size_t hdr_bytes = 0;
    size_t layout_body_off = 0;
    size_t actual_body_off = 0;
    size_t total_bytes = 0;
    vulkend_afbc_desc_t desc{};
};

static vulkend_fault_kind_t decode_afbc_snapshot_to_linear(
    const RtAfbcCompareTarget &t,
    const std::vector<uint8_t> &hdr_bytes,
    const std::vector<uint8_t> &body_bytes,
    std::vector<uint8_t> *out_linear) {
    std::vector<uint8_t> raw(t.total_bytes, 0u);
    if (hdr_bytes.size() < t.hdr_bytes || t.layout_body_off + body_bytes.size() > raw.size()) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    std::memcpy(raw.data(), hdr_bytes.data(), t.hdr_bytes);
    if (!body_bytes.empty()) {
        std::memcpy(raw.data() + t.layout_body_off, body_bytes.data(), body_bytes.size());
    }
    if (t.actual_body_off != t.layout_body_off) {
        const int64_t delta = static_cast<int64_t>(t.layout_body_off) -
                              static_cast<int64_t>(t.actual_body_off);
        for (size_t off = 0; off + 4u <= t.hdr_bytes; off += 16u) {
            uint32_t poff = 0;
            std::memcpy(&poff, raw.data() + off, 4u);
            if (poff != 0u && poff != 0xFFFFFFFFu) {
                uint32_t adj = static_cast<uint32_t>(static_cast<int64_t>(poff) + delta);
                std::memcpy(raw.data() + off, &adj, 4u);
            }
        }
    }
    const uint32_t tight_stride = t.desc.width * t.desc.bpp;
    out_linear->assign(static_cast<size_t>(tight_stride) * t.desc.height, 0u);
    return vulkend_afbc_decode(&t.desc, raw.data(), raw.size(), out_linear->data(), tight_stride);
}

/**
 * Collects unique guest render-target byte ranges written by `prep` so live
 * graphics lockstep can snapshot, restore, and diff `vulkend` against
 * `nterp_csf_gfx_exec_fragment()` without reading unmapped AFBC gap pages.
 * For AFBC RTs, also records `RtAfbcCompareTarget` entries so lockstep compares
 * decoded linear pixels instead of raw AFBC header/payload layout bytes.
 */
static bool collect_rt_snapshot_regions(struct vulkend_mem *mem,
                                        const nterp::PreparedVulkendGfxPass &prep,
                                        std::vector<RtSnapshotRegion> *out,
                                        std::vector<RtAfbcCompareTarget> *afbc_targets = nullptr) {
    out->clear();
    if (afbc_targets) afbc_targets->clear();
    auto add_region = [&](uint32_t rt_idx, uint32_t as_nr, uint64_t va, size_t sz,
                          bool is_afbc_part, uint32_t w, uint32_t h, uint32_t bpp,
                          uint32_t row_stride, vulkend_block_format_t bf,
                          size_t *out_idx) -> bool {
        if (va == 0 || sz == 0) return true;
        for (size_t idx = 0; idx < out->size(); ++idx) {
            if ((*out)[idx].as_nr == as_nr && (*out)[idx].va == va && (*out)[idx].size == sz) {
                if (is_afbc_part) (*out)[idx].is_afbc_part = true;
                if (out_idx) *out_idx = idx;
                return true;
            }
        }
        RtSnapshotRegion reg{};
        reg.rt_index = rt_idx;
        reg.as_nr = as_nr;
        reg.va = va;
        reg.size = sz;
        reg.width = w;
        reg.height = h;
        reg.bpp = bpp;
        reg.row_stride = row_stride;
        reg.block_format = bf;
        reg.is_afbc_part = is_afbc_part;
        reg.bytes.resize(sz);
        if (!vulkend_mem_read(mem, as_nr, va, reg.bytes.data(), sz, VULKEND_ACCESS_READ).ok) {
            return false;
        }
        if (out_idx) *out_idx = out->size();
        out->push_back(std::move(reg));
        return true;
    };

    for (const auto &pass : prep.passes) {
        for (uint32_t i = 0; i < pass.rt_count && i < VULKEND_MAX_COLOR_RTS; ++i) {
            const vulkend_color_rt_t &rt = pass.rts[i];
            if (rt.store_op != VK_ATTACHMENT_STORE_OP_STORE || rt.guest_va == 0) continue;
            vulkend_format_info_t fmt{};
            if (vulkend_lookup_mali_format(rt.mali_format, rt.srgb, &fmt) != VULKEND_FAULT_NONE) {
                return false;
            }
            const uint32_t bpp = fmt.bytes_per_block;
            if (rt.block_format == VULKEND_BLOCK_AFBC || rt.block_format == VULKEND_BLOCK_AFBC_TILED) {
                vulkend_afbc_desc_t d = rt.afbc_desc;
                d.width = pass.width;
                d.height = pass.height;
                d.bpp = bpp;
                if (rt.block_format == VULKEND_BLOCK_AFBC_TILED) d.tiled_headers = true;
                size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
                if (vulkend_afbc_calc_layout(&d, &hdr_bytes, &body_off, &total_bytes) != VULKEND_FAULT_NONE ||
                    total_bytes < body_off) {
                    return false;
                }
                const size_t body_bytes = total_bytes - body_off;
                const size_t actual_body_off = (rt.row_stride != 0u) ? static_cast<size_t>(rt.row_stride) : body_off;
                size_t hdr_idx = 0, body_idx = 0;
                if (!add_region(i, pass.as_nr, rt.guest_va, hdr_bytes, true, pass.width, pass.height, bpp, rt.row_stride, rt.block_format, &hdr_idx)) return false;
                if (!add_region(i, pass.as_nr, rt.guest_va + actual_body_off, body_bytes, true, pass.width, pass.height, bpp, rt.row_stride, rt.block_format, &body_idx)) return false;
                if (afbc_targets) {
                    bool dup = false;
                    for (const auto &et : *afbc_targets) {
                        if (et.as_nr == pass.as_nr && et.hdr_va == rt.guest_va) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        RtAfbcCompareTarget target{};
                        target.rt_index = i;
                        target.as_nr = pass.as_nr;
                        target.hdr_va = rt.guest_va;
                        target.hdr_snap_idx = hdr_idx;
                        target.body_snap_idx = body_idx;
                        target.hdr_bytes = hdr_bytes;
                        target.layout_body_off = body_off;
                        target.actual_body_off = actual_body_off;
                        target.total_bytes = total_bytes;
                        target.desc = d;
                        afbc_targets->push_back(target);
                    }
                }
            } else if (rt.block_format == VULKEND_BLOCK_TILED_U_INTERLEAVED) {
                uint32_t tx = (pass.width + 15u) / 16u;
                uint32_t ty = (pass.height + 15u) / 16u;
                size_t sz = static_cast<size_t>(tx) * ty * 256u * bpp;
                if (!add_region(i, pass.as_nr, rt.guest_va, sz, false, pass.width, pass.height, bpp, pass.width * bpp, VULKEND_BLOCK_TILED_U_INTERLEAVED, nullptr)) return false;
            } else {
                uint32_t stride = rt.row_stride ? rt.row_stride : (pass.width * bpp);
                size_t sz = static_cast<size_t>(stride) * pass.height;
                if (!add_region(i, pass.as_nr, rt.guest_va, sz, false, pass.width, pass.height, bpp, stride, VULKEND_BLOCK_LINEAR, nullptr)) return false;
            }
        }
    }
    return true;
}

static bool restore_rt_snapshot_regions(struct vulkend_mem *mem,
                                        const std::vector<RtSnapshotRegion> &regions) {
    for (const auto &reg : regions) {
        if (!vulkend_mem_write(mem, reg.as_nr, reg.va, reg.bytes.data(), reg.size).ok) {
            return false;
        }
    }
    return true;
}

static bool is_vulkend_async_submit_thread_env() {
    static const bool s_submit_thread_enabled = []() {
        const char *env = std::getenv("VULKEND_ASYNC_SUBMIT_THREAD");
        return !(env && (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0));
    }();
    if (!s_submit_thread_enabled) {
        return false;
    }
    return is_vulkend_async_batch_env() && (!is_vulkend_lockstep_env() || !get_vulkend_lockstep_hashes().empty());
}

struct LazyVulkendRouter {
    std::mutex mu;
    struct vulkend_device *dev = nullptr;
    /* Phase 8C: Decoupled 2-thread SPSC CSF-decode -> vulkend-submit pipeline */
    static constexpr uint32_t kSubmitRingCap = 64u;
    struct SubmitWorkItem {
        struct csffw_emu_state st_copy{};
        nterp::PreparedVulkendGfxPass prep{};
    };
    SubmitWorkItem submit_ring_[kSubmitRingCap];
    std::atomic<uint32_t> ring_head_{0u};
    std::atomic<uint32_t> ring_tail_{0u};
    std::atomic<bool> worker_active_{false};
    std::atomic<bool> worker_stop_{false};
    std::atomic<bool> worker_busy_{false};
    std::atomic<bool> worker_exited_{true};
    std::atomic<bool> dev_ready_{false};
    std::atomic<uint64_t> async_submits_enqueued_{0u};
    std::atomic<uint64_t> async_submits_completed_{0u};
    std::mutex ring_cv_mu_;
    std::condition_variable ring_not_empty_cv_;
    std::condition_variable ring_not_full_cv_;
    std::condition_variable ring_idle_cv_;
    std::thread submit_worker_;
    std::mutex hash_mu_;
    std::unordered_set<uint64_t> verified_translatable_gfx_hashes_;

    ~LazyVulkendRouter() {
        stop_submit_worker(/*during_exit=*/true);
    }

    static struct csffw_emu_state snapshot_st(const struct csffw_emu_state *st) {
        struct csffw_emu_state out{};
        if (!st) return out;
        out.lookup_page_fn = st->lookup_page_fn;
        out.lookup_page_user = st->lookup_page_user;
        out.translate_va_fn = st->translate_va_fn;
        out.translate_va_user = st->translate_va_user;
        out.inject_mmu_fault_fn = st->inject_mmu_fault_fn;
        out.inject_mmu_fault_user = st->inject_mmu_fault_user;
        return out;
    }

    void ensure_submit_worker_started() {
        if (worker_active_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(ring_cv_mu_);
        if (worker_active_.load(std::memory_order_relaxed)) return;
        worker_stop_.store(false, std::memory_order_release);
        worker_exited_.store(false, std::memory_order_release);
        submit_worker_ = std::thread([this]() { submit_worker_loop(); });
        worker_active_.store(true, std::memory_order_release);
        static std::atomic<LazyVulkendRouter *> s_exit_router{nullptr};
        s_exit_router.store(this, std::memory_order_release);
        static std::once_flag s_exit_hook_once;
        std::call_once(s_exit_hook_once, []() {
            std::atexit([]() {
                LazyVulkendRouter *r = s_exit_router.load(std::memory_order_acquire);
                if (!r) return;
                const char *diag = std::getenv("VULKEND_EXIT_DIAG");
                const bool do_diag = (diag && diag[0] == '1');
                if (do_diag) {
                    std::fprintf(stderr, "[vulkend:exit] submit_worker stop enter\n");
                    std::fflush(stderr);
                }
                r->stop_submit_worker(/*during_exit=*/true);
                if (do_diag) {
                    std::fprintf(stderr, "[vulkend:exit] submit_worker stop done\n");
                    std::fflush(stderr);
                }
            });
        });
    }

    void stop_submit_worker(bool during_exit = false) {
        if (!worker_active_.load(std::memory_order_acquire)) {
            if (submit_worker_.joinable()) {
                try {
                    submit_worker_.detach();
                } catch (...) {}
            }
            return;
        }
        try {
            if (!during_exit) {
                drain_submit_worker();
            }
            {
                std::lock_guard<std::mutex> lk(ring_cv_mu_);
                worker_stop_.store(true, std::memory_order_release);
            }
            ring_not_empty_cv_.notify_all();
            if (submit_worker_.joinable()) {
                if (std::this_thread::get_id() == submit_worker_.get_id()) {
                    submit_worker_.detach();
                } else if (during_exit) {
                    /* During Wine ExitProcess / libc exit(), other threads may already be
                     * terminated by the OS; wait briefly for clean exit, else detach so
                     * ~std::thread() never calls std::terminate(). */
                    std::unique_lock<std::mutex> lk(ring_cv_mu_);
                    const bool exited = ring_idle_cv_.wait_for(
                        lk, std::chrono::milliseconds(200),
                        [this]() { return worker_exited_.load(std::memory_order_acquire); });
                    lk.unlock();
                    if (exited) {
                        submit_worker_.join();
                    } else {
                        submit_worker_.detach();
                    }
                } else {
                    submit_worker_.join();
                }
            }
        } catch (...) {
            if (submit_worker_.joinable()) {
                try { submit_worker_.detach(); } catch (...) {}
            }
        }
        worker_active_.store(false, std::memory_order_release);
    }

    void drain_submit_worker() {
        if (!worker_active_.load(std::memory_order_acquire)) return;
        std::unique_lock<std::mutex> lk(ring_cv_mu_);
        ring_idle_cv_.wait(lk, [this]() {
            return ring_head_.load(std::memory_order_acquire) ==
                       ring_tail_.load(std::memory_order_acquire) &&
                   !worker_busy_.load(std::memory_order_acquire);
        });
    }

    void submit_worker_loop() {
        try {
        SubmitWorkItem worker_item{};
        for (;;) {
            uint32_t head = ring_head_.load(std::memory_order_relaxed);
            uint32_t tail = ring_tail_.load(std::memory_order_acquire);
            if (head == tail) {
                std::unique_lock<std::mutex> lk(ring_cv_mu_);
                worker_busy_.store(false, std::memory_order_release);
                ring_idle_cv_.notify_all();
                ring_not_empty_cv_.wait(lk, [this]() {
                    return worker_stop_.load(std::memory_order_acquire) ||
                           ring_head_.load(std::memory_order_relaxed) !=
                               ring_tail_.load(std::memory_order_acquire);
                });
                if (worker_stop_.load(std::memory_order_acquire) &&
                    ring_head_.load(std::memory_order_relaxed) ==
                        ring_tail_.load(std::memory_order_acquire)) {
                    worker_exited_.store(true, std::memory_order_release);
                    ring_idle_cv_.notify_all();
                    return;
                }
                worker_busy_.store(true, std::memory_order_release);
                continue;
            }
            worker_busy_.store(true, std::memory_order_release);
            std::swap(worker_item, submit_ring_[head % kSubmitRingCap]);
            ring_head_.store(head + 1u, std::memory_order_release);
            ring_not_full_cv_.notify_one();
            (void)exec_graphics_sync(&worker_item.st_copy, worker_item.prep);
            async_submits_completed_.fetch_add(1u, std::memory_order_release);
        }
        } catch (...) {
            worker_exited_.store(true, std::memory_order_release);
            ring_idle_cv_.notify_all();
        }
    }

    bool enqueue_graphics_async(const struct csffw_emu_state *st,
                                nterp::PreparedVulkendGfxPass &prep) {
        ensure_submit_worker_started();
        uint32_t tail = ring_tail_.load(std::memory_order_relaxed);
        uint32_t head = ring_head_.load(std::memory_order_acquire);
        if (tail - head >= kSubmitRingCap) {
            std::unique_lock<std::mutex> lk(ring_cv_mu_);
            ring_not_full_cv_.wait(lk, [this, tail]() {
                return (tail - ring_head_.load(std::memory_order_acquire)) < kSubmitRingCap;
            });
        }
        submit_ring_[tail % kSubmitRingCap].st_copy = snapshot_st(st);
        const uint64_t saved_tiler_va = prep.tiler_va;
        const bool saved_consume_tiler = prep.consume_tiler;
        const bool saved_has_draws = prep.has_draws;
        std::swap(submit_ring_[tail % kSubmitRingCap].prep, prep);
        /* v160: Preserve scalar metadata on the caller's recycled scratch buffer
         * (matching pre-v159 std::move semantics) so post-submit tiler queue
         * consumption always sees the current pass's tiler_va/consume_tiler. */
        prep.tiler_va = saved_tiler_va;
        prep.consume_tiler = saved_consume_tiler;
        prep.has_draws = saved_has_draws;
        ring_tail_.store(tail + 1u, std::memory_order_release);
        async_submits_enqueued_.fetch_add(1u, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(ring_cv_mu_);
            ring_not_empty_cv_.notify_one();
        }
        return true;
    }
    bool init_failed = false;
    bool dev_lockstep_mode = false;
    uint64_t synced_tlb_gen = 0;
    const struct csffw_emu_state *last_tlb_st = nullptr;
    const void *last_tlb_user = nullptr;
    CsfMemCtx mctx{nullptr};
    struct csffw_emu_state saved_flush_st{};
    bool has_saved_flush_st = false;
    nterp::NterpVulkendAdapter lockstep_adapter{};

    void capture_flush_callbacks_locked(const struct csffw_emu_state *st) {
        if (!st) return;
        saved_flush_st = {};
        saved_flush_st.lookup_page_fn = st->lookup_page_fn;
        saved_flush_st.lookup_page_user = st->lookup_page_user;
        saved_flush_st.translate_va_fn = st->translate_va_fn;
        saved_flush_st.translate_va_user = st->translate_va_user;
        saved_flush_st.inject_mmu_fault_fn = st->inject_mmu_fault_fn;
        saved_flush_st.inject_mmu_fault_user = st->inject_mmu_fault_user;
        saved_flush_st.as_nr = st->as_nr;
        has_saved_flush_st = true;
    }
    std::unordered_set<uint64_t> untranslatable_hashes;
    std::unordered_set<uint64_t> untranslatable_gfx_hashes;
    struct PendingVaMap {
        uint32_t as_nr = 0;
        uint64_t guest_va = 0;
        void *host_ptr = nullptr;
        size_t size_bytes = 0;
        uint32_t perm_flags = 0;
    };
    std::vector<PendingVaMap> pending_va_maps;

    bool ensure_device_locked() {
        if (init_failed) return false;
        if (dev) return true;
        const bool enable_lockstep = is_vulkend_lockstep_env();
        const bool ls_hash_filter_active = !get_vulkend_lockstep_hashes().empty();
        dev_lockstep_mode = enable_lockstep;
        vulkend_config_t cfg{};
        /* When PANTHOR_VULKEND_LOCKSTEP_HASH targets specific graphics shaders,
         * keep compute on VULKAN_ONLY so init texture-upload dispatches stay fast. */
        cfg.mode = (enable_lockstep && !ls_hash_filter_active)
                       ? VULKEND_MODE_LOCKSTEP_DIFF
                       : VULKEND_MODE_VULKAN_ONLY;
        cfg.gpu_arch = 11u;
        cfg.disable_gfx_lockstep = enable_lockstep;
        cfg.enable_async_batching = ((!enable_lockstep || ls_hash_filter_active) && is_vulkend_async_batch_env());
        cfg.mem_ops.lookup_page = csf_lookup_page;
        cfg.mem_ops.lookup_range = csf_lookup_range;
    cfg.mem_ops.lookup_bo_gen = csf_lookup_bo_gen;
        cfg.mem_ctx = &mctx;
        dev = vulkend_device_create(&cfg);
        if (!dev) {
            init_failed = true;
            return false;
        }
        try_register_phys_slab_on_dev(dev);
        if (!pending_va_maps.empty()) {
            for (const auto &pm : pending_va_maps) {
                (void)vulkend_notify_va_map(dev, pm.as_nr, pm.guest_va,
                                            pm.host_ptr, pm.size_bytes, pm.perm_flags);
            }
            pending_va_maps.clear();
        }
        vulkend_shader_provider_ops_t spv_ops = valhall_to_spirv_make_vulkend_provider_ops();
        vulkend_register_shader_provider(dev, &spv_ops, nullptr, 100);
        if (enable_lockstep) {
            vulkend_shader_provider_ops_t nterp_ops = nterp::nterp_make_vulkend_provider_ops();
            vulkend_register_shader_provider(dev, &nterp_ops, &lockstep_adapter, 50);
        }
        dev_ready_.store(true, std::memory_order_release);
        return true;
    }

    const char *last_gfx_reject_reason() const noexcept {
        return last_gfx_reject_reason_ ? last_gfx_reject_reason_ : "unknown";
    }

    int exec_graphics_sync(const struct csffw_emu_state *st,
                           const nterp::PreparedVulkendGfxPass &prep) {
        std::lock_guard<std::mutex> lk(mu);
        last_gfx_reject_reason_ = nullptr;
        if (!ensure_device_locked()) {
            last_gfx_reject_reason_ = "device_init_failed";
            return -1;
        }
        struct vulkend_device *gdev = dev;
        if (prep.passes.empty() || !gdev) {
            last_gfx_reject_reason_ = "empty_passes_or_null_device";
            return -1;
        }
        for (const auto &p : prep.passes) {
            uint64_t key = p.vs_code_hash ^ (p.fs_code_hash * 0x9E3779B97F4A7C15ULL);
            if (key != 0 && untranslatable_gfx_hashes.count(key)) {
                last_gfx_reject_reason_ = "cached_untranslatable_gfx";
                return -1;
            }
        }
        const uint64_t cur_gen = g_csf_mmu_tlb_gen.load(std::memory_order_acquire);
        const void *cur_user = st->lookup_page_user ? st->lookup_page_user : st->translate_va_user;
        capture_flush_callbacks_locked(st);
        mctx.st = st;
        mctx.gen = cur_gen;
        if (cur_gen != synced_tlb_gen || last_tlb_st != st || last_tlb_user != cur_user) {
            vulkend_mem_invalidate_tlb(vulkend_device_mem(gdev));
            synced_tlb_gen = cur_gen;
            last_tlb_st = st;
            last_tlb_user = cur_user;
        }
        int rc = 0;
        if (prep.passes.size() > 1u) {
            rc = vulkend_exec_graphics_batch(gdev, prep.passes.data(),
                                             static_cast<uint32_t>(prep.passes.size()));
            if (rc != 0) {
                const char *why = vulkend_last_gfx_reject_reason(gdev);
                last_gfx_reject_reason_ = why ? why : "exec_graphics_batch_failed";
                for (size_t pi = 0; pi < prep.passes.size(); ++pi) {
                    const auto &p = prep.passes[pi];
                    std::fprintf(stderr, "[bridge_gfx_fail] batch %zu/%zu vs=0x%llx fs=0x%llx rc=%d why=%s w=%u h=%u rts=%u ds=%d\n",
                                 pi, prep.passes.size(),
                                 (unsigned long long)p.vs_code_hash,
                                 (unsigned long long)p.fs_code_hash, rc,
                                 last_gfx_reject_reason_, p.width, p.height, p.rt_count,
                                 p.ds.enabled ? 1 : 0);
                }
            }
        } else {
            const auto &p = prep.passes[0];
            rc = vulkend_exec_graphics(gdev, &p);
            if (rc != 0) {
                const char *why = vulkend_last_gfx_reject_reason(gdev);
                last_gfx_reject_reason_ = why ? why : "exec_graphics_failed";
                std::fprintf(stderr, "[bridge_gfx_fail] single vs=0x%llx fs=0x%llx rc=%d why=%s clear_only=%d w=%u h=%u rts=%u ds=%d rt0_fmt=%u rt0_blk=%u ds_fmt=%u ds_blk=%u\n",
                             (unsigned long long)p.vs_code_hash,
                             (unsigned long long)p.fs_code_hash, rc,
                             last_gfx_reject_reason_, p.clear_only ? 1 : 0,
                             p.width, p.height, p.rt_count, p.ds.enabled ? 1 : 0,
                             p.rt_count ? p.rts[0].mali_format : 0u,
                             p.rt_count ? static_cast<unsigned>(p.rts[0].block_format) : 0u,
                             p.ds.enabled ? p.ds.mali_format : 0u,
                             p.ds.enabled ? static_cast<unsigned>(p.ds.block_format) : 0u);
                const bool is_runtime_flush_or_fault =
                    (std::strcmp(last_gfx_reject_reason_, "exec_gfx_L3601") == 0) ||
                    (std::strcmp(last_gfx_reject_reason_, "exec_gfx_L3606") == 0) ||
                    (std::strcmp(last_gfx_reject_reason_, "exec_graphics_failed") == 0);
                uint64_t key = p.vs_code_hash ^ (p.fs_code_hash * 0x9E3779B97F4A7C15ULL);
                if (!is_runtime_flush_or_fault && key != 0) {
                    if (untranslatable_gfx_hashes.size() > 4096u) untranslatable_gfx_hashes.clear();
                    untranslatable_gfx_hashes.insert(key);
                }
            }
        }
        if (rc == 0) {
            std::lock_guard<std::mutex> hlk(hash_mu_);
            if (verified_translatable_gfx_hashes_.size() > 4096u) {
                verified_translatable_gfx_hashes_.clear();
            }
            for (const auto &p : prep.passes) {
                uint64_t key = p.vs_code_hash ^ (p.fs_code_hash * 0x9E3779B97F4A7C15ULL);
                if (key != 0) verified_translatable_gfx_hashes_.insert(key);
            }
        }
        if (rc == 0 && is_vulkend_lockstep_env() && get_vulkend_lockstep_hashes().empty()) {
            (void)vulkend_flush_pending(gdev);
        }
        mctx.st = nullptr;
        return rc;
    }

    const char *last_gfx_reject_reason_ = nullptr;

    int try_run_graphics(const struct csffw_emu_state *st,
                         nterp::PreparedVulkendGfxPass &prep) {
        if (prep.passes.empty()) {
            last_gfx_reject_reason_ = "empty_passes";
            return -1;
        }
        if (dev_ready_.load(std::memory_order_acquire) && is_vulkend_async_submit_thread_env()) {
            bool all_verified = true;
            {
                std::lock_guard<std::mutex> hlk(hash_mu_);
                for (const auto &p : prep.passes) {
                    uint64_t key = p.vs_code_hash ^ (p.fs_code_hash * 0x9E3779B97F4A7C15ULL);
                    if (key == 0 || !verified_translatable_gfx_hashes_.count(key)) {
                        all_verified = false;
                        break;
                    }
                }
            }
            if (all_verified) {
                enqueue_graphics_async(st, prep);
                return 0;
            }
        }
        drain_submit_worker();
        return exec_graphics_sync(st, prep);
    }

    int try_run_compute(const struct csffw_emu_state *st,
                        uint32_t as_nr,
                        uint64_t shader_hash,
                        uint32_t wgx, uint32_t wgy, uint32_t wgz,
                        uint32_t lsx, uint32_t lsy, uint32_t lsz,
                        uint64_t spd_va, uint64_t tsd_va,
                        uint64_t fau_va, uint32_t fau_words,
                        uint64_t srt_va, uint32_t srt_count) {
        drain_submit_worker();
        std::lock_guard<std::mutex> lk(mu);
        const int dbg = g_debug_log.load(std::memory_order_relaxed);
        if (spd_va == 0) {
            if (dbg > 0) std::fprintf(stderr, "[nterp_csf_bridge] VULKEND_COMPUTE_REJECT why=spd_va_zero\n");
            return -1;
        }
        if (shader_hash != 0 && untranslatable_hashes.count(shader_hash)) {
            if (dbg > 0) std::fprintf(stderr, "[nterp_csf_bridge] VULKEND_COMPUTE_REJECT why=cached_untranslatable hash=0x%llx\n", (unsigned long long)shader_hash);
            return -1;
        }
        if (!ensure_device_locked()) {
            if (dbg > 0) std::fprintf(stderr, "[nterp_csf_bridge] VULKEND_COMPUTE_REJECT why=device_init_failed\n");
            return -1;
        }
        uint32_t vregs[50] = {};
        vregs[32] = wgx;
        vregs[33] = wgy;
        vregs[34] = wgz;
        vregs[36] = lsx;
        vregs[37] = lsy;
        vregs[38] = lsz;
        vregs[40] = static_cast<uint32_t>(spd_va & 0xFFFFFFFFu);
        vregs[41] = static_cast<uint32_t>(spd_va >> 32);
        vregs[42] = static_cast<uint32_t>(tsd_va & 0xFFFFFFFFu);
        vregs[43] = static_cast<uint32_t>(tsd_va >> 32);
        vregs[44] = static_cast<uint32_t>(fau_va & 0xFFFFFFFFu);
        vregs[45] = static_cast<uint32_t>(fau_va >> 32);
        vregs[46] = static_cast<uint32_t>(srt_va & 0xFFFFFFFFu);
        vregs[47] = static_cast<uint32_t>(srt_va >> 32);
        vregs[48] = fau_words;
        vregs[49] = (srt_va != 0 && srt_count == 0) ? 1u : srt_count;

        const uint64_t cur_gen = g_csf_mmu_tlb_gen.load(std::memory_order_acquire);
        const void *cur_user = st->lookup_page_user ? st->lookup_page_user : st->translate_va_user;
        capture_flush_callbacks_locked(st);
        mctx.st = st;
        mctx.gen = cur_gen;
        if (cur_gen != synced_tlb_gen || last_tlb_st != st || last_tlb_user != cur_user) {
            vulkend_mem_invalidate_tlb(vulkend_device_mem(dev));
            synced_tlb_gen = cur_gen;
            last_tlb_st = st;
            last_tlb_user = cur_user;
        }
        int rc = vulkend_on_csf_gpu_run(dev, as_nr, 0x04u, vregs, 50u);
        mctx.st = nullptr;
        /* Do not cache rc != 0 in untranslatable_hashes here: vulkend_shader_cache
         * already maintains neg_cache_ for true translation failures, whereas rc != 0
         * may be a transient runtime BDA fault or staging error on a valid shader. */
        return rc;
    }

    void flush_pending(const struct csffw_emu_state *st,
                       vulkend_flush_mode_t mode = VULKEND_FLUSH_FULL_D2H) {
        drain_submit_worker();
        std::lock_guard<std::mutex> lk(mu);
        if (!dev) return;
        const struct csffw_emu_state *prev_st = mctx.st;
        if (st) {
            mctx.st = st;
            mctx.gen = g_csf_mmu_tlb_gen.load(std::memory_order_acquire);
        } else if (!mctx.st && has_saved_flush_st) {
            mctx.st = &saved_flush_st;
            mctx.gen = g_csf_mmu_tlb_gen.load(std::memory_order_acquire);
        }
        vulkend_flush_pending_ex(dev, mode);
        mctx.st = prev_st;
        if (!st) {
            has_saved_flush_st = false;
        }
    }

    void invalidate_guest_ranges(uint32_t as_nr, const vulkend_guest_range_t *ranges, size_t count) {
        if (!dev_ready_.load(std::memory_order_acquire) || !dev) return;
        std::lock_guard<std::mutex> lk(mu);
        if (!dev) return;
        vulkend_invalidate_guest_ranges(dev, as_nr, ranges, count);
    }

    void flush_va_range(uint64_t guest_va, size_t size_bytes, uint64_t max_tl_cap = 0u) {
        if (!dev_ready_.load(std::memory_order_acquire) || !dev) return;
        if (max_tl_cap > 0u &&
            vulkend_try_flush_va_range_lockfree(dev, UINT32_MAX, guest_va, size_bytes, max_tl_cap) == 0) {
            return;
        }
        drain_submit_worker();
        std::lock_guard<std::mutex> lk(mu);
        if (!dev) return;
        const struct csffw_emu_state *prev_st = mctx.st;
        if (!mctx.st && has_saved_flush_st) {
            mctx.st = &saved_flush_st;
            mctx.gen = g_csf_mmu_tlb_gen.load(std::memory_order_acquire);
        }
        vulkend_flush_va_range_up_to_tl(dev, UINT32_MAX, guest_va, size_bytes, max_tl_cap);
        mctx.st = prev_st;
    }

    int flat_bo_alloc(size_t size_bytes, uint64_t *out_bo_id, void **out_host_ptr,
                      int *out_memfd, size_t *out_memfd_offset, uint64_t *out_vk_bda) {
        std::lock_guard<std::mutex> lk(mu);
        if (!dev) return -1;
        vulkend_flat_bo_info_t info{};
        if (vulkend_flat_bo_alloc(dev, size_bytes, &info) != 0) return -1;
        if (out_bo_id) *out_bo_id = info.bo_id;
        if (out_host_ptr) *out_host_ptr = info.host_ptr;
        if (out_memfd) *out_memfd = info.memfd;
        if (out_memfd_offset) *out_memfd_offset = info.memfd_offset;
        if (out_vk_bda) *out_vk_bda = info.vk_bda;
        return 0;
    }

    int flat_bo_retire(uint64_t bo_id) {
        std::lock_guard<std::mutex> lk(mu);
        if (!dev || bo_id == 0ULL) return -1;
        return vulkend_flat_bo_retire(dev, bo_id);
    }

    void notify_va_map(uint32_t as_nr, uint64_t guest_va, void *host_ptr,
                       size_t size_bytes, uint32_t perm_flags) {
        std::lock_guard<std::mutex> lk(mu);
        if (!dev) {
            pending_va_maps.push_back({as_nr, guest_va, host_ptr, size_bytes, perm_flags});
            return;
        }
        (void)vulkend_notify_va_map(dev, as_nr, guest_va, host_ptr, size_bytes, perm_flags);
    }

    void notify_va_unmap(uint32_t as_nr, uint64_t guest_va, size_t size_bytes) {
        if (dev_ready_.load(std::memory_order_acquire)) {
            drain_submit_worker();
        }
        std::lock_guard<std::mutex> lk(mu);
        if (!dev) {
            const bool clear_all = (guest_va == 0ULL && size_bytes == SIZE_MAX);
            const uint64_t unmap_end = clear_all ? UINT64_MAX : (guest_va + size_bytes);
            pending_va_maps.erase(
                std::remove_if(pending_va_maps.begin(), pending_va_maps.end(),
                               [&](const PendingVaMap &m) {
                                   if (as_nr != UINT32_MAX && m.as_nr != as_nr) return false;
                                   if (clear_all) return true;
                                   return m.guest_va < unmap_end &&
                                          (m.guest_va + m.size_bytes) > guest_va;
                               }),
                pending_va_maps.end());
            return;
        }
        (void)vulkend_notify_va_unmap(dev, as_nr, guest_va, size_bytes);
    }

    int export_wsi_dmabuf(uint64_t guest_va, int *out_dmabuf_fd, int *out_sync_fd,
                          uint64_t *out_modifier, uint32_t *out_stride) {
        drain_submit_worker();
        std::lock_guard<std::mutex> lk(mu);
        if (!dev) return -1;
        return vulkend_export_surface_dmabuf_sync(dev, UINT32_MAX, guest_va, out_dmabuf_fd,
                                                  out_sync_fd, out_modifier, out_stride);
    }
    uint64_t host_present_create(uint32_t kind, uint32_t width, uint32_t height,
                                 uint32_t vk_format, uint32_t present_mode,
                                 uint32_t min_image_count,
                                 void *native_display, uint64_t native_window,
                                 uint32_t *out_image_count) {
        std::lock_guard<std::mutex> lk(mu);
        if (!ensure_device_locked()) return 0u;
        vulkend_host_surface_desc_t desc{};
        desc.kind = kind;
        desc.width = width;
        desc.height = height;
        desc.vk_format = vk_format;
        desc.present_mode = present_mode;
        desc.min_image_count = min_image_count;
        desc.native_display = native_display;
        desc.native_window = native_window;
        return vulkend_host_present_create(dev, &desc, out_image_count);
    }
    int host_present_register_image(uint64_t swapchain_handle, uint32_t img_idx,
                                    uint64_t guest_va, uint32_t width, uint32_t height,
                                    uint32_t vk_format) {
        std::lock_guard<std::mutex> lk(mu);
        if (!dev) return -1;
        return vulkend_host_present_register_image(dev, swapchain_handle, img_idx, guest_va,
                                                   width, height, vk_format);
    }
    int host_present_acquire(uint64_t swapchain_handle, uint64_t timeout_ns,
                             uint32_t *out_host_idx) {
        if (!dev_ready_.load(std::memory_order_acquire) || !dev) return -1;
        return vulkend_host_present_acquire(dev, swapchain_handle, timeout_ns, out_host_idx);
    }
    void host_present_arm(uint64_t swapchain_handle, uint32_t guest_img_idx) {
        if (!dev_ready_.load(std::memory_order_acquire) || !dev) return;
        vulkend_host_present_arm(dev, swapchain_handle, guest_img_idx);
    }
    int host_present_submit(uint64_t swapchain_handle, uint32_t guest_img_idx) {
        drain_submit_worker();
        std::lock_guard<std::mutex> lk(mu);
        if (!dev) return -1;
        vulkend_record_frame_rusage_counters(dev);
        return vulkend_host_present_submit(dev, swapchain_handle, guest_img_idx);
    }
    void report_mmu_stats(uint64_t tlb_hits, uint64_t tlb_misses, uint64_t lpae_walks) {
        std::lock_guard<std::mutex> lk(mu);
        if (!dev) return;
        vulkend_set_external_mmu_stats(dev, tlb_hits, tlb_misses, lpae_walks);
    }
    void host_present_destroy(uint64_t swapchain_handle) {
        drain_submit_worker();
        std::lock_guard<std::mutex> lk(mu);
        if (!dev) return;
        vulkend_host_present_destroy(dev, swapchain_handle);
    }
    uint64_t get_timeline_value() {
        if (!dev_ready_.load(std::memory_order_acquire) || !dev) return 0u;
        return vulkend_get_timeline_value(dev);
    }
    uint64_t get_submitted_timeline_value() {
        if (!dev_ready_.load(std::memory_order_acquire) || !dev) return 0u;
        return vulkend_get_submitted_timeline_value(dev);
    }
    int wait_timeline_value(uint64_t val, uint64_t timeout_ns) {
        if (!dev_ready_.load(std::memory_order_acquire) || !dev) return 0;
        return vulkend_wait_timeline_value(dev, val, timeout_ns);
    }
    int submit_async_timeline_fence(uint64_t *out_val) {
        drain_submit_worker();
        std::lock_guard<std::mutex> lk(mu);
        return dev ? vulkend_submit_async_timeline_fence(dev, out_val) : -1;
    }
    uint64_t reserve_pending_timeline() {
        drain_submit_worker();
        if (!dev_ready_.load(std::memory_order_acquire) || !dev) return 0u;
        return vulkend_reserve_pending_timeline(dev);
    }
    uint64_t trace_now_us() const {
        if (!dev_ready_.load(std::memory_order_acquire) || !dev) return 0u;
        return vulkend_trace_now_us(dev);
    }
    void trace_slice(const char *name, const char *cat, uint32_t tid,
                     uint64_t ts_us, uint64_t dur_us,
                     const char *k0, uint64_t v0,
                     const char *k1, uint64_t v1) {
        if (!dev_ready_.load(std::memory_order_acquire) || !dev) return;
        vulkend_record_external_trace_slice(dev, name, cat, tid, ts_us, dur_us, k0, v0, k1, v1);
    }
};
/* Immortal heap singleton so Wine ExitProcess / libc static teardown never destroys
 * submit_worker_, ring mutexes, or VulkanRuntime prelift threads out from under dying threads. */
static LazyVulkendRouter &vulkend_router_singleton() {
    static LazyVulkendRouter *inst = new LazyVulkendRouter();
    return *inst;
}
#define g_vulkend_router (vulkend_router_singleton())

/* Resolve the CSF SYNC_SET/SYNC_ADD flush policy.
 * When demand-D2H (mprotect/userfaultfd) is inactive, HOST_COHERENT Vulkan memory
 * does not require a kernel BO_SYNC/MEM_SYNC before CPU readback after a fence,
 * so defaulting to FULL_D2H is required for soundness across both PanVK and DDK r54p3.
 * Callers can explicitly opt into wait-only sync via VULKEND_SYNC_FULL_D2H=0. */
static vulkend_flush_mode_t resolve_csf_sync_flush_mode(bool *out_demand_on, bool *out_async_on) {
    const char *dd = std::getenv("VULKEND_DEMAND_D2H");
    const char *as = std::getenv("VULKEND_ASYNC_SYNC");
    const bool demand_on = (dd && dd[0] == '1');
    const bool async_on = !(as && as[0] == '0');
    if (out_demand_on) *out_demand_on = demand_on;
    if (out_async_on) *out_async_on = async_on;
    if (demand_on && async_on) return VULKEND_FLUSH_SUBMIT_ASYNC;
    const char *fd = std::getenv("VULKEND_SYNC_FULL_D2H");
    if (fd && fd[0] == '0') return VULKEND_FLUSH_WAIT_ONLY;
    if (fd && fd[0] == '1') return VULKEND_FLUSH_FULL_D2H;
    /* v222 P8.2: Multisampled (msaa_layered) images are strictly VK_IMAGE_TILING_OPTIMAL
     * and cannot be read directly by the CPU without a GPU resolve/copy (which vulkend
     * handles via GPU->GPU extract or targeted flush_va_range/compute overlap). Default
     * CSF SYNC_SET to VULKEND_FLUSH_SYNC_LAZY_MSAA unless VULKEND_LAZY_MSAA_D2H=0. */
    const char *lm = std::getenv("VULKEND_LAZY_MSAA_D2H");
    if (lm && lm[0] == '0') return VULKEND_FLUSH_FULL_D2H;
    return VULKEND_FLUSH_SYNC_LAZY_MSAA;
}

static void csf_vulkend_flush_hook_cb(struct csffw_emu_state *st,
                                      uint64_t /*sync_va*/,
                                      void * /*user*/) {
    static const vulkend_flush_mode_t sync_mode = []() {
        bool demand_on = false;
        bool async_on = true;
        const vulkend_flush_mode_t mode = resolve_csf_sync_flush_mode(&demand_on, &async_on);
        const char *dbg = std::getenv("PANTHOR_EXEC_DEBUG");
        const char *tf = std::getenv("VULKEND_TRACE_FLUSH");
        if ((dbg && dbg[0] == '1') || (tf && tf[0] == '1')) {
            const char *mode_name =
                (mode == VULKEND_FLUSH_SUBMIT_ASYNC)   ? "SUBMIT_ASYNC" :
                (mode == VULKEND_FLUSH_WAIT_ONLY)      ? "WAIT_ONLY" :
                (mode == VULKEND_FLUSH_SYNC_LAZY_MSAA) ? "SYNC_LAZY_MSAA" : "FULL_D2H";
            std::fprintf(stderr,
                         "[nterp_csf_bridge] SYNC_FLUSH_POLICY mode=%s demand_d2h=%d async_sync=%d\n",
                         mode_name, demand_on ? 1 : 0, async_on ? 1 : 0);
        }
        return mode;
    }();
    g_vulkend_router.flush_pending(st, sync_mode);
}

struct PersistentGfxMem {
    CsfMemCtx mctx{nullptr};
    struct vulkend_mem *mem = nullptr;
    uint64_t last_gen = 0;
    const struct csffw_emu_state *last_st = nullptr;
    const void *last_user = nullptr;

    ~PersistentGfxMem() {
        if (mem) {
            vulkend_mem_destroy(mem);
            mem = nullptr;
        }
    }

    struct vulkend_mem *acquire(const struct csffw_emu_state *st) {
        if (!mem) {
            vulkend_mem_ops_t mops{};
            mops.lookup_page = csf_lookup_page;
            mops.lookup_range = csf_lookup_range;
            mem = vulkend_mem_create(&mops, &mctx);
            if (!mem) return nullptr;
        }
        const uint64_t cur_gen = g_csf_mmu_tlb_gen.load(std::memory_order_acquire);
        const void *cur_user = st->lookup_page_user ? st->lookup_page_user : st->translate_va_user;
        mctx.st = st;
        mctx.gen = cur_gen;
        if (cur_gen != last_gen || last_st != st || last_user != cur_user) {
            vulkend_mem_invalidate_tlb(mem);
            last_gen = cur_gen;
            last_st = st;
            last_user = cur_user;
        }
        return mem;
    }

    void release() { mctx.st = nullptr; }
};

static int csf_vulkend_hook_cb(void * /*user*/,
                               const struct csffw_emu_state *st,
                               const MaliCsfGpuRunInfo *info,
                               const struct valhall_decoded_dispatch *dec) {
    if (!st || !info || !dec || !st->translate_va_fn) {
        return -1;
    }

    const uint32_t as_nr = info->as_nr ? info->as_nr : st->as_nr;
    const bool is_compute = (info->opcode == 0x04u || info->opcode == 0x2Cu);
    if (!is_compute) {
        static thread_local PersistentGfxMem tl_gfx_mem;
        struct vulkend_mem *gfx_mem = tl_gfx_mem.acquire(st);
        struct GfxMemScopeGuard {
            PersistentGfxMem *owner;
            ~GfxMemScopeGuard() { owner->release(); }
        } gfx_mem_guard{&tl_gfx_mem};
        if (gfx_mem) {
            /* Speculative descriptor/shader scans in GFX must not inject spurious MMU faults. */
            int dbg_g = g_debug_log.load(std::memory_order_relaxed);
            if (info->opcode == 0x06u || info->opcode == 0x0Cu) { /* RUN_IDVS / RUN_IDVS2 */
                bool ok = nterp::nterp_csf_gfx_queue_idvs(st, info, dec, gfx_mem, dbg_g);
                (void)gfx_mem;
                if (ok) {
                    g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
                    return 0;
                }
                g_graphics_skipped.fetch_add(1u, std::memory_order_relaxed);
                return 0;
            }
            if (info->opcode == 0x08u) { /* RUN_FULLSCREEN */
                bool ok = nterp::nterp_csf_gfx_queue_fullscreen(st, info, dec, gfx_mem, dbg_g);
                (void)gfx_mem;
                if (ok) {
                    g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
                    return 0;
                }
                g_graphics_skipped.fetch_add(1u, std::memory_order_relaxed);
                return 0;
            }
            if (info->opcode == 0x07u || info->opcode == 0x0Eu) { /* RUN_FRAGMENT / RUN_FRAGMENT2 */
                uint64_t fbd_va = info->fbd_va ? info->fbd_va
                                               : ((static_cast<uint64_t>(st->cshwif_regs[41]) << 32) | st->cshwif_regs[40]);
                const bool prefer_v2s =
                    (g_exec_backend_mode.load(std::memory_order_relaxed) ==
                     static_cast<int>(ExecBackendMode::Valhall2Spirv));
                if (prefer_v2s) {
                    static thread_local nterp::PreparedVulkendGfxPass prep{};
                    bool prepared = nterp::nterp_csf_gfx_prepare_vulkend(gfx_mem, as_nr, fbd_va, &prep, dbg_g);
                    if (prep.has_draws) {
                        const bool ls_hash_filter_active = !get_vulkend_lockstep_hashes().empty();
                        const bool ls_hash_ok = lockstep_hash_matches(prep);
                        const uint64_t ls_max_draws = get_vulkend_lockstep_max_draws();
                        const bool ls_budget_exceeded =
                            (ls_max_draws > 0u) &&
                            (g_graphics_lockstep_checks.load(std::memory_order_relaxed) >= ls_max_draws);
                        const bool gfx_lockstep =
                            is_vulkend_lockstep_env() && ls_hash_ok &&
                            (ls_hash_filter_active || !ls_budget_exceeded);
                        if (gfx_lockstep && prepared) {
                            maybe_dump_lockstep_shaders(prep);
                            std::fprintf(stderr, "[nterp_csf_bridge] LOCKSTEP_BEGIN fbd=0x%llx draws=%zu fs_hash=0x%016llx\n",
                                         static_cast<unsigned long long>(fbd_va), prep.passes.size(),
                                         prep.passes.empty() ? 0ULL : static_cast<unsigned long long>(prep.passes[0].fs_code_hash));
                            std::fflush(stderr);
                        }
                        std::vector<RtSnapshotRegion> initial_snaps;
                        std::vector<RtAfbcCompareTarget> afbc_targets;
                        bool snapped = false;
                        if (prepared && gfx_lockstep) {
                            g_vulkend_router.flush_pending(st);
                            snapped = collect_rt_snapshot_regions(gfx_mem, prep, &initial_snaps, &afbc_targets);
                        }
                        const uint64_t prep_tiler_va = prep.tiler_va;
                        const bool prep_consume_tiler = prep.consume_tiler;
                        const size_t n_prep_passes = prep.passes.size();
                        int vk_rc = prepared ? g_vulkend_router.try_run_graphics(st, prep) : -1;
                        if (dbg_g > 0) {
                            std::fprintf(stderr, "[nterp_csf_bridge] VULKEND_GFX_ROUTE fbd=0x%llx draws=%zu prepared=%d rc=%d\n",
                                         static_cast<unsigned long long>(fbd_va),
                                         n_prep_passes, prepared ? 1 : 0, vk_rc);
                        }
                        if (vk_rc == 0) {
                            if (gfx_lockstep) {
                                g_vulkend_router.flush_pending(st);
                            }
                            if (gfx_lockstep && snapped && !initial_snaps.empty()) {
                                std::vector<std::vector<uint8_t>> vk_bytes(initial_snaps.size());
                                bool read_ok = true;
                                for (size_t si = 0; si < initial_snaps.size(); ++si) {
                                    vk_bytes[si].resize(initial_snaps[si].size);
                                    if (!vulkend_mem_read(gfx_mem, initial_snaps[si].as_nr,
                                                          initial_snaps[si].va, vk_bytes[si].data(),
                                                          initial_snaps[si].size, VULKEND_ACCESS_READ).ok) {
                                        read_ok = false;
                                        break;
                                    }
                                }
                                if (read_ok && restore_rt_snapshot_regions(gfx_mem, initial_snaps)) {
                                    const uint32_t ls_qstep =
                                        compute_lockstep_quad_stride(prep, get_vulkend_lockstep_max_pixels());
                                    bool ref_ok = false;
                                    std::fprintf(stderr, "[nterp_csf_bridge] LOCKSTEP_VK_DONE fbd=0x%llx qstep=%u running nterp...\n",
                                                 static_cast<unsigned long long>(fbd_va), ls_qstep);
                                    std::fflush(stderr);
                                    {
                                        nterp::ScopedLockstepQuadStride ls_stride_guard(ls_qstep);
                                        ref_ok = nterp::nterp_csf_gfx_exec_fragment(gfx_mem, 0u, fbd_va, dbg_g);
                                    }
                                    std::fprintf(stderr, "[nterp_csf_bridge] LOCKSTEP_NTERP_DONE fbd=0x%llx ref_ok=%d\n",
                                                 static_cast<unsigned long long>(fbd_va), ref_ok ? 1 : 0);
                                    std::fflush(stderr);
                                    g_graphics_lockstep_checks.fetch_add(1u, std::memory_order_relaxed);
                                    if (ref_ok) {
                                        bool all_match = true;
                                        size_t total_checked = 0;
                                        std::vector<std::vector<uint8_t>> ref_bytes_all(initial_snaps.size());
                                        for (size_t si = 0; si < initial_snaps.size(); ++si) {
                                            ref_bytes_all[si].resize(initial_snaps[si].size);
                                            if (!vulkend_mem_read(gfx_mem, initial_snaps[si].as_nr,
                                                                  initial_snaps[si].va, ref_bytes_all[si].data(),
                                                                  initial_snaps[si].size, VULKEND_ACCESS_READ).ok) {
                                                all_match = false;
                                                break;
                                            }
                                        }
                                        auto diff_linear_pixels = [&](const uint8_t *ref_p, const uint8_t *vk_p,
                                                                      size_t buf_sz, uint32_t w, uint32_t h,
                                                                      uint32_t bpp, uint32_t stride,
                                                                      size_t *out_checked, size_t *out_diff_cnt,
                                                                      size_t *out_first_off, uint32_t *out_px,
                                                                      uint32_t *out_py, uint8_t *out_ref,
                                                                      uint8_t *out_vk, uint32_t *out_max_delta) {
                                            size_t checked = 0, diff_cnt = 0, first_off = 0;
                                            uint32_t fpx = 0, fpy = 0, max_delta = 0;
                                            uint8_t fref = 0, fvk = 0;
                                            for (uint32_t py = 0; py < h; ++py) {
                                                if (ls_qstep > 1u && (((py >> 1) % ls_qstep) != 0u)) continue;
                                                const size_t row_off = static_cast<size_t>(py) * stride;
                                                for (uint32_t px = 0; px < w; ++px) {
                                                    if (ls_qstep > 1u && (((px >> 1) % ls_qstep) != 0u)) continue;
                                                    const size_t px_off = row_off + static_cast<size_t>(px) * bpp;
                                                    if (px_off + bpp > buf_sz) continue;
                                                    checked += bpp;
                                                    for (uint32_t b = 0; b < bpp; ++b) {
                                                        const uint8_t rv = ref_p[px_off + b];
                                                        const uint8_t vv = vk_p[px_off + b];
                                                        if (rv != vv) {
                                                            if (diff_cnt == 0) {
                                                                first_off = px_off + b;
                                                                fpx = px;
                                                                fpy = py;
                                                                fref = rv;
                                                                fvk = vv;
                                                            }
                                                            uint32_t d = (rv > vv) ? static_cast<uint32_t>(rv - vv)
                                                                                   : static_cast<uint32_t>(vv - rv);
                                                            if (d > max_delta) max_delta = d;
                                                            diff_cnt++;
                                                        }
                                                    }
                                                }
                                            }
                                            *out_checked = checked;
                                            *out_diff_cnt = diff_cnt;
                                            *out_first_off = first_off;
                                            *out_px = fpx;
                                            *out_py = fpy;
                                            *out_ref = fref;
                                            *out_vk = fvk;
                                            *out_max_delta = max_delta;
                                        };
                                        // Gap #5A: Pixel-decoded AFBC lockstep comparison (unless raw AFBC requested).
                                        std::vector<bool> skip_raw_region(initial_snaps.size(), false);
                                        const bool use_decoded_afbc = !afbc_targets.empty() && !is_vulkend_lockstep_raw_afbc_env();
                                        if (all_match && use_decoded_afbc) {
                                            for (const auto &at : afbc_targets) {
                                                std::vector<uint8_t> ref_lin, vk_lin;
                                                auto fk_ref = decode_afbc_snapshot_to_linear(
                                                    at, ref_bytes_all[at.hdr_snap_idx], ref_bytes_all[at.body_snap_idx], &ref_lin);
                                                auto fk_vk = decode_afbc_snapshot_to_linear(
                                                    at, vk_bytes[at.hdr_snap_idx], vk_bytes[at.body_snap_idx], &vk_lin);
                                                if (fk_ref != VULKEND_FAULT_NONE || fk_vk != VULKEND_FAULT_NONE ||
                                                    ref_lin.size() != vk_lin.size()) {
                                                    std::fprintf(stderr,
                                                                 "[nterp_csf_bridge] VULKEND_GFX_LOCKSTEP AFBC_DECODE_FALLBACK fbd=0x%llx rt=%u va=0x%llx fk_ref=%d fk_vk=%d\n",
                                                                 static_cast<unsigned long long>(fbd_va),
                                                                 at.rt_index, static_cast<unsigned long long>(at.hdr_va),
                                                                 static_cast<int>(fk_ref), static_cast<int>(fk_vk));
                                                    continue;
                                                }
                                                skip_raw_region[at.hdr_snap_idx] = true;
                                                skip_raw_region[at.body_snap_idx] = true;
                                                size_t checked = 0, first_off = 0, diff_cnt = 0;
                                                uint32_t px = 0, py = 0, max_delta = 0;
                                                uint8_t first_ref = 0, first_vk = 0;
                                                diff_linear_pixels(ref_lin.data(), vk_lin.data(), ref_lin.size(),
                                                                   at.desc.width, at.desc.height, at.desc.bpp,
                                                                   at.desc.width * at.desc.bpp,
                                                                   &checked, &diff_cnt, &first_off, &px, &py,
                                                                   &first_ref, &first_vk, &max_delta);
                                                total_checked += checked;
                                                if (diff_cnt > 0) {
                                                    all_match = false;
                                                    std::fprintf(stderr,
                                                                 "[nterp_csf_bridge] VULKEND_GFX_LOCKSTEP DIFF (afbc_decoded qstep=%u) fbd=0x%llx rt=%u va=0x%llx px=(%u,%u) first_off=%zu nterp=0x%02x vulkan=0x%02x diff_bytes=%zu/%zu max_delta=%u\n",
                                                                 ls_qstep, static_cast<unsigned long long>(fbd_va),
                                                                 at.rt_index, static_cast<unsigned long long>(at.hdr_va),
                                                                 px, py, first_off, first_ref, first_vk,
                                                                 diff_cnt, checked, max_delta);
                                                }
                                            }
                                        }
                                        for (size_t si = 0; all_match && si < initial_snaps.size(); ++si) {
                                            if (skip_raw_region[si]) continue;
                                            const auto &snap = initial_snaps[si];
                                            const auto &ref_bytes = ref_bytes_all[si];
                                            if (ls_qstep > 1u && snap.width > 0u && snap.height > 0u && snap.bpp > 0u) {
                                                size_t checked = 0, first_off = 0, diff_cnt = 0;
                                                uint32_t px = 0, py = 0, max_delta = 0;
                                                uint8_t first_ref = 0, first_vk = 0;
                                                if (snap.block_format == VULKEND_BLOCK_TILED_U_INTERLEAVED) {
                                                    const uint32_t lin_stride = snap.width * snap.bpp;
                                                    const size_t lin_sz = static_cast<size_t>(lin_stride) * snap.height;
                                                    std::vector<uint8_t> ref_lin(lin_sz, 0u), vk_lin(lin_sz, 0u);
                                                    auto fk_r = vulkend_morton_detile(ref_bytes.data(), ref_bytes.size(),
                                                                                      ref_lin.data(), lin_sz,
                                                                                      snap.width, snap.height, snap.bpp, lin_stride);
                                                    auto fk_v = vulkend_morton_detile(vk_bytes[si].data(), vk_bytes[si].size(),
                                                                                      vk_lin.data(), lin_sz,
                                                                                      snap.width, snap.height, snap.bpp, lin_stride);
                                                    if (fk_r == VULKEND_FAULT_NONE && fk_v == VULKEND_FAULT_NONE) {
                                                        diff_linear_pixels(ref_lin.data(), vk_lin.data(), lin_sz,
                                                                           snap.width, snap.height, snap.bpp, lin_stride,
                                                                           &checked, &diff_cnt, &first_off, &px, &py,
                                                                           &first_ref, &first_vk, &max_delta);
                                                    }
                                                } else {
                                                    diff_linear_pixels(ref_bytes.data(), vk_bytes[si].data(), ref_bytes.size(),
                                                                       snap.width, snap.height, snap.bpp, snap.row_stride,
                                                                       &checked, &diff_cnt, &first_off, &px, &py,
                                                                       &first_ref, &first_vk, &max_delta);
                                                }
                                                total_checked += checked;
                                                if (diff_cnt > 0) {
                                                    all_match = false;
                                                    std::fprintf(stderr,
                                                                 "[nterp_csf_bridge] VULKEND_GFX_LOCKSTEP DIFF (qstep=%u) fbd=0x%llx rt=%u va=0x%llx px=(%u,%u) first_off=%zu nterp=0x%02x vulkan=0x%02x diff_bytes=%zu/%zu max_delta=%u\n",
                                                                 ls_qstep, static_cast<unsigned long long>(fbd_va),
                                                                 snap.rt_index, static_cast<unsigned long long>(snap.va),
                                                                 px, py, first_off, first_ref, first_vk,
                                                                 diff_cnt, checked, max_delta);
                                                }
                                                continue;
                                            }
                                            total_checked += ref_bytes.size();
                                            size_t first_off = 0, diff_cnt = 0;
                                            uint32_t max_delta = 0;
                                            uint8_t first_ref = 0, first_vk = 0;
                                            for (size_t off = 0; off < ref_bytes.size(); ++off) {
                                                if (ref_bytes[off] != vk_bytes[si][off]) {
                                                    if (diff_cnt == 0) {
                                                        first_off = off;
                                                        first_ref = ref_bytes[off];
                                                        first_vk = vk_bytes[si][off];
                                                    }
                                                    uint32_t d = (ref_bytes[off] > vk_bytes[si][off])
                                                        ? static_cast<uint32_t>(ref_bytes[off] - vk_bytes[si][off])
                                                        : static_cast<uint32_t>(vk_bytes[si][off] - ref_bytes[off]);
                                                    if (d > max_delta) max_delta = d;
                                                    diff_cnt++;
                                                }
                                            }
                                            if (diff_cnt > 0) {
                                                all_match = false;
                                                std::fprintf(stderr,
                                                             "[nterp_csf_bridge] VULKEND_GFX_LOCKSTEP DIFF fbd=0x%llx rt=%u va=0x%llx first_off=%zu nterp=0x%02x vulkan=0x%02x diff_bytes=%zu/%zu max_delta=%u\n",
                                                             static_cast<unsigned long long>(fbd_va),
                                                             initial_snaps[si].rt_index,
                                                             static_cast<unsigned long long>(initial_snaps[si].va),
                                                             first_off, first_ref, first_vk,
                                                             diff_cnt, ref_bytes.size(), max_delta);
                                                if (dbg_g >= 2 && first_off + 16u <= ref_bytes.size()) {
                                                    std::fprintf(stderr, "  nterp[%zu..+16]:", first_off);
                                                    for (size_t k = 0; k < 16; ++k) std::fprintf(stderr, " %02x", ref_bytes[first_off + k]);
                                                    std::fprintf(stderr, "\n  vulkn[%zu..+16]:", first_off);
                                                    for (size_t k = 0; k < 16; ++k) std::fprintf(stderr, " %02x", vk_bytes[si][first_off + k]);
                                                    std::fprintf(stderr, "\n");
                                                }
                                            }
                                        }
                                        /* When strided lockstep ran, nterp only rendered sparse 2x2 quads,
                                         * so always restore vulkend's complete RT output for downstream passes. */
                                        if (ls_qstep > 1u) {
                                            for (size_t si = 0; si < initial_snaps.size(); ++si) {
                                                vulkend_mem_write(gfx_mem, initial_snaps[si].as_nr,
                                                                  initial_snaps[si].va, vk_bytes[si].data(),
                                                                  initial_snaps[si].size);
                                            }
                                        }
                                        (void)gfx_mem;
                                        if (all_match) {
                                            if (dbg_g > 0) {
                                                std::fprintf(stderr,
                                                             "[nterp_csf_bridge] VULKEND_GFX_LOCKSTEP PASS fbd=0x%llx regions=%zu afbc_decoded=%zu qstep=%u bytes=%zu (0 diffs)\n",
                                                             static_cast<unsigned long long>(fbd_va),
                                                             initial_snaps.size(), use_decoded_afbc ? afbc_targets.size() : 0u,
                                                             ls_qstep, total_checked);
                                            }
                                            g_graphics_vulkend_routed.fetch_add(1u, std::memory_order_relaxed);
                                        } else {
                                            g_graphics_lockstep_diffs.fetch_add(1u, std::memory_order_relaxed);
                                            g_graphics_fallbacks.fetch_add(1u, std::memory_order_relaxed);
                                        }
                                        g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
                                        return 0;
                                    }
                                    /* Reference failed; restore vulkend output. */
                                    for (size_t si = 0; si < initial_snaps.size(); ++si) {
                                        vulkend_mem_write(gfx_mem, initial_snaps[si].as_nr,
                                                          initial_snaps[si].va, vk_bytes[si].data(),
                                                          initial_snaps[si].size);
                                    }
                                    (void)gfx_mem;
                                    g_graphics_vulkend_routed.fetch_add(1u, std::memory_order_relaxed);
                                    g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
                                    return 0;
                                }
                            }
                            if (prep_consume_tiler) nterp::nterp_csf_gfx_consume_tiler_queue(prep_tiler_va);
                            (void)gfx_mem;
                            g_graphics_vulkend_routed.fetch_add(1u, std::memory_order_relaxed);
                            g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
                            return 0;
                        }
                        if (snapped && !initial_snaps.empty()) {
                            restore_rt_snapshot_regions(gfx_mem, initial_snaps);
                        }
                        g_graphics_fallbacks.fetch_add(1u, std::memory_order_relaxed);
                        if (!is_allow_nterp_fallback_enabled()) {
                            std::fprintf(stderr,
                                         "[nterp_csf_bridge] VULKEND_GFX_FAIL_EARLY fbd=0x%llx draws=%zu prepared=%d rc=%d why=%s (set PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=1 to opt into nterp fallback)\n",
                                         static_cast<unsigned long long>(fbd_va),
                                         prep.passes.size(), prepared ? 1 : 0, vk_rc,
                                         prepared ? g_vulkend_router.last_gfx_reject_reason() : "prepare_failed");
                            if (prep_tiler_va != 0u && prep_consume_tiler) {
                                nterp::nterp_csf_gfx_consume_tiler_queue(prep_tiler_va);
                            }
                            (void)gfx_mem;
                            return -1;
                        }
                    } else if (!is_allow_nterp_fallback_enabled()) {
                        static thread_local nterp::PreparedVulkendGfxPass clear_prep{};
                        bool is_noop = false;
                        const bool clear_ok = nterp::nterp_csf_gfx_prepare_vulkend_clear_only(
                            gfx_mem, as_nr, fbd_va, &clear_prep, &is_noop, dbg_g);
                        if (clear_ok && is_noop) {
                            (void)gfx_mem;
                            g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
                            return 0;
                        }
                        if (clear_ok && !clear_prep.passes.empty()) {
                            const int crc = g_vulkend_router.try_run_graphics(st, clear_prep);
                            if (crc == 0) {
                                (void)gfx_mem;
                                g_graphics_vulkend_routed.fetch_add(1u, std::memory_order_relaxed);
                                g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
                                return 0;
                            }
                            g_graphics_fallbacks.fetch_add(1u, std::memory_order_relaxed);
                            std::fprintf(stderr,
                                         "[nterp_csf_bridge] VULKEND_GFX_FAIL_EARLY fbd=0x%llx draws=0 clear_only=1 rc=%d why=%s (set PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=1 to opt into nterp fallback)\n",
                                         static_cast<unsigned long long>(fbd_va), crc,
                                         g_vulkend_router.last_gfx_reject_reason());
                            (void)gfx_mem;
                            return -1;
                        }
                        g_graphics_fallbacks.fetch_add(1u, std::memory_order_relaxed);
                        std::fprintf(stderr,
                                     "[nterp_csf_bridge] VULKEND_GFX_FAIL_EARLY fbd=0x%llx draws=0 prepared=0 rc=-1 (set PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=1 to opt into nterp fallback)\n",
                                     static_cast<unsigned long long>(fbd_va));
                        (void)gfx_mem;
                        return -1;
                    }
                }
                bool ok = nterp::nterp_csf_gfx_exec_fragment(gfx_mem, as_nr, fbd_va, dbg_g);
                if (dbg_g > 0) {
                    std::fprintf(stderr, "[nterp_csf_bridge] RUN_FRAGMENT fbd=0x%llx ok=%d (vulkend_gfx=%llu fallbacks=%llu)\n",
                                 static_cast<unsigned long long>(fbd_va), ok ? 1 : 0,
                                 static_cast<unsigned long long>(g_graphics_vulkend_routed.load(std::memory_order_relaxed)),
                                 static_cast<unsigned long long>(g_graphics_fallbacks.load(std::memory_order_relaxed)));
                }
                (void)gfx_mem;
                if (ok) {
                    g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
                    return 0;
                }
                g_graphics_skipped.fetch_add(1u, std::memory_order_relaxed);
                return 0;
            }
            (void)gfx_mem;
        }
        int dbg_g = g_debug_log.load(std::memory_order_relaxed);
        if (dbg_g > 0) {
            std::fprintf(stderr, "[nterp_csf_bridge] GFX_CMD opcode=0x%02x insn=0x%016llx shader=0x%llx vary=0x%llx frag=0x%llx fbd=0x%llx\n",
                         info->opcode, static_cast<unsigned long long>(info->insn),
                         static_cast<unsigned long long>(dec->shader_va),
                         static_cast<unsigned long long>(dec->vary_shader_va),
                         static_cast<unsigned long long>(dec->frag_shader_va),
                         static_cast<unsigned long long>(info->fbd_va));
            if (dbg_g >= 2) {
                for (int r = 0; r < 64; r += 8) {
                    std::fprintf(stderr, "  r%02d..r%02d: %08x %08x %08x %08x %08x %08x %08x %08x\n",
                                 r, r + 7,
                                 st->cshwif_regs[r], st->cshwif_regs[r+1], st->cshwif_regs[r+2], st->cshwif_regs[r+3],
                                 st->cshwif_regs[r+4], st->cshwif_regs[r+5], st->cshwif_regs[r+6], st->cshwif_regs[r+7]);
                }
            }
            if (dbg_g >= 3) {
                CsfMemCtx dmctx(st);
                vulkend_mem_ops_t dmops{};
                dmops.lookup_page = csf_lookup_page;
                struct vulkend_mem *dmem = vulkend_mem_create(&dmops, &dmctx);
                if (dmem) {
                    auto dump_sh = [&](const char *tag, uint64_t sva) {
                        if (!sva) return;
                        std::vector<uint8_t> sc;
                        scan_shader_bytes(dmem, as_nr, sva, sc);
                        std::fprintf(stderr, "  [%s shader 0x%llx, %zu insns]:\n", tag, (unsigned long long)sva, sc.size() / 8u);
                        for (size_t off = 0; off + 8u <= sc.size() && off < 512u; off += 8u) {
                            uint64_t raw = 0; std::memcpy(&raw, sc.data() + off, 8u);
                            nterp::NterpInsn di{};
                            const char *nm = "?", *vr = "";
                            if (nterp::nterp_decode(raw, 11u, &di) == nterp::NTERP_FAULT_NONE) {
                                nm = nterp::kNterpOpMeta[di.opcode].name;
                                vr = nterp::kNterpOpMeta[di.opcode].variant;
                            }
                            std::fprintf(stderr, "    %03zx: %016llx %-14s.%-6s dst=%u srcs=[%u,%u,%u]\n",
                                         off, (unsigned long long)raw, nm, vr, di.dst, di.src[0], di.src[1], di.src[2]);
                        }
                    };
                    dump_sh("POS", dec->shader_va);
                    dump_sh("VARY", dec->vary_shader_va);
                    dump_sh("FRAG", dec->frag_shader_va);
                    vulkend_mem_destroy(dmem);
                }
            }
        }
        g_graphics_skipped.fetch_add(1u, std::memory_order_relaxed);
        return 0;
    }

    g_compute_dispatches.fetch_add(1u, std::memory_order_relaxed);

    if (dec->shader_va == 0) {
        if (g_debug_log.load(std::memory_order_relaxed) > 0) {
            const uint32_t *spdp = (info->spd_va && st->translate_va_fn) ? static_cast<const uint32_t *>(st->translate_va_fn(info->spd_va, 32, st->translate_va_user)) : nullptr;
            std::fprintf(stderr, "[nterp_csf_bridge] SKIP_NO_SHADER op=0x%02x insn=0x%llx spd=0x%llx spdp=%p w0..3=(%08x %08x %08x %08x) w4..7=(%08x %08x %08x %08x) wg=(%u,%u,%u)\n",
                         info->opcode, (unsigned long long)info->insn, (unsigned long long)info->spd_va,
                         (const void *)spdp,
                         spdp ? spdp[0] : 0u, spdp ? spdp[1] : 0u, spdp ? spdp[2] : 0u, spdp ? spdp[3] : 0u,
                         spdp ? spdp[4] : 0u, spdp ? spdp[5] : 0u, spdp ? spdp[6] : 0u, spdp ? spdp[7] : 0u,
                         info->wg_x, info->wg_y, info->wg_z);
        }
        g_compute_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        return -1;
    }

    CsfMemCtx mctx(st);
    vulkend_mem_ops_t mops{};
    mops.lookup_page = csf_lookup_page;
    struct vulkend_mem *mem = vulkend_mem_create(&mops, &mctx);
    if (!mem) {
        g_compute_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        return -1;
    }
    vulkend_mem_set_fault_cb(mem, csf_on_vulkend_fault, &mctx);

    std::vector<uint8_t> code;
    size_t code_bytes = scan_shader_bytes(mem, as_nr, dec->shader_va, code);
    if (code_bytes < 8u) {
        vulkend_mem_destroy(mem);
        g_compute_fallbacks.fetch_add(1u, std::memory_order_relaxed);
        return -1;
    }

    /* Decode workgroup counts */
    uint32_t wgx = info->wg_x;
    uint32_t wgy = info->wg_y;
    uint32_t wgz = info->wg_z;
    if (info->opcode == 0x2Cu) { /* RUN_COMPUTE_INDIRECT */
        uint64_t ind_va = (static_cast<uint64_t>(st->cshwif_regs[41]) << 32) |
                          static_cast<uint64_t>(st->cshwif_regs[40]);
        uint32_t dims[3] = {0, 0, 0};
        if (ind_va != 0 && vulkend_mem_read(mem, as_nr, ind_va, dims, sizeof(dims), VULKEND_ACCESS_READ).ok) {
            wgx = dims[0];
            wgy = dims[1];
            wgz = dims[2];
        }
    }
    if (wgx == 0 || wgy == 0 || wgz == 0) {
        if (g_debug_log.load(std::memory_order_relaxed) > 0) {
            std::fprintf(stderr, "[nterp_csf_bridge] SKIP_ZERO_WG op=0x%02x shader=0x%llx wg=(%u,%u,%u) r33=0x%08x\n",
                         info->opcode, (unsigned long long)dec->shader_va, wgx, wgy, wgz, st->cshwif_regs[33]);
        }
        vulkend_mem_destroy(mem);
        g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
        return 0; /* Zero-workgroup dispatch is a valid no-op */
    }

    /* Decode local workgroup dimensions from CSF r33 (COMPUTE_SIZE_WORKGROUP) */
    uint32_t r33 = st->cshwif_regs[33];
    uint32_t lsx = (r33 & 0x3FFu) + 1u;
    uint32_t lsy = ((r33 >> 10) & 0x3FFu) + 1u;
    uint32_t lsz = ((r33 >> 20) & 0x3FFu) + 1u;

    /* Unpack FAU uniform buffer from CSF r08..r15 using RUN_COMPUTE FAU Select [47:46],
     * SRT from r00..r07 using SRT Select [41:40], and TSD from r24..r31 [45:44]. */
    const uint32_t srt_sel = static_cast<uint32_t>((info->insn >> 40) & 3u);
    const uint32_t tsd_sel = static_cast<uint32_t>((info->insn >> 44) & 3u);
    const uint32_t fau_sel = static_cast<uint32_t>((info->insn >> 46) & 3u);
    const uint32_t srt_reg = srt_sel * 2u;
    const uint32_t tsd_reg = 24u + tsd_sel * 2u;
    const uint32_t fau_reg = 8u + fau_sel * 2u;
    uint32_t fau_words[256] = {};
    uint32_t fau_word_count = 0;
    uint64_t raw_fau = (static_cast<uint64_t>(st->cshwif_regs[fau_reg + 1u]) << 32) |
                       static_cast<uint64_t>(st->cshwif_regs[fau_reg]);
    uint64_t fau_va = raw_fau & 0x0000FFFFFFFFFFFFULL;
    uint32_t fau_slots64 = static_cast<uint32_t>((raw_fau >> 56) & 0xFFu);
    if (fau_va != 0 && fau_slots64 > 0) {
        fau_word_count = fau_slots64 * 2u;
        if (fau_word_count > 256u) fau_word_count = 256u;
        if (!vulkend_mem_read(mem, as_nr, fau_va, fau_words, fau_word_count * sizeof(uint32_t),
                              VULKEND_ACCESS_READ).ok) {
            fau_word_count = 0;
        }
    }
    uint64_t raw_srt = ((static_cast<uint64_t>(st->cshwif_regs[srt_reg + 1u]) << 32) |
                        static_cast<uint64_t>(st->cshwif_regs[srt_reg]));
    if (raw_srt == 0) {
        raw_srt = info->srdt_va;
    }
    uint64_t srt_va = raw_srt & ~0x3FULL;
    uint32_t srt_count = static_cast<uint32_t>(raw_srt & 0x3FULL);
    uint64_t tsd_va = ((static_cast<uint64_t>(st->cshwif_regs[tsd_reg + 1u]) << 32) |
                       static_cast<uint64_t>(st->cshwif_regs[tsd_reg])) & 0x0000FFFFFFFFFFFFULL;

    /* Route compute dispatches to valhall2spirv/libvulkend by default (PANTHOR_EXEC_BACKEND
     * unset or "valhall2spirv"), or on large dispatches (> PANTHOR_NTERP_MAX_THREADS) when
     * rolled back via PANTHOR_EXEC_BACKEND=nterp; skip pathological >16M-thread stress shaders. */
    nterp::nterp_fuzz_tap_dump_shader("compute", 11u, code.data(), code.size(),
                                      fau_words, fau_word_count);
    vulkend_mem_set_fault_cb(mem, nullptr, nullptr);
    nterp::nterp_fuzz_tap_dump_compute_snapshot(11u, code.data(), code.size(),
                                                fau_words, fau_word_count,
                                                lsx, lsy, lsz, wgx, wgy, wgz,
                                                srt_va, srt_count, mem);
    vulkend_mem_set_fault_cb(mem, csf_on_vulkend_fault, &mctx);
    const uint64_t max_threads = g_max_threads.load(std::memory_order_relaxed);
    static const uint64_t kMaxVulkendComputeThreads = []() -> uint64_t {
        if (const char *env = std::getenv("PANTHOR_VULKEND_MAX_THREADS"); env && env[0] != '\0') {
            return std::strtoull(env, nullptr, 10);
        }
        return 16777216ULL;
    }();
    uint64_t total_threads = static_cast<uint64_t>(wgx) * wgy * wgz * lsx * lsy * lsz;
    const bool prefer_v2s =
        (g_exec_backend_mode.load(std::memory_order_relaxed) ==
         static_cast<int>(ExecBackendMode::Valhall2Spirv));
    const bool strict_emu = []() {
        const char *e = std::getenv("PANTHOR_STRICT_EMU");
        return e != nullptr && e[0] == '1';
    }();
    const bool over_nterp_cap = (max_threads > 0u && total_threads > max_threads);
    if (over_nterp_cap && kMaxVulkendComputeThreads > 0u &&
        total_threads > kMaxVulkendComputeThreads) {
        const bool fail_loud = strict_emu || (prefer_v2s && !is_allow_nterp_fallback_enabled());
        if (fail_loud || g_debug_log.load(std::memory_order_relaxed) > 0) {
            std::fprintf(stderr,
                         "%s[COMPUTE_BUDGET_EXCEEDED] shader=0x%llx threads=%llu cap=%llu\n",
                         fail_loud ? "[EMU_FAIL_LOUD] " : "[nterp_csf_bridge] ",
                         static_cast<unsigned long long>(dec->shader_va),
                         static_cast<unsigned long long>(total_threads),
                         static_cast<unsigned long long>(kMaxVulkendComputeThreads));
        }
        vulkend_mem_destroy(mem);
        g_compute_budget_skipped.fetch_add(1u, std::memory_order_relaxed);
        return fail_loud ? -1 : 0;
    }
    const bool route_small_large_nterp =
        prefer_v2s && !over_nterp_cap &&
        (nterp_csf_bridge_should_route_small_large_compute(total_threads, code.size()) != 0);
    if (route_small_large_nterp && g_debug_log.load(std::memory_order_relaxed) > 0) {
        std::fprintf(stderr,
                     "[nterp_csf_bridge] NTERP_SMALL_LARGE_COMPUTE shader=0x%llx threads=%llu code_bytes=%zu\n",
                     static_cast<unsigned long long>(dec->shader_va),
                     static_cast<unsigned long long>(total_threads), code.size());
    }
    if ((prefer_v2s && !route_small_large_nterp) || over_nterp_cap) {
        uint64_t sh_hash = dec->shader_hash;
        if (sh_hash == 0u) {
            sh_hash = 14695981039346656037ULL;
            for (uint8_t b : code) {
                sh_hash ^= static_cast<uint64_t>(b);
                sh_hash *= 1099511628211ULL;
            }
            if (sh_hash == 0u) sh_hash = 1ULL;
        }
        int vk_rc = g_vulkend_router.try_run_compute(
            st, as_nr, sh_hash, wgx, wgy, wgz, lsx, lsy, lsz,
            dec->spd_va, tsd_va, fau_va, fau_word_count, srt_va, srt_count);
        if (g_debug_log.load(std::memory_order_relaxed) > 0) {
            std::fprintf(stderr, "[nterp_csf_bridge] VULKEND_ROUTE shader=0x%llx threads=%llu max=%llu rc=%d\n",
                         static_cast<unsigned long long>(dec->shader_va),
                         static_cast<unsigned long long>(total_threads),
                         static_cast<unsigned long long>(max_threads), vk_rc);
        }
        if (vk_rc == 0) {
            vulkend_mem_destroy(mem);
            g_compute_vulkend_routed.fetch_add(1u, std::memory_order_relaxed);
            g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
            return 0;
        }
        if (prefer_v2s && !is_allow_nterp_fallback_enabled()) {
            std::fprintf(stderr,
                         "[nterp_csf_bridge] VULKEND_COMPUTE_FAIL_EARLY shader=0x%llx threads=%llu rc=%d (set PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=1 to opt into nterp fallback)\n",
                         static_cast<unsigned long long>(dec->shader_va),
                         static_cast<unsigned long long>(total_threads), vk_rc);
            vulkend_mem_destroy(mem);
            g_compute_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            return -1;
        }
        if (over_nterp_cap) {
            /* Fall back to software nterp up to 65536 threads for general shaders, and up to
             * 524288 threads for straight-line (no backward branch) transfer/copy shaders such as
             * PanVK 3D texture uploads (63x57x67 = 274k threads) and 400x300 image readbacks
             * (121k threads). Looping stress/delay dispatches (>65536 threads) stay budget-skipped. */
            bool has_backward_branch = false;
            for (size_t off = 0; off + 8u <= code.size(); off += 8u) {
                uint64_t w = 0;
                std::memcpy(&w, code.data() + off, 8u);
                uint32_t op8 = static_cast<uint32_t>((w >> 48) & 0xFFu);
                /* Valhall BRANCHZ/BRANCHZI/BRANCHZ_I16 (0x1F) with negative 27-bit signed offset. */
                if (op8 == 0x1Fu) {
                    int32_t rel = static_cast<int32_t>(static_cast<uint32_t>((w >> 8) & 0x07FFFFFFu) << 5) >> 5;
                    if (rel <= 0) {
                        has_backward_branch = true;
                        break;
                    }
                }
            }
            const uint64_t max_fallback_threads = has_backward_branch ? 65536ULL : 524288ULL;
            if (total_threads > max_fallback_threads) {
                if (strict_emu) {
                    std::fprintf(stderr,
                                 "[EMU_FAIL_LOUD] [COMPUTE_BUDGET_EXCEEDED] fallback shader=0x%llx threads=%llu cap=%llu\n",
                                 static_cast<unsigned long long>(dec->shader_va),
                                 static_cast<unsigned long long>(total_threads),
                                 static_cast<unsigned long long>(max_fallback_threads));
                }
                vulkend_mem_destroy(mem);
                g_compute_budget_skipped.fetch_add(1u, std::memory_order_relaxed);
                return strict_emu ? -1 : 0;
            }
        }
    }

    /* Ensure any queued vulkend GPU writes are visible in guest RAM before nterp reads them. */
    g_vulkend_router.flush_pending(st, VULKEND_FLUSH_FULL_D2H);

    vulkend_dispatch_ctx_t dctx{};
    dctx.as_nr = as_nr;
    dctx.gpu_arch = 11u; /* Valhall v11 (Mali-G715 / G615) */
    dctx.wg_count[0] = wgx;
    dctx.wg_count[1] = wgy;
    dctx.wg_count[2] = wgz;
    dctx.wg_size[0] = lsx;
    dctx.wg_size[1] = lsy;
    dctx.wg_size[2] = lsz;
    uint64_t dctx_hash = dec->shader_hash;
    if (dctx_hash == 0u) {
        dctx_hash = 14695981039346656037ULL;
        for (uint8_t b : code) {
            dctx_hash ^= static_cast<uint64_t>(b);
            dctx_hash *= 1099511628211ULL;
        }
        if (dctx_hash == 0u) dctx_hash = 1ULL;
    }
    dctx.code = code.data();
    dctx.code_bytes = code.size();
    dctx.code_hash = dctx_hash;
    dctx.shader_va = dec->shader_va;
    if (dec->spd_va != 0u) {
        uint32_t spd_w[2] = {};
        if (vulkend_mem_read(mem, as_nr, dec->spd_va, spd_w, sizeof(spd_w), VULKEND_ACCESS_READ).ok) {
            dctx.spd_stage = (spd_w[0] >> 4) & 0xFu;
            dctx.spd_suppress_nan = ((spd_w[0] >> 16) & 1u) != 0u;
            dctx.spd_ftz_mode = static_cast<uint8_t>((spd_w[0] >> 17) & 3u);
            dctx.spd_suppress_inf = ((spd_w[0] >> 19) & 1u) != 0u;
            dctx.spd_preload_mask = spd_w[1] & 0xFFFFu;
        }
    }
    dctx.fau_words = fau_words;
    dctx.fau_word_count = fau_word_count;
    dctx.srt_va = srt_va;
    dctx.srt_count = srt_count;
    dctx.mem = mem;

    nterp::NterpVulkendAdapter adapter{};
    if (tsd_va != 0) {
        uint32_t tsd[8] = {};
        if (vulkend_mem_read(mem, as_nr, tsd_va, tsd, sizeof(tsd), VULKEND_ACCESS_READ).ok) {
            nterp::nterp_decode_tsd_local_storage(tsd, &adapter.tls_base_va,
                                                  &adapter.tls_stride_bytes,
                                                  &adapter.wls_base_va);
        }
    }
    int rc = adapter.execute_dispatch(&dctx);
    if (adapter.dirty_ranges_overflowed) {
        g_vulkend_router.invalidate_guest_ranges(as_nr, nullptr, 0u);
    } else if (!adapter.dirty_ranges.empty()) {
        std::vector<vulkend_guest_range_t> vk_ranges;
        vk_ranges.reserve(adapter.dirty_ranges.size());
        for (const auto &r : adapter.dirty_ranges) {
            vk_ranges.push_back(vulkend_guest_range_t{r.va_start, r.va_end});
        }
        g_vulkend_router.invalidate_guest_ranges(as_nr, vk_ranges.data(), vk_ranges.size());
    }
    vulkend_mem_destroy(mem);

    int dbg_lvl = g_debug_log.load(std::memory_order_relaxed);
    if (dbg_lvl > 0) {
        const char *fault_op_name = "-";
        uint64_t fault_raw = 0;
        if (rc != 0 && adapter.last_fault_pc + 8u <= code.size()) {
            std::memcpy(&fault_raw, code.data() + adapter.last_fault_pc, 8u);
            nterp::NterpInsn fi{};
            if (nterp::nterp_decode(fault_raw, dctx.gpu_arch, &fi) == nterp::NTERP_FAULT_NONE) {
                fault_op_name = nterp::kNterpOpMeta[fi.opcode].name;
            }
        }
        std::fprintf(stderr,
                     "[nterp_csf_bridge] RUN_COMPUTE shader=0x%llx insns=%zu wg=(%u,%u,%u) ls=(%u,%u,%u) fau=%u fau_va=0x%llx tsd_va=0x%llx srt=0x%llx wls=0x%llx rc=%d fault=%u pc=0x%llx va=0x%llx op=%s\n",
                     static_cast<unsigned long long>(dec->shader_va),
                     code_bytes / 8u, wgx, wgy, wgz, lsx, lsy, lsz, fau_word_count,
                     static_cast<unsigned long long>(fau_va), static_cast<unsigned long long>(tsd_va),
                     static_cast<unsigned long long>(dctx.srt_va), static_cast<unsigned long long>(adapter.wls_base_va), rc,
                     static_cast<unsigned>(adapter.last_fault),
                     static_cast<unsigned long long>(adapter.last_fault_pc),
                     static_cast<unsigned long long>(adapter.last_fault_va),
                     fault_op_name);
        if (dbg_lvl >= 2) {
            std::fprintf(stderr, "  FAU(%u):", fau_word_count);
            for (uint32_t fi = 0; fi < fau_word_count && fi < 32u; ++fi) {
                std::fprintf(stderr, " u%u=0x%08x", fi, fau_words[fi]);
            }
            std::fprintf(stderr, "\n");
            const size_t max_off = (dbg_lvl >= 3) ? code.size() : 512u;
            for (size_t off = 0; off + 8u <= code.size() && off < max_off; off += 8u) {
                uint64_t raw = 0;
                std::memcpy(&raw, code.data() + off, 8u);
                nterp::NterpInsn di{};
                const char *nm = "?";
                const char *vr = "";
                if (nterp::nterp_decode(raw, dctx.gpu_arch, &di) == nterp::NTERP_FAULT_NONE) {
                    nm = nterp::kNterpOpMeta[di.opcode].name;
                    vr = nterp::kNterpOpMeta[di.opcode].variant;
                }
                std::fprintf(stderr, "  %03zx: %016llx %-12s.%-6s dst=%u srcs=[%u,%u,%u] swz=[%u,%u,%u]\n",
                             off, static_cast<unsigned long long>(raw), nm, vr,
                             di.dst, di.src[0], di.src[1], di.src[2],
                             di.swz[0], di.swz[1], di.swz[2]);
            }
        }
    }

    if (rc == 0) {
        g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
        return 0;
    }

    /* Opt-in fallback: retrying a faulting NTERP_SMALL_LARGE_COMPUTE dispatch via vulkend
     * can trigger >140s Lavapipe LLVM JIT stalls on 280 KB+ compute shaders (e.g. DDK
     * going_under 0x2662a90fb7e0302e). Keep disabled by default unless explicitly opted in. */
    static const bool s_small_large_vulkend_retry = []() {
        const char *env = std::getenv("PANTHOR_NTERP_SMALL_LARGE_VULKEND_RETRY");
        return env && (env[0] == '1' || env[0] == 'y' || env[0] == 'Y');
    }();
    if (route_small_large_nterp && s_small_large_vulkend_retry) {
        if (dbg_lvl > 0 || strict_emu) {
            std::fprintf(stderr,
                         "[nterp_csf_bridge] [NTERP_FALLBACK] shader=0x%llx fault=%u pc=0x%llx va=0x%llx -> retrying via vulkend\n",
                         static_cast<unsigned long long>(dec->shader_va),
                         static_cast<unsigned>(adapter.last_fault),
                         static_cast<unsigned long long>(adapter.last_fault_pc),
                         static_cast<unsigned long long>(adapter.last_fault_va));
        }
        int vk_rc = g_vulkend_router.try_run_compute(
            st, as_nr, dctx_hash, wgx, wgy, wgz, lsx, lsy, lsz,
            dec->spd_va, tsd_va, fau_va, fau_word_count, srt_va, srt_count);
        if (vk_rc == 0) {
            g_compute_vulkend_routed.fetch_add(1u, std::memory_order_relaxed);
            g_compute_ok.fetch_add(1u, std::memory_order_relaxed);
            return 0;
        }
    }

    g_compute_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    return -1;
}

__attribute__((constructor))
static void nterp_csf_bridge_auto_init(void) {
    const char *env = std::getenv("PANTHOR_EXEC_BACKEND");
    const char *mt = std::getenv("PANTHOR_NTERP_MAX_THREADS");
    if (mt && mt[0] != '\0') {
        g_max_threads.store(static_cast<uint64_t>(std::strtoull(mt, nullptr, 10)),
                            std::memory_order_relaxed);
    }
    if (const char *dbg = std::getenv("PANTHOR_EXEC_DEBUG")) {
        if (dbg[0] != '\0' && dbg[0] != '0') {
            g_debug_log.store(std::atoi(dbg), std::memory_order_relaxed);
        }
    }
    if (!env || !env[0]) {
        /* Milestone 6 cutover: default to valhall2spirv (PANTHOR_EXEC_BACKEND=nterp rolls back). */
        nterp_csf_bridge_install("valhall2spirv");
        return;
    }
    nterp_csf_bridge_install(env);
}

} // namespace

extern "C" {

int nterp_csf_bridge_install(const char *mode) {
    if (mode && (std::strcmp(mode, "off") == 0 ||
                 std::strcmp(mode, "0") == 0 ||
                 std::strcmp(mode, "legacy") == 0)) {
        g_exec_backend_mode.store(static_cast<int>(ExecBackendMode::Off), std::memory_order_relaxed);
        valhall_exec_set_vulkend_hook(nullptr, nullptr);
        csffw_set_default_flush_hook(nullptr, nullptr);
        return 0;
    }
    if (mode && std::strcmp(mode, "nterp") == 0) {
        g_exec_backend_mode.store(static_cast<int>(ExecBackendMode::Nterp), std::memory_order_relaxed);
    } else {
        g_exec_backend_mode.store(static_cast<int>(ExecBackendMode::Valhall2Spirv), std::memory_order_relaxed);
    }
    valhall_exec_set_vulkend_hook(csf_vulkend_hook_cb, nullptr);
    csffw_set_default_flush_hook(csf_vulkend_flush_hook_cb, nullptr);
    return 0;
}

void nterp_csf_bridge_uninstall(void) {
    g_vulkend_router.flush_pending(nullptr);
    g_exec_backend_mode.store(static_cast<int>(ExecBackendMode::Off), std::memory_order_relaxed);
    valhall_exec_set_vulkend_hook(nullptr, nullptr);
    csffw_set_default_flush_hook(nullptr, nullptr);
}

const char *nterp_csf_bridge_active_backend(void) {
    switch (static_cast<ExecBackendMode>(g_exec_backend_mode.load(std::memory_order_relaxed))) {
        case ExecBackendMode::Valhall2Spirv: return "valhall2spirv";
        case ExecBackendMode::Nterp:         return "nterp";
        default:                             return "off";
    }
}

void nterp_csf_bridge_get_stats(nterp_csf_bridge_stats_t *out) {
    if (!out) return;
    out->compute_dispatches = g_compute_dispatches.load(std::memory_order_relaxed);
    out->compute_executed_ok = g_compute_ok.load(std::memory_order_relaxed);
    out->compute_fallbacks = g_compute_fallbacks.load(std::memory_order_relaxed);
    out->graphics_skipped = g_graphics_skipped.load(std::memory_order_relaxed);
    out->compute_budget_skipped = g_compute_budget_skipped.load(std::memory_order_relaxed);
    out->compute_vulkend_routed = g_compute_vulkend_routed.load(std::memory_order_relaxed);
    out->graphics_vulkend_routed = g_graphics_vulkend_routed.load(std::memory_order_relaxed);
    out->graphics_fallbacks = g_graphics_fallbacks.load(std::memory_order_relaxed);
    out->graphics_lockstep_checks = g_graphics_lockstep_checks.load(std::memory_order_relaxed);
    out->graphics_lockstep_diffs = g_graphics_lockstep_diffs.load(std::memory_order_relaxed);
}

void nterp_csf_bridge_invalidate_tlb(void) {
    g_csf_mmu_tlb_gen.fetch_add(1u, std::memory_order_release);
}

void nterp_csf_bridge_flush_pending(void) {
    g_vulkend_router.flush_pending(nullptr);
}

void nterp_csf_bridge_flush_va_range(uint64_t guest_va, size_t size_bytes) {
    g_vulkend_router.flush_va_range(guest_va, size_bytes, 0u);
}

void nterp_csf_bridge_flush_va_range_up_to_tl(uint64_t guest_va, size_t size_bytes,
                                              uint64_t max_tl_cap) {
    g_vulkend_router.flush_va_range(guest_va, size_bytes, max_tl_cap);
}

__attribute__((visibility("default")))
void nterp_csf_bridge_notify_va_map(uint32_t as_nr, uint64_t guest_va, void *host_ptr,
                                    size_t size_bytes, uint32_t perm_flags) {
    g_vulkend_router.notify_va_map(as_nr, guest_va, host_ptr, size_bytes, perm_flags);
}

__attribute__((visibility("default")))
void nterp_csf_bridge_notify_va_unmap(uint32_t as_nr, uint64_t guest_va, size_t size_bytes) {
    g_vulkend_router.notify_va_unmap(as_nr, guest_va, size_bytes);
}

extern "C" __attribute__((visibility("default")))
int nterp_csf_bridge_flat_bo_alloc(size_t size_bytes, uint64_t *out_bo_id, void **out_host_ptr,
                                   int *out_memfd, size_t *out_memfd_offset, uint64_t *out_vk_bda) {
    return g_vulkend_router.flat_bo_alloc(size_bytes, out_bo_id, out_host_ptr,
                                          out_memfd, out_memfd_offset, out_vk_bda);
}

extern "C" __attribute__((visibility("default")))
int nterp_csf_bridge_flat_bo_retire(uint64_t bo_id) {
    return g_vulkend_router.flat_bo_retire(bo_id);
}

__attribute__((visibility("default")))
int nterp_csf_bridge_export_wsi_dmabuf(uint64_t guest_va, int *out_dmabuf_fd,
                                       int *out_sync_fd, uint64_t *out_modifier,
                                       uint32_t *out_stride) {
    return g_vulkend_router.export_wsi_dmabuf(guest_va, out_dmabuf_fd, out_sync_fd,
                                              out_modifier, out_stride);
}

__attribute__((visibility("default")))
uint64_t nterp_csf_bridge_host_present_create(uint32_t kind, uint32_t width, uint32_t height,
                                              uint32_t vk_format, uint32_t present_mode,
                                              uint32_t min_image_count,
                                              void *native_display, uint64_t native_window,
                                              uint32_t *out_image_count) {
    return g_vulkend_router.host_present_create(kind, width, height, vk_format, present_mode,
                                                min_image_count, native_display, native_window,
                                                out_image_count);
}

__attribute__((visibility("default")))
int nterp_csf_bridge_host_present_register_image(uint64_t swapchain_handle, uint32_t img_idx,
                                                 uint64_t guest_va, uint32_t width,
                                                 uint32_t height, uint32_t vk_format) {
    return g_vulkend_router.host_present_register_image(swapchain_handle, img_idx, guest_va,
                                                        width, height, vk_format);
}

__attribute__((visibility("default")))
int nterp_csf_bridge_host_present_acquire(uint64_t swapchain_handle, uint64_t timeout_ns,
                                          uint32_t *out_host_idx) {
    return g_vulkend_router.host_present_acquire(swapchain_handle, timeout_ns, out_host_idx);
}

extern "C" int panthor_emu_drain_csf_cpu(uint64_t timeout_ns) __attribute__((weak));

static bool host_present_drain_csf_enabled(void) {
    static const bool enabled = []() {
        const char *e = std::getenv("VULKEND_HOST_PRESENT_DRAIN_CSF");
        return !e || e[0] == '\0' || std::strcmp(e, "0") != 0;
    }();
    return enabled;
}

__attribute__((visibility("default")))
int nterp_csf_bridge_host_present_submit(uint64_t swapchain_handle, uint32_t guest_img_idx) {
    /* Drain CPU-side CSF execution for preceding render submits (without waiting on
     * the host GPU timeline) so Frame N's graphics pass binds the acquired swapchain
     * image before host_present_submit() consumes the slot. Living inside
     * libpanthor_emu.so guarantees the drain runs even if the WSI layer .so is not rebuilt. */
    if (panthor_emu_drain_csf_cpu && host_present_drain_csf_enabled()) {
        g_vulkend_router.host_present_arm(swapchain_handle, guest_img_idx);
        (void)panthor_emu_drain_csf_cpu(2000000000ULL);
    }
    return g_vulkend_router.host_present_submit(swapchain_handle, guest_img_idx);
}

__attribute__((visibility("default")))
void nterp_csf_bridge_host_present_destroy(uint64_t swapchain_handle) {
    g_vulkend_router.host_present_destroy(swapchain_handle);
}

__attribute__((visibility("default")))
void nterp_csf_bridge_report_mmu_stats(uint64_t tlb_hits, uint64_t tlb_misses, uint64_t lpae_walks) {
    g_vulkend_router.report_mmu_stats(tlb_hits, tlb_misses, lpae_walks);
}

__attribute__((visibility("default")))
uint64_t nterp_csf_bridge_get_timeline_value(void) {
    return g_vulkend_router.get_timeline_value();
}

__attribute__((visibility("default")))
uint64_t nterp_csf_bridge_get_submitted_timeline_value(void) {
    return g_vulkend_router.get_submitted_timeline_value();
}

__attribute__((visibility("default")))
int nterp_csf_bridge_wait_timeline_value(uint64_t val, uint64_t timeout_ns) {
    return g_vulkend_router.wait_timeline_value(val, timeout_ns);
}

__attribute__((visibility("default")))
int nterp_csf_bridge_submit_async_timeline_fence(uint64_t *out_val) {
    return g_vulkend_router.submit_async_timeline_fence(out_val);
}

uint64_t nterp_csf_bridge_reserve_pending_timeline(void) {
    return g_vulkend_router.reserve_pending_timeline();
}

__attribute__((visibility("default")))
uint64_t nterp_csf_bridge_trace_now_us(void) {
    return g_vulkend_router.trace_now_us();
}

__attribute__((visibility("default")))
void nterp_csf_bridge_trace_slice(const char *name, const char *cat, uint32_t tid,
                                  uint64_t ts_us, uint64_t dur_us,
                                  const char *k0, uint64_t v0,
                                  const char *k1, uint64_t v1) {
    g_vulkend_router.trace_slice(name, cat, tid, ts_us, dur_us, k0, v0, k1, v1);
}

void nterp_csf_bridge_set_allow_nterp_fallback(int allow) {
    g_allow_nterp_fallback.store(allow < 0 ? -1 : (allow ? 1 : 0), std::memory_order_relaxed);
}

int nterp_csf_bridge_should_route_small_large_compute(uint64_t total_threads,
                                                      size_t code_bytes) {
    if (total_threads == 0u || code_bytes == 0u) return 0;
    const char *backend = std::getenv("PANTHOR_EXEC_BACKEND");
    if (backend && std::strcmp(backend, "valhall2spirv_strict") == 0) {
        return 0;
    }
    uint64_t max_small_threads = 4ULL;
    if (const char *env = std::getenv("PANTHOR_NTERP_SMALL_COMPUTE_MAX_THREADS"); env && env[0] != '\0') {
        max_small_threads = std::strtoull(env, nullptr, 10);
    }
    if (max_small_threads == 0ULL) return 0;
    size_t min_large_bytes = 1024u;
    if (const char *env = std::getenv("PANTHOR_NTERP_SMALL_COMPUTE_MIN_BYTES"); env && env[0] != '\0') {
        min_large_bytes = static_cast<size_t>(std::strtoull(env, nullptr, 10));
    }
    return (total_threads <= max_small_threads && code_bytes >= min_large_bytes) ? 1 : 0;
}

int nterp_csf_bridge_get_allow_nterp_fallback(void) {
    return is_allow_nterp_fallback_enabled() ? 1 : 0;
}

void nterp_csf_bridge_reset_stats(void) {
    g_lockstep_env_cache.store(-1, std::memory_order_relaxed);
    g_compute_dispatches.store(0u, std::memory_order_relaxed);
    g_compute_ok.store(0u, std::memory_order_relaxed);
    g_compute_fallbacks.store(0u, std::memory_order_relaxed);
    g_graphics_skipped.store(0u, std::memory_order_relaxed);
    g_compute_budget_skipped.store(0u, std::memory_order_relaxed);
    g_compute_vulkend_routed.store(0u, std::memory_order_relaxed);
    g_graphics_vulkend_routed.store(0u, std::memory_order_relaxed);
    g_graphics_fallbacks.store(0u, std::memory_order_relaxed);
    g_graphics_lockstep_checks.store(0u, std::memory_order_relaxed);
    g_graphics_lockstep_diffs.store(0u, std::memory_order_relaxed);
}

} // extern "C"

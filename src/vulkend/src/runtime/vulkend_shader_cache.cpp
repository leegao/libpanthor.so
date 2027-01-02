#include <cstdio>
#include <cstdlib>
#include "vulkend_runtime_internal.h"

#include <algorithm>
#include <cstring>

#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <cerrno>
#include <fcntl.h>
#include <sys/wait.h>

namespace {

constexpr uint32_t kSpvDiskMagic = 0x53505643u; /* "SPVC" */
constexpr uint32_t kSpvDiskAbiVersion = 8u;

struct DiskSpvHeader {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t stage;
    uint32_t word_count;
    uint64_t req_key_hash;
    uint64_t code_hash;
    uint64_t sec_hash;
    uint32_t used_fau_words;
    uint32_t used_ssbo_mask;
    uint32_t used_texture_mask;
    uint32_t used_sampler_mask;
    uint32_t used_storage_img_mask;
    uint32_t flags; /* bit0:bda bit1:wls bit2:discard bit3:frag_depth */
    uint8_t direct_desc_tier;
    uint8_t direct_pka_slot_count;
    uint8_t direct_pka_off_count;
    uint8_t direct_pka_reserved;
    uint16_t direct_pka_fau_words[16];
    uint16_t direct_pka_off_fau_words[32];
    uint64_t compiler_build_hash;
    uint64_t spv_fnv1a;
};

static inline uint64_t fnv1a_update(uint64_t h, const void *data, size_t len) {
    const auto *b = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

enum class SpirvOptMode : uint8_t {
    Off = 0u,
    Full = 1u,
    Lite = 2u,
};

/* v220 P6.3: Parse VULKEND_SPIRV_OPT mode:
 *   0 / unset       -> Off
 *   lite / 2        -> Lite (DCE + dead-fn + CCP + simplify + dead-const; ~2.9x faster than -O)
 *   1 / y / t / full -> Full (-O) */
static SpirvOptMode spirv_opt_mode() {
    const char *e = std::getenv("VULKEND_SPIRV_OPT");
    if (!e || e[0] == '\0') return SpirvOptMode::Off;
    if (e[0] == '2' || e[0] == 'l' || e[0] == 'L') return SpirvOptMode::Lite;
    if (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T' || e[0] == 'f' || e[0] == 'F') {
        return SpirvOptMode::Full;
    }
    return SpirvOptMode::Off;
}

static uint64_t hash_shader_request(const vulkend_shader_request_t *req, uint64_t sec_hash, const char *provider_name, uint64_t compiler_build_hash) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const auto &v) { h = fnv1a_update(h, &v, sizeof(v)); };
    mix(kSpvDiskAbiVersion);
    mix(req->abi_version);
    /* v157 P7.2a: bump codegen epoch so stale DontInline fn_bda_translate disk cache entries refresh. */
    const uint32_t spv_codegen_epoch = 181u;
    mix(spv_codegen_epoch);
    mix(compiler_build_hash);
    mix(req->gpu_arch);
    uint32_t stg = static_cast<uint32_t>(req->stage);
    mix(stg);
    mix(req->code_hash);
    mix(sec_hash);
    mix(req->spd_preload_mask);
    mix(req->workgroup_size[0]);
    mix(req->workgroup_size[1]);
    mix(req->workgroup_size[2]);
    mix(req->fau_word_count);
    mix(req->wls_size_bytes);
    mix(req->tls_size_bytes);
    mix(req->rt_count);
    if (req->rt_vk_formats && req->rt_count > 0 && req->rt_count <= 8u) {
        h = fnv1a_update(h, req->rt_vk_formats, req->rt_count * sizeof(uint32_t));
    }
    mix(req->max_srt_tables);
    uint32_t bools = (req->enable_bda_xlate_hook ? 1u : 0u) |
                     (req->early_fragment_tests ? 2u : 0u) |
                     (req->idvs_screen_space_pos ? 4u : 0u) |
                     (req->idvs_depth_clamp_enable ? 8u : 0u) |
                     (req->frag_use_bda_tex ? 16u : 0u) |
                     (req->vs_use_bda_attr ? 32u : 0u) |
                     (req->enable_gpu_desc_walk ? 64u : 0u) |
                     (req->enable_bda_tlb ? 128u : 0u) |
                     (req->enable_bda_tlb_subgroup ? 65536u : 0u) |
                     (req->enable_direct_desc_fastpath ? 131072u : 0u) |
                     (req->direct_pka_aligned4 ? 262144u : 0u) |
                     (req->compute_vertex_stage ? 524288u : 0u) |
                     (req->spd_suppress_nan ? 1048576u : 0u) |
                     (req->spd_suppress_inf ? 2097152u : 0u) |
                     (req->emit_float_controls ? 4194304u : 0u) |
                     (static_cast<uint32_t>(req->spd_ftz_mode & 3u) << 23) |
                     (req->mmu_mode_relaxed ? (1u << 25) : 0u) |
                     (static_cast<uint32_t>(req->frag_rt_uint_mask) << 8);
    mix(bools);
    mix(req->idvs_vary_fau_offset_words);
    mix(req->idvs_meta_fau_offset_words);
    mix(req->fs_frame_arg_fau_offset_words);
    mix(req->idvs_frag_var_f16_mask);
    mix(req->idvs_frag_var_mixed_flat_mask);
    mix(req->tex_msaa_mask);
    mix(req->tex_uint_mask);
    if (req->tex_msaa_mask != 0u) {
        h = fnv1a_update(h, req->tex_msaa_log2, sizeof(req->tex_msaa_log2));
    }
    for (uint32_t i = 0u; i < 8u; i += 2u) {
        uint32_t s0 = req->frag_rt_swizzle[i] ? (req->frag_rt_swizzle[i] & 0xFFFu) : 0x688u;
        uint32_t s1 = req->frag_rt_swizzle[i + 1u] ? (req->frag_rt_swizzle[i + 1u] & 0xFFFu) : 0x688u;
        mix(s0 | (s1 << 16));
    }
    mix(req->descriptor_layout.fau_set);
    mix(req->descriptor_layout.fau_binding);
    mix(req->descriptor_layout.srt_ssbo_set);
    mix(req->descriptor_layout.srt_ssbo_base_binding);
    mix(req->descriptor_layout.srt_ssbo_count);
    mix(req->descriptor_layout.tex_set);
    mix(req->descriptor_layout.storage_img_set);
    if (provider_name && provider_name[0]) {
        h = fnv1a_update(h, provider_name, std::strlen(provider_name));
    }
    const uint8_t opt_flag = static_cast<uint8_t>(spirv_opt_mode());
    mix(opt_flag);
    const char *sfp_e = std::getenv("VALHALL2SPIRV_STRICT_FP");
    const uint8_t sfp_flag = (sfp_e && sfp_e[0] == '1') ? 1u : 0u;
    mix(sfp_flag);
    return h;
}

static bool spv_disk_cache_enabled() {
    /* TODO: Re-enable by default once shader lifting stabilizes (see README.md). */
    const char *e = std::getenv("VULKEND_SPV_DISK_CACHE");
    if (e && e[0] != '\0') {
        return (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
    }
    return false;
}

/* Phase 9D + v220 P6.3: Optional spirv-opt pass on lifted SPIR-V (cached on disk in spv_cache_v1).
 * Enabled via VULKEND_SPIRV_OPT=lite|2 (fast DCE+CCP) or =1|full (-O); falls back cleanly if absent. */
static bool spirv_opt_enabled() {
    return spirv_opt_mode() != SpirvOptMode::Off;
}

static std::string spv_disk_cache_dir();

static bool run_spirv_opt_o(const uint32_t *in_words, size_t in_count,
                            std::vector<uint32_t> *out_words) {
    if (!in_words || in_count < 5u || !out_words) return false;
    static std::atomic<uint64_t> seq{0u};
    const uint64_t id = seq.fetch_add(1u, std::memory_order_relaxed);
    std::string tmp_dir = spv_disk_cache_dir();
    if (tmp_dir.empty()) {
        const char *home = std::getenv("HOME");
        if (home && home[0] != '\0') {
            tmp_dir.assign(home);
            tmp_dir.append("/.cache/libpanthor/spv_opt_tmp");
        } else {
            tmp_dir.assign(".");
        }
    }
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);
    const std::string base = tmp_dir + "/opt_" +
                             std::to_string(static_cast<unsigned long>(::getpid())) + "_" +
                             std::to_string(static_cast<unsigned long long>(id));
    const std::string in_path = base + ".in.spv";
    const std::string out_path = base + ".out.spv";
    {
        std::ofstream ofs(in_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;
        ofs.write(reinterpret_cast<const char *>(in_words),
                  static_cast<std::streamsize>(in_count * sizeof(uint32_t)));
        ofs.close();
        if (!ofs.good()) {
            std::remove(in_path.c_str());
            return false;
        }
    }
    const char *bin = std::getenv("VULKEND_SPIRV_OPT_BIN");
    if (!bin || bin[0] == '\0') bin = "spirv-opt";
    pid_t pid = ::fork();
    if (pid < 0) {
        std::remove(in_path.c_str());
        return false;
    }
    if (pid == 0) {
        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            (void)::dup2(devnull, STDOUT_FILENO);
            (void)::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        const SpirvOptMode mode = spirv_opt_mode();
        const char *argv_full[] = {
            bin, "-O", "--target-env=vulkan1.3",
            in_path.c_str(), "-o", out_path.c_str(), nullptr
        };
        const char *argv_lite[] = {
            bin,
            "--eliminate-dead-functions",
            "--eliminate-dead-code-aggressive",
            "--ccp",
            "--simplify-instructions",
            "--eliminate-dead-const",
            "--target-env=vulkan1.3",
            in_path.c_str(), "-o", out_path.c_str(), nullptr
        };
        const char **argv = (mode == SpirvOptMode::Lite) ? argv_lite : argv_full;
        ::execvp(bin, const_cast<char *const *>(argv));
        if (!std::getenv("VULKEND_SPIRV_OPT_BIN")) {
            const char *fallbacks[] = {"/usr/bin/spirv-opt", "/usr/local/bin/spirv-opt", nullptr};
            for (int fi = 0; fallbacks[fi]; ++fi) {
                argv[0] = fallbacks[fi];
                ::execv(fallbacks[fi], const_cast<char *const *>(argv));
            }
        }
        ::_exit(127);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            status = -1;
            break;
        }
    }
    std::remove(in_path.c_str());
    bool ok = false;
    if (status >= 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        std::ifstream ifs(out_path, std::ios::binary | std::ios::ate);
        if (ifs.is_open()) {
            const auto sz = ifs.tellg();
            if (sz >= 20 && (static_cast<size_t>(sz) % 4u) == 0u) {
                ifs.seekg(0, std::ios::beg);
                std::vector<uint32_t> tmp(static_cast<size_t>(sz) / 4u);
                ifs.read(reinterpret_cast<char *>(tmp.data()), sz);
                if (ifs.good() && tmp[0] == 0x07230203u) {
                    *out_words = std::move(tmp);
                    ok = true;
                }
            }
        }
    }
    std::remove(out_path.c_str());
    if (!ok) {
        static std::atomic<bool> s_warned{false};
        if (!s_warned.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[vulkend:spv_opt] WARNING: spirv-opt failed (bin='%s' wait_status=%d); "
                                 "skipping disk cache write under opt key.\n",
                         bin ? bin : "?", status);
        }
    }
    return ok;
}

static std::string spv_disk_cache_dir() {
    if (const char *custom = std::getenv("VULKEND_SPV_CACHE_DIR"); custom && custom[0]) {
        return std::string(custom);
    }
    if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0]) {
        return std::string(xdg) + "/libpanthor/spv_cache_v1";
    }
    if (const char *home = std::getenv("HOME"); home && home[0]) {
        return std::string(home) + "/.cache/libpanthor/spv_cache_v1";
    }
    return {};
}

static std::string spv_disk_cache_path(const std::string &dir, uint32_t stage, uint64_t req_key_hash) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "/s%u_%016llx.spvc",
                  stage, static_cast<unsigned long long>(req_key_hash));
    return dir + buf;
}

static bool try_load_spv_from_disk(const vulkend_shader_request_t *req, uint64_t sec_hash,
                                   uint64_t req_key_hash, uint64_t compiler_build_hash,
                                   std::vector<uint32_t> *out_words,
                                   vulkend_spirv_output_t *out_meta) {
    if (!spv_disk_cache_enabled() || !req || req->code_hash == 0u || !out_words || !out_meta) {
        return false;
    }
    const std::string dir = spv_disk_cache_dir();
    if (dir.empty()) return false;
    const std::string path = spv_disk_cache_path(dir, static_cast<uint32_t>(req->stage), req_key_hash);
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;

    DiskSpvHeader hdr{};
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    static constexpr uint32_t kSpvDiskFlagOptimized = 16u;
    if (!ifs.good() || hdr.magic != kSpvDiskMagic || hdr.abi_version != kSpvDiskAbiVersion ||
        hdr.stage != static_cast<uint32_t>(req->stage) || hdr.req_key_hash != req_key_hash ||
        hdr.code_hash != req->code_hash || hdr.sec_hash != sec_hash ||
        hdr.compiler_build_hash != compiler_build_hash ||
        hdr.word_count == 0u || hdr.word_count > (16u * 1024u * 1024u)) {
        return false;
    }
    if (spirv_opt_enabled() && (hdr.flags & kSpvDiskFlagOptimized) == 0u) {
        return false;
    }
    out_words->resize(hdr.word_count);
    ifs.read(reinterpret_cast<char *>(out_words->data()),
             static_cast<std::streamsize>(hdr.word_count) * sizeof(uint32_t));
    if (!ifs.good()) {
        out_words->clear();
        return false;
    }
    const uint64_t csum = fnv1a_update(14695981039346656037ULL, out_words->data(),
                                       out_words->size() * sizeof(uint32_t));
    if (csum != hdr.spv_fnv1a) {
        out_words->clear();
        return false;
    }
    std::memset(out_meta, 0, sizeof(*out_meta));
    out_meta->words = out_words->data();
    out_meta->word_count = out_words->size();
    out_meta->status = VULKEND_TRANSLATE_OK;
    out_meta->used_fau_words = hdr.used_fau_words;
    out_meta->used_ssbo_mask = hdr.used_ssbo_mask;
    out_meta->used_texture_mask = hdr.used_texture_mask;
    out_meta->used_sampler_mask = hdr.used_sampler_mask;
    out_meta->used_storage_img_mask = hdr.used_storage_img_mask;
    out_meta->uses_bda = (hdr.flags & 1u) != 0u;
    out_meta->uses_wls = (hdr.flags & 2u) != 0u;
    out_meta->uses_discard = (hdr.flags & 4u) != 0u;
    out_meta->writes_frag_depth = (hdr.flags & 8u) != 0u;
    out_meta->uses_bda_store = (hdr.flags & 32u) != 0u;
    out_meta->uses_tls = (hdr.flags & 64u) != 0u;
    out_meta->skips_color_outputs = (hdr.flags & 128u) != 0u;
    out_meta->frag_written_rt_mask = (hdr.flags & (1u << 16)) != 0u
                                         ? static_cast<uint8_t>((hdr.flags >> 8) & 0xFFu)
                                         : (out_meta->skips_color_outputs ? 0x00u : 0xFFu);
    out_meta->direct_desc_tier = hdr.direct_desc_tier;
    out_meta->direct_pka_slot_count = hdr.direct_pka_slot_count;
    std::memcpy(out_meta->direct_pka_fau_words, hdr.direct_pka_fau_words, sizeof(hdr.direct_pka_fau_words));
    out_meta->direct_pka_off_count = hdr.direct_pka_off_count;
    std::memcpy(out_meta->direct_pka_off_fau_words, hdr.direct_pka_off_fau_words, sizeof(hdr.direct_pka_off_fau_words));
    return true;
}

static void save_spv_to_disk(const vulkend_shader_request_t *req, uint64_t sec_hash,
                             uint64_t req_key_hash, uint64_t compiler_build_hash,
                             const vulkend_spirv_output_t &spv,
                             bool was_optimized = false) {
    if (!spv_disk_cache_enabled() || !req || req->code_hash == 0u || !spv.words || spv.word_count == 0u) {
        return;
    }
    const std::string dir = spv_disk_cache_dir();
    if (dir.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return;

    const std::string path = spv_disk_cache_path(dir, static_cast<uint32_t>(req->stage), req_key_hash);
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid()));

    DiskSpvHeader hdr{};
    hdr.magic = kSpvDiskMagic;
    hdr.abi_version = kSpvDiskAbiVersion;
    hdr.stage = static_cast<uint32_t>(req->stage);
    hdr.word_count = static_cast<uint32_t>(spv.word_count);
    hdr.req_key_hash = req_key_hash;
    hdr.code_hash = req->code_hash;
    hdr.sec_hash = sec_hash;
    hdr.used_fau_words = spv.used_fau_words;
    hdr.used_ssbo_mask = spv.used_ssbo_mask;
    hdr.used_texture_mask = spv.used_texture_mask;
    hdr.used_sampler_mask = spv.used_sampler_mask;
    hdr.used_storage_img_mask = spv.used_storage_img_mask;
    static constexpr uint32_t kSpvDiskFlagOptimized = 16u;
    static constexpr uint32_t kSpvDiskFlagBdaStore = 32u;
    static constexpr uint32_t kSpvDiskFlagTls = 64u;
    static constexpr uint32_t kSpvDiskFlagSkipsColorOutputs = 128u;
    static constexpr uint32_t kSpvDiskFlagHasWrittenRtMask = 1u << 16;
    const uint8_t written_rt_mask = spv.skips_color_outputs
                                        ? 0x00u
                                        : (spv.frag_written_rt_mask ? spv.frag_written_rt_mask : 0xFFu);
    hdr.flags = (spv.uses_bda ? 1u : 0u) |
                (spv.uses_wls ? 2u : 0u) |
                (spv.uses_discard ? 4u : 0u) |
                (spv.writes_frag_depth ? 8u : 0u) |
                (was_optimized ? kSpvDiskFlagOptimized : 0u) |
                (spv.uses_bda_store ? kSpvDiskFlagBdaStore : 0u) |
                (spv.uses_tls ? kSpvDiskFlagTls : 0u) |
                (spv.skips_color_outputs ? kSpvDiskFlagSkipsColorOutputs : 0u) |
                kSpvDiskFlagHasWrittenRtMask |
                (static_cast<uint32_t>(written_rt_mask) << 8u);
    hdr.direct_desc_tier = spv.direct_desc_tier;
    hdr.direct_pka_slot_count = spv.direct_pka_slot_count;
    hdr.direct_pka_off_count = spv.direct_pka_off_count;
    hdr.direct_pka_reserved = 0u;
    std::memcpy(hdr.direct_pka_fau_words, spv.direct_pka_fau_words, sizeof(hdr.direct_pka_fau_words));
    std::memcpy(hdr.direct_pka_off_fau_words, spv.direct_pka_off_fau_words, sizeof(hdr.direct_pka_off_fau_words));
    hdr.compiler_build_hash = compiler_build_hash;
    hdr.spv_fnv1a = fnv1a_update(14695981039346656037ULL, spv.words,
                                 spv.word_count * sizeof(uint32_t));

    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return;
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char *>(spv.words),
              static_cast<std::streamsize>(spv.word_count) * sizeof(uint32_t));
    ofs.close();
    if (!ofs.good()) {
        std::filesystem::remove(tmp, ec);
        return;
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
    }
}

} // namespace

namespace vulkend::rt {

void ShaderCache::init(const VkDispatch *vk, VkDevice dev, VkPipelineCache pipe_cache,
                       VkPipelineLayout compute_layout, VkPipelineLayout graphics_layout,
                       size_t max_entries) {
    std::lock_guard<std::mutex> lock(mu_);
    vk_ = vk;
    dev_ = dev;
    pipe_cache_ = pipe_cache;
    compute_layout_ = compute_layout;
    graphics_layout_ = graphics_layout;
    max_entries_ = max_entries ? max_entries : 4096u;
}

void ShaderCache::start_prelift_workers_locked() {
    if (prelift_started_ || prelift_stop_) return;
    const char *e = std::getenv("VULKEND_ASYNC_PRELIFT");
    if (e && e[0] == '0') return;
    prelift_started_ = true;
    constexpr size_t kNumWorkers = 2u;
    prelift_threads_.reserve(kNumWorkers);
    for (size_t i = 0; i < kNumWorkers; ++i) {
        prelift_threads_.emplace_back(&ShaderCache::prelift_worker_loop, this);
    }
}

ShaderCache::~ShaderCache() {
    stop_prelift_workers();
}

void ShaderCache::stop_prelift_workers(bool during_exit) {
    try {
        {
            std::lock_guard<std::mutex> plk(prelift_mu_);
            prelift_stop_ = true;
            prelift_q_.clear();
        }
        prelift_cv_.notify_all();
        for (auto &t : prelift_threads_) {
            if (t.joinable()) {
                try {
                    if (during_exit || std::this_thread::get_id() == t.get_id()) {
                        t.detach();
                    } else {
                        t.join();
                    }
                } catch (...) {
                    if (t.joinable()) {
                        try { t.detach(); } catch (...) {}
                    }
                }
            }
        }
        prelift_threads_.clear();
        {
            std::lock_guard<std::mutex> plk(prelift_mu_);
            prelifted_spirv_.clear();
            prelift_started_ = false;
            prelift_stop_ = false;
        }
    } catch (...) {
        for (auto &t : prelift_threads_) {
            if (t.joinable()) {
                try { t.detach(); } catch (...) {}
            }
        }
        prelift_threads_.clear();
    }
}

void ShaderCache::prelift_worker_loop() {
  try {
    for (;;) {
        PreliftJob job{};
        {
            std::unique_lock<std::mutex> plk(prelift_mu_);
            prelift_cv_.wait(plk, [this]() { return prelift_stop_ || !prelift_q_.empty(); });
            if (prelift_stop_ && prelift_q_.empty()) return;
            job = std::move(prelift_q_.front());
            prelift_q_.pop_front();
        }
        job.req.code = job.code_copy.empty() ? nullptr : job.code_copy.data();
        job.req.code_bytes = job.code_copy.size();
        job.req.secondary_code = job.sec_copy.empty() ? nullptr : job.sec_copy.data();
        job.req.secondary_bytes = job.sec_copy.size();

        std::vector<uint32_t> disk_words;
        vulkend_spirv_output_t disk_meta{};
        if (try_load_spv_from_disk(&job.req, job.sec_hash, job.disk_req_hash, job.compiler_build_hash,
                                   &disk_words, &disk_meta)) {
            spv_disk_hits_.fetch_add(1u, std::memory_order_relaxed);
            std::lock_guard<std::mutex> plk(prelift_mu_);
            if (prelifted_spirv_.size() < 512u) {
                PreliftedSpirv entry{};
                entry.words = std::move(disk_words);
                entry.meta = disk_meta;
                entry.meta.words = nullptr;
                prelifted_spirv_[job.disk_req_hash] = std::move(entry);
            }
            continue;
        }

        std::vector<RegisteredProvider> prov_snap;
        {
            std::lock_guard<std::mutex> lk(mu_);
            prov_snap = providers_;
        }
        for (const auto &prov : prov_snap) {
            if (!prov.ops.translate_to_spirv) continue;
            vulkend_spirv_output_t tmp{};
            int rc = prov.ops.translate_to_spirv(prov.ctx, &job.req, &tmp);
            if (rc == 0 && tmp.status == VULKEND_TRANSLATE_OK && tmp.words && tmp.word_count > 0) {
                PreliftedSpirv entry{};
                std::vector<uint32_t> opt_words;
                if (spirv_opt_enabled() && run_spirv_opt_o(tmp.words, tmp.word_count, &opt_words)) {
                    spirv_opt_passes_.fetch_add(1u, std::memory_order_relaxed);
                    spirv_opt_words_before_.fetch_add(tmp.word_count, std::memory_order_relaxed);
                    spirv_opt_words_after_.fetch_add(opt_words.size(), std::memory_order_relaxed);
                    vulkend_spirv_output_t opt_out = tmp;
                    opt_out.words = opt_words.data();
                    opt_out.word_count = opt_words.size();
                    save_spv_to_disk(&job.req, job.sec_hash, job.disk_req_hash, job.compiler_build_hash, opt_out, /*was_optimized=*/true);
                    entry.words = std::move(opt_words);
                } else {
                    if (!spirv_opt_enabled()) {
                        save_spv_to_disk(&job.req, job.sec_hash, job.disk_req_hash, job.compiler_build_hash, tmp, /*was_optimized=*/false);
                    }
                    entry.words.assign(tmp.words, tmp.words + tmp.word_count);
                }
                entry.meta = tmp;
                entry.meta.words = nullptr;
                if (prov.ops.free_spirv) prov.ops.free_spirv(prov.ctx, &tmp);
                std::lock_guard<std::mutex> plk(prelift_mu_);
                if (prelifted_spirv_.size() >= 512u) prelifted_spirv_.clear();
                prelifted_spirv_[job.disk_req_hash] = std::move(entry);
                break;
            }
            if (prov.ops.free_spirv) prov.ops.free_spirv(prov.ctx, &tmp);
        }
    }
  } catch (...) {
    /* Swallow exceptions during process teardown so std::terminate() is never invoked. */
  }
}

bool ShaderCache::prelift_async(const vulkend_shader_request_t *req) {
    if (!req || !req->code || req->code_bytes == 0u || req->code_hash == 0u) return false;
    std::string prov_name;
    uint64_t comp_build_hash = 0u;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (providers_.empty()) return false;
        if (providers_[0].ops.name) prov_name = providers_[0].ops.name;
        comp_build_hash = providers_[0].ops.compiler_build_hash;
    }
    const bool has_sec = (req->secondary_code != nullptr && req->secondary_bytes > 0u);
    const uint64_t sec_hash = has_sec ? vulkend_hash_code(req->secondary_code, req->secondary_bytes) : 0u;
    const uint64_t disk_req_hash = hash_shader_request(req, sec_hash, prov_name.c_str(), comp_build_hash);

    std::lock_guard<std::mutex> plk(prelift_mu_);
    if (prelift_stop_) return false;
    if (prelifted_spirv_.count(disk_req_hash)) return true;
    if (prelift_q_.size() >= 128u) return false;
    start_prelift_workers_locked();
    if (!prelift_started_) return false;

    PreliftJob job{};
    job.req = *req;
    job.code_copy.assign(req->code, req->code + req->code_bytes);
    if (has_sec) {
        job.sec_copy.assign(req->secondary_code, req->secondary_code + req->secondary_bytes);
    }
    job.req.code = nullptr;
    job.req.secondary_code = nullptr;
    job.sec_hash = sec_hash;
    job.disk_req_hash = disk_req_hash;
    job.compiler_build_hash = comp_build_hash;
    prelift_q_.push_back(std::move(job));
    prelift_cv_.notify_one();
    return true;
}

void ShaderCache::destroy() {
    stop_prelift_workers();
    std::lock_guard<std::mutex> lock(mu_);
    if (vk_ && dev_ != VK_NULL_HANDLE) {
        for (auto &kv : psos_) {
            if (kv.second.first.pipeline != VK_NULL_HANDLE) {
                vk_->destroy_pipeline(dev_, kv.second.first.pipeline, nullptr);
            }
            if (kv.second.first.module != VK_NULL_HANDLE) {
                vk_->destroy_shader_module(dev_, kv.second.first.module, nullptr);
            }
        }
        for (auto &kv : gfx_psos_) {
            if (kv.second.first.pipeline != VK_NULL_HANDLE) {
                vk_->destroy_pipeline(dev_, kv.second.first.pipeline, nullptr);
            }
            if (kv.second.first.vs_module != VK_NULL_HANDLE) {
                vk_->destroy_shader_module(dev_, kv.second.first.vs_module, nullptr);
            }
            if (kv.second.first.fs_module != VK_NULL_HANDLE) {
                vk_->destroy_shader_module(dev_, kv.second.first.fs_module, nullptr);
            }
        }
        auto destroy_lib_map = [&](std::unordered_map<uint64_t, VkPipeline> &m) {
            for (auto &kv : m) {
                if (kv.second != VK_NULL_HANDLE) {
                    vk_->destroy_pipeline(dev_, kv.second, nullptr);
                }
            }
            m.clear();
        };
        destroy_lib_map(gpl_vi_libs_);
        destroy_lib_map(gpl_prerast_libs_);
        destroy_lib_map(gpl_fs_libs_);
        destroy_lib_map(gpl_foi_libs_);
        if (vk_->destroy_shader_ext) {
            for (auto &kv : shader_objs_) {
                if (kv.second.shader != VK_NULL_HANDLE) {
                    vk_->destroy_shader_ext(dev_, kv.second.shader, nullptr);
                }
            }
        }
        shader_objs_.clear();
    }
    psos_.clear();
    lru_.clear();
    gfx_psos_.clear();
    gfx_lru_.clear();
    providers_.clear();
    spirv_overrides_.clear();
    neg_cache_.clear();
    input_att_cache_.clear();
}

void ShaderCache::add_provider(const vulkend_shader_provider_ops_t *ops, void *ctx, int priority) {
    if (!ops) return;
    std::lock_guard<std::mutex> lock(mu_);
    RegisteredProvider rp{};
    rp.ops = *ops;
    rp.ctx = ctx;
    rp.priority = priority;
    providers_.push_back(rp);
    std::stable_sort(providers_.begin(), providers_.end(),
                     [](const RegisteredProvider &a, const RegisteredProvider &b) {
                         return a.priority > b.priority;
                     });
    neg_cache_.clear();
    input_att_cache_.clear();
}

void ShaderCache::add_spirv_override(uint64_t code_hash, const uint32_t *words, size_t word_count) {
    if (!words || word_count == 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    spirv_overrides_[code_hash].assign(words, words + word_count);
    neg_cache_.clear();
    input_att_cache_.clear();
}

bool ShaderCache::find_spirv_override(uint64_t code_hash, std::vector<uint32_t> *out_words) const {
    if (!out_words) return false;
    auto it = spirv_overrides_.find(code_hash);
    if (it == spirv_overrides_.end()) return false;
    *out_words = it->second;
    return true;
}

bool ShaderCache::resolve_shader_module(const vulkend_shader_request_t *req,
                                        VkShaderModule *out_mod,
                                        vulkend_spirv_output_t *out_meta,
                                        bool *out_illegal_encoding,
                                        std::vector<uint32_t> *out_spv_words) {
    if (!req || !out_mod) return false;
    std::vector<uint32_t> local_spirv;
    vulkend_spirv_output_t spirv_out{};
    const RegisteredProvider *used_provider = nullptr;

    /*
     * When secondary_code (e.g. a programmable blend shader) is chained onto the
     * request, check for a combined-hash override first, then invoke providers
     * which receive both primary and secondary binaries verbatim.
     */
    bool has_secondary = (req->secondary_code != nullptr && req->secondary_bytes > 0);
    uint64_t sec_hash = has_secondary ? vulkend_hash_code(req->secondary_code, req->secondary_bytes) : 0u;
    ShaderCacheKey neg_key{static_cast<uint32_t>(req->stage), req->code_hash, sec_hash};

    auto ov_it = spirv_overrides_.end();
    if (has_secondary) {
        uint64_t chained_hash = req->code_hash ^ (sec_hash * 0x9e3779b97f4a7c15ULL);
        ov_it = spirv_overrides_.find(chained_hash);
    } else {
        ov_it = spirv_overrides_.find(req->code_hash);
    }

    if (ov_it != spirv_overrides_.end()) {
        local_spirv = ov_it->second;
        spirv_out.words = local_spirv.data();
        spirv_out.word_count = local_spirv.size();
        spirv_out.used_fau_words = req->fau_word_count;
        spirv_out.used_ssbo_mask = 0xFFFFFFFFu;
    } else {
        auto neg_it = neg_cache_.find(neg_key);
        if (neg_it != neg_cache_.end()) {
            if (out_illegal_encoding) *out_illegal_encoding = neg_it->second;
            return false;
        }
        const char *prov_name = (!providers_.empty() && providers_[0].ops.name) ? providers_[0].ops.name : "";
        const uint64_t comp_build_hash = !providers_.empty() ? providers_[0].ops.compiler_build_hash : 0u;
        const uint64_t disk_req_hash = hash_shader_request(req, sec_hash, prov_name, comp_build_hash);
        bool prelift_hit = false;
        {
            std::lock_guard<std::mutex> plk(prelift_mu_);
            auto pit = prelifted_spirv_.find(disk_req_hash);
            if (pit != prelifted_spirv_.end() && !pit->second.words.empty()) {
                local_spirv = pit->second.words;
                spirv_out = pit->second.meta;
                spirv_out.words = local_spirv.data();
                spirv_out.word_count = local_spirv.size();
                prelift_hit = true;
                async_prelift_hits_.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        const bool loaded_from_disk = !prelift_hit && try_load_spv_from_disk(req, sec_hash, disk_req_hash, comp_build_hash,
                                                                             &local_spirv, &spirv_out);
        if (loaded_from_disk) spv_disk_hits_.fetch_add(1u, std::memory_order_relaxed);
        const bool disk_hit = prelift_hit || loaded_from_disk;
        if (!disk_hit) for (const auto &prov : providers_) {
            if (!prov.ops.translate_to_spirv) continue;
            struct DefaultDiagCtx {
                const char *prov_name;
                uint32_t stage;
                uint64_t code_hash;
            };
            DefaultDiagCtx diag_ctx{
                prov.ops.name ? prov.ops.name : "?",
                static_cast<unsigned>(req->stage),
                req->code_hash,
            };
            auto default_diag_emit = [](void *ud, vulkend_diag_severity_t sev,
                                        uint32_t pc_offset_bytes, const char *message) {
                if (!message || !message[0]) return;
                if (sev == VULKEND_DIAG_INFO) {
                    const char *dbg_e = std::getenv("PANTHOR_EXEC_DEBUG");
                    if (!dbg_e || std::atoi(dbg_e) <= 0) return;
                }
                const char *sev_str = (sev == VULKEND_DIAG_ERROR) ? "ERROR"
                                    : (sev == VULKEND_DIAG_WARNING) ? "WARN"
                                    : "INFO";
                const auto *ctx = static_cast<const DefaultDiagCtx *>(ud);
                std::fprintf(stderr, "[vulkend:shader:%s] prov=%s stage=%u hash=0x%016llx pc=0x%x: %s\n",
                             sev_str, ctx->prov_name, ctx->stage,
                             static_cast<unsigned long long>(ctx->code_hash),
                             pc_offset_bytes, message);
            };
            const vulkend_diagnostics_sink_t default_sink{default_diag_emit, &diag_ctx};
            vulkend_shader_request_t eff_req = *req;
            if (!eff_req.diag_sink) {
                eff_req.diag_sink = &default_sink;
            }
            vulkend_spirv_output_t tmp{};
            int rc = prov.ops.translate_to_spirv(prov.ctx, &eff_req, &tmp);
            if (tmp.illegal_encoding || tmp.status == VULKEND_TRANSLATE_ERR_ILLEGAL_ENC) {
                if (out_illegal_encoding) *out_illegal_encoding = true;
                std::fprintf(stderr, "[vulkend:cache] TRANSLATE_FAIL prov=%s stage=%u hash=0x%016llx rc=%d status=%d unsupported_op=0x%x fault_pc=0x%x\n",
                             prov.ops.name ? prov.ops.name : "?",
                             static_cast<unsigned>(req->stage),
                             static_cast<unsigned long long>(req->code_hash),
                             rc,
                             static_cast<int>(tmp.status),
                             tmp.unsupported_opcode, tmp.fault_pc_offset);
                if (prov.ops.free_spirv) prov.ops.free_spirv(prov.ctx, &tmp);
                if (neg_cache_.size() >= 2048u) neg_cache_.clear();
                neg_cache_[neg_key] = true;
                return false;
            }
            if (rc == 0 && tmp.status == VULKEND_TRANSLATE_OK && tmp.words && tmp.word_count > 0) {
                if (spirv_opt_enabled() && run_spirv_opt_o(tmp.words, tmp.word_count, &local_spirv)) {
                    spirv_opt_passes_.fetch_add(1u, std::memory_order_relaxed);
                    spirv_opt_words_before_.fetch_add(tmp.word_count, std::memory_order_relaxed);
                    spirv_opt_words_after_.fetch_add(local_spirv.size(), std::memory_order_relaxed);
                    spirv_out = tmp;
                    spirv_out.words = local_spirv.data();
                    spirv_out.word_count = local_spirv.size();
                    if (prov.ops.free_spirv) prov.ops.free_spirv(prov.ctx, &tmp);
                    used_provider = nullptr;
                    save_spv_to_disk(req, sec_hash, disk_req_hash, comp_build_hash, spirv_out, /*was_optimized=*/true);
                } else {
                    spirv_out = tmp;
                    used_provider = &prov;
                    if (!spirv_opt_enabled()) {
                        save_spv_to_disk(req, sec_hash, disk_req_hash, comp_build_hash, spirv_out, /*was_optimized=*/false);
                    }
                }
                break;
            }
            std::fprintf(stderr, "[vulkend:cache] TRANSLATE_FAIL prov=%s stage=%u hash=0x%016llx rc=%d status=%d unsupported_op=0x%x fault_pc=0x%x\n",
                         prov.ops.name ? prov.ops.name : "?",
                         static_cast<unsigned>(req->stage),
                         static_cast<unsigned long long>(req->code_hash),
                         rc,
                         static_cast<int>(tmp.status),
                         tmp.unsupported_opcode, tmp.fault_pc_offset);
            if (prov.ops.free_spirv) prov.ops.free_spirv(prov.ctx, &tmp);
        }
        /* Fallback to base code_hash override if no provider handled secondary_code */
        if (!spirv_out.words && has_secondary) {
            auto base_it = spirv_overrides_.find(req->code_hash);
            if (base_it != spirv_overrides_.end()) {
                local_spirv = base_it->second;
                spirv_out.words = local_spirv.data();
                spirv_out.word_count = local_spirv.size();
                spirv_out.used_fau_words = req->fau_word_count;
                spirv_out.used_ssbo_mask = 0xFFFFFFFFu;
            }
        }
    }

    if (!spirv_out.words || spirv_out.word_count == 0) {
        if (!providers_.empty()) {
            if (neg_cache_.size() >= 2048u) neg_cache_.clear();
            neg_cache_[neg_key] = false;
        }
        return false;
    }

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = spirv_out.word_count * sizeof(uint32_t);
    sm_ci.pCode = spirv_out.words;

    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult vr = vk_->create_shader_module(dev_, &sm_ci, nullptr, &mod);

    if (out_spv_words && spirv_out.words && spirv_out.word_count > 0) {
        out_spv_words->assign(spirv_out.words, spirv_out.words + spirv_out.word_count);
    }
    if (out_meta) {
        *out_meta = spirv_out;
        out_meta->words = nullptr;
        out_meta->word_count = 0;
    }

    if (used_provider && used_provider->ops.free_spirv) {
        used_provider->ops.free_spirv(used_provider->ctx, &spirv_out);
    }

    if (vr != VK_SUCCESS || mod == VK_NULL_HANDLE) {
        if (const char *dbg_e = std::getenv("PANTHOR_EXEC_DEBUG"); dbg_e && std::atoi(dbg_e) > 0) {
            std::fprintf(stderr, "[vulkend:cache] CREATE_SHADER_MODULE_FAIL vr=%d words=%zu\n", (int)vr, spirv_out.word_count);
        }
        return false;
    }
    *out_mod = mod;
    return true;
}

bool ShaderCache::get_or_create_compute(const vulkend_shader_request_t *req,
                                        uint64_t state_hash,
                                        CachedComputePso *out_pso,
                                        vulkend_stats_t *stats,
                                        bool *out_illegal_encoding,
                                        const VkSpecializationInfo *spec_info) {
    if (!req || !out_pso || !vk_ || dev_ == VK_NULL_HANDLE) return false;
    if (out_illegal_encoding) *out_illegal_encoding = false;

    ShaderCacheKey key{static_cast<uint32_t>(req->stage), req->code_hash, state_hash};
    std::lock_guard<std::mutex> lock(mu_);

    auto it = psos_.find(key);
    if (it != psos_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second.second);
        *out_pso = it->second.first;
        if (stats) {
            stats->pso_cache_hits++;
            stats->shader_module_hits++;
        }
        return true;
    }

    if (stats) {
        stats->pso_cache_misses++;
        stats->shader_module_misses++;
    }

    VkShaderModule mod = VK_NULL_HANDLE;
    vulkend_spirv_output_t meta{};
    std::vector<uint32_t> spv_words;
    if (!resolve_shader_module(req, &mod, &meta, out_illegal_encoding, &spv_words)) {
        return false;
    }

    CachedComputePso pso{};
    pso.spv_words = std::make_shared<const std::vector<uint32_t>>(std::move(spv_words));
    pso.used_fau_words = meta.used_fau_words;
    pso.used_ssbo_mask = meta.used_ssbo_mask;
    pso.uses_bda = meta.uses_bda;
    pso.uses_wls = meta.uses_wls;
    pso.uses_tls = meta.uses_tls;
    pso.direct_desc_tier = meta.direct_desc_tier;
    pso.direct_pka_slot_count = meta.direct_pka_slot_count;
    std::memcpy(pso.direct_pka_fau_words, meta.direct_pka_fau_words, sizeof(pso.direct_pka_fau_words));
    pso.direct_pka_off_count = meta.direct_pka_off_count;
    std::memcpy(pso.direct_pka_off_fau_words, meta.direct_pka_off_fau_words, sizeof(pso.direct_pka_off_fau_words));

    VkPipelineShaderStageCreateInfo stage_ci{};
    stage_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_ci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_ci.module = mod;
    stage_ci.pName = "main";
    stage_ci.pSpecializationInfo = spec_info;

    VkComputePipelineCreateInfo pipe_ci{};
    pipe_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe_ci.stage = stage_ci;
    pipe_ci.layout = compute_layout_;

    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult vr = vk_->create_compute_pipelines(dev_, pipe_cache_, 1, &pipe_ci, nullptr, &pipe);
    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        if (const char *dbg_e = std::getenv("PANTHOR_EXEC_DEBUG"); dbg_e && std::atoi(dbg_e) > 0) {
            std::fprintf(stderr, "[vulkend:cache] CREATE_COMPUTE_PIPELINE_FAIL vr=%d spv_words=%zu\n", (int)vr, (pso.spv_words ? pso.spv_words->size() : 0u));
        }
        vk_->destroy_shader_module(dev_, mod, nullptr);
        return false;
    }

    pso.module = mod;
    pso.pipeline = pipe;

    if (psos_.size() >= max_entries_ && !lru_.empty()) {
        ShaderCacheKey victim = lru_.back();
        lru_.pop_back();
        auto vit = psos_.find(victim);
        if (vit != psos_.end()) {
            if (vit->second.first.pipeline != VK_NULL_HANDLE) {
                vk_->destroy_pipeline(dev_, vit->second.first.pipeline, nullptr);
            }
            if (vit->second.first.module != VK_NULL_HANDLE) {
                vk_->destroy_shader_module(dev_, vit->second.first.module, nullptr);
            }
            psos_.erase(vit);
        }
    }

    lru_.push_front(key);
    psos_[key] = {pso, lru_.begin()};
    *out_pso = pso;
    return true;
}

static bool spirv_has_input_attachment_cap(const uint32_t *words, size_t word_count) {
    if (!words || word_count < 5u) return false;
    size_t idx = 5u;
    while (idx < word_count) {
        uint32_t wc = words[idx] >> 16;
        uint32_t op = words[idx] & 0xFFFFu;
        if (wc == 0u || idx + wc > word_count) break;
        if (op == 17u && wc >= 2u && words[idx + 1u] == 40u) {
            return true;
        }
        if (op == 15u || op == 16u || op == 54u) break;
        idx += wc;
    }
    return false;
}

bool ShaderCache::probe_fs_input_attachments(const vulkend_shader_request_t *fs_req) {
    if (!fs_req) return false;
    uint64_t sec_hash = (fs_req->secondary_code && fs_req->secondary_bytes > 0)
                            ? vulkend_hash_code(fs_req->secondary_code, fs_req->secondary_bytes)
                            : 0ULL;
    ShaderCacheKey key{static_cast<uint32_t>(fs_req->stage), fs_req->code_hash, sec_hash};
    std::lock_guard<std::mutex> lock(mu_);
    auto it = input_att_cache_.find(key);
    if (it != input_att_cache_.end()) {
        return it->second;
    }

    auto ov = spirv_overrides_.find(fs_req->code_hash);
    if (ov != spirv_overrides_.end()) {
        bool has_ia = spirv_has_input_attachment_cap(ov->second.data(), ov->second.size());
        input_att_cache_[key] = has_ia;
        return has_ia;
    }

    bool has_ia = false;
    const char *prov_name = (!providers_.empty() && providers_[0].ops.name) ? providers_[0].ops.name : "";
    const uint64_t comp_build_hash = !providers_.empty() ? providers_[0].ops.compiler_build_hash : 0u;
    const uint64_t disk_req_hash = hash_shader_request(fs_req, sec_hash, prov_name, comp_build_hash);
    std::vector<uint32_t> disk_words;
    vulkend_spirv_output_t disk_meta{};
    if (try_load_spv_from_disk(fs_req, sec_hash, disk_req_hash, comp_build_hash, &disk_words, &disk_meta)) {
        spv_disk_hits_.fetch_add(1u, std::memory_order_relaxed);
        has_ia = spirv_has_input_attachment_cap(disk_words.data(), disk_words.size());
    } else {
        for (const auto &p : providers_) {
            if (!p.ops.translate_to_spirv) continue;
            vulkend_spirv_output_t spirv_out{};
            int rc = p.ops.translate_to_spirv(p.ctx, fs_req, &spirv_out);
            if (rc == 0 && spirv_out.words && spirv_out.word_count > 0) {
                has_ia = spirv_has_input_attachment_cap(spirv_out.words, spirv_out.word_count);
                if (spirv_out.status == VULKEND_TRANSLATE_OK) {
                    if (spirv_opt_enabled()) {
                        std::vector<uint32_t> opt_words;
                        if (run_spirv_opt_o(spirv_out.words, spirv_out.word_count, &opt_words)) {
                            spirv_opt_passes_.fetch_add(1u, std::memory_order_relaxed);
                            spirv_opt_words_before_.fetch_add(spirv_out.word_count, std::memory_order_relaxed);
                            spirv_opt_words_after_.fetch_add(opt_words.size(), std::memory_order_relaxed);
                            vulkend_spirv_output_t opt_out = spirv_out;
                            opt_out.words = opt_words.data();
                            opt_out.word_count = opt_words.size();
                            save_spv_to_disk(fs_req, sec_hash, disk_req_hash, comp_build_hash, opt_out, /*was_optimized=*/true);
                        }
                    } else {
                        save_spv_to_disk(fs_req, sec_hash, disk_req_hash, comp_build_hash, spirv_out, /*was_optimized=*/false);
                    }
                }
                if (p.ops.free_spirv) {
                    p.ops.free_spirv(p.ctx, &spirv_out);
                }
                break;
            }
            if (spirv_out.words && p.ops.free_spirv) {
                p.ops.free_spirv(p.ctx, &spirv_out);
            }
        }
    }
    if (input_att_cache_.size() >= 2048u) input_att_cache_.clear();
    input_att_cache_[key] = has_ia;
    return has_ia;
}

bool ShaderCache::get_or_create_graphics(const vulkend_shader_request_t *vs_req,
                                         const vulkend_shader_request_t *fs_req,
                                         uint64_t state_hash,
                                         const VkGraphicsPipelineCreateInfo *pipe_ci_template,
                                         CachedGraphicsPso *out_pso,
                                         vulkend_stats_t *stats,
                                         bool *out_illegal_encoding) {
    if (!vs_req || !fs_req || !pipe_ci_template || !out_pso || !vk_ ||
        dev_ == VK_NULL_HANDLE || !vk_->create_graphics_pipelines) {
        return false;
    }
    if (out_illegal_encoding) *out_illegal_encoding = false;

    uint64_t combined_hash = vs_req->code_hash ^ (fs_req->code_hash * 0x9e3779b97f4a7c15ULL);
    if (vs_req->secondary_code && vs_req->secondary_bytes > 0) {
        uint64_t vsec_hash = vulkend_hash_code(vs_req->secondary_code, vs_req->secondary_bytes);
        combined_hash ^= vsec_hash * 0x94d049bb133111ebULL;
    }
    if (fs_req->secondary_code && fs_req->secondary_bytes > 0) {
        uint64_t sec_hash = vulkend_hash_code(fs_req->secondary_code, fs_req->secondary_bytes);
        combined_hash ^= sec_hash * 0xbf58476d1ce4e5b9ULL;
    }
    ShaderCacheKey key{static_cast<uint32_t>(VULKEND_STAGE_FRAGMENT), combined_hash, state_hash};
    std::lock_guard<std::mutex> lock(mu_);

    auto it = gfx_psos_.find(key);
    if (it != gfx_psos_.end()) {
        gfx_lru_.splice(gfx_lru_.begin(), gfx_lru_, it->second.second);
        *out_pso = it->second.first;
        if (stats) {
            stats->pso_cache_hits++;
            stats->shader_module_hits += 2;
        }
        return true;
    }

    if (stats) {
        stats->pso_cache_misses++;
        stats->shader_module_misses += 2;
    }

    VkShaderModule vs_mod = VK_NULL_HANDLE;
    VkShaderModule fs_mod = VK_NULL_HANDLE;
    vulkend_spirv_output_t vs_meta{};
    vulkend_spirv_output_t fs_meta{};
    if (!resolve_shader_module(vs_req, &vs_mod, &vs_meta, out_illegal_encoding)) {
        std::fprintf(stderr,
                     "[vulkend:cache] get_or_create_graphics FAIL stage=vs_resolve vs=0x%016llx fs=0x%016llx illegal=%d\n",
                     static_cast<unsigned long long>(vs_req->code_hash),
                     static_cast<unsigned long long>(fs_req->code_hash),
                     (out_illegal_encoding && *out_illegal_encoding) ? 1 : 0);
        return false;
    }
    vulkend_shader_request_t fs_req_eff = *fs_req;
    uint8_t fs_direct_base = 0u;
    if (fs_req_eff.enable_direct_desc_fastpath && vs_meta.direct_pka_slot_count > 0u) {
        const uint32_t vs_slots = std::min<uint32_t>(vs_meta.direct_pka_slot_count, 16u);
        fs_direct_base = static_cast<uint8_t>(vs_slots);
        fs_req_eff.descriptor_layout.srt_ssbo_base_binding = vs_slots;
        fs_req_eff.descriptor_layout.srt_ssbo_count = 16u - vs_slots;
    }
    if (!resolve_shader_module(&fs_req_eff, &fs_mod, &fs_meta, out_illegal_encoding)) {
        std::fprintf(stderr,
                     "[vulkend:cache] get_or_create_graphics FAIL stage=fs_resolve vs=0x%016llx fs=0x%016llx fs_base=%u illegal=%d\n",
                     static_cast<unsigned long long>(vs_req->code_hash),
                     static_cast<unsigned long long>(fs_req->code_hash),
                     static_cast<unsigned>(fs_direct_base),
                     (out_illegal_encoding && *out_illegal_encoding) ? 1 : 0);
        vk_->destroy_shader_module(dev_, vs_mod, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2] = {};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "main";

    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs_mod;
    stages[1].pName = "main";

    VkGraphicsPipelineCreateInfo pipe_ci = *pipe_ci_template;
    pipe_ci.stageCount = 2;
    pipe_ci.pStages = stages;
    pipe_ci.layout = graphics_layout_;
    VkPipelineColorBlendStateCreateInfo zero_cb_ci{};
    VkPipelineColorBlendAttachmentState zero_cb_atts[VULKEND_MAX_COLOR_RTS] = {};
    const uint8_t fs_written_rt_mask = fs_meta.skips_color_outputs
                                           ? 0x00u
                                           : (fs_meta.frag_written_rt_mask ? fs_meta.frag_written_rt_mask : 0xFFu);
    if ((fs_meta.skips_color_outputs || fs_written_rt_mask != 0xFFu) && pipe_ci.pColorBlendState &&
        pipe_ci.pColorBlendState->attachmentCount > 0u &&
        pipe_ci.pColorBlendState->attachmentCount <= VULKEND_MAX_COLOR_RTS &&
        pipe_ci.pColorBlendState->pAttachments) {
        // Vulkan leaves color attachment writes undefined when a fragment shader
        // omits Location N outputs (e.g. ZS-only preload/clear shaders without BLEND,
        // or MRT shaders that only emit BLEND for a subset of attachments) while
        // colorWriteMask is non-zero. Mask unwritten RTs off to preserve their contents.
        zero_cb_ci = *pipe_ci.pColorBlendState;
        for (uint32_t i = 0; i < zero_cb_ci.attachmentCount; ++i) {
            zero_cb_atts[i] = zero_cb_ci.pAttachments[i];
            if (fs_meta.skips_color_outputs || (i < 8u && ((fs_written_rt_mask >> i) & 1u) == 0u)) {
                zero_cb_atts[i].colorWriteMask = 0u;
            }
        }
        zero_cb_ci.pAttachments = zero_cb_atts;
        pipe_ci.pColorBlendState = &zero_cb_ci;
    }

    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult vr = VK_ERROR_UNKNOWN;
    if (gpl_enabled_ && pipe_ci.renderPass == VK_NULL_HANDLE &&
        try_create_graphics_gpl_locked(vs_req, &fs_req_eff, vs_mod, fs_mod, &pipe_ci, &pipe)) {
        vr = VK_SUCCESS;
    } else {
        vr = vk_->create_graphics_pipelines(dev_, pipe_cache_, 1, &pipe_ci, nullptr, &pipe);
    }
    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        std::fprintf(stderr,
                     "[vulkend:cache] get_or_create_graphics FAIL stage=vkCreateGraphicsPipelines vr=%d gpl=%d vs=0x%016llx fs=0x%016llx\n",
                     static_cast<int>(vr), gpl_enabled_ ? 1 : 0,
                     static_cast<unsigned long long>(vs_req->code_hash),
                     static_cast<unsigned long long>(fs_req->code_hash));
        vk_->destroy_shader_module(dev_, vs_mod, nullptr);
        vk_->destroy_shader_module(dev_, fs_mod, nullptr);
        return false;
    }

    CachedGraphicsPso pso{};
    pso.vs_module = vs_mod;
    pso.fs_module = fs_mod;
    pso.pipeline = pipe;
    pso.uses_bda_store = vs_meta.uses_bda_store || fs_meta.uses_bda_store;
    pso.skips_color_outputs = fs_meta.skips_color_outputs;
    pso.frag_written_rt_mask = fs_written_rt_mask;
    pso.vs_uses_bda = vs_meta.uses_bda;
    pso.fs_uses_bda = fs_meta.uses_bda;
    pso.vs_direct_desc_tier = vs_meta.direct_desc_tier;
    pso.fs_direct_desc_tier = fs_meta.direct_desc_tier;
    pso.vs_direct_pka_slot_count = vs_meta.direct_pka_slot_count;
    pso.fs_direct_pka_slot_count = fs_meta.direct_pka_slot_count;
    pso.fs_direct_pka_base_binding = (fs_meta.direct_pka_slot_count > 0u) ? fs_direct_base : 0u;
    std::memcpy(pso.vs_direct_pka_fau_words, vs_meta.direct_pka_fau_words, sizeof(pso.vs_direct_pka_fau_words));
    std::memcpy(pso.fs_direct_pka_fau_words, fs_meta.direct_pka_fau_words, sizeof(pso.fs_direct_pka_fau_words));
    pso.vs_direct_pka_off_count = vs_meta.direct_pka_off_count;
    pso.fs_direct_pka_off_count = fs_meta.direct_pka_off_count;
    std::memcpy(pso.vs_direct_pka_off_fau_words, vs_meta.direct_pka_off_fau_words, sizeof(pso.vs_direct_pka_off_fau_words));
    std::memcpy(pso.fs_direct_pka_off_fau_words, fs_meta.direct_pka_off_fau_words, sizeof(pso.fs_direct_pka_off_fau_words));
    if (pso.uses_bda_store) {
        static const int prof_lvl = []() {
            const char *e = std::getenv("VULKEND_PROFILE");
            return (e && e[0]) ? std::atoi(e) : 0;
        }();
        if (prof_lvl >= 2) {
            std::fprintf(stderr,
                         "[vulkend:prof] gfx_pso_bda_store vs=0x%016llx(%d) fs=0x%016llx(%d)\n",
                         static_cast<unsigned long long>(vs_req ? vs_req->code_hash : 0ULL),
                         vs_meta.uses_bda_store ? 1 : 0,
                         static_cast<unsigned long long>(fs_req ? fs_req->code_hash : 0ULL),
                         fs_meta.uses_bda_store ? 1 : 0);
        }
    }

    if (gfx_psos_.size() >= max_entries_ && !gfx_lru_.empty()) {
        ShaderCacheKey victim = gfx_lru_.back();
        gfx_lru_.pop_back();
        auto vit = gfx_psos_.find(victim);
        if (vit != gfx_psos_.end()) {
            if (vit->second.first.pipeline != VK_NULL_HANDLE) {
                vk_->destroy_pipeline(dev_, vit->second.first.pipeline, nullptr);
            }
            if (vit->second.first.vs_module != VK_NULL_HANDLE) {
                vk_->destroy_shader_module(dev_, vit->second.first.vs_module, nullptr);
            }
            if (vit->second.first.fs_module != VK_NULL_HANDLE) {
                vk_->destroy_shader_module(dev_, vit->second.first.fs_module, nullptr);
            }
            gfx_psos_.erase(vit);
        }
    }

    gfx_lru_.push_front(key);
    gfx_psos_[key] = {pso, gfx_lru_.begin()};
    *out_pso = pso;
    return true;
}


static uint64_t gpl_hash_bytes(uint64_t h, const void *data, size_t n) {
    const auto *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t gpl_hash_dynamic_state(uint64_t h, const VkPipelineDynamicStateCreateInfo *dyn) {
    if (!dyn) return h;
    h = gpl_hash_bytes(h, &dyn->dynamicStateCount, sizeof(dyn->dynamicStateCount));
    if (dyn->pDynamicStates && dyn->dynamicStateCount > 0) {
        h = gpl_hash_bytes(h, dyn->pDynamicStates,
                           dyn->dynamicStateCount * sizeof(VkDynamicState));
    }
    return h;
}

bool ShaderCache::try_create_graphics_gpl_locked(
    const vulkend_shader_request_t *vs_req,
    const vulkend_shader_request_t *fs_req,
    VkShaderModule vs_mod,
    VkShaderModule fs_mod,
    const VkGraphicsPipelineCreateInfo *pipe_ci_template,
    VkPipeline *out_pipe) {
    if (!gpl_enabled_ || !vk_ || !vk_->create_graphics_pipelines ||
        !pipe_ci_template || pipe_ci_template->renderPass != VK_NULL_HANDLE || !out_pipe) {
        return false;
    }
    const auto *rend_ci =
        static_cast<const VkPipelineRenderingCreateInfo *>(pipe_ci_template->pNext);
    if (!rend_ci || rend_ci->sType != VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
        return false;
    }

    auto get_or_build_lib = [&](std::unordered_map<uint64_t, VkPipeline> &cache,
                                uint64_t key,
                                const VkGraphicsPipelineCreateInfo &lib_ci) -> VkPipeline {
        auto it = cache.find(key);
        if (it != cache.end()) {
            gpl_lib_hits_.fetch_add(1, std::memory_order_relaxed);
            return it->second;
        }
        gpl_lib_misses_.fetch_add(1, std::memory_order_relaxed);
        VkPipeline lib = VK_NULL_HANDLE;
        if (vk_->create_graphics_pipelines(dev_, pipe_cache_, 1, &lib_ci, nullptr, &lib) != VK_SUCCESS ||
            lib == VK_NULL_HANDLE) {
            return VK_NULL_HANDLE;
        }
        cache[key] = lib;
        return lib;
    };

    /* Part 1: Vertex Input Interface */
    uint64_t vi_key = 14695981039346656037ULL;
    if (pipe_ci_template->pVertexInputState) {
        const auto *vi = pipe_ci_template->pVertexInputState;
        vi_key = gpl_hash_bytes(vi_key, &vi->vertexBindingDescriptionCount, sizeof(uint32_t));
        if (vi->pVertexBindingDescriptions && vi->vertexBindingDescriptionCount > 0) {
            vi_key = gpl_hash_bytes(vi_key, vi->pVertexBindingDescriptions,
                                    vi->vertexBindingDescriptionCount * sizeof(VkVertexInputBindingDescription));
        }
        vi_key = gpl_hash_bytes(vi_key, &vi->vertexAttributeDescriptionCount, sizeof(uint32_t));
        if (vi->pVertexAttributeDescriptions && vi->vertexAttributeDescriptionCount > 0) {
            vi_key = gpl_hash_bytes(vi_key, vi->pVertexAttributeDescriptions,
                                    vi->vertexAttributeDescriptionCount * sizeof(VkVertexInputAttributeDescription));
        }
    }
    if (pipe_ci_template->pInputAssemblyState) {
        vi_key = gpl_hash_bytes(vi_key, &pipe_ci_template->pInputAssemblyState->topology, sizeof(VkPrimitiveTopology));
        vi_key = gpl_hash_bytes(vi_key, &pipe_ci_template->pInputAssemblyState->primitiveRestartEnable, sizeof(VkBool32));
    }
    vi_key = gpl_hash_dynamic_state(vi_key, pipe_ci_template->pDynamicState);

    VkGraphicsPipelineLibraryCreateInfoEXT vi_gpl{
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
    vi_gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;
    VkGraphicsPipelineCreateInfo vi_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    vi_ci.pNext = &vi_gpl;
    vi_ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    vi_ci.pVertexInputState = pipe_ci_template->pVertexInputState;
    vi_ci.pInputAssemblyState = pipe_ci_template->pInputAssemblyState;
    vi_ci.pDynamicState = pipe_ci_template->pDynamicState;
    VkPipeline vi_lib = get_or_build_lib(gpl_vi_libs_, vi_key, vi_ci);
    if (vi_lib == VK_NULL_HANDLE) return false;

    /* Part 2: Pre-Rasterization Shaders */
    uint64_t pr_key = vs_req->code_hash ^ 0x517cc1b727220a95ULL;
    if (vs_req->secondary_code && vs_req->secondary_bytes > 0) {
        pr_key ^= vulkend_hash_code(vs_req->secondary_code, vs_req->secondary_bytes) * 0x94d049bb133111ebULL;
    }
    if (pipe_ci_template->pRasterizationState) {
        const auto *rs = pipe_ci_template->pRasterizationState;
        pr_key = gpl_hash_bytes(pr_key, &rs->depthClampEnable, sizeof(VkBool32));
        pr_key = gpl_hash_bytes(pr_key, &rs->rasterizerDiscardEnable, sizeof(VkBool32));
        pr_key = gpl_hash_bytes(pr_key, &rs->polygonMode, sizeof(VkPolygonMode));
        pr_key = gpl_hash_bytes(pr_key, &rs->cullMode, sizeof(VkCullModeFlags));
        pr_key = gpl_hash_bytes(pr_key, &rs->frontFace, sizeof(VkFrontFace));
        pr_key = gpl_hash_bytes(pr_key, &rs->depthBiasEnable, sizeof(VkBool32));
        pr_key = gpl_hash_bytes(pr_key, &rs->depthBiasConstantFactor, sizeof(float));
        pr_key = gpl_hash_bytes(pr_key, &rs->depthBiasClamp, sizeof(float));
        pr_key = gpl_hash_bytes(pr_key, &rs->depthBiasSlopeFactor, sizeof(float));
        pr_key = gpl_hash_bytes(pr_key, &rs->lineWidth, sizeof(float));
    }
    pr_key = gpl_hash_dynamic_state(pr_key, pipe_ci_template->pDynamicState);

    VkPipelineShaderStageCreateInfo vs_stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    vs_stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    vs_stage.module = vs_mod;
    vs_stage.pName = "main";

    VkGraphicsPipelineLibraryCreateInfoEXT pr_gpl{
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
    pr_gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;
    VkGraphicsPipelineCreateInfo pr_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pr_ci.pNext = &pr_gpl;
    pr_ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    pr_ci.stageCount = 1;
    pr_ci.pStages = &vs_stage;
    pr_ci.pViewportState = pipe_ci_template->pViewportState;
    pr_ci.pRasterizationState = pipe_ci_template->pRasterizationState;
    pr_ci.pDynamicState = pipe_ci_template->pDynamicState;
    pr_ci.layout = graphics_layout_;
    VkPipeline pr_lib = get_or_build_lib(gpl_prerast_libs_, pr_key, pr_ci);
    if (pr_lib == VK_NULL_HANDLE) return false;

    /* Part 3: Fragment Shader */
    uint64_t fs_key = fs_req->code_hash ^ 0xbf58476d1ce4e5b9ULL;
    if (fs_req->secondary_code && fs_req->secondary_bytes > 0) {
        fs_key ^= vulkend_hash_code(fs_req->secondary_code, fs_req->secondary_bytes) * 0x9e3779b97f4a7c15ULL;
    }
    if (pipe_ci_template->pDepthStencilState) {
        const auto *ds = pipe_ci_template->pDepthStencilState;
        fs_key = gpl_hash_bytes(fs_key, &ds->depthTestEnable, sizeof(VkBool32));
        fs_key = gpl_hash_bytes(fs_key, &ds->depthWriteEnable, sizeof(VkBool32));
        fs_key = gpl_hash_bytes(fs_key, &ds->depthCompareOp, sizeof(VkCompareOp));
        fs_key = gpl_hash_bytes(fs_key, &ds->stencilTestEnable, sizeof(VkBool32));
    }
    if (pipe_ci_template->pMultisampleState) {
        fs_key = gpl_hash_bytes(fs_key, &pipe_ci_template->pMultisampleState->rasterizationSamples,
                                sizeof(VkSampleCountFlagBits));
    }
    fs_key = gpl_hash_dynamic_state(fs_key, pipe_ci_template->pDynamicState);

    VkPipelineShaderStageCreateInfo fs_stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    fs_stage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    fs_stage.module = fs_mod;
    fs_stage.pName = "main";

    VkGraphicsPipelineLibraryCreateInfoEXT fs_gpl{
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
    fs_gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
    VkGraphicsPipelineCreateInfo fs_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    fs_ci.pNext = &fs_gpl;
    fs_ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    fs_ci.stageCount = 1;
    fs_ci.pStages = &fs_stage;
    fs_ci.pDepthStencilState = pipe_ci_template->pDepthStencilState;
    fs_ci.pMultisampleState = pipe_ci_template->pMultisampleState;
    fs_ci.pDynamicState = pipe_ci_template->pDynamicState;
    fs_ci.layout = graphics_layout_;
    VkPipeline fs_lib = get_or_build_lib(gpl_fs_libs_, fs_key, fs_ci);
    if (fs_lib == VK_NULL_HANDLE) return false;

    /* Part 4: Fragment Output Interface */
    uint64_t foi_key = 0x243f6a8885a308d3ULL;
    foi_key = gpl_hash_bytes(foi_key, &rend_ci->viewMask, sizeof(uint32_t));
    foi_key = gpl_hash_bytes(foi_key, &rend_ci->colorAttachmentCount, sizeof(uint32_t));
    if (rend_ci->pColorAttachmentFormats && rend_ci->colorAttachmentCount > 0) {
        foi_key = gpl_hash_bytes(foi_key, rend_ci->pColorAttachmentFormats,
                                 rend_ci->colorAttachmentCount * sizeof(VkFormat));
    }
    foi_key = gpl_hash_bytes(foi_key, &rend_ci->depthAttachmentFormat, sizeof(VkFormat));
    foi_key = gpl_hash_bytes(foi_key, &rend_ci->stencilAttachmentFormat, sizeof(VkFormat));
    if (pipe_ci_template->pColorBlendState) {
        const auto *cb = pipe_ci_template->pColorBlendState;
        foi_key = gpl_hash_bytes(foi_key, &cb->logicOpEnable, sizeof(VkBool32));
        foi_key = gpl_hash_bytes(foi_key, &cb->logicOp, sizeof(VkLogicOp));
        foi_key = gpl_hash_bytes(foi_key, &cb->attachmentCount, sizeof(uint32_t));
        if (cb->pAttachments && cb->attachmentCount > 0) {
            foi_key = gpl_hash_bytes(foi_key, cb->pAttachments,
                                     cb->attachmentCount * sizeof(VkPipelineColorBlendAttachmentState));
        }
    }
    if (pipe_ci_template->pMultisampleState) {
        foi_key = gpl_hash_bytes(foi_key, &pipe_ci_template->pMultisampleState->rasterizationSamples,
                                 sizeof(VkSampleCountFlagBits));
    }
    foi_key = gpl_hash_dynamic_state(foi_key, pipe_ci_template->pDynamicState);

    VkPipelineRenderingCreateInfo foi_rend = *rend_ci;
    foi_rend.pNext = nullptr;
    VkGraphicsPipelineLibraryCreateInfoEXT foi_gpl{
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
    foi_gpl.pNext = &foi_rend;
    foi_gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
    VkGraphicsPipelineCreateInfo foi_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    foi_ci.pNext = &foi_gpl;
    foi_ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    foi_ci.pColorBlendState = pipe_ci_template->pColorBlendState;
    foi_ci.pMultisampleState = pipe_ci_template->pMultisampleState;
    foi_ci.pDynamicState = pipe_ci_template->pDynamicState;
    VkPipeline foi_lib = get_or_build_lib(gpl_foi_libs_, foi_key, foi_ci);
    if (foi_lib == VK_NULL_HANDLE) return false;

    /* Link the 4 libraries into the executable pipeline */
    VkPipeline libs[4] = { vi_lib, pr_lib, fs_lib, foi_lib };
    VkPipelineLibraryCreateInfoKHR link_info{VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR};
    link_info.libraryCount = 4;
    link_info.pLibraries = libs;

    VkGraphicsPipelineCreateInfo exec_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    exec_ci.pNext = &link_info;
    exec_ci.flags = gpl_fast_link_ ? VkPipelineCreateFlags{0} : static_cast<VkPipelineCreateFlags>(VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT);
    exec_ci.layout = graphics_layout_;

    VkPipeline linked = VK_NULL_HANDLE;
    if (vk_->create_graphics_pipelines(dev_, pipe_cache_, 1, &exec_ci, nullptr, &linked) != VK_SUCCESS ||
        linked == VK_NULL_HANDLE) {
        return false;
    }
    gpl_links_.fetch_add(1, std::memory_order_relaxed);
    *out_pipe = linked;
    return true;
}

bool ShaderCache::get_or_create_shader_object(const vulkend_shader_request_t *req,
                                              VkShaderStageFlagBits stage,
                                              VkShaderStageFlags next_stage,
                                              VkShaderEXT *out_shader,
                                              bool *out_illegal_encoding,
                                              bool *out_skips_color_outputs,
                                              uint8_t *out_written_rt_mask) {
    if (!req || !out_shader || !vk_ || !vk_->create_shaders_ext || dev_ == VK_NULL_HANDLE) {
        return false;
    }
    uint64_t key = req->code_hash ^ (static_cast<uint64_t>(stage) << 56) ^
                   (static_cast<uint64_t>(next_stage) << 48);
    if (req->secondary_code && req->secondary_bytes > 0) {
        key ^= vulkend_hash_code(req->secondary_code, req->secondary_bytes) * 0x9e3779b97f4a7c15ULL;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto it = shader_objs_.find(key);
    if (it != shader_objs_.end()) {
        shader_obj_hits_.fetch_add(1, std::memory_order_relaxed);
        *out_shader = it->second.shader;
        if (out_skips_color_outputs) *out_skips_color_outputs = it->second.skips_color_outputs;
        if (out_written_rt_mask) *out_written_rt_mask = it->second.frag_written_rt_mask;
        return true;
    }

    VkShaderModule tmp_mod = VK_NULL_HANDLE;
    vulkend_spirv_output_t spv_meta{};
    std::vector<uint32_t> spv_words;
    if (!resolve_shader_module(req, &tmp_mod, &spv_meta, out_illegal_encoding, &spv_words)) {
        return false;
    }
    if (tmp_mod != VK_NULL_HANDLE && vk_->destroy_shader_module) {
        vk_->destroy_shader_module(dev_, tmp_mod, nullptr);
    }
    if (spv_words.empty()) return false;

    VkShaderCreateInfoEXT sci{};
    sci.sType = kVkStructShaderCreateInfoEXT;
    sci.stage = stage;
    sci.nextStage = next_stage;
    sci.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
    sci.codeSize = spv_words.size() * sizeof(uint32_t);
    sci.pCode = spv_words.data();
    sci.pName = "main";
    sci.setLayoutCount = static_cast<uint32_t>(gfx_set_layouts_.size());
    sci.pSetLayouts = gfx_set_layouts_.empty() ? nullptr : gfx_set_layouts_.data();

    VkShaderEXT shader = VK_NULL_HANDLE;
    if (vk_->create_shaders_ext(dev_, 1, &sci, nullptr, &shader) != VK_SUCCESS ||
        shader == VK_NULL_HANDLE) {
        return false;
    }
    shader_obj_misses_.fetch_add(1, std::memory_order_relaxed);
    const uint8_t obj_written_rt_mask = spv_meta.skips_color_outputs
                                            ? 0x00u
                                            : (spv_meta.frag_written_rt_mask ? spv_meta.frag_written_rt_mask : 0xFFu);
    shader_objs_[key] = CachedShaderObject{shader, spv_meta.skips_color_outputs, obj_written_rt_mask};
    *out_shader = shader;
    if (out_skips_color_outputs) *out_skips_color_outputs = spv_meta.skips_color_outputs;
    if (out_written_rt_mask) *out_written_rt_mask = obj_written_rt_mask;
    return true;
}

} // namespace vulkend::rt

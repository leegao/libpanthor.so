#include <cstdio>
#include <cstdlib>
#include "vulkend_runtime_internal.h"

#include <algorithm>
#include <cstring>

#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace {

constexpr uint32_t kSpvDiskMagic = 0x53505643u; /* "SPVC" */
constexpr uint32_t kSpvDiskAbiVersion = 1u;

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

static uint64_t hash_shader_request(const vulkend_shader_request_t *req, uint64_t sec_hash, const char *provider_name) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const auto &v) { h = fnv1a_update(h, &v, sizeof(v)); };
    mix(kSpvDiskAbiVersion);
    mix(req->abi_version);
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
                     (static_cast<uint32_t>(req->frag_rt_uint_mask) << 8);
    mix(bools);
    mix(req->idvs_vary_fau_offset_words);
    mix(req->idvs_meta_fau_offset_words);
    mix(req->idvs_frag_var_f16_mask);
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
    return h;
}

static bool spv_disk_cache_enabled() {
    const char *e = std::getenv("VULKEND_SPV_DISK_CACHE");
    if (e && e[0] != '\0') {
        return (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
    }
    const char *dir = std::getenv("VULKEND_SPV_CACHE_DIR");
    return (dir && dir[0] != '\0');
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
                                   uint64_t req_key_hash, std::vector<uint32_t> *out_words,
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
    if (!ifs.good() || hdr.magic != kSpvDiskMagic || hdr.abi_version != kSpvDiskAbiVersion ||
        hdr.stage != static_cast<uint32_t>(req->stage) || hdr.req_key_hash != req_key_hash ||
        hdr.code_hash != req->code_hash || hdr.sec_hash != sec_hash ||
        hdr.word_count == 0u || hdr.word_count > (16u * 1024u * 1024u)) {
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
    return true;
}

static void save_spv_to_disk(const vulkend_shader_request_t *req, uint64_t sec_hash,
                             uint64_t req_key_hash, const vulkend_spirv_output_t &spv) {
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
    hdr.flags = (spv.uses_bda ? 1u : 0u) |
                (spv.uses_wls ? 2u : 0u) |
                (spv.uses_discard ? 4u : 0u) |
                (spv.writes_frag_depth ? 8u : 0u);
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

void ShaderCache::stop_prelift_workers() {
    {
        std::lock_guard<std::mutex> plk(prelift_mu_);
        prelift_stop_ = true;
        prelift_q_.clear();
    }
    prelift_cv_.notify_all();
    for (auto &t : prelift_threads_) {
        if (t.joinable()) t.join();
    }
    prelift_threads_.clear();
    {
        std::lock_guard<std::mutex> plk(prelift_mu_);
        prelifted_spirv_.clear();
        prelift_started_ = false;
        prelift_stop_ = false;
    }
}

void ShaderCache::prelift_worker_loop() {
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
        if (try_load_spv_from_disk(&job.req, job.sec_hash, job.disk_req_hash,
                                   &disk_words, &disk_meta)) {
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
                save_spv_to_disk(&job.req, job.sec_hash, job.disk_req_hash, tmp);
                PreliftedSpirv entry{};
                entry.words.assign(tmp.words, tmp.words + tmp.word_count);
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
}

bool ShaderCache::prelift_async(const vulkend_shader_request_t *req) {
    if (!req || !req->code || req->code_bytes == 0u || req->code_hash == 0u) return false;
    std::string prov_name;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (providers_.empty()) return false;
        if (providers_[0].ops.name) prov_name = providers_[0].ops.name;
    }
    const bool has_sec = (req->secondary_code != nullptr && req->secondary_bytes > 0u);
    const uint64_t sec_hash = has_sec ? vulkend_hash_code(req->secondary_code, req->secondary_bytes) : 0u;
    const uint64_t disk_req_hash = hash_shader_request(req, sec_hash, prov_name.c_str());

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
        const uint64_t disk_req_hash = hash_shader_request(req, sec_hash, prov_name);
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
        const bool disk_hit = prelift_hit || try_load_spv_from_disk(req, sec_hash, disk_req_hash,
                                                                    &local_spirv, &spirv_out);
        if (!disk_hit) for (const auto &prov : providers_) {
            if (!prov.ops.translate_to_spirv) continue;
            vulkend_spirv_output_t tmp{};
            int rc = prov.ops.translate_to_spirv(prov.ctx, req, &tmp);
            if (tmp.illegal_encoding || tmp.status == VULKEND_TRANSLATE_ERR_ILLEGAL_ENC) {
                if (out_illegal_encoding) *out_illegal_encoding = true;
                if (const char *dbg_e = std::getenv("PANTHOR_EXEC_DEBUG")) {
                if (std::atoi(dbg_e) > 0) {
                    std::fprintf(stderr, "[vulkend:cache] TRANSLATE_FAIL prov=%s stage=%u rc=%d status=%d unsupported_op=0x%x fault_pc=0x%x\n",
                                 prov.ops.name ? prov.ops.name : "?",
                                 static_cast<unsigned>(req->stage), rc,
                                 static_cast<int>(tmp.status),
                                 tmp.unsupported_opcode, tmp.fault_pc_offset);
                }
            }
            if (prov.ops.free_spirv) prov.ops.free_spirv(prov.ctx, &tmp);
                if (neg_cache_.size() >= 2048u) neg_cache_.clear();
                neg_cache_[neg_key] = true;
                return false;
            }
            if (rc == 0 && tmp.status == VULKEND_TRANSLATE_OK && tmp.words && tmp.word_count > 0) {
                spirv_out = tmp;
                used_provider = &prov;
                save_spv_to_disk(req, sec_hash, disk_req_hash, spirv_out);
                break;
            }
            if (const char *dbg_e = std::getenv("PANTHOR_EXEC_DEBUG"); dbg_e && std::atoi(dbg_e) > 0) {
                std::fprintf(stderr, "[vulkend:cache] TRANSLATE_FAIL prov=%s stage=%u rc=%d status=%d unsupported_op=0x%x fault_pc=0x%x\n",
                             prov.ops.name ? prov.ops.name : "?",
                             static_cast<unsigned>(req->stage), rc,
                             static_cast<int>(tmp.status),
                             tmp.unsupported_opcode, tmp.fault_pc_offset);
            }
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
                                        bool *out_illegal_encoding) {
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

    VkPipelineShaderStageCreateInfo stage_ci{};
    stage_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_ci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_ci.module = mod;
    stage_ci.pName = "main";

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
    const uint64_t disk_req_hash = hash_shader_request(fs_req, sec_hash, prov_name);
    std::vector<uint32_t> disk_words;
    vulkend_spirv_output_t disk_meta{};
    if (try_load_spv_from_disk(fs_req, sec_hash, disk_req_hash, &disk_words, &disk_meta)) {
        has_ia = spirv_has_input_attachment_cap(disk_words.data(), disk_words.size());
    } else {
        for (const auto &p : providers_) {
            if (!p.ops.translate_to_spirv) continue;
            vulkend_spirv_output_t spirv_out{};
            int rc = p.ops.translate_to_spirv(p.ctx, fs_req, &spirv_out);
            if (rc == 0 && spirv_out.words && spirv_out.word_count > 0) {
                has_ia = spirv_has_input_attachment_cap(spirv_out.words, spirv_out.word_count);
                if (spirv_out.status == VULKEND_TRANSLATE_OK) {
                    save_spv_to_disk(fs_req, sec_hash, disk_req_hash, spirv_out);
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
    if (!resolve_shader_module(vs_req, &vs_mod, nullptr, out_illegal_encoding)) {
        return false;
    }
    if (!resolve_shader_module(fs_req, &fs_mod, nullptr, out_illegal_encoding)) {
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

    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult vr = vk_->create_graphics_pipelines(dev_, pipe_cache_, 1, &pipe_ci, nullptr, &pipe);
    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        vk_->destroy_shader_module(dev_, vs_mod, nullptr);
        vk_->destroy_shader_module(dev_, fs_mod, nullptr);
        return false;
    }

    CachedGraphicsPso pso{vs_mod, fs_mod, pipe};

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

} // namespace vulkend::rt

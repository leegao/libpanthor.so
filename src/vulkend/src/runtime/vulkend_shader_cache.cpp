#include <cstdio>
#include <cstdlib>
#include "vulkend_runtime_internal.h"

#include <algorithm>
#include <cstring>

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

void ShaderCache::destroy() {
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
        for (const auto &prov : providers_) {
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
    for (const auto &p : providers_) {
        if (!p.ops.translate_to_spirv) continue;
        vulkend_spirv_output_t spirv_out{};
        int rc = p.ops.translate_to_spirv(p.ctx, fs_req, &spirv_out);
        if (rc == 0 && spirv_out.words && spirv_out.word_count > 0) {
            has_ia = spirv_has_input_attachment_cap(spirv_out.words, spirv_out.word_count);
            if (p.ops.free_spirv) {
                p.ops.free_spirv(p.ctx, &spirv_out);
            }
            break;
        }
        if (spirv_out.words && p.ops.free_spirv) {
            p.ops.free_spirv(p.ctx, &spirv_out);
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

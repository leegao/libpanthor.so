#include "vulkend_runtime_internal.h"

#include <algorithm>
#include <cstring>

namespace vulkend::rt {

void ShaderCache::init(const VkDispatch *vk, VkDevice dev, VkPipelineCache pipe_cache,
                       VkPipelineLayout compute_layout, size_t max_entries) {
    std::lock_guard<std::mutex> lock(mu_);
    vk_ = vk;
    dev_ = dev;
    pipe_cache_ = pipe_cache;
    compute_layout_ = compute_layout;
    max_entries_ = max_entries ? max_entries : 256u;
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
    }
    psos_.clear();
    lru_.clear();
    providers_.clear();
    spirv_overrides_.clear();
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
}

void ShaderCache::add_spirv_override(uint64_t code_hash, const uint32_t *words, size_t word_count) {
    if (!words || word_count == 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    spirv_overrides_[code_hash].assign(words, words + word_count);
}

bool ShaderCache::find_spirv_override(uint64_t code_hash, std::vector<uint32_t> *out_words) const {
    if (!out_words) return false;
    auto it = spirv_overrides_.find(code_hash);
    if (it == spirv_overrides_.end()) return false;
    *out_words = it->second;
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

    std::vector<uint32_t> local_spirv;
    vulkend_spirv_output_t spirv_out{};
    const RegisteredProvider *used_provider = nullptr;

    auto ov_it = spirv_overrides_.find(req->code_hash);
    if (ov_it != spirv_overrides_.end()) {
        local_spirv = ov_it->second;
        spirv_out.words = local_spirv.data();
        spirv_out.word_count = local_spirv.size();
        spirv_out.used_fau_words = req->fau_word_count;
        spirv_out.used_ssbo_mask = 0xFFFFFFFFu;
    } else {
        for (const auto &prov : providers_) {
            if (!prov.ops.translate_to_spirv) continue;
            vulkend_spirv_output_t tmp{};
            int rc = prov.ops.translate_to_spirv(prov.ctx, req, &tmp);
            if (tmp.illegal_encoding) {
                if (out_illegal_encoding) *out_illegal_encoding = true;
                if (prov.ops.free_spirv) prov.ops.free_spirv(prov.ctx, &tmp);
                return false;
            }
            if (rc == 0 && tmp.words && tmp.word_count > 0) {
                spirv_out = tmp;
                used_provider = &prov;
                break;
            }
            if (prov.ops.free_spirv) prov.ops.free_spirv(prov.ctx, &tmp);
        }
    }

    if (!spirv_out.words || spirv_out.word_count == 0) {
        return false;
    }

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = spirv_out.word_count * sizeof(uint32_t);
    sm_ci.pCode = spirv_out.words;

    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult vr = vk_->create_shader_module(dev_, &sm_ci, nullptr, &mod);

    CachedComputePso pso{};
    pso.used_fau_words = spirv_out.used_fau_words;
    pso.used_ssbo_mask = spirv_out.used_ssbo_mask;
    pso.uses_bda = spirv_out.uses_bda;
    pso.uses_wls = spirv_out.uses_wls;

    if (used_provider && used_provider->ops.free_spirv) {
        used_provider->ops.free_spirv(used_provider->ctx, &spirv_out);
    }

    if (vr != VK_SUCCESS || mod == VK_NULL_HANDLE) {
        return false;
    }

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
    vr = vk_->create_compute_pipelines(dev_, pipe_cache_, 1, &pipe_ci, nullptr, &pipe);
    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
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

} // namespace vulkend::rt

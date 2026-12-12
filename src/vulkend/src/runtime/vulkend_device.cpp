#include "vulkend_runtime_internal.h"

#include <cstring>

struct vulkend_device {
    vulkend_config_t cfg = {};
    struct vulkend_mem *mem = nullptr;
    vulkend::rt::VulkanRuntime runtime;
    vulkend_stats_t stats = {};
};

static void on_fault_trampoline(const vulkend_fault_info_t *fault, void *user_data) {
    auto *dev = static_cast<struct vulkend_device *>(user_data);
    if (!dev) return;
    dev->stats.faults_raised++;
    if (dev->cfg.on_fault) {
        dev->cfg.on_fault(fault, dev->cfg.on_fault_user);
    }
}

extern "C" {

uint64_t vulkend_hash_code(const void *data, size_t len) {
    const auto *p = static_cast<const uint8_t *>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct vulkend_device *vulkend_device_create(const vulkend_config_t *cfg) {
    if (!cfg) return nullptr;
    auto *dev = new vulkend_device();
    dev->cfg = *cfg;
    dev->mem = vulkend_mem_create(&cfg->mem_ops, cfg->mem_ctx);
    if (!dev->mem) {
        delete dev;
        return nullptr;
    }
    vulkend_mem_set_fault_cb(dev->mem, on_fault_trampoline, dev);

    if (!dev->runtime.init(cfg, dev->mem)) {
        vulkend_mem_destroy(dev->mem);
        delete dev;
        return nullptr;
    }
    return dev;
}

void vulkend_device_destroy(struct vulkend_device *dev) {
    if (!dev) return;
    dev->runtime.destroy();
    vulkend_mem_destroy(dev->mem);
    delete dev;
}

int vulkend_register_shader_provider(struct vulkend_device *dev,
                                     const vulkend_shader_provider_ops_t *ops,
                                     void *ctx,
                                     int priority) {
    if (!dev || !ops) return -1;
    dev->runtime.shader_cache().add_provider(ops, ctx, priority);
    return 0;
}

int vulkend_register_spirv_override(struct vulkend_device *dev,
                                    uint64_t code_hash,
                                    const uint32_t *spirv_words,
                                    size_t spirv_word_count) {
    if (!dev || !spirv_words || spirv_word_count == 0) return -1;
    dev->runtime.shader_cache().add_spirv_override(code_hash, spirv_words, spirv_word_count);
    return 0;
}

int vulkend_exec_cs_compute(struct vulkend_device *dev,
                            uint32_t as_nr,
                            uint8_t opcode,
                            const uint32_t *regs,
                            uint32_t reg_count) {
    if (!dev || !regs) return -1;
    vulkend::gpu::DecodedComputeJob job{};
    if (!vulkend::gpu::decode_compute_job(dev->mem, dev->cfg.gpu_arch, as_nr, opcode,
                                           regs, reg_count, &job,
                                           on_fault_trampoline, dev)) {
        return -1;
    }
    if (job.is_indirect) {
        dev->stats.compute_indirect_dispatches++;
    } else {
        dev->stats.compute_dispatches++;
    }
    return dev->runtime.exec_compute(job, &dev->stats, on_fault_trampoline, dev) ? 0 : -1;
}

int vulkend_exec_graphics(struct vulkend_device *dev,
                          const vulkend_graphics_pass_t *pass) {
    if (!dev || !pass) return -1;
    bool ok = dev->runtime.exec_graphics(pass, &dev->stats, on_fault_trampoline, dev);
    if (ok) {
        dev->stats.graphics_draws++;
    }
    return ok ? 0 : -1;
}

int vulkend_on_flush_cache2(struct vulkend_device *dev, uint32_t flush_flags) {
    if (!dev) return -1;
    return dev->runtime.flush_cache2(flush_flags, &dev->stats);
}

int vulkend_on_sync_signal(struct vulkend_device *dev, uint32_t as_nr,
                           uint64_t sync_va, uint64_t value, bool is_64bit) {
    if (!dev) return -1;
    return dev->runtime.sync_signal(as_nr, sync_va, value, is_64bit, false, &dev->stats);
}

int vulkend_on_sync_add(struct vulkend_device *dev, uint32_t as_nr,
                        uint64_t sync_va, uint64_t delta, bool is_64bit) {
    if (!dev) return -1;
    return dev->runtime.sync_signal(as_nr, sync_va, delta, is_64bit, true, &dev->stats);
}

void vulkend_get_stats(const struct vulkend_device *dev, vulkend_stats_t *out_stats) {
    if (!dev || !out_stats) return;
    *out_stats = dev->stats;
}

struct vulkend_mem *vulkend_device_mem(struct vulkend_device *dev) {
    return dev ? dev->mem : nullptr;
}

} // extern "C"

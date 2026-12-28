#include "vulkend/vulkend.h"
#include "vulkend_runtime_internal.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void test_v186_compute_reject_reason_default() {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    vulkend::rt::VulkanRuntime rt;
    if (!rt.init(&cfg, nullptr)) {
        std::fprintf(stderr, "[test_vulkend_v186] SKIP: VulkanRuntime::init failed (no host Vulkan ICD)\n");
        return;
    }
    assert(rt.last_compute_reject_reason() == nullptr);
    vulkend_stats_t stats{};
    assert(rt.flush_pending(&stats) == 0);
    std::fprintf(stderr, "[test_vulkend_v186] PASS: test_v186_compute_reject_reason_default\n");
}

static void test_v186_tight_arena_device_flush() {
    setenv("PANTHOR_VULKEND_ARENA_MB", "4", 1);
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    unsetenv("PANTHOR_VULKEND_ARENA_MB");
    if (!dev) {
        std::fprintf(stderr, "[test_vulkend_v186] SKIP: vulkend_device_create failed\n");
        return;
    }
    int frc = vulkend_flush_pending(dev);
    assert(frc == 0);
    vulkend_device_destroy(dev);
    std::fprintf(stderr, "[test_vulkend_v186] PASS: test_v186_tight_arena_device_flush\n");
}

int main() {
    test_v186_compute_reject_reason_default();
    test_v186_tight_arena_device_flush();
    return 0;
}

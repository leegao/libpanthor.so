/**
 * Checkpoint v160 regression test:
 *   1. P9.1 unlocked flush semaphore signaling & waiting: directly verifies that
 *      flush_batch_locked(..., allow_unlock_exec=true) under VULKEND_EXEC_LOCK_SPLIT=1
 *      wires BOTH pending_present_wait_sem_ and pending_present_signal_sem_ into
 *      vkQueueSubmit and clears both before unlocking exec_mu_.
 *      On v159, flush_batch_locked's exec_lock_split branch silently dropped both
 *      semaphores, causing vkQueuePresentKHR (and our consumer submit + fence wait)
 *      to time out / deadlock forever on Frame 1.
 *   2. Verifies multiple consecutive unlocked present flushes complete without
 *      deadlock or timeout (simulating multi-frame Path B rendering).
 */
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend_runtime_internal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace vulkend::rt {

struct VulkendV160TestAccess {
    static void run_unlocked_flush_present_semaphore_test() {
        setenv("VULKEND_EXEC_LOCK_SPLIT", "1", 1);

        vulkend_mem_ops_t mops{};
        mops.lookup_page = [](void *, uint32_t, uint64_t, vulkend_page_info_t *) -> bool {
            return false;
        };
        struct vulkend_mem *mem = vulkend_mem_create(&mops, nullptr);
        CHECK(mem != nullptr);

        {
        vulkend_config_t cfg{};
        cfg.gpu_arch = 11u;
        cfg.gpu_id = 0xB8A20000u;
        cfg.mode = VULKEND_MODE_VULKAN_ONLY;
        cfg.enable_async_batching = true;
        auto rt_ptr = std::make_unique<VulkanRuntime>();
        VulkanRuntime &rt = *rt_ptr;
        CHECK(rt.init(&cfg, mem));
        CHECK(rt.env_.exec_lock_split);
        CHECK(rt.has_timeline_sem_ && rt.timeline_sem_ != VK_NULL_HANDLE);
        CHECK(rt.max_inflight_ > 1u);

        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkSemaphore acq_sem = VK_NULL_HANDLE;
        VkSemaphore pres_sem = VK_NULL_HANDLE;
        VkFence done_fence = VK_NULL_HANDLE;
        CHECK(rt.vk_.create_semaphore(rt.device_, &sci, nullptr, &acq_sem) == VK_SUCCESS);
        CHECK(rt.vk_.create_semaphore(rt.device_, &sci, nullptr, &pres_sem) == VK_SUCCESS);
        CHECK(rt.vk_.create_fence(rt.device_, &fci, nullptr, &done_fence) == VK_SUCCESS);

        for (int iter = 0; iter < 4; ++iter) {
            /* 1. Signal acq_sem (simulating vkAcquireNextImageKHR). */
            {
                VkSubmitInfo sig_si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                sig_si.signalSemaphoreCount = 1u;
                sig_si.pSignalSemaphores = &acq_sem;
                std::lock_guard<std::mutex> qlk(rt.queue_mu_);
                CHECK(rt.vk_.queue_submit(rt.queue_, 1u, &sig_si, VK_NULL_HANDLE) == VK_SUCCESS);
            }

            /* 2. Open a batch, set BOTH pending_present_wait_sem_ and
             *    pending_present_signal_sem_, and flush with allow_unlock_exec=true. */
            const uint64_t splits_before = rt.prof_totals_.exec_lock_splits;
            {
                std::unique_lock<std::mutex> lk(rt.exec_mu_);
                CHECK(rt.ensure_batch_open_locked());
                rt.pending_present_wait_sem_ = acq_sem;
                rt.pending_present_signal_sem_ = pres_sem;
                const bool ok = rt.flush_batch_locked(
                    nullptr, /*flush_surfaces=*/false, /*wait_gpu=*/false, nullptr,
                    FlushReason::kPresent, /*allow_unlock_exec=*/true);
                CHECK(ok);
                /* Both semaphores MUST have been consumed and cleared under exec_mu_. */
                CHECK(rt.pending_present_wait_sem_ == VK_NULL_HANDLE);
                CHECK(rt.pending_present_signal_sem_ == VK_NULL_HANDLE);
                /* Confirm we actually took the allow_unlock_exec && exec_lock_split path! */
                CHECK(rt.prof_totals_.exec_lock_splits == splits_before + 1u);
            }

            /* 3. Consume pres_sem (simulating vkQueuePresentKHR waiting on pres_sem)
             *    and wait on done_fence with a finite timeout (2s).
             *    On v159, pres_sem was never signaled -> VK_TIMEOUT / deadlock! */
            CHECK(rt.vk_.reset_fences(rt.device_, 1u, &done_fence) == VK_SUCCESS);
            {
                const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
                VkSubmitInfo cons_si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                cons_si.waitSemaphoreCount = 1u;
                cons_si.pWaitSemaphores = &pres_sem;
                cons_si.pWaitDstStageMask = &wait_stage;
                std::lock_guard<std::mutex> qlk(rt.queue_mu_);
                CHECK(rt.vk_.queue_submit(rt.queue_, 1u, &cons_si, done_fence) == VK_SUCCESS);
            }
            const VkResult wr = rt.vk_.wait_for_fences(
                rt.device_, 1u, &done_fence, VK_TRUE, 2000000000ULL /* 2s */);
            CHECK(wr == VK_SUCCESS);
        }

        if (rt.vk_.queue_wait_idle) {
            std::lock_guard<std::mutex> qlk(rt.queue_mu_);
            rt.vk_.queue_wait_idle(rt.queue_);
        }
        rt.vk_.destroy_fence(rt.device_, done_fence, nullptr);
        rt.vk_.destroy_semaphore(rt.device_, pres_sem, nullptr);
        rt.vk_.destroy_semaphore(rt.device_, acq_sem, nullptr);
        }
        vulkend_mem_destroy(mem);
        unsetenv("VULKEND_EXEC_LOCK_SPLIT");
        std::printf("PASS: test_vulkend_v160 unlocked flush present semaphore wait+signal (4 iters)\n");
    }
};

} // namespace vulkend::rt

int main() {
    vulkend::rt::VulkendV160TestAccess::run_unlocked_flush_present_semaphore_test();
    std::printf("ALL v160 VULKEND TESTS PASSED\n");
    return 0;
}

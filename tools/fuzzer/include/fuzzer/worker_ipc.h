#pragma once

#include "fuzzer/oracle_runner.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace panthor::fuzzer {

struct WorkerPoolConfig {
    uint32_t num_workers = 1;
    uint32_t case_timeout_ms = 2000;
    bool init_vulkan = true;
};

/**
 * Fork-server supervisor with POSIX shared-memory IPC and per-case wall-clock
 * watchdogs. Isolates worker crashes (SIGSEGV/SIGABRT/SIGFPE) and hangs to the
 * single offending seed, respawns the dead worker in <15 ms, and continues.
 */
class WorkerPool {
public:
    explicit WorkerPool(WorkerPoolConfig cfg);
    ~WorkerPool();
    WorkerPool(const WorkerPool &) = delete;
    WorkerPool &operator=(const WorkerPool &) = delete;

    bool start(std::string &out_err);
    void stop();

    /** Executes a single case on worker `worker_idx` with crash/hang isolation. */
    OracleResult run_on_worker(uint32_t worker_idx, const FuzzCase &fc);

    /** Executes a batch of cases across all workers, invoking `on_result` for each. */
    void run_batch(const std::vector<FuzzCase> &cases,
                   const std::function<void(size_t idx, const FuzzCase &, const OracleResult &)> &on_result);

    uint64_t respawn_count() const noexcept { return respawn_count_; }

private:
    struct WorkerSlot;
    bool spawn_worker(WorkerSlot &slot, std::string &out_err);
    void kill_worker(WorkerSlot &slot);

    WorkerPoolConfig cfg_;
    std::vector<WorkerSlot *> slots_;
    uint64_t respawn_count_ = 0;
};

}  // namespace panthor::fuzzer

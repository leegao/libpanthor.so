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
 * watchdogs. Runs all `num_workers` child processes concurrently via a
 * non-blocking `poll()` dispatch loop, isolating crashes (SIGSEGV/SIGABRT/SIGFPE)
 * and hangs to the single offending seed and respawning dead workers.
 */
class WorkerPool {
public:
    explicit WorkerPool(WorkerPoolConfig cfg);
    ~WorkerPool();
    WorkerPool(const WorkerPool &) = delete;
    WorkerPool &operator=(const WorkerPool &) = delete;

    bool start(std::string &out_err);
    void stop();

    /** Executes a single case synchronously on worker `worker_idx` with crash/hang isolation. */
    OracleResult run_on_worker(uint32_t worker_idx, const FuzzCase &fc);

    /**
     * Executes `cases` concurrently across all `num_workers` workers using a
     * non-blocking `poll()` dispatch loop, invoking `on_result` as each completes.
     */
    void run_batch(const std::vector<FuzzCase> &cases,
                   const std::function<void(size_t idx, const FuzzCase &, const OracleResult &)> &on_result);

    /**
     * Executes `total_cases` dynamically generated cases concurrently across all
     * `num_workers` workers. `make_case(idx)` is called on the supervisor thread
     * whenever a worker becomes idle (so coverage-guided queues see completed
     * results before generating the next case).
     */
    void run_stream(size_t total_cases,
                    const std::function<FuzzCase(size_t idx)> &make_case,
                    const std::function<void(size_t idx, const FuzzCase &, const OracleResult &)> &on_result);

    uint64_t respawn_count() const noexcept { return respawn_count_; }

private:
    struct WorkerSlot;
    bool spawn_worker(WorkerSlot &slot, std::string &out_err);
    void kill_worker(WorkerSlot &slot);
    bool submit_case(WorkerSlot &slot, const FuzzCase &fc);
    OracleResult collect_result(WorkerSlot &slot, bool timed_out, bool read_ok, uint8_t done_byte);

    WorkerPoolConfig cfg_;
    std::vector<WorkerSlot *> slots_;
    uint64_t respawn_count_ = 0;
};

}  // namespace panthor::fuzzer

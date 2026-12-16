#include "fuzzer/worker_ipc.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <poll.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace panthor::fuzzer {

namespace {

constexpr size_t kMaxValhallWords = 4096;
constexpr size_t kMaxSecondaryWords = 2048;
constexpr size_t kMaxBlendWords = 256;
constexpr size_t kMaxFauWords = 256;
constexpr size_t kMaxSpvWords = 65536;
constexpr size_t kMaxDetailLen = 512;
constexpr size_t kMaxSsbos = 4;
constexpr size_t kMaxSsboBytes = 4096;

struct SharedIpcBuf {
    // Request payload
    uint64_t seed_id;
    uint8_t lane;
    uint8_t gpu_arch;
    uint8_t stage;
    uint8_t execute_lockstep;
    uint8_t validate_spirv;
    uint8_t inject_fault;
    uint8_t compare_mode;
    uint8_t exec_path;
    uint8_t enable_depth_attachment;
    uint32_t wg_size[3];
    uint32_t wg_count[3];
    uint32_t word_count;
    uint32_t secondary_word_count;
    uint32_t blend_word_count;
    uint32_t fau_count;
    uint32_t ssbo_count;
    uint64_t valhall_words[kMaxValhallWords];
    uint64_t secondary_words[kMaxSecondaryWords];
    uint64_t blend_words[kMaxBlendWords];
    uint32_t initial_regs[64];
    uint32_t fau_words[kMaxFauWords];
    uint64_t ssbo_vas[kMaxSsbos];
    uint32_t ssbo_sizes[kMaxSsbos];
    uint8_t ssbo_data[kMaxSsbos][kMaxSsboBytes];

    // Response payload
    uint8_t status;
    uint16_t failing_opcode;
    uint16_t structurizer_flags;
    uint32_t failing_pc;
    uint32_t diff_reg;
    uint32_t nterp_val;
    uint32_t vulkend_val;
    uint32_t detail_len;
    char detail[kMaxDetailLen];
    uint32_t spv_word_count;
    uint32_t spv_words[kMaxSpvWords];
    uint8_t spec_bits[CoverageMap::kSpecBytes];
    uint8_t mod_table[CoverageMap::kModTableBytes];
    uint8_t spv_op_bits[CoverageMap::kSpvOpBytes];
    uint8_t edge_bits[CoverageMap::kEdgeBytes];
};

bool write_all(int fd, const void *buf, size_t n) {
    const auto *p = static_cast<const uint8_t *>(buf);
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::write(fd, p + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += static_cast<size_t>(w);
    }
    return true;
}

bool read_byte_with_timeout(int fd, uint8_t &out, int timeout_ms, bool &timed_out) {
    timed_out = false;
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    for (;;) {
        const int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) {
            timed_out = true;
            return false;
        }
        const ssize_t r = ::read(fd, &out, 1);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        return r == 1;
    }
}

void worker_loop(SharedIpcBuf *shm, int req_fd, int resp_fd, bool init_vulkan) {
    OracleNterp nterp{};
    OracleV2s v2s{};
    if (init_vulkan) {
        std::string err;
        if (!v2s.init(err)) {
            std::fprintf(stderr, "worker Vulkan init failed: %s\n", err.c_str());
            const uint8_t fail_byte = 0x00u;
            write_all(resp_fd, &fail_byte, 1);
            ::_exit(1);
        }
    }

    const uint8_t ready_byte = 0xAAu;
    if (!write_all(resp_fd, &ready_byte, 1)) {
        ::_exit(1);
    }

    for (;;) {
        uint8_t cmd = 0;
        const ssize_t r = ::read(req_fd, &cmd, 1);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            break;
        }
        if (cmd == 0xFFu) break;

        FuzzCase fc{};
        fc.seed_id = shm->seed_id;
        fc.lane = static_cast<FuzzLane>(shm->lane);
        fc.gpu_arch = shm->gpu_arch;
        fc.stage = static_cast<ShaderStage>(shm->stage);
        fc.execute_lockstep = (shm->execute_lockstep != 0);
        fc.validate_spirv = (shm->validate_spirv != 0);
        fc.inject_fault = static_cast<FaultInjection>(shm->inject_fault);
        fc.compare_mode = static_cast<CompareMode>(shm->compare_mode);
        fc.exec_path = static_cast<V2sExecPath>(shm->exec_path);
        fc.enable_depth_attachment = shm->enable_depth_attachment != 0;
        for (int k = 0; k < 3; ++k) {
            fc.wg_size[k] = shm->wg_size[k];
            fc.wg_count[k] = shm->wg_count[k];
        }
        const uint32_t nw = std::min<uint32_t>(shm->word_count, kMaxValhallWords);
        fc.valhall_words.assign(shm->valhall_words, shm->valhall_words + nw);
        const uint32_t nsec = std::min<uint32_t>(shm->secondary_word_count, kMaxSecondaryWords);
        fc.secondary_words.assign(shm->secondary_words, shm->secondary_words + nsec);
        const uint32_t nbld = std::min<uint32_t>(shm->blend_word_count, kMaxBlendWords);
        fc.blend_words.assign(shm->blend_words, shm->blend_words + nbld);
        std::memcpy(fc.initial_regs.data(), shm->initial_regs, sizeof(shm->initial_regs));
        const uint32_t nf = std::min<uint32_t>(shm->fau_count, kMaxFauWords);
        fc.fau_words.assign(shm->fau_words, shm->fau_words + nf);
        const uint32_t ns = std::min<uint32_t>(shm->ssbo_count, kMaxSsbos);
        fc.ssbo_snapshots.resize(ns);
        for (uint32_t s = 0; s < ns; ++s) {
            fc.ssbo_snapshots[s].guest_va = shm->ssbo_vas[s];
            const uint32_t sz = std::min<uint32_t>(shm->ssbo_sizes[s], kMaxSsboBytes);
            fc.ssbo_snapshots[s].data.assign(shm->ssbo_data[s], shm->ssbo_data[s] + sz);
        }

        const OracleResult res = v2s.run_case(fc, nterp);

        shm->status = static_cast<uint8_t>(res.status);
        shm->failing_opcode = res.failing_opcode;
        shm->structurizer_flags = res.coverage.structurizer_flags;
        shm->failing_pc = res.failing_pc;
        shm->diff_reg = res.diff_reg;
        shm->nterp_val = res.nterp_val;
        shm->vulkend_val = res.vulkend_val;
        const uint32_t dlen = static_cast<uint32_t>(
            std::min<size_t>(res.detail.size(), kMaxDetailLen - 1u));
        shm->detail_len = dlen;
        if (dlen) std::memcpy(shm->detail, res.detail.data(), dlen);
        shm->detail[dlen] = '\0';
        const uint32_t spvn = static_cast<uint32_t>(
            std::min<size_t>(res.translated_spv.size(), kMaxSpvWords));
        shm->spv_word_count = spvn;
        if (spvn) std::memcpy(shm->spv_words, res.translated_spv.data(), spvn * sizeof(uint32_t));
        std::memcpy(shm->spec_bits, res.coverage.spec_bits.data(), CoverageMap::kSpecBytes);
        std::memcpy(shm->mod_table, res.coverage.mod_table.data(), CoverageMap::kModTableBytes);
        std::memcpy(shm->spv_op_bits, res.coverage.spv_op_bits.data(), CoverageMap::kSpvOpBytes);
        std::memcpy(shm->edge_bits, res.coverage.edge_bits.data(), CoverageMap::kEdgeBytes);

        const uint8_t done = 0x55u;
        if (!write_all(resp_fd, &done, 1)) break;
    }

    v2s.shutdown();
    ::_exit(0);
}

}  // namespace

struct WorkerPool::WorkerSlot {
    SharedIpcBuf *shm = nullptr;
    pid_t pid = -1;
    int req_write_fd = -1;
    int resp_read_fd = -1;
    bool busy = false;
    size_t inflight_idx = 0;
    FuzzCase inflight_case{};
    std::chrono::steady_clock::time_point deadline{};
};

WorkerPool::WorkerPool(WorkerPoolConfig cfg) : cfg_(cfg) {
    if (cfg_.num_workers == 0) cfg_.num_workers = 1;
}

WorkerPool::~WorkerPool() {
    stop();
}

bool WorkerPool::spawn_worker(WorkerSlot &slot, std::string &out_err) {
    if (!slot.shm) {
        void *mem = ::mmap(nullptr, sizeof(SharedIpcBuf), PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) {
            out_err = "mmap(MAP_SHARED|MAP_ANONYMOUS) failed";
            return false;
        }
        slot.shm = static_cast<SharedIpcBuf *>(mem);
    }

    int req_pipe[2] = {-1, -1};
    int resp_pipe[2] = {-1, -1};
    if (::pipe(req_pipe) != 0 || ::pipe(resp_pipe) != 0) {
        if (req_pipe[0] >= 0) { ::close(req_pipe[0]); ::close(req_pipe[1]); }
        if (resp_pipe[0] >= 0) { ::close(resp_pipe[0]); ::close(resp_pipe[1]); }
        out_err = "pipe() failed";
        return false;
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(req_pipe[0]); ::close(req_pipe[1]);
        ::close(resp_pipe[0]); ::close(resp_pipe[1]);
        out_err = "fork() failed";
        return false;
    }
    if (pid == 0) {
        // Close parent-side FDs from all previously spawned workers so children
        // never hold open pipe references to sibling slots.
        for (WorkerSlot *other : slots_) {
            if (!other) continue;
            if (other->req_write_fd >= 0) ::close(other->req_write_fd);
            if (other->resp_read_fd >= 0) ::close(other->resp_read_fd);
        }
        ::close(req_pipe[1]);
        ::close(resp_pipe[0]);
        worker_loop(slot.shm, req_pipe[0], resp_pipe[1], cfg_.init_vulkan);
        ::_exit(0);
    }

    ::close(req_pipe[0]);
    ::close(resp_pipe[1]);
    slot.pid = pid;
    slot.req_write_fd = req_pipe[1];
    slot.resp_read_fd = resp_pipe[0];
    slot.busy = false;

    uint8_t ready = 0;
    bool timed_out = false;
    if (!read_byte_with_timeout(slot.resp_read_fd, ready, 10000, timed_out) || ready != 0xAAu) {
        kill_worker(slot);
        out_err = timed_out ? "worker startup timeout" : "worker failed during init";
        return false;
    }
    return true;
}

void WorkerPool::kill_worker(WorkerSlot &slot) {
    if (slot.req_write_fd >= 0) {
        ::close(slot.req_write_fd);
        slot.req_write_fd = -1;
    }
    if (slot.resp_read_fd >= 0) {
        ::close(slot.resp_read_fd);
        slot.resp_read_fd = -1;
    }
    if (slot.pid > 0) {
        ::kill(slot.pid, SIGKILL);
        int st = 0;
        while (::waitpid(slot.pid, &st, 0) < 0 && errno == EINTR) {}
        slot.pid = -1;
    }
    slot.busy = false;
}

bool WorkerPool::start(std::string &out_err) {
    stop();
    slots_.reserve(cfg_.num_workers);
    for (uint32_t i = 0; i < cfg_.num_workers; ++i) {
        auto *slot = new WorkerSlot();
        if (!spawn_worker(*slot, out_err)) {
            if (slot->shm) ::munmap(slot->shm, sizeof(SharedIpcBuf));
            delete slot;
            stop();
            return false;
        }
        slots_.push_back(slot);
    }
    return true;
}

void WorkerPool::stop() {
    for (WorkerSlot *slot : slots_) {
        if (!slot) continue;
        if (slot->req_write_fd >= 0) {
            const uint8_t quit = 0xFFu;
            (void)write_all(slot->req_write_fd, &quit, 1);
            ::close(slot->req_write_fd);
            slot->req_write_fd = -1;
        }
        if (slot->resp_read_fd >= 0) {
            ::close(slot->resp_read_fd);
            slot->resp_read_fd = -1;
        }
        if (slot->pid > 0) {
            int st = 0;
            while (::waitpid(slot->pid, &st, 0) < 0 && errno == EINTR) {}
            slot->pid = -1;
        }
        if (slot->shm) {
            ::munmap(slot->shm, sizeof(SharedIpcBuf));
            slot->shm = nullptr;
        }
        delete slot;
    }
    slots_.clear();
}

bool WorkerPool::submit_case(WorkerSlot &slot, const FuzzCase &fc) {
    if (slot.pid <= 0) {
        std::string err;
        if (!spawn_worker(slot, err)) return false;
    }

    SharedIpcBuf *shm = slot.shm;
    shm->seed_id = fc.seed_id;
    shm->lane = static_cast<uint8_t>(fc.lane);
    shm->gpu_arch = fc.gpu_arch;
    shm->stage = static_cast<uint8_t>(fc.stage);
    shm->execute_lockstep = fc.execute_lockstep ? 1u : 0u;
    shm->validate_spirv = fc.validate_spirv ? 1u : 0u;
    shm->inject_fault = static_cast<uint8_t>(fc.inject_fault);
    shm->compare_mode = static_cast<uint8_t>(fc.compare_mode);
    shm->exec_path = static_cast<uint8_t>(fc.exec_path);
    shm->enable_depth_attachment = fc.enable_depth_attachment ? 1u : 0u;
    for (int k = 0; k < 3; ++k) {
        shm->wg_size[k] = fc.wg_size[k];
        shm->wg_count[k] = fc.wg_count[k];
    }
    const uint32_t nw = static_cast<uint32_t>(
        std::min<size_t>(fc.valhall_words.size(), kMaxValhallWords));
    shm->word_count = nw;
    if (nw) std::memcpy(shm->valhall_words, fc.valhall_words.data(), nw * sizeof(uint64_t));
    const uint32_t nsec = static_cast<uint32_t>(
        std::min<size_t>(fc.secondary_words.size(), kMaxSecondaryWords));
    shm->secondary_word_count = nsec;
    if (nsec) std::memcpy(shm->secondary_words, fc.secondary_words.data(), nsec * sizeof(uint64_t));
    const uint32_t nbld = static_cast<uint32_t>(
        std::min<size_t>(fc.blend_words.size(), kMaxBlendWords));
    shm->blend_word_count = nbld;
    if (nbld) std::memcpy(shm->blend_words, fc.blend_words.data(), nbld * sizeof(uint64_t));
    std::memcpy(shm->initial_regs, fc.initial_regs.data(), sizeof(shm->initial_regs));
    const uint32_t nf = static_cast<uint32_t>(
        std::min<size_t>(fc.fau_words.size(), kMaxFauWords));
    shm->fau_count = nf;
    if (nf) std::memcpy(shm->fau_words, fc.fau_words.data(), nf * sizeof(uint32_t));
    const uint32_t ns = static_cast<uint32_t>(
        std::min<size_t>(fc.ssbo_snapshots.size(), kMaxSsbos));
    shm->ssbo_count = ns;
    for (uint32_t s = 0; s < ns; ++s) {
        shm->ssbo_vas[s] = fc.ssbo_snapshots[s].guest_va;
        const uint32_t sz = static_cast<uint32_t>(
            std::min<size_t>(fc.ssbo_snapshots[s].data.size(), kMaxSsboBytes));
        shm->ssbo_sizes[s] = sz;
        if (sz) std::memcpy(shm->ssbo_data[s], fc.ssbo_snapshots[s].data.data(), sz);
    }

    const uint8_t go = 0x01u;
    if (!write_all(slot.req_write_fd, &go, 1)) {
        kill_worker(slot);
        ++respawn_count_;
        std::string err;
        (void)spawn_worker(slot, err);
        return false;
    }

    slot.busy = true;
    slot.deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(cfg_.case_timeout_ms);
    return true;
}

OracleResult WorkerPool::collect_result(WorkerSlot &slot, bool timed_out, bool read_ok,
                                        uint8_t done_byte) {
    OracleResult res{};
    slot.busy = false;

    if (!read_ok || done_byte != 0x55u) {
        if (timed_out) {
            kill_worker(slot);
            res.status = OracleStatus::WorkerTimeout;
            res.detail = "per-case watchdog timeout";
        } else {
            int st = 0;
            if (slot.pid > 0) {
                while (::waitpid(slot.pid, &st, 0) < 0 && errno == EINTR) {}
                slot.pid = -1;
            }
            if (slot.req_write_fd >= 0) { ::close(slot.req_write_fd); slot.req_write_fd = -1; }
            if (slot.resp_read_fd >= 0) { ::close(slot.resp_read_fd); slot.resp_read_fd = -1; }
            res.status = OracleStatus::WorkerCrash;
            if (WIFSIGNALED(st)) {
                res.signal_num = WTERMSIG(st);
                res.detail = "worker terminated by signal";
            } else {
                res.detail = "worker exited unexpectedly";
            }
        }
        ++respawn_count_;
        std::string err;
        (void)spawn_worker(slot, err);
        return res;
    }

    SharedIpcBuf *shm = slot.shm;
    res.status = static_cast<OracleStatus>(shm->status);
    res.failing_opcode = shm->failing_opcode;
    res.failing_pc = shm->failing_pc;
    res.diff_reg = shm->diff_reg;
    res.nterp_val = shm->nterp_val;
    res.vulkend_val = shm->vulkend_val;
    res.detail.assign(shm->detail, shm->detail_len);
    if (shm->spv_word_count > 0) {
        res.translated_spv.assign(shm->spv_words, shm->spv_words + shm->spv_word_count);
    }
    res.coverage.structurizer_flags = shm->structurizer_flags;
    std::memcpy(res.coverage.spec_bits.data(), shm->spec_bits, CoverageMap::kSpecBytes);
    std::memcpy(res.coverage.mod_table.data(), shm->mod_table, CoverageMap::kModTableBytes);
    std::memcpy(res.coverage.spv_op_bits.data(), shm->spv_op_bits, CoverageMap::kSpvOpBytes);
    std::memcpy(res.coverage.edge_bits.data(), shm->edge_bits, CoverageMap::kEdgeBytes);
    return res;
}

OracleResult WorkerPool::run_on_worker(uint32_t worker_idx, const FuzzCase &fc) {
    OracleResult res{};
    if (slots_.empty()) {
        res.status = OracleStatus::ExecError;
        res.detail = "worker pool not started";
        return res;
    }
    WorkerSlot &slot = *slots_[worker_idx % slots_.size()];
    if (!submit_case(slot, fc)) {
        res.status = OracleStatus::WorkerCrash;
        res.detail = "broken worker request pipe";
        return res;
    }

    uint8_t done = 0;
    bool timed_out = false;
    const bool ok = read_byte_with_timeout(slot.resp_read_fd, done,
                                           static_cast<int>(cfg_.case_timeout_ms), timed_out);
    return collect_result(slot, timed_out, ok, done);
}

void WorkerPool::run_stream(
    size_t total_cases,
    const std::function<FuzzCase(size_t idx)> &make_case,
    const std::function<void(size_t idx, const FuzzCase &, const OracleResult &)> &on_result) {
    if (slots_.empty() || total_cases == 0u) return;

    size_t next_submit = 0;
    size_t completed = 0;

    auto dispatch_idle_workers = [&]() {
        for (WorkerSlot *slot : slots_) {
            while (!slot->busy && next_submit < total_cases) {
                const size_t idx = next_submit++;
                slot->inflight_idx = idx;
                slot->inflight_case = make_case(idx);
                if (!submit_case(*slot, slot->inflight_case)) {
                    OracleResult err_res{};
                    err_res.status = OracleStatus::WorkerCrash;
                    err_res.detail = "broken worker request pipe";
                    if (on_result) on_result(idx, slot->inflight_case, err_res);
                    ++completed;
                }
            }
        }
    };

    dispatch_idle_workers();

    std::vector<struct pollfd> pfds;
    std::vector<WorkerSlot *> polled_slots;
    pfds.reserve(slots_.size());
    polled_slots.reserve(slots_.size());

    while (completed < total_cases) {
        pfds.clear();
        polled_slots.clear();
        const auto now = std::chrono::steady_clock::now();
        int min_wait_ms = static_cast<int>(cfg_.case_timeout_ms);

        for (WorkerSlot *slot : slots_) {
            if (!slot->busy) continue;
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                slot->deadline - now).count();
            if (rem <= 0) {
                min_wait_ms = 0;
            } else if (rem < min_wait_ms) {
                min_wait_ms = static_cast<int>(rem);
            }
            struct pollfd pfd{};
            pfd.fd = slot->resp_read_fd;
            pfd.events = POLLIN;
            pfds.push_back(pfd);
            polled_slots.push_back(slot);
        }

        if (pfds.empty()) {
            dispatch_idle_workers();
            if (completed >= total_cases) break;
            continue;
        }

        int pr = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), min_wait_ms);
        if (pr < 0 && errno == EINTR) continue;

        const auto after = std::chrono::steady_clock::now();
        for (size_t i = 0; i < pfds.size(); ++i) {
            WorkerSlot *slot = polled_slots[i];
            if (!slot->busy) continue;

            if (pfds[i].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
                uint8_t done = 0;
                ssize_t r = 0;
                do {
                    r = ::read(slot->resp_read_fd, &done, 1);
                } while (r < 0 && errno == EINTR);
                const OracleResult res = collect_result(*slot, false, r == 1, done);
                if (on_result) on_result(slot->inflight_idx, slot->inflight_case, res);
                ++completed;
            } else if (after >= slot->deadline) {
                const OracleResult res = collect_result(*slot, true, false, 0);
                if (on_result) on_result(slot->inflight_idx, slot->inflight_case, res);
                ++completed;
            }
        }

        dispatch_idle_workers();
    }
}

void WorkerPool::run_batch(
    const std::vector<FuzzCase> &cases,
    const std::function<void(size_t idx, const FuzzCase &, const OracleResult &)> &on_result) {
    run_stream(
        cases.size(),
        [&](size_t idx) -> FuzzCase { return cases[idx]; },
        on_result);
}

}  // namespace panthor::fuzzer

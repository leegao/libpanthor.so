#include "ir/spv_validate.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char **environ;

namespace v2s {

namespace {

bool is_executable_file(const std::filesystem::path &p) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec)) return false;
    return ::access(p.c_str(), X_OK) == 0;
}

void set_nonblocking(int fd) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }
}

void emit_diag(const vulkend_diagnostics_sink_t *sink,
               vulkend_diag_severity_t sev,
               uint32_t pc_bytes,
               const std::string &msg) {
    if (sink && sink->emit) {
        sink->emit(sink->user_data, sev, pc_bytes, msg.c_str());
    }
}

struct SpawnResult {
    bool spawned = false;
    int exit_code = -1;
    std::string stdout_text;
    std::string stderr_text;
};

/**
 * Spawns `exe_path` with `argv`, multiplexes non-blocking stdin writes and
 * stdout/stderr reads via poll() (avoiding pipe deadlocks on large modules),
 * and reaps the child without touching the filesystem.
 */
SpawnResult run_tool_with_stdin(const std::string &exe_path,
                                const std::vector<const char *> &argv,
                                const uint8_t *stdin_bytes,
                                size_t stdin_len) {
    SpawnResult res;
    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};

    if (::pipe(in_pipe) != 0) return res;
    if (::pipe(out_pipe) != 0) {
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        return res;
    }
    if (::pipe(err_pipe) != 0) {
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        return res;
    }

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, in_pipe[0], STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&actions, out_pipe[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, err_pipe[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, in_pipe[0]);
    posix_spawn_file_actions_addclose(&actions, in_pipe[1]);
    posix_spawn_file_actions_addclose(&actions, out_pipe[0]);
    posix_spawn_file_actions_addclose(&actions, out_pipe[1]);
    posix_spawn_file_actions_addclose(&actions, err_pipe[0]);
    posix_spawn_file_actions_addclose(&actions, err_pipe[1]);

    std::vector<char *> c_argv;
    c_argv.reserve(argv.size() + 1u);
    for (const char *a : argv) c_argv.push_back(const_cast<char *>(a));
    c_argv.push_back(nullptr);

    pid_t pid = -1;
    const int rc = ::posix_spawn(&pid, exe_path.c_str(), &actions, nullptr, c_argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);

    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    if (rc != 0) {
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(err_pipe[0]);
        return res;
    }
    res.spawned = true;

    int in_fd = in_pipe[1];
    int out_fd = out_pipe[0];
    int err_fd = err_pipe[0];
    set_nonblocking(in_fd);
    set_nonblocking(out_fd);
    set_nonblocking(err_fd);

    size_t written = 0u;
    if (stdin_len == 0u) {
        ::close(in_fd);
        in_fd = -1;
    }

    char buf[4096];
    while (in_fd >= 0 || out_fd >= 0 || err_fd >= 0) {
        struct pollfd fds[3];
        nfds_t nfds = 0;
        int in_idx = -1, out_idx = -1, err_idx = -1;
        if (in_fd >= 0) {
            in_idx = static_cast<int>(nfds);
            fds[nfds++] = {in_fd, POLLOUT, 0};
        }
        if (out_fd >= 0) {
            out_idx = static_cast<int>(nfds);
            fds[nfds++] = {out_fd, POLLIN, 0};
        }
        if (err_fd >= 0) {
            err_idx = static_cast<int>(nfds);
            fds[nfds++] = {err_fd, POLLIN, 0};
        }

        const int pr = ::poll(fds, nfds, 10000);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) break;

        if (in_idx >= 0 && (fds[in_idx].revents & (POLLOUT | POLLERR | POLLHUP))) {
            const ssize_t n = ::write(in_fd, stdin_bytes + written, stdin_len - written);
            if (n > 0) {
                written += static_cast<size_t>(n);
                if (written >= stdin_len) {
                    ::close(in_fd);
                    in_fd = -1;
                }
            } else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                ::close(in_fd);
                in_fd = -1;
            }
        }
        if (out_idx >= 0 && (fds[out_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            const ssize_t n = ::read(out_fd, buf, sizeof(buf));
            if (n > 0) {
                res.stdout_text.append(buf, static_cast<size_t>(n));
            } else if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                ::close(out_fd);
                out_fd = -1;
            }
        }
        if (err_idx >= 0 && (fds[err_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            const ssize_t n = ::read(err_fd, buf, sizeof(buf));
            if (n > 0) {
                res.stderr_text.append(buf, static_cast<size_t>(n));
            } else if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                ::close(err_fd);
                err_fd = -1;
            }
        }
    }

    if (in_fd >= 0) ::close(in_fd);
    if (out_fd >= 0) ::close(out_fd);
    if (err_fd >= 0) ::close(err_fd);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) break;
    }
    if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    } else {
        res.exit_code = -1;
    }
    return res;
}

}  // namespace

std::string find_spirv_tool(const char *tool_name) {
    namespace fs = std::filesystem;
    if (!tool_name || tool_name[0] == '\0') return {};

    if (const char *bin_dir = std::getenv("SPIRV_TOOLS_BIN_DIR"); bin_dir && bin_dir[0] != '\0') {
        fs::path cand = fs::path(bin_dir) / tool_name;
        if (is_executable_file(cand)) return cand.string();
    }

    {
        std::error_code ec;
        fs::path dir = fs::current_path(ec);
        for (int depth = 0; !ec && depth < 6 && !dir.empty(); ++depth) {
            fs::path cand = dir / "third_party" / "prebuilts" / "spirv-tools" / tool_name;
            if (is_executable_file(cand)) return cand.string();
            cand = dir / "third_party" / "prebuilts" / "spirv-tools" / "bin" / tool_name;
            if (is_executable_file(cand)) return cand.string();
            fs::path parent = dir.parent_path();
            if (parent == dir) break;
            dir = parent;
        }
    }

    if (const char *path_env = std::getenv("PATH"); path_env && path_env[0] != '\0') {
        const char *cur = path_env;
        while (*cur != '\0') {
            const char *colon = std::strchr(cur, ':');
            const std::string dir = colon ? std::string(cur, static_cast<size_t>(colon - cur))
                                          : std::string(cur);
            if (!dir.empty()) {
                fs::path cand = fs::path(dir) / tool_name;
                if (is_executable_file(cand)) return cand.string();
            }
            if (!colon) break;
            cur = colon + 1;
        }
    }

    std::error_code ec;
    fs::path dir = fs::current_path(ec);
    for (int depth = 0; !ec && depth < 5 && !dir.empty(); ++depth) {
        fs::path cand = dir / "build_env" / "tools" / "spirv-tools" / "bin" / tool_name;
        if (is_executable_file(cand)) return cand.string();
        fs::path parent = dir.parent_path();
        if (parent == dir) break;
        dir = parent;
    }

    return {};
}

SpvValidateReport validate_spirv_out_of_process(const uint32_t *words,
                                                size_t word_count,
                                                const vulkend_diagnostics_sink_t *diag_sink,
                                                uint32_t valhall_pc_bytes) {
    SpvValidateReport report;
    if (!words || word_count == 0u) {
        report.status = SpvValidateStatus::InvalidSpirv;
        report.validator_stderr = "Empty SPIR-V binary";
        emit_diag(diag_sink, VULKEND_DIAG_ERROR, valhall_pc_bytes, report.validator_stderr);
        return report;
    }

    const std::string val_path = find_spirv_tool("spirv-val");
    if (val_path.empty()) {
        report.status = SpvValidateStatus::SkippedNotFound;
        emit_diag(diag_sink, VULKEND_DIAG_WARNING, valhall_pc_bytes,
                  "spirv-val not found in PATH or build_env/tools/spirv-tools/bin; skipping validation");
        return report;
    }
    report.validator_path = val_path;

    const auto *raw = reinterpret_cast<const uint8_t *>(words);
    const size_t raw_bytes = word_count * sizeof(uint32_t);
    const SpawnResult val_res = run_tool_with_stdin(
        val_path, {val_path.c_str(), "--target-env", "vulkan1.3", "-"}, raw, raw_bytes);

    if (!val_res.spawned) {
        report.status = SpvValidateStatus::SpawnError;
        report.validator_stderr = "posix_spawn failed for " + val_path;
        emit_diag(diag_sink, VULKEND_DIAG_ERROR, valhall_pc_bytes, report.validator_stderr);
        return report;
    }

    if (val_res.exit_code == 0) {
        report.status = SpvValidateStatus::Ok;
        return report;
    }

    report.status = SpvValidateStatus::InvalidSpirv;
    report.validator_stderr = val_res.stderr_text.empty() ? val_res.stdout_text : val_res.stderr_text;

    const std::string dis_path = find_spirv_tool("spirv-dis");
    if (!dis_path.empty()) {
        const SpawnResult dis_res = run_tool_with_stdin(
            dis_path, {dis_path.c_str(), "--no-color", "-"}, raw, raw_bytes);
        if (dis_res.spawned && dis_res.exit_code == 0) {
            report.disassembly = dis_res.stdout_text;
        }
    }

    std::string combined = "spirv-val failed (last Valhall PC=0x";
    char hex[16];
    std::snprintf(hex, sizeof(hex), "%04x", valhall_pc_bytes);
    combined += hex;
    combined += "): ";
    combined += report.validator_stderr;
    if (!report.disassembly.empty()) {
        combined += "\n--- spirv-dis ---\n";
        combined += report.disassembly;
    }
    emit_diag(diag_sink, VULKEND_DIAG_ERROR, valhall_pc_bytes, combined);
    return report;
}

}  // namespace v2s

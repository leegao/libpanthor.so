#include "fuzzer/oracle_spv_e2e.h"

#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace panthor::fuzzer {

namespace {

std::atomic<uint64_t> g_run_seq{0};

bool file_exists(const std::string &p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

void remove_dir_quiet(const std::string &path) {
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
}

void ensure_dir(const std::string &path) {
    if (path.empty()) return;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1) ::mkdir(cur.c_str(), 0755);
    }
    ::mkdir(cur.c_str(), 0755);
}

bool read_bytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    ifs.seekg(0, std::ios::end);
    std::streamoff sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0) ifs.read(reinterpret_cast<char *>(out.data()), sz);
    return ifs.good() || ifs.eof();
}

bool buffers_equal(const std::vector<uint8_t> &a,
                   const std::vector<uint8_t> &b,
                   uint8_t tol,
                   size_t &first_diff) {
    if (a.size() != b.size()) {
        first_diff = std::min(a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        int d = static_cast<int>(a[i]) - static_cast<int>(b[i]);
        if (d < 0) d = -d;
        if (d > static_cast<int>(tol)) {
            first_diff = i;
            return false;
        }
    }
    return true;
}

}  // namespace

const char *e2e_verdict_name(E2eVerdict v) noexcept {
    switch (v) {
        case E2eVerdict::Match: return "MATCH";
        case E2eVerdict::V2sBug: return "V2S_BUG";
        case E2eVerdict::IcdOrEmuBug: return "ICD_OR_EMU_BUG";
        case E2eVerdict::TripleDiverge: return "TRIPLE_DIVERGE";
        case E2eVerdict::HostOrFuzzBug: return "HOST_OR_FUZZ_BUG";
        case E2eVerdict::DirectExecError: return "DIRECT_EXEC_ERROR";
        case E2eVerdict::GuestExecError: return "GUEST_EXEC_ERROR";
        case E2eVerdict::Timeout: return "TIMEOUT";
        case E2eVerdict::Crash: return "CRASH";
    }
    return "UNKNOWN";
}

const char *guest_icd_name(GuestIcd icd) noexcept {
    return icd == GuestIcd::PanVK ? "panvk" : "ddk_r54p3";
}

std::string OracleSpvE2e::detect_host_icd() {
    const char *env = std::getenv("PANTHOR_HOST_VK_ICD");
    if (env && env[0] != '\0' && file_exists(env)) return env;
    if (file_exists("/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"))
        return "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json";
    return "/usr/share/vulkan/icd.d/lvp_icd.json";
}

OracleSpvE2e::OracleSpvE2e(SpvE2eConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.host_icd_json.empty()) {
        cfg_.host_icd_json = detect_host_icd();
    }
    if (cfg_.prebuilts_dir.empty() && !cfg_.repo_root.empty()) {
        cfg_.prebuilts_dir = cfg_.repo_root + "/third_party/prebuilts";
    }
    if (cfg_.build_dir.empty() && !cfg_.repo_root.empty()) {
        cfg_.build_dir = cfg_.repo_root + "/build";
    }
    if (cfg_.scratch_dir.empty()) {
        cfg_.scratch_dir = cfg_.build_dir + "/tools/fuzzer/e2e_scratch";
    }
    ensure_dir(cfg_.scratch_dir);
}

OracleSpvE2e::SubprocResult OracleSpvE2e::run_harness(
    const std::string &binary_path,
    const std::vector<std::string> &args,
    const std::vector<std::pair<std::string, std::string>> &env_overrides,
    const std::vector<std::string> &env_unset) const {
    SubprocResult res;
    int err_pipe[2] = {-1, -1};
    if (::pipe(err_pipe) != 0) {
        res.stderr_tail = "pipe() failed";
        return res;
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        res.stderr_tail = "fork() failed";
        return res;
    }

    if (pid == 0) {
        ::setpgid(0, 0);
        ::close(err_pipe[0]);
        ::dup2(err_pipe[1], STDERR_FILENO);
        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDOUT_FILENO);
            ::close(devnull);
        }
        ::close(err_pipe[1]);

        for (const auto &k : env_unset) {
            ::unsetenv(k.c_str());
        }
        for (const auto &kv : env_overrides) {
            ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }

        std::vector<char *> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char *>(binary_path.c_str()));
        for (const auto &a : args) {
            argv.push_back(const_cast<char *>(a.c_str()));
        }
        argv.push_back(nullptr);

        ::execv(binary_path.c_str(), argv.data());
        std::fprintf(stderr, "execv(%s) failed: %s\n", binary_path.c_str(), std::strerror(errno));
        ::_exit(127);
    }

    ::close(err_pipe[1]);
    int flags = ::fcntl(err_pipe[0], F_GETFL, 0);
    if (flags >= 0) ::fcntl(err_pipe[0], F_SETFL, flags | O_NONBLOCK);

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.timeout_ms);
    int status = 0;
    bool exited = false;
    std::string err_buf;

    while (!exited) {
        pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid) {
            exited = true;
            break;
        }
        char buf[512];
        ssize_t n = ::read(err_pipe[0], buf, sizeof(buf));
        if (n > 0 && err_buf.size() < 4096) {
            err_buf.append(buf, static_cast<size_t>(n));
        }
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            res.timed_out = true;
            ::kill(-pid, SIGKILL);
            ::waitpid(pid, &status, 0);
            break;
        }
        struct pollfd pfd{err_pipe[0], POLLIN, 0};
        ::poll(&pfd, 1, 15);
    }

    char buf[512];
    for (;;) {
        ssize_t n = ::read(err_pipe[0], buf, sizeof(buf));
        if (n <= 0) break;
        if (err_buf.size() < 4096) err_buf.append(buf, static_cast<size_t>(n));
    }
    ::close(err_pipe[0]);

    if (!res.timed_out) {
        if (WIFEXITED(status)) {
            res.exit_code = WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
            res.signal_num = WTERMSIG(status);
        }
    }
    res.stderr_tail = err_buf;
    return res;
}

void OracleSpvE2e::build_guest_env(GuestIcd icd,
                                   const char *exec_backend,
                                   std::vector<std::pair<std::string, std::string>> &overrides,
                                   std::vector<std::string> &unset_keys) const {
    overrides.clear();
    unset_keys.clear();

    overrides.emplace_back("MALI_EMU_LOG_LEVEL", "error");
    overrides.emplace_back("PANTHOR_EXEC_BACKEND", exec_backend);
    // Keep Lavapipe path explicit for vulkend inside guest-preloaded subprocess.
    if (file_exists("/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so")) {
        overrides.emplace_back("VULKEND_HOST_ICD", "/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so");
    }

    if (icd == GuestIcd::PanVK) {
        overrides.emplace_back(
            "VK_ICD_FILENAMES",
            cfg_.prebuilts_dir + "/vulkan_panfrost/headless/panfrost_devenv_icd.x86_64.json");
        overrides.emplace_back("PAN_I_WANT_A_BROKEN_VULKAN_DRIVER", "1");
        overrides.emplace_back("PANTHOR_EMU_FW_DIR", cfg_.repo_root + "/firmware");
        overrides.emplace_back("LD_PRELOAD", cfg_.build_dir + "/libpanthor_emu.so");
        unset_keys.push_back("MALI_VULKAN_ICD_AUTO_BOOTSTRAP");
        unset_keys.push_back("MALI_VULKAN_ICD_DDK_SO");
    } else {
        std::string ddk_dir = cfg_.prebuilts_dir + "/ddk_r54p3_vulkan_icd";
        overrides.emplace_back("VK_ICD_FILENAMES",
                               ddk_dir + "/mali_google_r54p3_icd_kbase_direct.x86_64.json");
        overrides.emplace_back("MALI_VULKAN_ICD_AUTO_BOOTSTRAP", "1");
        overrides.emplace_back("MALI_VULKAN_ICD_DDK_SO", ddk_dir + "/libGLES_mali.so");
        std::string ld_lib = ddk_dir + ":" + cfg_.build_dir + "/mali_kbase_ko";
        if (const char *cur = std::getenv("LD_LIBRARY_PATH"); cur && cur[0] != '\0') {
            ld_lib += ":";
            ld_lib += cur;
        }
        overrides.emplace_back("LD_LIBRARY_PATH", ld_lib);
        overrides.emplace_back("LD_PRELOAD", cfg_.build_dir + "/mali_kbase_ko/libmali_kbase_emu.so");
    }
}

SpvE2eResult OracleSpvE2e::run_compute(const std::string &spv_path,
                                       GuestIcd icd,
                                       const std::string &ref_spv_path) const {
    SpvE2eResult out;
    out.icd = icd;

    const std::string harness = cfg_.build_dir + "/tools/fuzzer/spv_compute_harness";
    const uint64_t seq = g_run_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string prefix = cfg_.scratch_dir + "/cs_" + std::to_string(::getpid()) + "_" +
                               std::to_string(seq);
    const std::string direct_bin = prefix + "_direct.bin";
    const std::string ref_bin = prefix + "_ref.bin";
    const std::string v2s_bin = prefix + "_v2s.bin";
    const std::string nterp_bin = prefix + "_nterp.bin";

    auto make_args = [&](const std::string &spv, const std::string &out_bin) {
        return std::vector<std::string>{
            "--spv=" + spv,
            "--out-bin=" + out_bin,
            "--buf-bytes=" + std::to_string(cfg_.buf_bytes),
            "--wg-x=" + std::to_string(cfg_.wg_x),
            "--wg-y=" + std::to_string(cfg_.wg_y),
            "--wg-z=" + std::to_string(cfg_.wg_z),
        };
    };

    // 1. Direct Host Vulkan execution (no LD_PRELOAD, no guest emulation).
    std::vector<std::pair<std::string, std::string>> direct_env = {
        {"VK_ICD_FILENAMES", cfg_.host_icd_json},
    };
    std::vector<std::string> direct_unset = {
        "LD_PRELOAD", "PANTHOR_EXEC_BACKEND", "MALI_VULKAN_ICD_AUTO_BOOTSTRAP",
        "MALI_VULKAN_ICD_DDK_SO",
    };

    SubprocResult d_res = run_harness(harness, make_args(spv_path, direct_bin), direct_env, direct_unset);
    out.direct_rc = d_res.exit_code;
    if (d_res.timed_out) {
        out.verdict = E2eVerdict::Timeout;
        out.detail = "Direct host Vulkan timed out";
        return out;
    }
    if (d_res.signal_num != 0) {
        out.verdict = E2eVerdict::Crash;
        out.crash_signal = d_res.signal_num;
        out.detail = "Direct host Vulkan crashed with signal " + std::to_string(d_res.signal_num);
        return out;
    }
    std::vector<uint8_t> direct_bytes;
    if (d_res.exit_code != 0 || !read_bytes(direct_bin, direct_bytes)) {
        out.verdict = E2eVerdict::DirectExecError;
        out.detail = "Direct host Vulkan failed (rc=" + std::to_string(d_res.exit_code) + "): " +
                     d_res.stderr_tail;
        ::unlink(direct_bin.c_str());
        return out;
    }

    // Optional metamorphic check: Direct(S0) vs Direct(S1).
    if (!ref_spv_path.empty()) {
        SubprocResult ref_res =
            run_harness(harness, make_args(ref_spv_path, ref_bin), direct_env, direct_unset);
        std::vector<uint8_t> ref_bytes;
        if (ref_res.exit_code == 0 && read_bytes(ref_bin, ref_bytes)) {
            size_t diff_off = 0;
            if (!buffers_equal(ref_bytes, direct_bytes, 0, diff_off)) {
                out.verdict = E2eVerdict::HostOrFuzzBug;
                out.first_diff_offset = diff_off;
                out.detail = "Metamorphic mismatch on Direct Host Vulkan: Direct(S0) != Direct(S1) at byte " +
                             std::to_string(diff_off);
                ::unlink(direct_bin.c_str());
                ::unlink(ref_bin.c_str());
                return out;
            }
        }
        ::unlink(ref_bin.c_str());
    }

    // 2. Guest ICD -> panthor_emu/kbase_emu -> valhall2spirv -> Host Vulkan.
    // Use an isolated per-case tap directory when PANTHOR_FUZZ_TAP_DIR is not
    // explicitly set by the caller (e.g., corpus harvesting), so concurrent
    // Lane C runs capture race-free Valhall/SPV artifacts on failure.
    const bool caller_tap = (std::getenv("PANTHOR_FUZZ_TAP_DIR") != nullptr &&
                             std::getenv("PANTHOR_FUZZ_TAP_DIR")[0] != '\0');
    const std::string case_tap_dir = caller_tap ? std::string() : (prefix + "_tap");
    if (!case_tap_dir.empty()) ensure_dir(case_tap_dir);

    std::vector<std::pair<std::string, std::string>> guest_env;
    std::vector<std::string> guest_unset;
    build_guest_env(icd, "valhall2spirv", guest_env, guest_unset);
    if (!case_tap_dir.empty()) {
        guest_env.emplace_back("PANTHOR_FUZZ_TAP_DIR", case_tap_dir);
    }

    SubprocResult v_res = run_harness(harness, make_args(spv_path, v2s_bin), guest_env, guest_unset);
    out.v2s_rc = v_res.exit_code;
    if (v_res.timed_out) {
        out.verdict = E2eVerdict::Timeout;
        out.detail = std::string(guest_icd_name(icd)) + " (valhall2spirv) timed out";
        out.tap_dir = case_tap_dir;
        ::unlink(direct_bin.c_str());
        ::unlink(v2s_bin.c_str());
        return out;
    }
    if (v_res.signal_num != 0) {
        out.verdict = E2eVerdict::Crash;
        out.crash_signal = v_res.signal_num;
        out.detail = std::string(guest_icd_name(icd)) + " (valhall2spirv) crashed with signal " +
                     std::to_string(v_res.signal_num);
        out.tap_dir = case_tap_dir;
        ::unlink(direct_bin.c_str());
        ::unlink(v2s_bin.c_str());
        return out;
    }
    std::vector<uint8_t> v2s_bytes;
    if (v_res.exit_code != 0 || !read_bytes(v2s_bin, v2s_bytes)) {
        out.verdict = E2eVerdict::GuestExecError;
        out.detail = std::string(guest_icd_name(icd)) + " (valhall2spirv) failed (rc=" +
                     std::to_string(v_res.exit_code) + "): " + v_res.stderr_tail;
        out.tap_dir = case_tap_dir;
        ::unlink(direct_bin.c_str());
        ::unlink(v2s_bin.c_str());
        return out;
    }

    size_t diff_off = 0;
    if (buffers_equal(direct_bytes, v2s_bytes, 0, diff_off)) {
        out.verdict = E2eVerdict::Match;
        remove_dir_quiet(case_tap_dir);
        ::unlink(direct_bin.c_str());
        ::unlink(v2s_bin.c_str());
        return out;
    }
    out.tap_dir = case_tap_dir;

    // 3. Automatic 3-way replay on PANTHOR_EXEC_BACKEND=nterp to isolate root cause.
    out.nterp_replayed = true;
    out.first_diff_offset = diff_off;
    out.direct_byte = diff_off < direct_bytes.size() ? direct_bytes[diff_off] : 0;
    out.v2s_byte = diff_off < v2s_bytes.size() ? v2s_bytes[diff_off] : 0;

    build_guest_env(icd, "nterp", guest_env, guest_unset);
    SubprocResult n_res = run_harness(harness, make_args(spv_path, nterp_bin), guest_env, guest_unset);
    out.nterp_rc = n_res.exit_code;

    std::vector<uint8_t> nterp_bytes;
    bool nterp_ok = (!n_res.timed_out && n_res.signal_num == 0 && n_res.exit_code == 0 &&
                     read_bytes(nterp_bin, nterp_bytes));

    ::unlink(direct_bin.c_str());
    ::unlink(v2s_bin.c_str());
    ::unlink(nterp_bin.c_str());

    if (!nterp_ok) {
        out.verdict = E2eVerdict::TripleDiverge;
        out.detail = "Direct != V2S at byte " + std::to_string(diff_off) +
                     " and nterp replay failed (rc=" + std::to_string(n_res.exit_code) + ")";
        return out;
    }

    out.nterp_byte = diff_off < nterp_bytes.size() ? nterp_bytes[diff_off] : 0;
    size_t dn_diff = 0, nv_diff = 0;
    bool direct_eq_nterp = buffers_equal(direct_bytes, nterp_bytes, 0, dn_diff);
    bool nterp_eq_v2s = buffers_equal(nterp_bytes, v2s_bytes, 0, nv_diff);

    std::ostringstream oss;
    oss << guest_icd_name(icd) << " byte[" << diff_off << "]: direct=0x"
        << std::hex << static_cast<unsigned>(out.direct_byte)
        << " v2s=0x" << static_cast<unsigned>(out.v2s_byte)
        << " nterp=0x" << static_cast<unsigned>(out.nterp_byte);

    if (direct_eq_nterp) {
        out.verdict = E2eVerdict::V2sBug;
        out.detail = "V2S_BUG (Direct == Nterp != V2S): " + oss.str();
    } else if (nterp_eq_v2s) {
        out.verdict = E2eVerdict::IcdOrEmuBug;
        out.detail = "ICD_OR_EMU_BUG (Direct != Nterp == V2S): " + oss.str();
    } else {
        out.verdict = E2eVerdict::TripleDiverge;
        out.detail = "TRIPLE_DIVERGE (Direct != Nterp != V2S): " + oss.str();
    }
    return out;
}

SpvE2eResult OracleSpvE2e::run_graphics(const std::string &vs_spv_path,
                                        const std::string &fs_spv_path,
                                        GuestIcd icd) const {
    SpvE2eResult out;
    out.icd = icd;

    const std::string harness = cfg_.build_dir + "/tools/fuzzer/spv_graphics_harness";
    const uint64_t seq = g_run_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string prefix = cfg_.scratch_dir + "/gfx_" + std::to_string(::getpid()) + "_" +
                               std::to_string(seq);
    const std::string direct_bin = prefix + "_direct.rgba";
    const std::string v2s_bin = prefix + "_v2s.rgba";
    const std::string nterp_bin = prefix + "_nterp.rgba";

    auto make_args = [&](const std::string &out_bin) {
        std::vector<std::string> args = {
            "--vs=" + vs_spv_path,
            "--fs=" + fs_spv_path,
            "--out-bin=" + out_bin,
        };
        if (cfg_.ubo_tex) {
            args.push_back("--ubo-tex");
        }
        return args;
    };

    std::vector<std::pair<std::string, std::string>> direct_env = {
        {"VK_ICD_FILENAMES", cfg_.host_icd_json},
    };
    std::vector<std::string> direct_unset = {
        "LD_PRELOAD", "PANTHOR_EXEC_BACKEND", "MALI_VULKAN_ICD_AUTO_BOOTSTRAP",
        "MALI_VULKAN_ICD_DDK_SO",
    };

    SubprocResult d_res = run_harness(harness, make_args(direct_bin), direct_env, direct_unset);
    out.direct_rc = d_res.exit_code;
    std::vector<uint8_t> direct_bytes;
    if (d_res.timed_out) {
        out.verdict = E2eVerdict::Timeout;
        return out;
    }
    if (d_res.signal_num != 0) {
        out.verdict = E2eVerdict::Crash;
        out.crash_signal = d_res.signal_num;
        return out;
    }
    if (d_res.exit_code != 0 || !read_bytes(direct_bin, direct_bytes)) {
        out.verdict = E2eVerdict::DirectExecError;
        out.detail = d_res.stderr_tail;
        ::unlink(direct_bin.c_str());
        return out;
    }

    const bool caller_tap = (std::getenv("PANTHOR_FUZZ_TAP_DIR") != nullptr &&
                             std::getenv("PANTHOR_FUZZ_TAP_DIR")[0] != '\0');
    const std::string case_tap_dir = caller_tap ? std::string() : (prefix + "_tap");
    if (!case_tap_dir.empty()) ensure_dir(case_tap_dir);

    std::vector<std::pair<std::string, std::string>> guest_env;
    std::vector<std::string> guest_unset;
    build_guest_env(icd, "valhall2spirv", guest_env, guest_unset);
    if (!case_tap_dir.empty()) {
        guest_env.emplace_back("PANTHOR_FUZZ_TAP_DIR", case_tap_dir);
    }

    SubprocResult v_res = run_harness(harness, make_args(v2s_bin), guest_env, guest_unset);
    out.v2s_rc = v_res.exit_code;
    std::vector<uint8_t> v2s_bytes;
    if (v_res.timed_out) {
        out.verdict = E2eVerdict::Timeout;
        out.tap_dir = case_tap_dir;
        ::unlink(direct_bin.c_str());
        ::unlink(v2s_bin.c_str());
        return out;
    }
    if (v_res.signal_num != 0) {
        out.verdict = E2eVerdict::Crash;
        out.crash_signal = v_res.signal_num;
        out.tap_dir = case_tap_dir;
        ::unlink(direct_bin.c_str());
        ::unlink(v2s_bin.c_str());
        return out;
    }
    if (v_res.exit_code != 0 || !read_bytes(v2s_bin, v2s_bytes)) {
        out.verdict = E2eVerdict::GuestExecError;
        out.detail = v_res.stderr_tail;
        out.tap_dir = case_tap_dir;
        ::unlink(direct_bin.c_str());
        ::unlink(v2s_bin.c_str());
        return out;
    }

    size_t diff_off = 0;
    if (buffers_equal(direct_bytes, v2s_bytes, cfg_.pixel_tolerance, diff_off)) {
        out.verdict = E2eVerdict::Match;
        remove_dir_quiet(case_tap_dir);
        ::unlink(direct_bin.c_str());
        ::unlink(v2s_bin.c_str());
        return out;
    }
    out.tap_dir = case_tap_dir;

    out.nterp_replayed = true;
    out.first_diff_offset = diff_off;
    out.direct_byte = diff_off < direct_bytes.size() ? direct_bytes[diff_off] : 0;
    out.v2s_byte = diff_off < v2s_bytes.size() ? v2s_bytes[diff_off] : 0;

    build_guest_env(icd, "nterp", guest_env, guest_unset);
    SubprocResult n_res = run_harness(harness, make_args(nterp_bin), guest_env, guest_unset);
    out.nterp_rc = n_res.exit_code;
    std::vector<uint8_t> nterp_bytes;
    bool nterp_ok = (!n_res.timed_out && n_res.signal_num == 0 && n_res.exit_code == 0 &&
                     read_bytes(nterp_bin, nterp_bytes));

    ::unlink(direct_bin.c_str());
    ::unlink(v2s_bin.c_str());
    ::unlink(nterp_bin.c_str());

    if (!nterp_ok) {
        out.verdict = E2eVerdict::TripleDiverge;
        return out;
    }

    out.nterp_byte = diff_off < nterp_bytes.size() ? nterp_bytes[diff_off] : 0;
    size_t dn_diff = 0, nv_diff = 0;
    bool direct_eq_nterp = buffers_equal(direct_bytes, nterp_bytes, cfg_.pixel_tolerance, dn_diff);
    bool nterp_eq_v2s = buffers_equal(nterp_bytes, v2s_bytes, cfg_.pixel_tolerance, nv_diff);

    static constexpr const char *kRgbaCh[4] = {"R", "G", "B", "A"};
    std::ostringstream oss;
    oss << guest_icd_name(icd) << " pixel[" << (diff_off / 4u) << "]." << kRgbaCh[diff_off % 4u]
        << " (byte[" << diff_off << "]): direct=0x" << std::hex
        << static_cast<unsigned>(out.direct_byte)
        << " v2s=0x" << static_cast<unsigned>(out.v2s_byte)
        << " nterp=0x" << static_cast<unsigned>(out.nterp_byte);

    if (direct_eq_nterp) {
        out.verdict = E2eVerdict::V2sBug;
        out.detail = "V2S_BUG (Direct == Nterp != V2S): " + oss.str();
    } else if (nterp_eq_v2s) {
        out.verdict = E2eVerdict::IcdOrEmuBug;
        out.detail = "ICD_OR_EMU_BUG (Direct != Nterp == V2S): " + oss.str();
    } else {
        out.verdict = E2eVerdict::TripleDiverge;
        out.detail = "TRIPLE_DIVERGE (Direct != Nterp != V2S): " + oss.str();
    }
    return out;
}

}  // namespace panthor::fuzzer

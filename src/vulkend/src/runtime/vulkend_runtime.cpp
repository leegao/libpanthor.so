#include <sys/resource.h>
#include <unistd.h>
#include "vulkend_runtime_internal.h"
#include "panthor_mmu_mode.h"

#include <algorithm>
#include <csignal>
#include <thread>
#include <cstdlib>
#include <sys/mman.h>
#include <cerrno>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sched.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/udmabuf.h>
#endif
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <fstream>
#include <sys/stat.h>
#if defined(__GLIBC__)
#include <execinfo.h>
#endif

namespace vulkend::rt {

namespace {

std::mutex &atexit_registry_mutex() {
    static std::mutex *mu = new std::mutex();
    return *mu;
}

std::vector<VulkanRuntime *> &atexit_registry_list() {
    static std::vector<VulkanRuntime *> *list = new std::vector<VulkanRuntime *>();
    return *list;
}

void vulkend_atexit_flush_handler() {
    std::vector<VulkanRuntime *> snapshot;
    {
        std::lock_guard<std::mutex> lk(atexit_registry_mutex());
        snapshot = atexit_registry_list();
    }
    for (VulkanRuntime *rt : snapshot) {
        if (rt) rt->flush_trace_and_profile_on_exit();
    }
}

std::terminate_handler g_prev_terminate_handler = nullptr;

void vulkend_exit_diag_terminate_handler() {
    std::fprintf(stderr, "[vulkend:exit] std::terminate() invoked (active_exception=%d)\n",
                 std::current_exception() ? 1 : 0);
#if defined(__GLIBC__)
    void *frames[48];
    int n = backtrace(frames, 48);
    if (n > 0) {
        backtrace_symbols_fd(frames, n, STDERR_FILENO);
    }
#endif
    std::fflush(stderr);
    if (g_prev_terminate_handler && g_prev_terminate_handler != vulkend_exit_diag_terminate_handler) {
        g_prev_terminate_handler();
    }
    std::abort();
}

void install_exit_diag_terminate_handler() {
    static std::once_flag once;
    std::call_once(once, []() {
        g_prev_terminate_handler = std::set_terminate(vulkend_exit_diag_terminate_handler);
    });
}

void register_runtime_for_atexit(VulkanRuntime *rt) {
    static std::once_flag once;
    std::call_once(once, []() { std::atexit(vulkend_atexit_flush_handler); });
    std::lock_guard<std::mutex> lk(atexit_registry_mutex());
    auto &list = atexit_registry_list();
    if (std::find(list.begin(), list.end(), rt) == list.end()) {
        list.push_back(rt);
    }
}

void unregister_runtime_for_atexit(VulkanRuntime *rt) {
    std::lock_guard<std::mutex> lk(atexit_registry_mutex());
    auto &list = atexit_registry_list();
    list.erase(std::remove(list.begin(), list.end(), rt), list.end());
}

} // namespace

namespace {

constexpr size_t kDefaultArenaBytes = 256u * 1024u * 1024u;
constexpr uint32_t kMaxSrtSsboBindings = 16u;
constexpr VkDeviceSize kDirectSet1DynRangeBytes = 16u * 1024u * 1024u;

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

struct FaultFeedbackHeader {
    uint32_t fault_count;      /* [0] atomic fault count */
    uint32_t fault_type;       /* [1] vulkend_fault_kind_t */
    uint32_t fault_va_lo;      /* [2] faulting guest VA low 32 */
    uint32_t fault_va_hi;      /* [3] faulting guest VA high 32 */
    uint32_t fault_pc;         /* [4] faulting PC byte offset */
    uint32_t fault_access;     /* [5] 1=READ, 2=WRITE, 0=legacy WRITE */
    uint32_t bda_mode;         /* [6] 0=flat hash, 1=arena radix, 2=persistent GPU PT */
    uint32_t pt_l1_mask;       /* [7] persistent GPU PT L1 slot mask */
    uint32_t pt_l1_bda_lo;     /* [8] persistent GPU PT L1 BDA low 32 */
    uint32_t pt_l1_bda_hi;     /* [9] persistent GPU PT L1 BDA high 32 */
    uint32_t scratch_bda_lo;   /* [10] scratch_page_bda low 32 */
    uint32_t scratch_bda_hi;   /* [11] scratch_page_bda high 32 */
    uint32_t srdt_va_lo;       /* [12] CS or FS guest SRDT VA low 32 */
    uint32_t srdt_va_hi;       /* [13] CS or FS guest SRDT VA high 32 */
    uint32_t vs_srdt_va_lo;    /* [14] VS guest SRDT VA low 32 */
    uint32_t vs_srdt_va_hi;    /* [15] VS guest SRDT VA high 32 */
    uint32_t vary_srdt_va_lo;  /* [16] IDVS varying guest SRDT VA low 32 */
    uint32_t vary_srdt_va_hi;  /* [17] IDVS varying guest SRDT VA high 32 */
    uint32_t reserved[2];      /* [18..19] */
};
static_assert(sizeof(FaultFeedbackHeader) == vulkend::rt::kFaultFeedbackHeaderBytes,
              "FaultFeedbackHeader size must match kFaultFeedbackHeaderBytes");

static void write_lockstep_repro_bundle(
    uint64_t code_hash,
    uint32_t gpu_arch,
    const uint32_t wg_size[3],
    const uint32_t wg_count[3],
    const uint8_t *guest_code,
    size_t guest_code_bytes,
    const std::vector<uint32_t> &spv_words,
    const uint32_t *fau_words,
    uint32_t fau_word_count,
    const vulkend_dispatch_ctx_t &ctx,
    const std::vector<std::vector<uint8_t>> &initial_ssbos,
    const std::vector<std::vector<uint8_t>> &nterp_ssbos,
    const std::vector<std::vector<uint8_t>> &vk_ssbos) {
    const char *root_env = std::getenv("VULKEND_LOCKSTEP_REPRO_DIR");
    if (!root_env || root_env[0] == '\0') {
        root_env = std::getenv("VULKEND_REPRO_DIR");
    }
    std::string root = (root_env && root_env[0] != '\0') ? root_env : "/tmp";
    char dir_buf[512];
    std::snprintf(dir_buf, sizeof(dir_buf), "%s/repro_shader_%016llx",
                  root.c_str(), static_cast<unsigned long long>(code_hash));
    std::string dir(dir_buf);
    auto mkdir_p = [](const std::string &path) {
        for (size_t pos = 1; pos < path.size(); ++pos) {
            if (path[pos] == '/') {
                mkdir(path.substr(0, pos).c_str(), 0755);
            }
        }
        mkdir(path.c_str(), 0755);
    };
    mkdir_p(dir);

    auto write_raw = [&](const char *fname, const void *data, size_t nbytes) {
        std::ofstream ofs(dir + "/" + fname, std::ios::binary);
        if (ofs && data && nbytes > 0) {
            ofs.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(nbytes));
        }
    };

    write_raw("guest_shader.bin", guest_code, guest_code_bytes);
    if (!spv_words.empty()) {
        write_raw("translated.spv", spv_words.data(), spv_words.size() * sizeof(uint32_t));
    }

    {
        std::ofstream ofs(dir + "/initial_state.bin", std::ios::binary);
        if (ofs) {
            const uint32_t magic = 0x564B5231u; /* VKR1 */
            ofs.write(reinterpret_cast<const char *>(&magic), 4);
            ofs.write(reinterpret_cast<const char *>(&gpu_arch), 4);
            ofs.write(reinterpret_cast<const char *>(wg_size), 12);
            ofs.write(reinterpret_cast<const char *>(wg_count), 12);
            ofs.write(reinterpret_cast<const char *>(&fau_word_count), 4);
            ofs.write(reinterpret_cast<const char *>(&ctx.ssbo_count), 4);
            if (fau_words && fau_word_count > 0) {
                ofs.write(reinterpret_cast<const char *>(fau_words),
                          static_cast<std::streamsize>(fau_word_count * sizeof(uint32_t)));
            }
            for (uint32_t i = 0; i < ctx.ssbo_count; ++i) {
                uint64_t va = ctx.ssbo_vas[i];
                uint64_t sz = initial_ssbos[i].size();
                ofs.write(reinterpret_cast<const char *>(&va), 8);
                ofs.write(reinterpret_cast<const char *>(&sz), 8);
                if (!initial_ssbos[i].empty()) {
                    ofs.write(reinterpret_cast<const char *>(initial_ssbos[i].data()),
                              static_cast<std::streamsize>(initial_ssbos[i].size()));
                }
            }
        }
    }

    auto write_ssbo_dump = [&](const char *fname, const std::vector<std::vector<uint8_t>> &bufs) {
        std::ofstream ofs(dir + "/" + fname, std::ios::binary);
        if (!ofs) return;
        uint32_t cnt = static_cast<uint32_t>(bufs.size());
        ofs.write(reinterpret_cast<const char *>(&cnt), 4);
        for (uint32_t i = 0; i < cnt; ++i) {
            uint64_t sz = bufs[i].size();
            ofs.write(reinterpret_cast<const char *>(&sz), 8);
            if (!bufs[i].empty()) {
                ofs.write(reinterpret_cast<const char *>(bufs[i].data()),
                          static_cast<std::streamsize>(bufs[i].size()));
            }
        }
    };
    write_ssbo_dump("nterp_final.bin", nterp_ssbos);
    write_ssbo_dump("vulkend_final.bin", vk_ssbos);

    {
        std::string sh_path = dir + "/repro.sh";
        std::ofstream ofs(sh_path);
        if (ofs) {
            ofs << "#!/usr/bin/env bash\n"
                << "set -euo pipefail\n"
                << "DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n"
                << "echo \"=== Lockstep Reproducer Bundle: $(basename \"$DIR\") ===\"\n"
                << "echo \"  gpu_arch=" << gpu_arch
                << " wg_size=" << wg_size[0] << "x" << wg_size[1] << "x" << wg_size[2]
                << " wg_count=" << wg_count[0] << "x" << wg_count[1] << "x" << wg_count[2]
                << " ssbos=" << ctx.ssbo_count << "\"\n"
                << "if command -v spirv-val >/dev/null 2>&1 && [ -f \"$DIR/translated.spv\" ]; then\n"
                << "  spirv-val --target-env vulkan1.3 \"$DIR/translated.spv\" && echo \"  spirv-val: OK\"\n"
                << "fi\n"
                << "if command -v spirv-dis >/dev/null 2>&1 && [ -f \"$DIR/translated.spv\" ]; then\n"
                << "  spirv-dis --no-color \"$DIR/translated.spv\" | head -n 40\n"
                << "fi\n"
                << "cmp -l \"$DIR/nterp_final.bin\" \"$DIR/vulkend_final.bin\" | head -n 16 || true\n";
        }
        chmod(sh_path.c_str(), 0755);
    }

    std::fprintf(stderr, "[vulkend:lockstep] Wrote reproducer bundle to %s\n", dir.c_str());
}

} // namespace


void fill_srt_directory(vulkend_bda_hash_slot_t *srt_slots,
                               const std::vector<vulkend::gpu::SrtTable> &tables) {
    if (!srt_slots) return;
    /* Stage in cached stack memory to avoid reading back from WC device memory. */
    vulkend_bda_hash_slot_t tmp[VULKEND_SRT_DIR_SLOTS]{};
    constexpr uint32_t kMask = VULKEND_SRT_DIR_SLOTS - 1u;
    auto insert_slot = [&](uint32_t t, uint32_t idx, uint32_t eff_stride, uint64_t addr) {
        const uint32_t key30 = ((t & 0x3Fu) << 24) | (idx & 0xFFFFFFu);
        const uint64_t packed_key =
            (1ULL << 63) |
            (static_cast<uint64_t>(eff_stride & 0x7FFFFFFFu) << 32) |
            static_cast<uint64_t>(key30);
        uint32_t slot = (((t & 0x3Fu) * 31u) ^ (idx & 0xFFFFFFu)) & kMask;
        for (uint32_t probe = 0u; probe < VULKEND_SRT_DIR_SLOTS; ++probe) {
            uint32_t cur = (slot + probe) & kMask;
            uint64_t existing = tmp[cur].guest_vpn;
            if ((existing & (1ULL << 63)) == 0ULL ||
                (existing & 0x3FFFFFFFULL) == static_cast<uint64_t>(key30)) {
                if (probe >= 4u) {
                    static std::atomic<bool> warned{false};
                    if (!warned.exchange(true)) {
                        std::fprintf(stderr,
                                     "[vulkend:srt_dir] WARNING: probe=%u >= 4 for key30=0x%x "
                                     "(shader lookup checks 4 straight-line probes)\n",
                                     probe, key30);
                    }
                }
                tmp[cur].guest_vpn = packed_key;
                tmp[cur].host_bda = addr;
                break;
            }
        }
    };
    for (const auto &tbl : tables) {
        if (tbl.address != 0 && tbl.size_bytes != 0) {
            insert_slot(62u, tbl.table_idx, 1u, tbl.address);
        }
        for (const auto &buf : tbl.buffers) {
            if (buf.address == 0 || (buf.address >> 48) != 0ULL || buf.size_bytes == 0) continue;
            const uint32_t t = buf.table_idx & 0x3Fu;
            const uint32_t idx = buf.entry_idx & 0xFFFFFFu;
            const uint32_t eff_stride = (buf.stride != 0u) ? buf.stride : 1u;
            insert_slot(t, idx, eff_stride, buf.address);
        }
    }
    std::memcpy(srt_slots, tmp, sizeof(tmp));
}

namespace {

/**
 * RAII guard that temporarily bypasses libpanthor_emu.so's /dev/dri and
 * drmGetDevices2() interposition on the calling thread via late-bound dlsym,
 * allowing hardware host Vulkan ICDs (RADV, ANV, NVK) to enumerate and open
 * real PCI DRM devices without introducing any link dependency on panthor_emu.
 */
class HostDrmPassthroughGuard {
public:
    HostDrmPassthroughGuard() {
        static void (*const push_fn)() = reinterpret_cast<void (*)()>(
            dlsym(RTLD_DEFAULT, "panthor_emu_push_host_drm_passthrough"));
        static void (*const pop_fn)() = reinterpret_cast<void (*)()>(
            dlsym(RTLD_DEFAULT, "panthor_emu_pop_host_drm_passthrough"));
        pop_fn_ = pop_fn;
        if (push_fn && pop_fn) {
            push_fn();
            active_ = true;
        }
    }
    ~HostDrmPassthroughGuard() {
        if (active_ && pop_fn_) pop_fn_();
    }
    HostDrmPassthroughGuard(const HostDrmPassthroughGuard &) = delete;
    HostDrmPassthroughGuard &operator=(const HostDrmPassthroughGuard &) = delete;

private:
    void (*pop_fn_)() = nullptr;
    bool active_ = false;
};

static bool vulkend_init_debug_enabled() {
    const char *v = std::getenv("VULKEND_DEBUG");
    if (v && v[0] && v[0] != '0') return true;
    const char *p = std::getenv("PANTHOR_EXEC_DEBUG");
    return p && p[0] && p[0] != '0';
}

} // namespace

bool VulkanRuntime::check_vk_device_lost(const char *op, VkResult vr) {
    if (vr != VK_ERROR_DEVICE_LOST) return false;
    if (!device_lost_.exchange(true, std::memory_order_acq_rel)) {
        std::fprintf(stderr,
                     "[EMU_FAIL_LOUD] [DEVICE_LOST] op=%s vr=%d (VK_ERROR_DEVICE_LOST); "
                     "latching device_lost_ (set MESA_VK_ABORT_ON_DEVICE_LOSS=1 to abort immediately on RADV)\n",
                     op ? op : "unknown", static_cast<int>(vr));
        std::fflush(stderr);
    }
    return true;
}

static std::string resolve_icd_library_path(const char *path, bool warn_on_fail) {
    if (!path || !path[0]) return {};
    std::string p(path);
    if (p.size() < 5u || p.compare(p.size() - 5u, 5u, ".json") != 0) {
        return p;
    }
    std::ifstream ifs(p);
    if (!ifs.is_open()) {
        if (warn_on_fail) {
            std::fprintf(stderr,
                         "[vulkend] WARNING: failed to open Vulkan ICD JSON manifest '%s'\n",
                         p.c_str());
        }
        return {};
    }
    std::string content((std::istreambuf_iterator<char>(ifs)),
                        std::istreambuf_iterator<char>());
    const std::string key = "\"library_path\"";
    const size_t kpos = content.find(key);
    if (kpos == std::string::npos) {
        if (warn_on_fail) {
            std::fprintf(stderr,
                         "[vulkend] WARNING: Vulkan ICD JSON manifest '%s' missing \"library_path\"\n",
                         p.c_str());
        }
        return {};
    }
    const size_t colon = content.find(':', kpos + key.size());
    if (colon == std::string::npos) return {};
    const size_t q1 = content.find('"', colon + 1u);
    if (q1 == std::string::npos) return {};
    std::string lib;
    for (size_t i = q1 + 1u; i < content.size(); ++i) {
        if (content[i] == '\\' && i + 1u < content.size()) {
            lib.push_back(content[++i]);
        } else if (content[i] == '"') {
            break;
        } else {
            lib.push_back(content[i]);
        }
    }
    if (lib.empty()) return {};
    /* Per Khronos ICD spec, relative paths containing a slash resolve relative to the JSON dir. */
    if (lib[0] != '/' && lib.find('/') != std::string::npos) {
        const size_t slash = p.rfind('/');
        if (slash != std::string::npos) {
            lib = p.substr(0, slash + 1u) + lib;
        }
    }
    return lib;
}

bool VulkanRuntime::load_icd(const char *override_path) {
    HostDrmPassthroughGuard drm_guard;
    const bool dbg = vulkend_init_debug_enabled();
    const char *env_icd = std::getenv("VULKEND_HOST_ICD");
    const struct {
        const char *path;
        bool is_explicit;
    } candidates[5] = {
        { override_path, true },
        { env_icd, true },
        { "/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so", false },
        { "/usr/lib/aarch64-linux-gnu/libvulkan_lvp.so", false },
        { "libvulkan_lvp.so", false },
    };

    std::string loaded_path_str;
    const char *loaded_path = nullptr;
    for (const auto &cand : candidates) {
        const char *path = cand.path;
        if (!path || !path[0]) continue;
        std::string resolved = resolve_icd_library_path(path, cand.is_explicit || dbg);
        if (resolved.empty()) continue;
        void *dl = dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!dl) {
            if (cand.is_explicit || dbg) {
                std::fprintf(stderr,
                             "[vulkend] %sload_icd dlopen(%s%s%s) failed: %s\n",
                             cand.is_explicit ? "WARNING: explicit " : "",
                             resolved.c_str(),
                             (resolved != path) ? " from " : "",
                             (resolved != path) ? path : "",
                             dlerror() ? dlerror() : "unknown");
            }
            continue;
        }
        auto get_ip = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            dlsym(dl, "vk_icdGetInstanceProcAddr"));
        if (!get_ip) {
            get_ip = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
                dlsym(dl, "vkGetInstanceProcAddr"));
        }
        if (!get_ip) {
            if (cand.is_explicit || dbg) {
                std::fprintf(stderr, "[vulkend] load_icd missing vkGetInstanceProcAddr in %s\n",
                             resolved.c_str());
            }
            dlclose(dl);
            continue;
        }
        vk_.icd_dl = dl;
        vk_.get_inst_proc = get_ip;
        loaded_path_str = std::move(resolved);
        loaded_path = loaded_path_str.c_str();
        if (dbg || std::getenv("VULKEND_PROFILE")) {
            std::fprintf(stderr, "[vulkend] load_icd: loaded %s%s%s\n",
                         loaded_path,
                         (loaded_path_str != path) ? " (resolved from " : "",
                         (loaded_path_str != path) ? (std::string(path) + ")").c_str() : "");
        }
        break;
    }

    if (!vk_.icd_dl || !vk_.get_inst_proc) {
        std::fprintf(stderr, "[vulkend] load_icd failed: no usable host Vulkan ICD found (VULKEND_HOST_ICD=%s)\n",
                     env_icd ? env_icd : "<unset>");
        return false;
    }

    vk_.create_instance = reinterpret_cast<PFN_vkCreateInstance>(
        vk_.get_inst_proc(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!vk_.create_instance) {
        std::fprintf(stderr, "[vulkend] load_icd(%s): vkCreateInstance not resolved\n", loaded_path);
        return false;
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "libpanthor-vulkend";
    app.apiVersion = VK_API_VERSION_1_3;

    /* v156 P6.1: Probe & enable host WSI instance extensions when advertised (headless Lavapipe safe). */
    std::vector<const char *> inst_exts;
    vk_.enum_inst_exts = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
        vk_.get_inst_proc(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties"));
    if (vk_.enum_inst_exts) {
        uint32_t ie_cnt = 0;
        if (vk_.enum_inst_exts(nullptr, &ie_cnt, nullptr) == VK_SUCCESS && ie_cnt > 0u) {
            std::vector<VkExtensionProperties> iexts(ie_cnt);
            if (vk_.enum_inst_exts(nullptr, &ie_cnt, iexts.data()) == VK_SUCCESS) {
                for (const auto &e : iexts) {
                    if (std::strcmp(e.extensionName, "VK_KHR_surface") == 0) {
                        has_ext_surface_ = true;
                    } else if (std::strcmp(e.extensionName, "VK_KHR_xcb_surface") == 0) {
                        has_ext_xcb_surface_ = true;
                    } else if (std::strcmp(e.extensionName, "VK_KHR_xlib_surface") == 0) {
                        has_ext_xlib_surface_ = true;
                    } else if (std::strcmp(e.extensionName, "VK_KHR_wayland_surface") == 0) {
                        has_ext_wayland_surface_ = true;
                    }
                }
            }
        }
    }
    if (has_ext_surface_) {
        inst_exts.push_back("VK_KHR_surface");
        if (has_ext_xcb_surface_) inst_exts.push_back("VK_KHR_xcb_surface");
        if (has_ext_xlib_surface_) inst_exts.push_back("VK_KHR_xlib_surface");
        if (has_ext_wayland_surface_) inst_exts.push_back("VK_KHR_wayland_surface");
    }

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = static_cast<uint32_t>(inst_exts.size());
    ici.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();

    VkResult inst_res = vk_.create_instance(&ici, nullptr, &instance_);
    if (inst_res != VK_SUCCESS || instance_ == VK_NULL_HANDLE) {
        std::fprintf(stderr, "[vulkend] load_icd(%s): vkCreateInstance failed (VkResult=%d)\n",
                     loaded_path, static_cast<int>(inst_res));
        return false;
    }
    if (dbg) {
        std::fprintf(stderr, "[vulkend] load_icd: loaded %s\n", loaded_path);
    }

#define LOAD_INST(field, name) \
    vk_.field = reinterpret_cast<decltype(vk_.field)>(vk_.get_inst_proc(instance_, name))

    LOAD_INST(destroy_instance, "vkDestroyInstance");
    LOAD_INST(enum_phys_devs, "vkEnumeratePhysicalDevices");
    LOAD_INST(get_phys_props, "vkGetPhysicalDeviceProperties");
    LOAD_INST(get_phys_props2, "vkGetPhysicalDeviceProperties2");
    LOAD_INST(get_phys_fmt_props, "vkGetPhysicalDeviceFormatProperties");
    LOAD_INST(get_phys_img_fmt_props2, "vkGetPhysicalDeviceImageFormatProperties2");
    LOAD_INST(get_phys_feats, "vkGetPhysicalDeviceFeatures");
    LOAD_INST(get_phys_feats2, "vkGetPhysicalDeviceFeatures2");
    LOAD_INST(get_mem_props, "vkGetPhysicalDeviceMemoryProperties");
    LOAD_INST(get_qf_props, "vkGetPhysicalDeviceQueueFamilyProperties");
    LOAD_INST(enum_dev_exts, "vkEnumerateDeviceExtensionProperties");
    LOAD_INST(create_device, "vkCreateDevice");
    LOAD_INST(get_dev_proc, "vkGetDeviceProcAddr");
    if (has_ext_surface_) {
        LOAD_INST(destroy_surface_khr, "vkDestroySurfaceKHR");
        LOAD_INST(get_phys_surface_support_khr, "vkGetPhysicalDeviceSurfaceSupportKHR");
        LOAD_INST(get_phys_surface_caps_khr, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
        LOAD_INST(get_phys_surface_formats_khr, "vkGetPhysicalDeviceSurfaceFormatsKHR");
        LOAD_INST(get_phys_surface_present_modes_khr, "vkGetPhysicalDeviceSurfacePresentModesKHR");
        if (has_ext_xcb_surface_) LOAD_INST(create_xcb_surface_khr, "vkCreateXcbSurfaceKHR");
        if (has_ext_xlib_surface_) LOAD_INST(create_xlib_surface_khr, "vkCreateXlibSurfaceKHR");
        if (has_ext_wayland_surface_) LOAD_INST(create_wayland_surface_khr, "vkCreateWaylandSurfaceKHR");
    }
#undef LOAD_INST

    return vk_.destroy_instance && vk_.enum_phys_devs && vk_.create_device && vk_.get_dev_proc;
}

bool VulkanRuntime::create_device() {
    HostDrmPassthroughGuard drm_guard;
    const bool dbg = vulkend_init_debug_enabled();
    uint32_t dev_count = 0;
    VkResult enum_res = vk_.enum_phys_devs(instance_, &dev_count, nullptr);
    if (enum_res != VK_SUCCESS || dev_count == 0) {
        std::fprintf(stderr, "[vulkend] create_device: vkEnumeratePhysicalDevices failed (VkResult=%d count=%u)\n",
                     static_cast<int>(enum_res), dev_count);
        return false;
    }
    std::vector<VkPhysicalDevice> pdevs(dev_count);
    if (vk_.enum_phys_devs(instance_, &dev_count, pdevs.data()) != VK_SUCCESS) {
        return false;
    }
    phys_dev_ = pdevs[0];

    if (vk_.get_phys_props) {
        VkPhysicalDeviceProperties props{};
        vk_.get_phys_props(phys_dev_, &props);
        phys_vendor_id_ = props.vendorID;
        phys_device_id_ = props.deviceID;
        is_cpu_host_device_ = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
        supported_color_samples_ = props.limits.framebufferColorSampleCounts;
        supported_depth_samples_ = props.limits.framebufferDepthSampleCounts;
        max_sampler_anisotropy_ = props.limits.maxSamplerAnisotropy > 1.0f ? props.limits.maxSamplerAnisotropy : 1.0f;
        if (props.limits.maxStorageBufferRange > 0u) {
            max_storage_buffer_range_ = props.limits.maxStorageBufferRange;
        }
        if (props.limits.minStorageBufferOffsetAlignment > 0u) {
            min_ssbo_offset_align_ = props.limits.minStorageBufferOffsetAlignment;
        }
        max_desc_set_ssbo_dynamic_ = props.limits.maxDescriptorSetStorageBuffersDynamic;
        is_llvmpipe_ = (std::strstr(props.deviceName, "llvmpipe") != nullptr);
        env_.gpu_afbc_encode = (env_.gpu_afbc_encode_override >= 0)
            ? (env_.gpu_afbc_encode_override != 0)
            : !is_llvmpipe_;
        is_mesa_22_llvmpipe_ = is_llvmpipe_ &&
            (std::strstr(props.deviceName, "LLVM 15.") != nullptr ||
             std::strstr(props.deviceName, "LLVM 14.") != nullptr ||
             props.apiVersion < VK_MAKE_API_VERSION(0, 1, 3, 250));
        if (vk_.get_phys_props2 && props.apiVersion >= VK_API_VERSION_1_1) {
            VkPhysicalDeviceSubgroupProperties sg_props{};
            sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props2.pNext = &sg_props;
            vk_.get_phys_props2(phys_dev_, &props2);
            const VkSubgroupFeatureFlags need_sg =
                VK_SUBGROUP_FEATURE_BASIC_BIT |
                VK_SUBGROUP_FEATURE_VOTE_BIT |
                VK_SUBGROUP_FEATURE_BALLOT_BIT;
            host_bda_tlb_subgroup_ok_ =
                (sg_props.subgroupSize > 1u) &&
                ((sg_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
                ((sg_props.supportedOperations & need_sg) == need_sg);
            host_bda_tlb_subgroup_vs_ok_ =
                (sg_props.subgroupSize > 1u) &&
                ((sg_props.supportedStages & VK_SHADER_STAGE_VERTEX_BIT) != 0u) &&
                ((sg_props.supportedOperations & need_sg) == need_sg);
        }
        if (dbg) {
            std::fprintf(stderr, "[vulkend] create_device: physical device[0]=%s (llvmpipe=%d bda_tlb_sg=%d vs=%d)\n",
                         props.deviceName, is_llvmpipe_ ? 1 : 0,
                         host_bda_tlb_subgroup_ok_ ? 1 : 0, host_bda_tlb_subgroup_vs_ok_ ? 1 : 0);
        }
    }

    VkPhysicalDeviceFeatures avail_feats{};
    VkPhysicalDeviceFeatures enabled_feats{};
    if (vk_.get_phys_feats) {
        vk_.get_phys_feats(phys_dev_, &avail_feats);
        if (avail_feats.occlusionQueryPrecise) {
            enabled_feats.occlusionQueryPrecise = VK_TRUE;
            has_precise_occlusion_ = true;
        }
        if (avail_feats.drawIndirectFirstInstance) {
            enabled_feats.drawIndirectFirstInstance = VK_TRUE;
        }
        if (avail_feats.multiDrawIndirect) {
            enabled_feats.multiDrawIndirect = VK_TRUE;
        }
        if (avail_feats.shaderInt64) {
            enabled_feats.shaderInt64 = VK_TRUE;
        }
        if (avail_feats.depthClamp) {
            enabled_feats.depthClamp = VK_TRUE;
            has_depth_clamp_ = true;
        }
        if (avail_feats.fragmentStoresAndAtomics) {
            enabled_feats.fragmentStoresAndAtomics = VK_TRUE;
        }
        if (avail_feats.largePoints) {
            enabled_feats.largePoints = VK_TRUE;
        }
        if (avail_feats.depthBiasClamp) {
            enabled_feats.depthBiasClamp = VK_TRUE;
            has_depth_bias_clamp_ = true;
        }
        if (avail_feats.samplerAnisotropy) {
            enabled_feats.samplerAnisotropy = VK_TRUE;
            has_sampler_anisotropy_ = true;
        }
        if (avail_feats.shaderSampledImageArrayDynamicIndexing) {
            enabled_feats.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
        }
        if (avail_feats.imageCubeArray) {
            enabled_feats.imageCubeArray = VK_TRUE;
        }
        if (avail_feats.textureCompressionETC2) {
            enabled_feats.textureCompressionETC2 = VK_TRUE;
            has_etc2_ = true;
        }
        if (avail_feats.textureCompressionASTC_LDR) {
            enabled_feats.textureCompressionASTC_LDR = VK_TRUE;
            has_astc_ldr_ = true;
        }
        if (avail_feats.textureCompressionBC) {
            enabled_feats.textureCompressionBC = VK_TRUE;
            has_bc_ = true;
        }
        if (avail_feats.dualSrcBlend) {
            enabled_feats.dualSrcBlend = VK_TRUE;
            has_dual_src_blend_ = true;
        }
        if (avail_feats.logicOp) {
            enabled_feats.logicOp = VK_TRUE;
            has_logic_op_ = true;
        }
        if (avail_feats.independentBlend) {
            enabled_feats.independentBlend = VK_TRUE;
            has_independent_blend_ = true;
        }
        if (avail_feats.sampleRateShading) {
            enabled_feats.sampleRateShading = VK_TRUE;
            has_sample_rate_shading_ = true;
        }
        if (avail_feats.wideLines) {
            enabled_feats.wideLines = VK_TRUE;
            has_wide_lines_ = true;
        }
        if (avail_feats.alphaToOne) {
            enabled_feats.alphaToOne = VK_TRUE;
            has_alpha_to_one_ = true;
        }
        if (avail_feats.geometryShader) {
            enabled_feats.geometryShader = VK_TRUE;
        }
    }

    bool ext_vertex_divisor = false;
    bool ext_index_uint8 = false;
    bool ext_mem_host = false;
    bool ext_mem_fd = false;
    bool ext_mem_dmabuf = false;
    bool ext_img_drm_mod = false;
    bool ext_depth_clip_enable = false;
    bool ext_depth_range_unrestricted = false;
    bool ext_non_seamless_cube_map = false;
    bool ext_provoking_vertex = false;
    bool ext_stencil_export = false;
    bool ext_shader_atomic_float = false;
    bool ext_shader_clock = false;
    bool ext_conservative_rasterization = false;
    bool ext_rast_order_att = false;
    bool ext_sem_fd = false;
    bool ext_eds1 = false;
    bool ext_eds2 = false;
    bool ext_eds3 = false;
    bool ext_push_desc = false;
    bool ext_desc_indexing = false;
    bool ext_pipe_lib = false;
    bool ext_gpl = false;
    bool ext_shader_obj = false;
    bool ext_calibrated_timestamps = false;
    bool ext_amd_buffer_marker = false;
    bool ext_swapchain = false;
    bool ext_swapchain_mutable_format = false;
    if (vk_.enum_dev_exts) {
        uint32_t ext_count = 0;
        if (vk_.enum_dev_exts(phys_dev_, nullptr, &ext_count, nullptr) == VK_SUCCESS && ext_count > 0) {
            std::vector<VkExtensionProperties> exts(ext_count);
            if (vk_.enum_dev_exts(phys_dev_, nullptr, &ext_count, exts.data()) == VK_SUCCESS) {
                for (const auto &e : exts) {
                    if (std::strcmp(e.extensionName, VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME) == 0) {
                        ext_vertex_divisor = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_INDEX_TYPE_UINT8_EXTENSION_NAME) == 0) {
                        ext_index_uint8 = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
                        ext_mem_host = true;
                    } else if (std::strcmp(e.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0) {
                        ext_mem_fd = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) == 0) {
                        ext_mem_dmabuf = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME) == 0) {
                        ext_img_drm_mod = true;
                    } else if (std::strcmp(e.extensionName, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME) == 0) {
                        ext_sem_fd = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME) == 0) {
                        ext_depth_clip_enable = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_DEPTH_RANGE_UNRESTRICTED_EXTENSION_NAME) == 0) {
                        ext_depth_range_unrestricted = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME) == 0) {
                        ext_non_seamless_cube_map = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME) == 0) {
                        ext_provoking_vertex = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME) == 0) {
                        ext_stencil_export = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) == 0) {
                        ext_shader_atomic_float = true;
                    } else if (std::strcmp(e.extensionName, VK_KHR_SHADER_CLOCK_EXTENSION_NAME) == 0) {
                        ext_shader_clock = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME) == 0) {
                        ext_conservative_rasterization = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_EXTENSION_NAME) == 0) {
                        ext_rast_order_att = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME) == 0) {
                        ext_eds1 = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME) == 0) {
                        ext_eds2 = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME) == 0) {
                        ext_eds3 = true;
                    } else if (std::strcmp(e.extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0) {
                        ext_push_desc = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME) == 0) {
                        ext_desc_indexing = true;
                    } else if (std::strcmp(e.extensionName, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME) == 0) {
                        ext_pipe_lib = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME) == 0) {
                        ext_gpl = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_SHADER_OBJECT_EXTENSION_NAME) == 0) {
                        ext_shader_obj = true;
                    } else if (std::strcmp(e.extensionName, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) == 0) {
                        ext_calibrated_timestamps = true;
                    } else if (std::strcmp(e.extensionName, VK_AMD_BUFFER_MARKER_EXTENSION_NAME) == 0) {
                        ext_amd_buffer_marker = true;
                    } else if (std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) {
                        ext_swapchain = true;
                    } else if (std::strcmp(e.extensionName, "VK_KHR_swapchain_mutable_format") == 0) {
                        ext_swapchain_mutable_format = true;
                    }
                }
            }
        }
    }

    uint32_t qf_count = 0;
    vk_.get_qf_props(phys_dev_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qf_count);
    vk_.get_qf_props(phys_dev_, &qf_count, qprops.data());

    queue_family_ = 0;
    const VkQueueFlags kGfxCompute = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    bool found_combined_qf = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qprops[i].queueFlags & kGfxCompute) == kGfxCompute) {
            queue_family_ = i;
            found_combined_qf = true;
            break;
        }
    }
    if (!found_combined_qf) {
        for (uint32_t i = 0; i < qf_count; ++i) {
            if ((qprops[i].queueFlags & kGfxCompute) != 0) {
                queue_family_ = i;
                break;
            }
        }
    }

    if (queue_family_ < qf_count) {
        timestamp_valid_bits_ = qprops[queue_family_].timestampValidBits;
    }
    if (vk_.get_phys_props) {
        VkPhysicalDeviceProperties ts_dp{};
        vk_.get_phys_props(phys_dev_, &ts_dp);
        timestamp_period_ns_ = ts_dp.limits.timestampPeriod;
    }

    /* v150 P3.3b: Discover secondary transfer/compute queue family (e.g. RADV QF1) */
    xfer_queue_family_ = UINT32_MAX;
    if (env_.async_xfer_queue) {
        uint32_t best_pure_xfer = UINT32_MAX;
        uint32_t best_comp_xfer = UINT32_MAX;
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (i == queue_family_ || qprops[i].queueCount == 0u) continue;
            const VkQueueFlags f = qprops[i].queueFlags;
            if ((f & VK_QUEUE_TRANSFER_BIT) == 0u) continue;
            if ((f & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == 0u) {
                if (best_pure_xfer == UINT32_MAX) best_pure_xfer = i;
            } else if ((f & VK_QUEUE_GRAPHICS_BIT) == 0u) {
                if (best_comp_xfer == UINT32_MAX) best_comp_xfer = i;
            }
        }
        xfer_queue_family_ = (best_pure_xfer != UINT32_MAX) ? best_pure_xfer : best_comp_xfer;
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qcis[2]{};
    uint32_t qci_count = 1u;
    qcis[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qcis[0].queueFamilyIndex = queue_family_;
    qcis[0].queueCount = 1;
    qcis[0].pQueuePriorities = &prio;
    if (xfer_queue_family_ != UINT32_MAX) {
        qcis[1].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qcis[1].queueFamilyIndex = xfer_queue_family_;
        qcis[1].queueCount = 1;
        qcis[1].pQueuePriorities = &prio;
        qci_count = 2u;
    }

    std::vector<const char *> enabled_exts;
    if (ext_vertex_divisor) enabled_exts.push_back(VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME);
    if (ext_index_uint8) enabled_exts.push_back(VK_EXT_INDEX_TYPE_UINT8_EXTENSION_NAME);
    if (ext_mem_host) enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (ext_mem_fd) enabled_exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    if (ext_mem_dmabuf) enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    if (ext_img_drm_mod) enabled_exts.push_back(VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME);
    if (ext_sem_fd) enabled_exts.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
    if (ext_depth_clip_enable) enabled_exts.push_back(VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME);
    if (ext_depth_range_unrestricted) enabled_exts.push_back(VK_EXT_DEPTH_RANGE_UNRESTRICTED_EXTENSION_NAME);
    if (ext_non_seamless_cube_map) enabled_exts.push_back(VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME);
    if (ext_provoking_vertex) enabled_exts.push_back(VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME);
    if (ext_stencil_export) enabled_exts.push_back(VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME);
    if (ext_shader_atomic_float) enabled_exts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    if (ext_shader_clock) enabled_exts.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    if (ext_conservative_rasterization) {
        enabled_exts.push_back(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME);
    }
    if (ext_rast_order_att) {
        enabled_exts.push_back(VK_EXT_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_EXTENSION_NAME);
    }
    if (ext_eds1 && env_.eds_enabled) {
        enabled_exts.push_back(VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
    }
    if (ext_eds2 && env_.eds_enabled) {
        enabled_exts.push_back(VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME);
    }
    if (ext_eds3 && env_.eds_enabled) {
        enabled_exts.push_back(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
    }
    if (ext_push_desc && env_.push_desc_enabled) {
        enabled_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    }
    if (ext_desc_indexing && env_.bindless_enabled) {
        enabled_exts.push_back(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
    }
    if (ext_pipe_lib && ext_gpl && env_.gpl_enabled) {
        enabled_exts.push_back(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
        enabled_exts.push_back(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
    }
    if (ext_shader_obj && env_.shader_object_enabled) {
        enabled_exts.push_back(VK_EXT_SHADER_OBJECT_EXTENSION_NAME);
    }
    if (ext_calibrated_timestamps) {
        enabled_exts.push_back(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
    }
    if (ext_amd_buffer_marker) {
        enabled_exts.push_back(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
    }
    if (ext_swapchain && has_ext_surface_) {
        enabled_exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        has_ext_swapchain_ = true;
        if (ext_swapchain_mutable_format) {
            enabled_exts.push_back("VK_KHR_swapchain_mutable_format");
            has_ext_swapchain_mutable_format_ = true;
        }
    }

    /* Query all Vulkan 1.2/1.3 and extension feature structs before enabling so
     * hardware ICDs (RADV, ANV, NVIDIA) never fail vkCreateDevice on an unsupported sub-feature. */
    VkPhysicalDeviceBufferDeviceAddressFeatures avail_bda{};
    avail_bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    VkPhysicalDeviceTimelineSemaphoreFeatures avail_ts{};
    avail_ts.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    VkPhysicalDeviceDynamicRenderingFeatures avail_dr{};
    avail_dr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    VkPhysicalDeviceSynchronization2Features avail_sync2{};
    avail_sync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    VkPhysicalDeviceShaderFloat16Int8Features avail_f16i8{};
    avail_f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDeviceShaderAtomicInt64Features avail_atomic64{};
    avail_atomic64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
    VkPhysicalDeviceMultiviewFeatures avail_mv{};
    avail_mv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT avail_div{};
    avail_div.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
    VkPhysicalDeviceIndexTypeUint8FeaturesEXT avail_u8{};
    avail_u8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT;
    VkPhysicalDeviceDepthClipEnableFeaturesEXT avail_dce{};
    avail_dce.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
    VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT avail_nscm{};
    avail_nscm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
    VkPhysicalDeviceProvokingVertexFeaturesEXT avail_pv{};
    avail_pv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT;
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT avail_af{};
    avail_af.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
    VkPhysicalDeviceShaderClockFeaturesKHR avail_clk{};
    avail_clk.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT avail_eds1{};
    avail_eds1.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT;
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT avail_eds2{};
    avail_eds2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT avail_eds3{};
    avail_eds3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
    VkPhysicalDeviceDescriptorIndexingFeatures avail_di{};
    avail_di.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT avail_gpl{};
    avail_gpl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT;
    VkPhysicalDeviceShaderObjectFeaturesEXT avail_so{};
    avail_so.sType = kVkStructPhysDevShaderObjectFeaturesEXT;
    VkPhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT avail_roaa{};
    avail_roaa.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_FEATURES_EXT;

    bool queried_feats2 = false;
    if (vk_.get_phys_feats2) {
        VkPhysicalDeviceFeatures2 feats2{};
        feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        void **q_tail = &feats2.pNext;
        auto push_q = [&](auto &st) {
            st.pNext = nullptr;
            *q_tail = &st;
            q_tail = &st.pNext;
        };
        push_q(avail_bda);
        push_q(avail_ts);
        push_q(avail_dr);
        push_q(avail_sync2);
        push_q(avail_f16i8);
        push_q(avail_atomic64);
        push_q(avail_mv);
        if (ext_vertex_divisor) push_q(avail_div);
        if (ext_index_uint8) push_q(avail_u8);
        if (ext_depth_clip_enable) push_q(avail_dce);
        if (ext_non_seamless_cube_map) push_q(avail_nscm);
        if (ext_provoking_vertex) push_q(avail_pv);
        if (ext_shader_atomic_float) push_q(avail_af);
        if (ext_shader_clock) push_q(avail_clk);
        if (ext_eds1 && env_.eds_enabled) push_q(avail_eds1);
        if (ext_eds2 && env_.eds_enabled) push_q(avail_eds2);
        if (ext_eds3 && env_.eds_enabled) push_q(avail_eds3);
        if (ext_desc_indexing && env_.bindless_enabled) push_q(avail_di);
        if (ext_pipe_lib && ext_gpl && env_.gpl_enabled) push_q(avail_gpl);
        if (ext_shader_obj && env_.shader_object_enabled) push_q(avail_so);
        if (ext_rast_order_att) push_q(avail_roaa);
        vk_.get_phys_feats2(phys_dev_, &feats2);
        queried_feats2 = true;
    }

    VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat{};
    bda_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    bda_feat.bufferDeviceAddress = queried_feats2 ? avail_bda.bufferDeviceAddress : VK_TRUE;

    VkPhysicalDeviceTimelineSemaphoreFeatures ts_feat{};
    ts_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    ts_feat.timelineSemaphore = queried_feats2 ? avail_ts.timelineSemaphore : VK_TRUE;

    VkPhysicalDeviceDynamicRenderingFeatures dr_feat{};
    dr_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dr_feat.dynamicRendering = queried_feats2 ? avail_dr.dynamicRendering : VK_TRUE;

    VkPhysicalDeviceSynchronization2Features sync2_feat{};
    sync2_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    sync2_feat.synchronization2 = queried_feats2 ? avail_sync2.synchronization2 : VK_TRUE;

    VkPhysicalDeviceShaderFloat16Int8Features f16i8_feat{};
    f16i8_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    f16i8_feat.shaderFloat16 = queried_feats2 ? avail_f16i8.shaderFloat16 : VK_TRUE;
    f16i8_feat.shaderInt8 = queried_feats2 ? avail_f16i8.shaderInt8 : VK_TRUE;

    VkPhysicalDeviceShaderAtomicInt64Features atomic64_feat{};
    atomic64_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
    atomic64_feat.shaderBufferInt64Atomics =
        queried_feats2 ? avail_atomic64.shaderBufferInt64Atomics : VK_TRUE;

    VkPhysicalDeviceMultiviewFeatures mv_feat{};
    mv_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
    mv_feat.multiview = queried_feats2 ? avail_mv.multiview : VK_TRUE;

    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT div_feat{};
    div_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
    div_feat.vertexAttributeInstanceRateDivisor =
        queried_feats2 ? avail_div.vertexAttributeInstanceRateDivisor : VK_TRUE;
    div_feat.vertexAttributeInstanceRateZeroDivisor =
        queried_feats2 ? avail_div.vertexAttributeInstanceRateZeroDivisor : VK_FALSE;

    VkPhysicalDeviceIndexTypeUint8FeaturesEXT u8_feat{};
    u8_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT;
    u8_feat.indexTypeUint8 = queried_feats2 ? avail_u8.indexTypeUint8 : VK_TRUE;

    VkPhysicalDeviceDepthClipEnableFeaturesEXT dce_feat{};
    dce_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
    dce_feat.depthClipEnable = queried_feats2 ? avail_dce.depthClipEnable : VK_TRUE;

    VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT nscm_feat{};
    nscm_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
    nscm_feat.nonSeamlessCubeMap = queried_feats2 ? avail_nscm.nonSeamlessCubeMap : VK_TRUE;

    VkPhysicalDeviceProvokingVertexFeaturesEXT pv_feat{};
    pv_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT;
    pv_feat.provokingVertexLast = queried_feats2 ? avail_pv.provokingVertexLast : VK_TRUE;

    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af_feat = avail_af;
    af_feat.pNext = nullptr;
    VkPhysicalDeviceShaderClockFeaturesKHR clk_feat = avail_clk;
    clk_feat.pNext = nullptr;
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT eds1_feat = avail_eds1;
    eds1_feat.pNext = nullptr;
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT eds2_feat = avail_eds2;
    eds2_feat.pNext = nullptr;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3_feat{};
    eds3_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
    eds3_feat.extendedDynamicState3ColorBlendEnable = avail_eds3.extendedDynamicState3ColorBlendEnable;
    eds3_feat.extendedDynamicState3ColorBlendEquation = avail_eds3.extendedDynamicState3ColorBlendEquation;
    eds3_feat.extendedDynamicState3ColorWriteMask = avail_eds3.extendedDynamicState3ColorWriteMask;
    VkPhysicalDeviceDescriptorIndexingFeatures di_feat{};
    di_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    di_feat.descriptorBindingSampledImageUpdateAfterBind = avail_di.descriptorBindingSampledImageUpdateAfterBind;
    di_feat.descriptorBindingPartiallyBound = avail_di.descriptorBindingPartiallyBound;
    di_feat.runtimeDescriptorArray = avail_di.runtimeDescriptorArray;
    VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_feat{};
    gpl_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT;
    gpl_feat.graphicsPipelineLibrary = avail_gpl.graphicsPipelineLibrary;
    VkPhysicalDeviceShaderObjectFeaturesEXT so_feat{};
    so_feat.sType = kVkStructPhysDevShaderObjectFeaturesEXT;
    so_feat.shaderObject = avail_so.shaderObject;
    VkPhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT roaa_feat{};
    roaa_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_FEATURES_EXT;
    roaa_feat.rasterizationOrderColorAttachmentAccess = avail_roaa.rasterizationOrderColorAttachmentAccess;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    void *pnext_head = nullptr;
    void **tail_pnext = &pnext_head;
    auto push_e = [&](auto &st) {
        st.pNext = nullptr;
        *tail_pnext = &st;
        tail_pnext = &st.pNext;
    };
    if (bda_feat.bufferDeviceAddress) push_e(bda_feat);
    if (ts_feat.timelineSemaphore) push_e(ts_feat);
    if (dr_feat.dynamicRendering) push_e(dr_feat);
    if (sync2_feat.synchronization2) push_e(sync2_feat);
    if (f16i8_feat.shaderFloat16 || f16i8_feat.shaderInt8) push_e(f16i8_feat);
    if (atomic64_feat.shaderBufferInt64Atomics) push_e(atomic64_feat);
    if (mv_feat.multiview) push_e(mv_feat);
    if (ext_vertex_divisor && div_feat.vertexAttributeInstanceRateDivisor) push_e(div_feat);
    if (ext_index_uint8 && u8_feat.indexTypeUint8) push_e(u8_feat);
    if (ext_depth_clip_enable && dce_feat.depthClipEnable) push_e(dce_feat);
    if (ext_non_seamless_cube_map && nscm_feat.nonSeamlessCubeMap) push_e(nscm_feat);
    if (ext_provoking_vertex && pv_feat.provokingVertexLast) push_e(pv_feat);
    if (ext_shader_atomic_float && queried_feats2) push_e(af_feat);
    if (ext_shader_clock && queried_feats2) push_e(clk_feat);
    if (ext_eds1 && env_.eds_enabled && eds1_feat.extendedDynamicState) push_e(eds1_feat);
    if (ext_eds2 && env_.eds_enabled && eds2_feat.extendedDynamicState2) push_e(eds2_feat);
    if (ext_eds3 && env_.eds_enabled &&
        (eds3_feat.extendedDynamicState3ColorBlendEnable ||
         eds3_feat.extendedDynamicState3ColorBlendEquation ||
         eds3_feat.extendedDynamicState3ColorWriteMask)) {
        push_e(eds3_feat);
    }
    if (ext_desc_indexing && env_.bindless_enabled &&
        di_feat.descriptorBindingSampledImageUpdateAfterBind) {
        push_e(di_feat);
    }
    if (ext_pipe_lib && ext_gpl && env_.gpl_enabled && gpl_feat.graphicsPipelineLibrary) {
        push_e(gpl_feat);
    }
    if (ext_shader_obj && env_.shader_object_enabled && so_feat.shaderObject) {
        push_e(so_feat);
    }
    if (ext_rast_order_att && roaa_feat.rasterizationOrderColorAttachmentAccess) {
        push_e(roaa_feat);
    }
    dci.pNext = pnext_head;

    dci.queueCreateInfoCount = qci_count;
    dci.pQueueCreateInfos = qcis;
    dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
    dci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();
    dci.pEnabledFeatures = &enabled_feats;

    if (vk_.create_device(phys_dev_, &dci, nullptr, &device_) == VK_SUCCESS) {
        has_bda_ = (bda_feat.bufferDeviceAddress == VK_TRUE);
        has_timeline_sem_ = (ts_feat.timelineSemaphore == VK_TRUE);
        has_dynamic_rendering_ = (dr_feat.dynamicRendering == VK_TRUE);
        has_sync2_ = (sync2_feat.synchronization2 == VK_TRUE);
        has_shader_float16_ = (f16i8_feat.shaderFloat16 == VK_TRUE);
        has_vertex_divisor_ = ext_vertex_divisor && (div_feat.vertexAttributeInstanceRateDivisor == VK_TRUE);
        has_index_type_uint8_ = ext_index_uint8 && (u8_feat.indexTypeUint8 == VK_TRUE);
        has_ext_mem_host_ = ext_mem_host;
    has_ext_mem_fd_ = ext_mem_fd;
    has_ext_mem_dmabuf_ = ext_mem_dmabuf;
    has_ext_img_drm_mod_ = ext_img_drm_mod;
    has_ext_sem_fd_ = ext_sem_fd;
        has_depth_clip_enable_ = ext_depth_clip_enable && (dce_feat.depthClipEnable == VK_TRUE);
        has_non_seamless_cube_map_ = ext_non_seamless_cube_map && (nscm_feat.nonSeamlessCubeMap == VK_TRUE);
        has_provoking_vertex_ = ext_provoking_vertex && (pv_feat.provokingVertexLast == VK_TRUE);
        has_multiview_ = (mv_feat.multiview == VK_TRUE);
        has_shader_atomic_float_ = ext_shader_atomic_float && queried_feats2;
        has_shader_clock_ = ext_shader_clock && queried_feats2;
        has_conservative_rasterization_ = ext_conservative_rasterization;
        has_rast_order_color_att_ = ext_rast_order_att && (roaa_feat.rasterizationOrderColorAttachmentAccess == VK_TRUE);
        has_eds1_ = ext_eds1 && env_.eds_enabled && (eds1_feat.extendedDynamicState == VK_TRUE);
        has_eds2_ = ext_eds2 && env_.eds_enabled && (eds2_feat.extendedDynamicState2 == VK_TRUE);
        has_eds3_blend_enable_ = ext_eds3 && env_.eds_enabled && (eds3_feat.extendedDynamicState3ColorBlendEnable == VK_TRUE);
        has_eds3_blend_eq_ = ext_eds3 && env_.eds_enabled && (eds3_feat.extendedDynamicState3ColorBlendEquation == VK_TRUE);
        has_eds3_write_mask_ = ext_eds3 && env_.eds_enabled && (eds3_feat.extendedDynamicState3ColorWriteMask == VK_TRUE);
        has_eds3_ = has_eds3_blend_enable_ && has_eds3_blend_eq_ && has_eds3_write_mask_;
        has_push_desc_ = ext_push_desc && env_.push_desc_enabled;
        has_bindless_ = ext_desc_indexing && env_.bindless_enabled && (di_feat.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE);
        has_gpl_ = ext_pipe_lib && ext_gpl && env_.gpl_enabled && (gpl_feat.graphicsPipelineLibrary == VK_TRUE);
        has_shader_object_ = ext_shader_obj && env_.shader_object_enabled && (so_feat.shaderObject == VK_TRUE);
    } else {
        /* Fallback without optional extensions/sync2 */
        pnext_head = nullptr;
        tail_pnext = &pnext_head;
        if (bda_feat.bufferDeviceAddress) push_e(bda_feat);
        if (ts_feat.timelineSemaphore) push_e(ts_feat);
        if (dr_feat.dynamicRendering) push_e(dr_feat);
        dci.pNext = pnext_head;
        dci.enabledExtensionCount = 0;
        dci.ppEnabledExtensionNames = nullptr;
        if (vk_.create_device(phys_dev_, &dci, nullptr, &device_) == VK_SUCCESS) {
            has_bda_ = (bda_feat.bufferDeviceAddress == VK_TRUE);
            has_timeline_sem_ = (ts_feat.timelineSemaphore == VK_TRUE);
            has_dynamic_rendering_ = (dr_feat.dynamicRendering == VK_TRUE);
        } else {
            pnext_head = nullptr;
            tail_pnext = &pnext_head;
            if (bda_feat.bufferDeviceAddress) push_e(bda_feat);
            if (ts_feat.timelineSemaphore) push_e(ts_feat);
            dci.pNext = pnext_head;
            if (vk_.create_device(phys_dev_, &dci, nullptr, &device_) == VK_SUCCESS) {
                has_bda_ = (bda_feat.bufferDeviceAddress == VK_TRUE);
                has_timeline_sem_ = (ts_feat.timelineSemaphore == VK_TRUE);
            } else {
                dci.pNext = nullptr;
                dci.pEnabledFeatures = nullptr;
                has_precise_occlusion_ = false;
                VkResult dev_res = vk_.create_device(phys_dev_, &dci, nullptr, &device_);
                if (dev_res != VK_SUCCESS) {
                    std::fprintf(stderr, "[vulkend] create_device: all vkCreateDevice tiers failed (final VkResult=%d)\n",
                                 static_cast<int>(dev_res));
                    return false;
                }
            }
        }
    }

    if (const char *dbg = std::getenv("VULKEND_DEBUG");
        (dbg && dbg[0] == '1') ||
        (std::getenv("PANTHOR_EXEC_DEBUG") && std::getenv("PANTHOR_EXEC_DEBUG")[0] == '1')) {
        VkPhysicalDeviceProperties dp{};
        if (vk_.get_phys_props) vk_.get_phys_props(phys_dev_, &dp);
        std::fprintf(stderr,
                     "[vulkend] device='%s' qf=%u bda=%d ts=%d dr=%d sync2=%d f16=%d div=%d "
                     "u8idx=%d host_mem=%d af=%d clk=%d crast=%d roaa=%d\n",
                     dp.deviceName, queue_family_,
                     has_bda_ ? 1 : 0, has_timeline_sem_ ? 1 : 0,
                     has_dynamic_rendering_ ? 1 : 0, has_sync2_ ? 1 : 0,
                     has_shader_float16_ ? 1 : 0, has_vertex_divisor_ ? 1 : 0,
                     has_index_type_uint8_ ? 1 : 0, has_ext_mem_host_ ? 1 : 0,
                     has_shader_atomic_float_ ? 1 : 0, has_shader_clock_ ? 1 : 0,
                     has_conservative_rasterization_ ? 1 : 0,
                     has_rast_order_color_att_ ? 1 : 0);
    }

#define LOAD_DEV(field, name) \
    vk_.field = reinterpret_cast<decltype(vk_.field)>(vk_.get_dev_proc(device_, name))

    LOAD_DEV(destroy_device, "vkDestroyDevice");
    LOAD_DEV(get_queue, "vkGetDeviceQueue");
    LOAD_DEV(queue_submit, "vkQueueSubmit");
    LOAD_DEV(queue_wait_idle, "vkQueueWaitIdle");
    LOAD_DEV(device_wait_idle, "vkDeviceWaitIdle");
    LOAD_DEV(create_buffer, "vkCreateBuffer");
    LOAD_DEV(destroy_buffer, "vkDestroyBuffer");
    LOAD_DEV(get_buf_mem_req, "vkGetBufferMemoryRequirements");
    LOAD_DEV(alloc_mem, "vkAllocateMemory");
    LOAD_DEV(free_mem, "vkFreeMemory");
    LOAD_DEV(bind_buf_mem, "vkBindBufferMemory");
    LOAD_DEV(map_mem, "vkMapMemory");
    LOAD_DEV(unmap_mem, "vkUnmapMemory");
    LOAD_DEV(get_buf_bda, "vkGetBufferDeviceAddress");
    LOAD_DEV(create_image, "vkCreateImage");
    LOAD_DEV(destroy_image, "vkDestroyImage");
    LOAD_DEV(get_img_mem_req, "vkGetImageMemoryRequirements");
    LOAD_DEV(bind_img_mem, "vkBindImageMemory");
    LOAD_DEV(create_image_view, "vkCreateImageView");
    LOAD_DEV(destroy_image_view, "vkDestroyImageView");
    LOAD_DEV(create_sampler, "vkCreateSampler");
    LOAD_DEV(destroy_sampler, "vkDestroySampler");
    LOAD_DEV(create_shader_module, "vkCreateShaderModule");
    LOAD_DEV(destroy_shader_module, "vkDestroyShaderModule");
    LOAD_DEV(create_desc_set_layout, "vkCreateDescriptorSetLayout");
    LOAD_DEV(destroy_desc_set_layout, "vkDestroyDescriptorSetLayout");
    LOAD_DEV(create_pipeline_layout, "vkCreatePipelineLayout");
    LOAD_DEV(destroy_pipeline_layout, "vkDestroyPipelineLayout");
    LOAD_DEV(create_pipeline_cache, "vkCreatePipelineCache");
    LOAD_DEV(destroy_pipeline_cache, "vkDestroyPipelineCache");
    LOAD_DEV(get_pipeline_cache_data, "vkGetPipelineCacheData");
    LOAD_DEV(create_compute_pipelines, "vkCreateComputePipelines");
    LOAD_DEV(create_graphics_pipelines, "vkCreateGraphicsPipelines");
    LOAD_DEV(destroy_pipeline, "vkDestroyPipeline");
    LOAD_DEV(create_desc_pool, "vkCreateDescriptorPool");
    LOAD_DEV(destroy_desc_pool, "vkDestroyDescriptorPool");
    LOAD_DEV(alloc_desc_sets, "vkAllocateDescriptorSets");
    LOAD_DEV(free_desc_sets, "vkFreeDescriptorSets");
    LOAD_DEV(reset_desc_pool, "vkResetDescriptorPool");
    LOAD_DEV(update_desc_sets, "vkUpdateDescriptorSets");
    LOAD_DEV(create_cmd_pool, "vkCreateCommandPool");
    LOAD_DEV(destroy_cmd_pool, "vkDestroyCommandPool");
    LOAD_DEV(alloc_cmd_bufs, "vkAllocateCommandBuffers");
    LOAD_DEV(free_cmd_bufs, "vkFreeCommandBuffers");
    LOAD_DEV(begin_cmd_buf, "vkBeginCommandBuffer");
    LOAD_DEV(end_cmd_buf, "vkEndCommandBuffer");
    LOAD_DEV(reset_cmd_pool, "vkResetCommandPool");
    LOAD_DEV(cmd_bind_pipeline, "vkCmdBindPipeline");
    LOAD_DEV(cmd_bind_desc_sets, "vkCmdBindDescriptorSets");
    LOAD_DEV(cmd_push_constants, "vkCmdPushConstants");
    LOAD_DEV(cmd_dispatch, "vkCmdDispatch");
    LOAD_DEV(cmd_pipeline_barrier, "vkCmdPipelineBarrier");
    LOAD_DEV(cmd_pipeline_barrier2, "vkCmdPipelineBarrier2");
    if (!vk_.cmd_pipeline_barrier2) {
        LOAD_DEV(cmd_pipeline_barrier2, "vkCmdPipelineBarrier2KHR");
    }
    LOAD_DEV(cmd_copy_buf_to_img, "vkCmdCopyBufferToImage");
    LOAD_DEV(cmd_copy_img_to_buf, "vkCmdCopyImageToBuffer");
    LOAD_DEV(cmd_copy_image, "vkCmdCopyImage");
    LOAD_DEV(cmd_blit_image, "vkCmdBlitImage");
    if (has_ext_swapchain_) {
        LOAD_DEV(create_swapchain_khr, "vkCreateSwapchainKHR");
        LOAD_DEV(destroy_swapchain_khr, "vkDestroySwapchainKHR");
        LOAD_DEV(get_swapchain_images_khr, "vkGetSwapchainImagesKHR");
        LOAD_DEV(acquire_next_image_khr, "vkAcquireNextImageKHR");
        LOAD_DEV(queue_present_khr, "vkQueuePresentKHR");
    }
    LOAD_DEV(cmd_fill_buffer, "vkCmdFillBuffer");
    if (ext_amd_buffer_marker) {
        LOAD_DEV(cmd_write_buffer_marker_amd, "vkCmdWriteBufferMarkerAMD");
        has_amd_buffer_marker_ = (vk_.cmd_write_buffer_marker_amd != nullptr);
    }
    LOAD_DEV(cmd_begin_rendering, "vkCmdBeginRendering");
    if (!vk_.cmd_begin_rendering) {
        LOAD_DEV(cmd_begin_rendering, "vkCmdBeginRenderingKHR");
    }
    LOAD_DEV(cmd_end_rendering, "vkCmdEndRendering");
    LOAD_DEV(create_render_pass, "vkCreateRenderPass");
    LOAD_DEV(destroy_render_pass, "vkDestroyRenderPass");
    LOAD_DEV(create_framebuffer, "vkCreateFramebuffer");
    LOAD_DEV(destroy_framebuffer, "vkDestroyFramebuffer");
    LOAD_DEV(cmd_begin_render_pass, "vkCmdBeginRenderPass");
    LOAD_DEV(cmd_end_render_pass, "vkCmdEndRenderPass");
    LOAD_DEV(get_mem_host_ptr_props, "vkGetMemoryHostPointerPropertiesEXT");
    LOAD_DEV(get_memory_fd, "vkGetMemoryFdKHR");
    LOAD_DEV(get_memory_fd_props, "vkGetMemoryFdPropertiesKHR");
    LOAD_DEV(get_img_subresource_layout, "vkGetImageSubresourceLayout");
    if (!vk_.cmd_end_rendering) {
        LOAD_DEV(cmd_end_rendering, "vkCmdEndRenderingKHR");
    }
    LOAD_DEV(cmd_set_viewport, "vkCmdSetViewport");
    LOAD_DEV(cmd_set_scissor, "vkCmdSetScissor");
    LOAD_DEV(cmd_set_blend_constants, "vkCmdSetBlendConstants");
    LOAD_DEV(cmd_set_stencil_compare_mask, "vkCmdSetStencilCompareMask");
    LOAD_DEV(cmd_set_stencil_write_mask, "vkCmdSetStencilWriteMask");
    LOAD_DEV(cmd_set_stencil_reference, "vkCmdSetStencilReference");
    if (has_eds1_) {
        LOAD_DEV(cmd_set_cull_mode, "vkCmdSetCullModeEXT");
        LOAD_DEV(cmd_set_front_face, "vkCmdSetFrontFaceEXT");
        LOAD_DEV(cmd_set_primitive_topology, "vkCmdSetPrimitiveTopologyEXT");
        LOAD_DEV(cmd_set_depth_test_enable, "vkCmdSetDepthTestEnableEXT");
        LOAD_DEV(cmd_set_depth_write_enable, "vkCmdSetDepthWriteEnableEXT");
        LOAD_DEV(cmd_set_depth_compare_op, "vkCmdSetDepthCompareOpEXT");
        LOAD_DEV(cmd_set_depth_bounds_test_enable, "vkCmdSetDepthBoundsTestEnableEXT");
        LOAD_DEV(cmd_set_stencil_test_enable, "vkCmdSetStencilTestEnableEXT");
        LOAD_DEV(cmd_set_stencil_op, "vkCmdSetStencilOpEXT");
        if (!vk_.cmd_set_cull_mode || !vk_.cmd_set_front_face || !vk_.cmd_set_primitive_topology ||
            !vk_.cmd_set_depth_test_enable || !vk_.cmd_set_depth_write_enable ||
            !vk_.cmd_set_depth_compare_op || !vk_.cmd_set_depth_bounds_test_enable ||
            !vk_.cmd_set_stencil_test_enable || !vk_.cmd_set_stencil_op) {
            has_eds1_ = false;
        }
    }
    if (has_eds2_) {
        LOAD_DEV(cmd_set_rasterizer_discard_enable, "vkCmdSetRasterizerDiscardEnableEXT");
        LOAD_DEV(cmd_set_depth_bias_enable, "vkCmdSetDepthBiasEnableEXT");
        LOAD_DEV(cmd_set_primitive_restart_enable, "vkCmdSetPrimitiveRestartEnableEXT");
        if (!vk_.cmd_set_rasterizer_discard_enable || !vk_.cmd_set_depth_bias_enable ||
            !vk_.cmd_set_primitive_restart_enable) {
            has_eds2_ = false;
        }
    }
    if (has_eds3_) {
        LOAD_DEV(cmd_set_color_blend_enable, "vkCmdSetColorBlendEnableEXT");
        LOAD_DEV(cmd_set_color_blend_equation, "vkCmdSetColorBlendEquationEXT");
        LOAD_DEV(cmd_set_color_write_mask, "vkCmdSetColorWriteMaskEXT");
        if (!vk_.cmd_set_color_blend_enable || !vk_.cmd_set_color_blend_equation ||
            !vk_.cmd_set_color_write_mask) {
            has_eds3_ = false;
        }
    }
    if (has_shader_object_) {
        LOAD_DEV(create_shaders_ext, "vkCreateShadersEXT");
        LOAD_DEV(destroy_shader_ext, "vkDestroyShaderEXT");
        LOAD_DEV(cmd_bind_shaders_ext, "vkCmdBindShadersEXT");
        if (!vk_.create_shaders_ext || !vk_.destroy_shader_ext || !vk_.cmd_bind_shaders_ext) {
            has_shader_object_ = false;
        }
    }
    if (has_push_desc_) {
        LOAD_DEV(cmd_push_desc_set, "vkCmdPushDescriptorSetKHR");
        if (!vk_.cmd_push_desc_set) has_push_desc_ = false;
    }
    LOAD_DEV(cmd_bind_vertex_buffers, "vkCmdBindVertexBuffers");
    LOAD_DEV(cmd_bind_index_buffer, "vkCmdBindIndexBuffer");
    LOAD_DEV(cmd_draw, "vkCmdDraw");
    LOAD_DEV(cmd_draw_indexed, "vkCmdDrawIndexed");
    LOAD_DEV(cmd_draw_indirect, "vkCmdDrawIndirect");
    LOAD_DEV(cmd_draw_indexed_indirect, "vkCmdDrawIndexedIndirect");
    LOAD_DEV(cmd_execute_commands, "vkCmdExecuteCommands");
    LOAD_DEV(create_query_pool, "vkCreateQueryPool");
    LOAD_DEV(destroy_query_pool, "vkDestroyQueryPool");
    LOAD_DEV(cmd_reset_query_pool, "vkCmdResetQueryPool");
    LOAD_DEV(cmd_begin_query, "vkCmdBeginQuery");
    LOAD_DEV(cmd_end_query, "vkCmdEndQuery");
    LOAD_DEV(cmd_write_timestamp, "vkCmdWriteTimestamp");
    LOAD_DEV(get_query_pool_results, "vkGetQueryPoolResults");
    if (ext_calibrated_timestamps && vk_.get_inst_proc) {
        vk_.get_phys_cal_time_domains = reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT>(
            vk_.get_inst_proc(instance_, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT"));
        LOAD_DEV(get_calibrated_timestamps, "vkGetCalibratedTimestampsEXT");
        if (vk_.get_phys_cal_time_domains && vk_.get_calibrated_timestamps) {
            uint32_t dom_count = 0u;
            if (vk_.get_phys_cal_time_domains(phys_dev_, &dom_count, nullptr) == VK_SUCCESS && dom_count > 0u) {
                std::vector<VkTimeDomainEXT> doms(dom_count);
                if (vk_.get_phys_cal_time_domains(phys_dev_, &dom_count, doms.data()) == VK_SUCCESS) {
                    bool has_dev = false;
                    bool has_mono = false;
                    for (VkTimeDomainEXT d : doms) {
                        if (d == VK_TIME_DOMAIN_DEVICE_EXT) has_dev = true;
                        if (d == VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT) has_mono = true;
                    }
                    if (has_dev && has_mono) {
                        has_calibrated_timestamps_ = true;
                        has_cal_clock_monotonic_ = true;
                    }
                }
            }
        }
    }
    LOAD_DEV(create_fence, "vkCreateFence");
    LOAD_DEV(destroy_fence, "vkDestroyFence");
    LOAD_DEV(wait_for_fences, "vkWaitForFences");
    LOAD_DEV(reset_fences, "vkResetFences");
    LOAD_DEV(create_semaphore, "vkCreateSemaphore");
    LOAD_DEV(destroy_semaphore, "vkDestroySemaphore");
    LOAD_DEV(get_sem_counter, "vkGetSemaphoreCounterValue");
    LOAD_DEV(wait_semaphores, "vkWaitSemaphores");
    LOAD_DEV(get_semaphore_fd, "vkGetSemaphoreFdKHR");
#undef LOAD_DEV

    vk_.get_queue(device_, queue_family_, 0, &queue_);
    if (xfer_queue_family_ != UINT32_MAX) {
        vk_.get_queue(device_, xfer_queue_family_, 0, &xfer_queue_);
    }
    if (has_ext_mem_host_ && vk_.get_phys_props2) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props{};
        host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &host_props;
        vk_.get_phys_props2(phys_dev_, &props2);
        if (host_props.minImportedHostPointerAlignment > 0) {
            min_imported_host_align_ = host_props.minImportedHostPointerAlignment;
        }
    }
    if (!vk_.get_mem_host_ptr_props) {
        has_ext_mem_host_ = false;
    }

    if (has_timeline_sem_ && vk_.create_semaphore) {
        VkSemaphoreTypeCreateInfo st_ci{};
        st_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        st_ci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        st_ci.initialValue = 0;

        VkSemaphoreCreateInfo s_ci{};
        s_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        s_ci.pNext = &st_ci;
        if (vk_.create_semaphore(device_, &s_ci, nullptr, &timeline_sem_) != VK_SUCCESS) {
            has_timeline_sem_ = false;
            timeline_sem_ = VK_NULL_HANDLE;
        }
    }

    /* v154 P6.3: Coherent host-visible GPU-marker timeline mailbox (64 bytes). */
    if (has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE && env_.timeline_marker_poll) {
        VkBufferCreateInfo mb_bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        mb_bci.size = 64u;
        mb_bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        mb_bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vk_.create_buffer(device_, &mb_bci, nullptr, &tl_mailbox_buf_) == VK_SUCCESS) {
            VkMemoryRequirements mr{};
            vk_.get_buf_mem_req(device_, tl_mailbox_buf_, &mr);
            uint32_t mtype = find_mem_type(
                mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (mtype != UINT32_MAX) {
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                mai.allocationSize = mr.size;
                mai.memoryTypeIndex = mtype;
                if (vk_.alloc_mem(device_, &mai, nullptr, &tl_mailbox_mem_) == VK_SUCCESS &&
                    vk_.bind_buf_mem(device_, tl_mailbox_buf_, tl_mailbox_mem_, 0u) == VK_SUCCESS) {
                    void *mapped = nullptr;
                    if (vk_.map_mem(device_, tl_mailbox_mem_, 0u, 64u, 0u, &mapped) == VK_SUCCESS &&
                        mapped != nullptr) {
                        std::memset(mapped, 0, 64u);
                        tl_mailbox_ptr_ = reinterpret_cast<std::atomic<uint32_t> *>(mapped);
                        tl_mailbox_ptr_->store(0u, std::memory_order_release);
                    }
                }
            }
            if (!tl_mailbox_ptr_) {
                if (tl_mailbox_buf_ != VK_NULL_HANDLE) {
                    vk_.destroy_buffer(device_, tl_mailbox_buf_, nullptr);
                    tl_mailbox_buf_ = VK_NULL_HANDLE;
                }
                if (tl_mailbox_mem_ != VK_NULL_HANDLE) {
                    vk_.free_mem(device_, tl_mailbox_mem_, nullptr);
                    tl_mailbox_mem_ = VK_NULL_HANDLE;
                }
            }
        }
    }

    max_inflight_ = (has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE)
                        ? std::min<uint32_t>(std::max<uint32_t>(env_.max_inflight, 1u), kMaxInFlightFrames)
                        : 1u;
    active_slot_ = 0u;

    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = queue_family_;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (vk_.create_cmd_pool(device_, &cp_ci, nullptr, &frame_slots_[si].cmd_pool) != VK_SUCCESS) {
            return false;
        }
        VkCommandBufferAllocateInfo cb_ai{};
        cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cb_ai.commandPool = frame_slots_[si].cmd_pool;
        cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_ai.commandBufferCount = 1;
        if (vk_.alloc_cmd_bufs(device_, &cb_ai, &frame_slots_[si].cmd) != VK_SUCCESS) {
            return false;
        }
        if ((env_.profile_level >= 2 || !env_.trace_json_path.empty() || env_.gpu_pass_timing) &&
            timestamp_period_ns_ > 0.0f && timestamp_valid_bits_ > 0u &&
            vk_.create_query_pool && vk_.cmd_reset_query_pool &&
            vk_.cmd_write_timestamp && vk_.get_query_pool_results) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = 2u;
            if (vk_.create_query_pool(device_, &qpci, nullptr, &frame_slots_[si].ts_query_pool) != VK_SUCCESS) {
                frame_slots_[si].ts_query_pool = VK_NULL_HANDLE;
            }
            if (env_.gpu_pass_timing) {
                VkQueryPoolCreateInfo pqpci{};
                pqpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                pqpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
                pqpci.queryCount = FrameSlot::kMaxPassTsQueries;
                if (vk_.create_query_pool(device_, &pqpci, nullptr, &frame_slots_[si].pass_ts_pool) != VK_SUCCESS) {
                    frame_slots_[si].pass_ts_pool = VK_NULL_HANDLE;
                }
            }
        }
    }
    cmd_pool_ = frame_slots_[0].cmd_pool;
    if (xfer_queue_ != VK_NULL_HANDLE && xfer_queue_family_ != UINT32_MAX &&
        has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE) {
        VkCommandPoolCreateInfo xcp_ci{};
        xcp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        xcp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        xcp_ci.queueFamilyIndex = xfer_queue_family_;
        if (vk_.create_cmd_pool(device_, &xcp_ci, nullptr, &xfer_cmd_pool_) == VK_SUCCESS) {
            VkCommandBufferAllocateInfo xcb_ai{};
            xcb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            xcb_ai.commandPool = xfer_cmd_pool_;
            xcb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            xcb_ai.commandBufferCount = max_inflight_;
            if (vk_.alloc_cmd_bufs(device_, &xcb_ai, xfer_cmds_) != VK_SUCCESS) {
                vk_.destroy_cmd_pool(device_, xfer_cmd_pool_, nullptr);
                xfer_cmd_pool_ = VK_NULL_HANDLE;
                for (uint32_t xi = 0; xi < kMaxInFlightFrames; ++xi) {
                    xfer_cmds_[xi] = VK_NULL_HANDLE;
                    xfer_cmd_tl_[xi] = 0u;
                }
            }
        }
    }

    std::vector<uint8_t> init_cache_bytes;
    if (env_.disk_cache) {
        std::string pc_path = pipeline_cache_file_path();
        if (!pc_path.empty()) {
            std::ifstream ifs(pc_path, std::ios::binary | std::ios::ate);
            if (ifs.is_open()) {
                std::streamsize sz = ifs.tellg();
                if (sz > 0 && sz <= (64 * 1024 * 1024)) {
                    init_cache_bytes.resize(static_cast<size_t>(sz));
                    ifs.seekg(0, std::ios::beg);
                    if (!ifs.read(reinterpret_cast<char *>(init_cache_bytes.data()), sz)) {
                        init_cache_bytes.clear();
                    }
                }
            }
        }
    }

    VkPipelineCacheCreateInfo pc_ci{};
    pc_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    if (!init_cache_bytes.empty()) {
        pc_ci.initialDataSize = init_cache_bytes.size();
        pc_ci.pInitialData = init_cache_bytes.data();
    }
    if (vk_.create_pipeline_cache(device_, &pc_ci, nullptr, &pipe_cache_) != VK_SUCCESS) {
        pc_ci.initialDataSize = 0;
        pc_ci.pInitialData = nullptr;
        if (vk_.create_pipeline_cache(device_, &pc_ci, nullptr, &pipe_cache_) != VK_SUCCESS) {
            return false;
        }
    }

    return true;
}

uint32_t VulkanRuntime::find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties mp{};
    vk_.get_mem_props(phys_dev_, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0 &&
            (mp.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool VulkanRuntime::init_arena(size_t bytes) {
    size_t cap = bytes ? bytes : kDefaultArenaBytes;
    const size_t tail_pad = static_cast<size_t>(kDirectSet1DynRangeBytes);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = cap + tail_pad;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (has_bda_) {
        bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vk_.create_buffer(device_, &bci, nullptr, &arena_.slab_buf) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    vk_.get_buf_mem_req(device_, arena_.slab_buf, &req);
    // Prefer HOST_CACHED so CPU readbacks and hashing from arena_.slab_mapped
    // do not stall on uncached / write-combining (WC) memory on discrete/AMD GPUs.
    uint32_t mt = find_mem_type(
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt == UINT32_MAX) {
        mt = find_mem_type(
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt == UINT32_MAX) return false;

    VkMemoryAllocateFlagsInfo afi{};
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (has_bda_) mai.pNext = &afi;

    if (vk_.alloc_mem(device_, &mai, nullptr, &arena_.slab_mem) != VK_SUCCESS) {
        return false;
    }
    if (vk_.bind_buf_mem(device_, arena_.slab_buf, arena_.slab_mem, 0) != VK_SUCCESS) {
        return false;
    }
    if (vk_.map_mem(device_, arena_.slab_mem, 0, cap, 0, &arena_.slab_mapped) != VK_SUCCESS) {
        return false;
    }

    if (has_bda_ && vk_.get_buf_bda) {
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = arena_.slab_buf;
        arena_.slab_bda = vk_.get_buf_bda(device_, &bdai);
    }

    arena_.capacity = cap;
    arena_.head = 0;
    arena_.tail = 0;
    arena_.batch_start_offset = 0;
    arena_.batch_has_allocs = false;
    arena_.wrapped = false;
    arena_.current_batch_id = 1;
    return true;
}

bool VulkanRuntime::init_compute_descriptors() {
    VkDescriptorSetLayoutBinding s0_bindings[5] = {};
    const uint32_t s0_slots[5] = {0u, 1u, 2u, 14u, 15u};
    for (uint32_t i = 0; i < 5u; ++i) {
        s0_bindings[i].binding = s0_slots[i];
        s0_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        s0_bindings[i].descriptorCount = 1;
        s0_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo s0_ci{};
    s0_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    s0_ci.bindingCount = 5u;
    s0_ci.pBindings = s0_bindings;
    if (vk_.create_desc_set_layout(device_, &s0_ci, nullptr, &set0_layout_) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetLayoutBinding s1_bindings[kMaxSrtSsboBindings] = {};
    for (uint32_t i = 0; i < kMaxSrtSsboBindings; ++i) {
        s1_bindings[i].binding = i;
        s1_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        s1_bindings[i].descriptorCount = 1;
        s1_bindings[i].stageFlags =
            VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    }

    VkDescriptorSetLayoutCreateInfo s1_ci{};
    s1_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    s1_ci.bindingCount = kMaxSrtSsboBindings;
    s1_ci.pBindings = s1_bindings;
    if (vk_.create_desc_set_layout(device_, &s1_ci, nullptr, &set1_layout_) != VK_SUCCESS) {
        return false;
    }

    /* Set 2: Compute Textures (B0) & Samplers (B1). */
    VkDescriptorSetLayoutBinding s2_bindings[2] = {};
    s2_bindings[0].binding = 0u;
    s2_bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    s2_bindings[0].descriptorCount = VULKEND_MAX_GFX_TEXTURES;
    s2_bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    s2_bindings[1].binding = 1u;
    s2_bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    s2_bindings[1].descriptorCount = VULKEND_MAX_GFX_SAMPLERS;
    s2_bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo s2_ci{};
    s2_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    s2_ci.bindingCount = 2u;
    s2_ci.pBindings = s2_bindings;
    if (vk_.create_desc_set_layout(device_, &s2_ci, nullptr, &set2_layout_) != VK_SUCCESS) {
        return false;
    }

    /* Set 3: Storage Images (B0..B7) + WLS SSBO (B8) + TLS SSBO (B9). */
    VkDescriptorSetLayoutBinding s3_bindings[10] = {};
    for (uint32_t i = 0; i < 8u; ++i) {
        s3_bindings[i].binding = i;
        s3_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        s3_bindings[i].descriptorCount = 1u;
        s3_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    for (uint32_t i = 8u; i < 10u; ++i) {
        s3_bindings[i].binding = i;
        s3_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        s3_bindings[i].descriptorCount = 1u;
        s3_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo s3_ci{};
    s3_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    s3_ci.bindingCount = 10u;
    s3_ci.pBindings = s3_bindings;
    if (vk_.create_desc_set_layout(device_, &s3_ci, nullptr, &set3_layout_) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetLayout layouts[4] = {set0_layout_, set1_layout_, set2_layout_, set3_layout_};
    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 4;
    pl_ci.pSetLayouts = layouts;
    if (vk_.create_pipeline_layout(device_, &pl_ci, nullptr, &compute_layout_) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorPoolSize pool_sizes[5] = {};
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_sizes[0].descriptorCount = 1024u * (7u + kMaxSrtSsboBindings);
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    pool_sizes[1].descriptorCount = 1024u * VULKEND_MAX_GFX_TEXTURES;
    pool_sizes[2].type = VK_DESCRIPTOR_TYPE_SAMPLER;
    pool_sizes[2].descriptorCount = 1024u * VULKEND_MAX_GFX_SAMPLERS;
    pool_sizes[3].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pool_sizes[3].descriptorCount = 1024u * 8u;
    pool_sizes[4].type = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
    pool_sizes[4].descriptorCount = 1024u * VULKEND_MAX_COLOR_RTS;

    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT |
                  (has_bindless_ ? static_cast<VkDescriptorPoolCreateFlags>(VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) : 0u);
    dp_ci.maxSets = 4096u;
    dp_ci.poolSizeCount = 5;
    dp_ci.pPoolSizes = pool_sizes;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (vk_.create_desc_pool(device_, &dp_ci, nullptr, &frame_slots_[si].desc_pool) != VK_SUCCESS) {
            return false;
        }
    }
    desc_pool_ = frame_slots_[0].desc_pool;

    return true;
}

bool VulkanRuntime::init_graphics_descriptors() {
    VkDescriptorSetLayoutBinding s0[5] = {};
    const uint32_t gfx_s0_slots[5] = {0u, 1u, 2u, 14u, 15u};
    for (uint32_t i = 0; i < 5u; ++i) {
        s0[i].binding = gfx_s0_slots[i];
        s0[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        s0[i].descriptorCount = 1;
        s0[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo s0_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    if (has_push_desc_) {
        s0_ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    }
    s0_ci.bindingCount = 5u;
    s0_ci.pBindings = s0;
    if (vk_.create_desc_set_layout(device_, &s0_ci, nullptr, &gfx_set0_layout_) != VK_SUCCESS) {
        if (has_push_desc_) {
            has_push_desc_ = false;
            s0_ci.flags = 0;
            if (vk_.create_desc_set_layout(device_, &s0_ci, nullptr, &gfx_set0_layout_) != VK_SUCCESS) {
                return false;
            }
        } else {
            return false;
        }
    }

    VkDescriptorSetLayoutBinding s2[2] = {};
    s2[0].binding = 0;
    s2[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    s2[0].descriptorCount = VULKEND_MAX_GFX_TEXTURES;
    s2[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    s2[1].binding = 1;
    s2[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    s2[1].descriptorCount = VULKEND_MAX_GFX_SAMPLERS;
    s2[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorBindingFlags s2_bflags[2] = {
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
    };
    VkDescriptorSetLayoutBindingFlagsCreateInfo s2_bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    s2_bfci.bindingCount = 2;
    s2_bfci.pBindingFlags = s2_bflags;
    VkDescriptorSetLayoutCreateInfo s2_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    if (has_bindless_) {
        s2_ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        s2_ci.pNext = &s2_bfci;
    }
    s2_ci.bindingCount = 2;
    s2_ci.pBindings = s2;
    if (vk_.create_desc_set_layout(device_, &s2_ci, nullptr, &gfx_set2_layout_) != VK_SUCCESS) {
        if (has_bindless_) {
            has_bindless_ = false;
            s2_ci.flags = 0;
            s2_ci.pNext = nullptr;
            if (vk_.create_desc_set_layout(device_, &s2_ci, nullptr, &gfx_set2_layout_) != VK_SUCCESS) {
                return false;
            }
        } else {
            return false;
        }
    }

    VkDescriptorSetLayoutBinding s3[VULKEND_MAX_COLOR_RTS] = {};
    for (uint32_t i = 0; i < VULKEND_MAX_COLOR_RTS; ++i) {
        s3[i].binding = 10u + i;
        s3[i].descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        s3[i].descriptorCount = 1;
        s3[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo s3_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    s3_ci.bindingCount = VULKEND_MAX_COLOR_RTS;
    s3_ci.pBindings = s3;
    if (vk_.create_desc_set_layout(device_, &s3_ci, nullptr, &gfx_set3_layout_) != VK_SUCCESS) {
        return false;
    }

    use_gfx_set1_dynamic_ = (max_desc_set_ssbo_dynamic_ >= kMaxSrtSsboBindings &&
                             arena_.slab_buf != VK_NULL_HANDLE &&
                             max_storage_buffer_range_ >= kDirectSet1DynRangeBytes);
    if (use_gfx_set1_dynamic_) {
        VkDescriptorSetLayoutBinding s1_dyn[kMaxSrtSsboBindings] = {};
        for (uint32_t i = 0u; i < kMaxSrtSsboBindings; ++i) {
            s1_dyn[i].binding = i;
            s1_dyn[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
            s1_dyn[i].descriptorCount = 1u;
            s1_dyn[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        }
        VkDescriptorSetLayoutCreateInfo s1d_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        s1d_ci.bindingCount = kMaxSrtSsboBindings;
        s1d_ci.pBindings = s1_dyn;
        if (vk_.create_desc_set_layout(device_, &s1d_ci, nullptr, &gfx_set1_layout_) == VK_SUCCESS) {
            direct_set1_dyn_range_ = kDirectSet1DynRangeBytes;
        } else {
            use_gfx_set1_dynamic_ = false;
            gfx_set1_layout_ = VK_NULL_HANDLE;
        }
    }
    VkDescriptorSetLayout eff_gfx_set1_layout =
        use_gfx_set1_dynamic_ ? gfx_set1_layout_ : set1_layout_;

    VkDescriptorSetLayout layouts[4] = {
        gfx_set0_layout_, eff_gfx_set1_layout, gfx_set2_layout_, gfx_set3_layout_};
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount = 4;
    pl_ci.pSetLayouts = layouts;
    if (vk_.create_pipeline_layout(device_, &pl_ci, nullptr, &graphics_layout_) != VK_SUCCESS) {
        return false;
    }

    /* Phase 8E: Persistent descriptor pool for zero-allocation steady-state Set 1/2/3 binding */
    VkDescriptorPoolSize psizes[4] = {};
    psizes[0] = {use_gfx_set1_dynamic_ ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
                                       : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 16u * kMaxSrtSsboBindings};
    psizes[1] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 512u * VULKEND_MAX_GFX_TEXTURES};
    psizes[2] = {VK_DESCRIPTOR_TYPE_SAMPLER, 512u * VULKEND_MAX_GFX_SAMPLERS};
    psizes[3] = {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 512u * VULKEND_MAX_COLOR_RTS};
    VkDescriptorPoolCreateInfo p_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    p_ci.flags = has_bindless_ ? static_cast<VkDescriptorPoolCreateFlags>(VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) : 0u;
    p_ci.maxSets = 1024u;
    p_ci.poolSizeCount = 4u;
    p_ci.pPoolSizes = psizes;
    if (vk_.create_desc_pool(device_, &p_ci, nullptr, &persistent_desc_pool_) == VK_SUCCESS) {
        VkDescriptorSetAllocateInfo s1_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        s1_ai.descriptorPool = persistent_desc_pool_;
        s1_ai.descriptorSetCount = 1u;
        s1_ai.pSetLayouts = &eff_gfx_set1_layout;
        (void)vk_.alloc_desc_sets(device_, &s1_ai, &persistent_set1_);
        populate_persistent_gfx_set1_locked();
    }
    return true;
}

void VulkanRuntime::populate_persistent_gfx_set1_locked() {
    if (!use_gfx_set1_dynamic_ || persistent_set1_ == VK_NULL_HANDLE ||
        arena_.slab_buf == VK_NULL_HANDLE || direct_set1_dyn_range_ == 0u) {
        return;
    }
    VkDescriptorBufferInfo bi{arena_.slab_buf, 0u, direct_set1_dyn_range_};
    VkWriteDescriptorSet ws[kMaxSrtSsboBindings] = {};
    for (uint32_t i = 0u; i < kMaxSrtSsboBindings; ++i) {
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[i].dstSet = persistent_set1_;
        ws[i].dstBinding = i;
        ws[i].descriptorCount = 1u;
        ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        ws[i].pBufferInfo = &bi;
    }
    vk_.update_desc_sets(device_, kMaxSrtSsboBindings, ws, 0u, nullptr);
}

void VulkanRuntime::reset_persistent_desc_caches_locked() {
    cached_gfx_set2_.clear();
    cached_gfx_set3_.clear();
    if (batch_.cmd != VK_NULL_HANDLE) {
        persistent_desc_reset_pending_ = true;
        return;
    }
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (frame_slots_[si].in_flight) {
            persistent_desc_reset_pending_ = true;
            return;
        }
    }
    persistent_desc_reset_pending_ = false;
    persistent_set1_ = VK_NULL_HANDLE;
    if (persistent_desc_pool_ != VK_NULL_HANDLE && vk_.reset_desc_pool) {
        vk_.reset_desc_pool(device_, persistent_desc_pool_, 0);
        VkDescriptorSetAllocateInfo s1_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        s1_ai.descriptorPool = persistent_desc_pool_;
        s1_ai.descriptorSetCount = 1u;
        VkDescriptorSetLayout eff_s1 = use_gfx_set1_dynamic_ ? gfx_set1_layout_ : set1_layout_;
        s1_ai.pSetLayouts = &eff_s1;
        (void)vk_.alloc_desc_sets(device_, &s1_ai, &persistent_set1_);
        populate_persistent_gfx_set1_locked();
    }
}

VkDescriptorSet VulkanRuntime::acquire_persistent_gfx_set2_locked(
    const VkImageView views[VULKEND_MAX_GFX_TEXTURES],
    const VkSampler samplers[VULKEND_MAX_GFX_SAMPLERS],
    vulkend_stats_t *stats) {
    if (persistent_desc_pool_ == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    uint64_t h = fnv1a_bytes_64(views, sizeof(VkImageView) * VULKEND_MAX_GFX_TEXTURES);
    h ^= fnv1a_bytes_64(samplers, sizeof(VkSampler) * VULKEND_MAX_GFX_SAMPLERS) * 0x9e3779b97f4a7c15ULL;
    auto it = cached_gfx_set2_.find(h);
    if (it != cached_gfx_set2_.end()) {
        if (stats) stats->bindless_tex_hits++;
        prof_totals_.bindless_tex_hits++;
        return it->second;
    }
    if (cached_gfx_set2_.size() >= 480u) {
        return VK_NULL_HANDLE;
    }
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = persistent_desc_pool_;
    ai.descriptorSetCount = 1u;
    ai.pSetLayouts = &gfx_set2_layout_;
    if (vk_.alloc_desc_sets(device_, &ai, &ds) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    if (stats) stats->desc_set_allocs++;
    prof_totals_.desc_set_allocs++;
    VkDescriptorImageInfo s2_imgs[VULKEND_MAX_GFX_TEXTURES] = {};
    for (uint32_t i = 0; i < VULKEND_MAX_GFX_TEXTURES; ++i) {
        s2_imgs[i].imageView = views[i];
        s2_imgs[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    VkDescriptorImageInfo s2_samps[VULKEND_MAX_GFX_SAMPLERS] = {};
    for (uint32_t i = 0; i < VULKEND_MAX_GFX_SAMPLERS; ++i) {
        s2_samps[i].sampler = samplers[i];
    }
    VkWriteDescriptorSet w[2] = {};
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = ds;
    w[0].dstBinding = 0;
    w[0].descriptorCount = VULKEND_MAX_GFX_TEXTURES;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = s2_imgs;
    w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet = ds;
    w[1].dstBinding = 1;
    w[1].descriptorCount = VULKEND_MAX_GFX_SAMPLERS;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[1].pImageInfo = s2_samps;
    vk_.update_desc_sets(device_, 2, w, 0, nullptr);
    cached_gfx_set2_[h] = ds;
    return ds;
}

VkDescriptorSet VulkanRuntime::acquire_persistent_gfx_set3_locked(
    const VkDescriptorImageInfo inputs[VULKEND_MAX_COLOR_RTS],
    vulkend_stats_t *stats) {
    if (persistent_desc_pool_ == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    uint64_t h = fnv1a_bytes_64(inputs, sizeof(VkDescriptorImageInfo) * VULKEND_MAX_COLOR_RTS);
    auto it = cached_gfx_set3_.find(h);
    if (it != cached_gfx_set3_.end()) {
        return it->second;
    }
    if (cached_gfx_set3_.size() >= 480u) {
        return VK_NULL_HANDLE;
    }
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = persistent_desc_pool_;
    ai.descriptorSetCount = 1u;
    ai.pSetLayouts = &gfx_set3_layout_;
    if (vk_.alloc_desc_sets(device_, &ai, &ds) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    if (stats) stats->desc_set_allocs++;
    prof_totals_.desc_set_allocs++;
    VkWriteDescriptorSet w[VULKEND_MAX_COLOR_RTS] = {};
    for (uint32_t i = 0; i < VULKEND_MAX_COLOR_RTS; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = ds;
        w[i].dstBinding = 10u + i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        w[i].pImageInfo = &inputs[i];
    }
    vk_.update_desc_sets(device_, VULKEND_MAX_COLOR_RTS, w, 0, nullptr);
    cached_gfx_set3_[h] = ds;
    return ds;
}

void VulkanRuntime::init_env_config() {
    auto env_int = [](const char *name, int def_val) -> int {
        const char *e = std::getenv(name);
        return (e && e[0] != '\0') ? std::atoi(e) : def_val;
    };
    auto env_bool = [](const char *name, bool def_val) -> bool {
        const char *e = std::getenv(name);
        if (!e || e[0] == '\0') return def_val;
        return e[0] != '0';
    };

    env_.exec_debug = env_int("PANTHOR_EXEC_DEBUG", 0);
    env_.vulkend_debug = env_bool("VULKEND_DEBUG", false);
    env_.strict_emu = env_bool("PANTHOR_STRICT_EMU", false);
    if (const char *lmt = std::getenv("PANTHOR_VULKEND_LOCKSTEP_MAX_COMPUTE_THREADS");
        lmt && lmt[0] != '\0') {
        char *endp = nullptr;
        unsigned long long v = std::strtoull(lmt, &endp, 0);
        if (endp && endp != lmt) {
            env_.lockstep_max_compute_threads = static_cast<uint64_t>(v);
        }
    }
    env_.profile_level = env_int("VULKEND_PROFILE", 0);
    if (const char *dp = std::getenv("PANTHOR_DUMP_PASSES"); dp && dp[0] != '\0') {
        env_.dump_passes = true;
        env_.dump_passes_dir = dp;
        env_.dump_on_signal = env_bool("PANTHOR_DUMP_ON_SIGNAL", false);
        env_.dump_signal = env_int("PANTHOR_DUMP_SIGNAL", SIGUSR2);
        env_.dump_passes_raw = env_bool("PANTHOR_DUMP_RAW", false);
        env_.dump_passes_ssbos = env_bool("PANTHOR_DUMP_SSBOS", false);
        if (const char *dm = std::getenv("PANTHOR_DUMP_PASSES_MODE"); dm && dm[0] != '\0') {
            env_.dump_passes_meta_only = (std::strcmp(dm, "meta") == 0);
        }
        if (const char *ds = std::getenv("PANTHOR_DUMP_PASSES_SEQ"); ds && ds[0] != '\0') {
            const char *p = ds;
            while (*p != '\0') {
                while (*p == ' ' || *p == ',' || *p == '\t') ++p;
                if (*p == '\0') break;
                char *end1 = nullptr;
                unsigned long long lo = std::strtoull(p, &end1, 0);
                if (end1 == p) break;
                unsigned long long hi = lo;
                p = end1;
                if (*p == '-') {
                    ++p;
                    char *end2 = nullptr;
                    const unsigned long long parsed_hi = std::strtoull(p, &end2, 0);
                    if (end2 != p) {
                        hi = parsed_hi;
                        p = end2;
                    }
                }
                if (hi < lo) std::swap(hi, lo);
                env_.dump_passes_seq_ranges.emplace_back(static_cast<uint64_t>(lo),
                                                         static_cast<uint64_t>(hi));
            }
            env_.dump_passes_seq_filter = !env_.dump_passes_seq_ranges.empty();
        }
        const int cnt = env_int("PANTHOR_DUMP_PASSES_COUNT", env_.dump_on_signal ? 16 : 0);
        env_.dump_passes_count = (cnt > 0) ? static_cast<uint32_t>(cnt) : 0u;
        if (env_.dump_on_signal) {
            install_dump_passes_signal(env_.dump_signal, env_.dump_passes_count);
            std::fprintf(stderr, "[vulkend:dump] armed sig=%d count=%u dir=%s\n",
                         env_.dump_signal, env_.dump_passes_count, env_.dump_passes_dir.c_str());
        }
    }
    env_.coalesce_draws = env_bool("VULKEND_COALESCE_DRAWS", true);
    env_.batch_msaa = env_bool("VULKEND_BATCH_MSAA", true);
    env_.lazy_d2h = env_bool("VULKEND_LAZY_D2H", true);
    /* v239 S3.1: Default ON now that v238 S2.3 PanVK slab-BO safe_cap clamping
     * (bo_clamp_overlap_skips) prevents false adjacent-surface overlap cascades.
     * Kill-switch via VULKEND_LAZY_NO_MMAP_D2H=0. */
    env_.lazy_no_mmap_d2h = env_bool("VULKEND_LAZY_NO_MMAP_D2H", true);
    /* v239 S3.2: Promote zero-readback, zero-UMA CSF SYNC_SET/SYNC_ADD flushes
     * (VULKEND_FLUSH_SYNC_LAZY_MSAA) to async timeline submits instead of blocking
     * on vkWaitSemaphores. Kill-switch via VULKEND_ASYNC_ZERO_RB_SYNC=0. */
    env_.async_zero_rb_sync = env_bool("VULKEND_ASYNC_ZERO_RB_SYNC", true);
    env_.uma_zerocopy = env_bool("VULKEND_UMA_ZEROCOPY", true);
    env_.bo_gen_tracking = env_bool("VULKEND_BO_GEN_TRACKING", true);
    /* Default ON (host-verified on AMD RADV and Lavapipe); kill-switch via VULKEND_WRITE_WATCH=0. */
    env_.write_watch = env_bool("VULKEND_WRITE_WATCH", true);
    env_.write_watch_uma = env_bool("VULKEND_WRITE_WATCH_UMA", true);
    env_.write_watch_mode = WriteWatchMode::kMprotect;
    if (const char *wwm = std::getenv("VULKEND_WRITE_WATCH_MODE"); wwm && wwm[0] != '\0') {
        if (std::strcmp(wwm, "uffd") == 0) env_.write_watch_mode = WriteWatchMode::kUffd;
        else if (std::strcmp(wwm, "auto") == 0) env_.write_watch_mode = WriteWatchMode::kAuto;
    }
    env_.srdt_cache = env_bool("VULKEND_SRDT_CACHE", true);
    env_.disk_cache = env_bool("VULKEND_DISK_CACHE", true);
    if (const char *pcd = std::getenv("VULKEND_PIPELINE_CACHE_DIR"); pcd && pcd[0] != '\0') {
        env_.pipeline_cache_dir = pcd;
    }
    int mb = env_int("VULKEND_RESIDENT_BUDGET_MB", 512);
    if (mb < 16) mb = 16;
    if (mb > 4096) mb = 4096;
    env_.resident_budget_bytes = static_cast<size_t>(mb) * 1024u * 1024u;
    int srt_mb = env_int("VULKEND_SRT_TABLE_CACHE_MAX_MB", 16);
    if (srt_mb < 1) srt_mb = 1;
    if (srt_mb > 512) srt_mb = 512;
    env_.srt_table_cache_max_bytes = static_cast<size_t>(srt_mb) * 1024u * 1024u;
    int inflight = env_int("VULKEND_MAX_INFLIGHT", static_cast<int>(kMaxInFlightFrames));
    if (inflight < 1) inflight = 1;
    if (inflight > static_cast<int>(kMaxInFlightFrames)) inflight = static_cast<int>(kMaxInFlightFrames);
    env_.max_inflight = static_cast<uint32_t>(inflight);
    /* Default ON (host-verified on AMD RADV and Lavapipe); kill-switch via VULKEND_WSI_ZEROCOPY=0. */
    env_.wsi_zerocopy = env_bool("VULKEND_WSI_ZEROCOPY", true);
    /* v222 P3.4: Default 64 atomically checkpoints perfetto_trace.json via .tmp+rename
     * so CI timeouts (SIGTERM/SIGKILL) retain all completed batches; set 0 to disable. */
    int flush_n = env_int("VULKEND_TRACE_FLUSH_EVERY_N", 64);
    if (flush_n < 0) flush_n = 0;
    env_.trace_flush_every_n = static_cast<uint32_t>(flush_n);
    int max_ev = env_int("VULKEND_TRACE_MAX_EVENTS", 1000000);
    if (max_ev < 1024) max_ev = 1024;
    env_.trace_max_events = static_cast<uint32_t>(max_ev);
    env_.demand_d2h = env_bool("VULKEND_DEMAND_D2H", false);
    env_.async_sync = env_bool("VULKEND_ASYNC_SYNC", true);
    env_.gpu_detile = env_bool("VULKEND_GPU_DETILE", true);
    if (const char *v = std::getenv("VULKEND_GPU_AFBC_ENCODE")) {
        env_.gpu_afbc_encode_override = (v[0] != '\0' && v[0] != '0' && v[0] != 'f' && v[0] != 'F') ? 1 : 0;
    } else {
        env_.gpu_afbc_encode_override = -1;
    }
    env_.gpu_afbc_encode = (env_.gpu_afbc_encode_override == 1);
    env_.spv_disk_cache = env_bool("VULKEND_SPV_DISK_CACHE", false);
    env_.srdt_audit = env_bool("VULKEND_SRDT_AUDIT", false);
    env_.trace_subspans = env_bool("VULKEND_TRACE_SUBSPANS", false);
    if (const char *tj = std::getenv("VULKEND_TRACE_JSON"); tj && tj[0] != '\0') {
        env_.trace_json_path = tj;
        trace_t0_us_ = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }
    env_.force_fs_buf_bda_rw = env_bool("VULKEND_FORCE_FS_BUF_BDA_RW", false);
    env_.force_tex_bda_rw = env_bool("VULKEND_FORCE_TEX_BDA_RW", false);
    env_.force_indirect_bda_rw = env_bool("VULKEND_FORCE_INDIRECT_BDA_RW", false);
    env_.allow_nterp_fallback = env_bool("PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK", false);
    env_.eds_enabled = env_bool("VULKEND_EDS", true);
    env_.push_desc_enabled = env_bool("VULKEND_PUSH_DESC", true);
    env_.bindless_enabled = env_bool("VULKEND_BINDLESS", true);
    env_.async_prelift = env_bool("VULKEND_ASYNC_PRELIFT", true);
    env_.mt_record = env_bool("VULKEND_MT_RECORD", true);
    {
        int thr = env_int("VULKEND_MT_RECORD_THRESHOLD", 256);
        env_.mt_record_threshold = (thr > 0) ? static_cast<uint32_t>(thr) : 256u;
        uint32_t hw = std::thread::hardware_concurrency();
        int def_threads = static_cast<int>(std::min<uint32_t>(4u, std::max<uint32_t>(2u, hw / 2u)));
        int req_threads = env_int("VULKEND_MT_RECORD_THREADS", def_threads);
        if (req_threads < 2) req_threads = 2;
        if (req_threads > 4) req_threads = 4;
        env_.mt_record_threads = static_cast<uint32_t>(req_threads);
    }
    if (const char *mc = std::getenv("VULKEND_UMA_MAX_CHUNK_BYTES"); mc && mc[0]) {
        unsigned long long v = std::strtoull(mc, nullptr, 0);
        if (v >= 4096ULL) env_.uma_max_chunk_bytes = static_cast<size_t>(v);
    }
    env_.exit_diag = env_bool("VULKEND_EXIT_DIAG", false);
    if (env_.exit_diag) {
        install_exit_diag_terminate_handler();
    }
    env_.gpl_enabled = env_bool("VULKEND_GPL", false);
    env_.gpl_fast_link = env_bool("VULKEND_GPL_FAST_LINK", true);
    env_.shader_object_enabled = env_bool("VULKEND_SHADER_OBJECT", false);
    env_.comp_g2g_bda = env_bool("VULKEND_COMP_G2G_BDA", true);
    env_.linear_uma_rt = env_bool("VULKEND_LINEAR_UMA_RT", true);
    /* P7.1 (v157): Verified +194 FPS on DX11 with zero flickering; default ON. */
    env_.selective_optimal_rt = env_bool("VULKEND_SELECTIVE_OPTIMAL_RT", true);
    /* P9.1 (v159): Direct-to-swapchain rendering on Path B (zero vkCmdCopyImage); default ON. */
    env_.host_present_direct = env_bool("VULKEND_HOST_PRESENT_DIRECT", true);
    env_.direct_desc_fastpath = env_bool("VULKEND_DIRECT_DESC_FASTPATH", true);
    env_.direct_pka_aligned4 = env_bool("VULKEND_DIRECT_PKA_ALIGNED4", true);
    env_.async_uma_writes = env_bool("VULKEND_ASYNC_UMA_WRITES", true);
    env_.fast_uma_desc = env_bool("VULKEND_FAST_UMA_DESC", false);
    env_.persistent_gpu_pt = env_bool("VULKEND_PERSISTENT_GPU_PT", env_.fast_uma_desc);
    env_.gpu_pass_timing = env_bool("VULKEND_GPU_PASS_TIMING", false);
    env_.diag_g2g_ww = env_bool("VULKEND_DIAG_G2G_WW", false);
    env_.lazy_udmabuf = env_bool("VULKEND_LAZY_UDMABUF", true);
    {
        int lcmb = env_int("VULKEND_LAZY_UDMABUF_CHUNK_MB", 8);
        if (lcmb < 1) lcmb = 1;
        if (lcmb > 64) lcmb = 64;
        env_.lazy_udmabuf_chunk_bytes = static_cast<size_t>(lcmb) * 1024u * 1024u;
    }
    env_.bda_tlb = env_bool("VULKEND_BDA_TLB", true);
    env_.async_xfer_queue = env_bool("VULKEND_ASYNC_XFER_QUEUE", false);
    env_.exec_lock_split = env_bool("VULKEND_EXEC_LOCK_SPLIT", true);
    env_.timeline_spin_backoff = env_bool("VULKEND_TIMELINE_SPIN_BACKOFF", false);
    env_.timeline_marker_poll = env_bool("VULKEND_TIMELINE_MARKER_POLL", true);
    /* v158: Default lazy_flush OFF on both Path A and Path B (v157 0837 vs 0835 proved
     * VULKEND_LAZY_FLUSH=0 adds +445 FPS on Path B VK with zero DX11 regression).
     * Explicit VULKEND_LAZY_FLUSH=1 remains available as an opt-in switch. */
    const char *lf_env = std::getenv("VULKEND_LAZY_FLUSH");
    env_.lazy_flush_explicit = (lf_env != nullptr && lf_env[0] != '\0');
    env_.lazy_flush = env_bool("VULKEND_LAZY_FLUSH", false);
    if (const char *spin_e = std::getenv("VULKEND_TIMELINE_SPIN_US"); spin_e && spin_e[0] != '\0') {
        const int v = std::atoi(spin_e);
        env_.timeline_spin_us = (v > 0) ? static_cast<uint32_t>(std::min(v, 5000)) : 0u;
        env_.timeline_spin_us_set = true;
    } else {
        env_.timeline_spin_us = 300u;
        env_.timeline_spin_us_set = false;
    }
    if (env_.strict_emu || cfg_.mode != VULKEND_MODE_VULKAN_ONLY) {
        env_.fast_uma_desc = false;
        env_.persistent_gpu_pt = false;
    }
}

std::string VulkanRuntime::pipeline_cache_file_path() const {
    std::string dir = env_.pipeline_cache_dir;
    if (dir.empty()) {
        if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
            dir = std::string(xdg) + "/libpanthor";
        } else if (const char *home = std::getenv("HOME"); home && home[0] != '\0') {
            dir = std::string(home) + "/.cache/libpanthor";
        }
    }
    if (dir.empty()) return {};
    char fname[128];
    std::snprintf(fname, sizeof(fname), "/vk_pipeline_cache_%04x_%04x.bin",
                  phys_vendor_id_, phys_device_id_);
    return dir + fname;
}

void VulkanRuntime::save_pipeline_cache_to_disk() const {
    if (!env_.disk_cache || pipe_cache_ == VK_NULL_HANDLE || !vk_.get_pipeline_cache_data) return;
    std::string path = pipeline_cache_file_path();
    if (path.empty()) return;
    size_t sz = 0;
    if (vk_.get_pipeline_cache_data(device_, pipe_cache_, &sz, nullptr) != VK_SUCCESS || sz == 0u || sz > (64u << 20)) {
        return;
    }
    std::vector<uint8_t> data(sz);
    if (vk_.get_pipeline_cache_data(device_, pipe_cache_, &sz, data.data()) != VK_SUCCESS || sz == 0u) {
        return;
    }
    for (size_t pos = 1; pos < path.size(); ++pos) {
        if (path[pos] == '/') {
            std::string sub = path.substr(0, pos);
            ::mkdir(sub.c_str(), 0755);
        }
    }
    std::string tmp_path = path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (ofs.is_open()) {
        ofs.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(sz));
        ofs.close();
        if (ofs.good()) {
            std::rename(tmp_path.c_str(), path.c_str());
        } else {
            std::remove(tmp_path.c_str());
        }
    }
}

uint64_t VulkanRuntime::trace_now_us() const {
    const uint64_t now_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    return now_us >= trace_t0_us_ ? (now_us - trace_t0_us_) : 0ULL;
}

uint64_t VulkanRuntime::external_trace_now_us() const {
    if (!tracing_enabled()) return 0ULL;
    const uint64_t t = trace_now_us();
    return t ? t : 1ULL;
}

void VulkanRuntime::record_external_trace_slice(
    const char *name, const char *cat, uint32_t tid,
    uint64_t ts_us, uint64_t dur_us,
    const char *k0, uint64_t v0,
    const char *k1, uint64_t v1) {
    if (!tracing_enabled()) return;
    record_trace_slice_locked(name, cat, tid, ts_us, dur_us, 0u, 0u, false, k0, v0, k1, v1);
}

uint32_t VulkanRuntime::count_inflight_slots_locked() const {
    uint32_t n = 0u;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (frame_slots_[si].in_flight) ++n;
    }
    return n;
}

uint32_t VulkanRuntime::count_dirty_surfaces_locked() const {
    uint32_t n = 0u;
    for (const auto &kv : resident_surfaces_) {
        if (kv.second.dirty_on_gpu) ++n;
    }
    return n;
}

void VulkanRuntime::record_trace_slice_locked(
    const char *name, const char *cat, uint32_t tid,
    uint64_t ts_us, uint64_t dur_us,
    uint32_t slot, uint32_t kicks, bool has_slot_args,
    const char *k0, uint64_t v0,
    const char *k1, uint64_t v1,
    const char *k2, uint64_t v2,
    const char *k3, uint64_t v3,
    const char *k4, uint64_t v4,
    const char *k5, uint64_t v5,
    const char *k6, uint64_t v6,
    const char *k7, uint64_t v7) {
    if (!tracing_enabled()) return;
    std::lock_guard<std::mutex> tlk(trace_mu_);
    if (trace_events_.size() >= env_.trace_max_events) return;
    TraceEvent ev{};
    ev.name = name ? name : "";
    ev.cat = cat ? cat : "vulkend";
    ev.ph = 'X';
    ev.tid = tid;
    ev.ts_us = ts_us;
    ev.dur_us = dur_us;
    ev.slot = slot;
    ev.kicks = kicks;
    ev.has_slot_args = has_slot_args;
    uint8_t n = 0;
    auto push_arg = [&](const char *k, uint64_t v) {
        if (k && n < 8u) {
            ev.extra_keys[n] = k;
            ev.extra_vals[n] = v;
            ++n;
        }
    };
    push_arg(k0, v0);
    push_arg(k1, v1);
    push_arg(k2, v2);
    push_arg(k3, v3);
    push_arg(k4, v4);
    push_arg(k5, v5);
    push_arg(k6, v6);
    push_arg(k7, v7);
    ev.extra_count = n;
    trace_events_.push_back(ev);
}

void VulkanRuntime::record_external_trace_counter(const char *name, const char *key, uint64_t val) {
    if (!tracing_enabled() || !name || !key) return;
    record_trace_counter_locked(name, trace_now_us(), key, val);
}

void VulkanRuntime::set_external_mmu_stats(uint64_t tlb_hits, uint64_t tlb_misses, uint64_t lpae_walks) {
    prof_totals_.ext_tlb_hits = tlb_hits;
    prof_totals_.ext_tlb_misses = tlb_misses;
    prof_totals_.ext_lpae_walks = lpae_walks;
    if (tracing_enabled()) {
        const uint64_t now = trace_now_us();
        record_trace_counter_locked("mmu_tlb_hits", now, "count", tlb_hits);
        record_trace_counter_locked("mmu_tlb_misses", now, "count", tlb_misses);
        record_trace_counter_locked("mmu_lpae_walks", now, "count", lpae_walks);
    }
}

void VulkanRuntime::record_frame_rusage_counters() {
    if (!tracing_enabled()) return;
    const uint64_t now = trace_now_us();
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        record_trace_counter_locked("rusage_minflt", now, "count", static_cast<uint64_t>(ru.ru_minflt));
        record_trace_counter_locked("rusage_nivcsw", now, "count", static_cast<uint64_t>(ru.ru_nivcsw));
    }
    if (FILE *fp = std::fopen("/proc/self/statm", "r")) {
        unsigned long size_pages = 0, rss_pages = 0;
        if (std::fscanf(fp, "%lu %lu", &size_pages, &rss_pages) == 2) {
            const long pg = sysconf(_SC_PAGESIZE);
            const uint64_t rss_mb = (pg > 0) ? ((static_cast<uint64_t>(rss_pages) * static_cast<uint64_t>(pg)) >> 20) : 0ULL;
            record_trace_counter_locked("rss_mb", now, "mb", rss_mb);
        }
        std::fclose(fp);
    }
}

void VulkanRuntime::get_prof_breakdown(vulkend_prof_breakdown_t *out) const {
    if (!out) return;
    out->exec_gfx_total_ms = prof_totals_.exec_gfx_total_ms;
    out->rt_setup_ms = prof_totals_.rt_setup_ms;
    out->tex_upload_ms = prof_totals_.tex_upload_ms;
    out->rt_preload_ms = prof_totals_.rt_preload_ms;
    out->srdt_parse_ms = prof_totals_.srdt_parse_ms;
    out->vb_ib_ms = prof_totals_.vb_ib_ms;
    out->desc_parse_net_ms = prof_totals_.desc_parse_net_ms;
    out->shader_lift_ms = prof_totals_.shader_lift_ms;
    out->pso_lookup_ms = prof_totals_.pso_lookup_ms;
    out->h2d_upload_ms = prof_totals_.h2d_upload_ms;
    out->cmd_record_ms = prof_totals_.cmd_record_ms;
    out->ext_tlb_hits = prof_totals_.ext_tlb_hits;
    out->ext_tlb_misses = prof_totals_.ext_tlb_misses;
    out->ext_lpae_walks = prof_totals_.ext_lpae_walks;
    out->flush_sync_wait = prof_totals_.flush_sync_wait;
    out->tex_comp_flush_skips = prof_totals_.tex_comp_flush_skips;
    out->vb_comp_flush_skips = prof_totals_.vb_comp_flush_skips;
    out->tex_slice_uma_skips = prof_totals_.tex_slice_uma_skips;
}

void VulkanRuntime::record_trace_counter_locked(
    const char *name, uint64_t ts_us, const char *key, uint64_t val) {
    if (!tracing_enabled()) return;
    std::lock_guard<std::mutex> tlk(trace_mu_);
    if (trace_events_.size() >= env_.trace_max_events) return;
    TraceEvent ev{};
    ev.name = name ? name : "";
    ev.cat = "vulkend.counter";
    ev.ph = 'C';
    ev.tid = kTraceTidCounters;
    ev.ts_us = ts_us;
    ev.dur_us = 0u;
    ev.has_slot_args = false;
    if (key) {
        ev.extra_keys[0] = key;
        ev.extra_vals[0] = val;
        ev.extra_count = 1u;
    }
    trace_events_.push_back(ev);
}

void VulkanRuntime::write_trace_json_if_enabled() const {
    if (env_.trace_json_path.empty()) return;
    std::vector<TraceEvent> snapshot;
    {
        std::lock_guard<std::mutex> tlk(trace_mu_);
        if (trace_events_.empty()) return;
        snapshot = trace_events_;
    }
    const std::string tmp_path = env_.trace_json_path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::trunc);
    if (!ofs.is_open()) return;
    ofs << "{\"traceEvents\":[\n";
    /* Perfetto track metadata for clean lane grouping and ordering. */
    ofs << "  {\"name\":\"process_name\",\"ph\":\"M\",\"pid\":1,\"tid\":0,\"args\":{\"name\":\"vulkend\"}},\n";
    ofs << "  {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":" << kTraceTidCpu
        << ",\"args\":{\"name\":\"CPU Dispatch & Recording\"}},\n";
    ofs << "  {\"name\":\"thread_sort_index\",\"ph\":\"M\",\"pid\":1,\"tid\":" << kTraceTidCpu
        << ",\"args\":{\"sort_index\":0}},\n";
    ofs << "  {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":" << kTraceTidSync
        << ",\"args\":{\"name\":\"D2H Readback & Sync\"}},\n";
    ofs << "  {\"name\":\"thread_sort_index\",\"ph\":\"M\",\"pid\":1,\"tid\":" << kTraceTidSync
        << ",\"args\":{\"sort_index\":1}},\n";
    ofs << "  {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":" << kTraceTidKernel
        << ",\"args\":{\"name\":\"Kernel Ioctls\"}},\n";
    ofs << "  {\"name\":\"thread_sort_index\",\"ph\":\"M\",\"pid\":1,\"tid\":" << kTraceTidKernel
        << ",\"args\":{\"sort_index\":2}},\n";
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        const uint32_t tid = kTraceTidGpuSlotBase + si;
        ofs << "  {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":" << tid
            << ",\"args\":{\"name\":\"GPU Slot " << si << "\"}},\n";
        ofs << "  {\"name\":\"thread_sort_index\",\"ph\":\"M\",\"pid\":1,\"tid\":" << tid
            << ",\"args\":{\"sort_index\":" << (10u + si) << "}},\n";
    }
    ofs << "  {\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":" << kTraceTidCounters
        << ",\"args\":{\"name\":\"Counters\"}},\n";
    ofs << "  {\"name\":\"thread_sort_index\",\"ph\":\"M\",\"pid\":1,\"tid\":" << kTraceTidCounters
        << ",\"args\":{\"sort_index\":20}},\n";
    for (size_t i = 0; i < snapshot.size(); ++i) {
        const auto &e = snapshot[i];
        ofs << "  {\"name\":\"" << e.name << "\",\"cat\":\"" << e.cat
            << "\",\"ph\":\"" << e.ph << "\",\"pid\":1,\"tid\":" << e.tid
            << ",\"ts\":" << e.ts_us;
        if (e.ph == 'X') {
            ofs << ",\"dur\":" << e.dur_us;
        }
        ofs << ",\"args\":{";
        bool first_arg = true;
        if (e.has_slot_args) {
            ofs << "\"kicks\":" << e.kicks << ",\"slot\":" << e.slot;
            first_arg = false;
        }
        for (uint8_t ai = 0; ai < e.extra_count && ai < 4u; ++ai) {
            if (!e.extra_keys[ai]) continue;
            if (!first_arg) ofs << ",";
            ofs << "\"" << e.extra_keys[ai] << "\":" << e.extra_vals[ai];
            first_arg = false;
        }
        if (e.site) {
            if (!first_arg) ofs << ",";
            ofs << "\"site\":\"" << e.site << "\"";
            first_arg = false;
        }
        ofs << "}},\n";
    }
    ofs << "  {\"name\":\"vulkend_summary\",\"cat\":\"vulkend\",\"ph\":\"i\",\"pid\":1,\"tid\":"
        << kTraceTidCpu << ",\"ts\":"
        << (snapshot.empty() ? 0ULL : snapshot.back().ts_us)
        << ",\"args\":{"
        << "\"batches\":" << prof_totals_.batches
        << ",\"async_submits\":" << prof_totals_.async_submits
        << ",\"gfx_passes\":" << prof_totals_.gfx_passes
        << ",\"coalesced_draws\":" << prof_totals_.coalesced_draws
        << ",\"gpu_ms\":" << prof_totals_.gpu_time_ms
        << ",\"gpu_batches\":" << prof_totals_.gpu_batches
        << ",\"desc_parse_ms\":" << prof_totals_.desc_parse_ms
        << ",\"shader_lift_ms\":" << prof_totals_.shader_lift_ms
        << ",\"pso_lookup_ms\":" << prof_totals_.pso_lookup_ms
        << ",\"h2d_upload_ms\":" << prof_totals_.h2d_upload_ms
        << ",\"cmd_record_ms\":" << prof_totals_.cmd_record_ms
        << ",\"vk_submit_ms\":" << prof_totals_.vk_submit_ms
        << ",\"fence_wait_ms\":" << prof_totals_.fence_wait_ms
        << ",\"d2h_readback_ms\":" << prof_totals_.d2h_readback_ms
        << ",\"rt_preload_ms\":" << prof_totals_.rt_preload_ms
        << ",\"tex_upload_ms\":" << prof_totals_.tex_upload_ms
        << ",\"gpu_tile_ops\":" << prof_totals_.gpu_tile_dispatches
        << ",\"demand_d2h_faults\":" << prof_totals_.demand_d2h_faults
        << ",\"sync_async_submits\":" << prof_totals_.sync_async_submits
        << ",\"wait_all_slots\":" << prof_totals_.wait_all_slots_calls
        << ",\"uma_vb_ib_hits\":" << prof_totals_.uma_vb_ib_hits
        << ",\"resident_rt_hits\":" << prof_totals_.resident_rt_hits
        << ",\"resident_tex_hits\":" << prof_totals_.resident_tex_hits
        << ",\"d2h_skipped\":" << prof_totals_.d2h_readbacks_skipped
        << ",\"comp_g2g_bda\":" << prof_totals_.comp_g2g_bda_copies
        << ",\"rt_preload_uma_g2g\":" << prof_totals_.rt_preload_uma_g2g
        << ",\"uma_cpu_sync\":" << prof_totals_.uma_cpu_sync_waits
        << ",\"gpu_desc_walk\":" << prof_totals_.gpu_desc_walk_dispatches
        << ",\"reused_img_barriers\":" << prof_totals_.reused_img_barriers
        << ",\"same_layout_att_barriers\":" << prof_totals_.same_layout_att_barriers
        << ",\"bo_gen_hits\":" << prof_totals_.bo_gen_hits
        << ",\"bda_tbl_reuse\":" << prof_totals_.bda_table_reuse_hits
        << ",\"srdt_hits\":" << prof_totals_.srdt_cache_hits
        << ",\"srdt_misses\":" << prof_totals_.srdt_cache_misses
        << ",\"srdt_bo_gen_hits\":" << prof_totals_.srdt_bo_gen_hits
        << ",\"bda_faults\":" << prof_totals_.bda_faults
        << ",\"uma_async_va_flushes\":" << prof_totals_.uma_async_va_flushes
        << ",\"uma_va_flush_lf_skips\":" << prof_lockfree_va_flush_skips_.load(std::memory_order_relaxed)
        << ",\"arena_wraps\":" << prof_totals_.arena_wraps
        << ",\"arena_slot_reclaims\":" << prof_totals_.arena_slot_reclaims
        << ",\"compact_bda_persist_hits\":" << prof_totals_.compact_bda_persist_hits
        << ",\"cmd_state_skips\":" << prof_totals_.cmd_state_skips
        << ",\"srdt_miss_cold\":" << prof_totals_.srdt_miss_cold
        << ",\"srdt_miss_pay\":" << prof_totals_.srdt_miss_pay
        << ",\"srdt_evicts\":" << prof_totals_.srdt_evicts
        << ",\"comp_g2g_uma_alias_hits\":" << prof_totals_.comp_g2g_uma_alias_hits
        << ",\"linear_uma_rt_creates\":" << prof_totals_.linear_uma_rt_creates
        << ",\"tightened_att_barriers\":" << prof_totals_.tightened_att_barriers
        << ",\"push_desc_skips\":" << prof_totals_.push_desc_skips
        << ",\"srdt_table_cache_hits\":" << prof_totals_.srdt_table_cache_hits
        << ",\"srdt_table_evicts\":" << prof_totals_.srdt_table_evicts
        << ",\"srdt_table_cache_peak_bytes\":" << prof_totals_.srdt_table_cache_peak_bytes
        << ",\"srdt_table_cache_peak_entries\":" << prof_totals_.srdt_table_cache_peak_entries
        << ",\"ww_arm_reuse_hits\":" << prof_totals_.ww_arm_reuse_hits
        << ",\"srdt_batch_hits\":" << prof_totals_.srdt_batch_hits
        << ",\"async_xfer_submits\":" << prof_totals_.async_xfer_submits
        << ",\"pruned_rt_barriers\":" << prof_totals_.pruned_rt_barriers
        << ",\"vb_ib_bind_skips\":" << prof_totals_.vb_ib_bind_skips
        << ",\"exec_lock_splits\":" << prof_totals_.exec_lock_splits
        << ",\"srdt_parse_ms\":" << prof_totals_.srdt_parse_ms
        << ",\"timeline_spin_polls\":" << prof_timeline_spin_polls_.load(std::memory_order_relaxed)
        << ",\"timeline_marker_hits\":" << prof_timeline_marker_hits_.load(std::memory_order_relaxed)
        << ",\"wakeup_lag_us_p50\":" << compute_wakeup_lag_p50_us()
        << ",\"wsi_host_present_hits\":" << prof_wsi_host_present_hits_.load(std::memory_order_relaxed)
        << ",\"wsi_host_present_copies\":" << prof_wsi_host_present_copies_.load(std::memory_order_relaxed)
        << ",\"wsi_host_present_direct_hits\":" << prof_wsi_host_present_direct_hits_.load(std::memory_order_relaxed)
        << ",\"wsi_host_present_piggyback_hits\":" << prof_wsi_host_present_piggyback_hits_.load(std::memory_order_relaxed)
        << ",\"coalesced_submits\":" << prof_totals_.coalesced_submits
        << ",\"bda_tlb\":" << (env_.bda_tlb ? 1u : 0u)
        << ",\"msaa_d2h_skip\":" << prof_totals_.msaa_d2h_skipped
        << ",\"no_mmap_d2h_skip\":" << prof_totals_.no_mmap_d2h_skipped
        << ",\"srdt_audit_lookups\":" << prof_totals_.srdt_audit_lookups
        << ",\"srdt_audit_unique_vas\":" << srdt_audit_unique_vas_.size()
        << ",\"srdt_audit_unique_hashes\":" << srdt_audit_unique_hashes_.size()
        << ",\"srdt_audit_avg_bytes\":"
        << (prof_totals_.srdt_audit_lookups > 0u
                ? static_cast<double>(prof_totals_.srdt_audit_payload_bytes) /
                      static_cast<double>(prof_totals_.srdt_audit_lookups)
                : 0.0)
        << ",\"flat_va_span_hits\":" << flat_desc_resolver_.get_stats().mapped_va_span_hits
        << ",\"fmt_alias_g2g_hits\":" << prof_totals_.fmt_alias_g2g_hits
        << ",\"mip_g2g_copy_hits\":" << prof_totals_.mip_g2g_copy_hits
        << ",\"pre_tex_flushes\":" << prof_totals_.pre_tex_flushes
        << ",\"afbc_gpu_dec_rej_tiled\":" << prof_totals_.afbc_gpu_dec_rej_tiled
        << ",\"afbc_gpu_dec_rej_ytr\":" << prof_totals_.afbc_gpu_dec_rej_ytr
        << ",\"afbc_gpu_dec_rej_delta\":" << prof_totals_.afbc_gpu_dec_rej_delta
        << ",\"afbc_gpu_dec_rej_mips\":" << prof_totals_.afbc_gpu_dec_rej_mips
        << ",\"afbc_gpu_dec_hits\":" << prof_totals_.afbc_gpu_dec_hits
        << ",\"afbc_gpu_enc_hits\":" << prof_totals_.afbc_gpu_enc_hits
        << ",\"afbc_gpu_enc_rej_bounds\":" << prof_totals_.afbc_gpu_enc_rej_bounds
        << ",\"afbc_gpu_enc_rej_other\":" << prof_totals_.afbc_gpu_enc_rej_other
        << ",\"bo_clamp_overlap_skips\":" << prof_totals_.bo_clamp_overlap_skips
        << ",\"sync_submit_rb0_count\":" << prof_totals_.sync_submit_rb0_count
        << ",\"sync_submit_rb0_ms\":" << prof_totals_.sync_submit_rb0_ms
        << ",\"d2h_gpu_copy_wait_ms\":" << prof_totals_.d2h_gpu_copy_wait_ms
        << ",\"d2h_cpu_encode_ms\":" << prof_totals_.d2h_cpu_encode_ms
        << ",\"async_zero_rb_submits\":" << prof_totals_.async_zero_rb_submits
        << ",\"discarded_rt_d2h_skipped\":" << prof_totals_.discarded_rt_d2h_skipped
        << ",\"trace_t0_us\":" << trace_t0_us_
        << "}}\n";
    ofs << "]}\n";
    ofs.close();
    if (ofs.good()) {
        std::rename(tmp_path.c_str(), env_.trace_json_path.c_str());
    } else {
        std::remove(tmp_path.c_str());
    }
}

void VulkanRuntime::emit_prof_summary_locked() {
    if (summary_emitted_) return;
    summary_emitted_ = true;
    write_trace_json_if_enabled();
    if (env_.profile_level > 0 &&
        (prof_totals_.batches > 0 || prof_totals_.gfx_passes > 0 || prof_totals_.compute_passes > 0)) {
        std::fprintf(stderr,
                     "[vulkend:prof:summary] batches=%llu async_submits=%llu compute=%llu gfx=%llu batched_gfx=%llu "
                     "coalesced_draws=%llu submit_wait=%.2fms readback=%.2fms cpu_hash=%.2fms "
                     "desc_parse=%.2fms shader_lift=%.2fms pso_lookup=%.2fms h2d_upload=%.2fms "
                     "cmd_record=%.2fms vk_submit=%.2fms fence_wait=%.2fms d2h_readback=%.2fms "
                     "gpu_ms=%.2fms gpu_batches=%llu "
                     "resident_rt_hits=%llu resident_ds_hits=%llu resident_tex_hits=%llu "
                     "static_buf_hits=%llu uma_vb_ib_hits=%llu bo_gen_hits=%llu ww_hits=%llu "
                     "sampler_hits=%llu sampler_misses=%llu d2h_skipped=%llu uma_zc_pages=%llu "
                     "dmabuf_exports=%llu gpu_tile_ops=%llu demand_d2h_faults=%llu sync_async=%llu wait_all_slots=%llu desc_allocs=%llu push_desc=%llu bindless_tex=%llu mt_sec_passes=%llu mt_sec_draws=%llu uma_ind=%llu spv_opt=%llu spv_disk_hits=%llu uma_slabs=%zu rt_setup=%.2fms tex_upload=%.2fms rt_preload=%.2fms vb_ib=%.2fms "
                     "nb_legacy=%llu nb_msaa=%llu(lay=%llu,ds=%llu,oth=%llu) msaa_lay_hits=%llu msaa_def_ext=%llu(reused=%llu) msaa_g2g_tex=%llu(hit=%llu) msaa_d2h_skip=%llu no_mmap_d2h_skip=%llu nb_occ=%llu nb_ts=%llu nb_ind=%llu nb_ds=%llu nb_inatt=%llu "
                     "tex_miss_swz=%llu tex_miss_hash=%llu tex_miss_unc=%llu tex_miss_cold=%llu "
                     "comp_flush_skip=%llu comp_flush_ovlp=%llu "
                     "comp_ovlp_ssbo=%llu comp_ovlp_tex=%llu comp_ovlp_fau=%llu comp_ovlp_unres=%llu comp_ovlp_surfs=%llu "
                     "rt_misses=%llu rt_temps=%llu transient_rt_hits=%llu rt_preload_zc=%llu fau_skip=%llu root_skip=%llu "
                     "gpl_links=%llu gpl_lib_hits=%llu gpl_lib_misses=%llu so_binds=%llu "
                     "comp_g2g_bda=%llu bda_tbl_reuse=%llu rt_preload_ww=%llu srdt_hits=%llu srdt_misses=%llu srdt_bg_hits=%llu tex_mip_ww=%llu "
                     "gpu_pt_maps=%llu gpu_pt_unmaps=%llu gpu_pt_l2=%llu gpu_pt_ssbo_hits=%llu gpu_pt_unmap_waits=%llu "
                     "relaxed_maps=%llu relaxed_def_unmaps=%llu relaxed_reclaim=%llu relaxed_disc_rt=%llu relaxed_bp_waits=%llu "
                     "flat_desc_hits=%llu bo_alias_hits=%llu flat_srdt_gen_hits=%llu flat_desc_bind_hits=%llu flat_host_span_hits=%llu flat_va_span_hits=%llu flat_surf_zc_r=%llu flat_surf_zc_w=%llu "
                     "rt_preload_uma_g2g=%llu uma_cpu_sync=%llu gpu_desc_walk=%llu "
                     "reused_img_bar=%llu same_layout_bar=%llu bda_faults=%llu uma_async_va_flushes=%llu uma_va_flush_lf_skips=%llu arena_wraps=%llu arena_slot_reclaims=%llu compact_bda_persist=%llu cmd_state_skips=%llu srdt_miss_cold=%llu srdt_miss_pay=%llu srdt_evicts=%llu "
                     "flush_sync_wait=%llu flush_compute=%llu flush_present=%llu flush_arena_full=%llu flush_external=%llu "
                     "uma_alias_hits=%llu linear_uma_rt=%llu tight_bar=%llu push_desc_skips=%llu srdt_tbl_hits=%llu srdt_tbl_evicts=%llu ww_reuse=%llu srdt_batch_hits=%llu "
                     "timeline_spin_hits=%llu timeline_spin_fallbacks=%llu uma_lazy_imports=%llu async_xfer_submits=%llu "
                     "pruned_rt_barriers=%llu vb_ib_bind_skips=%llu exec_lock_splits=%llu srdt_parse=%.2fms timeline_spin_polls=%llu "
                     "timeline_marker_hits=%llu wakeup_lag_us_p50=%.1f wsi_host_present_hits=%llu wsi_host_present_copies=%llu wsi_host_present_direct_hits=%llu wsi_host_present_piggyback_hits=%llu hp_miss_fmt=%llu hp_miss_ext=%llu hp_miss_nacq=%llu hp_miss_load=%llu hp_miss_sem=%llu coalesced_submits=%llu bda_tlb=%u direct_pka_draws=%llu direct_zero_bda_draws=%llu direct_zero_bda_vs_draws=%llu direct_zero_bda_fs_draws=%llu direct_pka_fallbacks=%llu direct_set1_cache_hits=%llu desc_parse_net=%.2fms exec_gfx=%.2fms mmu_tlb_hits=%llu mmu_tlb_misses=%llu mmu_lpae_walks=%llu tex_comp_flush_skips=%llu vb_comp_flush_skips=%llu tex_slice_uma_skips=%llu "
                     "fmt_alias_g2g_hits=%llu mip_g2g_copy_hits=%llu pre_tex_flushes=%llu afbc_gpu_dec_rej_tiled=%llu afbc_gpu_dec_rej_ytr=%llu afbc_gpu_dec_rej_delta=%llu afbc_gpu_dec_rej_mips=%llu afbc_gpu_dec_hits=%llu afbc_gpu_enc_hits=%llu afbc_gpu_enc_rej_bounds=%llu bo_clamp_overlap_skips=%llu sync_submit_rb0=%llu(%.2fms) d2h_wait=%.2fms d2h_enc=%.2fms async_zero_rb=%llu disc_rt_d2h_skip=%llu",
                     static_cast<unsigned long long>(prof_totals_.batches),
                     static_cast<unsigned long long>(prof_totals_.async_submits),
                     static_cast<unsigned long long>(prof_totals_.compute_passes),
                     static_cast<unsigned long long>(prof_totals_.gfx_passes),
                     static_cast<unsigned long long>(prof_totals_.batched_gfx_passes),
                     static_cast<unsigned long long>(prof_totals_.coalesced_draws),
                     prof_totals_.submit_wait_ms,
                     prof_totals_.readback_ms,
                     prof_totals_.cpu_hash_ms,
                     prof_totals_.desc_parse_ms,
                     prof_totals_.shader_lift_ms,
                     prof_totals_.pso_lookup_ms,
                     prof_totals_.h2d_upload_ms,
                     prof_totals_.cmd_record_ms,
                     prof_totals_.vk_submit_ms,
                     prof_totals_.fence_wait_ms,
                     prof_totals_.d2h_readback_ms,
                     prof_totals_.gpu_time_ms,
                     static_cast<unsigned long long>(prof_totals_.gpu_batches),
                     static_cast<unsigned long long>(prof_totals_.resident_rt_hits),
                     static_cast<unsigned long long>(prof_totals_.resident_ds_hits),
                     static_cast<unsigned long long>(prof_totals_.resident_tex_hits),
                     static_cast<unsigned long long>(prof_totals_.static_buf_hits),
                     static_cast<unsigned long long>(prof_totals_.uma_vb_ib_hits),
                     static_cast<unsigned long long>(prof_totals_.bo_gen_hits),
                     static_cast<unsigned long long>(prof_totals_.write_watch_hits),
                     static_cast<unsigned long long>(prof_totals_.sampler_cache_hits),
                     static_cast<unsigned long long>(prof_totals_.sampler_cache_misses),
                     static_cast<unsigned long long>(prof_totals_.d2h_readbacks_skipped),
                     static_cast<unsigned long long>(prof_totals_.uma_zerocopy_pages),
                     static_cast<unsigned long long>(prof_totals_.dmabuf_exports),
                     static_cast<unsigned long long>(prof_totals_.gpu_tile_dispatches),
                     static_cast<unsigned long long>(prof_totals_.demand_d2h_faults),
                     static_cast<unsigned long long>(prof_totals_.sync_async_submits),
                     static_cast<unsigned long long>(prof_totals_.wait_all_slots_calls),
                     static_cast<unsigned long long>(prof_totals_.desc_set_allocs),
                     static_cast<unsigned long long>(prof_totals_.push_desc_hits),
                     static_cast<unsigned long long>(prof_totals_.bindless_tex_hits),
                     static_cast<unsigned long long>(prof_totals_.mt_secondary_passes),
                     static_cast<unsigned long long>(prof_totals_.mt_secondary_draws),
                     static_cast<unsigned long long>(prof_totals_.uma_indirect_draws),
                     static_cast<unsigned long long>(shader_cache_.spirv_opt_passes()),
                     static_cast<unsigned long long>(shader_cache_.spv_disk_hits()),
                     imported_slabs_.size(),
                     prof_totals_.rt_setup_ms,
                     prof_totals_.tex_upload_ms,
                     prof_totals_.rt_preload_ms,
                     prof_totals_.vb_ib_ms,
                     static_cast<unsigned long long>(prof_totals_.nb_legacy_rp),
                     static_cast<unsigned long long>(prof_totals_.nb_msaa),
                     static_cast<unsigned long long>(prof_totals_.nb_msaa_layered),
                     static_cast<unsigned long long>(prof_totals_.nb_msaa_ds),
                     static_cast<unsigned long long>(prof_totals_.nb_msaa_other),
                     static_cast<unsigned long long>(prof_totals_.resident_msaa_layered_hits),
                     static_cast<unsigned long long>(prof_totals_.deferred_msaa_extracts),
                     static_cast<unsigned long long>(prof_totals_.msaa_def_ext_reused),
                     static_cast<unsigned long long>(prof_totals_.msaa_g2g_tex_extracts),
                     static_cast<unsigned long long>(prof_totals_.msaa_g2g_tex_hits),
                     static_cast<unsigned long long>(prof_totals_.msaa_d2h_skipped),
                     static_cast<unsigned long long>(prof_totals_.no_mmap_d2h_skipped),
                     static_cast<unsigned long long>(prof_totals_.nb_occ),
                     static_cast<unsigned long long>(prof_totals_.nb_ts),
                     static_cast<unsigned long long>(prof_totals_.nb_indirect),
                     static_cast<unsigned long long>(prof_totals_.nb_ds_rb),
                     static_cast<unsigned long long>(prof_totals_.nb_input_att),
                     static_cast<unsigned long long>(prof_totals_.tex_miss_swizzle),
                     static_cast<unsigned long long>(prof_totals_.tex_miss_hash),
                     static_cast<unsigned long long>(prof_totals_.tex_miss_uncacheable),
                     static_cast<unsigned long long>(prof_totals_.tex_miss_cold),
                     static_cast<unsigned long long>(prof_totals_.compute_flush_skipped),
                     static_cast<unsigned long long>(prof_totals_.compute_flush_overlap),
                     static_cast<unsigned long long>(prof_totals_.comp_ovlp_ssbo),
                     static_cast<unsigned long long>(prof_totals_.comp_ovlp_tex),
                     static_cast<unsigned long long>(prof_totals_.comp_ovlp_fau),
                     static_cast<unsigned long long>(prof_totals_.comp_ovlp_unres),
                     static_cast<unsigned long long>(prof_totals_.comp_ovlp_surfs),
                     static_cast<unsigned long long>(prof_totals_.rt_acquire_misses),
                     static_cast<unsigned long long>(prof_totals_.rt_temp_creates),
                     static_cast<unsigned long long>(prof_totals_.transient_rt_hits),
                     static_cast<unsigned long long>(prof_totals_.rt_preload_zero_copy_hits),
                     static_cast<unsigned long long>(prof_totals_.fau_bda_skip_hits),
                     static_cast<unsigned long long>(prof_totals_.indirect_root_skip_hits),
                     static_cast<unsigned long long>(shader_cache_.gpl_links()),
                     static_cast<unsigned long long>(shader_cache_.gpl_lib_hits()),
                     static_cast<unsigned long long>(shader_cache_.gpl_lib_misses()),
                     static_cast<unsigned long long>(prof_totals_.shader_obj_binds),
                     static_cast<unsigned long long>(prof_totals_.comp_g2g_bda_copies),
                     static_cast<unsigned long long>(prof_totals_.bda_table_reuse_hits),
                     static_cast<unsigned long long>(prof_totals_.rt_preload_ww_hits),
                     static_cast<unsigned long long>(prof_totals_.srdt_cache_hits),
                     static_cast<unsigned long long>(prof_totals_.srdt_cache_misses),
                     static_cast<unsigned long long>(prof_totals_.srdt_bo_gen_hits),
                     static_cast<unsigned long long>(prof_totals_.tex_mip_ww_hits),
                     static_cast<unsigned long long>(prof_totals_.gpu_pt_maps),
                     static_cast<unsigned long long>(prof_totals_.gpu_pt_unmaps),
                     static_cast<unsigned long long>(prof_totals_.gpu_pt_l2_allocs),
                     static_cast<unsigned long long>(prof_totals_.gpu_pt_ssbo_hits),
                     static_cast<unsigned long long>(prof_totals_.gpu_pt_unmap_waits),
                     static_cast<unsigned long long>(prof_totals_.relaxed_va_maps +
                                                     prof_relaxed_va_maps_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_totals_.relaxed_deferred_unmaps),
                     static_cast<unsigned long long>(prof_totals_.relaxed_reclaimed),
                     static_cast<unsigned long long>(prof_totals_.relaxed_discard_on_unmap),
                     static_cast<unsigned long long>(prof_totals_.relaxed_backpressure_waits),
                     static_cast<unsigned long long>(prof_totals_.relaxed_flat_desc_hits),
                     static_cast<unsigned long long>(prof_totals_.relaxed_bo_alias_hits),
                     static_cast<unsigned long long>(prof_totals_.relaxed_srdt_gen_hits),
                     static_cast<unsigned long long>(prof_totals_.relaxed_desc_bind_hits),
                     static_cast<unsigned long long>(prof_totals_.relaxed_host_span_hits),
                     static_cast<unsigned long long>(flat_desc_resolver_.get_stats().mapped_va_span_hits),
                     static_cast<unsigned long long>(flat_desc_resolver_.get_stats().surf_zc_reads),
                     static_cast<unsigned long long>(flat_desc_resolver_.get_stats().surf_zc_writes),
                     static_cast<unsigned long long>(prof_totals_.rt_preload_uma_g2g),
                     static_cast<unsigned long long>(prof_totals_.uma_cpu_sync_waits),
                     static_cast<unsigned long long>(prof_totals_.gpu_desc_walk_dispatches),
                     static_cast<unsigned long long>(prof_totals_.reused_img_barriers),
                     static_cast<unsigned long long>(prof_totals_.same_layout_att_barriers),
                     static_cast<unsigned long long>(prof_totals_.bda_faults),
                     static_cast<unsigned long long>(prof_totals_.uma_async_va_flushes),
                     static_cast<unsigned long long>(prof_lockfree_va_flush_skips_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_totals_.arena_wraps),
                     static_cast<unsigned long long>(prof_totals_.arena_slot_reclaims),
                     static_cast<unsigned long long>(prof_totals_.compact_bda_persist_hits),
                     static_cast<unsigned long long>(prof_totals_.cmd_state_skips),
                     static_cast<unsigned long long>(prof_totals_.srdt_miss_cold),
                     static_cast<unsigned long long>(prof_totals_.srdt_miss_pay),
                     static_cast<unsigned long long>(prof_totals_.srdt_evicts),
                     static_cast<unsigned long long>(prof_totals_.flush_sync_wait),
                     static_cast<unsigned long long>(prof_totals_.flush_compute),
                     static_cast<unsigned long long>(prof_totals_.flush_present),
                     static_cast<unsigned long long>(prof_totals_.flush_arena_full),
                     static_cast<unsigned long long>(prof_totals_.flush_external),
                     static_cast<unsigned long long>(prof_totals_.comp_g2g_uma_alias_hits),
                     static_cast<unsigned long long>(prof_totals_.linear_uma_rt_creates),
                     static_cast<unsigned long long>(prof_totals_.tightened_att_barriers),
                     static_cast<unsigned long long>(prof_totals_.push_desc_skips),
                     static_cast<unsigned long long>(prof_totals_.srdt_table_cache_hits),
                     static_cast<unsigned long long>(prof_totals_.srdt_table_evicts),
                     static_cast<unsigned long long>(prof_totals_.ww_arm_reuse_hits),
                     static_cast<unsigned long long>(prof_totals_.srdt_batch_hits),
                     static_cast<unsigned long long>(prof_timeline_spin_hits_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_timeline_spin_fallbacks_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_uma_lazy_imports_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_totals_.async_xfer_submits),
                     static_cast<unsigned long long>(prof_totals_.pruned_rt_barriers),
                     static_cast<unsigned long long>(prof_totals_.vb_ib_bind_skips),
                     static_cast<unsigned long long>(prof_totals_.exec_lock_splits),
                     prof_totals_.srdt_parse_ms,
                     static_cast<unsigned long long>(prof_timeline_spin_polls_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_timeline_marker_hits_.load(std::memory_order_relaxed)),
                     compute_wakeup_lag_p50_us(),
                     static_cast<unsigned long long>(prof_wsi_host_present_hits_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_wsi_host_present_copies_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_wsi_host_present_direct_hits_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_wsi_host_present_piggyback_hits_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_hp_direct_miss_fmt_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_hp_direct_miss_extent_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_hp_direct_miss_not_acq_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_hp_direct_miss_load_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_hp_direct_miss_sem_.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(prof_totals_.coalesced_submits),
                     env_.bda_tlb ? 1u : 0u,
                     static_cast<unsigned long long>(prof_totals_.direct_pka_draws),
                     static_cast<unsigned long long>(prof_totals_.direct_zero_bda_draws),
                     static_cast<unsigned long long>(prof_totals_.direct_zero_bda_vs_draws),
                     static_cast<unsigned long long>(prof_totals_.direct_zero_bda_fs_draws),
                     static_cast<unsigned long long>(prof_totals_.direct_pka_fallbacks),
                     static_cast<unsigned long long>(prof_totals_.direct_set1_cache_hits),
                     prof_totals_.desc_parse_net_ms,
                     prof_totals_.exec_gfx_total_ms,
                     static_cast<unsigned long long>(prof_totals_.ext_tlb_hits),
                     static_cast<unsigned long long>(prof_totals_.ext_tlb_misses),
                     static_cast<unsigned long long>(prof_totals_.ext_lpae_walks),
                     static_cast<unsigned long long>(prof_totals_.tex_comp_flush_skips),
                     static_cast<unsigned long long>(prof_totals_.vb_comp_flush_skips),
                     static_cast<unsigned long long>(prof_totals_.tex_slice_uma_skips),
                     static_cast<unsigned long long>(prof_totals_.fmt_alias_g2g_hits),
                     static_cast<unsigned long long>(prof_totals_.mip_g2g_copy_hits),
                     static_cast<unsigned long long>(prof_totals_.pre_tex_flushes),
                     static_cast<unsigned long long>(prof_totals_.afbc_gpu_dec_rej_tiled),
                     static_cast<unsigned long long>(prof_totals_.afbc_gpu_dec_rej_ytr),
                     static_cast<unsigned long long>(prof_totals_.afbc_gpu_dec_rej_delta),
                     static_cast<unsigned long long>(prof_totals_.afbc_gpu_dec_rej_mips),
                     static_cast<unsigned long long>(prof_totals_.afbc_gpu_dec_hits),
                     static_cast<unsigned long long>(prof_totals_.afbc_gpu_enc_hits),
                     static_cast<unsigned long long>(prof_totals_.afbc_gpu_enc_rej_bounds),
                     static_cast<unsigned long long>(prof_totals_.bo_clamp_overlap_skips),
                     static_cast<unsigned long long>(prof_totals_.sync_submit_rb0_count),
                     prof_totals_.sync_submit_rb0_ms,
                     prof_totals_.d2h_gpu_copy_wait_ms,
                     prof_totals_.d2h_cpu_encode_ms,
                     static_cast<unsigned long long>(prof_totals_.async_zero_rb_submits),
                     static_cast<unsigned long long>(prof_totals_.discarded_rt_d2h_skipped));
        if (prof_totals_.uma_cpu_sync_waits > 0u) {
            std::fprintf(stderr, " uma_sync_sites=");
            bool first_site = true;
            for (size_t si = 0; si < static_cast<size_t>(UmaSyncSite::kCount); ++si) {
                if (prof_totals_.uma_cpu_sync_site_waits[si] == 0u &&
                    prof_totals_.flush_sync_wait_site[si] == 0u) {
                    continue;
                }
                if (!first_site) std::fprintf(stderr, ",");
                std::fprintf(stderr, "%s:%llu/%llu/%.2fms",
                             uma_sync_site_name(static_cast<UmaSyncSite>(si)),
                             static_cast<unsigned long long>(prof_totals_.uma_cpu_sync_site_waits[si]),
                             static_cast<unsigned long long>(prof_totals_.flush_sync_wait_site[si]),
                             prof_totals_.uma_cpu_sync_site_ms[si]);
                first_site = false;
            }
        }
        if (env_.srdt_audit) {
            const double avg_bytes = prof_totals_.srdt_audit_lookups > 0u
                ? static_cast<double>(prof_totals_.srdt_audit_payload_bytes) /
                      static_cast<double>(prof_totals_.srdt_audit_lookups)
                : 0.0;
            std::fprintf(stderr,
                         " srdt_audit_lookups=%llu srdt_audit_unique_vas=%zu srdt_audit_unique_hashes=%zu srdt_audit_avg_bytes=%.1f",
                         static_cast<unsigned long long>(prof_totals_.srdt_audit_lookups),
                         srdt_audit_unique_vas_.size(),
                         srdt_audit_unique_hashes_.size(),
                         avg_bytes);
        }
        std::fprintf(stderr, "\n");
        if (env_.gpu_pass_timing && prof_totals_.gpu_batches > 0u) {
            const double gfx_ms = prof_totals_.gpu_pass_ms[static_cast<size_t>(GpuPassKind::kGfxPass)];
            const uint64_t gfx_n = prof_totals_.gpu_pass_count[static_cast<size_t>(GpuPassKind::kGfxPass)];
            const double g2g_ms = prof_totals_.gpu_pass_ms[static_cast<size_t>(GpuPassKind::kCompG2gBda)];
            const uint64_t g2g_n = prof_totals_.gpu_pass_count[static_cast<size_t>(GpuPassKind::kCompG2gBda)];
            const double rtp_ms = prof_totals_.gpu_pass_ms[static_cast<size_t>(GpuPassKind::kRtPreloadUmaG2g)];
            const uint64_t rtp_n = prof_totals_.gpu_pass_count[static_cast<size_t>(GpuPassKind::kRtPreloadUmaG2g)];
            const double cmp_ms = prof_totals_.gpu_pass_ms[static_cast<size_t>(GpuPassKind::kComputeDispatch)];
            const uint64_t cmp_n = prof_totals_.gpu_pass_count[static_cast<size_t>(GpuPassKind::kComputeDispatch)];
            const double bar_ms = prof_totals_.gpu_pass_ms[static_cast<size_t>(GpuPassKind::kBarrier)];
            const uint64_t bar_n = prof_totals_.gpu_pass_count[static_cast<size_t>(GpuPassKind::kBarrier)];
            const double hp_ms = prof_totals_.gpu_pass_ms[static_cast<size_t>(GpuPassKind::kHostPresentCopy)];
            const uint64_t hp_n = prof_totals_.gpu_pass_count[static_cast<size_t>(GpuPassKind::kHostPresentCopy)];
            const double accounted_ms = gfx_ms + g2g_ms + rtp_ms + cmp_ms + bar_ms + hp_ms;
            const double cmd_overhead_ms = std::max(0.0, prof_totals_.gpu_time_ms - accounted_ms);
            const double pct = (prof_totals_.gpu_time_ms > 0.0)
                                   ? (100.0 * accounted_ms / prof_totals_.gpu_time_ms)
                                   : 0.0;
            auto avg_us = [](double ms, uint64_t n) -> double {
                return n > 0u ? (ms * 1000.0 / static_cast<double>(n)) : 0.0;
            };
            std::fprintf(stderr,
                         "[vulkend:prof:gpu_passes] total_gpu_ms=%.2f accounted_ms=%.2f (%.1f%%) "
                         "gfx_pass=%.2fms(n=%llu,avg=%.1fus) comp_g2g_bda=%.2fms(n=%llu,avg=%.1fus) "
                         "rt_preload_uma_g2g=%.2fms(n=%llu,avg=%.1fus) compute=%.2fms(n=%llu,avg=%.1fus) "
                         "barriers=%.2fms(n=%llu,avg=%.1fus) host_present_copy=%.2fms(n=%llu,avg=%.1fus) "
                         "cmd_overhead=%.2fms(avg=%.1fus)\n",
                         prof_totals_.gpu_time_ms, accounted_ms, pct,
                         gfx_ms, static_cast<unsigned long long>(gfx_n), avg_us(gfx_ms, gfx_n),
                         g2g_ms, static_cast<unsigned long long>(g2g_n), avg_us(g2g_ms, g2g_n),
                         rtp_ms, static_cast<unsigned long long>(rtp_n), avg_us(rtp_ms, rtp_n),
                         cmp_ms, static_cast<unsigned long long>(cmp_n), avg_us(cmp_ms, cmp_n),
                         bar_ms, static_cast<unsigned long long>(bar_n), avg_us(bar_ms, bar_n),
                         hp_ms, static_cast<unsigned long long>(hp_n), avg_us(hp_ms, hp_n),
                         cmd_overhead_ms, avg_us(cmd_overhead_ms, prof_totals_.gpu_batches));
        }
        std::fflush(stderr);
    }
}

void VulkanRuntime::flush_trace_and_profile_on_exit() {
    if (env_.exit_diag) {
        std::fprintf(stderr, "[vulkend:exit] atexit flush enter\n");
        std::fflush(stderr);
    }
    demand_d2h_.disarm_all();
    if (env_.exit_diag) {
        std::fprintf(stderr, "[vulkend:exit] demand_d2h disarmed\n");
        std::fflush(stderr);
    }
    shader_cache_.detach_prelift_workers_on_exit();
    std::unique_lock<std::mutex> lk(exec_mu_, std::try_to_lock);
    if (!lk.owns_lock()) {
        /* v222 P3.4: exec_mu_ busy during forced exit; still flush Perfetto JSON (uses trace_mu_). */
        write_trace_json_if_enabled();
        return;
    }
    emit_prof_summary_locked();
    if (env_.exit_diag) {
        std::fprintf(stderr, "[vulkend:exit] atexit flush done\n");
        std::fflush(stderr);
    }
}

void VulkanRuntime::sample_slot_gpu_timestamp_locked(FrameSlot &slot, uint32_t slot_idx) {
    if (env_.gpu_pass_timing && slot.pass_ts_pool != VK_NULL_HANDLE &&
        slot.pass_ts_used >= 2u && !slot.pass_ts_spans.empty() &&
        vk_.get_query_pool_results && timestamp_period_ns_ > 0.0f) {
        uint64_t pts[FrameSlot::kMaxPassTsQueries] = {};
        const uint32_t qcount = std::min<uint32_t>(slot.pass_ts_used, FrameSlot::kMaxPassTsQueries);
        VkResult pqr = vk_.get_query_pool_results(
            device_, slot.pass_ts_pool, 0u, qcount,
            static_cast<size_t>(qcount) * sizeof(uint64_t), pts, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (pqr == VK_SUCCESS) {
            const uint64_t mask = (timestamp_valid_bits_ > 0u && timestamp_valid_bits_ < 64u)
                                      ? ((1ULL << timestamp_valid_bits_) - 1ULL)
                                      : ~0ULL;
            for (const auto &sp : slot.pass_ts_spans) {
                if (!sp.closed || sp.begin_q >= qcount || sp.end_q >= qcount) continue;
                uint64_t dt = (pts[sp.end_q] - pts[sp.begin_q]) & mask;
                const double span_ms =
                    (static_cast<double>(dt) * static_cast<double>(timestamp_period_ns_)) / 1e6;
                const size_t k = static_cast<size_t>(sp.kind);
                if (k < static_cast<size_t>(GpuPassKind::kCount)) {
                    prof_totals_.gpu_pass_ms[k] += span_ms;
                    prof_totals_.gpu_pass_count[k]++;
                }
            }
        }
    }
    slot.pass_ts_spans.clear();
    slot.pass_ts_used = 0u;
    if (!slot.ts_query_active || slot.ts_query_pool == VK_NULL_HANDLE ||
        !vk_.get_query_pool_results || timestamp_period_ns_ <= 0.0f) {
        slot.ts_query_active = false;
        return;
    }
    slot.ts_query_active = false;
    uint64_t ts[2] = {0, 0};
    VkResult qr = vk_.get_query_pool_results(
        device_, slot.ts_query_pool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (qr == VK_SUCCESS && ts[1] >= ts[0]) {
        uint64_t delta_ticks = ts[1] - ts[0];
        if (timestamp_valid_bits_ > 0u && timestamp_valid_bits_ < 64u) {
            delta_ticks &= ((1ULL << timestamp_valid_bits_) - 1ULL);
        }
        double gpu_ms = (static_cast<double>(delta_ticks) * static_cast<double>(timestamp_period_ns_)) / 1e6;
        prof_totals_.gpu_time_ms += gpu_ms;
        prof_totals_.gpu_batches++;
        const bool want_cal_wake = (env_.profile_level >= 1 && has_calibrated_timestamps_ &&
                                    has_cal_clock_monotonic_ && slot.timeline_value > 0u);
        if (tracing_enabled() || want_cal_wake) {
            const uint64_t reclaim_us = trace_now_us();
            const uint64_t dur_us = static_cast<uint64_t>(gpu_ms * 1000.0);
            const double period_us = static_cast<double>(timestamp_period_ns_) / 1000.0;
            const double ts0_us = static_cast<double>(ts[0]) * period_us;
            const double ts1_us = static_cast<double>(ts[1]) * period_us;
            uint64_t start_us = (reclaim_us >= dur_us) ? (reclaim_us - dur_us) : 0ULL;
            if (slot.submit_start_us > 0ULL && reclaim_us >= slot.submit_start_us) {
                const double min_start = static_cast<double>(slot.submit_start_us);
                const double max_start = (reclaim_us >= dur_us)
                                             ? static_cast<double>(reclaim_us - dur_us)
                                             : min_start;
                bool used_calibrated = false;
                if (has_calibrated_timestamps_ && has_cal_clock_monotonic_) {
                    if (!gpu_ts_cal_valid_ || (gpu_ts_cal_batches_ % 128u) == 0u) {
                        if (refresh_calibrated_gpu_offset_locked()) {
                            gpu_ts_cal_valid_ = true;
                        }
                    }
                    gpu_ts_cal_batches_++;
                    if (gpu_ts_cal_valid_) {
                        double est_start = ts0_us + gpu_ts_cal_offset_us_;
                        if (est_start < min_start) est_start = min_start;
                        if (est_start > max_start) est_start = max_start;
                        start_us = est_start > 0.0 ? static_cast<uint64_t>(est_start) : 0ULL;
                        used_calibrated = true;
                    }
                }
                if (!used_calibrated) {
                    const double lo = static_cast<double>(slot.submit_start_us) - ts0_us;
                    const double hi = static_cast<double>(reclaim_us) - ts1_us;
                    if (hi >= lo) {
                        if (!gpu_ts_cal_valid_) {
                            gpu_ts_cal_valid_ = true;
                            gpu_ts_offset_min_us_ = lo;
                            gpu_ts_offset_max_us_ = hi;
                        } else if (lo <= gpu_ts_offset_max_us_ && hi >= gpu_ts_offset_min_us_) {
                            if (lo > gpu_ts_offset_min_us_) gpu_ts_offset_min_us_ = lo;
                            if (hi < gpu_ts_offset_max_us_) gpu_ts_offset_max_us_ = hi;
                        } else {
                            /* Clock drift or counter wrap: recenter to the fresh bracket. */
                            gpu_ts_offset_min_us_ = lo;
                            gpu_ts_offset_max_us_ = hi;
                        }
                        /* Anchor to the tight causal lower bound (lo) rather than midpoint (lo+hi)/2
                         * so lazy 6-slot reclaim delays do not inflate gpu_batch.launch_us. */
                        const double offset_us = gpu_ts_offset_min_us_;
                        double est_start = ts0_us + offset_us;
                        if (est_start < min_start) est_start = min_start;
                        if (est_start > max_start) est_start = max_start;
                        start_us = est_start > 0.0 ? static_cast<uint64_t>(est_start) : 0ULL;
                    }
                }
            }
            if (slot.timeline_value > 0u) {
                const uint32_t ridx = static_cast<uint32_t>(slot.timeline_value & (kTlWakeRingSize - 1u));
                if (tl_wake_vals_[ridx].load(std::memory_order_acquire) == slot.timeline_value) {
                    const uint64_t wake_us = tl_wake_us_[ridx].load(std::memory_order_relaxed);
                    const uint64_t gpu_end_us = start_us + dur_us;
                    if (wake_us >= gpu_end_us && (wake_us - gpu_end_us) < 1000000ULL &&
                        prof_wakeup_lags_us_.size() < 4096u) {
                        prof_wakeup_lags_us_.push_back(static_cast<uint32_t>(wake_us - gpu_end_us));
                    }
                }
            }
            if (tracing_enabled()) {
                const uint64_t ref_end = (slot.submit_end_us > 0ULL) ? slot.submit_end_us : slot.submit_start_us;
                const uint64_t launch_us = (ref_end > 0ULL && start_us >= ref_end) ? (start_us - ref_end) : 0ULL;
                record_trace_slice_locked("gpu_batch", "vulkend.gpu", kTraceTidGpuSlotBase + slot_idx,
                                          start_us, dur_us, slot_idx, 1u, true,
                                          "launch_us", launch_us,
                                          "gfx_passes", static_cast<uint64_t>(slot.gfx_passes));
            }
        }
    }
}

bool VulkanRuntime::refresh_calibrated_gpu_offset_locked() {
    if (!has_calibrated_timestamps_ || !has_cal_clock_monotonic_ || !vk_.get_calibrated_timestamps) {
        return false;
    }
    VkCalibratedTimestampInfoEXT infos[2]{};
    infos[0].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT;
    infos[0].timeDomain = VK_TIME_DOMAIN_DEVICE_EXT;
    infos[1].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT;
    infos[1].timeDomain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT;
    uint64_t timestamps[2] = {0u, 0u};
    uint64_t max_deviation = 0u;
    if (vk_.get_calibrated_timestamps(device_, 2u, infos, timestamps, &max_deviation) != VK_SUCCESS) {
        return false;
    }
    const double period_us = static_cast<double>(timestamp_period_ns_) / 1000.0;
    const double device_us = static_cast<double>(timestamps[0]) * period_us;
    const double host_us = (static_cast<double>(timestamps[1]) / 1000.0) - static_cast<double>(trace_t0_us_);
    gpu_ts_cal_offset_us_ = host_us - device_us;
    return true;
}

VkSampler VulkanRuntime::get_or_create_sampler_locked(const vulkend_sampler_desc_t &sd) {
    SamplerCacheKey key{};
    if (has_non_seamless_cube_map_ && sd.non_seamless_cube_map) {
        key.flags |= VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
    }
    key.mag_filter = static_cast<uint32_t>(sd.mag_filter);
    key.min_filter = static_cast<uint32_t>(sd.min_filter);
    key.mip_mode = static_cast<uint32_t>(sd.mip_mode);
    key.addr_u = static_cast<uint32_t>(sd.address_u);
    key.addr_v = static_cast<uint32_t>(sd.address_v);
    key.addr_w = static_cast<uint32_t>(sd.address_w);
    std::memcpy(&key.lod_bias_bits, &sd.lod_bias, sizeof(uint32_t));
    key.aniso_enable = (sd.anisotropy_enable && has_sampler_anisotropy_) ? 1u : 0u;
    float eff_aniso = key.aniso_enable
                          ? std::min(sd.max_anisotropy > 1.0f ? sd.max_anisotropy : 1.0f, max_sampler_anisotropy_)
                          : 1.0f;
    std::memcpy(&key.max_aniso_bits, &eff_aniso, sizeof(uint32_t));
    key.compare_enable = sd.compare_enable ? 1u : 0u;
    key.compare_op = static_cast<uint32_t>(sd.compare_op);
    std::memcpy(&key.min_lod_bits, &sd.min_lod, sizeof(uint32_t));
    float eff_max_lod = sd.max_lod >= sd.min_lod ? sd.max_lod : sd.min_lod;
    std::memcpy(&key.max_lod_bits, &eff_max_lod, sizeof(uint32_t));
    VkBorderColor eff_bc = sd.use_custom_border_color
                               ? (has_custom_border_color_ ? VK_BORDER_COLOR_FLOAT_CUSTOM_EXT
                                                           : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK)
                               : sd.border_color;
    key.border_color = static_cast<uint32_t>(eff_bc);
    key.reduction_mode = static_cast<uint32_t>(sd.reduction_mode);
    key.use_custom_border = (sd.use_custom_border_color && has_custom_border_color_) ? 1u : 0u;
    key.unnormalized_coordinates = sd.unnormalized_coordinates ? 1u : 0u;
    if (key.unnormalized_coordinates) {
        /* Enforce Vulkan VUID-VkSamplerCreateInfo-unnormalizedCoordinates-01072..01077. */
        key.min_filter = key.mag_filter;
        key.mip_mode = static_cast<uint32_t>(VK_SAMPLER_MIPMAP_MODE_NEAREST);
        key.aniso_enable = 0u;
        const float one = 1.0f;
        std::memcpy(&key.max_aniso_bits, &one, sizeof(uint32_t));
        key.compare_enable = 0u;
        key.min_lod_bits = 0u;
        key.max_lod_bits = 0u;
        if (key.addr_u != static_cast<uint32_t>(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE) &&
            key.addr_u != static_cast<uint32_t>(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER)) {
            key.addr_u = static_cast<uint32_t>(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        }
        if (key.addr_v != static_cast<uint32_t>(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE) &&
            key.addr_v != static_cast<uint32_t>(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER)) {
            key.addr_v = static_cast<uint32_t>(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        }
    }
    if (key.use_custom_border) {
        std::memcpy(key.custom_border_rgba, sd.custom_border_rgba, sizeof(key.custom_border_rgba));
    }

    auto it = sampler_cache_.find(key);
    if (it != sampler_cache_.end()) {
        it->second.lru_tick = ++cache_lru_clock_;
        prof_totals_.sampler_cache_hits++;
        return it->second.sampler;
    }

    prof_totals_.sampler_cache_misses++;
    if (sampler_cache_.size() >= kMaxCachedSamplers) {
        auto victim = sampler_cache_.end();
        for (auto vit = sampler_cache_.begin(); vit != sampler_cache_.end(); ++vit) {
            if (victim == sampler_cache_.end() || vit->second.lru_tick < victim->second.lru_tick) {
                victim = vit;
            }
        }
        if (victim != sampler_cache_.end()) {
            if (batch_.cmd != VK_NULL_HANDLE) {
                batch_.deferred_samplers.push_back(victim->second.sampler);
            } else if (vk_.destroy_sampler) {
                vk_.destroy_sampler(device_, victim->second.sampler, nullptr);
            }
            sampler_cache_.erase(victim);
        }
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.flags = key.flags;
    sci.magFilter = static_cast<VkFilter>(key.mag_filter);
    sci.minFilter = static_cast<VkFilter>(key.min_filter);
    sci.mipmapMode = static_cast<VkSamplerMipmapMode>(key.mip_mode);
    sci.addressModeU = static_cast<VkSamplerAddressMode>(key.addr_u);
    sci.addressModeV = static_cast<VkSamplerAddressMode>(key.addr_v);
    sci.addressModeW = static_cast<VkSamplerAddressMode>(key.addr_w);
    sci.mipLodBias = sd.lod_bias;
    sci.compareEnable = key.compare_enable ? VK_TRUE : VK_FALSE;
    sci.compareOp = sd.compare_op;
    std::memcpy(&sci.minLod, &key.min_lod_bits, sizeof(float));
    std::memcpy(&sci.maxLod, &key.max_lod_bits, sizeof(float));
    sci.unnormalizedCoordinates = key.unnormalized_coordinates ? VK_TRUE : VK_FALSE;
    if (key.aniso_enable) {
        sci.anisotropyEnable = VK_TRUE;
        sci.maxAnisotropy = eff_aniso;
    }
    sci.borderColor = eff_bc;
    VkSamplerReductionModeCreateInfo red_ci{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
    VkSamplerCustomBorderColorCreateInfoEXT cbc_ci{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    if (sd.reduction_mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) {
        red_ci.reductionMode = sd.reduction_mode;
        red_ci.pNext = sci.pNext;
        sci.pNext = &red_ci;
    }
    if (key.use_custom_border) {
        std::memcpy(cbc_ci.customBorderColor.uint32, sd.custom_border_rgba, sizeof(sd.custom_border_rgba));
        cbc_ci.format = VK_FORMAT_UNDEFINED;
        cbc_ci.pNext = sci.pNext;
        sci.pNext = &cbc_ci;
    }
    VkSampler samp = VK_NULL_HANDLE;
    if (vk_.create_sampler(device_, &sci, nullptr, &samp) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    sampler_cache_.emplace(key, CachedSamplerEntry{samp, ++cache_lru_clock_});
    return samp;
}

void VulkanRuntime::destroy_sampler_cache_locked() {
    if (device_ != VK_NULL_HANDLE && vk_.destroy_sampler) {
        for (auto &kv : sampler_cache_) {
            if (kv.second.sampler != VK_NULL_HANDLE) {
                vk_.destroy_sampler(device_, kv.second.sampler, nullptr);
            }
        }
    }
    sampler_cache_.clear();
}

bool VulkanRuntime::init(const vulkend_config_t *cfg, struct vulkend_mem *mem) {
    if (!cfg) return false;
    cfg_ = *cfg;
    mem_ = mem;
    init_env_config();
    write_watch_.set_mode(env_.write_watch_mode);
    write_watch_.set_enabled(env_.write_watch);
    demand_d2h_.set_enabled(env_.demand_d2h);
    demand_d2h_.set_callback(&VulkanRuntime::demand_flush_surface_cb, this);

    if (!load_icd(cfg->host_icd_path)) return false;
    if (!create_device()) return false;
    if (!init_arena(cfg->transient_arena_bytes)) return false;
    if (!init_compute_descriptors()) return false;
    if (!init_graphics_descriptors()) return false;

    if (has_bda_ && env_.persistent_gpu_pt) {
        auto ops = make_gpu_pt_ops();
        if (!gpu_pt_scratch_.init(ops)) {
            if (env_.vulkend_debug || env_.exec_debug >= 1) {
                std::fprintf(stderr, "[vulkend:gpu_pt] scratch page init failed; disabling persistent GPU PT\n");
            }
            env_.persistent_gpu_pt = false;
        }
    }

    shader_cache_.init(&vk_, device_, pipe_cache_, compute_layout_, graphics_layout_, 4096u);
    shader_cache_.set_gpl_enabled(has_gpl_, env_.gpl_fast_link);
    {
        VkDescriptorSetLayout gfx_dsls[4] = {
            gfx_set0_layout_, use_gfx_set1_dynamic_ ? gfx_set1_layout_ : set1_layout_,
            gfx_set2_layout_, gfx_set3_layout_
        };
        shader_cache_.set_graphics_set_layouts(gfx_dsls, 4u);
    }
    initialized_ = true;
    register_runtime_for_atexit(this);
    return true;
}

void VulkanRuntime::destroy() {
    if (!initialized_ && device_ == VK_NULL_HANDLE && instance_ == VK_NULL_HANDLE && vk_.icd_dl == nullptr) {
        return;
    }
    initialized_ = false;
    unregister_runtime_for_atexit(this);
    demand_d2h_.disarm_all();
    std::lock_guard<std::mutex> lock(exec_mu_);
    HostDrmPassthroughGuard drm_guard;
    if (batch_.cmd != VK_NULL_HANDLE) {
        flush_batch_locked(nullptr, /*flush_surfaces=*/true, /*wait_gpu=*/true);
    }
    wait_all_slots_locked(nullptr);
    if (vk_.destroy_framebuffer && device_ != VK_NULL_HANDLE) {
        for (VkFramebuffer fb : batch_.deferred_framebuffers) {
            if (fb != VK_NULL_HANDLE) vk_.destroy_framebuffer(device_, fb, nullptr);
        }
        batch_.deferred_framebuffers.clear();
        for (uint32_t si = 0; si < kMaxInFlightFrames; ++si) {
            for (VkFramebuffer fb : frame_slots_[si].deferred_framebuffers) {
                if (fb != VK_NULL_HANDLE) vk_.destroy_framebuffer(device_, fb, nullptr);
            }
            frame_slots_[si].deferred_framebuffers.clear();
        }
    }
    save_pipeline_cache_to_disk();
    shader_cache_.destroy();
    if (vk_.device_wait_idle && device_ != VK_NULL_HANDLE) {
        vk_.device_wait_idle(device_);
    }
    write_watch_.unarm_all();
    destroy_mt_sec_workers_locked();
    destroy_tile_compute_resources_locked();
    destroy_sampler_cache_locked();
    destroy_host_swapchains_locked();
    destroy_resident_surfaces_locked();
    destroy_transient_attachments_locked();
    destroy_host_buffer_cache_locked();
    destroy_compact_tex_samp_cache_locked();
    destroy_gpu_pts_locked();
    {
        std::lock_guard<std::mutex> slock(flat_slab_mu_);
        flat_slab_pool_.destroy();
        flat_slab_pool_ready_.store(false, std::memory_order_release);
    }
    flat_desc_resolver_.clear_all();
    resident_surface_by_bo_.clear();
    destroy_persist_radix_locked();
    emit_prof_summary_locked();
    for (auto &slab : imported_slabs_) {
        if (slab.buf != VK_NULL_HANDLE && vk_.destroy_buffer) vk_.destroy_buffer(device_, slab.buf, nullptr);
        if (slab.mem != VK_NULL_HANDLE && vk_.free_mem) vk_.free_mem(device_, slab.mem, nullptr);
    }
    {
        std::lock_guard<std::mutex> llock(lazy_uma_mu_);
        imported_slabs_.clear();
    }
#if defined(__linux__)
    for (auto &la : lazy_udmabuf_arenas_) {
        if (la.udmabuf_fd >= 0) ::close(la.udmabuf_fd);
        if (la.memfd_dup >= 0) ::close(la.memfd_dup);
    }
#endif
    lazy_udmabuf_arenas_.clear();
    has_lazy_uma_arenas_.store(false, std::memory_order_release);
    if (dummy_scratch_buf_ != VK_NULL_HANDLE && vk_.destroy_buffer) {
        vk_.destroy_buffer(device_, dummy_scratch_buf_, nullptr);
        dummy_scratch_buf_ = VK_NULL_HANDLE;
    }
    if (dummy_scratch_mem_ != VK_NULL_HANDLE && vk_.free_mem) {
        vk_.free_mem(device_, dummy_scratch_mem_, nullptr);
        dummy_scratch_mem_ = VK_NULL_HANDLE;
    }
    dummy_scratch_bda_ = 0u;
    for (auto &sp : bda_snap_pool_) {
        std::free(sp.first);
    }
    bda_snap_pool_.clear();
    if (arena_.slab_mapped && vk_.unmap_mem && arena_.slab_mem != VK_NULL_HANDLE) {
        vk_.unmap_mem(device_, arena_.slab_mem);
        arena_.slab_mapped = nullptr;
    }
    if (arena_.slab_buf != VK_NULL_HANDLE) {
        vk_.destroy_buffer(device_, arena_.slab_buf, nullptr);
        arena_.slab_buf = VK_NULL_HANDLE;
    }
    if (arena_.slab_mem != VK_NULL_HANDLE) {
        vk_.free_mem(device_, arena_.slab_mem, nullptr);
        arena_.slab_mem = VK_NULL_HANDLE;
    }
    if (tl_mailbox_ptr_ && vk_.unmap_mem && tl_mailbox_mem_ != VK_NULL_HANDLE) {
        vk_.unmap_mem(device_, tl_mailbox_mem_);
        tl_mailbox_ptr_ = nullptr;
    }
    if (tl_mailbox_buf_ != VK_NULL_HANDLE) {
        vk_.destroy_buffer(device_, tl_mailbox_buf_, nullptr);
        tl_mailbox_buf_ = VK_NULL_HANDLE;
    }
    if (tl_mailbox_mem_ != VK_NULL_HANDLE) {
        vk_.free_mem(device_, tl_mailbox_mem_, nullptr);
        tl_mailbox_mem_ = VK_NULL_HANDLE;
    }
    if (timeline_sem_ != VK_NULL_HANDLE) {
        vk_.destroy_semaphore(device_, timeline_sem_, nullptr);
        timeline_sem_ = VK_NULL_HANDLE;
    }
    for (uint32_t si = 0; si < kMaxInFlightFrames; ++si) {
        if (frame_slots_[si].ts_query_pool != VK_NULL_HANDLE && vk_.destroy_query_pool) {
            vk_.destroy_query_pool(device_, frame_slots_[si].ts_query_pool, nullptr);
            frame_slots_[si].ts_query_pool = VK_NULL_HANDLE;
            frame_slots_[si].ts_query_active = false;
        }
        if (frame_slots_[si].pass_ts_pool != VK_NULL_HANDLE && vk_.destroy_query_pool) {
            vk_.destroy_query_pool(device_, frame_slots_[si].pass_ts_pool, nullptr);
            frame_slots_[si].pass_ts_pool = VK_NULL_HANDLE;
            frame_slots_[si].pass_ts_used = 0u;
            frame_slots_[si].pass_ts_spans.clear();
        }
        if (frame_slots_[si].desc_pool != VK_NULL_HANDLE && vk_.destroy_desc_pool) {
            vk_.destroy_desc_pool(device_, frame_slots_[si].desc_pool, nullptr);
            frame_slots_[si].desc_pool = VK_NULL_HANDLE;
        }
    }
    desc_pool_ = VK_NULL_HANDLE;
    cached_gfx_set2_.clear();
    cached_gfx_set3_.clear();
    persistent_set1_ = VK_NULL_HANDLE;
    if (persistent_desc_pool_ != VK_NULL_HANDLE && vk_.destroy_desc_pool) {
        vk_.destroy_desc_pool(device_, persistent_desc_pool_, nullptr);
        persistent_desc_pool_ = VK_NULL_HANDLE;
    }
    if (graphics_layout_ != VK_NULL_HANDLE) {
        vk_.destroy_pipeline_layout(device_, graphics_layout_, nullptr);
        graphics_layout_ = VK_NULL_HANDLE;
    }
    if (gfx_set3_layout_ != VK_NULL_HANDLE) {
        vk_.destroy_desc_set_layout(device_, gfx_set3_layout_, nullptr);
        gfx_set3_layout_ = VK_NULL_HANDLE;
    }
    if (gfx_set2_layout_ != VK_NULL_HANDLE) {
        vk_.destroy_desc_set_layout(device_, gfx_set2_layout_, nullptr);
        gfx_set2_layout_ = VK_NULL_HANDLE;
    }
    if (gfx_set0_layout_ != VK_NULL_HANDLE) {
        vk_.destroy_desc_set_layout(device_, gfx_set0_layout_, nullptr);
        gfx_set0_layout_ = VK_NULL_HANDLE;
    }
    if (compute_layout_ != VK_NULL_HANDLE) {
        vk_.destroy_pipeline_layout(device_, compute_layout_, nullptr);
        compute_layout_ = VK_NULL_HANDLE;
    }
    if (set0_layout_ != VK_NULL_HANDLE) {
        vk_.destroy_desc_set_layout(device_, set0_layout_, nullptr);
        set0_layout_ = VK_NULL_HANDLE;
    }
    if (gfx_set1_layout_ != VK_NULL_HANDLE) {
        vk_.destroy_desc_set_layout(device_, gfx_set1_layout_, nullptr);
        gfx_set1_layout_ = VK_NULL_HANDLE;
    }
    if (set1_layout_ != VK_NULL_HANDLE) {
        vk_.destroy_desc_set_layout(device_, set1_layout_, nullptr);
        set1_layout_ = VK_NULL_HANDLE;
    }
    if (set2_layout_ != VK_NULL_HANDLE) {
        vk_.destroy_desc_set_layout(device_, set2_layout_, nullptr);
        set2_layout_ = VK_NULL_HANDLE;
    }
    if (set3_layout_ != VK_NULL_HANDLE) {
        vk_.destroy_desc_set_layout(device_, set3_layout_, nullptr);
        set3_layout_ = VK_NULL_HANDLE;
    }
    if (device_ != VK_NULL_HANDLE) {
        if (dummy_sampler_ != VK_NULL_HANDLE && vk_.destroy_sampler) {
            vk_.destroy_sampler(device_, dummy_sampler_, nullptr);
            dummy_sampler_ = VK_NULL_HANDLE;
        }
        if (dummy_tex_view_ != VK_NULL_HANDLE && vk_.destroy_image_view) {
            vk_.destroy_image_view(device_, dummy_tex_view_, nullptr);
            dummy_tex_view_ = VK_NULL_HANDLE;
        }
        if (dummy_tex_image_ != VK_NULL_HANDLE && vk_.destroy_image) {
            vk_.destroy_image(device_, dummy_tex_image_, nullptr);
            dummy_tex_image_ = VK_NULL_HANDLE;
        }
        if (dummy_tex_mem_ != VK_NULL_HANDLE && vk_.free_mem) {
            vk_.free_mem(device_, dummy_tex_mem_, nullptr);
            dummy_tex_mem_ = VK_NULL_HANDLE;
        }
        dummy_tex_ready_ = false;
        for (auto &pe : image_pool_) {
            if (pe.view != VK_NULL_HANDLE && vk_.destroy_image_view) vk_.destroy_image_view(device_, pe.view, nullptr);
            if (pe.image != VK_NULL_HANDLE && vk_.destroy_image) vk_.destroy_image(device_, pe.image, nullptr);
            if (pe.mem != VK_NULL_HANDLE && vk_.free_mem) vk_.free_mem(device_, pe.mem, nullptr);
        }
        image_pool_.clear();
    }
    if (device_ != VK_NULL_HANDLE) {
        for (auto &kv : msaa_ext_pipes_) {
            if (kv.second != VK_NULL_HANDLE && vk_.destroy_pipeline) {
                vk_.destroy_pipeline(device_, kv.second, nullptr);
            }
        }
        msaa_ext_pipes_.clear();
        for (auto &kv : msaa_pre_pipes_) {
            if (kv.second != VK_NULL_HANDLE && vk_.destroy_pipeline) {
                vk_.destroy_pipeline(device_, kv.second, nullptr);
            }
        }
        msaa_pre_pipes_.clear();
        for (int k = 0; k < 3; ++k) {
            if (msaa_pre_fs_[k] != VK_NULL_HANDLE && vk_.destroy_shader_module) {
                vk_.destroy_shader_module(device_, msaa_pre_fs_[k], nullptr);
                msaa_pre_fs_[k] = VK_NULL_HANDLE;
            }
        }
        if (msaa_ext_vs_ != VK_NULL_HANDLE && vk_.destroy_shader_module) {
            vk_.destroy_shader_module(device_, msaa_ext_vs_, nullptr);
            msaa_ext_vs_ = VK_NULL_HANDLE;
        }
        for (int k = 0; k < 3; ++k) {
            if (msaa_ext_fs_[k] != VK_NULL_HANDLE && vk_.destroy_shader_module) {
                vk_.destroy_shader_module(device_, msaa_ext_fs_[k], nullptr);
                msaa_ext_fs_[k] = VK_NULL_HANDLE;
            }
        }
        if (msaa_ext_desc_pool_ != VK_NULL_HANDLE && vk_.destroy_desc_pool) {
            vk_.destroy_desc_pool(device_, msaa_ext_desc_pool_, nullptr);
            msaa_ext_desc_pool_ = VK_NULL_HANDLE;
        }
        if (msaa_ext_pipe_layout_ != VK_NULL_HANDLE && vk_.destroy_pipeline_layout) {
            vk_.destroy_pipeline_layout(device_, msaa_ext_pipe_layout_, nullptr);
            msaa_ext_pipe_layout_ = VK_NULL_HANDLE;
        }
        if (msaa_ext_set_layout_ != VK_NULL_HANDLE && vk_.destroy_desc_set_layout) {
            vk_.destroy_desc_set_layout(device_, msaa_ext_set_layout_, nullptr);
            msaa_ext_set_layout_ = VK_NULL_HANDLE;
        }
    }
    if (vk_.destroy_render_pass && device_ != VK_NULL_HANDLE) {
        for (auto &kv : render_pass_cache_) {
            if (kv.second != VK_NULL_HANDLE) {
                vk_.destroy_render_pass(device_, kv.second, nullptr);
            }
        }
        render_pass_cache_.clear();
    }
    if (pipe_cache_ != VK_NULL_HANDLE) {
        vk_.destroy_pipeline_cache(device_, pipe_cache_, nullptr);
        pipe_cache_ = VK_NULL_HANDLE;
    }
    for (uint32_t si = 0; si < kMaxInFlightFrames; ++si) {
        if (frame_slots_[si].cmd_pool != VK_NULL_HANDLE && vk_.destroy_cmd_pool) {
            vk_.destroy_cmd_pool(device_, frame_slots_[si].cmd_pool, nullptr);
            frame_slots_[si].cmd_pool = VK_NULL_HANDLE;
            frame_slots_[si].cmd = VK_NULL_HANDLE;
        }
    }
    cmd_pool_ = VK_NULL_HANDLE;
    if (xfer_cmd_pool_ != VK_NULL_HANDLE && vk_.destroy_cmd_pool) {
        vk_.destroy_cmd_pool(device_, xfer_cmd_pool_, nullptr);
        xfer_cmd_pool_ = VK_NULL_HANDLE;
    }
    for (uint32_t xi = 0; xi < kMaxInFlightFrames; ++xi) {
        xfer_cmds_[xi] = VK_NULL_HANDLE;
        xfer_cmd_tl_[xi] = 0u;
    }
    xfer_queue_ = VK_NULL_HANDLE;
    xfer_queue_family_ = UINT32_MAX;
    pending_xfer_wait_tl_ = 0u;
    pending_xfer_acquire_keys_.clear();
    if (device_ != VK_NULL_HANDLE) {
        vk_.destroy_device(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vk_.destroy_instance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    if (vk_.icd_dl) {
        dlclose(vk_.icd_dl);
        vk_.icd_dl = nullptr;
    }
}

bool VulkanRuntime::arena_alloc(size_t size, size_t align,
                                ArenaAllocation *out_alloc, vulkend_stats_t *stats) {
    if (!out_alloc || arena_.slab_buf == VK_NULL_HANDLE) return false;
    const size_t a = std::max<size_t>(align, 64u);
    const size_t sz = std::max<size_t>(size, 64u);
    const size_t cap = static_cast<size_t>(arena_.capacity);
    if (sz > cap) return false;

    auto compute_live_start = [&]() -> std::pair<bool, size_t> {
        for (const auto &pb : arena_.pending) {
            if (pb.has_allocs) {
                return {true, static_cast<size_t>(pb.start_offset)};
            }
        }
        if (arena_.batch_has_allocs) {
            return {true, static_cast<size_t>(arena_.batch_start_offset)};
        }
        return {false, 0u};
    };

    size_t aligned_head = 0u;
    bool placed = false;
    for (int attempt = 0; attempt <= static_cast<int>(kMaxInFlightFrames) + 1; ++attempt) {
        auto [has_live, live_start] = compute_live_start();
        if (!has_live) {
            arena_.head = 0;
            arena_.tail = 0;
            arena_.batch_start_offset = 0;
            arena_.wrapped = false;
            aligned_head = 0u;
            if (sz <= cap) {
                placed = true;
                break;
            }
            return false;
        }

        if (!arena_.wrapped) {
            const size_t cand = align_up(static_cast<size_t>(arena_.head), a);
            if (cand + sz <= cap) {
                aligned_head = cand;
                placed = true;
                break;
            }
            if (sz < live_start) {
                aligned_head = 0u;
                arena_.wrapped = true;
                prof_totals_.arena_wraps++;
                placed = true;
                break;
            }
        } else {
            const size_t cand = align_up(static_cast<size_t>(arena_.head), a);
            if (cand + sz < live_start) {
                aligned_head = cand;
                placed = true;
                break;
            }
        }

        if (attempt == 0) {
            if (!reclaim_completed_slots_locked(stats)) {
                std::fprintf(stderr, "[EMU_FAIL_LOUD] [BDA_FAULT] arena_alloc: completed async slot reported GPU fault\n");
            }
            arena_reclaim_completed(stats);
        } else {
            if (!reclaim_oldest_inflight_slot_locked(stats)) {
                break;
            }
            prof_totals_.arena_slot_reclaims++;
        }
    }
    if (!placed) return false;

    if (!arena_.batch_has_allocs) {
        arena_.batch_start_offset = aligned_head;
        arena_.batch_has_allocs = true;
    }
    arena_.head = aligned_head + sz;
    out_alloc->buffer = arena_.slab_buf;
    out_alloc->offset = aligned_head;
    out_alloc->size = sz;
    out_alloc->cpu_ptr = static_cast<uint8_t *>(arena_.slab_mapped) + aligned_head;
    out_alloc->bda = arena_.slab_bda ? (arena_.slab_bda + aligned_head) : 0;
    out_alloc->batch_id = arena_.current_batch_id;
    if (stats) stats->arena_alloc_bytes += sz;
    return true;
}

void VulkanRuntime::arena_commit_batch(uint64_t timeline_value) {
    FrameArena::PendingBatch b{};
    b.batch_id = arena_.current_batch_id++;
    b.timeline_value = timeline_value;
    b.start_offset = arena_.batch_has_allocs ? arena_.batch_start_offset : arena_.head;
    b.end_offset = arena_.head;
    b.has_allocs = arena_.batch_has_allocs;
    arena_.pending.push_back(b);
    arena_.batch_start_offset = arena_.head;
    arena_.batch_has_allocs = false;
}

void VulkanRuntime::arena_reclaim_completed(vulkend_stats_t *stats) {
    if (arena_.pending.empty()) {
        if (!arena_.batch_has_allocs) {
            arena_.head = 0;
            arena_.tail = 0;
            arena_.batch_start_offset = 0;
            arena_.wrapped = false;
        }
        return;
    }
    uint64_t completed = 0;
    if (has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE && vk_.get_sem_counter) {
        if (vk_.get_sem_counter(device_, timeline_sem_, &completed) != VK_SUCCESS) {
            return;
        }
    } else {
        completed = UINT64_MAX;
    }

    /* Do not free arena memory for batches whose FrameSlot has not yet been
     * reclaimed (reclaim_slot_locked still reads slot.fault_checks from it). */
    uint64_t min_inflight_slot_tl = UINT64_MAX;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (frame_slots_[si].in_flight && frame_slots_[si].timeline_value > 0u &&
            frame_slots_[si].timeline_value < min_inflight_slot_tl) {
            min_inflight_slot_tl = frame_slots_[si].timeline_value;
        }
    }

    while (!arena_.pending.empty() &&
           arena_.pending.front().timeline_value <= completed &&
           arena_.pending.front().timeline_value < min_inflight_slot_tl) {
        arena_.tail = arena_.pending.front().end_offset;
        arena_.pending.pop_front();
        if (stats) stats->arena_reclaimed_batches++;
    }

    bool has_live = false;
    VkDeviceSize live_start = 0;
    for (const auto &pb : arena_.pending) {
        if (pb.has_allocs) {
            has_live = true;
            live_start = pb.start_offset;
            break;
        }
    }
    if (!has_live && arena_.batch_has_allocs) {
        has_live = true;
        live_start = arena_.batch_start_offset;
    }
    if (!has_live) {
        arena_.head = 0;
        arena_.tail = 0;
        arena_.batch_start_offset = 0;
        arena_.wrapped = false;
    } else {
        arena_.tail = live_start;
        arena_.wrapped = (arena_.head < live_start);
    }
}

bool VulkanRuntime::submit_and_wait_timeline(VkCommandBuffer cmd, uint64_t *out_val,
                                             vulkend_stats_t *stats,
                                             uint64_t pre_sig_val,
                                             uint64_t *out_submit_us,
                                             uint64_t *out_wait_us) {
    if (out_submit_us) *out_submit_us = 0ULL;
    if (out_wait_us) *out_wait_us = 0ULL;
    uint64_t sig_val = (pre_sig_val != 0u) ? pre_sig_val : (timeline_next_++);
    const bool use_timeline = (has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE &&
                               vk_.wait_semaphores != nullptr);
    VkFence fence = VK_NULL_HANDLE;
    if (!use_timeline) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vk_.create_fence(device_, &fci, nullptr, &fence) != VK_SUCCESS) return false;
    }

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    VkTimelineSemaphoreSubmitInfo tsi{};
    const uint64_t xfer_wait_val = pending_xfer_wait_tl_;
    const VkPipelineStageFlags xfer_wait_stage =
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSemaphore wait_sems[2]{};
    VkPipelineStageFlags wait_stages[2]{};
    uint64_t wait_vals[2]{};
    uint32_t wait_cnt = 0u;
    VkSemaphore sig_sems[2]{};
    uint64_t sig_vals[2]{};
    uint32_t sig_cnt = 0u;
    if (use_timeline) {
        if (xfer_wait_val != 0u) {
            wait_sems[wait_cnt] = timeline_sem_;
            wait_stages[wait_cnt] = xfer_wait_stage;
            wait_vals[wait_cnt] = xfer_wait_val;
            wait_cnt++;
        }
        if (pending_present_wait_sem_ != VK_NULL_HANDLE) {
            wait_sems[wait_cnt] = pending_present_wait_sem_;
            wait_stages[wait_cnt] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            wait_vals[wait_cnt] = 0u;
            wait_cnt++;
            pending_present_wait_sem_ = VK_NULL_HANDLE;
        }
        sig_sems[sig_cnt] = timeline_sem_;
        sig_vals[sig_cnt] = sig_val;
        sig_cnt++;
        if (pending_present_signal_sem_ != VK_NULL_HANDLE) {
            sig_sems[sig_cnt] = pending_present_signal_sem_;
            sig_vals[sig_cnt] = 0u;
            sig_cnt++;
            pending_present_signal_sem_ = VK_NULL_HANDLE;
        }
        tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.waitSemaphoreValueCount = wait_cnt;
        tsi.pWaitSemaphoreValues = wait_cnt ? wait_vals : nullptr;
        tsi.signalSemaphoreValueCount = sig_cnt;
        tsi.pSignalSemaphoreValues = sig_vals;
        si.pNext = &tsi;
        si.waitSemaphoreCount = wait_cnt;
        si.pWaitSemaphores = wait_cnt ? wait_sems : nullptr;
        si.pWaitDstStageMask = wait_cnt ? wait_stages : nullptr;
        si.signalSemaphoreCount = sig_cnt;
        si.pSignalSemaphores = sig_sems;
    } else {
        if (pending_present_wait_sem_ != VK_NULL_HANDLE) {
            wait_sems[0] = pending_present_wait_sem_;
            wait_stages[0] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            si.waitSemaphoreCount = 1u;
            si.pWaitSemaphores = wait_sems;
            si.pWaitDstStageMask = wait_stages;
            pending_present_wait_sem_ = VK_NULL_HANDLE;
        }
        if (pending_present_signal_sem_ != VK_NULL_HANDLE) {
            sig_sems[0] = pending_present_signal_sem_;
            si.signalSemaphoreCount = 1u;
            si.pSignalSemaphores = sig_sems;
            pending_present_signal_sem_ = VK_NULL_HANDLE;
        }
    }

    const bool prof_fine = (env_.profile_level >= 2 || !env_.trace_json_path.empty());
    const uint64_t qseq = queue_submit_seq_next_++;
    VkResult vr = VK_ERROR_UNKNOWN;
    std::chrono::steady_clock::time_point t_q0{};
    std::chrono::steady_clock::time_point t_q1{};
    {
        std::unique_lock<std::mutex> qlk(queue_mu_);
        queue_cv_.wait(qlk, [&]() { return queue_submit_seq_done_ + 1u == qseq; });
        t_q0 = prof_fine ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        vr = vk_.queue_submit(queue_, 1, &si, fence);
        t_q1 = prof_fine ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        queue_submit_seq_done_ = qseq;
        qlk.unlock();
        queue_cv_.notify_all();
    }
    (void)check_vk_device_lost("submit_and_wait_timeline:vkQueueSubmit", vr);
    if (prof_fine) {
        prof_totals_.vk_submit_ms += std::chrono::duration<double, std::milli>(t_q1 - t_q0).count();
        if (out_submit_us) {
            *out_submit_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_q1 - t_q0).count());
        }
    }
    if (vr == VK_SUCCESS) {
        if (xfer_wait_val != 0u) pending_xfer_wait_tl_ = 0u;
        last_submitted_tl_.store(sig_val, std::memory_order_release);
        if (stats) stats->cmd_batches_submitted++;
        const auto t_w0 = std::chrono::steady_clock::now();
        if (use_timeline) {
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &timeline_sem_;
            wi.pValues = &sig_val;
            vr = vk_.wait_semaphores(device_, &wi, UINT64_MAX);
            (void)check_vk_device_lost("submit_and_wait_timeline:vkWaitSemaphores", vr);
        } else {
            vr = vk_.wait_for_fences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
            (void)check_vk_device_lost("submit_and_wait_timeline:vkWaitForFences", vr);
        }
        const auto t_w1 = std::chrono::steady_clock::now();
        const double wait_ms = std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();
        if (out_wait_us) {
            *out_wait_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_w1 - t_w0).count());
        }
        static const double kSlowWaitMs = []() -> double {
            if (const char *env = std::getenv("VULKEND_SLOW_WAIT_MS"); env && env[0] != '\0') {
                return std::strtod(env, nullptr);
            }
            return 5000.0;
        }();
        if (kSlowWaitMs > 0.0 && wait_ms >= kSlowWaitMs) {
            std::fprintf(stderr,
                         "[vulkend_runtime] SLOW_WAIT wait_ms=%.1f sig_val=%llu mode=%s cmd_batches=%llu dispatches=%llu draws=%llu\n",
                         wait_ms,
                         static_cast<unsigned long long>(sig_val),
                         use_timeline ? "timeline" : "fence",
                         static_cast<unsigned long long>(stats ? stats->cmd_batches_submitted : 0u),
                         static_cast<unsigned long long>(stats ? stats->compute_dispatches : 0u),
                         static_cast<unsigned long long>(stats ? stats->graphics_draws : 0u));
        }
        if (prof_fine) {
            prof_totals_.fence_wait_ms += std::chrono::duration<double, std::milli>(t_w1 - t_q1).count();
        }
    }
    if (fence != VK_NULL_HANDLE) {
        vk_.destroy_fence(device_, fence, nullptr);
    }
    if (out_val) *out_val = sig_val;
    return vr == VK_SUCCESS;
}

bool VulkanRuntime::submit_async_timeline(VkCommandBuffer cmd, uint64_t *out_val,
                                          vulkend_stats_t *stats,
                                          uint64_t pre_sig_val) {
    if (!has_timeline_sem_ || timeline_sem_ == VK_NULL_HANDLE) {
        return submit_and_wait_timeline(cmd, out_val, stats, pre_sig_val);
    }
    uint64_t sig_val = (pre_sig_val != 0u) ? pre_sig_val : (timeline_next_++);
    const uint64_t xfer_wait_val = pending_xfer_wait_tl_;
    const VkPipelineStageFlags xfer_wait_stage =
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSemaphore wait_sems[2]{};
    VkPipelineStageFlags wait_stages[2]{};
    uint64_t wait_vals[2]{};
    uint32_t wait_cnt = 0u;
    if (xfer_wait_val != 0u) {
        wait_sems[wait_cnt] = timeline_sem_;
        wait_stages[wait_cnt] = xfer_wait_stage;
        wait_vals[wait_cnt] = xfer_wait_val;
        wait_cnt++;
    }
    if (pending_present_wait_sem_ != VK_NULL_HANDLE) {
        wait_sems[wait_cnt] = pending_present_wait_sem_;
        wait_stages[wait_cnt] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        wait_vals[wait_cnt] = 0u;
        wait_cnt++;
        pending_present_wait_sem_ = VK_NULL_HANDLE;
    }
    VkSemaphore sig_sems[2]{};
    uint64_t sig_vals[2]{};
    uint32_t sig_cnt = 0u;
    sig_sems[sig_cnt] = timeline_sem_;
    sig_vals[sig_cnt] = sig_val;
    sig_cnt++;
    if (pending_present_signal_sem_ != VK_NULL_HANDLE) {
        sig_sems[sig_cnt] = pending_present_signal_sem_;
        sig_vals[sig_cnt] = 0u;
        sig_cnt++;
        pending_present_signal_sem_ = VK_NULL_HANDLE;
    }

    VkTimelineSemaphoreSubmitInfo tsi{};
    tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    tsi.waitSemaphoreValueCount = wait_cnt;
    tsi.pWaitSemaphoreValues = wait_cnt ? wait_vals : nullptr;
    tsi.signalSemaphoreValueCount = sig_cnt;
    tsi.pSignalSemaphoreValues = sig_vals;

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext = &tsi;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    si.waitSemaphoreCount = wait_cnt;
    si.pWaitSemaphores = wait_cnt ? wait_sems : nullptr;
    si.pWaitDstStageMask = wait_cnt ? wait_stages : nullptr;
    si.signalSemaphoreCount = sig_cnt;
    si.pSignalSemaphores = sig_sems;

    const bool prof_fine = (env_.profile_level >= 2 || !env_.trace_json_path.empty());
    const uint64_t qseq = queue_submit_seq_next_++;
    VkResult vr = VK_ERROR_UNKNOWN;
    {
        std::unique_lock<std::mutex> qlk(queue_mu_);
        queue_cv_.wait(qlk, [&]() { return queue_submit_seq_done_ + 1u == qseq; });
        const auto t_q0 = prof_fine ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        vr = vk_.queue_submit(queue_, 1, &si, VK_NULL_HANDLE);
        if (prof_fine) {
            const auto t_q1 = std::chrono::steady_clock::now();
            prof_totals_.vk_submit_ms += std::chrono::duration<double, std::milli>(t_q1 - t_q0).count();
        }
        queue_submit_seq_done_ = qseq;
        qlk.unlock();
        queue_cv_.notify_all();
    }
    (void)check_vk_device_lost("submit_async_timeline:vkQueueSubmit", vr);
    if (vr == VK_SUCCESS) {
        if (xfer_wait_val != 0u) pending_xfer_wait_tl_ = 0u;
        last_submitted_tl_.store(sig_val, std::memory_order_release);
        if (stats) {
            stats->cmd_batches_submitted++;
        }
    }
    if (out_val) *out_val = sig_val;
    return vr == VK_SUCCESS;
}

void VulkanRuntime::emit_timeline_marker_locked(VkCommandBuffer cmd, uint64_t sig_val) {
    if (!tl_mailbox_active() || cmd == VK_NULL_HANDLE || sig_val == 0u) return;
    const uint32_t val32 = static_cast<uint32_t>(sig_val);
    if (has_amd_buffer_marker_ && vk_.cmd_write_buffer_marker_amd) {
        vk_.cmd_write_buffer_marker_amd(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                        tl_mailbox_buf_, 0u, val32);
        return;
    }
    if (vk_.cmd_fill_buffer && vk_.cmd_pipeline_barrier) {
        VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        pre.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        pre.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vk_.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0u,
                                 1u, &pre, 0u, nullptr, 0u, nullptr);
        vk_.cmd_fill_buffer(cmd, tl_mailbox_buf_, 0u, 4u, val32);
        VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        post.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vk_.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0u,
                                 1u, &post, 0u, nullptr, 0u, nullptr);
    }
}

void VulkanRuntime::record_tl_wake_us(uint64_t tl_val) const {
    if (tl_val == 0u || (env_.profile_level < 1 && !tracing_enabled())) return;
    const uint32_t ridx = static_cast<uint32_t>(tl_val & (kTlWakeRingSize - 1u));
    tl_wake_us_[ridx].store(trace_now_us(), std::memory_order_relaxed);
    tl_wake_vals_[ridx].store(tl_val, std::memory_order_release);
}

double VulkanRuntime::compute_wakeup_lag_p50_us() const {
    if (prof_wakeup_lags_us_.empty()) return 0.0;
    std::vector<uint32_t> tmp = prof_wakeup_lags_us_;
    const size_t mid = tmp.size() / 2u;
    std::nth_element(tmp.begin(), tmp.begin() + mid, tmp.end());
    return static_cast<double>(tmp[mid]);
}

bool VulkanRuntime::wait_timeline_value(uint64_t val) {
    if (val == 0u || !has_timeline_sem_ || timeline_sem_ == VK_NULL_HANDLE || !vk_.wait_semaphores) {
        return true;
    }
    if (last_completed_tl_.load(std::memory_order_acquire) >= val) {
        return true;
    }
    if (tl_mailbox_active()) {
        const uint64_t sub = last_submitted_tl_.load(std::memory_order_acquire);
        if (val <= sub && (sub - val) < 0x40000000ULL) {
            const uint32_t cur32 = tl_mailbox_ptr_->load(std::memory_order_acquire);
            if (timeline_marker_reached(cur32, static_cast<uint32_t>(val))) {
                note_completed_tl(val);
                return true;
            }
        }
    }
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline_sem_;
    wi.pValues = &val;
    VkResult wvr = vk_.wait_semaphores(device_, &wi, UINT64_MAX);
    (void)check_vk_device_lost("wait_timeline_value:vkWaitSemaphores", wvr);
    bool ok = (wvr == VK_SUCCESS);
    if (ok) note_completed_tl(val);
    return ok;
}

bool VulkanRuntime::reclaim_slot_locked(FrameSlot &slot, vulkend_stats_t *stats) {
    if (!slot.in_flight) return true;
    const bool want_reclaim_t = (env_.profile_level > 0 || tracing_enabled());
    const auto t0 = want_reclaim_t ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};
    const uint64_t ts_rec0 = tracing_enabled() ? trace_now_us() : 0ULL;
    const uint64_t waited_val = slot.timeline_value;
    const bool had_uma = slot.has_uma_bda_writes;
    bool ok = wait_timeline_value(slot.timeline_value);
    if (want_reclaim_t) {
        const auto t1 = std::chrono::steady_clock::now();
        const double wait_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (env_.profile_level > 0) prof_totals_.submit_wait_ms += wait_ms;
        if (env_.profile_level >= 2 || tracing_enabled()) {
            prof_totals_.fence_wait_ms += wait_ms;
        }
    }
    slot.in_flight = false;
    slot.has_uma_bda_writes = false;
    slot.uma_write_unbounded = false;
    slot.uma_written_ranges.clear();
    update_flush_snapshot_locked();
    uint32_t slot_idx = static_cast<uint32_t>(&slot - &frame_slots_[0]);
    if (tracing_enabled()) {
        const uint64_t ts_rec1 = trace_now_us();
        record_trace_slice_locked("reclaim_slot", "vulkend.sync", kTraceTidSync,
                                  ts_rec0, ts_rec1 >= ts_rec0 ? ts_rec1 - ts_rec0 : 0ULL,
                                  slot_idx, 0u, true,
                                  "timeline_val", waited_val,
                                  "had_uma_writes", had_uma ? 1ULL : 0ULL);
        record_trace_counter_locked("inflight_slots", ts_rec1, "count", count_inflight_slots_locked());
    }
    sample_slot_gpu_timestamp_locked(slot, slot_idx);

    for (const auto &fc : slot.fault_checks) {
        const auto *ff = static_cast<const FaultFeedbackHeader *>(fc.fault_alloc.cpu_ptr);
        if (ff && ff->fault_count > 0u) {
            prof_totals_.bda_faults += ff->fault_count;
            const uint64_t fva = static_cast<uint64_t>(ff->fault_va_lo) |
                                 (static_cast<uint64_t>(ff->fault_va_hi) << 32);
            const vulkend_fault_kind_t fkind =
                (ff->fault_type == VULKEND_FAULT_MMU_PERMISSION)
                    ? VULKEND_FAULT_MMU_PERMISSION
                    : VULKEND_FAULT_MMU_TRANSLATION;
            const vulkend_fault_access_t faccess =
                (ff->fault_access == VULKEND_FAULT_ACCESS_READ)
                    ? VULKEND_FAULT_ACCESS_READ
                    : VULKEND_FAULT_ACCESS_WRITE;
            char fmsg[128];
            std::snprintf(fmsg, sizeof(fmsg),
                          "Shader indirect BDA fault via Fault Feedback SSBO (pc=0x%x count=%u)",
                          ff->fault_pc, ff->fault_count);
            const uint64_t fkey =
                ((fva >> 12) & 0xFFFFFFFFFULL) ^
                (static_cast<uint64_t>(ff->fault_pc & 0xFFFFFu) << 36) ^
                (static_cast<uint64_t>(ff->fault_type & 0xFu) << 56) ^
                (static_cast<uint64_t>(faccess & 0xFu) << 60);
            const bool log_distinct_fault =
                logged_bda_fault_keys_.size() < 64u &&
                logged_bda_fault_keys_.insert(fkey).second;
            if (env_.vulkend_debug || env_.strict_emu || log_distinct_fault) {
                vulkend_page_info_t fpi{};
                const bool f_mapped = vulkend_mem_probe_page(mem_, fc.as_nr, fva & ~0xFFFULL, &fpi);
                uint64_t f_host_bda = 0ULL;
                const vulkend_mem_access_t probe_acc =
                    (faccess == VULKEND_FAULT_ACCESS_WRITE) ? VULKEND_ACCESS_WRITE : VULKEND_ACCESS_READ;
                const bool f_bda_probed = f_mapped &&
                    vulkend_mem_bda_probe(mem_, fc.as_nr, fva & ~0xFFFULL, probe_acc, &f_host_bda);
                const uint64_t f_radix_gen = vulkend_mem_bda_get_gen(mem_);
                std::fprintf(stderr,
                             "[EMU_FAIL_LOUD] [BDA_FAULT] stage=async_slot slot=%u tl=%llu as=%u count=%u first_va=0x%llx pc=0x%x access=%d type=%u guest_mapped=%d perms=0x%x bda_probed=%d radix_gen=%llu cached_radix_gen=%llu persist_radix_gen=%llu shader_hash=0x%llx\n",
                             slot_idx, static_cast<unsigned long long>(waited_val),
                             fc.as_nr, ff->fault_count, static_cast<unsigned long long>(fva),
                             ff->fault_pc, static_cast<int>(faccess), ff->fault_type,
                             f_mapped ? 1 : 0, f_mapped ? fpi.perm_flags : 0u,
                             f_bda_probed ? 1 : 0,
                             static_cast<unsigned long long>(f_radix_gen),
                             static_cast<unsigned long long>(batch_.cached_radix_gen),
                             static_cast<unsigned long long>(persist_radix_.bda_gen),
                             static_cast<unsigned long long>(fc.shader_hash));
            }
            if (!fc.fail_only_if_strict || env_.strict_emu) {
                vulkend::gpu::raise_fault(mem_, fc.fault_cb, fc.fault_user, fkind,
                                          faccess, fc.as_nr, 3, fva, 0, 0, fmsg);
                ok = false;
                break;
            }
        }
    }
    slot.fault_checks.clear();

    for (VkFramebuffer fb : slot.deferred_framebuffers) {
        if (fb != VK_NULL_HANDLE && vk_.destroy_framebuffer) {
            vk_.destroy_framebuffer(device_, fb, nullptr);
        }
    }
    slot.deferred_framebuffers.clear();
    for (VkSampler smp : slot.deferred_samplers) {
        if (smp != VK_NULL_HANDLE && vk_.destroy_sampler) {
            vk_.destroy_sampler(device_, smp, nullptr);
        }
    }
    slot.deferred_samplers.clear();
    if (!slot.deferred_msaa_desc_sets.empty() && msaa_ext_desc_pool_ != VK_NULL_HANDLE && vk_.free_desc_sets) {
        vk_.free_desc_sets(device_, msaa_ext_desc_pool_,
                           static_cast<uint32_t>(slot.deferred_msaa_desc_sets.size()),
                           slot.deferred_msaa_desc_sets.data());
    }
    slot.deferred_msaa_desc_sets.clear();
    for (auto &pe : slot.deferred_images) {
        if (pe.format != VK_FORMAT_UNDEFINED && image_pool_.size() < 64u &&
            pe.image != VK_NULL_HANDLE && pe.view != VK_NULL_HANDLE && pe.mem != VK_NULL_HANDLE) {
            image_pool_.push_back(pe);
        } else {
            if (pe.view != VK_NULL_HANDLE && vk_.destroy_image_view) vk_.destroy_image_view(device_, pe.view, nullptr);
            if (pe.image != VK_NULL_HANDLE && vk_.destroy_image) vk_.destroy_image(device_, pe.image, nullptr);
            if (pe.mem != VK_NULL_HANDLE && vk_.free_mem) vk_.free_mem(device_, pe.mem, nullptr);
        }
    }
    slot.deferred_images.clear();
    if (persistent_desc_reset_pending_ && batch_.cmd == VK_NULL_HANDLE) {
        bool any_inflight = false;
        for (uint32_t si = 0; si < max_inflight_; ++si) {
            if (frame_slots_[si].in_flight) {
                any_inflight = true;
                break;
            }
        }
        if (!any_inflight) {
            reset_persistent_desc_caches_locked();
        }
    }
    release_bda_snaps_locked(slot.bda_snaps);
    for (uint32_t as_nr : slot.bda_as_nrs) {
        bool still_referenced = false;
        for (uint32_t si = 0; si < max_inflight_; ++si) {
            if (!frame_slots_[si].in_flight) continue;
            for (uint32_t other_as : frame_slots_[si].bda_as_nrs) {
                if (other_as == as_nr) {
                    still_referenced = true;
                    break;
                }
            }
            if (still_referenced) break;
        }
        if (!still_referenced && batch_.cmd != VK_NULL_HANDLE) {
            for (uint32_t cur_as : batch_.bda_as_nrs) {
                if (cur_as == as_nr) {
                    still_referenced = true;
                    break;
                }
            }
        }
        if (!still_referenced) {
            if (imported_slabs_.empty()) {
                vulkend_mem_bda_clear_as(mem_, as_nr);
            } else if (arena_.slab_bda != 0) {
                vulkend_mem_bda_clear_range(mem_, as_nr, arena_.slab_bda, arena_.slab_bda + arena_.capacity);
            }
        }
    }
    slot.bda_as_nrs.clear();
    arena_reclaim_completed(stats);
    (void)drain_retired_bos_locked();
    return ok;
}

bool VulkanRuntime::reclaim_completed_slots_locked(vulkend_stats_t *stats) {
    if (!has_timeline_sem_ || timeline_sem_ == VK_NULL_HANDLE || !vk_.get_sem_counter) {
        return true;
    }
    uint64_t completed = 0;
    if (vk_.get_sem_counter(device_, timeline_sem_, &completed) != VK_SUCCESS) {
        return true;
    }
    bool all_ok = true;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (frame_slots_[si].in_flight && frame_slots_[si].timeline_value <= completed) {
            if (!reclaim_slot_locked(frame_slots_[si], stats)) {
                all_ok = false;
            }
        }
    }
    (void)drain_retired_bos_locked();
    return all_ok;
}

bool VulkanRuntime::reclaim_oldest_inflight_slot_locked(vulkend_stats_t *stats) {
    int best_idx = -1;
    uint64_t best_tl = UINT64_MAX;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (frame_slots_[si].in_flight && frame_slots_[si].timeline_value < best_tl) {
            best_tl = frame_slots_[si].timeline_value;
            best_idx = static_cast<int>(si);
        }
    }
    if (best_idx < 0) return false;
    const bool slot_ok = reclaim_slot_locked(frame_slots_[static_cast<uint32_t>(best_idx)], stats);
    if (!slot_ok) {
        std::fprintf(stderr,
                     "[EMU_FAIL_LOUD] [BDA_FAULT] reclaim_oldest_inflight_slot: slot=%d reported GPU fault\n",
                     best_idx);
    }
    return true;
}

bool VulkanRuntime::wait_all_slots_locked(vulkend_stats_t *stats) {
    bool all_ok = true;
    bool any_inflight = false;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (frame_slots_[si].in_flight) { any_inflight = true; break; }
    }
    const uint32_t inflight_n = any_inflight ? count_inflight_slots_locked() : 0u;
    const uint64_t ts_w0 = (any_inflight && tracing_enabled()) ? trace_now_us() : 0ULL;
    if (any_inflight) prof_totals_.wait_all_slots_calls++;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (frame_slots_[si].in_flight) {
            if (!reclaim_slot_locked(frame_slots_[si], stats)) {
                all_ok = false;
            }
        }
    }
    if (any_inflight && tracing_enabled()) {
        const uint64_t ts_w1 = trace_now_us();
        record_trace_slice_locked("wait_all_slots", "vulkend.sync", kTraceTidSync,
                                  ts_w0, ts_w1 >= ts_w0 ? ts_w1 - ts_w0 : 0ULL,
                                  active_slot_, 0u, false,
                                  "inflight_slots", inflight_n);
    }
    for (auto &kv : host_buf_cache_) {
        kv.second.in_use_by_batch = false;
    }
    return all_ok;
}

bool VulkanRuntime::ensure_batch_open_locked() {
    if (batch_.cmd != VK_NULL_HANDLE) return true;

    FrameSlot &slot = frame_slots_[active_slot_];
    if (slot.in_flight) {
        reclaim_slot_locked(slot, nullptr);
    }

    vk_.reset_cmd_pool(device_, slot.cmd_pool, 0);
    vk_.reset_desc_pool(device_, slot.desc_pool, 0);
    slot.direct_dummy_buf = {};
    slot.direct_buf_cache.clear();
    slot.direct_set1_cache.clear();

    bool any_other_inflight = false;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (si != active_slot_ && frame_slots_[si].in_flight) {
            any_other_inflight = true;
            break;
        }
    }
    batch_.cmd = slot.cmd;
    batch_.cmd_state = AsyncBatchState::ActiveCmdState{};
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk_.begin_cmd_buf(batch_.cmd, &bi) != VK_SUCCESS) {
        batch_.cmd = VK_NULL_HANDLE;
    batch_.cmd_state = AsyncBatchState::ActiveCmdState{};
        return false;
    }
    /* Synchronize against any prior async-submitted FrameSlot on the same queue so
     * discrete GPUs (e.g. RADV) never overlap DCC/HTILE accesses across batches. */
    if (slot.ts_query_pool != VK_NULL_HANDLE && vk_.cmd_reset_query_pool && vk_.cmd_write_timestamp) {
        vk_.cmd_reset_query_pool(batch_.cmd, slot.ts_query_pool, 0u, 2u);
        vk_.cmd_write_timestamp(batch_.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, slot.ts_query_pool, 0u);
        slot.ts_query_active = true;
    }
    slot.pass_ts_used = 0u;
    slot.pass_ts_spans.clear();
    if (env_.gpu_pass_timing && slot.pass_ts_pool != VK_NULL_HANDLE && vk_.cmd_reset_query_pool) {
        vk_.cmd_reset_query_pool(batch_.cmd, slot.pass_ts_pool, 0u, FrameSlot::kMaxPassTsQueries);
    }
    if (!pending_xfer_acquire_keys_.empty() && xfer_queue_family_ != UINT32_MAX &&
        vk_.cmd_pipeline_barrier) {
        std::vector<VkImageMemoryBarrier> acq_bars;
        acq_bars.reserve(pending_xfer_acquire_keys_.size());
        for (const auto &ak : pending_xfer_acquire_keys_) {
            auto sit = resident_surfaces_.find(ak);
            if (sit == resident_surfaces_.end() || sit->second.image == VK_NULL_HANDLE) continue;
            VkImageMemoryBarrier imb{};
            imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            imb.srcAccessMask = 0u;
            imb.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                                VK_ACCESS_TRANSFER_WRITE_BIT;
            imb.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            imb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            imb.srcQueueFamilyIndex = xfer_queue_family_;
            imb.dstQueueFamilyIndex = queue_family_;
            imb.image = sit->second.image;
            imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            acq_bars.push_back(imb);
        }
        pending_xfer_acquire_keys_.clear();
        if (!acq_bars.empty()) {
            vk_.cmd_pipeline_barrier(batch_.cmd,
                                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     0u, 0u, nullptr, 0u, nullptr,
                                     static_cast<uint32_t>(acq_bars.size()), acq_bars.data());
        }
    }
    if (any_other_inflight) {
        emit_full_barrier_locked(batch_.cmd);
    }
    batch_.has_pending_compute_writes = false;
    batch_.kick_count = 0;
    return true;
}

void VulkanRuntime::emit_full_barrier_locked(VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE) return;
    if (has_sync2_ && vk_.cmd_pipeline_barrier2) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vk_.cmd_pipeline_barrier2(cmd, &dep);
    } else if (vk_.cmd_pipeline_barrier) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vk_.cmd_pipeline_barrier(cmd,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
}

void VulkanRuntime::emit_host_read_barrier_locked(VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE) return;
    const int bar_ts = env_.gpu_pass_timing
                           ? begin_gpu_pass_ts_locked(cmd, GpuPassKind::kBarrier)
                           : -1;
    if (has_sync2_ && vk_.cmd_pipeline_barrier2) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT |
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vk_.cmd_pipeline_barrier2(cmd, &dep);
    } else if (vk_.cmd_pipeline_barrier) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT |
                           VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vk_.cmd_pipeline_barrier(cmd,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    if (bar_ts >= 0) end_gpu_pass_ts_locked(cmd, bar_ts);
}

int VulkanRuntime::begin_gpu_pass_ts_locked(VkCommandBuffer cmd, GpuPassKind kind) {
    if (!env_.gpu_pass_timing || cmd == VK_NULL_HANDLE || cmd != batch_.cmd || !vk_.cmd_write_timestamp) {
        return -1;
    }
    FrameSlot &slot = frame_slots_[active_slot_];
    if (slot.pass_ts_pool == VK_NULL_HANDLE || slot.pass_ts_used + 2u > FrameSlot::kMaxPassTsQueries) {
        return -1;
    }
    const uint32_t q0 = slot.pass_ts_used++;
    vk_.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, slot.pass_ts_pool, q0);
    const int idx = static_cast<int>(slot.pass_ts_spans.size());
    slot.pass_ts_spans.push_back(GpuPassSpan{q0, 0u, kind, false});
    return idx;
}

void VulkanRuntime::end_gpu_pass_ts_locked(VkCommandBuffer cmd, int span_idx) {
    if (span_idx < 0 || !env_.gpu_pass_timing || cmd == VK_NULL_HANDLE ||
        cmd != batch_.cmd || !vk_.cmd_write_timestamp) {
        return;
    }
    FrameSlot &slot = frame_slots_[active_slot_];
    const size_t idx = static_cast<size_t>(span_idx);
    if (slot.pass_ts_pool == VK_NULL_HANDLE || idx >= slot.pass_ts_spans.size() ||
        slot.pass_ts_spans[idx].closed || slot.pass_ts_used >= FrameSlot::kMaxPassTsQueries) {
        return;
    }
    const uint32_t q1 = slot.pass_ts_used++;
    vk_.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.pass_ts_pool, q1);
    slot.pass_ts_spans[idx].end_q = q1;
    slot.pass_ts_spans[idx].closed = true;
}

void VulkanRuntime::close_active_render_pass_locked(VkCommandBuffer cmd) {
    const int span_idx = batch_.active_rp.gpu_pass_span_idx;
    if (batch_.active_rp.open && cmd != VK_NULL_HANDLE && vk_.cmd_end_rendering) {
        vk_.cmd_end_rendering(cmd);
    }
    if (span_idx >= 0) {
        end_gpu_pass_ts_locked(cmd, span_idx);
    }
    batch_.active_rp = ActiveRenderPassState{};
}

size_t VulkanRuntime::calc_resident_surface_bytes(const ResidentSurfaceEntry &e) {
    const auto bf = static_cast<vulkend_block_format_t>(e.key.block_format);
    const uint32_t bpp = e.bpp ? e.bpp : 4u;
    size_t single_plane = 0u;
    if (bf == VULKEND_BLOCK_AFBC || bf == VULKEND_BLOCK_AFBC_TILED) {
        vulkend_afbc_desc_t d = e.afbc_desc;
        d.width = e.key.width;
        d.height = e.key.height;
        d.bpp = bpp;
        if (bf == VULKEND_BLOCK_AFBC_TILED) d.tiled_headers = true;
        size_t total = 0;
        if (vulkend_afbc_calc_layout(&d, nullptr, nullptr, &total) == VULKEND_FAULT_NONE && total > 0) {
            single_plane = total;
        } else {
            single_plane = static_cast<size_t>(e.key.width) * e.key.height * bpp * 2u;
        }
    } else if (bf == VULKEND_BLOCK_TILED_U_INTERLEAVED) {
        const uint32_t tx = (e.key.width + 15u) / 16u;
        const uint32_t ty = (e.key.height + 15u) / 16u;
        single_plane = static_cast<size_t>(tx) * ty * 256u * bpp;
    } else {
        const uint32_t rstride = e.row_stride ? e.row_stride : (e.key.width * bpp);
        single_plane = static_cast<size_t>(e.key.height) * rstride;
    }
    if (e.msaa_layered && e.msaa_guest_samples > 1u && e.msaa_surface_stride > 0u) {
        return static_cast<size_t>(e.msaa_surface_stride) * (e.msaa_guest_samples - 1u) + single_plane;
    }
    return single_plane;
}

bool VulkanRuntime::is_surface_no_mmap_locked(const ResidentSurfaceEntry &e) const {
    if (!env_.lazy_no_mmap_d2h || !e.key.guest_va || !mem_) return false;
    /* v239 S3.1: Probe the starting page (4 KiB) of the surface's BO so padded
     * AFBC_TILED sizes at the tail of a PanVK slab BO never spill past the BO end
     * and falsely report nm=false. */
    uint64_t bg = 0u;
    bool nm = false;
    if (!vulkend_mem_lookup_bo_gen(mem_, e.key.as_nr, e.key.guest_va, 4096u, &bg, &nm)) {
        return false;
    }
    return nm;
}

bool VulkanRuntime::has_dirty_resident_surfaces_locked(bool skip_msaa_layered) const {
    for (const auto &kv : resident_surfaces_) {
        if (!kv.second.dirty_on_gpu) continue;
        if (skip_msaa_layered && (kv.second.msaa_layered || is_surface_no_mmap_locked(kv.second))) continue;
        return true;
    }
    return false;
}

void VulkanRuntime::record_uma_write_range_locked(uint32_t as_nr, uint64_t va, size_t len,
                                                  const ResidentSurfaceKey *origin_surface) {
    const bool was_dirty = batch_.has_uma_bda_writes;
    if (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED && len > 0u) {
        flat_desc_resolver_.bump_write_gen(as_nr, va, len);
    }
    batch_.has_uma_bda_writes = true;
    if (!was_dirty) update_flush_snapshot_locked();
    if (batch_.uma_write_unbounded) return;
    if (len == 0u) {
        batch_.uma_write_unbounded = true;
        batch_.uma_written_ranges.clear();
        return;
    }
    const uint64_t va_end = (va <= UINT64_MAX - static_cast<uint64_t>(len))
                                ? (va + static_cast<uint64_t>(len))
                                : UINT64_MAX;
    for (auto &r : batch_.uma_written_ranges) {
        if (r.as_nr == as_nr && va <= r.va_end && va_end >= r.va_start) {
            if (va < r.va_start) r.va_start = va;
            if (va_end > r.va_end) r.va_end = va_end;
            if (!origin_surface || !r.has_origin_surface || !(r.origin_surface == *origin_surface)) {
                r.has_origin_surface = false;
            }
            return;
        }
    }
    if (batch_.uma_written_ranges.size() >= 64u) {
        batch_.uma_write_unbounded = true;
        batch_.uma_written_ranges.clear();
        return;
    }
    UmaWriteRange nr{};
    nr.as_nr = as_nr;
    nr.va_start = va;
    nr.va_end = va_end;
    if (origin_surface) {
        nr.has_origin_surface = true;
        nr.origin_surface = *origin_surface;
    }
    batch_.uma_written_ranges.push_back(nr);
}

void VulkanRuntime::mark_uma_write_unbounded_locked() {
    const bool was_dirty = batch_.has_uma_bda_writes;
    batch_.has_uma_bda_writes = true;
    batch_.uma_write_unbounded = true;
    batch_.uma_written_ranges.clear();
    if (!was_dirty) update_flush_snapshot_locked();
}

bool VulkanRuntime::uma_ranges_overlap(const std::vector<UmaWriteRange> &ranges,
                                       uint32_t as_nr, uint64_t va, size_t len) {
    if (ranges.empty()) return false;
    if (len == 0u) return true;
    const uint64_t end = (va <= UINT64_MAX - static_cast<uint64_t>(len))
                             ? (va + static_cast<uint64_t>(len))
                             : UINT64_MAX;
    for (const auto &r : ranges) {
        if (as_nr != UINT32_MAX && r.as_nr != UINT32_MAX && r.as_nr != as_nr) continue;
        if (va < r.va_end && end > r.va_start) return true;
    }
    return false;
}

bool VulkanRuntime::batch_has_uma_writes_overlapping_locked(uint32_t as_nr, uint64_t va,
                                                            size_t len) const {
    if (!batch_.ssbos.empty()) {
        if (len == 0u) return true;
        const uint64_t end = (va <= UINT64_MAX - static_cast<uint64_t>(len))
                                 ? (va + static_cast<uint64_t>(len))
                                 : UINT64_MAX;
        for (const auto &sb : batch_.ssbos) {
            if (as_nr != UINT32_MAX && sb.as_nr != as_nr) continue;
            const uint64_t sb_end = (sb.guest_va <= UINT64_MAX - static_cast<uint64_t>(sb.size_bytes))
                                        ? (sb.guest_va + static_cast<uint64_t>(sb.size_bytes))
                                        : UINT64_MAX;
            if (va < sb_end && end > sb.guest_va) return true;
        }
    }
    if (!batch_.has_uma_bda_writes) return false;
    if (batch_.uma_write_unbounded || len == 0u) return true;
    if (uma_ranges_overlap(batch_.uma_written_ranges, as_nr, va, len)) return true;
    return vulkend_mem_bda_has_writable_overlap(mem_, as_nr, va, len);
}

bool VulkanRuntime::slot_has_uma_writes_overlapping_locked(const FrameSlot &slot, uint32_t as_nr,
                                                           uint64_t va, size_t len) const {
    if (!slot.in_flight || !slot.has_uma_bda_writes) return false;
    if (slot.uma_write_unbounded || len == 0u) return true;
    if (uma_ranges_overlap(slot.uma_written_ranges, as_nr, va, len)) return true;
    return vulkend_mem_bda_has_writable_overlap(mem_, as_nr, va, len);
}

bool VulkanRuntime::has_pending_uma_writes_locked() const {
    if (batch_.has_uma_bda_writes || !batch_.ssbos.empty()) return true;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (frame_slots_[si].in_flight && frame_slots_[si].has_uma_bda_writes) {
            return true;
        }
    }
    return false;
}

bool VulkanRuntime::has_pending_uma_writes_overlapping_locked(uint32_t as_nr, uint64_t va,
                                                              size_t len,
                                                              uint64_t completed_tl,
                                                              uint64_t max_tl_cap) const {
    if (max_tl_cap == 0u && batch_has_uma_writes_overlapping_locked(as_nr, va, len)) return true;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        const FrameSlot &slot = frame_slots_[si];
        if (completed_tl > 0u && slot.timeline_value > 0u && slot.timeline_value <= completed_tl) {
            continue;
        }
        if (max_tl_cap > 0u && slot.timeline_value > max_tl_cap) {
            continue;
        }
        if (slot_has_uma_writes_overlapping_locked(slot, as_nr, va, len)) {
            return true;
        }
    }
    return false;
}

void VulkanRuntime::invalidate_uma_overlapping_caches_locked(
    const std::vector<UmaWriteRange> &ranges) {
    uint64_t range_min_lo = UINT64_MAX;
    uint64_t range_max_hi = 0ULL;
    uint32_t single_as = UINT32_MAX;
    bool has_wildcard_as = false;
    for (const auto &r : ranges) {
        if (r.va_start < range_min_lo) range_min_lo = r.va_start;
        if (r.va_end > range_max_hi) range_max_hi = r.va_end;
        if (r.as_nr == UINT32_MAX) {
            has_wildcard_as = true;
        } else if (single_as == UINT32_MAX) {
            single_as = r.as_nr;
        } else if (single_as != r.as_nr) {
            has_wildcard_as = true;
        }
    }
    const bool ranges_empty = ranges.empty();
    auto ranges_hit = [&](uint32_t as_nr, uint64_t va, size_t len) -> bool {
        if (ranges_empty) return false;
        if (len == 0u) return true;
        if (!has_wildcard_as && as_nr != UINT32_MAX && as_nr != single_as) return false;
        const uint64_t end = (va <= UINT64_MAX - static_cast<uint64_t>(len))
                                 ? (va + static_cast<uint64_t>(len))
                                 : UINT64_MAX;
        if (end <= range_min_lo || va >= range_max_hi) return false;
        return uma_ranges_overlap(ranges, as_nr, va, len);
    };
    auto overlaps = [&](uint32_t as_nr, uint64_t va, size_t len) -> bool {
        if (len == 0u) return true;
        if (ranges_hit(as_nr, va, len)) return true;
        return vulkend_mem_bda_has_writable_overlap(mem_, as_nr, va, len);
    };
    for (auto &kv : resident_surfaces_) {
        ResidentSurfaceEntry &e = kv.second;
        if (e.dirty_on_gpu) continue;
        if (e.uma_write_epoch == 0u && e.last_verified_batch_seq == 0u && !e.g2g_synced_clean) {
            continue;
        }
        const size_t sb = calc_resident_surface_bytes(e);
        if (sb == 0u) {
            e.uma_write_epoch = 0u;
            e.last_verified_batch_seq = 0u;
            e.g2g_synced_clean = false;
            continue;
        }
        if (vulkend_mem_bda_has_writable_overlap(mem_, e.key.as_nr, e.key.guest_va, sb)) {
            e.uma_write_epoch = 0u;
            e.last_verified_batch_seq = 0u;
            e.g2g_synced_clean = false;
            continue;
        }
        bool should_invalidate = false;
        if (!ranges_empty && (has_wildcard_as || e.key.as_nr == UINT32_MAX || e.key.as_nr == single_as)) {
            const uint64_t lo = e.key.guest_va;
            const uint64_t hi = (lo <= UINT64_MAX - static_cast<uint64_t>(sb))
                                    ? (lo + static_cast<uint64_t>(sb))
                                    : UINT64_MAX;
            if (hi > range_min_lo && lo < range_max_hi) {
                for (const auto &r : ranges) {
                    if (r.as_nr != UINT32_MAX && r.as_nr != e.key.as_nr) continue;
                    if (lo < r.va_end && hi > r.va_start) {
                        if (!e.g2g_synced_clean || !r.has_origin_surface ||
                            !(r.origin_surface == e.key)) {
                            should_invalidate = true;
                            break;
                        }
                    }
                }
            }
        }
        if (should_invalidate) {
            e.uma_write_epoch = 0u;
            e.last_verified_batch_seq = 0u;
            e.g2g_synced_clean = false;
        }
    }
    for (auto &kv : srdt_cache_) {
        auto &se = kv.second;
        if (se.uma_write_epoch == 0u && !se.dir_bo_known_mmapped && srdt_batch_aliases_.empty()) {
            continue;
        }
        const size_t dir_bytes = static_cast<size_t>(kv.first.table_count) * 16u;
        bool hit = overlaps(kv.first.as_nr, kv.first.srdt_va, dir_bytes);
        if (!hit) {
            for (const auto &tbl : se.tables) {
                if (tbl.address == 0 || tbl.size_bytes == 0 || tbl.size_bytes > 65536u) continue;
                if (overlaps(kv.first.as_nr, tbl.address, static_cast<size_t>(tbl.size_bytes))) {
                    hit = true;
                    break;
                }
            }
        }
        if (hit) {
            se.uma_write_epoch = 0u;
            se.dir_bo_known_mmapped = false;
            srdt_batch_aliases_.clear();
        }
    }
    for (auto &kv : host_buf_cache_) {
        if (kv.second.uma_write_epoch == 0u) continue;
        if (overlaps(kv.first.as_nr, kv.first.guest_va, static_cast<size_t>(kv.first.size_bytes))) {
            kv.second.uma_write_epoch = 0u;
        }
    }
}

bool VulkanRuntime::wait_slots_for_va_range_locked(uint32_t as_nr, uint64_t va, size_t len,
                                                   vulkend_stats_t *stats,
                                                   uint64_t max_tl_cap) {
    if (len == 0u) return wait_all_slots_locked(stats);
    bool all_ok = true;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (max_tl_cap > 0u && frame_slots_[si].timeline_value > max_tl_cap) {
            continue;
        }
        if (slot_has_uma_writes_overlapping_locked(frame_slots_[si], as_nr, va, len)) {
            if (!reclaim_slot_locked(frame_slots_[si], stats)) {
                all_ok = false;
            }
        }
    }
    return all_ok;
}

bool VulkanRuntime::ensure_uma_writes_visible_to_cpu_range_locked(uint32_t as_nr, uint64_t va,
                                                                  size_t len,
                                                                  vulkend_stats_t *stats,
                                                                  UmaSyncSite site) {
    if (!has_pending_uma_writes_overlapping_locked(as_nr, va, len)) return true;
    const uint64_t ts_u0 = (tracing_enabled() || env_.profile_level > 0) ? trace_now_us() : 0ULL;
    const size_t si = static_cast<size_t>(site) < static_cast<size_t>(UmaSyncSite::kCount)
                          ? static_cast<size_t>(site)
                          : static_cast<size_t>(UmaSyncSite::kOther);
    prof_totals_.uma_cpu_sync_waits++;
    prof_totals_.uma_cpu_sync_site_waits[si]++;
    if (batch_has_uma_writes_overlapping_locked(as_nr, va, len)) {
        prof_totals_.flush_sync_wait_site[si]++;
        if (!flush_batch_locked(stats, /*flush_surfaces=*/false, /*wait_gpu=*/true, nullptr, FlushReason::kSyncWait)) {
            return false;
        }
    }
    if (max_inflight_ > 1u) {
        (void)wait_slots_for_va_range_locked(as_nr, va, len, stats);
    }
    if (tracing_enabled() || env_.profile_level > 0) {
        const uint64_t ts_u1 = trace_now_us();
        const uint64_t dur_us = (ts_u1 >= ts_u0) ? (ts_u1 - ts_u0) : 0ULL;
        prof_totals_.uma_cpu_sync_site_ms[si] += static_cast<double>(dur_us) * 1e-3;
        if (tracing_enabled()) {
            record_trace_slice_locked("uma_cpu_sync", "vulkend.sync", kTraceTidSync,
                                      ts_u0, dur_us, active_slot_, 0u, false);
            std::lock_guard<std::mutex> tlk(trace_mu_);
            if (!trace_events_.empty() && trace_events_.back().ts_us == ts_u0) {
                trace_events_.back().site = uma_sync_site_name(site);
            }
        }
    }
    return true;
}

bool VulkanRuntime::ensure_uma_writes_visible_to_cpu_locked(vulkend_stats_t *stats,
                                                            UmaSyncSite site) {
    if (!has_pending_uma_writes_locked()) return true;
    const uint64_t ts_u0 = (tracing_enabled() || env_.profile_level > 0) ? trace_now_us() : 0ULL;
    const size_t si = static_cast<size_t>(site) < static_cast<size_t>(UmaSyncSite::kCount)
                          ? static_cast<size_t>(site)
                          : static_cast<size_t>(UmaSyncSite::kOther);
    prof_totals_.uma_cpu_sync_waits++;
    prof_totals_.uma_cpu_sync_site_waits[si]++;
    if (batch_.has_uma_bda_writes || !batch_.ssbos.empty()) {
        prof_totals_.flush_sync_wait_site[si]++;
        if (!flush_batch_locked(stats, /*flush_surfaces=*/false, /*wait_gpu=*/true, nullptr, FlushReason::kSyncWait)) {
            return false;
        }
    }
    if (max_inflight_ > 1u) {
        for (uint32_t s = 0; s < max_inflight_; ++s) {
            if (frame_slots_[s].in_flight && frame_slots_[s].has_uma_bda_writes) {
                (void)reclaim_slot_locked(frame_slots_[s], stats);
            }
        }
    }
    if (tracing_enabled() || env_.profile_level > 0) {
        const uint64_t ts_u1 = trace_now_us();
        const uint64_t dur_us = (ts_u1 >= ts_u0) ? (ts_u1 - ts_u0) : 0ULL;
        prof_totals_.uma_cpu_sync_site_ms[si] += static_cast<double>(dur_us) * 1e-3;
        if (tracing_enabled()) {
            record_trace_slice_locked("uma_cpu_sync", "vulkend.sync", kTraceTidSync,
                                      ts_u0, dur_us, active_slot_, 0u, false);
            std::lock_guard<std::mutex> tlk(trace_mu_);
            if (!trace_events_.empty() && trace_events_.back().ts_us == ts_u0) {
                trace_events_.back().site = uma_sync_site_name(site);
            }
        }
    }
    return true;
}

bool VulkanRuntime::populate_gpu_pt_fault_fb_locked(uint32_t as_nr, uint32_t *fb_words,
                                                    uint64_t cs_or_fs_srdt_va,
                                                    uint64_t vs_srdt_va,
                                                    uint64_t vary_srdt_va) const {
    if (!fb_words || !env_.persistent_gpu_pt || !has_bda_ || !gpu_pt_scratch_.valid()) {
        return false;
    }
    if (as_nr >= kMaxGpuPtAs || !gpu_pts_[as_nr] || !gpu_pts_[as_nr]->initialized()) {
        return false;
    }
    const auto &pt = *gpu_pts_[as_nr];
    const uint64_t l1_bda = pt.l1_bda();
    const uint32_t l1_slots = pt.l1_slots();
    const uint64_t scratch_bda = gpu_pt_scratch_.bda();
    if (l1_bda == 0ULL || l1_slots == 0u || (l1_slots & (l1_slots - 1u)) != 0u || scratch_bda == 0ULL) {
        return false;
    }
    fb_words[6] = 2u;
    fb_words[7] = l1_slots - 1u;
    fb_words[8] = static_cast<uint32_t>(l1_bda & 0xFFFFFFFFULL);
    fb_words[9] = static_cast<uint32_t>(l1_bda >> 32);
    fb_words[10] = static_cast<uint32_t>(scratch_bda & 0xFFFFFFFFULL);
    fb_words[11] = static_cast<uint32_t>(scratch_bda >> 32);
    fb_words[12] = static_cast<uint32_t>(cs_or_fs_srdt_va & 0xFFFFFFFFULL);
    fb_words[13] = static_cast<uint32_t>(cs_or_fs_srdt_va >> 32);
    fb_words[14] = static_cast<uint32_t>(vs_srdt_va & 0xFFFFFFFFULL);
    fb_words[15] = static_cast<uint32_t>(vs_srdt_va >> 32);
    fb_words[16] = static_cast<uint32_t>(vary_srdt_va & 0xFFFFFFFFULL);
    fb_words[17] = static_cast<uint32_t>(vary_srdt_va >> 32);
    return true;
}

bool VulkanRuntime::has_dirty_resident_surface_overlapping_locked(
    uint32_t as_nr, uint64_t va, size_t size_bytes) const {
    if (size_bytes == 0) {
        return has_dirty_resident_surfaces_locked();
    }
    const uint64_t end = (va <= UINT64_MAX - static_cast<uint64_t>(size_bytes))
                             ? (va + static_cast<uint64_t>(size_bytes))
                             : UINT64_MAX;
    for (const auto &kv : resident_surfaces_) {
        const ResidentSurfaceEntry &e = kv.second;
        if (!e.dirty_on_gpu) continue;
        if (as_nr != UINT32_MAX && e.key.as_nr != as_nr) continue;
        const uint64_t s0 = e.key.guest_va;
        const size_t sb = calc_resident_surface_bytes(e);
        const uint64_t s1 = (s0 <= UINT64_MAX - static_cast<uint64_t>(sb))
                                ? (s0 + static_cast<uint64_t>(sb))
                                : UINT64_MAX;
        if (va < s1 && end > s0) {
            return true;
        }
    }
    return false;
}

bool VulkanRuntime::ensure_mt_sec_workers_locked(uint32_t count) {
    if (count == 0u) return false;
    if (mt_sec_workers_.size() >= count) return true;
    while (mt_sec_workers_.size() < count) {
        SecondaryCmdWorker w{};
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
                    VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pci.queueFamilyIndex = queue_family_;
        if (vk_.create_cmd_pool(device_, &pci, nullptr, &w.pool) != VK_SUCCESS) {
            return false;
        }
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = w.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        cai.commandBufferCount = 1u;
        if (vk_.alloc_cmd_bufs(device_, &cai, &w.cmd) != VK_SUCCESS) {
            vk_.destroy_cmd_pool(device_, w.pool, nullptr);
            return false;
        }
        mt_sec_workers_.push_back(w);
    }
    return true;
}

void VulkanRuntime::destroy_mt_sec_workers_locked() {
    if (vk_.destroy_cmd_pool && device_ != VK_NULL_HANDLE) {
        for (auto &w : mt_sec_workers_) {
            if (w.pool != VK_NULL_HANDLE) {
                vk_.destroy_cmd_pool(device_, w.pool, nullptr);
            }
        }
    }
    mt_sec_workers_.clear();
}

bool VulkanRuntime::flush_batch_locked(vulkend_stats_t *stats, bool flush_surfaces, bool wait_gpu,
                                       const std::vector<ResidentSurfaceKey> *only_surface_keys,
                                       FlushReason reason,
                                       bool allow_unlock_exec,
                                       uint64_t *out_done_val,
                                       bool skip_msaa_layered,
                                       bool allow_async_zero_rb,
                                       bool *out_submitted_async) {
    if (out_submitted_async) *out_submitted_async = false;
    vulkend::runtime::ScopedFlatDescResolver flat_scope(
        panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED ? &flat_desc_resolver_ : nullptr);
    auto note_flush_reason = [&]() {
        switch (reason) {
            case FlushReason::kSyncWait:  prof_totals_.flush_sync_wait++; break;
            case FlushReason::kCompute:   prof_totals_.flush_compute++; break;
            case FlushReason::kPresent:   prof_totals_.flush_present++; break;
            case FlushReason::kArenaFull: prof_totals_.flush_arena_full++; break;
            case FlushReason::kExternal:
            default:                      prof_totals_.flush_external++; break;
        }
    };
    if (mem_) vulkend_mem_invalidate_bo_gen_tlb(mem_);
    if (batch_.cmd == VK_NULL_HANDLE) {
        /* If an earlier VULKEND_FLUSH_SUBMIT_ASYNC submitted the batch with flush_surfaces=false,
         * resident surfaces may still be dirty_on_gpu. Open a lightweight readback batch when
         * flush_surfaces=true so guest RAM receives the latest rendered frame. */
        if (!flush_surfaces || !has_dirty_resident_surfaces_locked(skip_msaa_layered && !only_surface_keys)) {
            if (allow_async_zero_rb && out_submitted_async) {
                *out_submitted_async = true;
            }
            return true;
        }
        if (only_surface_keys && only_surface_keys->empty()) {
            return true;
        }
        if (!ensure_batch_open_locked()) {
            return false;
        }
    }

    VkCommandBuffer cmd = batch_.cmd;
    close_active_render_pass_locked(cmd);
    batch_.cmd = VK_NULL_HANDLE;
    const uint32_t batch_kicks = batch_.kick_count;
    const uint32_t batch_gfx = batch_.gfx_pass_count;
    const bool batch_uma_writes = batch_.has_uma_bda_writes;
    const bool batch_uma_unbounded = batch_.uma_write_unbounded;
    auto batch_uma_ranges = std::move(batch_.uma_written_ranges);
    batch_.kick_count = 0;
    batch_.gfx_pass_count = 0;
    batch_.has_uma_bda_writes = false;
    batch_.uma_write_unbounded = false;
    batch_.has_pending_compute_writes = false;
    batch_.uma_written_ranges.clear();
    update_flush_snapshot_locked();
    batch_.cached_gfx_bdas.clear();
    batch_.cached_radix_gen = 0u;
    batch_.last_vs_fau_valid = false;
    batch_.last_fs_fau_valid = false;
    batch_.last_fault_fb_valid = false;
    if (batch_uma_unbounded) {
        ++uma_write_epoch_;
        for (auto &kv : resident_surfaces_) {
            kv.second.g2g_synced_clean = false;
        }
    } else if (batch_uma_writes || !batch_.ssbos.empty()) {
        if (!batch_.ssbos.empty()) {
            for (const auto &sb : batch_.ssbos) {
                const uint64_t sb_end = (sb.guest_va <= UINT64_MAX - static_cast<uint64_t>(sb.size_bytes))
                                            ? (sb.guest_va + static_cast<uint64_t>(sb.size_bytes))
                                            : UINT64_MAX;
                batch_uma_ranges.push_back({sb.as_nr, sb.guest_va, sb_end});
            }
        }
        invalidate_uma_overlapping_caches_locked(batch_uma_ranges);
    }

    auto pending_ssbos = std::move(batch_.ssbos);
    auto pending_bda_snaps = std::move(batch_.bda_snaps);
    auto pending_faults = std::move(batch_.fault_checks);
    auto pending_bda_as = std::move(batch_.bda_as_nrs);
    auto deferred_imgs = std::move(batch_.deferred_images);
    auto deferred_samps = std::move(batch_.deferred_samplers);
    auto deferred_fbs = std::move(batch_.deferred_framebuffers);
    auto deferred_msaa_sets = std::move(batch_.deferred_msaa_desc_sets);
    batch_.ssbos.clear();
    batch_.bda_snaps.clear();
    batch_.fault_checks.clear();
    batch_.bda_as_nrs.clear();
    batch_.deferred_images.clear();
    batch_.deferred_samplers.clear();
    batch_.deferred_framebuffers.clear();
    batch_.deferred_msaa_desc_sets.clear();
    batch_.scanned_indirect_roots.clear();
    batch_.scanned_fau_bda_bases.clear();

    auto release_deferred_objs = [&]() {
        for (VkFramebuffer fb : deferred_fbs) {
            if (fb != VK_NULL_HANDLE && vk_.destroy_framebuffer) {
                vk_.destroy_framebuffer(device_, fb, nullptr);
            }
        }
        deferred_fbs.clear();
        for (VkSampler s : deferred_samps) {
            if (s != VK_NULL_HANDLE && vk_.destroy_sampler) {
                vk_.destroy_sampler(device_, s, nullptr);
            }
        }
        deferred_samps.clear();
        if (!deferred_msaa_sets.empty() && msaa_ext_desc_pool_ != VK_NULL_HANDLE && vk_.free_desc_sets) {
            vk_.free_desc_sets(device_, msaa_ext_desc_pool_,
                               static_cast<uint32_t>(deferred_msaa_sets.size()),
                               deferred_msaa_sets.data());
        }
        deferred_msaa_sets.clear();
        for (auto &pe : deferred_imgs) {
            if (image_pool_.size() < 64u && pe.image != VK_NULL_HANDLE &&
                pe.view != VK_NULL_HANDLE && pe.mem != VK_NULL_HANDLE) {
                image_pool_.push_back(pe);
            } else {
                if (pe.view != VK_NULL_HANDLE && vk_.destroy_image_view) vk_.destroy_image_view(device_, pe.view, nullptr);
                if (pe.image != VK_NULL_HANDLE && vk_.destroy_image) vk_.destroy_image(device_, pe.image, nullptr);
                if (pe.mem != VK_NULL_HANDLE && vk_.free_mem) vk_.free_mem(device_, pe.mem, nullptr);
            }
        }
        deferred_imgs.clear();
        for (auto &kv : host_buf_cache_) {
            kv.second.in_use_by_batch = false;
        }
        release_bda_snaps_locked(pending_bda_snaps);
    };

    std::vector<PendingSurfaceWriteback> pending_surface_wbs;
    bool more_dirty_surfaces = false;
    if (flush_surfaces && !flush_dirty_resident_surfaces_locked(cmd, &pending_surface_wbs, stats, only_surface_keys, &more_dirty_surfaces, &deferred_msaa_sets, skip_msaa_layered)) {
        release_deferred_objs();
        return false;
    }
    if (more_dirty_surfaces && pending_surface_wbs.empty() &&
        batch_kicks == 0u && batch_gfx == 0u && !arena_.batch_has_allocs && arena_.pending.empty()) {
        std::fprintf(stderr, "[vulkend] SURFACE_FLUSH_ARENA_FAIL head=%llu cap=%llu\n",
                     (unsigned long long)arena_.head, (unsigned long long)arena_.capacity);
        release_deferred_objs();
        return false;
    }

    /* Flush GPU caches (e.g. AMD GL2) to host-visible memory before CPU reads. */
    if (flush_surfaces || !pending_ssbos.empty() || !pending_surface_wbs.empty() ||
        batch_uma_writes || !imported_slabs_.empty()) {
        emit_host_read_barrier_locked(cmd);
    }

    /* P9.1g-2: If host_present_submit() is already armed and waiting for this final
     * direct-rendered CS batch, fold the PRESENT_SRC_KHR transition and present_sem
     * signal directly into this vkQueueSubmit to eliminate the redundant 2nd batch. */
    HostSwapchain *piggyback_sc = nullptr;
    uint32_t piggyback_gidx = UINT32_MAX;
    if (reason != FlushReason::kPresent) {
        (void)try_piggyback_host_present_locked(cmd, &piggyback_sc, &piggyback_gidx);
    }

    const uint64_t reserved_tl = pending_open_tl_.exchange(0u, std::memory_order_acq_rel);
    batch_had_lazy_sync_ = false;
    const uint64_t pre_sig_val = (reserved_tl != 0u) ? reserved_tl : (has_timeline_sem_ ? (timeline_next_++) : 0u);
    if (pre_sig_val != 0u) {
        emit_timeline_marker_locked(cmd, pre_sig_val);
    }
    if (frame_slots_[active_slot_].ts_query_active &&
        frame_slots_[active_slot_].ts_query_pool != VK_NULL_HANDLE && vk_.cmd_write_timestamp) {
        vk_.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                frame_slots_[active_slot_].ts_query_pool, 1u);
    }
    if (vk_.end_cmd_buf(cmd) != VK_SUCCESS) {
        if (piggyback_sc) {
            pending_present_signal_sem_ = VK_NULL_HANDLE;
            rollback_piggyback_host_present_locked(piggyback_sc, piggyback_gidx);
        }
        release_deferred_objs();
        return false;
    }

    const bool promote_zero_rb_async =
        (allow_async_zero_rb && !more_dirty_surfaces && max_inflight_ > 1u &&
         has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE &&
         pending_ssbos.empty() && pending_surface_wbs.empty() &&
         !batch_uma_writes);
    const bool can_async_submit =
        promote_zero_rb_async ||
        (!wait_gpu && !more_dirty_surfaces && max_inflight_ > 1u &&
         has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE &&
         pending_ssbos.empty() && pending_surface_wbs.empty() &&
         (!batch_uma_writes || env_.async_uma_writes));
    const bool record_time = (env_.profile_level > 0 || !env_.trace_json_path.empty());
    const auto t_sub0 = record_time ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
    uint64_t done_val = 0;
    bool sub_ok = false;
    const bool want_sub_us = tracing_enabled() || (env_.profile_level >= 1 && has_calibrated_timestamps_ && has_cal_clock_monotonic_);
    const uint64_t sub_start_us = want_sub_us ? trace_now_us() : 0ULL;
    if (can_async_submit) {
        if (allow_unlock_exec && env_.exec_lock_split) {
            /* v151 P4.11: Commit slot/arena state under exec_mu_, release exec_mu_ around
             * vkQueueSubmit(), and serialize host VkQueue access via queue_mu_ in strict FIFO
             * qseq order so concurrent threads overlap desc_parse/cmd_record for batch N+1. */
            const uint64_t sig_val = (pre_sig_val != 0u) ? pre_sig_val : (timeline_next_++);
            const uint64_t qseq = queue_submit_seq_next_++;
            const uint64_t xfer_wait_val = pending_xfer_wait_tl_;
            pending_xfer_wait_tl_ = 0u;
            const VkSemaphore pres_wait_sem = pending_present_wait_sem_;
            const VkSemaphore pres_sig_sem = pending_present_signal_sem_;
            pending_present_wait_sem_ = VK_NULL_HANDLE;
            pending_present_signal_sem_ = VK_NULL_HANDLE;
            const uint32_t sub_slot_idx = active_slot_;
            arena_commit_batch(sig_val);
            FrameSlot &slot = frame_slots_[sub_slot_idx];
            slot.timeline_value = sig_val;
            slot.submit_start_us = sub_start_us;
            slot.submit_end_us = sub_start_us;
            slot.gfx_passes = batch_gfx;
            slot.in_flight = true;
            slot.has_uma_bda_writes = batch_uma_writes;
            slot.uma_write_unbounded = batch_uma_unbounded;
            slot.uma_written_ranges = std::move(batch_uma_ranges);
            update_flush_snapshot_locked();
            slot.fault_checks = std::move(pending_faults);
            slot.deferred_images = std::move(deferred_imgs);
            slot.deferred_samplers = std::move(deferred_samps);
            slot.deferred_framebuffers = std::move(deferred_fbs);
            slot.deferred_msaa_desc_sets = std::move(deferred_msaa_sets);
            slot.bda_snaps = std::move(pending_bda_snaps);
            slot.bda_as_nrs = std::move(pending_bda_as);
            active_slot_ = (active_slot_ + 1u) % max_inflight_;
            ++batch_seq_;

            const VkPipelineStageFlags xfer_wait_stage =
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSemaphore wait_sems[2]{};
            VkPipelineStageFlags wait_stages[2]{};
            uint64_t wait_vals[2]{};
            uint32_t wait_cnt = 0u;
            if (xfer_wait_val != 0u) {
                wait_sems[wait_cnt] = timeline_sem_;
                wait_stages[wait_cnt] = xfer_wait_stage;
                wait_vals[wait_cnt] = xfer_wait_val;
                wait_cnt++;
            }
            if (pres_wait_sem != VK_NULL_HANDLE) {
                wait_sems[wait_cnt] = pres_wait_sem;
                wait_stages[wait_cnt] =
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
                wait_vals[wait_cnt] = 0u;
                wait_cnt++;
            }
            VkSemaphore sig_sems[2]{};
            uint64_t sig_vals[2]{};
            uint32_t sig_cnt = 0u;
            sig_sems[sig_cnt] = timeline_sem_;
            sig_vals[sig_cnt] = sig_val;
            sig_cnt++;
            if (pres_sig_sem != VK_NULL_HANDLE) {
                sig_sems[sig_cnt] = pres_sig_sem;
                sig_vals[sig_cnt] = 0u;
                sig_cnt++;
            }
            VkTimelineSemaphoreSubmitInfo tsi{};
            tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            tsi.waitSemaphoreValueCount = wait_cnt;
            tsi.pWaitSemaphoreValues = wait_cnt ? wait_vals : nullptr;
            tsi.signalSemaphoreValueCount = sig_cnt;
            tsi.pSignalSemaphoreValues = sig_vals;
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.pNext = &tsi;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            si.waitSemaphoreCount = wait_cnt;
            si.pWaitSemaphores = wait_cnt ? wait_sems : nullptr;
            si.pWaitDstStageMask = wait_cnt ? wait_stages : nullptr;
            si.signalSemaphoreCount = sig_cnt;
            si.pSignalSemaphores = sig_sems;

            const bool prof_fine = (env_.profile_level >= 2 || !env_.trace_json_path.empty());
            VkResult vr = VK_ERROR_UNKNOWN;
            double qsub_ms = 0.0;
            {
                struct ExecUnlockGuard {
                    std::mutex &m;
                    explicit ExecUnlockGuard(std::mutex &mu) : m(mu) { m.unlock(); }
                    ~ExecUnlockGuard() { m.lock(); }
                } unlock_exec(exec_mu_);

                std::unique_lock<std::mutex> qlk(queue_mu_);
                queue_cv_.wait(qlk, [&]() { return queue_submit_seq_done_ + 1u == qseq; });
                const auto t_q0 = prof_fine ? std::chrono::steady_clock::now()
                                            : std::chrono::steady_clock::time_point{};
                vr = vk_.queue_submit(queue_, 1, &si, VK_NULL_HANDLE);
                if (prof_fine) {
                    const auto t_q1 = std::chrono::steady_clock::now();
                    qsub_ms = std::chrono::duration<double, std::milli>(t_q1 - t_q0).count();
                }
                if (vr == VK_SUCCESS) {
                    last_submitted_tl_.store(sig_val, std::memory_order_release);
                }
                queue_submit_seq_done_ = qseq;
                qlk.unlock();
                queue_cv_.notify_all();
            }

            /* exec_mu_ is re-acquired here. */
            (void)check_vk_device_lost("flush_batch_split:vkQueueSubmit", vr);
            if (prof_fine) prof_totals_.vk_submit_ms += qsub_ms;
            if (out_done_val) *out_done_val = sig_val;
            const auto t_sub1 = record_time ? std::chrono::steady_clock::now()
                                            : std::chrono::steady_clock::time_point{};
            const uint64_t sub_end_us = tracing_enabled() ? trace_now_us() : 0ULL;
            if (vr == VK_SUCCESS) {
                if (stats) stats->cmd_batches_submitted++;
                if (frame_slots_[sub_slot_idx].timeline_value == sig_val) {
                    frame_slots_[sub_slot_idx].submit_end_us = sub_end_us;
                }
                if (promote_zero_rb_async) {
                    prof_totals_.async_zero_rb_submits++;
                    if (out_submitted_async) *out_submitted_async = true;
                }
                prof_totals_.batches++;
                prof_totals_.async_submits++;
                prof_totals_.exec_lock_splits++;
                prof_totals_.compute_passes += (batch_kicks >= batch_gfx) ? (batch_kicks - batch_gfx) : 0u;
                note_flush_reason();
                if (tracing_enabled()) {
                    const uint64_t ts = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(t_sub0.time_since_epoch()).count());
                    const uint64_t dur = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(t_sub1 - t_sub0).count());
                    const uint64_t rel_ts = ts >= trace_t0_us_ ? ts - trace_t0_us_ : 0ULL;
                    record_trace_slice_locked("batch_async_submit", "vulkend.submit",
                                              kTraceTidGpuSlotBase + sub_slot_idx,
                                              rel_ts, dur, sub_slot_idx, batch_kicks, true,
                                              "gfx_passes", batch_gfx,
                                              "uma_writes", batch_uma_writes ? 1ULL : 0ULL);
                    record_trace_counter_locked("inflight_slots", rel_ts + dur, "count",
                                                count_inflight_slots_locked());
                    record_trace_counter_locked("dirty_surfaces", rel_ts + dur, "count",
                                                count_dirty_surfaces_locked());
                }
                if (!env_.trace_json_path.empty() && env_.trace_flush_every_n > 0u &&
                    ++trace_batches_since_flush_ >= env_.trace_flush_every_n) {
                    trace_batches_since_flush_ = 0;
                    write_trace_json_if_enabled();
                }
                return true;
            }
            if (frame_slots_[sub_slot_idx].timeline_value == sig_val) {
                frame_slots_[sub_slot_idx].in_flight = false;
                frame_slots_[sub_slot_idx].has_uma_bda_writes = false;
                frame_slots_[sub_slot_idx].uma_write_unbounded = false;
                frame_slots_[sub_slot_idx].uma_written_ranges.clear();
                update_flush_snapshot_locked();
            }
            return false;
        }
        sub_ok = submit_async_timeline(cmd, &done_val, stats, pre_sig_val);
        if (out_done_val) *out_done_val = done_val;
        const auto t_sub1 = record_time ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
        const uint64_t sub_end_us = tracing_enabled() ? trace_now_us() : 0ULL;
        if (sub_ok) {
            arena_commit_batch(done_val);
            FrameSlot &slot = frame_slots_[active_slot_];
            slot.timeline_value = done_val;
            slot.submit_start_us = sub_start_us;
            slot.submit_end_us = sub_end_us;
            slot.gfx_passes = batch_gfx;
            slot.in_flight = true;
            slot.has_uma_bda_writes = batch_uma_writes;
            slot.uma_write_unbounded = batch_uma_unbounded;
            slot.uma_written_ranges = std::move(batch_uma_ranges);
            update_flush_snapshot_locked();
            slot.fault_checks = std::move(pending_faults);
            slot.deferred_images = std::move(deferred_imgs);
            slot.deferred_samplers = std::move(deferred_samps);
            slot.deferred_framebuffers = std::move(deferred_fbs);
            slot.deferred_msaa_desc_sets = std::move(deferred_msaa_sets);
            slot.bda_snaps = std::move(pending_bda_snaps);
            slot.bda_as_nrs = std::move(pending_bda_as);
            if (promote_zero_rb_async) {
                prof_totals_.async_zero_rb_submits++;
                if (out_submitted_async) *out_submitted_async = true;
            }
            prof_totals_.batches++;
            prof_totals_.async_submits++;
            prof_totals_.compute_passes += (batch_kicks >= batch_gfx) ? (batch_kicks - batch_gfx) : 0u;
            note_flush_reason();
            if (tracing_enabled()) {
                const uint64_t ts = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(t_sub0.time_since_epoch()).count());
                const uint64_t dur = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(t_sub1 - t_sub0).count());
                const uint64_t rel_ts = ts >= trace_t0_us_ ? ts - trace_t0_us_ : 0ULL;
                record_trace_slice_locked("batch_async_submit", "vulkend.submit",
                                          kTraceTidGpuSlotBase + active_slot_,
                                          rel_ts, dur, active_slot_, batch_kicks, true,
                                          "gfx_passes", batch_gfx,
                                          "uma_writes", batch_uma_writes ? 1ULL : 0ULL);
                record_trace_counter_locked("inflight_slots", rel_ts + dur, "count",
                                            count_inflight_slots_locked());
                record_trace_counter_locked("dirty_surfaces", rel_ts + dur, "count",
                                            count_dirty_surfaces_locked());
            }
            if (!env_.trace_json_path.empty() && env_.trace_flush_every_n > 0u &&
                ++trace_batches_since_flush_ >= env_.trace_flush_every_n) {
                trace_batches_since_flush_ = 0;
                write_trace_json_if_enabled();
            }
            active_slot_ = (active_slot_ + 1u) % max_inflight_;
            ++batch_seq_;
            return true;
        }
        release_deferred_objs();
        return false;
    }

    frame_slots_[active_slot_].submit_start_us = sub_start_us;
    frame_slots_[active_slot_].gfx_passes = batch_gfx;
    uint64_t submit_cpu_us = 0ULL;
    uint64_t wait_cpu_us = 0ULL;
    sub_ok = submit_and_wait_timeline(cmd, &done_val, stats, pre_sig_val, &submit_cpu_us, &wait_cpu_us);
    const auto t_sub1 = record_time ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
    frame_slots_[active_slot_].submit_end_us = sub_start_us + submit_cpu_us;
    if (tracing_enabled() && sub_ok) {
        const uint64_t ts = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t_sub0.time_since_epoch()).count());
        const uint64_t dur = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t_sub1 - t_sub0).count());
        const uint64_t rel_ts = ts >= trace_t0_us_ ? ts - trace_t0_us_ : 0ULL;
        const uint64_t batch_computes = (batch_kicks >= batch_gfx) ? (batch_kicks - batch_gfx) : 0ULL;
        record_trace_slice_locked("batch_sync_submit", "vulkend.submit",
                                  kTraceTidCpu,
                                  rel_ts, dur, active_slot_, batch_kicks, true,
                                  "gfx_passes", batch_gfx,
                                  "computes", batch_computes,
                                  "rb_count", static_cast<uint64_t>(pending_surface_wbs.size()),
                                  "uma_writes", batch_uma_writes ? 1ULL : 0ULL,
                                  "async_eligible", can_async_submit ? 1ULL : 0ULL,
                                  "reason", static_cast<uint64_t>(reason));
        if (submit_cpu_us > 0ULL) {
            record_trace_slice_locked("batch_submit_cpu", "vulkend.submit",
                                      kTraceTidCpu,
                                      rel_ts, submit_cpu_us, active_slot_, batch_kicks, false);
        }
        if (wait_cpu_us > 0ULL) {
            const uint64_t wait_ts = rel_ts + std::min(submit_cpu_us, dur);
            record_trace_slice_locked("batch_wait_cpu", "vulkend.submit",
                                      kTraceTidCpu,
                                      wait_ts, wait_cpu_us, active_slot_, batch_kicks, false);
        }
        if (env_.trace_subspans && (prof_totals_.batches % 10u) == 0u) {
            record_frame_rusage_counters();
        }
        if (env_.trace_flush_every_n > 0u &&
            ++trace_batches_since_flush_ >= env_.trace_flush_every_n) {
            trace_batches_since_flush_ = 0;
            write_trace_json_if_enabled();
        }
    }
    if (sub_ok) {
        sample_slot_gpu_timestamp_locked(frame_slots_[active_slot_], active_slot_);
    }
    if (!sub_ok) {
        arena_commit_batch(done_val);
        arena_reclaim_completed(stats);
        for (uint32_t as_nr : pending_bda_as) {
            if (imported_slabs_.empty()) {
                vulkend_mem_bda_clear_as(mem_, as_nr);
            } else if (arena_.slab_bda != 0) {
                vulkend_mem_bda_clear_range(mem_, as_nr, arena_.slab_bda, arena_.slab_bda + arena_.capacity);
            }
        }
        release_deferred_objs();
        return false;
    }

    bool ok = true;
    for (const auto &fc : pending_faults) {
        const auto *ff = static_cast<const FaultFeedbackHeader *>(fc.fault_alloc.cpu_ptr);
        if (ff->fault_count > 0) {
            prof_totals_.bda_faults += ff->fault_count;
            uint64_t fva = static_cast<uint64_t>(ff->fault_va_lo) |
                           (static_cast<uint64_t>(ff->fault_va_hi) << 32);
            vulkend_fault_kind_t fkind = (ff->fault_type == VULKEND_FAULT_MMU_PERMISSION)
                                             ? VULKEND_FAULT_MMU_PERMISSION
                                             : VULKEND_FAULT_MMU_TRANSLATION;
            char fmsg[128];
            std::snprintf(fmsg, sizeof(fmsg),
                          "Shader indirect BDA fault via Fault Feedback SSBO (pc=0x%x count=%u)",
                          ff->fault_pc, ff->fault_count);
            vulkend_fault_access_t faccess = (ff->fault_access == VULKEND_FAULT_ACCESS_READ)
                                                 ? VULKEND_FAULT_ACCESS_READ
                                                 : VULKEND_FAULT_ACCESS_WRITE;
            const uint64_t fkey =
                ((fva >> 12) & 0xFFFFFFFFFULL) ^
                (static_cast<uint64_t>(ff->fault_pc & 0xFFFFFu) << 36) ^
                (static_cast<uint64_t>(ff->fault_type & 0xFu) << 56) ^
                (static_cast<uint64_t>(faccess & 0xFu) << 60);
            const bool log_distinct_fault =
                logged_bda_fault_keys_.size() < 64u &&
                logged_bda_fault_keys_.insert(fkey).second;
            if (env_.vulkend_debug || env_.strict_emu || log_distinct_fault) {
                vulkend_page_info_t fpi{};
                const bool f_mapped = vulkend_mem_probe_page(mem_, fc.as_nr, fva & ~0xFFFULL, &fpi);
                uint64_t f_host_bda = 0ULL;
                const vulkend_mem_access_t probe_acc =
                    (faccess == VULKEND_FAULT_ACCESS_WRITE) ? VULKEND_ACCESS_WRITE : VULKEND_ACCESS_READ;
                const bool f_bda_probed = f_mapped &&
                    vulkend_mem_bda_probe(mem_, fc.as_nr, fva & ~0xFFFULL, probe_acc, &f_host_bda);
                const uint64_t f_radix_gen = vulkend_mem_bda_get_gen(mem_);
                std::fprintf(stderr,
                             "[EMU_FAIL_LOUD] [BDA_FAULT] stage=batch as=%u count=%u first_va=0x%llx pc=0x%x access=%d type=%u guest_mapped=%d perms=0x%x bda_probed=%d radix_gen=%llu cached_radix_gen=%llu persist_radix_gen=%llu shader_hash=0x%llx\n",
                             fc.as_nr, ff->fault_count, static_cast<unsigned long long>(fva),
                             ff->fault_pc, static_cast<int>(faccess), ff->fault_type,
                             f_mapped ? 1 : 0, f_mapped ? fpi.perm_flags : 0u,
                             f_bda_probed ? 1 : 0,
                             static_cast<unsigned long long>(f_radix_gen),
                             static_cast<unsigned long long>(batch_.cached_radix_gen),
                             static_cast<unsigned long long>(persist_radix_.bda_gen),
                             static_cast<unsigned long long>(fc.shader_hash));
            }
            if (!fc.fail_only_if_strict || env_.strict_emu) {
                vulkend::gpu::raise_fault(mem_, fc.fault_cb, fc.fault_user, fkind,
                                          faccess, fc.as_nr, 3, fva, 0, 0, fmsg);
                ok = false;
                break;
            }
        }
    }

    size_t rb_bytes = 0;
    const size_t raw_ssbo_count = pending_ssbos.size();
    size_t unique_ssbo_count = 0;
    if (ok) {
        /* Sort & merge/deduplicate overlapping or duplicate RW SSBO writeback slices. */
        std::vector<BatchedSsbo> dedup;
        dedup.reserve(pending_ssbos.size());
        if (pending_ssbos.size() > 1u) {
            std::sort(pending_ssbos.begin(), pending_ssbos.end(),
                      [](const BatchedSsbo &a, const BatchedSsbo &b) {
                          if (a.as_nr != b.as_nr) return a.as_nr < b.as_nr;
                          if (a.guest_va != b.guest_va) return a.guest_va < b.guest_va;
                          return a.size_bytes > b.size_bytes;
                      });
            for (const auto &b : pending_ssbos) {
                if (b.size_bytes == 0 || !b.alloc.cpu_ptr) continue;
                if (!dedup.empty()) {
                    auto &prev = dedup.back();
                    const uint64_t prev_end = prev.guest_va + prev.size_bytes;
                    const uint64_t cur_end = b.guest_va + b.size_bytes;
                    if (prev.as_nr == b.as_nr && b.guest_va <= prev_end) {
                        const uint8_t *prev_base = static_cast<const uint8_t *>(prev.alloc.cpu_ptr);
                        const uint8_t *cur_base = static_cast<const uint8_t *>(b.alloc.cpu_ptr);
                        if (cur_end <= prev_end) {
                            /* Completely contained in previous slice. */
                            continue;
                        }
                        const bool same_snap =
                            (prev.snap_ptr == nullptr && b.snap_ptr == nullptr) ||
                            (prev.snap_ptr != nullptr && b.snap_ptr != nullptr &&
                             b.snap_ptr == prev.snap_ptr + (b.guest_va - prev.guest_va));
                        if (cur_base == prev_base + (b.guest_va - prev.guest_va) && same_snap) {
                            /* Contiguous in both guest VA and host staging buffer -> extend! */
                            prev.size_bytes = static_cast<size_t>(cur_end - prev.guest_va);
                            continue;
                        }
                        /* Partial overlap with different host ptr -> trim front. */
                        const size_t skip = static_cast<size_t>(prev_end - b.guest_va);
                        BatchedSsbo tail = b;
                        tail.guest_va = prev_end;
                        tail.size_bytes = static_cast<size_t>(cur_end - prev_end);
                        tail.alloc.cpu_ptr = const_cast<uint8_t *>(cur_base + skip);
                        if (tail.snap_ptr) tail.snap_ptr += skip;
                        dedup.push_back(tail);
                        continue;
                    }
                }
                dedup.push_back(b);
            }
        } else {
            dedup = std::move(pending_ssbos);
        }
        unique_ssbo_count = dedup.size();
        for (const auto &b : dedup) {
            if (!b.snap_ptr) {
                rb_bytes += b.size_bytes;
                if (!vulkend_mem_write(mem_, b.as_nr, b.guest_va, b.alloc.cpu_ptr, b.size_bytes).ok) {
                    ok = false;
                    break;
                }
                continue;
            }
            /* Only write back spans modified by the GPU relative to the initial
             * snapshot so concurrent CPU writes to untouched words/pages are preserved. */
            const auto *cur = static_cast<const uint8_t *>(b.alloc.cpu_ptr);
            const auto *snap = b.snap_ptr;
            const size_t sz = b.size_bytes;
            size_t off = 0;
            while (off < sz && ok) {
                /* Skip unmodified 4 KiB pages via SIMD memcmp before fine-grained 8-byte scan. */
                while (off + 4096u <= sz && std::memcmp(cur + off, snap + off, 4096u) == 0) {
                    off += 4096u;
                }
                if (off >= sz) break;
                size_t run_start = sz;
                while (off + 8u <= sz) {
                    uint64_t a = 0, c = 0;
                    std::memcpy(&a, cur + off, 8u);
                    std::memcpy(&c, snap + off, 8u);
                    if (a != c) {
                        run_start = off;
                        break;
                    }
                    off += 8u;
                }
                if (run_start == sz) {
                    while (off < sz) {
                        if (cur[off] != snap[off]) {
                            run_start = off;
                            break;
                        }
                        ++off;
                    }
                }
                if (run_start == sz) break;
                off = run_start;
                while (off + 8u <= sz) {
                    uint64_t a = 0, c = 0;
                    std::memcpy(&a, cur + off, 8u);
                    std::memcpy(&c, snap + off, 8u);
                    if (a == c) break;
                    off += 8u;
                }
                if (off + 8u > sz) {
                    while (off < sz && cur[off] != snap[off]) {
                        ++off;
                    }
                }
                const size_t run_len = off - run_start;
                rb_bytes += run_len;
                if (!vulkend_mem_write(mem_, b.as_nr, b.guest_va + run_start,
                                       cur + run_start, run_len).ok) {
                    ok = false;
                    break;
                }
            }
        }
        pending_ssbos = std::move(dedup);
    }
    if (ok) {
        for (const auto &swb : pending_surface_wbs) {
            const size_t tight_bytes = static_cast<size_t>(swb.key.width) * swb.key.height * swb.bpp;
            const auto *src = static_cast<const uint8_t *>(swb.readback.cpu_ptr);
            if (!swb.already_in_uma) {
                /* Unarm write-watch before internal CPU D2H writeback so our own memcpy
                 * never trips a false SIGSEGV fault or promotes the RT to DYNAMIC. */
                auto wit = resident_surfaces_.find(swb.key);
                if (wit != resident_surfaces_.end()) {
                    unarm_surface_write_watch_locked(&wit->second);
                }
            }
            if (swb.already_in_uma) {
                /* Phase 7C: GPU compute shader retiled directly into guest UMA slab (0 CPU bytes copied). */
            } else if (swb.already_tiled && swb.tiled_readback.cpu_ptr != nullptr && swb.tiled_bytes > 0u) {
                rb_bytes += swb.tiled_bytes;
                bool zc_ok = false;
                if (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
                    void *hp = nullptr;
                    size_t avail = 0u;
                    if (flat_desc_resolver_.resolve_host_span(
                            swb.key.as_nr, swb.key.guest_va, swb.tiled_bytes,
                            VULKEND_ACCESS_WRITE, &hp, &avail) && hp) {
                        std::memcpy(hp, swb.tiled_readback.cpu_ptr, swb.tiled_bytes);
                        flat_desc_resolver_.note_surf_zc_write();
                        zc_ok = true;
                    }
                }
                if (!zc_ok && !vulkend_mem_write(mem_, swb.key.as_nr, swb.key.guest_va,
                                       swb.tiled_readback.cpu_ptr, swb.tiled_bytes).ok) {
                    ok = false;
                    break;
                }
            } else if (swb.msaa_layered) {
                const uint32_t g_samples = swb.msaa_guest_samples ? swb.msaa_guest_samples : 1u;
                const uint32_t h_samples = swb.msaa_host_samples ? swb.msaa_host_samples : 1u;
                for (uint32_t gs = 0; gs < g_samples; ++gs) {
                    const uint32_t hs = gs % h_samples;
                    const uint64_t slice_va =
                        swb.key.guest_va + static_cast<uint64_t>(gs) * swb.msaa_surface_stride;
                    rb_bytes += tight_bytes;
                    if (!write_linear_to_guest_surface(
                            mem_, swb.key.as_nr, slice_va,
                            static_cast<vulkend_block_format_t>(swb.key.block_format),
                            &swb.afbc_desc, swb.key.width, swb.key.height,
                            swb.bpp, swb.row_stride,
                            src + static_cast<size_t>(hs) * tight_bytes,
                            swb.fault_cb, swb.fault_user)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            } else {
                rb_bytes += tight_bytes;
                if (!write_linear_to_guest_surface(mem_, swb.key.as_nr, swb.key.guest_va,
                                                   static_cast<vulkend_block_format_t>(swb.key.block_format),
                                                   &swb.afbc_desc, swb.key.width, swb.key.height,
                                                   swb.bpp, swb.row_stride, src,
                                                   swb.fault_cb, swb.fault_user)) {
                    ok = false;
                    break;
                }
            }
            auto it = resident_surfaces_.find(swb.key);
            if (it != resident_surfaces_.end()) {
                it->second.dirty_on_gpu = false;
                update_flush_snapshot_locked();
                /* Invalidate any other cached view overlapping this freshly written-back VA range
                 * so a NO_MMAP bo_gen hit cannot return stale pixels written before this flush. */
                const uint64_t wb_lo = swb.key.guest_va;
                const size_t wb_span = calc_resident_surface_bytes(it->second);
                const uint64_t wb_hi = (wb_lo <= UINT64_MAX - static_cast<uint64_t>(wb_span))
                                           ? (wb_lo + static_cast<uint64_t>(wb_span))
                                           : UINT64_MAX;
                for (auto &okv : resident_surfaces_) {
                    if (okv.first == swb.key || okv.second.key.as_nr != swb.key.as_nr) continue;
                    const uint64_t o_lo = okv.second.key.guest_va;
                    const size_t o_span = calc_resident_surface_bytes(okv.second);
                    const uint64_t o_hi = (o_lo <= UINT64_MAX - static_cast<uint64_t>(o_span))
                                              ? (o_lo + static_cast<uint64_t>(o_span))
                                              : UINT64_MAX;
                    if (wb_lo < o_hi && wb_hi > o_lo) {
                        okv.second.bo_gen = 0u;
                        okv.second.last_raw_guest_hash = 0u;
                        okv.second.last_guest_hash = 0u;
                        okv.second.last_verified_batch_seq = 0u;
                        okv.second.uma_write_epoch = 0u;
                    }
                }
                if (swb.msaa_layered) {
                    it->second.last_guest_hash = 0u;
                    it->second.last_raw_guest_hash = 0u;
                    it->second.bo_gen = 0u;
                } else {
                if (src) {
                    it->second.last_guest_hash = fnv1a_bytes_64(src, tight_bytes);
                }
                /* Keep raw strided guest hash in sync so RT->Texture and LOAD_OP_LOAD
                 * hit ResidentSurfaceCache even after a full D2H flush. Always clear first
                 * so a discontiguous or AFBC surface never retains a stale raw hash. */
                it->second.last_raw_guest_hash = 0;
                const auto sbf = static_cast<vulkend_block_format_t>(swb.key.block_format);
                if (sbf != VULKEND_BLOCK_AFBC && sbf != VULKEND_BLOCK_AFBC_TILED) {
                    const size_t raw_bytes =
                        (sbf == VULKEND_BLOCK_TILED_U_INTERLEAVED)
                            ? (static_cast<size_t>((swb.key.width + 15u) / 16u) *
                               ((swb.key.height + 15u) / 16u) * 256u * swb.bpp)
                            : (static_cast<size_t>(swb.row_stride ? swb.row_stride : (swb.key.width * swb.bpp)) *
                               swb.key.height);
                    void *hp = nullptr;
                    if (raw_bytes > 0u &&
                        vulkend_mem_lookup_host_range(mem_, swb.key.as_nr, swb.key.guest_va, raw_bytes, &hp) && hp) {
                        it->second.last_raw_guest_hash = fnv1a_bytes_64(hp, raw_bytes);
                    }
                    it->second.uma_write_epoch = uma_write_epoch_;
                    if (env_.bo_gen_tracking && raw_bytes > 0u) {
                        uint64_t bg = 0u;
                        bool nm = false;
                        if (vulkend_mem_lookup_bo_gen(mem_, swb.key.as_nr, swb.key.guest_va, raw_bytes, &bg, &nm)) {
                            it->second.bo_gen = bg;
                            it->second.bo_no_mmap = nm;
                            it->second.surfaces_ptab_hash = 0u;
                        }
                    }
                    if (raw_bytes >= 4096u) {
                        arm_surface_write_watch_locked(&it->second, raw_bytes);
                    }
                }
                }
            }
        }
    }
    prof_totals_.batches++;
    prof_totals_.compute_passes += (batch_kicks >= batch_gfx) ? (batch_kicks - batch_gfx) : 0u;
    note_flush_reason();
    if (env_.profile_level > 0 || tracing_enabled()) {
        const auto t_rb1 = std::chrono::steady_clock::now();
        const double sub_ms = std::chrono::duration<double, std::milli>(t_sub1 - t_sub0).count();
        const double rb_ms = std::chrono::duration<double, std::milli>(t_rb1 - t_sub1).count();
        if (env_.profile_level > 0) {
            prof_totals_.submit_wait_ms += sub_ms;
            prof_totals_.readback_ms += rb_ms;
        }
        prof_totals_.d2h_readback_ms += rb_ms;
        if (pending_surface_wbs.empty()) {
            prof_totals_.sync_submit_rb0_count++;
            prof_totals_.sync_submit_rb0_ms += sub_ms;
        } else {
            prof_totals_.d2h_gpu_copy_wait_ms += static_cast<double>(wait_cpu_us) / 1000.0;
            prof_totals_.d2h_cpu_encode_ms += rb_ms;
        }
        if (tracing_enabled() && (rb_bytes > 0u || !pending_surface_wbs.empty() || unique_ssbo_count > 0u)) {
            const uint64_t ts_rb0 = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_sub1.time_since_epoch()).count());
            const uint64_t dur_rb = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_rb1 - t_sub1).count());
            const uint64_t rel_rb0 = ts_rb0 >= trace_t0_us_ ? ts_rb0 - trace_t0_us_ : 0ULL;
            record_trace_slice_locked("d2h_readback", "vulkend.readback", kTraceTidSync,
                                      rel_rb0, dur_rb, active_slot_, 0u, true,
                                      "rb_bytes", static_cast<uint64_t>(rb_bytes),
                                      "surfs", static_cast<uint64_t>(pending_surface_wbs.size()),
                                      "ssbos", static_cast<uint64_t>(unique_ssbo_count));
            record_trace_counter_locked("readback_bytes", rel_rb0 + dur_rb, "bytes",
                                        static_cast<uint64_t>(rb_bytes));
            record_trace_counter_locked("dirty_surfaces", rel_rb0 + dur_rb, "count",
                                        count_dirty_surfaces_locked());
        }
        if (env_.profile_level >= 2) {
            std::fprintf(stderr, "[vulkend:prof] submit_wait=%.2fms readback=%.2fms rb_bytes=%zu ssbos=%zu(raw=%zu) surfs=%zu kicks=%u\n",
                         sub_ms, rb_ms, rb_bytes, unique_ssbo_count, raw_ssbo_count, pending_surface_wbs.size(), batch_kicks);
        }
    }

    arena_commit_batch(done_val);
    if (max_inflight_ > 1u && !reclaim_completed_slots_locked(stats)) {
        ok = false;
    }
    arena_reclaim_completed(stats);
    for (uint32_t as_nr : pending_bda_as) {
        if (imported_slabs_.empty()) {
            vulkend_mem_bda_clear_as(mem_, as_nr);
        } else if (arena_.slab_bda != 0) {
            vulkend_mem_bda_clear_range(mem_, as_nr, arena_.slab_bda, arena_.slab_bda + arena_.capacity);
        }
    }
    release_deferred_objs();
    if ((flush_surfaces || more_dirty_surfaces) && max_inflight_ > 1u) {
        wait_all_slots_locked(stats);
        arena_reclaim_completed(stats);
    }
    ++batch_seq_;
    if (ok && more_dirty_surfaces) {
        return flush_batch_locked(stats, /*flush_surfaces=*/true, /*wait_gpu=*/true,
                                  only_surface_keys, reason, allow_unlock_exec, out_done_val);
    }
    return ok;
}

int VulkanRuntime::register_phys_slab(void *host_base, size_t size_bytes, uint64_t phys_base, int memfd) {
    HostDrmPassthroughGuard drm_guard;
    std::lock_guard<std::mutex> lock(exec_mu_);
    if (!env_.uma_zerocopy) return 1;
    if (!has_ext_mem_host_ || !has_bda_ || !vk_.get_buf_bda || !host_base || size_bytes < 4096u) {
        if (env_.profile_level > 0 || env_.vulkend_debug) {
            std::fprintf(stderr, "[vulkend:uma] skip slab base=%p size=%zu ext_mem_host=%d bda=%d\n",
                         host_base, size_bytes, has_ext_mem_host_ ? 1 : 0, has_bda_ ? 1 : 0);
        }
        return 1;
    }
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(host_base);
    size_t covered = 0;
    for (const auto &ex : imported_slabs_) {
        if (ex.host_base >= base_addr && ex.host_base < base_addr + size_bytes) {
            const size_t end_off = std::min(size_bytes, static_cast<size_t>((ex.host_base - base_addr) + ex.size_bytes));
            if (end_off > covered) covered = end_off;
        }
    }
    if (covered >= size_bytes) return 0;

    auto try_register_chunks = [&](size_t chunk_sz, bool require_coherent, const char **fail_step, VkResult *fail_rc) -> bool {
        std::vector<ImportedPhysSlab> staged;
        const VkDeviceSize align = min_imported_host_align_ ? min_imported_host_align_ : 4096u;
        size_t eff_chunk = (chunk_sz >= size_bytes) ? size_bytes : (chunk_sz & ~(static_cast<size_t>(align) - 1u));
        if (eff_chunk < static_cast<size_t>(align)) eff_chunk = static_cast<size_t>(align);
        for (size_t off = 0; off < size_bytes; off += eff_chunk) {
            const size_t cur_sz = std::min(eff_chunk, size_bytes - off);
            void *cur_ptr = reinterpret_cast<void *>(base_addr + off);
            VkBuffer buf = VK_NULL_HANDLE;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            VkDeviceSize sub_off = 0;
            uint32_t mem_type_idx = UINT32_MAX;
            VkDeviceSize mem_sz = 0;
            if (!try_import_host_buffer(cur_ptr, cur_sz, &buf, &mem, &sub_off,
                                        require_coherent, fail_step, fail_rc,
                                        &mem_type_idx, &mem_sz)) {
                for (const auto &s : staged) {
                    vk_.destroy_buffer(device_, s.buf, nullptr);
                    vk_.free_mem(device_, s.mem, nullptr);
                }
                return false;
            }
            VkBufferDeviceAddressInfo bdai{};
            bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
            bdai.buffer = buf;
            uint64_t bda = vk_.get_buf_bda(device_, &bdai);
            if (bda == 0) {
                if (fail_step) *fail_step = "vkGetBufferDeviceAddress";
                if (fail_rc) *fail_rc = VK_ERROR_UNKNOWN;
                vk_.destroy_buffer(device_, buf, nullptr);
                vk_.free_mem(device_, mem, nullptr);
                for (const auto &s : staged) {
                    vk_.destroy_buffer(device_, s.buf, nullptr);
                    vk_.free_mem(device_, s.mem, nullptr);
                }
                return false;
            }
            ImportedPhysSlab slab{};
            slab.host_base = base_addr + off;
            slab.size_bytes = cur_sz;
            slab.phys_base = phys_base + off;
            slab.buf = buf;
            slab.mem = mem;
            slab.buf_offset_base = sub_off;
            slab.bda_base = bda + static_cast<uint64_t>(sub_off);
            slab.coherent = require_coherent;
            slab.mem_type_index = mem_type_idx;
            slab.mem_size_bytes = mem_sz;
            slab.dedicated_buffer = false;
            staged.push_back(slab);
        }
        {
            std::lock_guard<std::mutex> llock(lazy_uma_mu_);
            for (const auto &s : staged) imported_slabs_.push_back(s);
        }
        update_flush_snapshot_locked();
        return true;
    };

    std::vector<size_t> chunk_candidates;
    if (env_.uma_max_chunk_bytes > 0u && env_.uma_max_chunk_bytes < size_bytes) {
        chunk_candidates.push_back(env_.uma_max_chunk_bytes);
    } else {
        chunk_candidates.push_back(size_bytes);
        if (size_bytes > (256u * 1024u * 1024u)) chunk_candidates.push_back(256u * 1024u * 1024u);
        if (size_bytes > (64u * 1024u * 1024u)) chunk_candidates.push_back(64u * 1024u * 1024u);
    }
    const char *last_step = "unknown";
    VkResult last_rc = VK_SUCCESS;
    for (bool req_coh : {true, false}) {
        for (size_t csz : chunk_candidates) {
            if (try_register_chunks(csz, req_coh, &last_step, &last_rc)) {
                if (env_.profile_level > 0 || env_.vulkend_debug) {
                    std::fprintf(stderr, "[vulkend:uma] registered slab base=%p size=%zu chunk=%zu coherent=%d total_slabs=%zu\n",
                                 host_base, size_bytes, csz, req_coh ? 1 : 0, imported_slabs_.size());
                }
                return 0;
            }
        }
    }
#if defined(__linux__)
    /* RADV AMDGPU_GEM_USERPTR_ANONONLY rejects file-backed memfd VMAs with VK_ERROR_UNKNOWN (-13).
     * When a backing memfd is provided and VK_EXT_external_memory_dma_buf is available, fall back
     * to /dev/udmabuf (UDMABUF_CREATE) + VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT. */
    if (memfd >= 0 && has_ext_mem_fd_ && has_ext_mem_dmabuf_) {
        const int ufd = ::open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
        if (ufd < 0) {
            std::fprintf(stderr,
                         "[vulkend:uma] register_phys_slab host_ptr failed (step=%s rc=%d); "
                         "udmabuf fallback open(/dev/udmabuf) failed errno=%d (%s) "
                         "(tip: sudo chmod 666 /dev/udmabuf to unlock RADV UMA zero-copy)\n",
                         last_step ? last_step : "?", static_cast<int>(last_rc),
                         errno, std::strerror(errno));
            return 1;
        }
        std::vector<size_t> udmabuf_chunks;
        if (env_.uma_max_chunk_bytes > 0u && env_.uma_max_chunk_bytes < size_bytes) {
            udmabuf_chunks.push_back(env_.uma_max_chunk_bytes);
        } else if (env_.lazy_udmabuf && env_.lazy_udmabuf_chunk_bytes > 0u &&
                   size_bytes > env_.lazy_udmabuf_chunk_bytes) {
            /* v235 S4C.2b: Use finer lazy udmabuf chunks (default 8 MiB vs 64 MiB) so first
             * touch of a BO in a 4 GiB memfd slab pins/zeroes 8x fewer unused shmem folios. */
            udmabuf_chunks.push_back(env_.lazy_udmabuf_chunk_bytes);
            if (env_.lazy_udmabuf_chunk_bytes != (32u * 1024u * 1024u) &&
                size_bytes >= (32u * 1024u * 1024u)) {
                udmabuf_chunks.push_back(32u * 1024u * 1024u);
            }
        } else {
            /* Default Linux udmabuf.size_limit_mb is 64 MiB; try 64 MiB then 32 MiB. */
            if (size_bytes >= (64u * 1024u * 1024u)) udmabuf_chunks.push_back(64u * 1024u * 1024u);
            if (size_bytes >= (32u * 1024u * 1024u)) udmabuf_chunks.push_back(32u * 1024u * 1024u);
            if (udmabuf_chunks.empty()) udmabuf_chunks.push_back(size_bytes);
        }
        const char *dma_step = "unknown";
        VkResult dma_rc = VK_SUCCESS;
        int dma_errno = 0;
        for (bool req_coh : {true, false}) {
            for (size_t csz : udmabuf_chunks) {
                const size_t eff_chunk = (csz >= size_bytes) ? size_bytes : (csz & ~static_cast<size_t>(4095u));
                if (eff_chunk < 4096u) continue;
                std::vector<ImportedPhysSlab> staged;
                bool chunk_ok = true;
                const size_t initial_limit = (env_.lazy_udmabuf && size_bytes > eff_chunk) ? eff_chunk : size_bytes;
                for (size_t off = 0; off < initial_limit; off += eff_chunk) {
                    const size_t cur_sz = std::min(eff_chunk, size_bytes - off);
                    struct udmabuf_create uc{};
                    uc.memfd = static_cast<uint32_t>(memfd);
                    uc.flags = UDMABUF_FLAGS_CLOEXEC;
                    uc.offset = static_cast<uint64_t>(off);
                    uc.size = static_cast<uint64_t>(cur_sz);
                    const int dmabuf_fd = ::ioctl(ufd, UDMABUF_CREATE, &uc);
                    if (dmabuf_fd < 0) {
                        dma_step = "UDMABUF_CREATE";
                        dma_errno = errno;
                        chunk_ok = false;
                        break;
                    }
                    VkBuffer buf = VK_NULL_HANDLE;
                    VkDeviceMemory mem = VK_NULL_HANDLE;
                    uint32_t mem_type_idx = UINT32_MAX;
                    VkDeviceSize mem_sz = 0;
                    bool ded_buf = false;
                    if (!try_import_dmabuf_buffer(dmabuf_fd, cur_sz, &buf, &mem,
                                                  req_coh, &dma_step, &dma_rc,
                                                  &mem_type_idx, &mem_sz, &ded_buf)) {
                        chunk_ok = false;
                        break;
                    }
                    VkBufferDeviceAddressInfo bdai{};
                    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                    bdai.buffer = buf;
                    const uint64_t bda = vk_.get_buf_bda(device_, &bdai);
                    if (bda == 0) {
                        dma_step = "vkGetBufferDeviceAddress";
                        dma_rc = VK_ERROR_UNKNOWN;
                        vk_.destroy_buffer(device_, buf, nullptr);
                        vk_.free_mem(device_, mem, nullptr);
                        chunk_ok = false;
                        break;
                    }
                    ImportedPhysSlab slab{};
                    slab.host_base = base_addr + off;
                    slab.size_bytes = cur_sz;
                    slab.phys_base = phys_base + off;
                    slab.buf = buf;
                    slab.mem = mem;
                    slab.buf_offset_base = 0u;
                    slab.bda_base = bda;
                    slab.via_udmabuf = true;
                    slab.coherent = req_coh;
                    slab.mem_type_index = mem_type_idx;
                    slab.mem_size_bytes = mem_sz;
                    slab.dedicated_buffer = ded_buf;
                    staged.push_back(slab);
                }
                if (chunk_ok) {
                    const bool defer_rest = (env_.lazy_udmabuf && size_bytes > eff_chunk);
                    int memfd_dup = -1;
                    if (defer_rest) {
                        memfd_dup = ::fcntl(memfd, F_DUPFD_CLOEXEC, 0);
                    }
                    if (defer_rest && memfd_dup >= 0) {
                        LazyUdmabufArena la{};
                        la.host_base = base_addr;
                        la.size_bytes = size_bytes;
                        la.phys_base = phys_base;
                        la.chunk_size = eff_chunk;
                        la.memfd_dup = memfd_dup;
                        la.udmabuf_fd = ufd;
                        la.coherent = req_coh;
                        la.num_chunks = static_cast<uint32_t>((size_bytes + eff_chunk - 1u) / eff_chunk);
                        la.chunk_imported.assign(la.num_chunks, 0u);
                        la.chunk_slab_idx.assign(la.num_chunks, UINT32_MAX);
                        if (!la.chunk_imported.empty()) la.chunk_imported[0] = 1u;
                        {
                            std::lock_guard<std::mutex> llock(lazy_uma_mu_);
                            const size_t need_cap = imported_slabs_.size() + la.num_chunks + 16u;
                            if (imported_slabs_.capacity() < need_cap) {
                                imported_slabs_.reserve(need_cap);
                            }
                            const uint32_t first_idx = static_cast<uint32_t>(imported_slabs_.size());
                            for (const auto &st : staged) imported_slabs_.push_back(st);
                            if (!la.chunk_slab_idx.empty() && !staged.empty()) {
                                la.chunk_slab_idx[0] = first_idx;
                            }
                            lazy_udmabuf_arenas_.push_back(std::move(la));
                            has_lazy_uma_arenas_.store(true, std::memory_order_release);
                        }
                    } else {
                        if (memfd_dup >= 0) ::close(memfd_dup);
                        ::close(ufd);
                        {
                            std::lock_guard<std::mutex> llock(lazy_uma_mu_);
                            for (const auto &st : staged) imported_slabs_.push_back(st);
                        }
                    }
                    update_flush_snapshot_locked();
                    if (env_.profile_level > 0 || env_.vulkend_debug) {
                        std::fprintf(stderr,
                                     "[vulkend:uma] registered slab via udmabuf base=%p size=%zu chunk=%zu coherent=%d lazy=%d total_slabs=%zu\n",
                                     host_base, size_bytes, eff_chunk, req_coh ? 1 : 0,
                                     (defer_rest && memfd_dup >= 0) ? 1 : 0, imported_slabs_.size());
                    }
                    return 0;
                }
                for (const auto &st : staged) {
                    vk_.destroy_buffer(device_, st.buf, nullptr);
                    vk_.free_mem(device_, st.mem, nullptr);
                }
            }
        }
        ::close(ufd);
        std::fprintf(stderr,
                     "[vulkend:uma] register_phys_slab failed host_ptr(step=%s rc=%d) udmabuf(step=%s rc=%d errno=%d)\n",
                     last_step ? last_step : "?", static_cast<int>(last_rc),
                     dma_step ? dma_step : "?", static_cast<int>(dma_rc), dma_errno);
        return 1;
    }
#endif
    std::fprintf(stderr, "[vulkend:uma] register_phys_slab failed base=%p size=%zu step=%s rc=%d\n",
                 host_base, size_bytes, last_step ? last_step : "?", static_cast<int>(last_rc));
    return 1;
}

bool VulkanRuntime::ensure_lazy_uma_chunk_for_ptr(const void *host_ptr, size_t size_bytes) const {
#if defined(__linux__)
    if (!has_lazy_uma_arenas_.load(std::memory_order_acquire) || !host_ptr) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    std::lock_guard<std::mutex> llock(lazy_uma_mu_);
    auto *self = const_cast<VulkanRuntime *>(this);
    for (auto &la : lazy_udmabuf_arenas_) {
        if (addr < la.host_base || addr >= la.host_base + la.size_bytes) continue;
        const size_t rel = static_cast<size_t>(addr - la.host_base);
        const uint32_t cidx = static_cast<uint32_t>(rel / la.chunk_size);
        if (cidx >= la.num_chunks) return false;
        if (la.chunk_imported[cidx] != 0u) return (la.chunk_imported[cidx] == 1u);
        const size_t off = static_cast<size_t>(cidx) * la.chunk_size;
        const size_t cur_sz = std::min(la.chunk_size, la.size_bytes - off);
        if (size_bytes > cur_sz - (rel - off)) {
            /* Range crosses chunk boundary; still import this chunk cleanly. */
        }
        struct udmabuf_create uc{};
        uc.memfd = static_cast<uint32_t>(la.memfd_dup);
        uc.flags = UDMABUF_FLAGS_CLOEXEC;
        uc.offset = static_cast<uint64_t>(off);
        uc.size = static_cast<uint64_t>(cur_sz);
        const int dmabuf_fd = ::ioctl(la.udmabuf_fd, UDMABUF_CREATE, &uc);
        if (dmabuf_fd < 0) {
            la.chunk_imported[cidx] = 2u;
            return false;
        }
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint32_t mem_type_idx = UINT32_MAX;
        VkDeviceSize mem_sz = 0;
        bool ded_buf = false;
        const char *dma_step = "unknown";
        VkResult dma_rc = VK_SUCCESS;
        if (!self->try_import_dmabuf_buffer(dmabuf_fd, cur_sz, &buf, &mem,
                                            la.coherent, &dma_step, &dma_rc,
                                            &mem_type_idx, &mem_sz, &ded_buf)) {
            la.chunk_imported[cidx] = 2u;
            return false;
        }
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = buf;
        const uint64_t bda = vk_.get_buf_bda(device_, &bdai);
        if (bda == 0) {
            vk_.destroy_buffer(device_, buf, nullptr);
            vk_.free_mem(device_, mem, nullptr);
            la.chunk_imported[cidx] = 2u;
            return false;
        }
        ImportedPhysSlab slab{};
        slab.host_base = la.host_base + off;
        slab.size_bytes = cur_sz;
        slab.phys_base = la.phys_base + off;
        slab.buf = buf;
        slab.mem = mem;
        slab.buf_offset_base = 0u;
        slab.bda_base = bda;
        slab.via_udmabuf = true;
        slab.coherent = la.coherent;
        slab.mem_type_index = mem_type_idx;
        slab.mem_size_bytes = mem_sz;
        slab.dedicated_buffer = ded_buf;
        const uint32_t sidx = static_cast<uint32_t>(imported_slabs_.size());
        imported_slabs_.push_back(slab);
        if (cidx < la.chunk_slab_idx.size()) {
            la.chunk_slab_idx[cidx] = sidx;
        }
        la.chunk_imported[cidx] = 1u;
        prof_uma_lazy_imports_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
#else
    (void)host_ptr;
    (void)size_bytes;
#endif
    return false;
}

const VulkanRuntime::ImportedPhysSlab *
VulkanRuntime::find_imported_slab_for_ptr(uintptr_t addr) const {
    if (has_lazy_uma_arenas_.load(std::memory_order_acquire)) {
        for (const auto &la : lazy_udmabuf_arenas_) {
            if (addr >= la.host_base && addr < la.host_base + la.size_bytes) {
                const uint32_t cidx = static_cast<uint32_t>((addr - la.host_base) / la.chunk_size);
                if (cidx < la.chunk_slab_idx.size()) {
                    const uint32_t sidx = la.chunk_slab_idx[cidx];
                    if (sidx != UINT32_MAX && sidx < imported_slabs_.size()) {
                        return &imported_slabs_[sidx];
                    }
                }
                return nullptr;
            }
        }
    }
    for (const auto &slab : imported_slabs_) {
        if (addr >= slab.host_base && (addr - slab.host_base) < slab.size_bytes) {
            return &slab;
        }
    }
    return nullptr;
}

bool VulkanRuntime::resolve_uma_bda(const void *host_ptr, uint64_t *out_bda) const {
    if (imported_slabs_.empty() || !host_ptr || !out_bda) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    if (const ImportedPhysSlab *slab = find_imported_slab_for_ptr(addr)) {
        if ((addr - slab->host_base) + 4096u <= slab->size_bytes) {
            *out_bda = slab->bda_base + static_cast<uint64_t>(addr - slab->host_base);
            return true;
        }
    }
    if (has_lazy_uma_arenas_.load(std::memory_order_acquire) &&
        ensure_lazy_uma_chunk_for_ptr(host_ptr, 4096u)) {
        if (const ImportedPhysSlab *slab = find_imported_slab_for_ptr(addr)) {
            if ((addr - slab->host_base) + 4096u <= slab->size_bytes) {
                *out_bda = slab->bda_base + static_cast<uint64_t>(addr - slab->host_base);
                return true;
            }
        }
    }
    return false;
}

bool VulkanRuntime::is_hostptr_uma_slab(const void *host_ptr) const {
    if (imported_slabs_.empty() || !host_ptr) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    if (const ImportedPhysSlab *slab = find_imported_slab_for_ptr(addr)) {
        return !slab->via_udmabuf;
    }
    return false;
}

bool VulkanRuntime::can_write_watch_host_ptr(const void *host_ptr) const {
    if (!env_.write_watch || !host_ptr) return false;
    if (is_hostptr_uma_slab(host_ptr)) return false;
    if (!env_.write_watch_uma) {
        uint64_t uma_bda = 0;
        if (resolve_uma_bda(host_ptr, &uma_bda)) return false;
    }
    return true;
}

bool VulkanRuntime::resolve_uma_slab_memory(const void *host_ptr, size_t size_bytes,
                                            VkDeviceMemory *out_mem, VkDeviceSize *out_mem_offset,
                                            VkDeviceSize *out_mem_size, uint32_t *out_mem_type,
                                            bool *out_via_udmabuf) const {
    if ((imported_slabs_.empty() && lazy_udmabuf_arenas_.empty()) || !host_ptr || size_bytes == 0u ||
        !out_mem || !out_mem_offset || !out_mem_size || !out_mem_type || !out_via_udmabuf) {
        return false;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    for (int attempt = 0; attempt < 2; ++attempt) {
    for (const auto &slab : imported_slabs_) {
        if (slab.dedicated_buffer || slab.mem == VK_NULL_HANDLE || slab.mem_type_index == UINT32_MAX) {
            continue;
        }
        if (addr >= slab.host_base &&
            (addr - slab.host_base) <= slab.size_bytes &&
            size_bytes <= slab.size_bytes - (addr - slab.host_base)) {
            const VkDeviceSize off = slab.buf_offset_base + static_cast<VkDeviceSize>(addr - slab.host_base);
            if (slab.mem_size_bytes < off || (slab.mem_size_bytes - off) < static_cast<VkDeviceSize>(size_bytes)) {
                continue;
            }
            *out_mem = slab.mem;
            *out_mem_offset = off;
            *out_mem_size = slab.mem_size_bytes;
            *out_mem_type = slab.mem_type_index;
            *out_via_udmabuf = slab.via_udmabuf;
            return true;
        }
    }
        if (attempt == 0 && !lazy_udmabuf_arenas_.empty() &&
            ensure_lazy_uma_chunk_for_ptr(host_ptr, size_bytes)) {
            continue;
        }
        break;
    }
    return false;
}

bool VulkanRuntime::resolve_uma_buffer(const void *host_ptr, size_t size_bytes,
                                       VkBuffer *out_buf, VkDeviceSize *out_offset,
                                       bool for_ssbo) const {
    if (!host_ptr || size_bytes == 0u || !out_buf || !out_offset) {
        return false;
    }
    if (flat_slab_pool_ready_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> slock(flat_slab_mu_);
        VkBuffer fb = VK_NULL_HANDLE;
        VkDeviceSize foff = 0;
        size_t frun = 0u;
        if (flat_slab_pool_.initialized() &&
            flat_slab_pool_.lookup_host_ptr(host_ptr, size_bytes, &fb, &foff, nullptr, &frun) &&
            fb != VK_NULL_HANDLE && frun >= size_bytes) {
            if (!for_ssbo ||
                (size_bytes <= static_cast<size_t>(max_storage_buffer_range_) &&
                 (min_ssbo_offset_align_ <= 1u || (foff % min_ssbo_offset_align_) == 0u))) {
                *out_buf = fb;
                *out_offset = foff;
                return true;
            }
        }
    }
    if (imported_slabs_.empty()) {
        return false;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    for (int pass = 0; pass < 2; ++pass) {
    for (const auto &slab : imported_slabs_) {
        if (addr >= slab.host_base &&
            (addr - slab.host_base) <= slab.size_bytes &&
            size_bytes <= slab.size_bytes - (addr - slab.host_base)) {
            const VkDeviceSize off = slab.buf_offset_base + static_cast<VkDeviceSize>(addr - slab.host_base);
            if (for_ssbo) {
                if (slab.size_bytes > static_cast<size_t>(max_storage_buffer_range_) ||
                    size_bytes > static_cast<size_t>(max_storage_buffer_range_) ||
                    (min_ssbo_offset_align_ > 1u && (off % min_ssbo_offset_align_) != 0u)) {
                    continue;
                }
            }
            *out_buf = slab.buf;
            *out_offset = off;
            return true;
        }
    }
    if (pass == 0 && has_lazy_uma_arenas_.load(std::memory_order_acquire) &&
        ensure_lazy_uma_chunk_for_ptr(host_ptr, size_bytes)) {
        continue;
    }
    break;
    }
    return false;
}

bool VulkanRuntime::resolve_uma_bda_to_buffer(uint64_t uma_bda, size_t size_bytes,
                                              VkBuffer *out_buf, VkDeviceSize *out_offset,
                                              void **out_host_ptr, bool for_ssbo) const {
    if (imported_slabs_.empty() || uma_bda == 0ULL || size_bytes == 0u || !out_buf || !out_offset) {
        return false;
    }
    for (const auto &slab : imported_slabs_) {
        if (slab.buf == VK_NULL_HANDLE || slab.bda_base == 0ULL) continue;
        if (uma_bda >= slab.bda_base && (uma_bda - slab.bda_base) < slab.size_bytes &&
            size_bytes <= slab.size_bytes - static_cast<size_t>(uma_bda - slab.bda_base)) {
            const uint64_t rel = uma_bda - slab.bda_base;
            const VkDeviceSize off = slab.buf_offset_base + static_cast<VkDeviceSize>(rel);
            if (for_ssbo) {
                if (slab.size_bytes > static_cast<size_t>(max_storage_buffer_range_) ||
                    size_bytes > static_cast<size_t>(max_storage_buffer_range_) ||
                    (min_ssbo_offset_align_ > 1u && (off % min_ssbo_offset_align_) != 0u)) {
                    continue;
                }
            }
            *out_buf = slab.buf;
            *out_offset = off;
            if (out_host_ptr) {
                *out_host_ptr = reinterpret_cast<void *>(slab.host_base + static_cast<uintptr_t>(rel));
            }
            return true;
        }
    }
    return false;
}

vulkend::runtime::GpuPtBufferOps VulkanRuntime::make_gpu_pt_ops() const {
    vulkend::runtime::GpuPtBufferOps ops{};
    ops.alloc_coherent_bda = [this](size_t bytes, vulkend::runtime::GpuPtBuffer *out) -> bool {
        if (!out || bytes == 0u || !has_bda_ || device_ == VK_NULL_HANDLE || !vk_.get_buf_bda) {
            return false;
        }
        *out = vulkend::runtime::GpuPtBuffer{};
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = static_cast<VkDeviceSize>(bytes);
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vk_.create_buffer(device_, &bci, nullptr, &out->buf) != VK_SUCCESS) {
            return false;
        }
        VkMemoryRequirements mr{};
        vk_.get_buf_mem_req(device_, out->buf, &mr);
        const uint32_t mem_type = find_mem_type(
            mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mem_type == UINT32_MAX) {
            vk_.destroy_buffer(device_, out->buf, nullptr);
            out->buf = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryAllocateFlagsInfo afi{};
        afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &afi;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mem_type;
        if (vk_.alloc_mem(device_, &mai, nullptr, &out->mem) != VK_SUCCESS) {
            vk_.destroy_buffer(device_, out->buf, nullptr);
            out->buf = VK_NULL_HANDLE;
            return false;
        }
        if (vk_.bind_buf_mem(device_, out->buf, out->mem, 0) != VK_SUCCESS) {
            vk_.free_mem(device_, out->mem, nullptr);
            vk_.destroy_buffer(device_, out->buf, nullptr);
            *out = vulkend::runtime::GpuPtBuffer{};
            return false;
        }
        if (vk_.map_mem(device_, out->mem, 0, mr.size, 0, &out->mapped) != VK_SUCCESS || !out->mapped) {
            vk_.free_mem(device_, out->mem, nullptr);
            vk_.destroy_buffer(device_, out->buf, nullptr);
            *out = vulkend::runtime::GpuPtBuffer{};
            return false;
        }
        VkBufferDeviceAddressInfo bda_i{};
        bda_i.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bda_i.buffer = out->buf;
        out->bda = static_cast<uint64_t>(vk_.get_buf_bda(device_, &bda_i));
        out->size = bytes;
        if (out->bda == 0ULL) {
            vk_.unmap_mem(device_, out->mem);
            vk_.free_mem(device_, out->mem, nullptr);
            vk_.destroy_buffer(device_, out->buf, nullptr);
            *out = vulkend::runtime::GpuPtBuffer{};
            return false;
        }
        return true;
    };
    ops.free_buffer = [this](vulkend::runtime::GpuPtBuffer *b) {
        if (!b || device_ == VK_NULL_HANDLE) return;
        if (b->mapped && b->mem != VK_NULL_HANDLE && vk_.unmap_mem) {
            vk_.unmap_mem(device_, b->mem);
            b->mapped = nullptr;
        }
        if (b->buf != VK_NULL_HANDLE && vk_.destroy_buffer) {
            vk_.destroy_buffer(device_, b->buf, nullptr);
            b->buf = VK_NULL_HANDLE;
        }
        if (b->mem != VK_NULL_HANDLE && vk_.free_mem) {
            vk_.free_mem(device_, b->mem, nullptr);
            b->mem = VK_NULL_HANDLE;
        }
        b->bda = 0ULL;
        b->size = 0u;
    };
    return ops;
}

bool VulkanRuntime::acquire_compact_tex_samp_buf_locked(uint32_t as_nr, uint64_t srt_hash,
                                                        size_t bytes, ArenaAllocation *out_alloc,
                                                        bool *out_hit) {
    if (!out_alloc || !out_hit || bytes == 0u || !has_bda_ || device_ == VK_NULL_HANDLE) {
        return false;
    }
    *out_hit = false;
    const uint64_t next_tl = timeline_next_;
    for (auto &e : compact_tex_samp_cache_) {
        if (e.as_nr == as_nr && e.srt_hash == srt_hash &&
            e.buf.buf != VK_NULL_HANDLE && e.buf.size >= bytes) {
            e.lru_tick = ++compact_tex_samp_lru_;
            e.last_used_tl = next_tl;
            out_alloc->buffer = e.buf.buf;
            out_alloc->offset = 0u;
            out_alloc->size = static_cast<VkDeviceSize>(bytes);
            out_alloc->cpu_ptr = e.buf.mapped;
            out_alloc->bda = e.buf.bda;
            *out_hit = true;
            prof_totals_.compact_bda_persist_hits++;
            prof_totals_.bda_table_reuse_hits++;
            return true;
        }
    }
    if (compact_tex_samp_cache_.size() < kMaxCompactTexSampBuffers) {
        vulkend::runtime::GpuPtBuffer gbuf{};
        auto ops = make_gpu_pt_ops();
        if (ops.alloc_coherent_bda && ops.alloc_coherent_bda(bytes, &gbuf)) {
            CompactTexSampEntry e{};
            e.as_nr = as_nr;
            e.srt_hash = srt_hash;
            e.last_used_tl = next_tl;
            e.lru_tick = ++compact_tex_samp_lru_;
            e.buf = gbuf;
            compact_tex_samp_cache_.push_back(e);
            out_alloc->buffer = gbuf.buf;
            out_alloc->offset = 0u;
            out_alloc->size = static_cast<VkDeviceSize>(bytes);
            out_alloc->cpu_ptr = gbuf.mapped;
            out_alloc->bda = gbuf.bda;
            return true;
        }
        return false;
    }
    /* Evict the oldest entry whose last_used_tl has already completed on the GPU. */
    uint64_t completed_tl = last_completed_tl_.load(std::memory_order_acquire);
    size_t victim_idx = SIZE_MAX;
    uint64_t best_lru = UINT64_MAX;
    for (size_t i = 0; i < compact_tex_samp_cache_.size(); ++i) {
        const auto &e = compact_tex_samp_cache_[i];
        if (e.buf.size >= bytes && e.last_used_tl <= completed_tl && e.lru_tick < best_lru) {
            best_lru = e.lru_tick;
            victim_idx = i;
        }
    }
    if (victim_idx == SIZE_MAX && has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE) {
        completed_tl = get_timeline_value();
        for (size_t i = 0; i < compact_tex_samp_cache_.size(); ++i) {
            const auto &e = compact_tex_samp_cache_[i];
            if (e.buf.size >= bytes && e.last_used_tl <= completed_tl && e.lru_tick < best_lru) {
                best_lru = e.lru_tick;
                victim_idx = i;
            }
        }
    }
    if (victim_idx == SIZE_MAX) {
        return false;
    }
    auto &v = compact_tex_samp_cache_[victim_idx];
    v.as_nr = as_nr;
    v.srt_hash = srt_hash;
    v.last_used_tl = next_tl;
    v.lru_tick = ++compact_tex_samp_lru_;
    out_alloc->buffer = v.buf.buf;
    out_alloc->offset = 0u;
    out_alloc->size = static_cast<VkDeviceSize>(bytes);
    out_alloc->cpu_ptr = v.buf.mapped;
    out_alloc->bda = v.buf.bda;
    return true;
}

void VulkanRuntime::destroy_compact_tex_samp_cache_locked() {
    auto ops = make_gpu_pt_ops();
    for (auto &e : compact_tex_samp_cache_) {
        if (ops.free_buffer) {
            ops.free_buffer(&e.buf);
        }
    }
    compact_tex_samp_cache_.clear();
}

void VulkanRuntime::destroy_gpu_pts_locked() {
    auto ops = make_gpu_pt_ops();
    for (auto &pt : gpu_pts_) {
        if (pt) {
            pt->destroy(ops);
            pt.reset();
        }
    }
    gpu_pt_scratch_.destroy(ops);
}

vulkend::runtime::FlatSlabVkOps VulkanRuntime::make_flat_slab_ops() {
    vulkend::runtime::FlatSlabVkOps ops{};
    ops.import_host_ptr = [this](void *host_ptr, size_t size_bytes,
                                 vulkend::runtime::FlatSlabVkHandle *out) -> bool {
        if (!out || !has_ext_mem_host_ || !has_bda_ || !vk_.get_buf_bda) return false;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize sub_off = 0;
        const char *fail_step = nullptr;
        VkResult fail_rc = VK_SUCCESS;
        bool ok = try_import_host_buffer(host_ptr, size_bytes, &buf, &mem, &sub_off,
                                         /*require_coherent=*/true, &fail_step, &fail_rc);
        bool coherent = true;
        if (!ok) {
            ok = try_import_host_buffer(host_ptr, size_bytes, &buf, &mem, &sub_off,
                                        /*require_coherent=*/false, &fail_step, &fail_rc);
            coherent = false;
        }
        if (!ok) return false;
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = buf;
        uint64_t bda = vk_.get_buf_bda(device_, &bdai);
        if (bda == 0ULL) {
            vk_.destroy_buffer(device_, buf, nullptr);
            vk_.free_mem(device_, mem, nullptr);
            return false;
        }
        out->buffer = buf;
        out->memory = mem;
        out->buf_offset_base = sub_off;
        out->bda_base = bda + static_cast<uint64_t>(sub_off);
        out->coherent = coherent;
        return true;
    };
    ops.alloc_host_visible = [this](size_t size_bytes,
                                    vulkend::runtime::FlatSlabVkHandle *out) -> bool {
        if (!out || !has_bda_) return false;
        vulkend::runtime::GpuPtBuffer gbuf{};
        auto pt_ops = make_gpu_pt_ops();
        if (!pt_ops.alloc_coherent_bda || !pt_ops.alloc_coherent_bda(size_bytes, &gbuf)) {
            return false;
        }
        out->buffer = gbuf.buf;
        out->memory = gbuf.mem;
        out->buf_offset_base = 0;
        out->bda_base = gbuf.bda;
        out->fallback_host_ptr = gbuf.mapped;
        out->coherent = true;
        return true;
    };
    ops.destroy_slab = [this](vulkend::runtime::FlatSlabVkHandle *handle) {
        if (!handle || device_ == VK_NULL_HANDLE) return;
        if (handle->buffer != VK_NULL_HANDLE && vk_.destroy_buffer) {
            vk_.destroy_buffer(device_, handle->buffer, nullptr);
            handle->buffer = VK_NULL_HANDLE;
        }
        if (handle->memory != VK_NULL_HANDLE && vk_.free_mem) {
            vk_.free_mem(device_, handle->memory, nullptr);
            handle->memory = VK_NULL_HANDLE;
        }
    };
    return ops;
}

bool VulkanRuntime::ensure_flat_slab_pool_locked() {
    std::lock_guard<std::mutex> slock(flat_slab_mu_);
    if (flat_slab_pool_.initialized()) return true;
    const size_t max_retired = vulkend::runtime::flat_slab_parse_max_retired_bytes_env();
    const bool ok = flat_slab_pool_.init(make_flat_slab_ops(),
                                         vulkend::runtime::kFlatSlabDefaultBytes,
                                         max_retired);
    if (ok) flat_slab_pool_ready_.store(true, std::memory_order_release);
    return ok;
}

uint64_t VulkanRuntime::compute_active_retire_epoch_locked() const {
    uint64_t epoch = 0ULL;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        if (frame_slots_[si].in_flight && frame_slots_[si].timeline_value > epoch) {
            epoch = frame_slots_[si].timeline_value;
        }
    }
    if (batch_.cmd != VK_NULL_HANDLE) {
        const uint64_t open_epoch = has_timeline_sem_ ? timeline_next_ : (epoch + 1ULL);
        if (open_epoch > epoch) epoch = open_epoch;
    }
    return epoch;
}

size_t VulkanRuntime::drain_retired_bos_locked() {
    if (!flat_slab_pool_ready_.load(std::memory_order_acquire)) return 0u;
    {
        std::lock_guard<std::mutex> slock(flat_slab_mu_);
        if (!flat_slab_pool_.initialized() || flat_slab_pool_.retired_count() == 0u) return 0u;
    }
    uint64_t completed = 0ULL;
    if (has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE && vk_.get_sem_counter) {
        if (vk_.get_sem_counter(device_, timeline_sem_, &completed) != VK_SUCCESS) {
            return 0u;
        }
    } else {
        /* Without timeline semaphores, reclaim once all frame slots are idle. */
        bool any_inflight = (batch_.cmd != VK_NULL_HANDLE);
        for (uint32_t si = 0; si < max_inflight_ && !any_inflight; ++si) {
            if (frame_slots_[si].in_flight) any_inflight = true;
        }
        completed = any_inflight ? 0ULL : UINT64_MAX;
    }
    size_t n = 0u;
    {
        std::lock_guard<std::mutex> slock(flat_slab_mu_);
        n = flat_slab_pool_.reclaim_up_to_epoch(completed);
    }
    prof_totals_.relaxed_reclaimed += static_cast<uint64_t>(n);
    return n;
}

void VulkanRuntime::enforce_retired_backpressure_locked() {
    if (!flat_slab_pool_ready_.load(std::memory_order_acquire)) return;
    {
        std::lock_guard<std::mutex> slock(flat_slab_mu_);
        if (!flat_slab_pool_.initialized() || !flat_slab_pool_.needs_backpressure()) return;
    }
    (void)drain_retired_bos_locked();
    uint64_t target_epoch = 0ULL;
    {
        std::lock_guard<std::mutex> slock(flat_slab_mu_);
        if (!flat_slab_pool_.needs_backpressure()) return;
        flat_slab_pool_.record_backpressure_hit();
        target_epoch = flat_slab_pool_.oldest_retired_epoch();
    }
    prof_totals_.relaxed_backpressure_waits++;

    HostDrmPassthroughGuard drm_guard;
    /* If an open batch holds the oldest pending epoch, submit it non-blocking first. */
    if (batch_.cmd != VK_NULL_HANDLE) {
        flush_batch_locked(nullptr, /*flush_surfaces=*/false, /*wait_gpu=*/false);
    }
    if (target_epoch > 0ULL && has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE) {
        (void)wait_timeline_value(target_epoch);
        (void)reclaim_completed_slots_locked(nullptr);
        (void)drain_retired_bos_locked();
    } else {
        wait_all_slots_locked(nullptr);
        size_t n = 0u;
        {
            std::lock_guard<std::mutex> slock(flat_slab_mu_);
            n = flat_slab_pool_.reclaim_up_to_epoch(UINT64_MAX);
        }
        prof_totals_.relaxed_reclaimed += static_cast<uint64_t>(n);
    }
}

int VulkanRuntime::flat_bo_alloc(size_t size_bytes, vulkend_flat_bo_info_t *out_bo) {
    if (!out_bo || size_bytes == 0u) return -1;
    std::lock_guard<std::mutex> lock(exec_mu_);
    if (!ensure_flat_slab_pool_locked()) return -1;
    (void)drain_retired_bos_locked();

    vulkend::runtime::FlatBoAlloc alloc{};
    {
        std::lock_guard<std::mutex> slock(flat_slab_mu_);
        if (!flat_slab_pool_.alloc_bo(size_bytes, &alloc)) return -1;
    }
    out_bo->bo_id = alloc.bo_id;
    out_bo->host_ptr = alloc.host_ptr;
    out_bo->vk_bda = alloc.vk_bda;
    out_bo->slab_offset = static_cast<uint64_t>(alloc.slab_offset);
    out_bo->size_bytes = alloc.size_bytes;
    out_bo->memfd = alloc.memfd;
    out_bo->memfd_offset = alloc.memfd_offset;
    return 0;
}

int VulkanRuntime::flat_bo_retire(uint64_t bo_id) {
    if (bo_id == 0ULL) return -1;
    std::unique_lock<std::mutex> lock(exec_mu_, std::defer_lock);
    lock_exec_disarmed(lock);
    if (!flat_slab_pool_ready_.load(std::memory_order_acquire)) return -1;
    (void)drain_retired_bos_locked();

    const uint64_t retire_epoch = compute_active_retire_epoch_locked();
    {
        std::lock_guard<std::mutex> slock(flat_slab_mu_);
        if (!flat_slab_pool_.initialized()) return -1;
        flat_slab_pool_.retire_bo(bo_id, retire_epoch);
    }
    if (retire_epoch > 0ULL) {
        prof_totals_.relaxed_deferred_unmaps++;
        enforce_retired_backpressure_locked();
    } else {
        prof_totals_.relaxed_reclaimed++;
    }
    return 0;
}

int VulkanRuntime::poll_reclaim_retired(size_t *out_reclaimed) {
    std::lock_guard<std::mutex> lock(exec_mu_);
    (void)reclaim_completed_slots_locked(nullptr);
    const size_t n = drain_retired_bos_locked();
    if (out_reclaimed) *out_reclaimed = n;
    return 0;
}

int VulkanRuntime::set_retired_bo_watermark(size_t max_bytes) {
    std::lock_guard<std::mutex> lock(exec_mu_);
    if (!ensure_flat_slab_pool_locked()) return -1;
    {
        std::lock_guard<std::mutex> slock(flat_slab_mu_);
        flat_slab_pool_.set_max_retired_bytes(max_bytes);
    }
    return 0;
}

int VulkanRuntime::get_relaxed_mmu_stats(vulkend_relaxed_mmu_stats_t *out_stats) const {
    if (!out_stats) return -1;
    std::memset(out_stats, 0, sizeof(*out_stats));
    std::lock_guard<std::mutex> lock(exec_mu_);
    out_stats->relaxed_mode_active =
        (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) ? 1ULL : 0ULL;
    out_stats->gpu_pt_maps = prof_totals_.gpu_pt_maps;
    out_stats->gpu_pt_unmaps = prof_totals_.gpu_pt_unmaps;
    out_stats->gpu_pt_l2_allocs = prof_totals_.gpu_pt_l2_allocs;
    out_stats->gpu_pt_unmap_waits = prof_totals_.gpu_pt_unmap_waits;
    out_stats->relaxed_va_maps =
        prof_totals_.relaxed_va_maps + prof_relaxed_va_maps_.load(std::memory_order_relaxed);
    out_stats->relaxed_deferred_unmaps = prof_totals_.relaxed_deferred_unmaps;
    out_stats->relaxed_reclaimed = prof_totals_.relaxed_reclaimed;
    out_stats->relaxed_discard_on_unmap = prof_totals_.relaxed_discard_on_unmap;
    out_stats->relaxed_backpressure_waits = prof_totals_.relaxed_backpressure_waits;
    out_stats->relaxed_flat_desc_hits = prof_totals_.relaxed_flat_desc_hits;
    out_stats->relaxed_bo_alias_hits = prof_totals_.relaxed_bo_alias_hits;
    out_stats->relaxed_srdt_gen_hits = prof_totals_.relaxed_srdt_gen_hits;
    out_stats->relaxed_desc_bind_hits = prof_totals_.relaxed_desc_bind_hits;
    out_stats->relaxed_host_span_hits = prof_totals_.relaxed_host_span_hits;
    if (flat_slab_pool_ready_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> slock(flat_slab_mu_);
        const auto st = flat_slab_pool_.get_stats();
        out_stats->flat_slabs_allocated = st.slabs_allocated;
        out_stats->flat_active_bo_count = st.active_bo_count;
        out_stats->flat_retired_queue_depth = st.retired_queue_depth;
        out_stats->flat_retired_bytes = st.retired_bytes;
        out_stats->flat_max_retired_bytes = st.max_retired_bytes;
    }
    return 0;
}

bool VulkanRuntime::backfill_relaxed_span_uma_locked(uint32_t as_nr, uint64_t start_va,
                                                     size_t min_bytes) const {
    if (!has_lazy_uma_arenas_.load(std::memory_order_acquire)) return false;
    void *host_ptr = nullptr;
    size_t host_avail = 0u;
    if (!flat_desc_resolver_.resolve_host_span(as_nr, start_va, 1u, 0u, &host_ptr, &host_avail) ||
        !host_ptr || host_avail == 0u) {
        return false;
    }
    const size_t req = std::min<size_t>(std::max<size_t>(min_bytes, 4096u), host_avail);
    if (!ensure_lazy_uma_chunk_for_ptr(host_ptr, req)) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    VkBuffer vk_buf = VK_NULL_HANDLE;
    VkDeviceSize vk_off = 0;
    uint64_t vk_bda = 0ULL;
    size_t run_bytes = 0u;
    uint64_t bo_id = 0ULL;
    uint64_t bo_base_off = 0ULL;
    {
        std::lock_guard<std::mutex> llock(lazy_uma_mu_);
        if (const ImportedPhysSlab *slab = find_imported_slab_for_ptr(addr)) {
            if ((addr - slab->host_base) + 4096u <= slab->size_bytes) {
                const size_t rel = static_cast<size_t>(addr - slab->host_base);
                const size_t avail = (slab->size_bytes - rel) & ~size_t{0xFFFu};
                if (avail >= 4096u) {
                    vk_buf = slab->buf;
                    vk_off = slab->buf_offset_base + static_cast<VkDeviceSize>(rel);
                    vk_bda = slab->bda_base + static_cast<uint64_t>(rel);
                    run_bytes = std::min(avail, host_avail);
                    bo_id = static_cast<uint64_t>(slab->host_base);
                    bo_base_off = static_cast<uint64_t>(rel);
                }
            }
        }
    }
    if (vk_bda == 0ULL || run_bytes == 0u) return false;
    const uint64_t aligned_va = start_va & ~0xFFFULL;
    const uint64_t page_delta = start_va - aligned_va;
    return const_cast<vulkend::runtime::FlatDescriptorResolver &>(flat_desc_resolver_)
        .update_span_vk_backing(as_nr, aligned_va, run_bytes + static_cast<size_t>(page_delta),
                                vk_buf, vk_bda - page_delta,
                                vk_off >= page_delta ? vk_off - page_delta : vk_off,
                                bo_id,
                                bo_base_off >= page_delta ? bo_base_off - page_delta : bo_base_off);
}

bool VulkanRuntime::lookup_contig_run_fast_locked(uint32_t as_nr, uint64_t start_va,
                                                  uint64_t end_va, uint32_t req_perms,
                                                  uint64_t *out_bda, size_t *out_bytes) const {
    if (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
        if (flat_desc_resolver_.lookup_contig_run(as_nr, start_va, end_va, req_perms,
                                                  out_bda, out_bytes)) {
            const_cast<VulkendProfTotals &>(prof_totals_).relaxed_flat_desc_hits++;
            return true;
        }
        const size_t min_bytes = (end_va > start_va) ? static_cast<size_t>(end_va - start_va) : 4096u;
        if (backfill_relaxed_span_uma_locked(as_nr, start_va, min_bytes) &&
            flat_desc_resolver_.lookup_contig_run(as_nr, start_va, end_va, req_perms,
                                                  out_bda, out_bytes)) {
            const_cast<VulkendProfTotals &>(prof_totals_).relaxed_flat_desc_hits++;
            return true;
        }
        return false;
    }
    if (env_.persistent_gpu_pt && as_nr < kMaxGpuPtAs && gpu_pts_[as_nr] && gpu_pts_[as_nr]->initialized()) {
        return gpu_pts_[as_nr]->lookup_contig_run(start_va, end_va, req_perms, out_bda, out_bytes);
    }
    return false;
}

int VulkanRuntime::notify_va_map(uint32_t as_nr, uint64_t guest_va, void *host_ptr,
                                 size_t size_bytes, uint32_t perm_flags) {
    /* Sprint 2 S2.3 + Sprint 3 S3.1: Relaxed ("API-Directed") MMU bypasses
     * PersistentGpuPageTable (gpu_pts_[as_nr]) and non_uma_mapped_vas_, recording
     * sorted O(1) MRU / O(log N) spans directly in flat_desc_resolver_. */
    if (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
        /* v232 S4B.2: Never acquire exec_mu_ or eagerly call ensure_lazy_uma_chunk_for_ptr
         * (udmabuf_create) on the VM_BIND application thread. flat_desc_resolver_ is
         * internally synchronized, and lazy UMA BDA backings are backfilled on first GPU
         * BDA demand inside lookup_contig_run_fast_locked(). */
        if (as_nr >= vulkend::runtime::FlatDescriptorResolver::kMaxAs || !host_ptr || size_bytes == 0u) return 0;
        const uint64_t aligned_va = guest_va & ~0xFFFULL;
        const size_t head_off = static_cast<size_t>(guest_va - aligned_va);
        const size_t aligned_sz = static_cast<size_t>(
            (static_cast<uint64_t>(head_off) + static_cast<uint64_t>(size_bytes) + 0xFFFULL) & ~0xFFFULL);
        if (aligned_sz == 0u) return 0;
        uint8_t *aligned_host = static_cast<uint8_t *>(host_ptr) - head_off;

        size_t cur_off = 0u;
        while (cur_off < aligned_sz) {
            const uint64_t cur_va = aligned_va + static_cast<uint64_t>(cur_off);
            uint8_t *cur_host = aligned_host + cur_off;
            const size_t rem = aligned_sz - cur_off;
            VkBuffer vk_buf = VK_NULL_HANDLE;
            VkDeviceSize vk_off = 0;
            uint64_t vk_bda = 0ULL;
            size_t run_bytes = rem;
            uint64_t bo_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cur_host));
            uint64_t bo_base_off = 0ULL;

            bool matched_flat = false;
            if (flat_slab_pool_ready_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> slock(flat_slab_mu_);
                if (flat_slab_pool_.initialized() &&
                    flat_slab_pool_.lookup_host_ptr(cur_host, rem, &vk_buf, &vk_off, &vk_bda, &run_bytes)) {
                    if (run_bytes == 0u || run_bytes > rem) run_bytes = rem;
                    bo_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vk_buf));
                    bo_base_off = static_cast<uint64_t>(vk_off);
                    matched_flat = true;
                }
            }
            if (!matched_flat) {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(cur_host);
                std::lock_guard<std::mutex> llock(lazy_uma_mu_);
                for (const auto &slab : imported_slabs_) {
                    if (addr >= slab.host_base && (addr - slab.host_base) + 4096u <= slab.size_bytes) {
                        const size_t rel = static_cast<size_t>(addr - slab.host_base);
                        const size_t avail = (slab.size_bytes - rel) & ~size_t{0xFFFu};
                        if (avail >= 4096u) {
                            vk_buf = slab.buf;
                            vk_off = slab.buf_offset_base + static_cast<VkDeviceSize>(rel);
                            vk_bda = slab.bda_base + static_cast<uint64_t>(rel);
                            run_bytes = std::min(avail, rem);
                            bo_id = static_cast<uint64_t>(slab.host_base);
                            bo_base_off = static_cast<uint64_t>(rel);
                            break;
                        }
                    }
                }
            }
            flat_desc_resolver_.map_span(as_nr, cur_va, run_bytes, cur_host,
                                         vk_buf, vk_bda, vk_off, bo_id, perm_flags, bo_base_off);
            cur_off += run_bytes;
        }
        prof_relaxed_va_maps_.fetch_add(1u, std::memory_order_relaxed);
        return 0;
    }
    if (!env_.persistent_gpu_pt || !has_bda_ || !gpu_pt_scratch_.valid()) return 0;
    if (as_nr >= kMaxGpuPtAs || !host_ptr || size_bytes == 0u) return 0;

    std::lock_guard<std::mutex> lock(exec_mu_);
    const uint64_t aligned_va = guest_va & ~0xFFFULL;
    const size_t head_off = static_cast<size_t>(guest_va - aligned_va);
    const size_t aligned_sz = static_cast<size_t>(
        (static_cast<uint64_t>(head_off) + static_cast<uint64_t>(size_bytes) + 0xFFFULL) & ~0xFFFULL);
    if (aligned_sz == 0u) return 0;
    const uint8_t *aligned_host = static_cast<const uint8_t *>(host_ptr) - head_off;

    auto resolve_uma_bda_span = [&](const void *ptr, size_t max_bytes,
                                    uint64_t *out_bda, size_t *out_run_bytes) -> bool {
        if (imported_slabs_.empty() || !ptr || max_bytes == 0u || !out_bda || !out_run_bytes) {
            return false;
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto &slab : imported_slabs_) {
                if (addr >= slab.host_base && (addr - slab.host_base) + 4096u <= slab.size_bytes) {
                    const size_t rel = static_cast<size_t>(addr - slab.host_base);
                    const size_t avail = (slab.size_bytes - rel) & ~0xFFFULL;
                    const size_t run = std::min(avail, max_bytes);
                    if (run >= 4096u) {
                        *out_bda = slab.bda_base + static_cast<uint64_t>(rel);
                        *out_run_bytes = run;
                        return true;
                    }
                }
            }
            if (pass == 0 && has_lazy_uma_arenas_.load(std::memory_order_acquire) &&
                ensure_lazy_uma_chunk_for_ptr(ptr, 4096u)) {
                continue;
            }
            break;
        }
        return false;
    };

    auto ops = make_gpu_pt_ops();
    bool pt_ready = (gpu_pts_[as_nr] && gpu_pts_[as_nr]->initialized());
    uint32_t total_new_leaves = 0u;
    size_t mapped_runs = 0u;
    uint64_t first_bda = 0ULL;

    size_t cur_off = 0u;
    while (cur_off < aligned_sz) {
        const uint64_t cur_va = aligned_va + static_cast<uint64_t>(cur_off);
        const uint8_t *cur_host = aligned_host + cur_off;
        const size_t rem = aligned_sz - cur_off;

        uint64_t cur_bda = 0ULL;
        size_t run_bytes = 0u;
        if (!resolve_uma_bda_span(cur_host, rem, &cur_bda, &run_bytes) || cur_bda == 0ULL) {
            if (non_uma_mapped_vas_[as_nr].insert(cur_va).second) {
                non_uma_va_mappings_[as_nr]++;
            }
            cur_off += 4096u;
            continue;
        }

        if (!pt_ready) {
            auto pt = std::make_unique<vulkend::runtime::PersistentGpuPageTable>();
            if (!pt->init(ops, gpu_pt_scratch_.bda())) {
                return -1;
            }
            gpu_pts_[as_nr] = std::move(pt);
            pt_ready = true;
        }

        if (!non_uma_mapped_vas_[as_nr].empty()) {
            for (size_t eoff = 0u; eoff < run_bytes; eoff += 4096u) {
                if (non_uma_mapped_vas_[as_nr].erase(cur_va + static_cast<uint64_t>(eoff)) > 0u &&
                    non_uma_va_mappings_[as_nr] > 0u) {
                    non_uma_va_mappings_[as_nr]--;
                }
            }
        }
        uma_va_mappings_[as_nr]++;

        uint32_t new_leaves = 0u;
        if (!gpu_pts_[as_nr]->map_range(ops, cur_va, cur_bda & ~0xFFFULL, run_bytes,
                                        perm_flags, &new_leaves)) {
            return -1;
        }
        if (mapped_runs == 0u) first_bda = cur_bda & ~0xFFFULL;
        mapped_runs++;
        total_new_leaves += new_leaves;
        prof_totals_.gpu_pt_maps++;
        prof_totals_.gpu_pt_l2_allocs += new_leaves;
        cur_off += run_bytes;
    }

    if (mapped_runs > 0u && (env_.vulkend_debug || env_.exec_debug >= 2)) {
        std::fprintf(stderr,
                     "[vulkend:gpu_pt] MAP as=%u va=0x%llx sz=0x%zx -> bda=0x%llx runs=%zu perm=0x%x new_l2=%u\n",
                     as_nr, (unsigned long long)aligned_va, aligned_sz,
                     (unsigned long long)first_bda, mapped_runs, perm_flags, total_new_leaves);
    }
    return 0;
}

int VulkanRuntime::notify_va_unmap(uint32_t as_nr, uint64_t guest_va, size_t size_bytes) {
    if (size_bytes == 0u) return 0;

    std::unique_lock<std::mutex> lock(exec_mu_, std::defer_lock);
    lock_exec_disarmed(lock);

    const bool is_clear_all = (guest_va == 0ULL && size_bytes == SIZE_MAX);
    const uint64_t lo = is_clear_all ? 0ULL : (guest_va & ~0xFFFULL);
    const uint64_t hi = is_clear_all
                            ? UINT64_MAX
                            : ((size_bytes >= UINT64_MAX - lo) ? UINT64_MAX : (lo + size_bytes));

    /* Sprint 2 S2.4 + S2.5: Relaxed ("API-Directed") MMU zero-wait unmap path.
     * - S2.5: Discard overlapping dirty_on_gpu ResidentSurface entries directly
     *   without forcing a GPU-to-CPU readback on destroyed render targets.
     * - S2.4: Enqueue into FIFO timeline-epoch deferred retirement queue with
     *   configurable 256 MiB backpressure watermark; zero synchronous GPU waits
     *   under normal operation (gpu_pt_unmap_waits == 0). */
    if (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
        (void)drain_retired_bos_locked();

        flat_desc_resolver_.unmap_range(as_nr, lo, is_clear_all ? SIZE_MAX : static_cast<size_t>(hi - lo));

        if (mem_) {
            vulkend_mem_bda_clear_va_range(mem_, as_nr, guest_va, size_bytes);
        }
        afbc_self_written_erase_range(as_nr, lo, hi);

        bool any_surface_invalidated = false;
        for (auto &kv : resident_surfaces_) {
            auto &e = kv.second;
            if (as_nr != UINT32_MAX && e.key.as_nr != as_nr) continue;
            const uint64_t s0 = e.key.guest_va;
            const size_t sb = calc_resident_surface_bytes(e);
            const uint64_t s1 = (s0 <= UINT64_MAX - static_cast<uint64_t>(sb))
                                    ? (s0 + static_cast<uint64_t>(sb))
                                    : UINT64_MAX;
            if (lo < s1 && hi > s0) {
                if (e.dirty_on_gpu) {
                    prof_totals_.relaxed_discard_on_unmap++;
                }
                unarm_surface_write_watch_locked(&e);
                if (env_.demand_d2h) {
                    demand_d2h_.disarm_by_va(e.key.as_nr, e.key.guest_va);
                }
                e.dirty_on_gpu = false;
                e.g2g_synced_clean = false;
                e.last_guest_hash = 0u;
                e.last_raw_guest_hash = 0u;
                e.bo_gen = 0u;
                e.surfaces_ptab_hash = 0u;
                e.msaa_samples_valid = false;
                e.uma_write_epoch = 0u;
                e.last_verified_batch_seq = 0u;
                e.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                any_surface_invalidated = true;
            }
        }
        if (any_surface_invalidated) {
            update_flush_snapshot_locked();
        }
        for (auto &kv : host_buf_cache_) {
            if (as_nr != UINT32_MAX && kv.first.as_nr != as_nr) continue;
            const uint64_t b0 = kv.first.guest_va;
            const uint64_t b1 = (b0 <= UINT64_MAX - kv.first.size_bytes)
                                    ? (b0 + kv.first.size_bytes)
                                    : UINT64_MAX;
            if (lo < b1 && hi > b0) {
                kv.second.uma_write_epoch = 0u;
            }
        }
        srdt_batch_aliases_.clear();
        for (auto &kv : srdt_cache_) {
            if (as_nr == UINT32_MAX || kv.first.as_nr == as_nr) {
                kv.second.uma_write_epoch = 0u;
                kv.second.dir_bo_known_mmapped = false;
            }
        }

        const uint64_t retire_epoch = compute_active_retire_epoch_locked();
        const size_t tracked_bytes = is_clear_all ? 4096u : size_bytes;
        if (retire_epoch > 0ULL && ensure_flat_slab_pool_locked()) {
            {
                std::lock_guard<std::mutex> slock(flat_slab_mu_);
                flat_slab_pool_.retire_range(as_nr, lo, tracked_bytes, retire_epoch);
            }
            prof_totals_.relaxed_deferred_unmaps++;
            enforce_retired_backpressure_locked();
        }
        return 0;
    }

    bool any_inflight = (batch_.cmd != VK_NULL_HANDLE);
    if (!any_inflight) {
        for (uint32_t si = 0; si < max_inflight_; ++si) {
            if (frame_slots_[si].in_flight) {
                any_inflight = true;
                break;
            }
        }
    }
    bool has_dirty_overlap = false;
    for (const auto &kv : resident_surfaces_) {
        const auto &e = kv.second;
        if (!e.dirty_on_gpu) continue;
        if (as_nr != UINT32_MAX && e.key.as_nr != as_nr) continue;
        const uint64_t s0 = e.key.guest_va;
        const size_t sb = calc_resident_surface_bytes(e);
        const uint64_t s1 = (s0 <= UINT64_MAX - static_cast<uint64_t>(sb))
                                ? (s0 + static_cast<uint64_t>(sb))
                                : UINT64_MAX;
        if (lo < s1 && hi > s0) {
            has_dirty_overlap = true;
            break;
        }
    }

    /* Wait for any in-flight GPU work before clearing mappings/PTEs so active
     * compute or graphics shaders cannot read freed/reused backing memory. */
    if (any_inflight || has_dirty_overlap) {
        HostDrmPassthroughGuard drm_guard;
        if (batch_.cmd != VK_NULL_HANDLE || has_dirty_overlap) {
            flush_batch_locked(nullptr, /*flush_surfaces=*/has_dirty_overlap, /*wait_gpu=*/true);
        }
        wait_all_slots_locked(nullptr);
        prof_totals_.gpu_pt_unmap_waits++;
    }

    if (mem_) {
        vulkend_mem_bda_clear_va_range(mem_, as_nr, guest_va, size_bytes);
    }
    afbc_self_written_erase_range(as_nr, lo, hi);

    bool any_surface_invalidated = false;
    for (auto &kv : resident_surfaces_) {
        auto &e = kv.second;
        if (as_nr != UINT32_MAX && e.key.as_nr != as_nr) continue;
        const uint64_t s0 = e.key.guest_va;
        const size_t sb = calc_resident_surface_bytes(e);
        const uint64_t s1 = (s0 <= UINT64_MAX - static_cast<uint64_t>(sb))
                                ? (s0 + static_cast<uint64_t>(sb))
                                : UINT64_MAX;
        if (lo < s1 && hi > s0) {
            unarm_surface_write_watch_locked(&e);
            if (env_.demand_d2h) {
                demand_d2h_.disarm_by_va(e.key.as_nr, e.key.guest_va);
            }
            e.dirty_on_gpu = false;
            e.g2g_synced_clean = false;
            e.last_guest_hash = 0u;
            e.last_raw_guest_hash = 0u;
            e.bo_gen = 0u;
            e.surfaces_ptab_hash = 0u;
            e.msaa_samples_valid = false;
            e.uma_write_epoch = 0u;
            e.last_verified_batch_seq = 0u;
            e.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            any_surface_invalidated = true;
        }
    }
    if (any_surface_invalidated) {
        update_flush_snapshot_locked();
    }
    for (auto &kv : host_buf_cache_) {
        if (as_nr != UINT32_MAX && kv.first.as_nr != as_nr) continue;
        const uint64_t b0 = kv.first.guest_va;
        const uint64_t b1 = (b0 <= UINT64_MAX - kv.first.size_bytes)
                                ? (b0 + kv.first.size_bytes)
                                : UINT64_MAX;
        if (lo < b1 && hi > b0) {
            kv.second.uma_write_epoch = 0u;
        }
    }
    srdt_batch_aliases_.clear();
    for (auto &kv : srdt_cache_) {
        if (as_nr == UINT32_MAX || kv.first.as_nr == as_nr) {
            kv.second.uma_write_epoch = 0u;
            kv.second.dir_bo_known_mmapped = false;
        }
    }

    if (!env_.persistent_gpu_pt || !has_bda_) {
        return 0;
    }
    bool any_pt = false;
    if (as_nr == UINT32_MAX) {
        for (const auto &pt : gpu_pts_) {
            if (pt && pt->initialized()) { any_pt = true; break; }
        }
    } else if (as_nr < kMaxGpuPtAs && gpu_pts_[as_nr] && gpu_pts_[as_nr]->initialized()) {
        any_pt = true;
    }
    if (!any_pt) return 0;

    auto clear_non_uma_range = [&](uint32_t target_as) {
        if (is_clear_all) {
            non_uma_mapped_vas_[target_as].clear();
            non_uma_va_mappings_[target_as] = 0u;
            uma_va_mappings_[target_as] = 0u;
            return;
        }
        auto &s = non_uma_mapped_vas_[target_as];
        for (auto it = s.begin(); it != s.end(); ) {
            if (*it >= lo && *it < hi) {
                it = s.erase(it);
                if (non_uma_va_mappings_[target_as] > 0u) non_uma_va_mappings_[target_as]--;
            } else {
                ++it;
            }
        }
    };
    uint64_t total_cleared = 0u;
    if (as_nr == UINT32_MAX) {
        for (uint32_t a = 0u; a < kMaxGpuPtAs; ++a) {
            clear_non_uma_range(a);
            if (gpu_pts_[a] && gpu_pts_[a]->initialized()) {
                total_cleared += is_clear_all ? gpu_pts_[a]->clear_all() : gpu_pts_[a]->unmap_range(guest_va, size_bytes);
            }
        }
    } else {
        clear_non_uma_range(as_nr);
        total_cleared = is_clear_all ? gpu_pts_[as_nr]->clear_all()
                                     : gpu_pts_[as_nr]->unmap_range(guest_va, size_bytes);
    }
    prof_totals_.gpu_pt_unmaps++;
    if (env_.vulkend_debug || env_.exec_debug >= 2) {
        std::fprintf(stderr,
                     "[vulkend:gpu_pt] UNMAP as=%u va=0x%llx sz=0x%zx cleared_pages=%llu\n",
                     as_nr, (unsigned long long)guest_va, size_bytes,
                     (unsigned long long)total_cleared);
    }
    return 0;
}

int VulkanRuntime::get_gpu_pt_info(uint32_t as_nr, vulkend_gpu_pt_info_t *out_info) const {
    if (!out_info) return -1;
    std::memset(out_info, 0, sizeof(*out_info));
    std::lock_guard<std::mutex> lock(exec_mu_);
    out_info->enabled = (env_.persistent_gpu_pt && has_bda_ && gpu_pt_scratch_.valid()) ? 1u : 0u;
    out_info->scratch_page_bda = gpu_pt_scratch_.bda();
    out_info->ssbo_hits = prof_totals_.gpu_pt_ssbo_hits;
    if (as_nr < kMaxGpuPtAs && gpu_pts_[as_nr] && gpu_pts_[as_nr]->initialized()) {
        const auto &pt = *gpu_pts_[as_nr];
        const auto st = pt.stats();
        out_info->l1_bda = pt.l1_bda();
        out_info->l1_slots = pt.l1_slots();
        out_info->mapped_pages = st.mapped_pages;
        out_info->l2_leaves_allocated = st.l2_leaves_allocated;
        out_info->generation = st.generation;
    }
    return 0;
}

uint64_t VulkanRuntime::translate_gpu_pt(uint32_t as_nr, uint64_t guest_va,
                                         uint32_t required_perm, int *out_faulted) const {
    std::lock_guard<std::mutex> lock(exec_mu_);
    if (!env_.persistent_gpu_pt || !gpu_pt_scratch_.valid()) {
        if (out_faulted) *out_faulted = 1;
        return 0ULL;
    }
    if (as_nr >= kMaxGpuPtAs || !gpu_pts_[as_nr] || !gpu_pts_[as_nr]->initialized()) {
        if (out_faulted) *out_faulted = 1;
        return gpu_pt_scratch_.bda() + (guest_va & 0xFFFULL);
    }
    bool faulted = false;
    const uint64_t bda = gpu_pts_[as_nr]->translate_cpu(guest_va, required_perm, &faulted);
    if (out_faulted) *out_faulted = faulted ? 1 : 0;
    return bda;
}

uint8_t *VulkanRuntime::acquire_bda_snap_locked(size_t size_bytes) {
    if (size_bytes == 0) return nullptr;
    for (size_t i = 0; i < bda_snap_pool_.size(); ++i) {
        if (bda_snap_pool_[i].second >= size_bytes) {
            auto entry = bda_snap_pool_[i];
            bda_snap_pool_[i] = bda_snap_pool_.back();
            bda_snap_pool_.pop_back();
            batch_.bda_snaps.push_back(entry);
            return entry.first;
        }
    }
    auto *ptr = static_cast<uint8_t *>(std::malloc(size_bytes));
    if (!ptr) return nullptr;
    batch_.bda_snaps.emplace_back(ptr, size_bytes);
    return ptr;
}

void VulkanRuntime::release_bda_snaps_locked(std::vector<std::pair<uint8_t *, size_t>> &snaps) {
    for (auto &entry : snaps) {
        if (!entry.first) continue;
        if (bda_snap_pool_.size() < 8u) {
            bda_snap_pool_.push_back(entry);
        } else {
            std::free(entry.first);
        }
    }
    snaps.clear();
}

bool VulkanRuntime::stage_bda_pages_ro(uint32_t as_nr, uint64_t guest_va,
                                       size_t size_bytes, vulkend_stats_t *stats) {
    if (!has_bda_ || guest_va == 0 || size_bytes == 0) return true;
    const uint64_t page_base = guest_va & ~0xFFFULL;
    const uint64_t page_end = (guest_va + static_cast<uint64_t>(size_bytes) + 0xFFFULL) & ~0xFFFULL;
    if (page_end <= page_base) return false;

    const bool relaxed_fast = (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED);
    const vulkend::runtime::PersistentGpuPageTable *gpu_pt =
        (!relaxed_fast && env_.persistent_gpu_pt && as_nr < kMaxGpuPtAs && gpu_pts_[as_nr] && gpu_pts_[as_nr]->initialized())
            ? gpu_pts_[as_nr].get()
            : nullptr;

    /* Fast O(1) path: contiguous span in FlatDescriptorResolver (relaxed) or PersistentGpuPageTable (strict). */
    if (relaxed_fast || gpu_pt) {
        uint64_t pt_bda = 0ULL;
        size_t pt_bytes = 0u;
        if (lookup_contig_run_fast_locked(as_nr, page_base, page_end,
                                          VULKEND_ACCESS_READ, &pt_bda, &pt_bytes) &&
            pt_bytes >= static_cast<size_t>(page_end - page_base)) {
            if (!vulkend_mem_bda_is_contig_registered(mem_, as_nr, page_base, pt_bytes,
                                                      pt_bda, VULKEND_ACCESS_READ)) {
                vulkend_mem_bda_register(mem_, as_nr, page_base, pt_bytes, pt_bda,
                                         VULKEND_ACCESS_READ);
                prof_totals_.uma_zerocopy_pages += (pt_bytes >> 12);
            }
            if (!relaxed_fast) prof_totals_.gpu_pt_ssbo_hits++;
            return true;
        }
    }

    uint64_t pva = page_base;
    while (pva < page_end) {
        uint64_t existing_bda = 0;
        if (vulkend_mem_bda_probe(mem_, as_nr, pva, VULKEND_ACCESS_READ, &existing_bda) && existing_bda != 0) {
            pva += 4096ULL;
            continue;
        }
        if (relaxed_fast || gpu_pt) {
            uint64_t pt_bda = 0ULL;
            size_t pt_bytes = 0u;
            if (lookup_contig_run_fast_locked(as_nr, pva, page_end, VULKEND_ACCESS_READ, &pt_bda, &pt_bytes)) {
                vulkend_mem_bda_register(mem_, as_nr, pva, pt_bytes, pt_bda, VULKEND_ACCESS_READ);
                prof_totals_.uma_zerocopy_pages += (pt_bytes >> 12);
                if (!relaxed_fast) prof_totals_.gpu_pt_ssbo_hits++;
                pva += static_cast<uint64_t>(pt_bytes);
                continue;
            }
        }
        vulkend_page_info_t pi0{};
        if (!vulkend_mem_probe_page(mem_, as_nr, pva, &pi0) ||
            (pi0.perm_flags & VULKEND_ACCESS_READ) == 0u) {
            return false;
        }
        uint64_t uma_bda0 = 0;
        if (resolve_uma_bda(pi0.host_ptr, &uma_bda0)) {
            const uint64_t zc_base = pva;
            size_t zc_bytes = 4096u;
            pva += 4096ULL;
            while (pva < page_end) {
                uint64_t chk_bda = 0;
                if (vulkend_mem_bda_probe(mem_, as_nr, pva, VULKEND_ACCESS_READ, &chk_bda) && chk_bda != 0) break;
                vulkend_page_info_t pi{};
                uint64_t next_uma = 0;
                if (!vulkend_mem_probe_page(mem_, as_nr, pva, &pi) ||
                    (pi.perm_flags & VULKEND_ACCESS_READ) == 0u ||
                    !resolve_uma_bda(pi.host_ptr, &next_uma) ||
                    next_uma != uma_bda0 + zc_bytes) {
                    break;
                }
                zc_bytes += 4096u;
                pva += 4096ULL;
            }
            vulkend_mem_bda_register(mem_, as_nr, zc_base, zc_bytes, uma_bda0, VULKEND_ACCESS_READ);
            prof_totals_.uma_zerocopy_pages += (zc_bytes >> 12);
            continue;
        }
        const uint64_t run_base = pva;
        size_t run_bytes = 0;
        while (pva < page_end) {
            uint64_t chk_bda = 0;
            if (vulkend_mem_bda_probe(mem_, as_nr, pva, VULKEND_ACCESS_READ, &chk_bda) && chk_bda != 0) {
                break;
            }
            vulkend_page_info_t pi{};
            if (!vulkend_mem_probe_page(mem_, as_nr, pva, &pi) ||
                (pi.perm_flags & VULKEND_ACCESS_READ) == 0u) {
                break;
            }
            uint64_t tmp_uma = 0;
            if (resolve_uma_bda(pi.host_ptr, &tmp_uma)) break;
            run_bytes += 4096u;
            pva += 4096ULL;
        }
        if (run_bytes == 0) {
            return false;
        }
        ArenaAllocation alloc{};
        if (!arena_alloc(run_bytes, 64u, &alloc, stats) || alloc.bda == 0) {
            return false;
        }
        if (!vulkend_mem_read(mem_, as_nr, run_base, alloc.cpu_ptr,
                              run_bytes, VULKEND_ACCESS_READ).ok) {
            return false;
        }
        vulkend_mem_bda_register(mem_, as_nr, run_base, run_bytes,
                                 alloc.bda, VULKEND_ACCESS_READ);
    }
    return true;
}

bool VulkanRuntime::stage_bda_pages_rw(uint32_t as_nr, uint64_t guest_va,
                                       size_t size_bytes,
                                       std::vector<BatchedSsbo> *out_writebacks,
                                       vulkend_stats_t *stats) {
    if (!has_bda_ || guest_va == 0 || size_bytes == 0) return true;
    const uint64_t range_end = guest_va + static_cast<uint64_t>(size_bytes);
    const uint64_t page_base = guest_va & ~0xFFFULL;
    const uint64_t page_end = (range_end + 0xFFFULL) & ~0xFFFULL;
    if (page_end <= page_base) return false;

    auto push_wb_slice = [&](uint64_t slice_va, size_t slice_len, void *cpu_ptr,
                             const uint8_t *snap_ptr) {
        if (!out_writebacks || slice_len == 0 || !cpu_ptr) return;
        for (const auto &ex : *out_writebacks) {
            if (ex.as_nr == as_nr && ex.guest_va <= slice_va &&
                (slice_va - ex.guest_va) + slice_len <= ex.size_bytes) {
                return;
            }
        }
        BatchedSsbo b{};
        b.as_nr = as_nr;
        b.guest_va = slice_va;
        b.size_bytes = slice_len;
        b.alloc.cpu_ptr = cpu_ptr;
        b.snap_ptr = snap_ptr;
        out_writebacks->push_back(b);
    };

    const bool relaxed_fast = (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED);
    const vulkend::runtime::PersistentGpuPageTable *gpu_pt =
        (!relaxed_fast && env_.persistent_gpu_pt && as_nr < kMaxGpuPtAs && gpu_pts_[as_nr] && gpu_pts_[as_nr]->initialized())
            ? gpu_pts_[as_nr].get()
            : nullptr;

    /* Fast O(1) path: contiguous span in FlatDescriptorResolver (relaxed) or PersistentGpuPageTable (strict). */
    if (relaxed_fast || gpu_pt) {
        uint64_t pt_bda = 0ULL;
        size_t pt_bytes = 0u;
        if (lookup_contig_run_fast_locked(as_nr, page_base, page_end,
                                          VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE,
                                          &pt_bda, &pt_bytes) &&
            pt_bytes >= static_cast<size_t>(page_end - page_base)) {
            if (!vulkend_mem_bda_is_contig_registered(mem_, as_nr, page_base, pt_bytes,
                                                      pt_bda,
                                                      VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) {
                vulkend_mem_bda_register(mem_, as_nr, page_base, pt_bytes, pt_bda,
                                         VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
                prof_totals_.uma_zerocopy_pages += (pt_bytes >> 12);
            }
            record_uma_write_range_locked(as_nr, page_base, pt_bytes);
            batch_.has_pending_compute_writes = true;
            if (!relaxed_fast) prof_totals_.gpu_pt_ssbo_hits++;
            return true;
        }
    }

    uint64_t pva = page_base;
    while (pva < page_end) {
        uint64_t existing_bda = 0;
        if (vulkend_mem_bda_probe(mem_, as_nr, pva, VULKEND_ACCESS_WRITE, &existing_bda) && existing_bda != 0) {
            /* Page is already registered RW (either Path A memfd or earlier arena staging). */
            if (arena_.slab_bda != 0 && arena_.slab_mapped != nullptr &&
                existing_bda >= arena_.slab_bda &&
                existing_bda < arena_.slab_bda + arena_.capacity) {
                const uint64_t lo = std::max(pva, guest_va);
                const uint64_t hi = std::min<uint64_t>(pva + 4096ULL, range_end);
                uint8_t *page_cpu = static_cast<uint8_t *>(arena_.slab_mapped) + (existing_bda - arena_.slab_bda);
                push_wb_slice(lo, static_cast<size_t>(hi - lo), page_cpu + (lo - pva), nullptr);
            } else {
                record_uma_write_range_locked(as_nr, pva, 4096u);
                batch_.has_pending_compute_writes = true;
            }
            pva += 4096ULL;
            continue;
        }
        if (relaxed_fast || gpu_pt) {
            uint64_t pt_bda = 0ULL;
            size_t pt_bytes = 0u;
            if (lookup_contig_run_fast_locked(as_nr, pva, page_end,
                                              VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE,
                                              &pt_bda, &pt_bytes)) {
                vulkend_mem_bda_register(mem_, as_nr, pva, pt_bytes, pt_bda,
                                         VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
                record_uma_write_range_locked(as_nr, pva, pt_bytes);
                batch_.has_pending_compute_writes = true;
                prof_totals_.uma_zerocopy_pages += (pt_bytes >> 12);
                if (!relaxed_fast) prof_totals_.gpu_pt_ssbo_hits++;
                pva += static_cast<uint64_t>(pt_bytes);
                continue;
            }
        }
        vulkend_page_info_t pi0{};
        if (!vulkend_mem_probe_page(mem_, as_nr, pva, &pi0) ||
            (pi0.perm_flags & VULKEND_ACCESS_READ) == 0u) {
            return false;
        }
        uint64_t uma_bda0 = 0;
        if (resolve_uma_bda(pi0.host_ptr, &uma_bda0)) {
            const uint64_t zc_base = pva;
            size_t zc_bytes = 4096u;
            pva += 4096ULL;
            while (pva < page_end) {
                uint64_t chk_bda = 0;
                if (vulkend_mem_bda_probe(mem_, as_nr, pva, VULKEND_ACCESS_WRITE, &chk_bda) && chk_bda != 0) break;
                vulkend_page_info_t pi{};
                uint64_t next_uma = 0;
                if (!vulkend_mem_probe_page(mem_, as_nr, pva, &pi) ||
                    (pi.perm_flags & VULKEND_ACCESS_READ) == 0u ||
                    !resolve_uma_bda(pi.host_ptr, &next_uma) ||
                    next_uma != uma_bda0 + zc_bytes) {
                    break;
                }
                zc_bytes += 4096u;
                pva += 4096ULL;
            }
            vulkend_mem_bda_register(mem_, as_nr, zc_base, zc_bytes,
                                     uma_bda0, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
            record_uma_write_range_locked(as_nr, zc_base, zc_bytes);
        batch_.has_pending_compute_writes = true;
            prof_totals_.uma_zerocopy_pages += (zc_bytes >> 12);
            continue;
        }
        const uint64_t run_base = pva;
        size_t run_bytes = 0;
        while (pva < page_end) {
            uint64_t chk_bda = 0;
            if (vulkend_mem_bda_probe(mem_, as_nr, pva, VULKEND_ACCESS_WRITE, &chk_bda) && chk_bda != 0) {
                break;
            }
            vulkend_page_info_t pi{};
            if (!vulkend_mem_probe_page(mem_, as_nr, pva, &pi) ||
                (pi.perm_flags & VULKEND_ACCESS_READ) == 0u) {
                break;
            }
            uint64_t tmp_uma = 0;
            if (resolve_uma_bda(pi.host_ptr, &tmp_uma)) break;
            run_bytes += 4096u;
            pva += 4096ULL;
        }
        if (run_bytes == 0) {
            return false;
        }
        ArenaAllocation alloc{};
        if (!arena_alloc(run_bytes, 64u, &alloc, stats) || alloc.bda == 0) {
            return false;
        }
        if (!vulkend_mem_read(mem_, as_nr, run_base, alloc.cpu_ptr,
                              run_bytes, VULKEND_ACCESS_READ).ok) {
            return false;
        }
        const uint8_t *snap_base = nullptr;
        if (out_writebacks) {
            uint8_t *snap = acquire_bda_snap_locked(run_bytes);
            if (snap) {
                std::memcpy(snap, alloc.cpu_ptr, run_bytes);
                snap_base = snap;
            }
        }
        vulkend_mem_bda_register(mem_, as_nr, run_base, run_bytes,
                                 alloc.bda, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
        const uint64_t lo = std::max(run_base, guest_va);
        const uint64_t hi = std::min<uint64_t>(run_base + static_cast<uint64_t>(run_bytes), range_end);
        push_wb_slice(lo, static_cast<size_t>(hi - lo),
                      static_cast<uint8_t *>(alloc.cpu_ptr) + (lo - run_base),
                      snap_base ? (snap_base + (lo - run_base)) : nullptr);
    }
    return true;
}

void VulkanRuntime::destroy_persist_radix_locked() {
    auto ops = make_gpu_pt_ops();
    auto free_slabs = [&](std::vector<vulkend::runtime::GpuPtBuffer> &slabs) {
        for (auto &b : slabs) {
            if (ops.free_buffer) ops.free_buffer(&b);
        }
        slabs.clear();
    };
    free_slabs(persist_radix_.l2_slabs);
    persist_radix_.l1.clear();
    persist_radix_.bda_gen = 0u;
    persist_radix_.as_nr = UINT32_MAX;
    persist_radix_.uses_active_slab = false;
    if (radix_active_slab_.size > 0u && ops.free_buffer) {
        ops.free_buffer(&radix_active_slab_);
    }
    radix_active_slab_ = {};
    radix_active_slab_off_ = 0u;
    radix_active_slab_last_use_seq_ = 0u;
    for (auto &s : retired_radix_snapshots_) {
        free_slabs(s.l2_slabs);
    }
    retired_radix_snapshots_.clear();
    free_slabs(free_radix_l2_slabs_);
}

bool VulkanRuntime::fill_bda_radix_table(uint32_t as_nr, vulkend_bda_hash_slot_t *slots,
                                         uint32_t *fault_fb_words, vulkend_stats_t *stats,
                                         uint32_t *out_overflow) {
    /* Fast path: when <= 8,192 guest pages (<= 32 MiB, <= 50% load factor) are mapped,
     * use the 1-level direct hash table (zero L2 arena allocations and zero L2 pointer chase).
     * Check page count before building the flat table so large working sets skip directly to
     * the 2-level radix table instead of doing O(N^2) probing and spamming BDA_HASH_OVERFLOW. */
    constexpr uint32_t kFlatFastThreshold = VULKEND_BDA_HASH_SLOTS / 2u;
    uint32_t overflow = 0u;
    if (vulkend_mem_bda_count_pages(mem_, as_nr, kFlatFastThreshold + 1u) <= kFlatFastThreshold) {
        const uint32_t pages = vulkend_mem_bda_fill_hash_table_ex(
            mem_, as_nr, slots, VULKEND_BDA_HASH_SLOTS, &overflow);
        if (overflow == 0u && pages <= kFlatFastThreshold) {
            if (fault_fb_words) fault_fb_words[6] = 0u;
            if (out_overflow) *out_overflow = 0u;
            return true;
        }
    }

    /* Large working set (> 32 MiB): switch directly to 2-level GPU radix page table (up to 64 GiB).
     * First check the persistent cross-batch snapshot keyed on (as_nr, bda_gen). */
    const uint64_t cur_gen = vulkend_mem_bda_get_gen(mem_);
    const size_t l1_bytes = VULKEND_BDA_HASH_SLOTS * sizeof(vulkend_bda_hash_slot_t);
    if (persist_radix_.bda_gen == cur_gen && cur_gen != 0u &&
        persist_radix_.as_nr == as_nr &&
        persist_radix_.l1.size() == VULKEND_BDA_HASH_SLOTS) {
        persist_radix_.last_use_batch_seq = batch_seq_;
        if (persist_radix_.uses_active_slab) {
            radix_active_slab_last_use_seq_ = std::max(radix_active_slab_last_use_seq_, batch_seq_);
        }
        std::memcpy(slots, persist_radix_.l1.data(), l1_bytes);
        if (fault_fb_words) fault_fb_words[6] = 1u;
        if (out_overflow) *out_overflow = 0u;
        return true;
    }

    /* Next check the per-batch L1 snapshot (fallback path if persistent L2 alloc was skipped). */
    if (batch_.cached_radix_gen == cur_gen && cur_gen != 0u &&
        batch_.cached_radix_as == as_nr &&
        batch_.cached_radix_arena_wraps == prof_totals_.arena_wraps &&
        batch_.cached_radix_l1.size() == VULKEND_BDA_HASH_SLOTS) {
        std::memcpy(slots, batch_.cached_radix_l1.data(), l1_bytes);
        if (fault_fb_words) fault_fb_words[6] = 1u;
        if (out_overflow) *out_overflow = 0u;
        return true;
    }

    if (fault_fb_words) fault_fb_words[6] = 1u;

    /* Try building a persistent cross-batch L1+L2 snapshot using pooled 2 MiB host-coherent BDA slabs. */
    if (has_bda_ && cur_gen != 0u) {
        auto ops = make_gpu_pt_ops();
        const uint64_t safe_margin = static_cast<uint64_t>(max_inflight_) + 2u;
        for (auto it = retired_radix_snapshots_.begin(); it != retired_radix_snapshots_.end(); ) {
            if (batch_seq_ > it->last_use_batch_seq + safe_margin) {
                for (auto &slab : it->l2_slabs) {
                    free_radix_l2_slabs_.push_back(slab);
                }
                it->l2_slabs.clear();
                it = retired_radix_snapshots_.erase(it);
            } else {
                ++it;
            }
        }
        /* Keep free-list bounded (at most 16 slabs = 32 MiB). */
        while (free_radix_l2_slabs_.size() > 16u) {
            auto b = free_radix_l2_slabs_.back();
            free_radix_l2_slabs_.pop_back();
            if (ops.free_buffer) ops.free_buffer(&b);
        }

        if (!persist_radix_.l2_slabs.empty()) {
            retired_radix_snapshots_.push_back(std::move(persist_radix_));
        }
        persist_radix_ = PersistentRadixSnapshot{};

        PersistentRadixSnapshot next{};
        next.as_nr = as_nr;
        next.bda_gen = cur_gen;
        next.last_use_batch_seq = batch_seq_;
        next.l1.resize(VULKEND_BDA_HASH_SLOTS);

        /* Monotonically sub-allocate L2 pages from a single shared 2 MiB active slab
         * across cur_gen bumps so lazy UMA backfill does not trigger a fresh 2 MiB
         * amdgpu_bo_alloc on every generation bump (v233). Only full slabs are rolled
         * into next.l2_slabs and retired once batch_seq_ passes safe_margin. */
        static constexpr size_t kSlabBytes = 2u * 1024u * 1024u;
        struct SlabAllocCtx {
            PersistentRadixSnapshot *snap;
            vulkend::runtime::GpuPtBuffer *active_slab;
            size_t *active_off;
            uint64_t *active_last_use;
            uint64_t batch_seq;
            std::vector<vulkend::runtime::GpuPtBuffer> *free_slabs;
            vulkend::runtime::GpuPtBufferOps *ops;
        } sctx{&next, &radix_active_slab_, &radix_active_slab_off_,
               &radix_active_slab_last_use_seq_, batch_seq_, &free_radix_l2_slabs_, &ops};
        auto slab_alloc_cb = [](void *user, size_t bytes, void **out_cpu, uint64_t *out_bda) -> bool {
            auto *c = static_cast<SlabAllocCtx *>(user);
            const size_t aligned = (bytes + 63u) & ~static_cast<size_t>(63u);
            if (c->active_slab->size == 0u ||
                *c->active_off + aligned > c->active_slab->size) {
                if (c->active_slab->size > 0u) {
                    /* Transfer full slab to next.l2_slabs so it stays alive until
                     * next (and every earlier snapshot that sub-allocated from it)
                     * passes safe_margin. */
                    c->snap->l2_slabs.push_back(*c->active_slab);
                    *c->active_slab = {};
                    *c->active_off = 0u;
                }
                vulkend::runtime::GpuPtBuffer buf{};
                if (!c->free_slabs->empty() && c->free_slabs->back().size >= aligned) {
                    buf = c->free_slabs->back();
                    c->free_slabs->pop_back();
                } else {
                    const size_t alloc_sz = std::max(kSlabBytes, aligned);
                    if (!c->ops->alloc_coherent_bda ||
                        !c->ops->alloc_coherent_bda(alloc_sz, &buf)) {
                        return false;
                    }
                }
                *c->active_slab = buf;
                *c->active_off = 0u;
                *c->active_last_use = c->batch_seq;
            }
            *out_cpu = static_cast<uint8_t *>(c->active_slab->mapped) + *c->active_off;
            *out_bda = c->active_slab->bda + static_cast<uint64_t>(*c->active_off);
            *c->active_off += aligned;
            *c->active_last_use = std::max(*c->active_last_use, c->batch_seq);
            c->snap->uses_active_slab = true;
            return true;
        };

        overflow = 0u;
        (void)vulkend_mem_bda_fill_radix_l1(mem_, as_nr, next.l1.data(), VULKEND_BDA_HASH_SLOTS,
                                            slab_alloc_cb, &sctx, nullptr, &overflow);
        if (overflow == 0u) {
            std::memcpy(slots, next.l1.data(), l1_bytes);
            persist_radix_ = std::move(next);
            if (out_overflow) *out_overflow = 0u;
            return true;
        }
        /* Retire any rolled-over slabs safely (they may still hold live earlier snapshots). */
        if (!next.l2_slabs.empty()) {
            next.last_use_batch_seq = std::max(batch_seq_, radix_active_slab_last_use_seq_);
            retired_radix_snapshots_.push_back(std::move(next));
        }
    }

    struct L2AllocCtx {
        VulkanRuntime *rt;
        vulkend_stats_t *stats;
    } ctx{this, stats};
    auto alloc_cb = [](void *user, size_t bytes, void **out_cpu, uint64_t *out_bda) -> bool {
        auto *c = static_cast<L2AllocCtx *>(user);
        ArenaAllocation a{};
        if (!c->rt->arena_alloc(bytes, 64u, &a, c->stats) || !a.cpu_ptr || a.bda == 0ULL) {
            return false;
        }
        *out_cpu = a.cpu_ptr;
        *out_bda = a.bda;
        return true;
    };
    overflow = 0u;
    const uint64_t wraps_before = prof_totals_.arena_wraps;
    batch_.cached_radix_l1.resize(VULKEND_BDA_HASH_SLOTS);
    (void)vulkend_mem_bda_fill_radix_l1(mem_, as_nr, batch_.cached_radix_l1.data(), VULKEND_BDA_HASH_SLOTS,
                                        alloc_cb, &ctx, nullptr, &overflow);
    std::memcpy(slots, batch_.cached_radix_l1.data(), l1_bytes);
    if (overflow == 0u && cur_gen != 0u && prof_totals_.arena_wraps == wraps_before) {
        batch_.cached_radix_as = as_nr;
        batch_.cached_radix_gen = cur_gen;
        batch_.cached_radix_arena_wraps = wraps_before;
    } else {
        batch_.cached_radix_gen = 0u;
    }
    if (out_overflow) *out_overflow = overflow;
    return overflow == 0u;
}

void VulkanRuntime::stage_indirect_bda_ptrs(uint32_t as_nr, std::vector<BatchedSsbo> *ssbos,
                                            vulkend_stats_t *stats, uint32_t max_hops,
                                            const uint32_t *fau_words, uint32_t fau_count,
                                            const std::vector<ArenaAllocation> *extra_roots,
                                            bool allow_rw) {
    if (!has_bda_ || !ssbos || max_hops == 0u) return;
    constexpr size_t kMaxScanBytesPerBuf = 16384u;
    const uint32_t kMaxDiscoveredPages = allow_rw ? 8192u : 4096u;
    const uint32_t kMaxContigRunPages = allow_rw ? 4096u : 256u; /* Up to 16 MiB (compute) / 1 MiB (gfx) per buffer */
    uint32_t discovered = 0u;

    const bool relaxed_fast = (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED);
    const uint64_t arena_lo = arena_.slab_bda;
    const uint64_t arena_hi = (arena_.slab_bda != 0ULL) ? (arena_.slab_bda + arena_.capacity) : 0ULL;

    auto try_stage_cand = [&](uint64_t cand) {
        if (discovered >= kMaxDiscoveredPages) return;
        if (cand < 0x10000ULL || cand >= (1ULL << 48)) return;
        const uint64_t page_va = cand & ~0xFFFULL;
        if (relaxed_fast) {
            uint32_t base_perms = 0u;
            size_t mapped_bytes = 0u;
            const size_t max_bytes = static_cast<size_t>(kMaxContigRunPages) * 4096u;
            if (flat_desc_resolver_.resolve_mapped_va_span(
                    as_nr, page_va, max_bytes, VULKEND_ACCESS_READ, allow_rw,
                    &base_perms, nullptr, &mapped_bytes) &&
                mapped_bytes >= 4096u) {
                const bool is_rw = allow_rw && ((base_perms & VULKEND_ACCESS_WRITE) != 0u);
                const uint32_t total_pages = static_cast<uint32_t>(mapped_bytes >> 12);
                uint32_t scanned = 0u;
                while (scanned < total_pages && discovered < kMaxDiscoveredPages) {
                    const uint64_t cur_va = page_va + static_cast<uint64_t>(scanned) * 4096ULL;
                    const size_t rem_bytes = static_cast<size_t>(total_pages - scanned) * 4096u;
                    const size_t uma_reg = vulkend_mem_bda_probe_run(
                        mem_, as_nr, cur_va, rem_bytes, VULKEND_ACCESS_READ,
                        arena_lo, arena_hi, nullptr);
                    if (uma_reg >= 4096u) {
                        if (is_rw) {
                            record_uma_write_range_locked(as_nr, cur_va, uma_reg);
                            batch_.has_pending_compute_writes = true;
                        }
                        scanned += static_cast<uint32_t>(uma_reg >> 12);
                        continue;
                    }
                    uint64_t existing = 0ULL;
                    if (vulkend_mem_bda_probe(mem_, as_nr, cur_va, VULKEND_ACCESS_READ, &existing) &&
                        existing != 0ULL) {
                        ++scanned;
                        continue;
                    }
                    const uint32_t budget =
                        std::min<uint32_t>(total_pages - scanned, kMaxDiscoveredPages - discovered);
                    if (budget == 0u) break;
                    const size_t run_bytes = static_cast<size_t>(budget) * 4096u;
                    if (is_rw) {
                        (void)stage_bda_pages_rw(as_nr, cur_va, run_bytes, ssbos, stats);
                    } else {
                        (void)stage_bda_pages_ro(as_nr, cur_va, run_bytes, stats);
                    }
                    discovered += budget;
                    scanned += budget;
                }
                return;
            }
        }
        vulkend_page_info_t pi{};
        if (!vulkend_mem_probe_page(mem_, as_nr, page_va, &pi) ||
            (pi.perm_flags & VULKEND_ACCESS_READ) == 0u) {
            return;
        }
        const bool is_rw = allow_rw && ((pi.perm_flags & VULKEND_ACCESS_WRITE) != 0u);
        uint32_t scanned = 0u;
        while (scanned < kMaxContigRunPages && discovered < kMaxDiscoveredPages) {
            const uint64_t cur_va = page_va + static_cast<uint64_t>(scanned) * 4096ULL;
            vulkend_page_info_t pic{};
            if (!vulkend_mem_probe_page(mem_, as_nr, cur_va, &pic) ||
                (pic.perm_flags & VULKEND_ACCESS_READ) == 0u ||
                (allow_rw && (((pic.perm_flags & VULKEND_ACCESS_WRITE) != 0u) != is_rw))) {
                break;
            }
            uint64_t existing = 0ULL;
            if (vulkend_mem_bda_probe(mem_, as_nr, cur_va, VULKEND_ACCESS_READ, &existing) && existing != 0ULL) {
                if (is_rw &&
                    !(arena_.slab_bda != 0 && existing >= arena_.slab_bda &&
                      existing < arena_.slab_bda + arena_.capacity)) {
                    record_uma_write_range_locked(as_nr, cur_va, 4096u);
                    batch_.has_pending_compute_writes = true;
                }
                ++scanned;
                continue;
            }
            uint32_t run_pages = 1u;
            while (scanned + run_pages < kMaxContigRunPages &&
                   discovered + run_pages < kMaxDiscoveredPages) {
                const uint64_t next_va = cur_va + static_cast<uint64_t>(run_pages) * 4096ULL;
                uint64_t ex2 = 0ULL;
                if (vulkend_mem_bda_probe(mem_, as_nr, next_va, VULKEND_ACCESS_READ, &ex2) && ex2 != 0ULL) break;
                vulkend_page_info_t pi2{};
                if (!vulkend_mem_probe_page(mem_, as_nr, next_va, &pi2)) break;
                if ((pi2.perm_flags & VULKEND_ACCESS_READ) == 0u) break;
                if (allow_rw && (((pi2.perm_flags & VULKEND_ACCESS_WRITE) != 0u) != is_rw)) break;
                ++run_pages;
            }
            const size_t run_bytes = static_cast<size_t>(run_pages) * 4096u;
            if (is_rw) {
                (void)stage_bda_pages_rw(as_nr, cur_va, run_bytes, ssbos, stats);
            } else {
                (void)stage_bda_pages_ro(as_nr, cur_va, run_bytes, stats);
            }
            discovered += run_pages;
            scanned += run_pages;
        }
    };

    if (fau_words && fau_count >= 2u) {
        for (uint32_t i = 0u; i + 1u < fau_count && discovered < kMaxDiscoveredPages; ++i) {
            uint64_t cand = static_cast<uint64_t>(fau_words[i]) |
                            (static_cast<uint64_t>(fau_words[i + 1u]) << 32);
            try_stage_cand(cand);
        }
    }

    if (extra_roots) {
        for (const auto &root : *extra_roots) {
            if (discovered >= kMaxDiscoveredPages) break;
            const void *cpu = root.cpu_ptr;
            const size_t sz = std::min<size_t>(static_cast<size_t>(root.size), kMaxScanBytesPerBuf);
            if (!cpu || sz < 8u) continue;
            const auto *w32 = static_cast<const uint32_t *>(cpu);
            const size_t nw = sz / 4u;
            for (size_t w = 0u; w + 1u < nw && discovered < kMaxDiscoveredPages; ++w) {
                uint64_t cand = static_cast<uint64_t>(w32[w]) |
                                (static_cast<uint64_t>(w32[w + 1u]) << 32);
                try_stage_cand(cand);
            }
        }
    }

    size_t scan_start = 0u;
    for (uint32_t hop = 0u; hop < max_hops && scan_start < ssbos->size() && discovered < kMaxDiscoveredPages; ++hop) {
        const size_t scan_end = ssbos->size();
        for (size_t bi = scan_start; bi < scan_end && discovered < kMaxDiscoveredPages; ++bi) {
            const void *cpu = (*ssbos)[bi].alloc.cpu_ptr;
            const size_t sz = std::min<size_t>((*ssbos)[bi].size_bytes, kMaxScanBytesPerBuf);
            if (!cpu || sz < 8u) continue;
            const auto *w32 = static_cast<const uint32_t *>(cpu);
            const size_t nw = sz / 4u;
            for (size_t w = 0u; w + 1u < nw && discovered < kMaxDiscoveredPages; ++w) {
                uint64_t cand = static_cast<uint64_t>(w32[w]) |
                                (static_cast<uint64_t>(w32[w + 1u]) << 32);
                try_stage_cand(cand);
            }
        }
        scan_start = scan_end;
    }
}

bool VulkanRuntime::try_import_host_buffer(void *host_ptr, size_t size,
                                           VkBuffer *out_buf, VkDeviceMemory *out_mem,
                                           VkDeviceSize *out_offset,
                                           bool require_coherent,
                                           const char **out_fail_step,
                                           VkResult *out_fail_rc,
                                           uint32_t *out_mem_type,
                                           VkDeviceSize *out_mem_size) const {
    auto fail = [&](const char *step, VkResult rc) {
        if (out_fail_step) *out_fail_step = step;
        if (out_fail_rc) *out_fail_rc = rc;
        return false;
    };
    if (!has_ext_mem_host_ || !vk_.get_mem_host_ptr_props || !host_ptr || size == 0) {
        return fail("precondition", VK_ERROR_FEATURE_NOT_PRESENT);
    }
    VkDeviceSize align = min_imported_host_align_ ? min_imported_host_align_ : 4096u;
    uintptr_t raw_addr = reinterpret_cast<uintptr_t>(host_ptr);
    uintptr_t aligned_addr = raw_addr & ~(static_cast<uintptr_t>(align) - 1u);
    VkDeviceSize sub_off = static_cast<VkDeviceSize>(raw_addr - aligned_addr);
    VkDeviceSize aligned_size = align_up(static_cast<size_t>(sub_off + size), static_cast<size_t>(align));

    VkExternalMemoryBufferCreateInfo ext_bci{};
    ext_bci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_bci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    uint32_t slab_qfs[2] = {queue_family_, xfer_queue_family_};
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &ext_bci;
    bci.size = aligned_size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                (has_bda_ ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) : 0u);
    if (xfer_queue_ != VK_NULL_HANDLE && xfer_queue_family_ != UINT32_MAX &&
        xfer_queue_family_ != queue_family_) {
        bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bci.queueFamilyIndexCount = 2u;
        bci.pQueueFamilyIndices = slab_qfs;
    } else {
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    VkBuffer buf = VK_NULL_HANDLE;
    VkResult vr = vk_.create_buffer(device_, &bci, nullptr, &buf);
    if (vr != VK_SUCCESS) {
        return fail("vkCreateBuffer", vr);
    }

    VkMemoryRequirements mem_req{};
    vk_.get_buf_mem_req(device_, buf, &mem_req);

    VkMemoryHostPointerPropertiesEXT hp_props{};
    hp_props.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    void *aligned_ptr = reinterpret_cast<void *>(aligned_addr);
    vr = vk_.get_mem_host_ptr_props(device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                    aligned_ptr, &hp_props);
    if (vr != VK_SUCCESS) {
        vk_.destroy_buffer(device_, buf, nullptr);
        return fail("vkGetMemoryHostPointerPropertiesEXT", vr);
    }

    uint32_t type_bits = mem_req.memoryTypeBits & hp_props.memoryTypeBits;
    uint32_t mem_type = find_mem_type(
        type_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_type == UINT32_MAX && !require_coherent) {
        mem_type = find_mem_type(type_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (mem_type == UINT32_MAX) {
        vk_.destroy_buffer(device_, buf, nullptr);
        return fail(require_coherent ? "find_mem_type(coherent)" : "find_mem_type(host_visible)", VK_ERROR_FEATURE_NOT_PRESENT);
    }

    VkMemoryAllocateFlagsInfo maf{};
    maf.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    maf.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkImportMemoryHostPointerInfoEXT imp{};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    imp.pNext = has_bda_ ? &maf : nullptr;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = aligned_ptr;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imp;
    mai.allocationSize = std::max<VkDeviceSize>(aligned_size, mem_req.size);
    mai.memoryTypeIndex = mem_type;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    vr = vk_.alloc_mem(device_, &mai, nullptr, &mem);
    if (vr != VK_SUCCESS) {
        vk_.destroy_buffer(device_, buf, nullptr);
        return fail("vkAllocateMemory", vr);
    }
    vr = vk_.bind_buf_mem(device_, buf, mem, 0);
    if (vr != VK_SUCCESS) {
        vk_.free_mem(device_, mem, nullptr);
        vk_.destroy_buffer(device_, buf, nullptr);
        return fail("vkBindBufferMemory", vr);
    }

    *out_buf = buf;
    *out_mem = mem;
    *out_offset = sub_off;
    if (out_mem_type) *out_mem_type = mem_type;
    if (out_mem_size) *out_mem_size = mai.allocationSize;
    return true;
}

bool VulkanRuntime::try_import_dmabuf_buffer(int dmabuf_fd, size_t size,
                                             VkBuffer *out_buf, VkDeviceMemory *out_mem,
                                             bool require_coherent,
                                             const char **out_fail_step,
                                             VkResult *out_fail_rc,
                                             uint32_t *out_mem_type,
                                             VkDeviceSize *out_mem_size,
                                             bool *out_dedicated) const {
    auto fail = [&](const char *step, VkResult rc, bool close_fd) {
        if (close_fd && dmabuf_fd >= 0) ::close(dmabuf_fd);
        if (out_fail_step) *out_fail_step = step;
        if (out_fail_rc) *out_fail_rc = rc;
        return false;
    };
    if (!has_ext_mem_fd_ || !has_ext_mem_dmabuf_ || dmabuf_fd < 0 || size == 0u) {
        return fail("dmabuf_precondition", VK_ERROR_FEATURE_NOT_PRESENT, true);
    }

    VkExternalMemoryBufferCreateInfo ext_bci{};
    ext_bci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_bci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

    uint32_t slab_qfs[2] = {queue_family_, xfer_queue_family_};
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &ext_bci;
    bci.size = static_cast<VkDeviceSize>(size);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                (has_bda_ ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) : 0u);
    if (xfer_queue_ != VK_NULL_HANDLE && xfer_queue_family_ != UINT32_MAX &&
        xfer_queue_family_ != queue_family_) {
        bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bci.queueFamilyIndexCount = 2u;
        bci.pQueueFamilyIndices = slab_qfs;
    } else {
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    VkBuffer buf = VK_NULL_HANDLE;
    VkResult vr = vk_.create_buffer(device_, &bci, nullptr, &buf);
    if (vr != VK_SUCCESS) {
        return fail("dmabuf_vkCreateBuffer", vr, true);
    }

    VkMemoryRequirements mem_req{};
    vk_.get_buf_mem_req(device_, buf, &mem_req);

    uint32_t type_bits = mem_req.memoryTypeBits;
    if (vk_.get_memory_fd_props) {
        VkMemoryFdPropertiesKHR fd_props{};
        fd_props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
        vr = vk_.get_memory_fd_props(device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                                     dmabuf_fd, &fd_props);
        if (vr != VK_SUCCESS) {
            vk_.destroy_buffer(device_, buf, nullptr);
            return fail("vkGetMemoryFdPropertiesKHR", vr, true);
        }
        type_bits &= fd_props.memoryTypeBits;
    }

    uint32_t mem_type = find_mem_type(
        type_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_type == UINT32_MAX && !require_coherent) {
        mem_type = find_mem_type(type_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (mem_type == UINT32_MAX && !require_coherent) {
        mem_type = find_mem_type(type_bits, 0u);
    }
    if (mem_type == UINT32_MAX) {
        vk_.destroy_buffer(device_, buf, nullptr);
        return fail("dmabuf_find_mem_type", VK_ERROR_FEATURE_NOT_PRESENT, true);
    }

    VkMemoryAllocateFlagsInfo maf{};
    maf.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    maf.pNext = nullptr;
    maf.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkImportMemoryFdInfoKHR imp{};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
    imp.pNext = has_bda_ ? static_cast<const void *>(&maf) : nullptr;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    imp.fd = dmabuf_fd;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imp;
    mai.allocationSize = std::max<VkDeviceSize>(static_cast<VkDeviceSize>(size), mem_req.size);
    mai.memoryTypeIndex = mem_type;

    /* v146 P3.2 hygiene: Only attempt non-dedicated import when VULKEND_LINEAR_UMA_RT=1
     * needs linear resident VkImages to alias this slab; otherwise preserve dedicated
     * dma-buf import directly (matching v142 RADV/amdgpu behavior).
     * Per Vulkan spec, vkAllocateMemory only consumes dmabuf_fd on VK_SUCCESS. */
    bool used_dedicated = false;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    vr = VK_ERROR_UNKNOWN;
    if (env_.linear_uma_rt) {
        vr = vk_.alloc_mem(device_, &mai, nullptr, &mem);
    }
    if (vr != VK_SUCCESS) {
        VkMemoryDedicatedAllocateInfo ded{};
        ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        ded.buffer = buf;
        maf.pNext = &ded;
        imp.pNext = has_bda_ ? static_cast<const void *>(&maf) : static_cast<const void *>(&ded);
        vr = vk_.alloc_mem(device_, &mai, nullptr, &mem);
        if (vr != VK_SUCCESS) {
            vk_.destroy_buffer(device_, buf, nullptr);
            return fail("dmabuf_vkAllocateMemory", vr, true);
        }
        used_dedicated = true;
    }
    /* Per Vulkan spec, vkAllocateMemory takes ownership of dmabuf_fd on success. */
    vr = vk_.bind_buf_mem(device_, buf, mem, 0);
    if (vr != VK_SUCCESS) {
        vk_.free_mem(device_, mem, nullptr);
        vk_.destroy_buffer(device_, buf, nullptr);
        return fail("dmabuf_vkBindBufferMemory", vr, false);
    }

    *out_buf = buf;
    *out_mem = mem;
    if (out_mem_type) *out_mem_type = mem_type;
    if (out_mem_size) *out_mem_size = mai.allocationSize;
    if (out_dedicated) *out_dedicated = used_dedicated;
    return true;
}

bool VulkanRuntime::collect_compute_overlapping_surfaces_locked(
    const vulkend::gpu::DecodedComputeJob &job,
    ComputeOverlapInfo *out) const {
    if (!out) return false;
    *out = ComputeOverlapInfo{};
    auto add_unique_key = [&](const ResidentSurfaceKey &k) {
        if (std::find(out->keys.begin(), out->keys.end(), k) == out->keys.end()) {
            out->keys.push_back(k);
        }
    };
    auto record_range_overlaps = [&](uint64_t va, uint64_t sz, bool *hit_flag) {
        if (va == 0u || sz == 0u) return;
        const uint64_t end = (UINT64_MAX - va < sz) ? UINT64_MAX : (va + sz);
        for (const auto &kv : resident_surfaces_) {
            const auto &e = kv.second;
            if (!e.dirty_on_gpu || e.key.as_nr != job.as_nr) continue;
            const uint64_t s_lo = e.key.guest_va;
            const uint64_t s_sz = e.byte_size ? static_cast<uint64_t>(e.byte_size) : 4096ULL;
            const uint64_t s_hi = (UINT64_MAX - s_lo < s_sz) ? UINT64_MAX : (s_lo + s_sz);
            if (va < s_hi && end > s_lo) {
                add_unique_key(e.key);
                if (hit_flag) *hit_flag = true;
            }
        }
    };
    for (const auto &tbl : job.srt_tables) {
        for (const auto &buf : tbl.buffers) {
            record_range_overlaps(buf.address, buf.size_bytes, &out->hit_ssbo);
        }
        for (const auto &td : tbl.textures) {
            if (td.plane_va == 0u) {
                out->overlap_all = true;
                out->hit_unres = true;
                continue;
            }
            const uint64_t tsz = td.row_stride
                                     ? (static_cast<uint64_t>(td.row_stride) * std::max(1u, td.height))
                                     : (static_cast<uint64_t>(std::max(1u, td.width)) *
                                        std::max(1u, td.height) * std::max(1u, td.bpp));
            record_range_overlaps(td.plane_va, tsz ? tsz : 4096ULL, &out->hit_tex);
            for (const auto &em : td.extra_mips) {
                if (em.plane_va == 0u) {
                    out->overlap_all = true;
                    out->hit_unres = true;
                    continue;
                }
                const uint64_t esz = em.row_stride
                                         ? (static_cast<uint64_t>(em.row_stride) * std::max(1u, em.height))
                                         : (static_cast<uint64_t>(std::max(1u, em.width)) *
                                            std::max(1u, em.height) * std::max(1u, td.bpp));
                record_range_overlaps(em.plane_va, esz ? esz : 4096ULL, &out->hit_tex);
            }
        }
    }
    for (uint32_t w = 0; w + 1u < job.fau.word_count; ++w) {
        const uint64_t cand = static_cast<uint64_t>(job.fau.words[w]) |
                              (static_cast<uint64_t>(job.fau.words[w + 1u]) << 32);
        if (cand >= 0x10000ULL && cand < (1ULL << 48)) {
            record_range_overlaps(cand, 65536ULL, &out->hit_fau);
        }
    }
    return out->overlap_all || !out->keys.empty();
}

bool VulkanRuntime::exec_compute(const vulkend::gpu::DecodedComputeJob &job_in,
                                 vulkend_stats_t *stats,
                                 vulkend_fault_cb_t fault_cb,
                                 void *fault_user) {
    vulkend::runtime::ScopedFlatDescResolver flat_scope(
        panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED ? &flat_desc_resolver_ : nullptr);
    const uint64_t t_comp0_us = tracing_enabled() ? trace_now_us() : 0ULL;
    last_compute_reject_reason_ = nullptr;
    if (device_lost_.load(std::memory_order_acquire)) {
        last_compute_reject_reason_ = "device_lost";
        return false;
    }
    vulkend::gpu::DecodedComputeJob job = job_in;
    /* Pre-execute optional VULKEND_STAGE_PILOT (SRT -> FAU) shader before main compute stage. */
    if (job.has_pilot) {
        vulkend_shader_request_t preq{};
        preq.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        preq.gpu_arch = job.gpu_arch;
        preq.stage = VULKEND_STAGE_PILOT;
        preq.code = job.pilot_spd.code.data();
        preq.code_bytes = job.pilot_spd.code.size();
        preq.code_hash = job.pilot_spd.code_hash;
        preq.workgroup_size[0] = 1u;
        preq.workgroup_size[1] = 1u;
        preq.workgroup_size[2] = 1u;
        preq.fau_word_count = job.fau.word_count;
        preq.wls_size_bytes = job.tsd.wls_size_bytes;
        preq.tls_size_bytes = job.tsd.tls_size_bytes;
        preq.max_srt_tables = static_cast<uint32_t>(job.srt_tables.size());
        preq.enable_bda_xlate_hook = has_bda_;
        preq.descriptor_layout = vulkend_default_descriptor_layout();

        CachedComputePso pso_pilot{};
        bool pilot_illegal = false;
        if (shader_cache_.get_or_create_compute(&preq, 0x50494C4F54ULL, &pso_pilot, stats, &pilot_illegal)) {
            std::lock_guard<std::mutex> plk(exec_mu_);
            if (batch_.cmd != VK_NULL_HANDLE) {
                flush_batch_locked(stats);
            }
            if (ensure_batch_open_locked()) {
                constexpr size_t kPilotBdaHashTableBytes =
                    VULKEND_BDA_BASE_SLOTS * sizeof(vulkend_bda_hash_slot_t);
                ArenaAllocation pfau{}, pfault{}, pwls{}, ptls{}, pbda_radix{};
                size_t fau_bytes = std::max<size_t>(std::max<uint32_t>(job.fau.word_count, 64u) * 4u, 256u);
                size_t wls_bytes = std::max<size_t>(job.tsd.wls_size_bytes, 64u);
                size_t tls_bytes = std::max<size_t>(job.tsd.tls_size_bytes, 64u);
                if (arena_alloc(fau_bytes, 64u, &pfau, stats) &&
                    arena_alloc(sizeof(FaultFeedbackHeader), 64u, &pfault, stats) &&
                    arena_alloc(wls_bytes, 64u, &pwls, stats) &&
                    arena_alloc(tls_bytes, 64u, &ptls, stats) &&
                    arena_alloc(kPilotBdaHashTableBytes, 64u, &pbda_radix, stats)) {
                    std::memset(pfau.cpu_ptr, 0, pfau.size);
                    if (job.fau.word_count > 0) {
                        std::memcpy(pfau.cpu_ptr, job.fau.words, job.fau.word_count * sizeof(uint32_t));
                    }
                    std::memset(pfault.cpu_ptr, 0, sizeof(FaultFeedbackHeader));
                    std::memset(pwls.cpu_ptr, 0, pwls.size);
                    std::memset(ptls.cpu_ptr, 0, ptls.size);

                    /* Stage any SRT buffers into the arena and register them for BDA loads. */
                    std::vector<ArenaAllocation> pilot_ssbos;
                    for (const auto &tbl : job.srt_tables) {
                        for (const auto &buf : tbl.buffers) {
                            if (pilot_ssbos.size() >= kMaxSrtSsboBindings) break;
                            if (buf.address == 0 || (buf.address >> 48) != 0ULL || buf.size_bytes == 0) continue;
                            ArenaAllocation salloc{};
                            if (!arena_alloc(static_cast<size_t>(buf.size_bytes), 64u, &salloc, stats)) {
                                break;
                            }
                            if (!vulkend_mem_read(mem_, job.as_nr, buf.address, salloc.cpu_ptr,
                                                  static_cast<size_t>(buf.size_bytes),
                                                  VULKEND_ACCESS_READ).ok) {
                                break;
                            }
                            if (has_bda_ && salloc.bda != 0) {
                                if (std::find(batch_.bda_as_nrs.begin(), batch_.bda_as_nrs.end(), job.as_nr) == batch_.bda_as_nrs.end()) {
                                    batch_.bda_as_nrs.push_back(job.as_nr);
                                }
                                vulkend_mem_bda_register(mem_, job.as_nr, buf.address,
                                                         static_cast<size_t>(buf.size_bytes),
                                                         salloc.bda,
                                                         VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
                            }
                            pilot_ssbos.push_back(salloc);
                        }
                    }

                    uint32_t pbda_overflow = 0u;
                    (void)fill_bda_radix_table(
                        job.as_nr,
                        static_cast<vulkend_bda_hash_slot_t *>(pbda_radix.cpu_ptr),
                        static_cast<uint32_t *>(pfault.cpu_ptr),
                        stats, &pbda_overflow);
                    if (pbda_overflow > 0u) {
                        vulkend::gpu::raise_fault(mem_, fault_cb, fault_user,
                                                  VULKEND_FAULT_DATA_INVALID,
                                                  VULKEND_FAULT_ACCESS_READ,
                                                  job.as_nr, 3, 0, 0, 0,
                                                  "BDA hash table overflow in compute pilot");
                        last_compute_reject_reason_ = "pilot_bda_overflow";
                        return false;
                    }
                    fill_srt_directory(
                        static_cast<vulkend_bda_hash_slot_t *>(pbda_radix.cpu_ptr) + VULKEND_SRT_DIR_OFFSET,
                        job.srt_tables);

                    VkDescriptorSetLayout layouts[3] = {set0_layout_, set1_layout_, set3_layout_};
                    VkDescriptorSet sets[3] = {};
                    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                    ds_ai.descriptorPool = frame_slots_[active_slot_].desc_pool;
                    ds_ai.descriptorSetCount = 3;
                    ds_ai.pSetLayouts = layouts;
                    if (vk_.alloc_desc_sets(device_, &ds_ai, sets) == VK_SUCCESS) {
                        std::vector<VkDescriptorBufferInfo> bis;
                        std::vector<VkWriteDescriptorSet> ws;
                        bis.reserve(7u + kMaxSrtSsboBindings);
                        ws.reserve(7u + kMaxSrtSsboBindings);
                        auto pw = [&](VkDescriptorSet ds, uint32_t b, const ArenaAllocation &a) {
                            bis.push_back({a.buffer, a.offset, a.size});
                            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                            w.dstSet = ds;
                            w.dstBinding = b;
                            w.descriptorCount = 1;
                            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                            w.pBufferInfo = &bis.back();
                            ws.push_back(w);
                        };
                        pw(sets[0], 0, pfau);
                        pw(sets[0], 1, pfault);
                        pw(sets[0], 2, pwls);
                        pw(sets[0], 14, pbda_radix);
                        pw(sets[0], 15, pfault);
                        for (uint32_t i = 0; i < kMaxSrtSsboBindings; ++i) {
                            const ArenaAllocation &a = (i < pilot_ssbos.size()) ? pilot_ssbos[i] : pfau;
                            pw(sets[1], i, a);
                        }
                        pw(sets[2], 8, pwls);
                        pw(sets[2], 9, ptls);
                        vk_.update_desc_sets(device_, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
                        vk_.cmd_bind_pipeline(batch_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso_pilot.pipeline);
                        vk_.cmd_bind_desc_sets(batch_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute_layout_,
                                               0, 2, sets, 0, nullptr);
                        vk_.cmd_bind_desc_sets(batch_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute_layout_,
                                               3, 1, &sets[2], 0, nullptr);
                        vk_.cmd_dispatch(batch_.cmd, 1u, 1u, 1u);
                        batch_.fault_checks.push_back(
                            BatchedFaultCheck{job.as_nr, pfault, fault_cb, fault_user, job.spd.code_hash});
                        batch_.kick_count++;
                        bool ok = flush_batch_locked(stats);
                        if (stats) stats->pilot_shader_runs++;
                        if (!ok) {
                            last_compute_reject_reason_ = "pilot_flush_failed";
                            return false;
                        }
                        uint32_t out_words = std::min<uint32_t>(
                            static_cast<uint32_t>(pfau.size / sizeof(uint32_t)),
                            vulkend::gpu::kMaxFauWords);
                        std::memcpy(job.fau.words, pfau.cpu_ptr, out_words * sizeof(uint32_t));
                        job.fau.word_count = std::max(job.fau.word_count, out_words);
                    }
                }
            }
        }
    }
    /* Workstream B: Selective compute coherency guard. Only flush dirty resident surfaces
     * when the compute job's SRDT buffers, SRDT textures, or FAU 48-bit VA pointers
     * overlap a dirty surface (or reference an unresolved/indirect texture plane). */
    std::unique_lock<std::mutex> lock(exec_mu_, std::defer_lock);
    lock_exec_disarmed(lock);
    if (has_dirty_resident_surfaces_locked()) {
        ComputeOverlapInfo ovlp{};
        if (collect_compute_overlapping_surfaces_locked(job, &ovlp)) {
            prof_totals_.compute_flush_overlap++;
            if (ovlp.hit_ssbo) prof_totals_.comp_ovlp_ssbo++;
            if (ovlp.hit_tex) prof_totals_.comp_ovlp_tex++;
            if (ovlp.hit_fau) prof_totals_.comp_ovlp_fau++;
            if (ovlp.hit_unres) prof_totals_.comp_ovlp_unres++;
            std::vector<ResidentSurfaceKey> cand_keys;
            if (ovlp.overlap_all) {
                for (const auto &kv : resident_surfaces_) {
                    if (kv.second.dirty_on_gpu) {
                        cand_keys.push_back(kv.first);
                        prof_totals_.comp_ovlp_surfs++;
                    }
                }
            } else {
                cand_keys = ovlp.keys;
                prof_totals_.comp_ovlp_surfs += ovlp.keys.size();
            }
            std::vector<ResidentSurfaceKey> remaining_keys;
            const bool did_g2g = try_g2g_sync_overlapping_surfaces_locked(
                cand_keys, &remaining_keys, stats);
            if (!did_g2g || !remaining_keys.empty()) {
                const std::vector<ResidentSurfaceKey> *sel_keys =
                    (!did_g2g && ovlp.overlap_all) ? nullptr : &remaining_keys;
                if (!flush_batch_locked(stats, /*flush_surfaces=*/true, /*wait_gpu=*/true, sel_keys, FlushReason::kCompute)) {
                    last_compute_reject_reason_ = "surface_overlap_flush_failed";
                    return false;
                }
            }
        } else {
            /* Compute shaders (such as PanVK AFBC blit/resolve kernels) may chase AFBC surface
             * addresses indirectly through UBO/SSBO descriptors not visible to static FAU/SRDT
             * overlap scanning. Always flush dirty resident AFBC surfaces in the same AS. */
            std::vector<ResidentSurfaceKey> dirty_afbc_keys;
            for (const auto &kv : resident_surfaces_) {
                const auto &e = kv.second;
                if (!e.dirty_on_gpu || e.key.as_nr != job.as_nr) continue;
                if (e.key.block_format == static_cast<uint32_t>(VULKEND_BLOCK_AFBC) ||
                    e.key.block_format == static_cast<uint32_t>(VULKEND_BLOCK_AFBC_TILED)) {
                    dirty_afbc_keys.push_back(kv.first);
                }
            }
            if (!dirty_afbc_keys.empty()) {
                prof_totals_.compute_flush_overlap++;
                prof_totals_.comp_ovlp_surfs += dirty_afbc_keys.size();
                if (!flush_batch_locked(stats, /*flush_surfaces=*/true, /*wait_gpu=*/true,
                                        &dirty_afbc_keys, FlushReason::kCompute)) {
                    last_compute_reject_reason_ = "afbc_compute_flush_failed";
                    return false;
                }
            } else {
                prof_totals_.compute_flush_skipped++;
            }
        }
    }

    auto build_dispatch_ctx = [&]() {
        vulkend_dispatch_ctx_t dctx{};
        dctx.as_nr = job.as_nr;
        dctx.gpu_arch = job.gpu_arch;
        std::memcpy(dctx.wg_count, job.wg_count, sizeof(dctx.wg_count));
        std::memcpy(dctx.wg_size, job.wg_size, sizeof(dctx.wg_size));
        dctx.code = job.spd.code.data();
        dctx.code_bytes = job.spd.code.size();
        dctx.code_hash = job.spd.code_hash;
        dctx.shader_va = job.spd.binary_va;
        dctx.fau_words = job.fau.words;
        dctx.fau_word_count = job.fau.word_count;
        dctx.wls_size_bytes = job.tsd.wls_size_bytes;
        dctx.tls_size_bytes = job.tsd.tls_size_bytes;
        dctx.wls_base_va = job.tsd.wls_alloc_va;
        dctx.tls_base_va = job.tsd.tls_alloc_va;
        dctx.srt_va = job.srdt_va;
        dctx.srt_count = (job.srdt_va != 0ULL && job.srt_tables.empty())
                             ? 1u
                             : static_cast<uint32_t>(job.srt_tables.size());
        dctx.mem = mem_;
        for (const auto &tbl : job.srt_tables) {
            for (const auto &buf : tbl.buffers) {
                if (dctx.ssbo_count >= 16u) break;
                if (buf.address == 0 || (buf.address >> 48) != 0ULL || buf.size_bytes == 0) continue;
                dctx.ssbo_vas[dctx.ssbo_count] = buf.address;
                dctx.ssbo_sizes[dctx.ssbo_count] = buf.size_bytes;
                dctx.ssbo_count++;
            }
        }
        return dctx;
    };

    if (cfg_.mode == VULKEND_MODE_NTERP_ONLY) {
        vulkend_dispatch_ctx_t dctx = build_dispatch_ctx();
        for (const auto &prov : shader_cache_.providers()) {
            if (prov.ops.execute_direct) {
                return prov.ops.execute_direct(prov.ctx, &dctx) == 0;
            }
        }
        return false;
    }

    const uint64_t total_compute_threads =
        static_cast<uint64_t>(std::max<uint32_t>(job.wg_count[0], 1u)) *
        static_cast<uint64_t>(std::max<uint32_t>(job.wg_count[1], 1u)) *
        static_cast<uint64_t>(std::max<uint32_t>(job.wg_count[2], 1u)) *
        static_cast<uint64_t>(std::max<uint32_t>(job.wg_size[0], 1u)) *
        static_cast<uint64_t>(std::max<uint32_t>(job.wg_size[1], 1u)) *
        static_cast<uint64_t>(std::max<uint32_t>(job.wg_size[2], 1u));
    const bool do_lockstep =
        (cfg_.mode == VULKEND_MODE_LOCKSTEP_DIFF) &&
        (env_.lockstep_max_compute_threads == 0u ||
         total_compute_threads <= env_.lockstep_max_compute_threads);
    if (cfg_.mode == VULKEND_MODE_LOCKSTEP_DIFF && !do_lockstep && env_.exec_debug >= 2) {
        std::fprintf(stderr,
                     "[vulkend:lockstep] SKIP compute shader=0x%llx threads=%llu cap=%llu\n",
                     static_cast<unsigned long long>(job.spd.binary_va),
                     static_cast<unsigned long long>(total_compute_threads),
                     static_cast<unsigned long long>(env_.lockstep_max_compute_threads));
    }
    vulkend_dispatch_ctx_t lockstep_ctx{};
    std::vector<std::vector<uint8_t>> lockstep_initial;
    struct LockstepBdaRange {
        uint64_t guest_va = 0;
        size_t size_bytes = 0;
        std::vector<uint8_t> initial;
    };
    std::vector<LockstepBdaRange> lockstep_bda_ranges;
    if (do_lockstep) {
        if (!flush_batch_locked(stats)) { last_compute_reject_reason_ = "lockstep_pre_flush_failed"; return false; }
        lockstep_ctx = build_dispatch_ctx();
        lockstep_initial.resize(lockstep_ctx.ssbo_count);
        for (uint32_t i = 0; i < lockstep_ctx.ssbo_count; ++i) {
            lockstep_initial[i].resize(lockstep_ctx.ssbo_sizes[i]);
            if (!vulkend_mem_read(mem_, job.as_nr, lockstep_ctx.ssbo_vas[i],
                                  lockstep_initial[i].data(), lockstep_ctx.ssbo_sizes[i],
                                  VULKEND_ACCESS_READ).ok) {
                last_compute_reject_reason_ = "lockstep_initial_read_failed";
                return false;
            }
        }
    }

    vulkend_shader_request_t req{};
    req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    req.gpu_arch = job.gpu_arch;
    req.stage = VULKEND_STAGE_COMPUTE;
    req.code = job.spd.code.data();
    req.code_bytes = job.spd.code.size();
    req.code_hash = job.spd.code_hash;
    req.spd_preload_mask = job.spd.preload_mask;
    req.spd_ftz_mode = static_cast<uint8_t>(job.spd.ftz_mode & 3u);
    req.spd_suppress_nan = job.spd.suppress_nan;
    req.spd_suppress_inf = job.spd.suppress_inf;
    req.compute_vertex_stage = (job.spd.stage == 3u);
    std::memcpy(req.workgroup_size, job.wg_size, sizeof(req.workgroup_size));
    const uint32_t compute_meta_off =
        (job.spd.binary_va != 0ULL) ? std::max<uint32_t>(job.fau.word_count, 16u) : 0u;
    req.fau_word_count = job.fau.word_count;
    req.idvs_meta_fau_offset_words = compute_meta_off;
    req.wls_size_bytes = job.tsd.wls_size_bytes;
    req.tls_size_bytes = job.tsd.tls_size_bytes;
    req.max_srt_tables = static_cast<uint32_t>(job.srt_tables.size());
    bool has_compute_tex_or_samp = false;
    for (const auto &tbl : job.srt_tables) {
        if (!tbl.textures.empty() || !tbl.samplers.empty()) {
            has_compute_tex_or_samp = true;
            break;
        }
    }
    const bool allow_fb_cs = env_.allow_nterp_fallback;
    bool use_gpu_desc_walk = false;
    if (env_.fast_uma_desc && env_.persistent_gpu_pt && has_bda_ &&
        !do_lockstep && !allow_fb_cs &&
        job.srdt_va != 0ULL && gpu_pt_scratch_.valid() &&
        job.as_nr < kMaxGpuPtAs && gpu_pts_[job.as_nr] && gpu_pts_[job.as_nr]->initialized()) {
        uint64_t srdt_pt_bda = 0ULL;
        size_t srdt_pt_bytes = 0u;
        const uint64_t srdt_pg = job.srdt_va & ~0xFFFULL;
        if (gpu_pts_[job.as_nr]->lookup_contig_run(srdt_pg, srdt_pg + 4096ULL, VULKEND_ACCESS_READ, &srdt_pt_bda, &srdt_pt_bytes) && srdt_pt_bytes >= 4096u) {
            use_gpu_desc_walk = true;
        }
    }
    req.enable_bda_xlate_hook = has_bda_;
    const bool mmu_relaxed = (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED);
    req.enable_gpu_desc_walk = use_gpu_desc_walk && !mmu_relaxed;
    req.enable_bda_tlb = has_bda_ && env_.bda_tlb;
    req.enable_bda_tlb_subgroup = has_bda_ && env_.bda_tlb && host_bda_tlb_subgroup_ok_;
    req.mmu_mode_relaxed = mmu_relaxed;
    req.descriptor_layout = vulkend_default_descriptor_layout();

    CachedComputePso pso{};
    bool illegal_enc = false;
    uint64_t state_hash = static_cast<uint64_t>(job.gpu_arch) ^
                          (static_cast<uint64_t>(job.fau.word_count) << 16) ^
                          ((use_gpu_desc_walk && !mmu_relaxed) ? 0x517CC1B727220A95ULL : 0ULL) ^
                          (mmu_relaxed ? 0xA54FF53A5F1D36F1ULL : 0ULL) ^
                          (req.compute_vertex_stage ? 0xD6E8FEB86659FD93ULL : 0ULL) ^
                          (static_cast<uint64_t>(req.spd_preload_mask & 0xFFFFu) * 0x94D049BB133111EBULL) ^
                          ((static_cast<uint64_t>(req.spd_ftz_mode & 3u) |
                            (req.spd_suppress_nan ? 4ULL : 0ULL) |
                            (req.spd_suppress_inf ? 8ULL : 0ULL)) * 0x2545F4914F6CDD1DULL) ^
                          (static_cast<uint64_t>(job.wg_size[0]) * 0x9E3779B97F4A7C15ULL) ^
                          (static_cast<uint64_t>(job.wg_size[1]) * 0xBF58476D1CE4E5B9ULL) ^
                          (static_cast<uint64_t>(job.wg_size[2]) * 0x94D049BB133111EBULL);
    /* v224 P8.3: Dispatch-time ST_CVT specialization constants (SpecId 10/11/12).
     * Collect unique (unpack_mode, bpp) across all non-attr SRT textures in this
     * compute dispatch so Mesa NIR constant-folds away unused packing pipelines and
     * store loops before LLVM lowering without introducing any CFG switches. */
    static const bool s_spec_st_cvt = []() {
        const char *e = std::getenv("VULKEND_SPEC_ST_CVT");
        return !e || std::atoi(e) != 0;
    }();
    uint32_t spec_data[3] = {0xFFFFFFFFu, 0u, 0xFFFFFFFFu};
    VkSpecializationMapEntry spec_entries[3] = {
        {10u, 0u, sizeof(uint32_t)},
        {11u, sizeof(uint32_t), sizeof(uint32_t)},
        {12u, 2u * sizeof(uint32_t), sizeof(uint32_t)},
    };
    VkSpecializationInfo spec_info{};
    const VkSpecializationInfo *spec_info_ptr = nullptr;
    if (s_spec_st_cvt && !job.srt_tables.empty()) {
        uint32_t pmode_mask = 0u;
        uint32_t single_bpp = 0u;
        bool bpp_mixed = false;
        uint32_t single_pmode = 0xFFFFFFFFu;
        bool pmode_mixed = false;
        size_t tex_count = 0u;
        for (const auto &tbl : job.srt_tables) {
            for (const auto &td : tbl.textures) {
                if (td.is_attr || td.plane_va == 0ULL || td.surface_bytes == 0ULL) continue;
                const uint32_t pm = vulkend::gpu::compute_tex_unpack_mode(td);
                const uint32_t bp = td.bpp;
                if (bp == 0u || bp > 16u || pm > 15u) {
                    pmode_mask = 0xFFFFFFFFu;
                    bpp_mixed = true;
                    pmode_mixed = true;
                    break;
                }
                pmode_mask |= (1u << pm);
                if (tex_count == 0u) {
                    single_bpp = bp;
                    single_pmode = pm;
                } else {
                    if (bp != single_bpp) bpp_mixed = true;
                    if (pm != single_pmode) pmode_mixed = true;
                }
                tex_count++;
            }
            if (pmode_mask == 0xFFFFFFFFu) break;
        }
        if (tex_count > 0u && pmode_mask != 0xFFFFFFFFu) {
            spec_data[0] = pmode_mask;
            spec_data[1] = bpp_mixed ? 0u : single_bpp;
            spec_data[2] = pmode_mixed ? 0xFFFFFFFFu : single_pmode;
            spec_info.mapEntryCount = 3u;
            spec_info.pMapEntries = spec_entries;
            spec_info.dataSize = sizeof(spec_data);
            spec_info.pData = spec_data;
            spec_info_ptr = &spec_info;
            state_hash ^= (static_cast<uint64_t>(spec_data[0]) * 0x9E3779B97F4A7C15ULL) ^
                          (static_cast<uint64_t>(spec_data[1]) * 0xBF58476D1CE4E5B9ULL) ^
                          (static_cast<uint64_t>(spec_data[2]) * 0x94D049BB133111EBULL) ^
                          0x5350454353544356ULL;
        }
    }
    if (!shader_cache_.get_or_create_compute(&req, state_hash, &pso, stats, &illegal_enc, spec_info_ptr)) {
        if (env_.exec_debug > 0) {
            std::fprintf(stderr, "[vulkend] COMPUTE_PSO_FAIL shader=0x%llx insns=%zu illegal_enc=%d\n",
                         (unsigned long long)job.spd.binary_va, job.spd.code.size() / 8u, (int)illegal_enc);
        }
        if (illegal_enc) {
            vulkend::gpu::raise_fault(mem_, fault_cb, fault_user,
                                      VULKEND_FAULT_INSTR_INVALID_ENC,
                                      VULKEND_FAULT_ACCESS_EXEC, job.as_nr, 3,
                                      job.spd.binary_va, 0, 0,
                                      "Illegal Valhall instruction encoding");
        }
        last_compute_reject_reason_ = "compute_pso_failed";
        return false;
    }

    /* Flush if batch descriptor budget is nearly full or transient arena headroom is insufficient
     * for this compute job's FAU/WLS/TLS/BDA + unaliased SRT SSBO staging allocations. */
    const bool use_async = (cfg_.enable_async_batching && !cfg_.force_sync_per_kick);
    size_t estimated_arena_need = 1024u * 1024u;
    estimated_arena_need += static_cast<size_t>(job.fau.word_count) * 4u + sizeof(FaultFeedbackHeader);
    if (pso.uses_wls || do_lockstep || env_.strict_emu) {
        estimated_arena_need += std::max<size_t>(job.tsd.wls_size_bytes, 64u);
    }
    if (pso.uses_tls || do_lockstep || env_.strict_emu) {
        estimated_arena_need += std::max<size_t>(job.tsd.tls_size_bytes, 64u);
    }
    if (!use_gpu_desc_walk) {
        size_t ssbo_count = 0u;
        for (const auto &tbl : job.srt_tables) {
            for (const auto &buf : tbl.buffers) {
                if (ssbo_count >= kMaxSrtSsboBindings) break;
                if (buf.address == 0 || (buf.address >> 48) != 0ULL || buf.size_bytes == 0) continue;
                ++ssbo_count;
                bool already_batched = false;
                for (const auto &existing : batch_.ssbos) {
                    if (existing.as_nr == job.as_nr &&
                        existing.guest_va == buf.address &&
                        existing.size_bytes == static_cast<size_t>(buf.size_bytes)) {
                        already_batched = true;
                        break;
                    }
                }
                if (!already_batched) {
                    const uint64_t p_lo = buf.address & ~0xFFFULL;
                    const uint64_t p_hi = (buf.address + static_cast<uint64_t>(buf.size_bytes) + 0xFFFULL) & ~0xFFFULL;
                    estimated_arena_need += static_cast<size_t>(p_hi - p_lo) + 64u;
                }
            }
        }
    }
    const size_t min_headroom = std::min<size_t>(32u * 1024u * 1024u, static_cast<size_t>(arena_.capacity) / 4u);
    const size_t required_headroom = std::max(min_headroom, estimated_arena_need);
    if (!arena_.pending.empty()) {
        if (max_inflight_ > 1u && !reclaim_completed_slots_locked(stats)) {
            return false;
        }
        arena_reclaim_completed(stats);
    }
    bool has_live_arena = false;
    size_t live_start = 0u;
    for (const auto &pb : arena_.pending) {
        if (pb.has_allocs) {
            has_live_arena = true;
            live_start = static_cast<size_t>(pb.start_offset);
            break;
        }
    }
    if (!has_live_arena && arena_.batch_has_allocs) {
        has_live_arena = true;
        live_start = static_cast<size_t>(arena_.batch_start_offset);
    }
    bool arena_low = false;
    if (has_live_arena) {
        const size_t cap = static_cast<size_t>(arena_.capacity);
        const size_t head = static_cast<size_t>(arena_.head);
        if (!arena_.wrapped) {
            const size_t tail_free = (cap > head) ? (cap - head) : 0u;
            const bool can_wrap = (required_headroom < live_start);
            arena_low = (tail_free < required_headroom) && !can_wrap;
        } else {
            const size_t wrap_free = (live_start > head) ? (live_start - head) : 0u;
            arena_low = (wrap_free < required_headroom);
        }
    }
    if ((use_async && batch_.kick_count >= 64u) || arena_low) {
        if (!flush_batch_locked(stats, /*flush_surfaces=*/!env_.lazy_d2h, /*wait_gpu=*/true, nullptr, FlushReason::kArenaFull)) {
            last_compute_reject_reason_ = "flush_arena_full";
            return false;
        }
        if (arena_low && !arena_.pending.empty()) {
            if (max_inflight_ > 1u && !wait_all_slots_locked(stats)) return false;
            arena_reclaim_completed(stats);
        }
    }

    if (!ensure_batch_open_locked()) return false;
    if (batch_had_lazy_sync_) {
        prof_totals_.coalesced_submits++;
        batch_had_lazy_sync_ = false;
    }
    close_active_render_pass_locked(batch_.cmd);

    /* Stage FAU, Fault Feedback SSBO, WLS/TLS, and BDA hash table (+ optional Tex/Samp dirs) into Arena */
    const size_t kBdaHashTableBytes =
        use_gpu_desc_walk
            ? (has_compute_tex_or_samp
                   ? (static_cast<size_t>(VULKEND_COMPACT_TEX_SAMP_SLOTS) * sizeof(vulkend_bda_hash_slot_t))
                   : 64u)
            : ((has_compute_tex_or_samp ? VULKEND_BDA_TOTAL_SLOTS : VULKEND_BDA_BASE_SLOTS) *
               sizeof(vulkend_bda_hash_slot_t));
    ArenaAllocation fau_alloc{};
    ArenaAllocation fault_alloc{};
    ArenaAllocation wls_alloc{};
    ArenaAllocation tls_alloc{};
    ArenaAllocation bda_radix_alloc{};
    const size_t fau_words_alloc =
        (compute_meta_off != 0u) ? static_cast<size_t>(compute_meta_off + 4u) : static_cast<size_t>(job.fau.word_count);
    const bool need_wls = pso.uses_wls || do_lockstep || env_.strict_emu;
    const bool need_tls = pso.uses_tls || do_lockstep || env_.strict_emu;
    if (!arena_alloc(std::max<size_t>(fau_words_alloc * 4u, 64u), 64u, &fau_alloc, stats) ||
        !arena_alloc(sizeof(FaultFeedbackHeader), 64u, &fault_alloc, stats) ||
        (need_wls && !arena_alloc(std::max<size_t>(job.tsd.wls_size_bytes, 64u), 64u, &wls_alloc, stats)) ||
        (need_tls && !arena_alloc(std::max<size_t>(job.tsd.tls_size_bytes, 64u), 64u, &tls_alloc, stats))) {
        last_compute_reject_reason_ = "arena_alloc_fau_wls_tls_failed";
        return false;
    }
    if ((!need_wls || !need_tls) && dummy_scratch_buf_ == VK_NULL_HANDLE) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = 64u;
        bci.usage = static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) |
                    (has_bda_ ? static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) : 0u);
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vk_.create_buffer(device_, &bci, nullptr, &dummy_scratch_buf_) == VK_SUCCESS) {
            VkMemoryRequirements mr{};
            vk_.get_buf_mem_req(device_, dummy_scratch_buf_, &mr);
            const uint32_t mti = find_mem_type(
                mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
            afi.flags = has_bda_ ? static_cast<VkMemoryAllocateFlags>(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT) : 0u;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.pNext = has_bda_ ? &afi : nullptr;
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex = mti;
            if (mti != UINT32_MAX && vk_.alloc_mem(device_, &mai, nullptr, &dummy_scratch_mem_) == VK_SUCCESS &&
                vk_.bind_buf_mem(device_, dummy_scratch_buf_, dummy_scratch_mem_, 0) == VK_SUCCESS) {
                void *mp = nullptr;
                if (vk_.map_mem(device_, dummy_scratch_mem_, 0, 64u, 0, &mp) == VK_SUCCESS && mp) {
                    std::memset(mp, 0, 64u);
                    vk_.unmap_mem(device_, dummy_scratch_mem_);
                }
                if (has_bda_ && vk_.get_buf_bda) {
                    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
                    bdai.buffer = dummy_scratch_buf_;
                    dummy_scratch_bda_ = vk_.get_buf_bda(device_, &bdai);
                }
            } else {
                vk_.destroy_buffer(device_, dummy_scratch_buf_, nullptr);
                dummy_scratch_buf_ = VK_NULL_HANDLE;
            }
        }
    }
    if (!need_wls) {
        if (dummy_scratch_buf_ != VK_NULL_HANDLE) {
            wls_alloc.buffer = dummy_scratch_buf_;
            wls_alloc.offset = 0u;
            wls_alloc.size = 64u;
            wls_alloc.bda = dummy_scratch_bda_;
        } else {
            wls_alloc = fau_alloc;
        }
    }
    if (!need_tls) {
        if (dummy_scratch_buf_ != VK_NULL_HANDLE) {
            tls_alloc.buffer = dummy_scratch_buf_;
            tls_alloc.offset = 0u;
            tls_alloc.size = 64u;
            tls_alloc.bda = dummy_scratch_bda_;
        } else {
            tls_alloc = fau_alloc;
        }
    }

    if (job.fau.word_count > 0) {
        std::memcpy(fau_alloc.cpu_ptr, job.fau.words, job.fau.word_count * sizeof(uint32_t));
    } else {
        std::memset(fau_alloc.cpu_ptr, 0, fau_alloc.size);
    }
    if (compute_meta_off != 0u) {
        auto *fw = static_cast<uint32_t *>(fau_alloc.cpu_ptr);
        fw[compute_meta_off + 0u] = 0u;
        fw[compute_meta_off + 1u] = 0u;
        fw[compute_meta_off + 2u] = static_cast<uint32_t>(job.spd.binary_va & 0xFFFFFFFFULL);
        fw[compute_meta_off + 3u] = static_cast<uint32_t>(job.spd.binary_va >> 32);
    }
    std::memset(fault_alloc.cpu_ptr, 0, sizeof(FaultFeedbackHeader));
    if ((do_lockstep || env_.strict_emu) && need_wls && wls_alloc.cpu_ptr) {
        std::memset(wls_alloc.cpu_ptr, 0, wls_alloc.size);
    }
    if ((do_lockstep || env_.strict_emu) && need_tls && tls_alloc.cpu_ptr) {
        std::memset(tls_alloc.cpu_ptr, 0, tls_alloc.size);
    }

    /* Gather SRT SSBO buffers: try Path A (VK_EXT_external_memory_host zero-copy import)
     * when non-batched and guest pages are contiguous, otherwise Path B (FrameArena shadow). */
    struct ImportedHostBuf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
    };
    std::vector<ImportedHostBuf> imported_bufs;
    auto record_bda_as = [&](uint32_t as_nr) {
        if (std::find(batch_.bda_as_nrs.begin(), batch_.bda_as_nrs.end(), as_nr) == batch_.bda_as_nrs.end()) {
            batch_.bda_as_nrs.push_back(as_nr);
        }
    };
    record_bda_as(job.as_nr);
    auto destroy_imported = [&]() {
        for (auto &ib : imported_bufs) {
            if (ib.buf != VK_NULL_HANDLE) vk_.destroy_buffer(device_, ib.buf, nullptr);
            if (ib.mem != VK_NULL_HANDLE) vk_.free_mem(device_, ib.mem, nullptr);
        }
        imported_bufs.clear();
    };

    std::vector<ArenaAllocation> kick_ssbos;
    if (!use_gpu_desc_walk) {
    /* v236 S4C.3a: Wire FlatDescBindingCache in relaxed mode for repeated compute SRDTs.
     * Keyed by (as_nr, shader_addr, valid buffer (va, size) hash) and validated against
     * flat_desc_resolver_.as_gen_[as_nr] inside lookup_desc_binding_copy(). */
    bool flat_bind_cache_eligible = false;
    bool flat_bind_cache_hit = false;
    vulkend::runtime::FlatDescBindKey flat_bind_key{};
    vulkend::runtime::FlatDescBindEntry flat_bind_build{};
    bool flat_bind_all_flat = true;
    if (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED && env_.uma_zerocopy &&
        !do_lockstep && !env_.allow_nterp_fallback && batch_.ssbos.empty()) {
        uint64_t h = 0xCBF29CE484222325ULL ^ (static_cast<uint64_t>(job.as_nr) * 0x9E3779B97F4A7C15ULL);
        uint64_t first_va = 0ULL;
        size_t n_valid = 0u;
        for (const auto &tbl : job.srt_tables) {
            for (const auto &buf : tbl.buffers) {
                if (n_valid >= kMaxSrtSsboBindings) break;
                if (buf.address == 0 || (buf.address >> 48) != 0ULL || buf.size_bytes == 0) continue;
                if (first_va == 0ULL) first_va = buf.address;
                h ^= buf.address; h *= 0x100000001B3ULL;
                h ^= static_cast<uint64_t>(buf.size_bytes); h *= 0x100000001B3ULL;
                ++n_valid;
            }
        }
        if (n_valid > 0u) {
            flat_bind_cache_eligible = true;
            flat_bind_key.pipeline_layout_hash = job.spd.binary_va ^ (static_cast<uint64_t>(n_valid) << 48);
            flat_bind_key.srdt_bo_id = first_va;
            flat_bind_key.srdt_bo_gen = static_cast<uint64_t>(job.as_nr);
            flat_bind_key.surface_gen_hash = h;
            vulkend::runtime::FlatDescBindEntry cached{};
            if (flat_desc_resolver_.lookup_desc_binding_copy(job.as_nr, flat_bind_key, &cached) &&
                cached.buffer_infos.size() == n_valid) {
                flat_bind_cache_hit = true;
                size_t bi = 0u;
                for (const auto &tbl : job.srt_tables) {
                    for (const auto &buf : tbl.buffers) {
                        if (kick_ssbos.size() >= kMaxSrtSsboBindings || bi >= cached.buffer_infos.size()) break;
                        if (buf.address == 0 || (buf.address >> 48) != 0ULL || buf.size_bytes == 0) continue;
                        ArenaAllocation found{};
                        found.buffer = cached.buffer_infos[bi].buffer;
                        found.offset = cached.buffer_infos[bi].offset;
                        found.size = cached.buffer_infos[bi].range;
                        found.bda = cached.bdas[bi];
                        found.cpu_ptr = cached.host_ptrs[bi];
                        vulkend_mem_bda_register(mem_, job.as_nr, buf.address,
                                                 static_cast<size_t>(buf.size_bytes),
                                                 found.bda,
                                                 VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
                        record_uma_write_range_locked(job.as_nr, buf.address, static_cast<size_t>(buf.size_bytes));
                        prof_totals_.relaxed_flat_desc_hits++;
                        if (stats) stats->ext_mem_host_imports++;
                        kick_ssbos.push_back(found);
                        ++bi;
                    }
                }
            } else {
                flat_bind_build.key = flat_bind_key;
                flat_bind_build.buffer_infos.reserve(n_valid);
                flat_bind_build.bdas.reserve(n_valid);
                flat_bind_build.host_ptrs.reserve(n_valid);
            }
        }
    }
    if (!flat_bind_cache_hit) {
    for (const auto &tbl : job.srt_tables) {
        for (const auto &buf : tbl.buffers) {
            if (kick_ssbos.size() >= kMaxSrtSsboBindings) break;
            if (buf.address == 0 || (buf.address >> 48) != 0ULL || buf.size_bytes == 0) continue;

            ArenaAllocation found{};
            bool aliased = false;
            for (const auto &existing : batch_.ssbos) {
                if (existing.as_nr == job.as_nr &&
                    existing.guest_va == buf.address &&
                    existing.size_bytes == static_cast<size_t>(buf.size_bytes)) {
                    found = existing.alloc;
                    aliased = true;
                    break;
                }
            }

            const bool allow_fb = env_.allow_nterp_fallback;
            /* Sprint 3 S3.1: Relaxed MMU direct FlatDescriptorResolver O(1)/O(log N) SSBO binding. */
            if (!aliased && panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED &&
                env_.uma_zerocopy && !do_lockstep && !allow_fb) {
                vulkend::runtime::FlatBufferBinding fbind{};
                if (flat_desc_resolver_.resolve_buffer_info(
                        job.as_nr, buf.address, static_cast<size_t>(buf.size_bytes),
                        VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, &fbind)) {
                    found.buffer = fbind.desc_info.buffer;
                    found.offset = fbind.desc_info.offset;
                    found.size = fbind.desc_info.range;
                    found.cpu_ptr = fbind.host_ptr;
                    found.bda = fbind.vk_bda;
                    vulkend_mem_bda_register(mem_, job.as_nr, buf.address,
                                             static_cast<size_t>(buf.size_bytes),
                                             found.bda,
                                             VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
                    record_uma_write_range_locked(job.as_nr, buf.address, static_cast<size_t>(buf.size_bytes));
                    prof_totals_.relaxed_flat_desc_hits++;
                    aliased = true;
                    if (stats) stats->ext_mem_host_imports++;
                    if (flat_bind_cache_eligible) {
                        flat_bind_build.buffer_infos.push_back(fbind.desc_info);
                        flat_bind_build.bdas.push_back(fbind.vk_bda);
                        flat_bind_build.host_ptrs.push_back(fbind.host_ptr);
                    }
                } else {
                    flat_bind_all_flat = false;
                }
            } else if (flat_bind_cache_eligible) {
                flat_bind_all_flat = false;
            }
            /* Phase 1 (v127): Persistent GPU PT fast-path for UMA SSBOs (zero guest MMU walk). */
            if (!aliased && env_.persistent_gpu_pt && env_.uma_zerocopy &&
                !imported_slabs_.empty() && !do_lockstep && !allow_fb &&
                job.as_nr < kMaxGpuPtAs && gpu_pts_[job.as_nr] && gpu_pts_[job.as_nr]->initialized()) {
                const uint64_t p_lo = buf.address & ~0xFFFULL;
                const uint64_t p_hi = (buf.address + static_cast<uint64_t>(buf.size_bytes) + 0xFFFULL) & ~0xFFFULL;
                uint64_t pt_bda = 0ULL;
                size_t pt_bytes = 0u;
                if (p_hi > p_lo &&
                    gpu_pts_[job.as_nr]->lookup_contig_run(
                        p_lo, p_hi, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, &pt_bda, &pt_bytes) &&
                    pt_bytes >= static_cast<size_t>(p_hi - p_lo)) {
                    const uint64_t exact_bda = pt_bda + (buf.address & 0xFFFULL);
                    VkBuffer uma_buf = VK_NULL_HANDLE;
                    VkDeviceSize uma_off = 0;
                    void *hptr = nullptr;
                    if (resolve_uma_bda_to_buffer(exact_bda, static_cast<size_t>(buf.size_bytes),
                                                  &uma_buf, &uma_off, &hptr, /*for_ssbo=*/true)) {
                        found.buffer = uma_buf;
                        found.offset = uma_off;
                        found.size = static_cast<VkDeviceSize>(buf.size_bytes);
                        found.cpu_ptr = hptr;
                        found.bda = exact_bda;
                        vulkend_mem_bda_register(mem_, job.as_nr, buf.address,
                                                 static_cast<size_t>(buf.size_bytes),
                                                 found.bda,
                                                 VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
                        record_uma_write_range_locked(job.as_nr, buf.address, static_cast<size_t>(buf.size_bytes));
                        prof_totals_.gpu_pt_ssbo_hits++;
                        aliased = true;
                        if (stats) stats->ext_mem_host_imports++;
                    }
                }
            }
            /* Phase 7E: Direct UMA slab SSBO binding (works in async batches for compute->gfx zero-copy). */
            if (!aliased && env_.uma_zerocopy && !imported_slabs_.empty() && !do_lockstep && !allow_fb) {
                void *hptr = nullptr;
                VkBuffer uma_buf = VK_NULL_HANDLE;
                VkDeviceSize uma_off = 0;
                if (vulkend_mem_try_contiguous_host_ptr(
                        mem_, job.as_nr, buf.address, static_cast<size_t>(buf.size_bytes),
                        VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, &hptr) &&
                    resolve_uma_buffer(hptr, static_cast<size_t>(buf.size_bytes), &uma_buf, &uma_off, /*for_ssbo=*/true)) {
                    found.buffer = uma_buf;
                    found.offset = uma_off;
                    found.size = static_cast<VkDeviceSize>(buf.size_bytes);
                    found.cpu_ptr = hptr;
                    uint64_t uma_bda = 0;
                    if (resolve_uma_bda(hptr, &uma_bda) && uma_bda != 0) {
                        found.bda = uma_bda;
                        vulkend_mem_bda_register(mem_, job.as_nr, buf.address,
                                                 static_cast<size_t>(buf.size_bytes),
                                                 found.bda,
                                                 VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
                    }
                    record_uma_write_range_locked(job.as_nr, buf.address, static_cast<size_t>(buf.size_bytes));
                    aliased = true;
                    if (stats) stats->ext_mem_host_imports++;
                }
            }
            if (!aliased && !use_async && !do_lockstep && !allow_fb && has_ext_mem_host_) {
                void *hptr = nullptr;
                if (vulkend_mem_try_contiguous_host_ptr(
                        mem_, job.as_nr, buf.address, static_cast<size_t>(buf.size_bytes),
                        VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, &hptr)) {
                    VkBuffer ibuf = VK_NULL_HANDLE;
                    VkDeviceMemory imem = VK_NULL_HANDLE;
                    VkDeviceSize ioff = 0;
                    if (try_import_host_buffer(hptr, static_cast<size_t>(buf.size_bytes),
                                               &ibuf, &imem, &ioff)) {
                        imported_bufs.push_back({ibuf, imem});
                        found.buffer = ibuf;
                        found.offset = ioff;
                        found.size = static_cast<VkDeviceSize>(buf.size_bytes);
                        found.cpu_ptr = hptr;
                        if (has_bda_ && vk_.get_buf_bda) {
                            VkBufferDeviceAddressInfo bda_i{};
                            bda_i.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                            bda_i.buffer = ibuf;
                            found.bda = vk_.get_buf_bda(device_, &bda_i) + ioff;
                            if (found.bda != 0) {
                                vulkend_mem_bda_register(mem_, job.as_nr, buf.address,
                                                         static_cast<size_t>(buf.size_bytes),
                                                         found.bda,
                                                         VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
                            }
                        }
                        aliased = true;
                        if (stats) stats->ext_mem_host_imports++;
                    }
                }
            }

            if (!aliased) {
                const uint64_t page_base = buf.address & ~0xFFFULL;
                const uint64_t page_end = (buf.address + buf.size_bytes + 0xFFFULL) & ~0xFFFULL;
                const size_t page_len = static_cast<size_t>(page_end - page_base);
                const size_t sub_off = static_cast<size_t>(buf.address - page_base);
                ArenaAllocation page_alloc{};
                if (!arena_alloc(page_len, 64u, &page_alloc, stats)) {
                    std::fprintf(stderr, "[vulkend] COMPUTE_SSBO_ARENA_FAIL va=0x%llx sz=%zu page_len=%zu head=%llu cap=%llu batch_start=%llu batch_has=%d wrapped=%d\n",
                                 (unsigned long long)buf.address, static_cast<size_t>(buf.size_bytes), page_len,
                                 (unsigned long long)arena_.head, (unsigned long long)arena_.capacity,
                                 (unsigned long long)arena_.batch_start_offset, (int)arena_.batch_has_allocs,
                                 (int)arena_.wrapped);
                    destroy_imported();
                    last_compute_reject_reason_ = "ssbo_arena_alloc_failed";
                    return false;
                }
                if (!vulkend_mem_read(mem_, job.as_nr, page_base, page_alloc.cpu_ptr,
                                      page_len, VULKEND_ACCESS_READ).ok) {
                    if (env_.exec_debug > 0)
                        std::fprintf(stderr, "[vulkend] COMPUTE_SSBO_READ_FAIL va=0x%llx sz=%zu\n",
                                     (unsigned long long)buf.address, static_cast<size_t>(buf.size_bytes));
                    destroy_imported();
                    last_compute_reject_reason_ = "ssbo_read_failed";
                    return false;
                }
                if (has_bda_ && page_alloc.bda != 0) {
                    vulkend_mem_bda_register(mem_, job.as_nr, page_base, page_len,
                                             page_alloc.bda,
                                             VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
                }
                BatchedSsbo b{};
                b.as_nr = job.as_nr;
                b.guest_va = buf.address;
                b.size_bytes = static_cast<size_t>(buf.size_bytes);
                b.alloc = page_alloc;
                b.alloc.offset += sub_off;
                b.alloc.size = static_cast<VkDeviceSize>(buf.size_bytes);
                b.alloc.cpu_ptr = static_cast<uint8_t *>(page_alloc.cpu_ptr) + sub_off;
                b.alloc.bda = page_alloc.bda ? (page_alloc.bda + sub_off) : 0;
                found = b.alloc;
                batch_.ssbos.push_back(b);
            }
            kick_ssbos.push_back(found);
        }
    }
    if (flat_bind_cache_eligible && flat_bind_all_flat && !flat_bind_build.buffer_infos.empty()) {
        flat_desc_resolver_.store_desc_binding(job.as_nr, std::move(flat_bind_build));
    }
    } /* !flat_bind_cache_hit */

    /* Verify all SRT texture descriptors fall within the verified 2D single-layer BDA subset; otherwise reject cleanly. */
    for (const auto &tbl : job.srt_tables) {
        for (const auto &td : tbl.textures) {
            if (td.unsupported_tex ||
                (!td.is_synth_prim_idx && (td.plane_va == 0 || td.surface_bytes == 0))) {
                if (env_.exec_debug > 0 || env_.strict_emu) {
                    std::fprintf(stderr,
                                 "[EMU_FAIL_LOUD] [UNSUPPORTED_TEX] stage=compute table=%u entry=%u dim=%u %ux%u arr=%u d=%u mips=%u va=0x%llx fmt22=0x%x afbc=%d u_int=%d\n",
                                 td.table_idx, td.entry_idx, td.tex_dim, td.width, td.height,
                                 td.array_size, td.depth, td.mip_levels, (unsigned long long)td.plane_va,
                                 td.fmt22, td.is_afbc ? 1 : 0, td.is_u_interleaved ? 1 : 0);
                }
                destroy_imported();
                last_compute_reject_reason_ = "unsupported_tex";
                return false;
            }
            const uint32_t mali_fmt = (td.fmt22 >> 12) & 0xFFu;
            const bool is_raw = (mali_fmt <= 4u) || (mali_fmt == 8u) || (mali_fmt == 9u) || (mali_fmt == 10u);
            if (!is_raw && !td.is_attr) {
                vulkend_format_info_t fi{};
                bool fmt_ok = false;
                if (vulkend_lookup_mali_format(static_cast<uint16_t>(mali_fmt), false, &fi) == VULKEND_FAULT_NONE) {
                    switch (fi.vk_format) {
                        case VK_FORMAT_R8_UNORM:
                        case VK_FORMAT_R8G8_UNORM:
                        case VK_FORMAT_R8G8B8_UNORM:
                        case VK_FORMAT_R8G8B8A8_UNORM:
                        case VK_FORMAT_R8_UINT:
                        case VK_FORMAT_R8G8_UINT:
                        case VK_FORMAT_R8G8B8_UINT:
                        case VK_FORMAT_R8G8B8A8_UINT:
                        case VK_FORMAT_R16_UINT:
                        case VK_FORMAT_R16G16_UINT:
                        case VK_FORMAT_R16G16B16A16_UINT:
                        case VK_FORMAT_R32_UINT:
                        case VK_FORMAT_R32_SINT:
                        case VK_FORMAT_R32_SFLOAT:
                        case VK_FORMAT_R32G32_UINT:
                        case VK_FORMAT_R32G32_SINT:
                        case VK_FORMAT_R32G32_SFLOAT:
                        case VK_FORMAT_R32G32B32_UINT:
                        case VK_FORMAT_R32G32B32_SINT:
                        case VK_FORMAT_R32G32B32_SFLOAT:
                        case VK_FORMAT_R32G32B32A32_UINT:
                        case VK_FORMAT_R32G32B32A32_SINT:
                        case VK_FORMAT_R32G32B32A32_SFLOAT:
                        case VK_FORMAT_R16_SFLOAT:
                        case VK_FORMAT_R16G16_SFLOAT:
                        case VK_FORMAT_R16G16B16A16_SFLOAT:
                            fmt_ok = true;
                            break;
                        default:
                            break;
                    }
                }
                if (!fmt_ok) {
                    if (env_.exec_debug > 0) {
                        std::fprintf(stderr, "[vulkend] TEX_FMT_UNSUP mali_fmt=0x%x vk_fmt=%d fmt22=0x%x\n",
                                     mali_fmt, static_cast<int>(fi.vk_format), td.fmt22);
                    }
                    destroy_imported();
                    last_compute_reject_reason_ = "unsupported_tex_fmt";
                    return false;
                }
            }
        }
    }

    /* Stage SRT texture surfaces (all mip levels: linear, 16x16 U-interleaved, and read-only AFBC decoded to linear). */
    auto stage_compute_tex_plane = [&](uint64_t p_va, uint64_t p_surfaces_va, uint64_t p_bytes,
                                       uint32_t p_w, uint32_t p_h, uint32_t p_row_stride,
                                       uint32_t p_bpp, uint32_t p_arr, uint32_t p_levels,
                                       bool p_is_afbc, uint8_t p_sb_size, bool p_ytr, bool p_tiled_hdr,
                                       uint32_t p_afbc_plane_size, bool p_split_block) -> bool {
        if (p_va == 0 || p_bytes == 0) return true;
        if (p_is_afbc) {
            return stage_afbc_texture_plane_locked(job.as_nr, p_va, p_surfaces_va, p_bytes,
                                                   p_w, p_h, p_row_stride, p_bpp, p_arr, p_levels,
                                                   p_sb_size, p_ytr, p_tiled_hdr, stats,
                                                   p_afbc_plane_size, p_split_block);
        }
        if (!stage_bda_pages_rw(job.as_nr, p_va, static_cast<size_t>(p_bytes), &batch_.ssbos, stats)) {
            if (env_.exec_debug > 0)
                std::fprintf(stderr, "[vulkend] COMPUTE_TEX_STAGE_FAIL va=0x%llx sz=%zu\n",
                             (unsigned long long)p_va, static_cast<size_t>(p_bytes));
            return false;
        }
        return true;
    };
    for (const auto &tbl : job.srt_tables) {
        for (const auto &td : tbl.textures) {
            const uint32_t cs_afbc_layers =
                std::max(1u, td.array_size) * std::max(1u, td.depth) * (1u << (td.log2_samples & 7u));
            if (!stage_compute_tex_plane(td.plane_va, td.surfaces_va, td.surface_bytes,
                                         td.width, td.height, td.row_stride, td.bpp,
                                         cs_afbc_layers, td.mip_levels, td.is_afbc,
                                         td.afbc_sb_size, td.afbc_ytr, td.afbc_tiled_hdr,
                                         td.afbc_plane_size, td.afbc_split_block)) {
                destroy_imported();
                return false;
            }
            for (const auto &sm : td.extra_mips) {
                if (!stage_compute_tex_plane(sm.plane_va, sm.surfaces_va, sm.surface_bytes,
                                             sm.width, sm.height, sm.row_stride, td.bpp,
                                             cs_afbc_layers, td.mip_levels, sm.is_afbc,
                                             sm.afbc_sb_size, sm.afbc_ytr, sm.afbc_tiled_hdr,
                                             sm.afbc_plane_size, sm.afbc_split_block)) {
                    destroy_imported();
                    return false;
                }
            }
        }
    }

    /* Stage compute shader code + trailing rodata pages for PC-relative (FAU 0xFE/0xFF) constant reads. */
    if (has_bda_ && job.spd.binary_va != 0ULL) {
        const uint64_t base_page = job.spd.binary_va & ~0xFFFULL;
        const size_t min_span = std::max<size_t>(
            ((job.spd.binary_va - base_page) + job.spd.code.size() + 0xFFFULL) & ~0xFFFULL, 4096u);
        const size_t max_span = std::min<size_t>(std::max<size_t>(min_span + 4096u, 65536u), 262144u);
        size_t span = 0u;
        if (panthor_get_mmu_mode() != PANTHOR_MMU_MODE_RELAXED ||
            !flat_desc_resolver_.resolve_mapped_va_span(
                job.as_nr, base_page, max_span, VULKEND_ACCESS_READ, false,
                nullptr, nullptr, &span)) {
            span = 0u;
            while (span < max_span) {
                vulkend_page_info_t cpi{};
                if (!vulkend_mem_probe_page(mem_, job.as_nr, base_page + span, &cpi) ||
                    (cpi.perm_flags & VULKEND_ACCESS_READ) == 0u) {
                    break;
                }
                span += 4096u;
            }
        }
        if (span > 0u) {
            (void)stage_bda_pages_ro(job.as_nr, base_page, span, stats);
        }
    }

    /* Stage SRT descriptor table backing memory at 4KB page granularity for tbl=62 (0x3e) LD_PKA/LEA_PKA reads (DDK r54p3). */
    for (const auto &tbl : job.srt_tables) {
        if (tbl.address == 0 || tbl.size_bytes == 0 || tbl.size_bytes > 65536u) continue;
        (void)stage_bda_pages_ro(job.as_nr, tbl.address, static_cast<size_t>(tbl.size_bytes), stats);
    }

    /* Stage direct 48-bit guest VA pointers carried in compute FAU words (e.g. buffer copies, push-constant BDAs). */
    if (has_bda_ && job.fau.word_count >= 2u) {
        for (uint32_t wi = 0; wi + 1u < job.fau.word_count; ++wi) {
            const uint64_t raw = (static_cast<uint64_t>(job.fau.words[wi + 1u]) << 32) |
                                 static_cast<uint64_t>(job.fau.words[wi]);
            const uint64_t va = raw & 0x0000FFFFFFFFFFFFULL;
            if (va < 0x10000ULL) continue;
            if ((raw >> 48) != 0ULL) continue;
            const uint64_t base_page = va & ~0xFFFULL;
            vulkend_page_info_t pi{};
            if (!vulkend_mem_probe_page(mem_, job.as_nr, base_page, &pi) ||
                (pi.perm_flags & VULKEND_ACCESS_READ) == 0u) {
                continue;
            }
            auto page_already_staged = [&](uint64_t pva, uint64_t *out_skip_to = nullptr,
                                           bool *out_in_ssbos = nullptr) -> bool {
                for (const auto &existing : batch_.ssbos) {
                    if (existing.as_nr == job.as_nr) {
                        const uint64_t ex_lo = existing.guest_va & ~0xFFFULL;
                        const uint64_t ex_hi = (existing.guest_va + existing.size_bytes + 0xFFFULL) & ~0xFFFULL;
                        if (pva >= ex_lo && pva < ex_hi) {
                            if (out_skip_to) *out_skip_to = ex_hi;
                            if (out_in_ssbos) *out_in_ssbos = true;
                            return true;
                        }
                    }
                }
                uint64_t existing_bda = 0;
                if (vulkend_mem_bda_probe(mem_, job.as_nr, pva, VULKEND_ACCESS_READ, &existing_bda) && existing_bda != 0) {
                    if (out_skip_to) *out_skip_to = pva + 4096ULL;
                    if (out_in_ssbos) *out_in_ssbos = false;
                    return true;
                }
                return false;
            };
            /* Walk contiguous mapped pages with matching permissions without triggering fault callbacks.
             * Never stop when hitting an already-staged prefix/middle page: an earlier smaller dispatch
             * may have staged only part of a large staging ring buffer (e.g. DXVK 32-64 MiB upload BO). */
            const uint32_t page_perms = pi.perm_flags & (VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
            constexpr size_t kMaxFauUmaSpan = 64u * 1024u * 1024u;
            constexpr size_t kMaxFauCopySpan = 32u * 1024u * 1024u;
            /* Fast O(1)/O(log N) path: FlatDescriptorResolver (relaxed) or PersistentGpuPageTable (strict).
             * v234 S4C.1/S4C.2: Wire relaxed_fast here (previously skipped because gpu_pts_ is uninitialized
             * in relaxed mode) and use vulkend_mem_bda_probe_run() + resolve_mapped_va_span() to skip
             * already-staged multi-MiB spans in O(1) instead of 4 KiB page-by-page probing. */
            const bool relaxed_fau = (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED);
            const bool has_gpu_pt = (env_.persistent_gpu_pt && job.as_nr < kMaxGpuPtAs &&
                                     gpu_pts_[job.as_nr] && gpu_pts_[job.as_nr]->initialized());
            if ((relaxed_fau || has_gpu_pt) && env_.uma_zerocopy) {
                uint64_t cur_va = base_page;
                uint64_t end_va = base_page + kMaxFauUmaSpan;
                if (relaxed_fau) {
                    size_t mapped_span = 0u;
                    if (flat_desc_resolver_.resolve_mapped_va_span(
                            job.as_nr, base_page, kMaxFauUmaSpan, page_perms,
                            /*exact_rw_match=*/true, nullptr, nullptr, &mapped_span) &&
                        mapped_span >= 4096u) {
                        end_va = base_page + static_cast<uint64_t>(mapped_span);
                    }
                }
                const uint64_t arena_lo = arena_.slab_bda;
                const uint64_t arena_hi =
                    (arena_.slab_bda != 0ULL) ? (arena_.slab_bda + arena_.capacity) : 0ULL;
                bool used_pt = false;
                while (cur_va < end_va) {
                    uint64_t run_limit = end_va;
                    for (const auto &existing : batch_.ssbos) {
                        if (existing.as_nr == job.as_nr) {
                            const uint64_t ex_lo = existing.guest_va & ~0xFFFULL;
                            if (ex_lo > cur_va && ex_lo < run_limit) {
                                run_limit = ex_lo;
                            }
                        }
                    }
                    uint64_t skip_to = 0ULL;
                    bool in_ssbos = false;
                    if (page_already_staged(cur_va, &skip_to, &in_ssbos)) {
                        if (relaxed_fau && !in_ssbos) {
                            /* end_va is already bounded by exact_rw_match mapped span. */
                            const size_t rem_bytes = static_cast<size_t>(run_limit - cur_va);
                            const size_t reg_run = vulkend_mem_bda_probe_run(
                                mem_, job.as_nr, cur_va, rem_bytes, VULKEND_ACCESS_READ,
                                arena_lo, arena_hi, nullptr);
                            const size_t step = (reg_run >= 4096u) ? reg_run : 4096u;
                            if ((page_perms & VULKEND_ACCESS_WRITE) != 0u) {
                                record_uma_write_range_locked(job.as_nr, cur_va, step);
                                batch_.has_pending_compute_writes = true;
                            }
                            cur_va += static_cast<uint64_t>(step);
                            used_pt = true;
                            continue;
                        }
                        vulkend_page_info_t ps{};
                        if (!vulkend_mem_probe_page(mem_, job.as_nr, cur_va, &ps) ||
                            (ps.perm_flags & (VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) != page_perms) {
                            break;
                        }
                        const uint64_t next_pos = (skip_to > cur_va) ? skip_to : (cur_va + 4096ULL);
                        if (!in_ssbos && (page_perms & VULKEND_ACCESS_WRITE) != 0u) {
                            record_uma_write_range_locked(job.as_nr, cur_va, static_cast<size_t>(next_pos - cur_va));
                            batch_.has_pending_compute_writes = true;
                        }
                        cur_va = next_pos;
                        used_pt = true;
                        continue;
                    }
                    uint64_t pt_bda = 0ULL;
                    size_t pt_bytes = 0u;
                    if (!lookup_contig_run_fast_locked(
                            job.as_nr, cur_va, run_limit, page_perms, &pt_bda, &pt_bytes) ||
                        pt_bytes < 4096u) {
                        break;
                    }
                    used_pt = true;
                    vulkend_mem_bda_register(mem_, job.as_nr, cur_va, pt_bytes, pt_bda, page_perms);
                    if ((page_perms & VULKEND_ACCESS_WRITE) != 0u) {
                        record_uma_write_range_locked(job.as_nr, cur_va, pt_bytes);
                        batch_.has_pending_compute_writes = true;
                    }
                    prof_totals_.uma_zerocopy_pages += (pt_bytes >> 12);
                    cur_va += pt_bytes;
                }
                if (used_pt) continue;
            }
            uint64_t uma_bda0 = 0;
            if (resolve_uma_bda(pi.host_ptr, &uma_bda0)) {
                size_t total_zc = 0;
                while (total_zc < kMaxFauUmaSpan) {
                    const uint64_t run_va = base_page + total_zc;
                    vulkend_page_info_t pr{};
                    uint64_t run_bda = 0;
                    if (!vulkend_mem_probe_page(mem_, job.as_nr, run_va, &pr) ||
                        (pr.perm_flags & (VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) != page_perms ||
                        !resolve_uma_bda(pr.host_ptr, &run_bda)) {
                        break;
                    }
                    uint64_t skip_to = 0ULL;
                    bool in_ssbos = false;
                    if (page_already_staged(run_va, &skip_to, &in_ssbos)) {
                        const uint64_t next_pos = (skip_to > run_va) ? skip_to : (run_va + 4096ULL);
                        if (!in_ssbos && (page_perms & VULKEND_ACCESS_WRITE) != 0u) {
                            record_uma_write_range_locked(job.as_nr, run_va, static_cast<size_t>(next_pos - run_va));
                            batch_.has_pending_compute_writes = true;
                        }
                        total_zc = static_cast<size_t>(next_pos - base_page);
                        continue;
                    }
                    size_t run_len = 4096u;
                    while (total_zc + run_len < kMaxFauUmaSpan) {
                        const uint64_t next_va = run_va + run_len;
                        if (page_already_staged(next_va)) break;
                        vulkend_page_info_t pn{};
                        uint64_t next_bda = 0;
                        if (!vulkend_mem_probe_page(mem_, job.as_nr, next_va, &pn) ||
                            (pn.perm_flags & (VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) != page_perms ||
                            !resolve_uma_bda(pn.host_ptr, &next_bda) ||
                            next_bda != run_bda + run_len) {
                            break;
                        }
                        run_len += 4096u;
                    }
                    vulkend_mem_bda_register(mem_, job.as_nr, run_va, run_len, run_bda, page_perms);
                    if ((page_perms & VULKEND_ACCESS_WRITE) != 0u) {
                        record_uma_write_range_locked(job.as_nr, run_va, run_len);
                        batch_.has_pending_compute_writes = true;
                    }
                    prof_totals_.uma_zerocopy_pages += (run_len >> 12);
                    total_zc += run_len;
                }
                continue;
            }
            size_t copy_off = 0;
            while (copy_off < kMaxFauCopySpan) {
                const uint64_t run_va = base_page + copy_off;
                vulkend_page_info_t pchk{};
                if (!vulkend_mem_probe_page(mem_, job.as_nr, run_va, &pchk) ||
                    (pchk.perm_flags & (VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) != page_perms) {
                    break;
                }
                uint64_t tmp_uma = 0;
                if (resolve_uma_bda(pchk.host_ptr, &tmp_uma)) break;
                uint64_t skip_to = 0ULL;
                if (page_already_staged(run_va, &skip_to)) {
                    const uint64_t next_pos = (skip_to > run_va) ? skip_to : (run_va + 4096ULL);
                    copy_off = static_cast<size_t>(next_pos - base_page);
                    continue;
                }
                size_t span = 4096u;
                while (copy_off + span < kMaxFauCopySpan) {
                    const uint64_t cur_pva = run_va + span;
                    if (page_already_staged(cur_pva)) break;
                    vulkend_page_info_t pn{};
                    if (!vulkend_mem_probe_page(mem_, job.as_nr, cur_pva, &pn) ||
                        (pn.perm_flags & (VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE)) != page_perms) {
                        break;
                    }
                    uint64_t pn_uma = 0;
                    if (resolve_uma_bda(pn.host_ptr, &pn_uma)) break;
                    span += 4096u;
                }
                BatchedSsbo b{};
                b.as_nr = job.as_nr;
                b.guest_va = run_va;
                b.size_bytes = span;
                if (!arena_alloc(b.size_bytes, 64u, &b.alloc, stats)) {
                    break;
                }
                if (!vulkend_mem_read(mem_, job.as_nr, b.guest_va, b.alloc.cpu_ptr,
                                      b.size_bytes, VULKEND_ACCESS_READ).ok) {
                    break;
                }
                if (b.alloc.bda != 0) {
                    vulkend_mem_bda_register(mem_, job.as_nr, b.guest_va, b.size_bytes,
                                             b.alloc.bda, page_perms);
                    if ((page_perms & VULKEND_ACCESS_WRITE) != 0u) {
                        uint8_t *snap = acquire_bda_snap_locked(b.size_bytes);
                        if (snap) {
                            std::memcpy(snap, b.alloc.cpu_ptr, b.size_bytes);
                            b.snap_ptr = snap;
                        }
                        batch_.ssbos.push_back(b);
                    }
                }
                copy_off += span;
            }
            continue;
        }
    }

    /* Discover indirect BDA pointers stored inside staged SSBOs (up to 3 hops). */
    stage_indirect_bda_ptrs(job.as_nr, &batch_.ssbos, stats, 3u, job.fau.words, job.fau.word_count, &kick_ssbos);
    if (do_lockstep) {
        for (const auto &b : batch_.ssbos) {
            if (b.as_nr != job.as_nr || b.guest_va == 0 || b.size_bytes == 0 ||
                b.size_bytes > (16ULL << 20)) {
                continue;
            }
            bool covered = false;
            for (uint32_t i = 0; i < lockstep_ctx.ssbo_count; ++i) {
                if (b.guest_va >= lockstep_ctx.ssbo_vas[i] &&
                    b.guest_va + b.size_bytes <= lockstep_ctx.ssbo_vas[i] + lockstep_ctx.ssbo_sizes[i]) {
                    covered = true;
                    break;
                }
            }
            if (covered) continue;
            for (const auto &r : lockstep_bda_ranges) {
                if (r.guest_va == b.guest_va && r.size_bytes == b.size_bytes) {
                    covered = true;
                    break;
                }
            }
            if (covered) continue;
            LockstepBdaRange rng{};
            rng.guest_va = b.guest_va;
            rng.size_bytes = b.size_bytes;
            rng.initial.resize(b.size_bytes);
            if (vulkend_mem_read(mem_, job.as_nr, b.guest_va, rng.initial.data(),
                                 b.size_bytes, VULKEND_ACCESS_READ).ok) {
                lockstep_bda_ranges.push_back(std::move(rng));
            }
        }
    }

    /* Populate 2-level GPU radix BDA table + SRT dir (and optional Tex/Samp dirs) from per-AS bda_radix map. */
    if (!arena_alloc(kBdaHashTableBytes, 64u, &bda_radix_alloc, stats)) {
        destroy_imported();
        return false;
    }
    auto *bda_slots = static_cast<vulkend_bda_hash_slot_t *>(bda_radix_alloc.cpu_ptr);
    uint32_t bda_overflow = 0u;
    (void)fill_bda_radix_table(job.as_nr, bda_slots, static_cast<uint32_t *>(fault_alloc.cpu_ptr),
                               stats, &bda_overflow);
    if (bda_overflow > 0u) {
        vulkend::gpu::raise_fault(mem_, fault_cb, fault_user,
                                  VULKEND_FAULT_DATA_INVALID,
                                  VULKEND_FAULT_ACCESS_READ,
                                  job.as_nr, 3, 0, 0, 0,
                                  "BDA hash table overflow in compute dispatch");
        destroy_imported();
        return false;
    }
    fill_srt_directory(bda_slots + VULKEND_SRT_DIR_OFFSET, job.srt_tables);
    if (has_compute_tex_or_samp) {
        vulkend::gpu::fill_tex_directory(bda_slots + VULKEND_TEX_DIR_OFFSET, job.srt_tables);
        vulkend::gpu::fill_samp_directory(bda_slots + VULKEND_SAMP_DIR_OFFSET, job.srt_tables);
    }
    } else {
        if (has_compute_tex_or_samp) {
            /* v150 P4.9d: Hash compute texture/sampler descriptors and reuse persistent
             * compact-dir buffer to eliminate 512 KiB per-dispatch FrameArena allocation
             * and memset (arena_wraps -> 0). */
            uint64_t comp_srt_hash = 14695981039346656037ULL ^ 0xC04707E1ULL;
            auto mix_c = [&comp_srt_hash](uint64_t v) {
                comp_srt_hash ^= v;
                comp_srt_hash *= 1099511628211ULL;
            };
            mix_c(0x434D5054ULL ^ job.srt_tables.size());
            for (const auto &tbl : job.srt_tables) {
                mix_c(0x54455831ULL ^ tbl.textures.size());
                for (const auto &td : tbl.textures) {
                    if (td.plane_va == 0 || td.surface_bytes == 0) continue;
                    mix_c((static_cast<uint64_t>(td.table_idx & 0x3Fu) << 40) |
                          (static_cast<uint64_t>(td.entry_idx & 0xFFFFFFu) << 16) |
                          (static_cast<uint64_t>(td.bpp & 0xFFu) << 8) |
                          (static_cast<uint64_t>(td.log2_samples & 7u) << 5) |
                          (static_cast<uint64_t>(td.tex_dim & 7u) << 2) |
                          (td.is_attr ? 2ULL : 0ULL) |
                          (td.is_u_interleaved ? 1ULL : 0ULL));
                    mix_c(td.plane_va);
                    mix_c((static_cast<uint64_t>(td.height) << 32) | td.width);
                    mix_c((static_cast<uint64_t>(td.depth) << 32) | td.array_size);
                    mix_c((static_cast<uint64_t>(td.row_stride) << 32) | td.slice_stride);
                    mix_c((static_cast<uint64_t>(td.fmt22) << 32) | td.cvt_desc);
                    mix_c((static_cast<uint64_t>(td.swizzle) << 32) |
                          (static_cast<uint64_t>(td.mip_levels) << 16) | td.extra_mips.size());
                    for (size_t mi = 0; mi < td.extra_mips.size() && mi < 15u; ++mi) {
                        const auto &sm = td.extra_mips[mi];
                        if (sm.plane_va == 0 || sm.surface_bytes == 0) continue;
                        mix_c(sm.plane_va ^ (static_cast<uint64_t>(mi + 1u) << 56));
                        mix_c((static_cast<uint64_t>(sm.height) << 32) | sm.width);
                        mix_c((static_cast<uint64_t>(sm.row_stride) << 32) | sm.slice_stride);
                        mix_c((static_cast<uint64_t>(sm.depth) << 1) | (sm.is_u_interleaved ? 1ULL : 0ULL));
                    }
                }
                mix_c(0x534D5031ULL ^ tbl.samplers.size());
                for (const auto &sd : tbl.samplers) {
                    mix_c((static_cast<uint64_t>(sd.table_idx & 0x3Fu) << 40) |
                          (static_cast<uint64_t>(sd.entry_idx & 0xFFFFFFu) << 16) |
                          (static_cast<uint64_t>(sd.wrap_r & 0xFu) << 12) |
                          (static_cast<uint64_t>(sd.wrap_t & 0xFu) << 8) |
                          (static_cast<uint64_t>(sd.wrap_s & 0xFu) << 4) |
                          (sd.min_nearest ? 4ULL : 0ULL) |
                          (sd.mag_nearest ? 2ULL : 0ULL) |
                          (sd.normalized ? 1ULL : 0ULL));
                }
            }
            bool hit_compact = false;
            bool used_persistent_compact = acquire_compact_tex_samp_buf_locked(
                job.as_nr, comp_srt_hash, kBdaHashTableBytes, &bda_radix_alloc, &hit_compact);
            if (!used_persistent_compact &&
                !arena_alloc(kBdaHashTableBytes, 64u, &bda_radix_alloc, stats)) {
                destroy_imported();
                return false;
            }
            if (!hit_compact) {
                auto *bda_slots = static_cast<vulkend_bda_hash_slot_t *>(bda_radix_alloc.cpu_ptr);
                /* Zero slot 0 sentinel only; fill_tex_directory and fill_samp_directory clear their own ranges. */
                std::memset(bda_slots, 0, sizeof(vulkend_bda_hash_slot_t));
                vulkend::gpu::fill_tex_directory(bda_slots + VULKEND_COMPACT_TEX_DIR_OFFSET, job.srt_tables);
                vulkend::gpu::fill_samp_directory(bda_slots + VULKEND_COMPACT_SAMP_DIR_OFFSET, job.srt_tables);
            }
        } else {
            if (!arena_alloc(kBdaHashTableBytes, 64u, &bda_radix_alloc, stats)) {
                destroy_imported();
                return false;
            }
            std::memset(bda_radix_alloc.cpu_ptr, 0, bda_radix_alloc.size);
        }
        (void)populate_gpu_pt_fault_fb_locked(
            job.as_nr, static_cast<uint32_t *>(fault_alloc.cpu_ptr), job.srdt_va);
        {
            bool has_srt_bufs = false;
            for (const auto &tbl : job.srt_tables) {
                if (!tbl.buffers.empty() || !tbl.textures.empty()) {
                    has_srt_bufs = true;
                    break;
                }
            }
            bool bounded_ok = false;
            if (!has_srt_bufs && job.fau.word_count >= 2u &&
                job.as_nr < kMaxGpuPtAs && gpu_pts_[job.as_nr] && gpu_pts_[job.as_nr]->initialized()) {
                bounded_ok = true;
                for (uint32_t wi = 0; wi + 1u < job.fau.word_count; ++wi) {
                    const uint64_t raw = (static_cast<uint64_t>(job.fau.words[wi + 1u]) << 32) |
                                         static_cast<uint64_t>(job.fau.words[wi]);
                    const uint64_t va = raw & 0x0000FFFFFFFFFFFFULL;
                    if (va < 0x10000ULL || (raw >> 48) != 0ULL) continue;
                    const uint64_t pg = va & ~0xFFFULL;
                    uint64_t bda_out = 0ULL;
                    size_t run_bytes = 0u;
                    if (!gpu_pts_[job.as_nr]->lookup_contig_run(pg, pg + (16ULL << 20),
                                                                VULKEND_ACCESS_WRITE,
                                                                &bda_out, &run_bytes) ||
                        run_bytes == 0u) {
                        continue;
                    }
                    if (run_bytes >= (16ULL << 20)) {
                        bounded_ok = false;
                        break;
                    }
                    record_uma_write_range_locked(job.as_nr, pg, run_bytes);
                }
            }
            if (!bounded_ok) {
                mark_uma_write_unbounded_locked();
            }
        }
        prof_totals_.gpu_desc_walk_dispatches++;
    }

    VkDescriptorSetLayout layouts[3] = {set0_layout_, set1_layout_, set3_layout_};
    VkDescriptorSet sets[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSetAllocateInfo ds_ai{};
    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_ai.descriptorPool = frame_slots_[active_slot_].desc_pool;
    ds_ai.descriptorSetCount = 3;
    ds_ai.pSetLayouts = layouts;
    if (vk_.alloc_desc_sets(device_, &ds_ai, sets) != VK_SUCCESS) {
        destroy_imported();
        return false;
    }

    std::vector<VkDescriptorBufferInfo> buf_infos;
    std::vector<VkWriteDescriptorSet> writes;
    buf_infos.reserve(7u + kMaxSrtSsboBindings);
    writes.reserve(7u + kMaxSrtSsboBindings);

    auto push_write = [&](VkDescriptorSet dst_set, uint32_t binding, const ArenaAllocation &a) {
        VkDescriptorBufferInfo bi{};
        bi.buffer = a.buffer;
        bi.offset = a.offset;
        bi.range = a.size;
        buf_infos.push_back(bi);

        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = dst_set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &buf_infos.back();
        writes.push_back(w);
    };

    push_write(sets[0], 0, fau_alloc);
    push_write(sets[0], 1, fault_alloc);
    push_write(sets[0], 2, wls_alloc);
    push_write(sets[0], 14, bda_radix_alloc);
    push_write(sets[0], 15, fault_alloc);
    for (uint32_t i = 0; i < kMaxSrtSsboBindings; ++i) {
        const ArenaAllocation &a = (i < kick_ssbos.size()) ? kick_ssbos[i] : fau_alloc;
        push_write(sets[1], i, a);
    }
    push_write(sets[2], 8, wls_alloc);
    push_write(sets[2], 9, tls_alloc);
    vk_.update_desc_sets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    const int comp_ts_span = begin_gpu_pass_ts_locked(batch_.cmd, GpuPassKind::kComputeDispatch);
    vk_.cmd_bind_pipeline(batch_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso.pipeline);
    vk_.cmd_bind_desc_sets(batch_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute_layout_,
                           0, 2, sets, 0, nullptr);
    vk_.cmd_bind_desc_sets(batch_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute_layout_,
                           3, 1, &sets[2], 0, nullptr);
    vk_.cmd_dispatch(batch_.cmd, job.wg_count[0], job.wg_count[1], job.wg_count[2]);
    if (use_async && !do_lockstep) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                           VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                           VK_ACCESS_TRANSFER_WRITE_BIT;
        vk_.cmd_pipeline_barrier(batch_.cmd,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                                     VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        batch_.has_pending_compute_writes = true;
    }
    end_gpu_pass_ts_locked(batch_.cmd, comp_ts_span);
    if (tracing_enabled()) {
        const uint64_t ts_c = trace_now_us();
        const uint64_t dur_c = (ts_c >= t_comp0_us) ? (ts_c - t_comp0_us) : 0ULL;
        const uint64_t threads = static_cast<uint64_t>(job.wg_count[0]) *
                                 static_cast<uint64_t>(job.wg_count[1]) *
                                 static_cast<uint64_t>(job.wg_count[2]) *
                                 static_cast<uint64_t>(std::max(1u, job.wg_size[0])) *
                                 static_cast<uint64_t>(std::max(1u, job.wg_size[1])) *
                                 static_cast<uint64_t>(std::max(1u, job.wg_size[2]));
        record_trace_slice_locked("exec_compute", "vulkend.compute", kTraceTidCpu,
                                  t_comp0_us, dur_c, active_slot_, 1u, true,
                                  "wg_x", job.wg_count[0],
                                  "wg_y", job.wg_count[1],
                                  "wg_z", job.wg_count[2],
                                  "threads", threads,
                                  "gpu_desc_walk", use_gpu_desc_walk ? 1ULL : 0ULL,
                                  "shader_hash", job.spd.code_hash);
    }

    batch_.fault_checks.push_back(BatchedFaultCheck{job.as_nr, fault_alloc, fault_cb, fault_user, job.spd.code_hash});
    batch_.kick_count++;

    if (use_async && !do_lockstep) {
        const uint64_t total_threads =
            static_cast<uint64_t>(job.wg_count[0]) * job.wg_count[1] * job.wg_count[2] *
            job.wg_size[0] * job.wg_size[1] * job.wg_size[2];
        if (total_threads >= 1048576ULL) {
            /* Submit large compute dispatches (>= 1M threads, e.g. 2048x2048 BCn decodes / image
             * uploads) immediately so the GPU starts executing before subsequent draws/uploads and
             * commits UMA write tracking cleanly onto a FrameSlot. */
            if (!flush_batch_locked(stats, /*flush_surfaces=*/false, /*wait_gpu=*/false,
                                    nullptr, FlushReason::kCompute)) {
                return false;
            }
        }
    }

    if (!use_async || do_lockstep ||
        (pso.uses_bda && has_dirty_resident_surfaces_locked(/*skip_msaa_layered=*/true))) {
        bool flushed = flush_batch_locked(stats, true, true, nullptr, FlushReason::kCompute);
        destroy_imported();
        if (!flushed) {
            if (env_.exec_debug > 0) {
                std::fprintf(stderr, "[vulkend] COMPUTE_FLUSH_FAIL srt_tables=%zu kick_ssbos=%zu\n", job.srt_tables.size(), kick_ssbos.size());
            for (const auto &t : job.srt_tables) {
                std::fprintf(stderr, "  tbl[%u] addr=0x%llx sz=%llu has_desc=%d bufs=%zu texs=%zu\n",
                             t.table_idx, (unsigned long long)t.address, (unsigned long long)t.size_bytes, t.contains_descriptors ? 1 : 0,
                             t.buffers.size(), t.textures.size());
                for (const auto &td : t.textures) {
                    std::fprintf(stderr, "    tex[%u][%u] va=0x%llx %ux%u stride=%u bpp=%u u=%d fmt22=0x%x\n",
                                 td.table_idx, td.entry_idx, (unsigned long long)td.plane_va,
                                 td.width, td.height, td.row_stride, td.bpp, td.is_u_interleaved ? 1 : 0, td.fmt22);
                }
                for (const auto &b : t.buffers) {
                    std::fprintf(stderr, "  srt[%u][%u] type=%u btype=%u addr=0x%llx sz=%llu stride=%u\n",
                                 b.table_idx, b.entry_idx, b.descriptor_type, b.buffer_type,
                                 (unsigned long long)b.address, (unsigned long long)b.size_bytes, b.stride);
                }
            }
            const auto *fh = static_cast<const FaultFeedbackHeader *>(fault_alloc.cpu_ptr);
            std::fprintf(stderr, "  fault_hdr: count=%u kind=%u access=%u va=0x%llx pc=0x%x\n",
                         fh->fault_count, fh->fault_type, fh->fault_access,
                         (unsigned long long)(((uint64_t)fh->fault_va_hi << 32) | fh->fault_va_lo), fh->fault_pc);
            if (env_.exec_debug >= 3) {
                const size_t n_insns = job.spd.code.size() / 8u;
                const uint64_t *raw = reinterpret_cast<const uint64_t *>(job.spd.code.data());
                for (size_t i = 0; i < n_insns && i < 32u; ++i) {
                    std::fprintf(stderr, "  insn[0x%02zx] = 0x%016llx\n", i * 8u,
                                 (unsigned long long)raw[i]);
                }
            }
            }
            last_compute_reject_reason_ = "compute_flush_failed";
            return false;
        }
    }

    if (do_lockstep) {
        /* Capture all Vulkan outputs first before restoring any initial guest memory,
         * because multiple SRT buffer/attribute descriptors can alias the same guest VA
         * (e.g., DDK vkCmdCopyBuffer binds a vec4 and u8 view of the same destination VA). */
        std::vector<std::vector<uint8_t>> vk_out(lockstep_ctx.ssbo_count);
        for (uint32_t i = 0; i < lockstep_ctx.ssbo_count; ++i) {
            vk_out[i].resize(lockstep_ctx.ssbo_sizes[i]);
            if (!vulkend_mem_read(mem_, job.as_nr, lockstep_ctx.ssbo_vas[i],
                                  vk_out[i].data(), lockstep_ctx.ssbo_sizes[i],
                                  VULKEND_ACCESS_READ).ok) {
                return false;
            }
        }
        std::vector<std::vector<uint8_t>> vk_bda_out(lockstep_bda_ranges.size());
        for (size_t i = 0; i < lockstep_bda_ranges.size(); ++i) {
            vk_bda_out[i].resize(lockstep_bda_ranges[i].size_bytes);
            if (!vulkend_mem_read(mem_, job.as_nr, lockstep_bda_ranges[i].guest_va,
                                  vk_bda_out[i].data(), lockstep_bda_ranges[i].size_bytes,
                                  VULKEND_ACCESS_READ).ok) {
                return false;
            }
        }
        for (uint32_t i = 0; i < lockstep_ctx.ssbo_count; ++i) {
            if (!vulkend_mem_write(mem_, job.as_nr, lockstep_ctx.ssbo_vas[i],
                                   lockstep_initial[i].data(), lockstep_ctx.ssbo_sizes[i]).ok) {
                return false;
            }
        }
        for (size_t i = 0; i < lockstep_bda_ranges.size(); ++i) {
            if (!vulkend_mem_write(mem_, job.as_nr, lockstep_bda_ranges[i].guest_va,
                                   lockstep_bda_ranges[i].initial.data(),
                                   lockstep_bda_ranges[i].size_bytes).ok) {
                return false;
            }
        }

        auto restore_vk_outputs = [&]() {
            for (uint32_t i = 0; i < lockstep_ctx.ssbo_count; ++i) {
                (void)vulkend_mem_write(mem_, job.as_nr, lockstep_ctx.ssbo_vas[i],
                                        vk_out[i].data(), lockstep_ctx.ssbo_sizes[i]);
            }
            for (size_t i = 0; i < lockstep_bda_ranges.size(); ++i) {
                (void)vulkend_mem_write(mem_, job.as_nr, lockstep_bda_ranges[i].guest_va,
                                        vk_bda_out[i].data(), lockstep_bda_ranges[i].size_bytes);
            }
        };
        bool ran_nterp = false;
        for (const auto &prov : shader_cache_.providers()) {
            if (prov.ops.execute_direct) {
                if (prov.ops.execute_direct(prov.ctx, &lockstep_ctx) != 0) {
                    restore_vk_outputs();
                    last_compute_reject_reason_ = "lockstep_nterp_fault";
                    return false;
                }
                ran_nterp = true;
                break;
            }
        }
        if (!ran_nterp) {
            restore_vk_outputs();
            return false;
        }

        if (stats) stats->lockstep_checks++;
        bool all_match = true;
        std::vector<std::vector<uint8_t>> nterp_all(lockstep_ctx.ssbo_count);
        for (uint32_t i = 0; i < lockstep_ctx.ssbo_count; ++i) {
            nterp_all[i].resize(lockstep_ctx.ssbo_sizes[i]);
            if (!vulkend_mem_read(mem_, job.as_nr, lockstep_ctx.ssbo_vas[i],
                                  nterp_all[i].data(), lockstep_ctx.ssbo_sizes[i],
                                  VULKEND_ACCESS_READ).ok) {
                return false;
            }
            for (size_t off = 0; off < nterp_all[i].size(); ++off) {
                if (nterp_all[i][off] != vk_out[i][off]) {
                    std::fprintf(stderr,
                                 "[vulkend:lockstep] DIFF ssbo=%u va=0x%llx off=%zu nterp=0x%02x vulkan=0x%02x srt_va=0x%llx\n",
                                 i, static_cast<unsigned long long>(lockstep_ctx.ssbo_vas[i]),
                                 off, nterp_all[i][off], vk_out[i][off],
                                 static_cast<unsigned long long>(lockstep_ctx.srt_va));
                    all_match = false;
                    break;
                }
            }
        }
        for (size_t i = 0; i < lockstep_bda_ranges.size(); ++i) {
            std::vector<uint8_t> nterp_bda(lockstep_bda_ranges[i].size_bytes);
            if (!vulkend_mem_read(mem_, job.as_nr, lockstep_bda_ranges[i].guest_va,
                                  nterp_bda.data(), lockstep_bda_ranges[i].size_bytes,
                                  VULKEND_ACCESS_READ).ok) {
                return false;
            }
            for (size_t off = 0; off < nterp_bda.size(); ++off) {
                if (nterp_bda[off] != vk_bda_out[i][off]) {
                    std::fprintf(stderr,
                                 "[vulkend:lockstep] DIFF bda=%zu va=0x%llx off=%zu nterp=0x%02x vulkan=0x%02x srt_va=0x%llx\n",
                                 i, static_cast<unsigned long long>(lockstep_bda_ranges[i].guest_va),
                                 off, nterp_bda[off], vk_bda_out[i][off],
                                 static_cast<unsigned long long>(lockstep_ctx.srt_va));
                    all_match = false;
                    break;
                }
            }
        }
        if (!all_match) {
            write_lockstep_repro_bundle(
                job.spd.code_hash, job.gpu_arch, job.wg_size, job.wg_count,
                job.spd.code.data(), job.spd.code.size(), pso.spv_words ? *pso.spv_words : std::vector<uint32_t>{},
                job.fau.words, job.fau.word_count, lockstep_ctx,
                lockstep_initial, nterp_all, vk_out);
            if (stats) stats->lockstep_diffs++;
            last_compute_reject_reason_ = "lockstep_diff";
            return false;
        }
    }
    return true;
}

bool VulkanRuntime::stage_afbc_texture_plane_locked(uint32_t as_nr, uint64_t p_va, uint64_t p_surfaces_va,
                                                    uint64_t p_bytes, uint32_t p_w, uint32_t p_h,
                                                    uint32_t p_row_stride, uint32_t p_bpp,
                                                    uint32_t p_arr, uint32_t p_levels,
                                                    uint8_t p_sb_size, bool p_ytr, bool p_tiled_hdr,
                                                    vulkend_stats_t *stats,
                                                    uint32_t p_afbc_plane_size,
                                                    bool p_split_block) {
    if (p_va == 0 || p_bytes == 0 || p_w == 0 || p_h == 0 || p_row_stride == 0) return true;
    const uint32_t afbc_layers = std::max(1u, p_arr);
    const uint32_t stride_levels = std::max(1u, p_levels);
    const size_t layer_bytes = static_cast<size_t>(p_h) * p_row_stride;
    const size_t alloc_bytes = std::max<size_t>(static_cast<size_t>(p_bytes),
                                                static_cast<size_t>(afbc_layers) * layer_bytes);
    ArenaAllocation talloc{};
    if (!arena_alloc(alloc_bytes, 64u, &talloc, stats)) {
        if (env_.exec_debug > 0) {
            std::fprintf(stderr, "[vulkend] AFBC_TEX_ARENA_FAIL sz=%zu layers=%u\n",
                         alloc_bytes, afbc_layers);
        }
        return false;
    }

    static thread_local std::vector<uint8_t> afbc_hdr;
    static thread_local std::vector<uint8_t> afbc_raw;

    for (uint32_t layer = 0u; layer < afbc_layers; ++layer) {
        uint64_t l_va = p_va;
        uint32_t l_plane_size = p_afbc_plane_size;
        vulkend_afbc_desc_t ad{};
        ad.width = p_w;
        ad.height = p_h;
        ad.bpp = p_bpp;
        ad.sb_size = static_cast<vulkend_afbc_sb_size_t>(p_sb_size);
        ad.ytr = p_ytr;
        ad.split_block = p_split_block;
        ad.tiled_headers = p_tiled_hdr;
        if (layer > 0u && p_surfaces_va != 0u) {
            uint32_t lp[8] = {};
            if (!vulkend_mem_read(mem_, as_nr,
                                  p_surfaces_va + static_cast<uint64_t>(layer) * stride_levels * 32ULL,
                                  lp, 32u, VULKEND_ACCESS_READ).ok) {
                return false;
            }
            l_va = (static_cast<uint64_t>(lp[3] & 0xFFFFu) << 32) | lp[2];
            l_plane_size = lp[1];
            ad.sb_size = static_cast<vulkend_afbc_sb_size_t>((lp[0] >> 8) & 7u);
            ad.ytr = ((lp[0] >> 16) & 1u) != 0;
            ad.split_block = ((lp[0] >> 17) & 1u) != 0;
            ad.tiled_headers = ((lp[0] >> 19) & 1u) != 0;
        }
        size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
        if (vulkend_afbc_calc_layout(&ad, &hdr_bytes, &body_off, &total_bytes) != VULKEND_FAULT_NONE ||
            total_bytes == 0 || total_bytes > (64ULL << 20)) {
            return false;
        }
        constexpr size_t kMaxAfbcSurfaceBytes = 64ULL << 20;
        void *flat_afbc_host = nullptr;
        size_t flat_afbc_avail = 0u;
        const bool have_flat_afbc_span =
            (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) &&
            flat_desc_resolver_.resolve_host_span(as_nr, l_va, hdr_bytes, VULKEND_ACCESS_READ,
                                                  &flat_afbc_host, &flat_afbc_avail);
        if (afbc_hdr.size() < hdr_bytes) afbc_hdr.resize(hdr_bytes);
        if (have_flat_afbc_span) {
            std::memcpy(afbc_hdr.data(), flat_afbc_host, hdr_bytes);
            prof_totals_.relaxed_host_span_hits++;
        } else if (!vulkend_mem_read(mem_, as_nr, l_va, afbc_hdr.data(), hdr_bytes, VULKEND_ACCESS_READ).ok) {
            if (env_.exec_debug > 0) {
                std::fprintf(stderr, "[vulkend] AFBC_TEX_HDR_READ_FAIL va=0x%llx layer=%u hdr=%zu\n",
                             (unsigned long long)l_va, layer, hdr_bytes);
            }
            return false;
        }

        /* Authoritative AFBC surface bound:
         * 1) Valhall AFBC Plane descriptor word 1 (`Size`, per v10.xml / Mesa pan_texture.c) when non-zero.
         * 2) Otherwise, the contiguous mapped guest VA extent starting at l_va (clamped to 64 MiB). */
        size_t bound_bytes = 0u;
        if (l_plane_size > 0u) {
            bound_bytes = std::min<size_t>(static_cast<size_t>(l_plane_size), kMaxAfbcSurfaceBytes);
        } else if (have_flat_afbc_span) {
            bound_bytes = std::min<size_t>(flat_afbc_avail, kMaxAfbcSurfaceBytes);
        } else if (as_nr < gpu_pts_.size() && gpu_pts_[as_nr]) {
            uint64_t cur = l_va;
            while (bound_bytes < kMaxAfbcSurfaceBytes) {
                uint64_t pa = 0u;
                size_t run = 0u;
                if (!gpu_pts_[as_nr]->lookup_contig_run(cur, l_va + kMaxAfbcSurfaceBytes,
                                                        VULKEND_ACCESS_READ, &pa, &run) || run == 0u) {
                    break;
                }
                bound_bytes += run;
                cur += run;
            }
            if (bound_bytes > kMaxAfbcSurfaceBytes) bound_bytes = kMaxAfbcSurfaceBytes;
        } else {
            bound_bytes = kMaxAfbcSurfaceBytes;
        }

        uint8_t *dst_layer = static_cast<uint8_t *>(talloc.cpu_ptr) + static_cast<size_t>(layer) * layer_bytes;

        /* Pre-flight structural validation of all superblock headers against `bound_bytes`
         * before allocating or reading any body bytes. Rejects non-AFBC/uninitialized buffers
         * in O(sb_count) without ever allocating or reading past the real surface bound, while
         * supporting arbitrary valid sparse/padded AFBC layouts up to `bound_bytes`. */
        size_t required_bytes = 0u;
        vulkend_afbc_hdr_diag_t hdr_diag{};
        if (vulkend_afbc_validate_headers(&ad, afbc_hdr.data(), hdr_bytes, bound_bytes,
                                          &required_bytes, &hdr_diag) != VULKEND_FAULT_NONE) {
            if (env_.exec_debug > 0) {
                std::fprintf(stderr,
                             "[vulkend] AFBC_TEX_HDR_INVALID va=0x%llx layer=%u %ux%u bpp=%u sb=%u ytr=%d tiled=%d "
                             "reason=%u sb=(%u,%u) poff=0x%x sb_bytes=%u body=%zu bound=%zu plane_sz=%u\n",
                             (unsigned long long)l_va, layer, p_w, p_h, p_bpp,
                             (unsigned)ad.sb_size, ad.ytr ? 1 : 0, ad.tiled_headers ? 1 : 0,
                             hdr_diag.reason, hdr_diag.first_bad_sbx, hdr_diag.first_bad_sby,
                             hdr_diag.first_bad_poff, hdr_diag.first_bad_sb_bytes,
                             hdr_diag.body_off, hdr_diag.bound_bytes, l_plane_size);
            }
            std::memset(dst_layer, 0, layer_bytes);
            continue;
        }

        const size_t read_bytes = std::max(body_off, required_bytes);
        if (afbc_raw.size() < read_bytes) afbc_raw.resize(read_bytes);
        std::memcpy(afbc_raw.data(), afbc_hdr.data(), hdr_bytes);
        if (body_off > hdr_bytes) {
            std::memset(afbc_raw.data() + hdr_bytes, 0, body_off - hdr_bytes);
        }
        size_t read_ok = body_off;
        if (required_bytes > body_off) {
            if (have_flat_afbc_span && flat_afbc_avail >= required_bytes) {
                std::memcpy(afbc_raw.data() + body_off,
                            static_cast<const uint8_t *>(flat_afbc_host) + body_off,
                            required_bytes - body_off);
                read_ok = required_bytes;
                prof_totals_.relaxed_host_span_hits++;
            } else if (vulkend_mem_read(mem_, as_nr, l_va + body_off,
                                 afbc_raw.data() + body_off, required_bytes - body_off,
                                 VULKEND_ACCESS_READ).ok) {
                read_ok = required_bytes;
            } else {
                for (size_t off = body_off; off < required_bytes; ) {
                    const uint64_t cur_va = l_va + off;
                    const size_t page_rem = 4096u - static_cast<size_t>(cur_va & 0xFFFULL);
                    const size_t chunk = std::min<size_t>(page_rem, read_bytes - off);
                    if (!vulkend_mem_read(mem_, as_nr, cur_va,
                                          afbc_raw.data() + off, chunk, VULKEND_ACCESS_READ).ok) {
                        break;
                    }
                    off += chunk;
                    read_ok = off;
                }
            }
        }
        if (read_ok < body_off) {
            if (env_.exec_debug > 0) {
                std::fprintf(stderr, "[vulkend] AFBC_TEX_SHORT_READ va=0x%llx layer=%u read_ok=%zu body_off=%zu\n",
                             (unsigned long long)l_va, layer, read_ok, body_off);
            }
            return false;
        }

        AfbcDecodedLayerKey key{};
        key.width = p_w;
        key.height = p_h;
        key.row_stride = p_row_stride;
        key.bpp = p_bpp;
        key.sb_size = static_cast<uint8_t>(ad.sb_size);
        key.ytr = ad.ytr;
        key.tiled_hdr = ad.tiled_headers;
        key.raw_size = read_ok;
        key.raw_hash = fnv1a_bytes_64(afbc_raw.data(), read_ok);

        bool cache_hit = false;
        for (const auto &ce : afbc_decoded_cache_) {
            if (ce.key == key && ce.linear_pixels.size() == layer_bytes) {
                std::memcpy(dst_layer, ce.linear_pixels.data(), layer_bytes);
                afbc_decoded_cache_hits_++;
                cache_hit = true;
                break;
            }
        }
        if (!cache_hit) {
            if (vulkend_afbc_decode(&ad, afbc_raw.data(), read_ok, dst_layer, p_row_stride) != VULKEND_FAULT_NONE) {
                /* Match vulkend_state.cpp AFBC_SURFACE_DECODE_FALLBACK_ZERO: uninitialized or
                 * non-AFBC-encoded headers (e.g. LVP-captured linear uploads into a PanVK AFBC
                 * image) must zero-fill and still register the BDA mapping rather than leaving
                 * the texture VA unmapped and triggering millions of BDA faults in fragment shaders. */
                if (env_.exec_debug > 0) {
                    uint32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
                    if (read_ok >= 16u) {
                        std::memcpy(&h0, afbc_raw.data() + 0, 4u);
                        std::memcpy(&h1, afbc_raw.data() + 4, 4u);
                        std::memcpy(&h2, afbc_raw.data() + 8, 4u);
                        std::memcpy(&h3, afbc_raw.data() + 12, 4u);
                    }
                    std::fprintf(stderr, "[vulkend] AFBC_TEX_DECODE_FALLBACK_ZERO va=0x%llx layer=%u %ux%u bpp=%u sb=%u ytr=%d tiled=%d hdr=%zu body=%zu read_ok=%zu h=(%08x %08x %08x %08x)\n",
                                 (unsigned long long)l_va, layer, p_w, p_h, p_bpp,
                                 (unsigned)ad.sb_size, ad.ytr ? 1 : 0, ad.tiled_headers ? 1 : 0,
                                 hdr_bytes, body_off, read_ok, h0, h1, h2, h3);
                }
                std::memset(dst_layer, 0, layer_bytes);
            }
            afbc_decoded_cache_misses_++;
            if (layer_bytes <= (4ULL << 20)) {
                while (!afbc_decoded_cache_.empty() &&
                       (afbc_decoded_cache_.size() >= kMaxAfbcDecodedCacheEntries ||
                        afbc_decoded_cache_bytes_ + layer_bytes > kMaxAfbcDecodedCacheBytes)) {
                    afbc_decoded_cache_bytes_ -= afbc_decoded_cache_.front().linear_pixels.size();
                    afbc_decoded_cache_.erase(afbc_decoded_cache_.begin());
                }
                AfbcDecodedLayerEntry ne{};
                ne.key = key;
                ne.linear_pixels.assign(dst_layer, dst_layer + layer_bytes);
                afbc_decoded_cache_bytes_ += layer_bytes;
                afbc_decoded_cache_.push_back(std::move(ne));
            }
        }
    }
    if (has_bda_ && talloc.bda != 0) {
        vulkend_mem_bda_register(mem_, as_nr, p_va, alloc_bytes, talloc.bda, VULKEND_ACCESS_READ);
    }
    return true;
}

bool VulkanRuntime::demand_flush_surface_cb(void *user, uint32_t as_nr, uint64_t guest_va,
                                            void *host_ptr, size_t size_bytes) {
    auto *rt = static_cast<VulkanRuntime *>(user);
    if (!rt) return false;
    std::lock_guard<std::mutex> lock(rt->exec_mu_);
    HostDrmPassthroughGuard drm_guard;
    return rt->flush_single_surface_to_host_locked(as_nr, guest_va, host_ptr, size_bytes);
}

bool VulkanRuntime::flush_single_surface_to_host_locked(uint32_t as_nr, uint64_t guest_va,
                                                        void *host_ptr, size_t size_bytes) {
    if (!host_ptr || size_bytes == 0u || device_ == VK_NULL_HANDLE) return false;
    if (batch_.cmd != VK_NULL_HANDLE) {
        (void)flush_batch_locked(nullptr, /*flush_surfaces=*/false, /*wait_gpu=*/false);
    }
    ResidentSurfaceEntry *target = nullptr;
    for (auto &kv : resident_surfaces_) {
        if (kv.second.key.as_nr == as_nr && kv.second.key.guest_va == guest_va && kv.second.dirty_on_gpu) {
            target = &kv.second;
            break;
        }
    }
    if (!target) {
        (void)mprotect(host_ptr, size_bytes, PROT_READ | PROT_WRITE);
        return true;
    }

    const size_t tight_bytes = static_cast<size_t>(target->key.width) * target->key.height * target->bpp;
    ArenaAllocation rb{};
    if (!arena_alloc(tight_bytes, 64u, &rb, nullptr)) {
        (void)mprotect(host_ptr, size_bytes, PROT_READ | PROT_WRITE);
        return false;
    }
    if (!wait_all_slots_locked(nullptr)) {
        (void)mprotect(host_ptr, size_bytes, PROT_READ | PROT_WRITE);
        return false;
    }

    FrameSlot &slot = frame_slots_[0];
    if (slot.cmd == VK_NULL_HANDLE || slot.cmd_pool == VK_NULL_HANDLE) {
        (void)mprotect(host_ptr, size_bytes, PROT_READ | PROT_WRITE);
        return false;
    }
    vk_.reset_cmd_pool(device_, slot.cmd_pool, 0);
    VkCommandBuffer cmd = slot.cmd;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk_.begin_cmd_buf(cmd, &bi) != VK_SUCCESS) {
        (void)mprotect(host_ptr, size_bytes, PROT_READ | PROT_WRITE);
        return false;
    }

    const bool is_ds = (target->key.aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0u;
    const VkImageAspectFlags barrier_aspect =
        target->key.aspect_mask ? target->key.aspect_mask : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT);
    const VkImageAspectFlags copy_aspect = is_ds ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    imb.srcAccessMask = is_ds ? (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT)
                              : (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    imb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    imb.oldLayout = target->current_layout;
    imb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.image = target->image;
    imb.subresourceRange = {barrier_aspect, 0, 1, 0, 1};
    vk_.cmd_pipeline_barrier(cmd,
        is_ds ? (VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
              : (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT),
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &imb);

    VkBufferImageCopy region{};
    region.bufferOffset = rb.offset;
    region.imageSubresource = {copy_aspect, 0, 0, 1};
    region.imageExtent = {target->key.width, target->key.height, 1};
    vk_.cmd_copy_img_to_buf(cmd, target->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1, &region);
    target->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    if (vk_.end_cmd_buf(cmd) != VK_SUCCESS) {
        (void)mprotect(host_ptr, size_bytes, PROT_READ | PROT_WRITE);
        return false;
    }

    uint64_t sig_val = 0;
    if (!submit_and_wait_timeline(cmd, &sig_val, nullptr)) {
        (void)mprotect(host_ptr, size_bytes, PROT_READ | PROT_WRITE);
        return false;
    }
    std::vector<uint8_t> local_out;
    const uint8_t *lin = static_cast<const uint8_t *>(rb.cpu_ptr);
    const auto bf = static_cast<vulkend_block_format_t>(target->key.block_format);
    if (bf == VULKEND_BLOCK_TILED_U_INTERLEAVED) {
        const uint32_t tx = (target->key.width + 15u) / 16u;
        const uint32_t ty = (target->key.height + 15u) / 16u;
        const size_t tiled_bytes = static_cast<size_t>(tx) * ty * 256u * target->bpp;
        local_out.resize(tiled_bytes);
        (void)vulkend_morton_retile(lin, tight_bytes, local_out.data(), local_out.size(),
                                    target->key.width, target->key.height, target->bpp,
                                    target->key.width * target->bpp);
    } else {
        const uint32_t rstride = target->row_stride ? target->row_stride : (target->key.width * target->bpp);
        const size_t out_bytes = static_cast<size_t>(target->key.height) * rstride;
        local_out.resize(out_bytes, 0u);
        const size_t row_bytes = static_cast<size_t>(target->key.width) * target->bpp;
        for (uint32_t y = 0; y < target->key.height; ++y) {
            std::memcpy(local_out.data() + static_cast<size_t>(y) * rstride,
                        lin + static_cast<size_t>(y) * row_bytes, row_bytes);
        }
    }

    (void)mprotect(host_ptr, size_bytes, PROT_READ | PROT_WRITE);
    std::memcpy(host_ptr, local_out.data(), std::min(size_bytes, local_out.size()));
    target->dirty_on_gpu = false;
    update_flush_snapshot_locked();
    prof_totals_.demand_d2h_faults++;
    return true;
}

bool VulkanRuntime::arm_dirty_surfaces_for_demand_d2h_locked(vulkend_stats_t *stats) {
    bool all_armed = true;
    for (auto &kv : resident_surfaces_) {
        ResidentSurfaceEntry &e = kv.second;
        if (!e.dirty_on_gpu) continue;
        if (e.demand_d2h_unarmable) continue;
        if (demand_d2h_.is_armed(e.key.as_nr, e.key.guest_va)) continue;
        const auto bf = static_cast<vulkend_block_format_t>(e.key.block_format);
        if (bf == VULKEND_BLOCK_AFBC || bf == VULKEND_BLOCK_AFBC_TILED) {
            e.demand_d2h_unarmable = true;
            all_armed = false;
            continue;
        }
        size_t surf_bytes = 0u;
        if (bf == VULKEND_BLOCK_TILED_U_INTERLEAVED) {
            const uint32_t tx = (e.key.width + 15u) / 16u;
            const uint32_t ty = (e.key.height + 15u) / 16u;
            surf_bytes = static_cast<size_t>(tx) * ty * 256u * e.bpp;
        } else {
            const uint32_t rstride = e.row_stride ? e.row_stride : (e.key.width * e.bpp);
            surf_bytes = static_cast<size_t>(e.key.height) * rstride;
        }
        void *host_ptr = nullptr;
        if (surf_bytes == 0u || !mem_ ||
            !vulkend_mem_lookup_host_range(mem_, e.key.as_nr, e.key.guest_va, surf_bytes, &host_ptr) ||
            !host_ptr) {
            e.demand_d2h_unarmable = true;
            all_armed = false;
            continue;
        }
        if (e.watch_host_ptr) {
            write_watch_.unarm_region(e.watch_host_ptr, e.watch_len);
            e.watch_host_ptr = nullptr;
            e.watch_len = 0;
            e.watch_gen = 0;
        }
        if (!demand_d2h_.arm_region(e.key.as_nr, e.key.guest_va, host_ptr, surf_bytes)) {
            e.demand_d2h_unarmable = true;
            all_armed = false;
        }
    }
    /* Do NOT force an eager synchronous FULL_D2H + wait_all_slots on VULKEND_FLUSH_SUBMIT_ASYNC
     * when a surface cannot be PROT_NONE-armed (e.g. AFBC, dmabuf-exportable swapchain, or
     * non-contiguous multi-page BO). Leave dirty_on_gpu=true so zero-copy dmabuf export,
     * GPU-to-GPU resident reuse, targeted flush_va_range (BO_SYNC/UNMAP/PRIME), or overlapping
     * exec_compute handles coherency without stalling every SYNC_ADD. */
    (void)all_armed;
    (void)stats;
    demand_d2h_needs_arm_ = false;
    return true;
}

int VulkanRuntime::flush_pending_ex(vulkend_flush_mode_t mode, vulkend_stats_t *stats) {
    std::unique_lock<std::mutex> lock(exec_mu_, std::defer_lock);
    if (mode != VULKEND_FLUSH_SUBMIT_ASYNC) {
        lock_exec_disarmed(lock);
    } else {
        lock.lock();
    }
    if (mode != VULKEND_FLUSH_SUBMIT_ASYNC) {
        demand_d2h_needs_arm_ = true;
        for (auto &kv : resident_surfaces_) kv.second.demand_d2h_unarmable = false;
    }
    HostDrmPassthroughGuard drm_guard;
    if (mode == VULKEND_FLUSH_SUBMIT_ASYNC) {
        const bool had_open_cmd = (batch_.cmd != VK_NULL_HANDLE);
        const uint32_t open_passes = batch_.gfx_pass_count + batch_.kick_count;
        const VkDeviceSize arena_used = (arena_.head >= arena_.tail)
            ? (arena_.head - arena_.tail)
            : (arena_.capacity - arena_.tail + arena_.head);
        const bool arena_high_water = (arena_.capacity > 0u && arena_used > (arena_.capacity * 3u) / 4u);
        bool ok = true;
        if (env_.lazy_flush && has_timeline_sem_ && max_inflight_ > 1u &&
            had_open_cmd && open_passes < 4u && !arena_high_water) {
            (void)reserve_pending_timeline_locked();
            batch_had_lazy_sync_ = true;
        } else {
            ok = flush_batch_locked(stats, /*flush_surfaces=*/false, /*wait_gpu=*/false, nullptr, FlushReason::kSyncWait, /*allow_unlock_exec=*/true);
        }
        if (ok && env_.demand_d2h && (had_open_cmd || demand_d2h_needs_arm_)) {
            ok = arm_dirty_surfaces_for_demand_d2h_locked(stats);
        }
        if (ok && stats) {
            stats->sync_async_submits++;
            stats->demand_d2h_faults = prof_totals_.demand_d2h_faults;
        }
        if (ok) prof_totals_.sync_async_submits++;
        return ok ? 0 : -1;
    }
    if (mode == VULKEND_FLUSH_WAIT_ONLY) {
        bool ok = flush_batch_locked(stats, /*flush_surfaces=*/false, /*wait_gpu=*/true, nullptr, FlushReason::kSyncWait);
        if (max_inflight_ > 1u) {
            if (!wait_all_slots_locked(stats)) ok = false;
        }
        if (stats) stats->demand_d2h_faults = prof_totals_.demand_d2h_faults;
        return ok ? 0 : -1;
    }
    const bool skip_msaa = (mode == VULKEND_FLUSH_SYNC_LAZY_MSAA);
    const bool allow_zero_rb_async = (skip_msaa && env_.async_zero_rb_sync);
    bool submitted_async = false;
    bool ok = flush_batch_locked(stats, /*flush_surfaces=*/true, /*wait_gpu=*/true,
                                 nullptr, FlushReason::kExternal, /*allow_unlock_exec=*/false,
                                 nullptr, skip_msaa, allow_zero_rb_async, &submitted_async);
    if (max_inflight_ > 1u) {
        if (submitted_async) {
            /* v239 S3.2: Zero-readback, zero-UMA CSF SYNC_SET/SYNC_ADD batch submitted
             * asynchronously via timeline semaphore. Only reclaim earlier in-flight slots
             * that carry CPU-visible UMA/BDA writes. */
            for (uint32_t s = 0; s < max_inflight_; ++s) {
                if (frame_slots_[s].in_flight && frame_slots_[s].has_uma_bda_writes) {
                    if (!reclaim_slot_locked(frame_slots_[s], stats)) ok = false;
                }
            }
        } else {
            if (!wait_all_slots_locked(stats)) ok = false;
        }
    }
    if (stats) stats->demand_d2h_faults = prof_totals_.demand_d2h_faults;
    return ok ? 0 : -1;
}

int VulkanRuntime::flush_pending(vulkend_stats_t *stats) {
    return flush_pending_ex(VULKEND_FLUSH_FULL_D2H, stats);
}

bool VulkanRuntime::uma_all_slabs_coherent_locked() const {
    for (const auto &s : imported_slabs_) {
        if (!s.coherent) return false;
    }
    return true;
}

void VulkanRuntime::update_flush_snapshot_locked() {
    const uint64_t s = flush_snap_seq_.load(std::memory_order_relaxed);
    flush_snap_seq_.store(s + 1u, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);

    uint32_t dc = 0u;
    bool overflow = false;
    for (const auto &kv : resident_surfaces_) {
        const ResidentSurfaceEntry &e = kv.second;
        if (!e.dirty_on_gpu) continue;
        if (dc >= FlushRangeSnapshot::kMaxDirtySurfaces) {
            overflow = true;
            break;
        }
        const uint64_t s0 = e.key.guest_va;
        const size_t sb = calc_resident_surface_bytes(e);
        const uint64_t s1 = (s0 <= UINT64_MAX - static_cast<uint64_t>(sb))
                                ? (s0 + static_cast<uint64_t>(sb))
                                : UINT64_MAX;
        flush_snap_.dirty[dc++] = DirtySurfaceRange{e.key.as_nr, s0, s1};
    }
    flush_snap_.dirty_count = dc;
    flush_snap_.dirty_overflow = overflow;
    flush_snap_.open_batch_has_uma = (batch_.has_uma_bda_writes || !batch_.ssbos.empty());
    flush_snap_.all_slabs_coherent = uma_all_slabs_coherent_locked();
    for (uint32_t si = 0; si < kMaxInFlightFrames; ++si) {
        if (si < max_inflight_ && frame_slots_[si].in_flight && frame_slots_[si].has_uma_bda_writes) {
            flush_snap_.slot_uma_tl[si] = frame_slots_[si].timeline_value;
        } else {
            flush_snap_.slot_uma_tl[si] = 0u;
        }
    }
    flush_snap_seq_.store(s + 2u, std::memory_order_release);
}

bool VulkanRuntime::try_flush_va_range_lockfree(uint32_t as_nr, uint64_t guest_va,
                                                size_t size_bytes, uint64_t max_tl_cap) {
    if (size_bytes == 0u || !env_.async_uma_writes || !has_timeline_sem_ ||
        timeline_sem_ == VK_NULL_HANDLE || !vk_.get_sem_counter) {
        return false;
    }
    FlushRangeSnapshot snap{};
    bool consistent = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
        const uint64_t s0 = flush_snap_seq_.load(std::memory_order_acquire);
        if (s0 & 1u) return false;
        std::memcpy(&snap, &flush_snap_, sizeof(snap));
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s1 = flush_snap_seq_.load(std::memory_order_relaxed);
        if (s0 == s1) {
            consistent = true;
            break;
        }
    }
    if (!consistent || !snap.all_slabs_coherent || snap.dirty_overflow) {
        return false;
    }
    if (max_tl_cap == 0u && snap.open_batch_has_uma) {
        return false;
    }
    const uint64_t end = (guest_va <= UINT64_MAX - static_cast<uint64_t>(size_bytes))
                             ? (guest_va + static_cast<uint64_t>(size_bytes))
                             : UINT64_MAX;
    for (uint32_t i = 0; i < snap.dirty_count; ++i) {
        if (as_nr != UINT32_MAX && snap.dirty[i].as_nr != as_nr) continue;
        if (guest_va < snap.dirty[i].va_end && end > snap.dirty[i].va_start) {
            return false;
        }
    }
    uint64_t max_relevant_tl = 0u;
    for (uint32_t si = 0; si < kMaxInFlightFrames; ++si) {
        const uint64_t tl = snap.slot_uma_tl[si];
        if (tl == 0u) continue;
        if (max_tl_cap > 0u && tl > max_tl_cap) continue;
        if (tl > max_relevant_tl) max_relevant_tl = tl;
    }
    if (max_relevant_tl > 0u) {
        if (last_completed_tl_.load(std::memory_order_acquire) < max_relevant_tl &&
            get_timeline_value() < max_relevant_tl) {
            return false;
        }
    }
    prof_lockfree_va_flush_skips_.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

uint64_t VulkanRuntime::max_inflight_uma_timeline_for_range_locked(uint32_t as_nr, uint64_t guest_va,
                                                                   size_t size_bytes,
                                                                   uint64_t completed_tl,
                                                                   uint64_t max_tl_cap) const {
    uint64_t max_tl = 0u;
    for (uint32_t si = 0; si < max_inflight_; ++si) {
        const FrameSlot &slot = frame_slots_[si];
        if (!slot.in_flight || !slot.has_uma_bda_writes) continue;
        if (completed_tl > 0u && slot.timeline_value > 0u && slot.timeline_value <= completed_tl) {
            continue;
        }
        if (max_tl_cap > 0u && slot.timeline_value > max_tl_cap) {
            continue;
        }
        if (slot_has_uma_writes_overlapping_locked(slot, as_nr, guest_va, size_bytes)) {
            if (slot.timeline_value > max_tl) max_tl = slot.timeline_value;
        }
    }
    return max_tl;
}

void VulkanRuntime::invalidate_guest_ranges(uint32_t as_nr,
                                            const vulkend_guest_range_t *ranges,
                                            size_t count) {
    std::lock_guard<std::mutex> lk(exec_mu_);
    const bool invalidate_all = (ranges == nullptr || count == 0u);
    auto overlaps = [&](uint64_t lo, uint64_t hi) -> bool {
        if (invalidate_all) return true;
        for (size_t i = 0; i < count; ++i) {
            if (ranges[i].va_start < hi && ranges[i].va_end > lo) {
                return true;
            }
        }
        return false;
    };

    for (auto &kv : resident_surfaces_) {
        if (as_nr != UINT32_MAX && kv.second.key.as_nr != as_nr) continue;
        const uint64_t o_lo = kv.second.key.guest_va;
        const size_t o_span = calc_resident_surface_bytes(kv.second);
        const uint64_t o_hi = (o_lo <= UINT64_MAX - static_cast<uint64_t>(o_span))
                                  ? (o_lo + static_cast<uint64_t>(o_span))
                                  : UINT64_MAX;
        if (overlaps(o_lo, o_hi)) {
            kv.second.bo_gen = 0u;
            kv.second.last_raw_guest_hash = 0u;
            kv.second.last_guest_hash = 0u;
            kv.second.last_verified_batch_seq = 0u;
            kv.second.uma_write_epoch = 0u;
            kv.second.g2g_synced_clean = false;
        }
    }

    for (auto &kv : host_buf_cache_) {
        if (as_nr != UINT32_MAX && kv.second.key.as_nr != as_nr) continue;
        const uint64_t b_lo = kv.second.key.guest_va;
        const size_t b_span = kv.second.key.size_bytes;
        const uint64_t b_hi = (b_lo <= UINT64_MAX - static_cast<uint64_t>(b_span))
                                  ? (b_lo + static_cast<uint64_t>(b_span))
                                  : UINT64_MAX;
        if (overlaps(b_lo, b_hi)) {
            kv.second.bo_gen = 0u;
            kv.second.content_hash = 0u;
            kv.second.uma_write_epoch = 0u;
        }
    }

    for (auto &kv : srdt_cache_) {
        if (as_nr != UINT32_MAX && kv.first.as_nr != as_nr) continue;
        kv.second.dir_bo_gen = 0u;
        kv.second.uma_write_epoch = 0u;
        kv.second.verified_batch_seq = 0u;
    }
    srdt_batch_aliases_.clear();

    if (invalidate_all) {
        ++uma_write_epoch_;
    }
    if (mem_) {
        vulkend_mem_invalidate_bo_gen_tlb(mem_);
    }
}

int VulkanRuntime::flush_va_range(uint32_t as_nr, uint64_t guest_va,
                                  size_t size_bytes, vulkend_stats_t *stats) {
    return flush_va_range_up_to_tl(as_nr, guest_va, size_bytes, 0u, stats);
}

int VulkanRuntime::flush_va_range_up_to_tl(uint32_t as_nr, uint64_t guest_va,
                                           size_t size_bytes, uint64_t max_tl_cap,
                                           vulkend_stats_t *stats) {
    if (try_flush_va_range_lockfree(as_nr, guest_va, size_bytes, max_tl_cap)) {
        return 0;
    }
    {
        std::lock_guard<std::mutex> probe_lock(exec_mu_);
        const uint64_t completed_tl =
            (env_.async_uma_writes && has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE &&
             uma_all_slabs_coherent_locked())
                ? get_timeline_value()
                : 0u;
        if (!has_dirty_resident_surface_overlapping_locked(as_nr, guest_va, size_bytes) &&
            !has_pending_uma_writes_overlapping_locked(as_nr, guest_va, size_bytes,
                                                       completed_tl, max_tl_cap)) {
            return 0;
        }
    }
    std::unique_lock<std::mutex> lock(exec_mu_, std::defer_lock);
    lock_exec_disarmed(lock);
    const uint64_t completed_tl =
        (env_.async_uma_writes && has_timeline_sem_ && timeline_sem_ != VK_NULL_HANDLE &&
         uma_all_slabs_coherent_locked())
            ? get_timeline_value()
            : 0u;
    if (!has_dirty_resident_surface_overlapping_locked(as_nr, guest_va, size_bytes) &&
        !has_pending_uma_writes_overlapping_locked(as_nr, guest_va, size_bytes,
                                                   completed_tl, max_tl_cap)) {
        return 0;
    }
    HostDrmPassthroughGuard drm_guard;
    const uint64_t ts_fva0 = tracing_enabled() ? trace_now_us() : 0ULL;
    std::vector<ResidentSurfaceKey> overlap_keys;
    if (size_bytes > 0) {
        const uint64_t end = (guest_va <= UINT64_MAX - static_cast<uint64_t>(size_bytes))
                                 ? (guest_va + static_cast<uint64_t>(size_bytes))
                                 : UINT64_MAX;
        for (const auto &kv : resident_surfaces_) {
            const ResidentSurfaceEntry &e = kv.second;
            if (!e.dirty_on_gpu) continue;
            if (as_nr != UINT32_MAX && e.key.as_nr != as_nr) continue;
            const uint64_t s0 = e.key.guest_va;
            const size_t sb = calc_resident_surface_bytes(e);
            const uint64_t s1 = (s0 <= UINT64_MAX - static_cast<uint64_t>(sb))
                                    ? (s0 + static_cast<uint64_t>(sb))
                                    : UINT64_MAX;
            if (guest_va < s1 && end > s0) {
                overlap_keys.push_back(kv.first);
            }
        }
    }
    const bool need_surface_flush = (size_bytes == 0) || !overlap_keys.empty();
    const bool need_batch_flush =
        need_surface_flush ||
        (max_tl_cap == 0u && batch_has_uma_writes_overlapping_locked(as_nr, guest_va, size_bytes));
    const bool can_async_uma_tl =
        (!need_surface_flush && max_inflight_ > 1u && has_timeline_sem_ &&
         timeline_sem_ != VK_NULL_HANDLE && vk_.wait_semaphores && env_.async_uma_writes &&
         uma_all_slabs_coherent_locked());
    bool ok = true;
    if (can_async_uma_tl) {
        if (need_batch_flush) {
            ok = flush_batch_locked(stats, /*flush_surfaces=*/false, /*wait_gpu=*/false, nullptr, FlushReason::kExternal, /*allow_unlock_exec=*/true);
        }
        const uint64_t target_tl =
            max_inflight_uma_timeline_for_range_locked(as_nr, guest_va, size_bytes,
                                                       completed_tl, max_tl_cap);
        prof_totals_.uma_async_va_flushes++;
        if (stats) stats->demand_d2h_faults = prof_totals_.demand_d2h_faults;
        const uint32_t tr_slot = active_slot_;
        lock.unlock();
        if (ok && target_tl > 0u && get_timeline_value() < target_tl) {
            if (wait_timeline_value(target_tl, UINT64_MAX) < 0) ok = false;
        }
        if (tracing_enabled()) {
            const uint64_t ts_fva1 = trace_now_us();
            std::lock_guard<std::mutex> tlock(exec_mu_);
            record_trace_slice_locked("flush_va_range", "vulkend.sync", kTraceTidSync,
                                      ts_fva0, ts_fva1 >= ts_fva0 ? ts_fva1 - ts_fva0 : 0ULL,
                                      tr_slot, 0u, false,
                                      "as_nr", as_nr,
                                      "size_bytes", static_cast<uint64_t>(size_bytes),
                                      "async_tl", 1ULL,
                                      "tl_val", target_tl);
        }
        return ok ? 0 : -1;
    }
    if (need_batch_flush) {
        ok = flush_batch_locked(stats,
                                /*flush_surfaces=*/need_surface_flush,
                                /*wait_gpu=*/true,
                                (size_bytes > 0 && need_surface_flush) ? &overlap_keys : nullptr);
    }
    if (max_inflight_ > 1u) {
        if (need_surface_flush) {
            if (!wait_all_slots_locked(stats)) ok = false;
        } else {
            if (!wait_slots_for_va_range_locked(as_nr, guest_va, size_bytes, stats, max_tl_cap)) ok = false;
        }
    }
    if (tracing_enabled()) {
        const uint64_t ts_fva1 = trace_now_us();
        record_trace_slice_locked("flush_va_range", "vulkend.sync", kTraceTidSync,
                                  ts_fva0, ts_fva1 >= ts_fva0 ? ts_fva1 - ts_fva0 : 0ULL,
                                  active_slot_, 0u, false,
                                  "as_nr", as_nr,
                                  "size_bytes", static_cast<uint64_t>(size_bytes),
                                  "async_tl", 0ULL);
    }
    if (stats) stats->demand_d2h_faults = prof_totals_.demand_d2h_faults;
    return ok ? 0 : -1;
}

uint64_t VulkanRuntime::get_timeline_value() const {
    if (!has_timeline_sem_ || timeline_sem_ == VK_NULL_HANDLE || !vk_.get_sem_counter) {
        return timeline_next_ > 0u ? (timeline_next_ - 1u) : 0u;
    }
    uint64_t val = 0u;
    if (vk_.get_sem_counter(device_, timeline_sem_, &val) != VK_SUCCESS) {
        return 0u;
    }
    note_completed_tl(val);
    return val;
}

uint64_t VulkanRuntime::get_submitted_timeline_value() const {
    return last_submitted_tl_.load(std::memory_order_acquire);
}

int VulkanRuntime::wait_timeline_value(uint64_t value, uint64_t timeout_ns) {
    if (value == 0u) return 0;
    if (last_completed_tl_.load(std::memory_order_acquire) >= value) {
        return 0;
    }
    if (!has_timeline_sem_ || timeline_sem_ == VK_NULL_HANDLE || !vk_.wait_semaphores) {
        return 0;
    }
    HostDrmPassthroughGuard drm_guard;
    const uint64_t pend_tl = pending_open_tl_.load(std::memory_order_acquire);
    if (pend_tl != 0u && value >= pend_tl) {
        std::lock_guard<std::mutex> lock(exec_mu_);
        if (batch_.cmd != VK_NULL_HANDLE) {
            (void)flush_batch_locked(nullptr, /*flush_surfaces=*/false, /*wait_gpu=*/false,
                                     nullptr, FlushReason::kSyncWait, /*allow_unlock_exec=*/true);
        }
    }
    const uint64_t submitted_tl = last_submitted_tl_.load(std::memory_order_acquire);
    const bool use_marker_poll =
        tl_mailbox_active() && value <= submitted_tl && (submitted_tl - value) < 0x40000000ULL;
    const uint32_t target32 = static_cast<uint32_t>(value);

    if (timeout_ns == 0u) {
        if (use_marker_poll) {
            const uint32_t cur32 = tl_mailbox_ptr_->load(std::memory_order_acquire);
            if (timeline_marker_reached(cur32, target32)) {
                note_completed_tl(value);
                prof_timeline_marker_hits_.fetch_add(1u, std::memory_order_relaxed);
                record_tl_wake_us(value);
                return 0;
            }
            return 1;
        }
        if (vk_.get_sem_counter) {
            uint64_t cur = 0u;
            if (vk_.get_sem_counter(device_, timeline_sem_, &cur) == VK_SUCCESS) {
                note_completed_tl(cur);
                if (cur >= value) {
                    record_tl_wake_us(value);
                    return 0;
                }
                return 1;
            }
        }
    }

    uint32_t eff_spin_us = env_.timeline_spin_us;
    if (!env_.timeline_spin_us_set) {
        if (is_cpu_host_device_) {
            eff_spin_us = 0u;
        } else if (use_marker_poll) {
            /* v154 P6.3: Zero-syscall coherent mailbox poll has negligible CPU/kernel cost,
             * so extend default spin window to 400 us to eliminate kernel wakeup fallbacks. */
            eff_spin_us = 400u;
        }
    }

    if (eff_spin_us > 0u && timeout_ns > 0u && (use_marker_poll || vk_.get_sem_counter)) {
        const uint64_t spin_budget_ns =
            std::min<uint64_t>(timeout_ns, static_cast<uint64_t>(eff_spin_us) * 1000ULL);
        const auto t_spin0 = std::chrono::steady_clock::now();
        uint64_t cur = 0u;
        uint64_t local_polls = 0u;
        const bool use_backoff = env_.timeline_spin_backoff;
        for (uint32_t iter = 0u; ; ++iter) {
            ++local_polls;
            if (use_marker_poll) {
                const uint32_t cur32 = tl_mailbox_ptr_->load(std::memory_order_acquire);
                if (timeline_marker_reached(cur32, target32)) {
                    note_completed_tl(value);
                    prof_timeline_spin_polls_.fetch_add(local_polls, std::memory_order_relaxed);
                    prof_timeline_spin_hits_.fetch_add(1u, std::memory_order_relaxed);
                    prof_timeline_marker_hits_.fetch_add(1u, std::memory_order_relaxed);
                    record_tl_wake_us(value);
                    return 0;
                }
            } else if (vk_.get_sem_counter(device_, timeline_sem_, &cur) == VK_SUCCESS && cur >= value) {
                note_completed_tl(cur);
                prof_timeline_spin_polls_.fetch_add(local_polls, std::memory_order_relaxed);
                prof_timeline_spin_hits_.fetch_add(1u, std::memory_order_relaxed);
                record_tl_wake_us(value);
                return 0;
            }
            int pauses = use_marker_poll ? 32 : 128;
            if (!use_marker_poll && use_backoff) {
                if (iter >= 24u) {
                    pauses = 1024;
                } else if (iter >= 12u) {
                    pauses = 512;
                } else if (iter >= 4u) {
                    pauses = 256;
                }
            }
            for (int p = 0; p < pauses; ++p) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
            const uint32_t yield_mask = use_marker_poll ? 255u : ((use_backoff && iter >= 12u) ? 15u : 63u);
            if ((iter & yield_mask) == yield_mask) {
                ::sched_yield();
            }
            const uint32_t time_mask = use_marker_poll ? 31u : ((use_backoff && iter >= 12u) ? 3u : 7u);
            if ((iter & time_mask) == time_mask) {
                const uint64_t elapsed_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t_spin0).count());
                if (elapsed_ns >= spin_budget_ns) {
                    prof_timeline_spin_polls_.fetch_add(local_polls, std::memory_order_relaxed);
                    prof_timeline_spin_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
                    if (timeout_ns != UINT64_MAX) {
                        timeout_ns = (timeout_ns > elapsed_ns) ? (timeout_ns - elapsed_ns) : 0ULL;
                    }
                    break;
                }
            }
        }
    }
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1u;
    wi.pSemaphores = &timeline_sem_;
    wi.pValues = &value;
    VkResult res = vk_.wait_semaphores(device_, &wi, timeout_ns);
    (void)check_vk_device_lost("wait_timeline:vkWaitSemaphores", res);
    if (res == VK_SUCCESS) {
        note_completed_tl(value);
        prof_timeline_sync_waits_.fetch_add(1u, std::memory_order_relaxed);
        record_tl_wake_us(value);
        return 0;
    }
    return (res == VK_TIMEOUT) ? 1 : -1;
}

uint64_t VulkanRuntime::reserve_pending_timeline_locked() {
    if (!has_timeline_sem_) return 0u;
    if (batch_.cmd == VK_NULL_HANDLE) {
        return last_submitted_tl_.load(std::memory_order_acquire);
    }
    uint64_t p = pending_open_tl_.load(std::memory_order_relaxed);
    if (p == 0u) {
        p = timeline_next_++;
        pending_open_tl_.store(p, std::memory_order_release);
    }
    return p;
}

uint64_t VulkanRuntime::reserve_pending_timeline() {
    if (!has_timeline_sem_) return 0u;
    const uint64_t cur_pend = pending_open_tl_.load(std::memory_order_acquire);
    if (cur_pend != 0u) return cur_pend;
    std::lock_guard<std::mutex> lock(exec_mu_);
    return reserve_pending_timeline_locked();
}

int VulkanRuntime::submit_async_timeline_fence(uint64_t *out_value) {
    if (!out_value) return -1;
    std::lock_guard<std::mutex> lock(exec_mu_);
    HostDrmPassthroughGuard drm_guard;
    uint64_t done_val = 0u;
    if (batch_.cmd != VK_NULL_HANDLE) {
        if (!flush_batch_locked(nullptr, /*flush_surfaces=*/false, /*wait_gpu=*/false, nullptr, FlushReason::kSyncWait, /*allow_unlock_exec=*/true, &done_val)) {
            return -1;
        }
    }
    *out_value = (done_val != 0u) ? done_val : last_submitted_tl_.load(std::memory_order_acquire);
    return 0;
}

int VulkanRuntime::export_surface_dmabuf(uint32_t as_nr, uint64_t guest_va,
                                         int *out_fd, uint64_t *out_modifier, uint32_t *out_stride) {
    return export_surface_dmabuf_sync(as_nr, guest_va, out_fd, nullptr, out_modifier, out_stride);
}

int VulkanRuntime::export_surface_dmabuf_sync(uint32_t as_nr, uint64_t guest_va,
                                              int *out_dmabuf_fd, int *out_sync_fd,
                                              uint64_t *out_modifier, uint32_t *out_stride) {
    if (!out_dmabuf_fd) return -1;
    *out_dmabuf_fd = -1;
    if (out_sync_fd) *out_sync_fd = -1;
    if (!env_.wsi_zerocopy || !has_ext_mem_fd_ || !has_ext_mem_dmabuf_ || !vk_.get_memory_fd) {
        return -1;
    }
    std::unique_lock<std::mutex> lock(exec_mu_, std::defer_lock);
    lock_exec_disarmed(lock);
    HostDrmPassthroughGuard drm_guard;

    /* Locate target resident color surface (guest_va == 0 selects most recently rendered RT). */
    ResidentSurfaceEntry *target = nullptr;
    if (guest_va == 0 && has_last_rendered_rt_) {
        auto it = resident_surfaces_.find(last_rendered_rt_key_);
        if (it != resident_surfaces_.end() && it->second.dmabuf_exportable &&
            it->second.mem != VK_NULL_HANDLE) {
            target = &it->second;
        }
    } else {
        for (auto &kv : resident_surfaces_) {
            ResidentSurfaceEntry &e = kv.second;
            if ((as_nr == UINT32_MAX || e.key.as_nr == as_nr) && e.key.guest_va == guest_va &&
                e.dmabuf_exportable && e.mem != VK_NULL_HANDLE) {
                target = &e;
                break;
            }
        }
    }
    if (!target) return -1;

    /* Export sync_file FD when caller requests it and host ICD supports VK_KHR_external_semaphore_fd. */
    int exported_sync_fd = -1;
    if (out_sync_fd && has_ext_sem_fd_ && vk_.get_semaphore_fd && vk_.create_semaphore) {
        if (batch_.cmd != VK_NULL_HANDLE) {
            flush_batch_locked(nullptr, /*flush_surfaces=*/false, /*wait_gpu=*/false, nullptr, FlushReason::kPresent);
        }
        VkExportSemaphoreCreateInfo esci{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        sci.pNext = &esci;
        VkSemaphore sync_sem = VK_NULL_HANDLE;
        if (vk_.create_semaphore(device_, &sci, nullptr, &sync_sem) == VK_SUCCESS) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.signalSemaphoreCount = 1u;
            si.pSignalSemaphores = &sync_sem;
            VkResult sync_vr = VK_ERROR_UNKNOWN;
            {
                const uint64_t qseq = queue_submit_seq_next_++;
                std::unique_lock<std::mutex> qlk(queue_mu_);
                queue_cv_.wait(qlk, [&]() { return queue_submit_seq_done_ + 1u == qseq; });
                sync_vr = vk_.queue_submit(queue_, 1u, &si, VK_NULL_HANDLE);
                queue_submit_seq_done_ = qseq;
                qlk.unlock();
                queue_cv_.notify_all();
            }
            (void)check_vk_device_lost("export_sync_fd:vkQueueSubmit", sync_vr);
            if (sync_vr == VK_SUCCESS) {
                VkSemaphoreGetFdInfoKHR sfi{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
                sfi.semaphore = sync_sem;
                sfi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                if (vk_.get_semaphore_fd(device_, &sfi, &exported_sync_fd) != VK_SUCCESS) {
                    exported_sync_fd = -1;
                }
            }
            vk_.destroy_semaphore(device_, sync_sem, nullptr);
        }
        if (exported_sync_fd < 0) {
            wait_all_slots_locked(nullptr);
        }
    } else if (batch_.cmd != VK_NULL_HANDLE) {
        flush_batch_locked(nullptr, /*flush_surfaces=*/false, /*wait_gpu=*/true, nullptr, FlushReason::kPresent);
    }

    VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gfi.memory = target->mem;
    gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    int fd = -1;
    if (vk_.get_memory_fd(device_, &gfi, &fd) == VK_SUCCESS && fd >= 0) {
        *out_dmabuf_fd = fd;
        if (out_sync_fd) *out_sync_fd = exported_sync_fd;
        if (out_modifier) *out_modifier = target->dmabuf_modifier;
        if (out_stride) *out_stride = target->dmabuf_stride ? target->dmabuf_stride : target->row_stride;
        /* Presented directly via host dma-buf: skip redundant CPU D2H readback. */
        if (target->dirty_on_gpu) {
            target->dirty_on_gpu = false;
            update_flush_snapshot_locked();
            prof_totals_.d2h_readbacks_skipped++;
        }
        prof_totals_.dmabuf_exports++;
        return 0;
    }
    if (exported_sync_fd >= 0) ::close(exported_sync_fd);
    return -1;
}

void VulkanRuntime::destroy_host_buffer_cache_locked() {
    if (device_ == VK_NULL_HANDLE) {
        host_buf_cache_.clear();
        host_buf_cache_bytes_ = 0;
        return;
    }
    for (auto &kv : host_buf_cache_) {
        auto &e = kv.second;
        if (e.mapped && vk_.unmap_mem && e.mem != VK_NULL_HANDLE) {
            vk_.unmap_mem(device_, e.mem);
            e.mapped = nullptr;
        }
        if (e.buffer != VK_NULL_HANDLE && vk_.destroy_buffer) {
            vk_.destroy_buffer(device_, e.buffer, nullptr);
        }
        if (e.mem != VK_NULL_HANDLE && vk_.free_mem) {
            vk_.free_mem(device_, e.mem, nullptr);
        }
    }
    host_buf_cache_.clear();
    host_buf_cache_bytes_ = 0;
}

bool VulkanRuntime::acquire_cached_host_buffer_locked(uint32_t as_nr,
                                                      uint64_t guest_va,
                                                      size_t size_bytes,
                                                      VkBufferUsageFlags usage,
                                                      VkBuffer *out_buf,
                                                      VkDeviceSize *out_offset,
                                                      vulkend_stats_t *stats) {
    if (!out_buf || !out_offset || guest_va == 0 || size_bytes == 0 ||
        size_bytes > (4u * 1024u * 1024u)) {
        return false;
    }
    if (env_.uma_zerocopy && !imported_slabs_.empty()) {
        void *uma_host_ptr = nullptr;
        VkBuffer uma_buf = VK_NULL_HANDLE;
        VkDeviceSize uma_off = 0;
        if (vulkend_mem_lookup_host_range(mem_, as_nr, guest_va, size_bytes, &uma_host_ptr) &&
            resolve_uma_buffer(uma_host_ptr, size_bytes, &uma_buf, &uma_off)) {
            *out_buf = uma_buf;
            *out_offset = uma_off;
            if (stats) {
                stats->static_buf_hits++;
                stats->uma_vb_ib_hits++;
            }
            prof_totals_.static_buf_hits++;
            prof_totals_.uma_vb_ib_hits++;
            return true;
        }
    }
    HostBufferCacheKey key{as_nr, guest_va, size_bytes, usage};
    auto it = host_buf_cache_.find(key);

    uint64_t cur_bo_gen = 0u;
    bool cur_no_mmap = false;
    const bool has_bo_gen = env_.bo_gen_tracking &&
                            vulkend_mem_lookup_bo_gen(mem_, as_nr, guest_va, size_bytes, &cur_bo_gen, &cur_no_mmap);
    if (it != host_buf_cache_.end() && !has_pending_uma_writes_locked()) {
        HostBufferCacheEntry &e = it->second;
        if (e.uma_write_epoch == uma_write_epoch_ &&
            has_bo_gen && cur_bo_gen != 0u && e.bo_gen == cur_bo_gen && (cur_no_mmap || e.bo_no_mmap)) {
            e.lru_tick = ++cache_lru_clock_;
            if (batch_.cmd != VK_NULL_HANDLE) e.in_use_by_batch = true;
            *out_buf = e.buffer;
            *out_offset = 0;
            if (stats) stats->static_buf_hits++;
            prof_totals_.static_buf_hits++;
            prof_totals_.bo_gen_hits++;
            return true;
        }
        if (e.uma_write_epoch == uma_write_epoch_ &&
            env_.write_watch && e.watch_host_ptr != nullptr &&
            write_watch_.is_clean(e.watch_host_ptr, e.watch_len, e.watch_gen)) {
            e.lru_tick = ++cache_lru_clock_;
            if (batch_.cmd != VK_NULL_HANDLE) e.in_use_by_batch = true;
            *out_buf = e.buffer;
            *out_offset = 0;
            if (stats) stats->static_buf_hits++;
            prof_totals_.static_buf_hits++;
            prof_totals_.write_watch_hits++;
            return true;
        }
    }

    host_buf_scratch_.resize(size_bytes);
    if (!vulkend_mem_read(mem_, as_nr, guest_va, host_buf_scratch_.data(),
                          size_bytes, VULKEND_ACCESS_READ).ok) {
        return false;
    }
    const auto t_h0 = (env_.profile_level > 0) ? std::chrono::steady_clock::now()
                                               : std::chrono::steady_clock::time_point{};
    const uint64_t h = fnv1a_bytes_64(host_buf_scratch_.data(), size_bytes);
    if (env_.profile_level > 0) {
        const auto t_h1 = std::chrono::steady_clock::now();
        prof_totals_.cpu_hash_ms += std::chrono::duration<double, std::milli>(t_h1 - t_h0).count();
    }

    void *host_range_ptr = nullptr;
    const bool has_host_range = env_.write_watch &&
                                vulkend_mem_lookup_host_range(mem_, as_nr, guest_va, size_bytes, &host_range_ptr) &&
                                can_write_watch_host_ptr(host_range_ptr);
    if (it != host_buf_cache_.end()) {
        HostBufferCacheEntry &e = it->second;
        if (e.content_hash == h) {
            e.lru_tick = ++cache_lru_clock_;
            e.uma_write_epoch = uma_write_epoch_;
            if (has_bo_gen) { e.bo_gen = cur_bo_gen; e.bo_no_mmap = cur_no_mmap; }
            if (has_host_range) {
                uint64_t wgen = 0u;
                if (write_watch_.arm_region(host_range_ptr, size_bytes, batch_seq_, &wgen)) {
                    e.watch_host_ptr = host_range_ptr;
                    e.watch_len = size_bytes;
                    e.watch_gen = wgen;
                }
            }
            if (batch_.cmd != VK_NULL_HANDLE) e.in_use_by_batch = true;
            *out_buf = e.buffer;
            *out_offset = 0;
            if (stats) stats->static_buf_hits++;
            prof_totals_.static_buf_hits++;
            return true;
        }
        if (e.in_use_by_batch) {
            return false;
        }
        std::memcpy(e.mapped, host_buf_scratch_.data(), size_bytes);
        e.content_hash = h;
        e.uma_write_epoch = uma_write_epoch_;
        if (has_bo_gen) { e.bo_gen = cur_bo_gen; e.bo_no_mmap = cur_no_mmap; }
        if (has_host_range) {
            uint64_t wgen = 0u;
            if (write_watch_.arm_region(host_range_ptr, size_bytes, batch_seq_, &wgen)) {
                e.watch_host_ptr = host_range_ptr;
                e.watch_len = size_bytes;
                e.watch_gen = wgen;
            }
        }
        e.lru_tick = ++cache_lru_clock_;
        if (batch_.cmd != VK_NULL_HANDLE) e.in_use_by_batch = true;
        *out_buf = e.buffer;
        *out_offset = 0;
        return true;
    }

    /* Evict least-recently-used idle entries if over entry or byte cap. */
    while ((host_buf_cache_.size() >= kMaxHostBuffers ||
            host_buf_cache_bytes_ + size_bytes > kMaxHostBufferBytes) &&
           !host_buf_cache_.empty()) {
        auto victim = host_buf_cache_.end();
        for (auto vit = host_buf_cache_.begin(); vit != host_buf_cache_.end(); ++vit) {
            if (vit->second.in_use_by_batch) continue;
            if (victim == host_buf_cache_.end() || vit->second.lru_tick < victim->second.lru_tick) {
                victim = vit;
            }
        }
        if (victim == host_buf_cache_.end()) {
            return false;
        }
        auto &ve = victim->second;
        if (ve.watch_host_ptr) write_watch_.unarm_region(ve.watch_host_ptr, ve.watch_len);
        if (ve.mapped && vk_.unmap_mem && ve.mem != VK_NULL_HANDLE) vk_.unmap_mem(device_, ve.mem);
        if (ve.buffer != VK_NULL_HANDLE && vk_.destroy_buffer) vk_.destroy_buffer(device_, ve.buffer, nullptr);
        if (ve.mem != VK_NULL_HANDLE && vk_.free_mem) vk_.free_mem(device_, ve.mem, nullptr);
        host_buf_cache_bytes_ -= ve.key.size_bytes;
        host_buf_cache_.erase(victim);
    }

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size_bytes;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (vk_.create_buffer(device_, &bci, nullptr, &buf) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req{};
    vk_.get_buf_mem_req(device_, buf, &req);
    uint32_t mt = find_mem_type(req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) {
        mt = find_mem_type(req.memoryTypeBits,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt == UINT32_MAX) {
        vk_.destroy_buffer(device_, buf, nullptr);
        return false;
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vk_.alloc_mem(device_, &mai, nullptr, &mem) != VK_SUCCESS) {
        vk_.destroy_buffer(device_, buf, nullptr);
        return false;
    }
    if (vk_.bind_buf_mem(device_, buf, mem, 0) != VK_SUCCESS) {
        vk_.free_mem(device_, mem, nullptr);
        vk_.destroy_buffer(device_, buf, nullptr);
        return false;
    }
    void *mapped = nullptr;
    if (vk_.map_mem(device_, mem, 0, size_bytes, 0, &mapped) != VK_SUCCESS || !mapped) {
        vk_.free_mem(device_, mem, nullptr);
        vk_.destroy_buffer(device_, buf, nullptr);
        return false;
    }
    std::memcpy(mapped, host_buf_scratch_.data(), size_bytes);

    HostBufferCacheEntry entry{};
    entry.key = key;
    entry.buffer = buf;
    entry.mem = mem;
    entry.mapped = mapped;
    entry.content_hash = h;
    entry.uma_write_epoch = uma_write_epoch_;
    if (has_bo_gen) { entry.bo_gen = cur_bo_gen; entry.bo_no_mmap = cur_no_mmap; }
    if (has_host_range) {
        uint64_t wgen = 0u;
        if (write_watch_.arm_region(host_range_ptr, size_bytes, batch_seq_, &wgen)) {
            entry.watch_host_ptr = host_range_ptr;
            entry.watch_len = size_bytes;
            entry.watch_gen = wgen;
        }
    }
    entry.lru_tick = ++cache_lru_clock_;
    entry.in_use_by_batch = (batch_.cmd != VK_NULL_HANDLE);
    host_buf_cache_[key] = entry;
    host_buf_cache_bytes_ += size_bytes;

    *out_buf = buf;
    *out_offset = 0;
    return true;
}

int VulkanRuntime::flush_cache2(uint32_t flush_flags, vulkend_stats_t *stats) {
    (void)flush_flags;
    std::lock_guard<std::mutex> lock(exec_mu_);
    if (stats) stats->cache_flushes++;
    if (batch_.cmd != VK_NULL_HANDLE) {
        emit_full_barrier_locked(batch_.cmd);
        return 0;
    }
    if (vk_.queue_wait_idle && queue_ != VK_NULL_HANDLE) {
        const uint64_t wait_seq = queue_submit_seq_next_ - 1u;
        std::unique_lock<std::mutex> qlk(queue_mu_);
        queue_cv_.wait(qlk, [&]() { return queue_submit_seq_done_ >= wait_seq; });
        vk_.queue_wait_idle(queue_);
    }
    return 0;
}

int VulkanRuntime::sync_signal(uint32_t as_nr, uint64_t sync_va, uint64_t value,
                               bool is_64bit, bool is_add, vulkend_stats_t *stats) {
    std::lock_guard<std::mutex> lock(exec_mu_);
    if (!flush_batch_locked(stats)) {
        return -1;
    }
    if (stats) stats->sync_signals++;

    size_t sz = is_64bit ? 8u : 4u;
    uint64_t final_val = value;
    if (is_add) {
        uint64_t cur = 0;
        if (!vulkend_mem_read(mem_, as_nr, sync_va, &cur, sz, VULKEND_ACCESS_READ).ok) {
            return -1;
        }
        final_val = is_64bit ? (cur + value)
                             : static_cast<uint64_t>(static_cast<uint32_t>(cur) +
                                                     static_cast<uint32_t>(value));
    }
    uint32_t val32 = static_cast<uint32_t>(final_val);
    const void *src = is_64bit ? static_cast<const void *>(&final_val)
                               : static_cast<const void *>(&val32);
    return vulkend_mem_write(mem_, as_nr, sync_va, src, sz).ok ? 0 : -1;
}

} // namespace vulkend::rt

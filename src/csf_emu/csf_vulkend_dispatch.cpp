/*
 * Thin CSF GPU dispatch facade implementing valhall_exec.h purely on top of
 * libvulkend + valhall2spirv (replacing the legacy 1,407-line valhall_exec.c).
 */
#include "valhall_exec.h"
#include "valhall_to_spirv.h"
#include "valhall_to_spirv_vulkend.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

std::mutex g_lock;
valhall_exec_stats g_stats{};
valhall_exec_vulkend_fn g_hook_fn = nullptr;
void *g_hook_user = nullptr;
std::unordered_map<uint64_t, std::vector<uint32_t>> g_spv_registry;

struct FlatGuestMem {
    struct Region {
        uint64_t va = 0;
        uint8_t *host = nullptr;
        size_t size = 0;
    };
    std::vector<Region> regions;
    std::vector<std::vector<uint8_t>> owned_pages;

    uint64_t add_owned_page(uint64_t va, std::vector<uint8_t> data) {
        if (data.size() < 4096u) data.resize(4096u, 0u);
        owned_pages.push_back(std::move(data));
        regions.push_back({va, owned_pages.back().data(), owned_pages.back().size()});
        return va;
    }

    void add_external(uint64_t va, void *host, size_t size) {
        regions.push_back({va, static_cast<uint8_t *>(host), size});
    }

    static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn,
                            vulkend_page_info_t *out) {
        auto *self = static_cast<FlatGuestMem *>(ctx);
        uint64_t page_va = vpn << 12;
        for (const auto &r : self->regions) {
            if (page_va >= r.va && page_va < r.va + r.size) {
                out->valid = true;
                out->host_ptr = r.host + (page_va - r.va);
                out->phys_addr = page_va;
                out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
                out->fault_level = 0;
                return true;
            }
        }
        out->valid = false;
        out->fault_level = 3;
        return false;
    }
};

} // namespace

extern "C" {

uint64_t valhall_analyze_binary(const uint8_t *code, size_t max_bytes,
                                struct valhall_insn_profile *out_profile) {
    struct valhall_insn_profile prof{};
    uint64_t hash = 14695981039346656037ULL;
    if (!code || max_bytes < 8u) {
        if (out_profile) *out_profile = prof;
        return 0;
    }
    size_t max_insns = std::min<size_t>(max_bytes / 8u, 1024u);
    for (size_t i = 0; i < max_insns; ++i) {
        uint64_t w = 0;
        std::memcpy(&w, code + i * 8u, 8u);
        if (w == 0 && i > 0) break;
        for (int b = 0; b < 8; ++b) {
            hash ^= static_cast<uint8_t>((w >> (b * 8)) & 0xFFu);
            hash *= 1099511628211ULL;
        }
        prof.total_insns++;
        uint8_t op = static_cast<uint8_t>((w >> 48) & 0xFFu);
        uint8_t flow = static_cast<uint8_t>((w >> 59) & 0xFu);
        if (op == 0x1Fu || op == 0x1Eu) prof.branch_flow_insns++;
        else if (op == 0x45u) prof.barrier_sync_insns++;
        else if ((op >= 0x60u && op <= 0x7Fu) || op == 0x5Au || op == 0x5Bu) prof.load_store_insns++;
        else if (op >= 0x20u && op <= 0x3Fu) prof.tex_attrib_insns++;
        else prof.fma_cvt_insns++;

        if (flow == 0x8u || flow == 0xFu || ((w >> 56) & 0xFFu) == 0x78u) {
            prof.has_end_flow = true;
            break;
        }
    }
    prof.byte_size = prof.total_insns * 8u;
    if (out_profile) *out_profile = prof;
    return hash;
}

int valhall_decode_dispatch(const struct csffw_emu_state *st,
                            const MaliCsfGpuRunInfo *info,
                            struct valhall_decoded_dispatch *out) {
    if (!st || !info || !out) return -EINVAL;
    std::memset(out, 0, sizeof(*out));
    out->opcode = info->opcode;
    out->spd_va = info->spd_va;
    out->srt_va = info->srdt_va;
    uint64_t raw_fau = (static_cast<uint64_t>(st->cshwif_regs[9]) << 32) | st->cshwif_regs[8];
    out->fau_va = raw_fau & 0x0000FFFFFFFFFFFFULL;
    out->fau_count = static_cast<uint32_t>(raw_fau >> 48);
    out->wg_x = info->wg_x;
    out->wg_y = info->wg_y;
    out->wg_z = info->wg_z;
    out->fbd_va = info->fbd_va;
    out->vary_spd_va = (static_cast<uint64_t>(st->cshwif_regs[19]) << 32) | st->cshwif_regs[18];
    out->frag_spd_va = (static_cast<uint64_t>(st->cshwif_regs[21]) << 32) | st->cshwif_regs[20];

    if (!st->translate_va_fn) return 0;

    auto decode_spd = [&](uint64_t spd_va, uint64_t *out_shader_va,
                          uint64_t *out_hash, struct valhall_insn_profile *out_prof) {
        if (spd_va == 0) return;
        const auto *spd = static_cast<const uint32_t *>(
            st->translate_va_fn(spd_va, 32, st->translate_va_user));
        if (!spd) return;
        uint64_t sva = (static_cast<uint64_t>(spd[3]) << 32) | spd[2];
        *out_shader_va = sva;
        if (sva == 0) return;
        size_t plen = 4096u - static_cast<size_t>(sva & 4095u);
        if (plen < 8u) plen = 8u;
        const auto *code = static_cast<const uint8_t *>(
            st->translate_va_fn(sva, plen, st->translate_va_user));
        if (code) {
            uint64_t h = valhall_analyze_binary(code, plen, out_prof);
            if (out_hash) *out_hash = h;
        }
    };

    decode_spd(out->spd_va, &out->shader_va, &out->shader_hash, &out->profile);
    if (info->opcode == 0x06u || info->opcode == 0x07u) {
        decode_spd(out->vary_spd_va, &out->vary_shader_va, nullptr, &out->vary_profile);
        decode_spd(out->frag_spd_va, &out->frag_shader_va, nullptr, &out->frag_profile);
    }

    if (out->srt_va != 0) {
        size_t srt_len = 4096u - static_cast<size_t>(out->srt_va & 4095u);
        if (srt_len > VALHALL_EXEC_MAX_BUFFERS * 16u) srt_len = VALHALL_EXEC_MAX_BUFFERS * 16u;
        const auto *srt = static_cast<const uint32_t *>(
            st->translate_va_fn(out->srt_va, srt_len, st->translate_va_user));
        if (srt && srt_len >= 16u) {
            uint32_t max_entries = static_cast<uint32_t>(srt_len / 16u);
            for (uint32_t i = 0; i < max_entries; ++i) {
                const uint32_t *e = srt + i * 4u;
                uint32_t dtype = e[0] & 0xFu;
                uint32_t bsize = e[1];
                uint64_t bva = (static_cast<uint64_t>(e[3]) << 32) | e[2];
                if (dtype == 0x8u && bva != 0 && bsize > 0) {
                    void *hva = st->translate_va_fn(bva, bsize, st->translate_va_user);
                    if (hva) {
                        auto *bd = &out->buffers[out->num_buffers++];
                        bd->gpu_va = bva;
                        bd->host_va = hva;
                        bd->size = bsize;
                        bd->desc_type = dtype;
                    }
                } else if (e[0] == 0 && e[1] == 0 && e[2] == 0 && e[3] == 0) {
                    break;
                }
            }
        }
    }
    return 0;
}

int valhall_exec_register_spv(uint64_t shader_hash,
                              const uint32_t *spv_words,
                              size_t spv_bytes) {
    if (!spv_words || spv_bytes < 20u || (spv_bytes & 3u) != 0) return -EINVAL;
    std::lock_guard<std::mutex> lk(g_lock);
    g_spv_registry[shader_hash].assign(spv_words, spv_words + spv_bytes / 4u);
    return 0;
}

void valhall_exec_clear_spv_registry(void) {
    std::lock_guard<std::mutex> lk(g_lock);
    g_spv_registry.clear();
}

void valhall_exec_set_vulkend_hook(valhall_exec_vulkend_fn fn, void *user) {
    std::lock_guard<std::mutex> lk(g_lock);
    g_hook_fn = fn;
    g_hook_user = user;
}

int valhall_exec_lavapipe_compute(const uint32_t *spv_words,
                                  size_t spv_bytes,
                                  void *const *host_ptrs,
                                  const size_t *sizes,
                                  uint32_t num_buffers,
                                  uint32_t wg_x, uint32_t wg_y, uint32_t wg_z) {
    if (!spv_words || spv_bytes < 20u || (spv_bytes & 3u) != 0) return -EINVAL;
    if (num_buffers > VALHALL_EXEC_MAX_BUFFERS) return -EINVAL;

    FlatGuestMem guest;
    const uint64_t kCodeVa = 0x10000ULL;
    const uint64_t kSpdVa  = 0x20000ULL;
    const uint64_t kSrdtVa = 0x30000ULL;
    const uint64_t kSrtVa  = 0x40000ULL;
    const uint64_t kBufBase = 0x100000ULL;

    /* Minimal 1-instruction Valhall END stub whose code_hash binds the SPIR-V override. */
    std::vector<uint8_t> code_page(4096u, 0u);
    uint64_t nop_end = 0x7800000000000000ULL;
    std::memcpy(code_page.data(), &nop_end, 8u);
    uint64_t code_hash = vulkend_hash_code(code_page.data(), 8u);
    guest.add_owned_page(kCodeVa, std::move(code_page));

    std::vector<uint8_t> spd_page(4096u, 0u);
    uint32_t spd[8] = {};
    spd[0] = 8u | (1u << 4); /* Type=ShaderProgram (8), stage=Compute (1) */
    spd[2] = static_cast<uint32_t>(kCodeVa & 0xFFFFFFFFu);
    spd[3] = static_cast<uint32_t>(kCodeVa >> 32);
    std::memcpy(spd_page.data(), spd, sizeof(spd));
    guest.add_owned_page(kSpdVa, std::move(spd_page));

    /* Resource Table Descriptor (16B): address=kSrtVa, contains_descriptors=1 (bit 24), size=num_buffers*32 */
    std::vector<uint8_t> srdt_page(4096u, 0u);
    uint32_t rtd[4] = {
        static_cast<uint32_t>(kSrtVa & 0xFFFFFFFFu),
        static_cast<uint32_t>((kSrtVa >> 32) & 0xFFFFFFu) | (1u << 24),
        num_buffers * 32u,
        0u,
    };
    std::memcpy(srdt_page.data(), rtd, sizeof(rtd));
    guest.add_owned_page(kSrdtVa, std::move(srdt_page));

    std::vector<uint8_t> srt_page(4096u, 0u);
    std::vector<std::vector<uint8_t>> staging(num_buffers);
    for (uint32_t i = 0; i < num_buffers; ++i) {
        uint64_t bva = kBufBase + static_cast<uint64_t>(i) * 0x100000ULL;
        size_t sz = sizes[i];
        size_t aligned_sz = (sz + 4095u) & ~4095ULL;
        if (aligned_sz == 0) aligned_sz = 4096u;
        staging[i].assign(aligned_sz, 0u);
        if (host_ptrs[i] && sz > 0) {
            std::memcpy(staging[i].data(), host_ptrs[i], sz);
        }
        guest.add_external(bva, staging[i].data(), aligned_sz);

        /* Mali v11 Buffer Descriptor (32B): type=9, buffer_type=1 (Raw) */
        uint32_t desc[8] = {
            9u | (1u << 4),
            static_cast<uint32_t>(sz),
            static_cast<uint32_t>(bva & 0xFFFFFFFFu),
            static_cast<uint32_t>(bva >> 32),
            0u, 0u, 0u, 0u,
        };
        std::memcpy(srt_page.data() + i * 32u, desc, sizeof(desc));
    }
    guest.add_owned_page(kSrtVa, std::move(srt_page));

    /* Remap standalone Set 0 SSBO decorations to vulkend's Set 1 SRT SSBO ABI. */
    std::vector<uint32_t> spv_patched(spv_words, spv_words + spv_bytes / 4u);
    for (size_t off = 5u; off < spv_patched.size(); ) {
        uint32_t hdr = spv_patched[off];
        uint32_t wc = hdr >> 16;
        uint32_t op = hdr & 0xFFFFu;
        if (wc == 0 || off + wc > spv_patched.size()) break;
        if (op == 71u && wc == 4u && spv_patched[off + 2u] == 34u && spv_patched[off + 3u] == 0u) {
            spv_patched[off + 3u] = 1u;
        }
        off += wc;
    }

    vulkend_config_t cfg{};
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.gpu_arch = 11u;
    cfg.mem_ops.lookup_page = FlatGuestMem::lookup_page;
    cfg.mem_ctx = &guest;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    if (!dev) return -ENOENT;

    vulkend_register_spirv_override(dev, code_hash, spv_patched.data(), spv_patched.size());

    uint32_t regs[50] = {};
    regs[32] = std::max(1u, wg_x);
    regs[33] = std::max(1u, wg_y);
    regs[34] = std::max(1u, wg_z);
    regs[36] = 1u; regs[37] = 1u; regs[38] = 1u;
    regs[40] = static_cast<uint32_t>(kSpdVa & 0xFFFFFFFFu);
    regs[41] = static_cast<uint32_t>(kSpdVa >> 32);
    regs[46] = static_cast<uint32_t>(kSrdtVa & 0xFFFFFFFFu);
    regs[47] = static_cast<uint32_t>(kSrdtVa >> 32);
    regs[49] = 1u;

    int rc = vulkend_exec_cs_compute(dev, 0u, 0x04u, regs, 50u);
    vulkend_device_destroy(dev);
    if (rc != 0) return -EIO;

    for (uint32_t i = 0; i < num_buffers; ++i) {
        if (host_ptrs[i] && sizes[i] > 0) {
            std::memcpy(host_ptrs[i], staging[i].data(), sizes[i]);
        }
    }
    return 0;
}

int valhall_exec_lavapipe_graphics_render(const uint32_t *vert_spv,
                                          size_t vert_bytes,
                                          const uint32_t *frag_spv,
                                          size_t frag_bytes,
                                          uint32_t width,
                                          uint32_t height,
                                          uint32_t vertex_count,
                                          uint8_t *out_rgba8) {
    if (!vert_spv || !frag_spv || !out_rgba8 || width == 0 || height == 0) return -EINVAL;
    if ((vert_bytes & 3u) != 0 || (frag_bytes & 3u) != 0) return -EINVAL;

    FlatGuestMem guest;
    const uint64_t kFbVa = 0x100000ULL;
    size_t fb_bytes = static_cast<size_t>(width) * height * 4u;
    size_t fb_aligned = (fb_bytes + 4095u) & ~4095ULL;
    std::vector<uint8_t> fb_buf(fb_aligned, 0u);
    guest.add_external(kFbVa, fb_buf.data(), fb_aligned);

    vulkend_config_t cfg{};
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.gpu_arch = 11u;
    cfg.mem_ops.lookup_page = FlatGuestMem::lookup_page;
    cfg.mem_ctx = &guest;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    if (!dev) return -ENOENT;

    uint64_t vs_hash = vulkend_hash_code(vert_spv, vert_bytes);
    uint64_t fs_hash = vulkend_hash_code(frag_spv, frag_bytes);
    vulkend_register_spirv_override(dev, vs_hash, vert_spv, vert_bytes / 4u);
    vulkend_register_spirv_override(dev, fs_hash, frag_spv, frag_bytes / 4u);

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = width;
    pass.height = height;
    pass.viewport = {0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f};
    pass.scissor = {{0, 0}, {width, height}};
    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.cull_mode = VK_CULL_MODE_NONE;
    pass.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    pass.vertex_count = vertex_count;
    pass.instance_count = 1u;
    pass.vs_code_hash = vs_hash;
    pass.fs_code_hash = fs_hash;
    pass.rt_count = 1u;
    pass.rts[0].guest_va = kFbVa;
    pass.rts[0].mali_format = 187u; /* R8G8B8A8_UNORM */
    pass.rts[0].row_stride = width * 4u;
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].write_mask = 0xFu;
    pass.rts[0].clear_color[0] = 0.0f;
    pass.rts[0].clear_color[1] = 0.0f;
    pass.rts[0].clear_color[2] = 0.0f;
    pass.rts[0].clear_color[3] = 1.0f;

    int rc = vulkend_exec_graphics(dev, &pass);
    vulkend_device_destroy(dev);
    if (rc != 0) return -EIO;
    std::memcpy(out_rgba8, fb_buf.data(), fb_bytes);
    return 0;
}

int valhall_exec_on_gpu_run(const struct csffw_emu_state *st,
                            const MaliCsfGpuRunInfo *info,
                            struct valhall_decoded_dispatch *out_decoded) {
    if (!st || !info) return -EINVAL;

    valhall_exec_vulkend_fn vk_fn = nullptr;
    void *vk_user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_lock);
        vk_fn = g_hook_fn;
        vk_user = g_hook_user;
    }

    struct valhall_decoded_dispatch dec{};
    const bool is_gfx_op = (info->opcode == 0x06u || info->opcode == 0x0Cu ||
                            info->opcode == 0x07u || info->opcode == 0x0Eu ||
                            info->opcode == 0x08u);
    if (vk_fn && !out_decoded && is_gfx_op) {
        /* Graphics opcodes routed to nterp_csf_bridge only inspect register-level
         * descriptor VAs (and optional SPD->shader_va), never valhall_analyze_binary()
         * profiles or SRT buffer arrays. Skip the redundant 4 KiB binary scan + SRT walk. */
        dec.opcode = info->opcode;
        dec.spd_va = info->spd_va;
        dec.srt_va = info->srdt_va;
        uint64_t raw_fau = (static_cast<uint64_t>(st->cshwif_regs[9]) << 32) | st->cshwif_regs[8];
        dec.fau_va = raw_fau & 0x0000FFFFFFFFFFFFULL;
        dec.fau_count = static_cast<uint32_t>(raw_fau >> 48);
        dec.wg_x = info->wg_x;
        dec.wg_y = info->wg_y;
        dec.wg_z = info->wg_z;
        dec.fbd_va = info->fbd_va;
        dec.vary_spd_va = (static_cast<uint64_t>(st->cshwif_regs[19]) << 32) | st->cshwif_regs[18];
        dec.frag_spd_va = (static_cast<uint64_t>(st->cshwif_regs[21]) << 32) | st->cshwif_regs[20];
        if (st->translate_va_fn && (info->opcode == 0x06u || info->opcode == 0x08u)) {
            auto read_spd_sva = [&](uint64_t spd_va) -> uint64_t {
                if (spd_va == 0u) return 0u;
                const auto *spd = static_cast<const uint32_t *>(
                    st->translate_va_fn(spd_va, 32u, st->translate_va_user));
                return spd ? ((static_cast<uint64_t>(spd[3]) << 32) | spd[2]) : 0u;
            };
            dec.shader_va = read_spd_sva(dec.spd_va);
            dec.vary_shader_va = read_spd_sva(dec.vary_spd_va);
            dec.frag_shader_va = read_spd_sva(dec.frag_spd_va);
        }
        int vrc = vk_fn(vk_user, st, info, &dec);
        {
            std::lock_guard<std::mutex> lk(g_lock);
            g_stats.dispatches_decoded++;
            if (vrc == 0) g_stats.vulkend_runs++;
        }
        return vrc;
    }

    int rc = valhall_decode_dispatch(st, info, &dec);
    if (rc != 0) return rc;

    if (vk_fn) {
        int vrc = vk_fn(vk_user, st, info, &dec);
        {
            std::lock_guard<std::mutex> lk(g_lock);
            g_stats.dispatches_decoded++;
            if (vrc == 0) g_stats.vulkend_runs++;
        }
        if (out_decoded) *out_decoded = dec;
        return vrc;
    }

    bool is_compute = (info->opcode == 0x04u || info->opcode == 0x09u || info->opcode == 0x2Cu);
    std::vector<uint32_t> spv_words;
    bool from_registry = false;
    {
        std::lock_guard<std::mutex> lk(g_lock);
        g_stats.dispatches_decoded++;
        if (is_compute) g_stats.compute_dispatches++;
        else g_stats.graphics_dispatches++;
        g_stats.total_valhall_insns += dec.profile.total_insns;
        g_stats.total_buffers_resolved += dec.num_buffers;

        if (is_compute && dec.num_buffers > 0) {
            auto it = g_spv_registry.find(dec.shader_hash);
            if (it == g_spv_registry.end()) it = g_spv_registry.find(0u);
            if (it != g_spv_registry.end()) {
                spv_words = it->second;
                from_registry = true;
                g_stats.jit_cache_hits++;
            }
        }
    }

    if (is_compute && !from_registry && dec.num_buffers > 0 && dec.shader_va != 0 &&
        st->translate_va_fn) {
        size_t plen = dec.profile.byte_size ? dec.profile.byte_size : 64u;
        const auto *code = static_cast<const uint8_t *>(
            st->translate_va_fn(dec.shader_va, plen, st->translate_va_user));
        if (code) {
            struct valhall_to_spirv_result jit_res{};
            if (valhall_to_spirv_translate(code, plen, dec.num_buffers, &jit_res) == 0 &&
                jit_res.words && jit_res.word_count >= 5u) {
                spv_words.assign(jit_res.words, jit_res.words + jit_res.word_count);
                std::lock_guard<std::mutex> lk(g_lock);
                g_spv_registry[dec.shader_hash] = spv_words;
                g_stats.jit_translations++;
            }
            valhall_to_spirv_free(&jit_res);
        }
    }

    if (is_compute && !spv_words.empty() && dec.num_buffers > 0) {
        void *ptrs[VALHALL_EXEC_MAX_BUFFERS] = {};
        size_t sizes[VALHALL_EXEC_MAX_BUFFERS] = {};
        for (uint32_t i = 0; i < dec.num_buffers; ++i) {
            ptrs[i] = dec.buffers[i].host_va;
            sizes[i] = dec.buffers[i].size;
        }
        int lrc = valhall_exec_lavapipe_compute(
            spv_words.data(), spv_words.size() * sizeof(uint32_t),
            ptrs, sizes, dec.num_buffers,
            dec.wg_x ? dec.wg_x : 1u,
            dec.wg_y ? dec.wg_y : 1u,
            dec.wg_z ? dec.wg_z : 1u);
        std::lock_guard<std::mutex> lk(g_lock);
        if (lrc == 0) g_stats.lavapipe_runs++;
        else g_stats.lavapipe_errors++;
    }

    if (out_decoded) *out_decoded = dec;
    return 0;
}

void valhall_exec_get_stats(struct valhall_exec_stats *out) {
    if (!out) return;
    std::lock_guard<std::mutex> lk(g_lock);
    *out = g_stats;
}

void valhall_exec_reset_stats(void) {
    std::lock_guard<std::mutex> lk(g_lock);
    std::memset(&g_stats, 0, sizeof(g_stats));
}

} // extern "C"

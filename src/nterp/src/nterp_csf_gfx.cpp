#include "nterp_csf_gfx.h"
#include "nterp/nterp_gfx.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "nterp/nterp_mem.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_desc_audit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <thread>
#include <vector>

namespace nterp {

namespace {

static uint64_t reg64(const struct csffw_emu_state *st, uint32_t lo) noexcept {
    return (static_cast<uint64_t>(st->cshwif_regs[lo + 1u]) << 32) |
           static_cast<uint64_t>(st->cshwif_regs[lo]);
}

static float u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}


static float clamp01(float v) noexcept {
    if (std::isnan(v) || v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

static float linear_to_srgb(float c) noexcept {
    c = clamp01(c);
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

static float srgb_to_linear(float c) noexcept {
    c = clamp01(c);
    if (c <= 0.04045f) return c / 12.92f;
    return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

static uint32_t morton_interleave_16x16(uint32_t lx, uint32_t ly) noexcept {
    uint32_t x = lx & 0xFu;
    uint32_t y = ly & 0xFu;
    uint32_t xy = x ^ y;
    uint32_t idx = 0;
    for (uint32_t b = 0; b < 4u; ++b) {
        idx |= ((y >> b) & 1u) << (2u * b);
        idx |= ((xy >> b) & 1u) << (2u * b + 1u);
    }
    return idx;
}

static uint32_t color_format_bpp(uint32_t color_fmt, uint32_t int_fmt = 0u) noexcept {
    if (int_fmt >= 16u && int_fmt <= 20u) {
        switch (color_fmt) {
            case 16u: return 2u;  /* R16F */
            case 17u: return 4u;  /* RG16F */
            case 18u: return 6u;  /* RGB16F */
            case 19u: return 8u;  /* RGBA16F */
            case 20u: return 4u;  /* RG11F_B10F */
            case 5u:  return 8u;  /* RAW64 -> RGBA16F */
            case 7u:  return 16u; /* RAW128 -> RGBA32F */
            default: break;
        }
    }
    switch (color_fmt) {
        case 0u: case 16u: return 1u;
        case 1u: case 17u: case 20u: case 21u: case 28u: case 29u: return 2u;
        case 2u: case 18u: return 3u;
        case 3u: case 19u: case 22u: case 24u: case 25u: return 4u;
        case 4u: return 6u;
        case 5u: return 8u;
        case 6u: return 12u;
        case 7u: return 16u;
        default: return 4u;
    }
}

struct GfxShaderCacheEntry {
    uint32_t as_nr = 0;
    uint64_t shader_va = 0;
    uint64_t bo_gen = 0;
    uint64_t first_word = 0;
    uint64_t code_hash = 0;
    uint64_t lru_tick = 0;
    std::vector<uint8_t> code;
};

struct GfxShaderLruCache {
    static constexpr size_t kSets = 64u;
    static constexpr size_t kWays = 4u;
    static constexpr size_t kCapacity = kSets * kWays; /* 256-entry 4-way set-associative (v159 P9.3) */
    GfxShaderCacheEntry entries[kCapacity];
    uint64_t tick = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
};

static thread_local GfxShaderLruCache tl_gfx_shader_cache;

static uint64_t hash_shader_bytes(const uint8_t *data, size_t n) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 0x100000001b3ULL;
    }
    return h ? h : 1ULL;
}

static size_t scan_gfx_shader(struct vulkend_mem *mem, uint32_t as_nr, uint64_t shader_va,
                              std::vector<uint8_t> &out_code, uint64_t *out_hash = nullptr) {
    out_code.clear();
    if (out_hash) *out_hash = 0ULL;
    if (!mem || shader_va == 0 || (shader_va & 7ULL) != 0) return 0;

    uint64_t bo_gen = 0ULL;
    bool no_mmap = false;
    const bool has_gen = vulkend_mem_lookup_bo_gen(mem, as_nr, shader_va, 8u, &bo_gen, &no_mmap) && bo_gen != 0ULL;
    uint64_t first_word = 0ULL;
    void *fast_ptr = nullptr;
    if (vulkend_mem_lookup_host_range(mem, as_nr, shader_va, 8u, &fast_ptr) && fast_ptr) {
        std::memcpy(&first_word, fast_ptr, 8u);
    } else if (!vulkend_mem_read(mem, as_nr, shader_va, &first_word, 8u, VULKEND_ACCESS_READ).ok) {
        return 0;
    }
    const size_t set_base =
        static_cast<size_t>(((shader_va >> 4) ^ (shader_va >> 10)) & (GfxShaderLruCache::kSets - 1u)) *
        GfxShaderLruCache::kWays;
    if (has_gen) {
        for (size_t w = 0; w < GfxShaderLruCache::kWays; ++w) {
            auto &e = tl_gfx_shader_cache.entries[set_base + w];
            if (e.bo_gen == bo_gen && e.shader_va == shader_va && e.as_nr == as_nr &&
                e.first_word == first_word && !e.code.empty()) {
                bool tail_ok = true;
                if (!no_mmap && e.code.size() >= 16u) {
                    uint64_t cur_last = 0ULL;
                    uint64_t cached_last = 0ULL;
                    std::memcpy(&cached_last, e.code.data() + (e.code.size() - 8u), 8u);
                    void *span_ptr = nullptr;
                    if (vulkend_mem_lookup_host_range(mem, as_nr, shader_va, e.code.size(), &span_ptr) && span_ptr) {
                        std::memcpy(&cur_last, static_cast<const uint8_t *>(span_ptr) + (e.code.size() - 8u), 8u);
                        if (cur_last != cached_last) tail_ok = false;
                    } else if (!vulkend_mem_read(mem, as_nr, shader_va + (e.code.size() - 8u),
                                                 &cur_last, 8u, VULKEND_ACCESS_READ).ok ||
                               cur_last != cached_last) {
                        tail_ok = false;
                    }
                }
                if (tail_ok) {
                    e.lru_tick = ++tl_gfx_shader_cache.tick;
                    tl_gfx_shader_cache.hits++;
                    out_code = e.code;
                    if (out_hash) *out_hash = e.code_hash;
                    return out_code.size();
                }
            }
        }
        tl_gfx_shader_cache.misses++;
    }

    /* P9.3 (v159): Chunked 64-byte (8-instruction) reads on cache miss with 8-byte
     * fallback at page/BO boundaries to cut vulkend_mem_read + csf_lookup_page calls up to 8x. */
    constexpr size_t kChunkInsns = 8u;
    uint64_t chunk[kChunkInsns] = {};
    size_t chunk_valid = 0u;
    size_t max_reachable = 1u;
    for (size_t i = 0; ; ++i) {
        uint64_t raw = first_word;
        if (i > 0u) {
            const size_t in_chunk = i & (kChunkInsns - 1u);
            if (in_chunk == 0u || in_chunk >= chunk_valid) {
                if (in_chunk == 0u &&
                    vulkend_mem_read(mem, as_nr, shader_va + i * 8ULL, chunk, kChunkInsns * 8u,
                                     VULKEND_ACCESS_READ).ok) {
                    chunk_valid = kChunkInsns;
                    raw = chunk[0];
                } else {
                    chunk_valid = 0u;
                    if (!vulkend_mem_read(mem, as_nr, shader_va + i * 8ULL, &raw, 8u,
                                          VULKEND_ACCESS_READ).ok) {
                        break;
                    }
                }
            } else {
                raw = chunk[in_chunk];
            }
            if (raw == 0ULL && i >= max_reachable) {
                break;
            }
        } else {
            /* Prefetch instructions 1..7 in one 56-byte read when possible. */
            if (vulkend_mem_read(mem, as_nr, shader_va + 8ULL, &chunk[1],
                                 (kChunkInsns - 1u) * 8u, VULKEND_ACCESS_READ).ok) {
                chunk[0] = first_word;
                chunk_valid = kChunkInsns;
            } else {
                chunk_valid = 0u;
            }
        }
        const size_t old_sz = out_code.size();
        out_code.resize(old_sz + 8u);
        std::memcpy(out_code.data() + old_sz, &raw, 8u);

        uint32_t iclass = static_cast<uint32_t>((raw >> 52) & 0x1Fu);
        uint32_t op1 = static_cast<uint32_t>((raw >> 48) & 0x0Fu);
        if (iclass == 0x01u && op1 == 0x0Fu) {
            int32_t off = static_cast<int32_t>((raw >> 8) & 0x07FFFFFFu);
            if (off & 0x04000000) off |= ~0x07FFFFFF;
            int64_t target = static_cast<int64_t>(i) + 1LL + static_cast<int64_t>(off);
            if (target >= 0 && static_cast<size_t>(target) + 1u > max_reachable) {
                max_reachable = static_cast<size_t>(target) + 1u;
            }
        }
        uint32_t flow = static_cast<uint32_t>((raw >> 59) & 0x0Fu);
        if (flow == 15u && (i + 1u) >= max_reachable) {
            break;
        }
    }
    const uint64_t ch = out_code.empty() ? 0ULL : hash_shader_bytes(out_code.data(), out_code.size());
    if (out_hash) *out_hash = ch;
    if (has_gen && !out_code.empty()) {
        size_t victim = set_base;
        for (size_t w = 1u; w < GfxShaderLruCache::kWays; ++w) {
            if (tl_gfx_shader_cache.entries[set_base + w].lru_tick <
                tl_gfx_shader_cache.entries[victim].lru_tick) {
                victim = set_base + w;
            }
        }
        auto &e = tl_gfx_shader_cache.entries[victim];
        e.as_nr = as_nr;
        e.shader_va = shader_va;
        e.bo_gen = bo_gen;
        e.first_word = first_word;
        e.code_hash = ch;
        e.lru_tick = ++tl_gfx_shader_cache.tick;
        e.code = out_code;
    }
    return out_code.size();
}

static uint64_t read_spd_shader_va(struct vulkend_mem *mem, uint32_t as_nr, uint64_t spd_va) noexcept {
    spd_va &= 0x0000FFFFFFFFFFFFULL;
    if (!mem || spd_va == 0) return 0;
    uint32_t spd[4] = {};
    if (!vulkend_mem_read(mem, as_nr, spd_va, spd, sizeof(spd), VULKEND_ACCESS_READ).ok) {
        return 0;
    }
    return ((static_cast<uint64_t>(spd[3]) << 32) | spd[2]) & 0x0000FFFFFFFFFFFFULL;
}

static void read_fau_words(struct vulkend_mem *mem, uint32_t as_nr, uint64_t raw_fau,
                           uint32_t out_words[256], uint32_t *out_count) noexcept {
    *out_count = 0;
    uint64_t va = raw_fau & 0x0000FFFFFFFFFFFFULL;
    uint32_t slots64 = static_cast<uint32_t>((raw_fau >> 56) & 0xFFu);
    if (!mem || va == 0) return;
    if (slots64 == 0u) {
        /* Frame Shader DCDs (Pre/Post-Frame) can pass a non-null FAU VA with Count=0 in bits[63:56].
           Read up to 64 words (32 slots) while mapped. */
        uint32_t n = 0;
        for (uint32_t i = 0; i < 64u; ++i) {
            uint32_t w = 0;
            if (!vulkend_mem_read(mem, as_nr, va + i * 4ULL, &w, 4u, VULKEND_ACCESS_READ).ok) break;
            out_words[n++] = w;
        }
        *out_count = n;
        return;
    }
    uint32_t n = std::min<uint32_t>(slots64 * 2u, 256u);
    if (vulkend_mem_read(mem, as_nr, va, out_words, n * sizeof(uint32_t), VULKEND_ACCESS_READ).ok) {
        *out_count = n;
    }
}

static void read_tsd_ptrs(struct vulkend_mem *mem, uint32_t as_nr, uint64_t raw_tsd,
                          uint64_t *out_tls, uint32_t *out_tls_stride, uint64_t *out_wls,
                          int debug_log = 0) noexcept {
    *out_tls = 0;
    if (out_tls_stride) *out_tls_stride = 0;
    *out_wls = 0;
    uint64_t va = raw_tsd & 0x0000FFFFFFFFFFFFULL;
    if (!mem || va == 0) return;
    uint32_t tsd[8] = {};
    if (vulkend_mem_read(mem, as_nr, va, tsd, sizeof(tsd), VULKEND_ACCESS_READ).ok) {
        nterp_decode_tsd_local_storage(tsd, out_tls, out_tls_stride, out_wls);
        if (debug_log >= 3) {
            std::fprintf(stderr, "  [tsd] va=0x%llx mode=%u tls_sz=%u tls=0x%llx stride=%u wls=0x%llx\n",
                         (unsigned long long)va, (tsd[3] >> 28) & 0xFu, tsd[0] & 0x1Fu,
                         (unsigned long long)*out_tls, out_tls_stride ? *out_tls_stride : 0u,
                         (unsigned long long)*out_wls);
        }
    }
}

/* Exact Mali v10 fixed-function blend equation (A + B * C) decoded from 16B Blend descriptor. */
struct MaliBlendDesc {
    uint32_t mode = 1u; /* 0=Shader, 1=Opaque, 2=Fixed-Function, 3=Off */
    uint8_t write_mask = 0xFu;
    bool srgb = false;
    bool alpha_to_one = false;
    float constant = 0.0f;
    uint32_t rgb_fn = 0u;
    uint32_t alpha_fn = 0u;
    uint32_t raw[4] = {};
    uint64_t shader_pc = 0u;
    std::vector<uint8_t> shader_code;
    uint64_t shader_code_hash = 0ULL;
    NterpDecodedShader decoded_shader{};
    bool has_decoded_shader = false;
};

static float eval_mali_blend_ch(uint32_t fn, float src, float dst, float src_a, float dst_a, float cst) noexcept {
    uint32_t op_a = fn & 3u;
    bool neg_a = ((fn >> 3) & 1u) != 0;
    uint32_t op_b = (fn >> 4) & 3u;
    bool neg_b = ((fn >> 7) & 1u) != 0;
    uint32_t op_c = (fn >> 8) & 7u;
    bool inv_c = ((fn >> 11) & 1u) != 0;

    float a = 0.0f;
    if (op_a == 2u) a = src;
    else if (op_a == 3u) a = dst;
    if (neg_a) a = -a;

    float b = 0.0f;
    if (op_b == 0u) b = src - dst;
    else if (op_b == 1u) b = src + dst;
    else if (op_b == 2u) b = src;
    else if (op_b == 3u) b = dst;
    if (neg_b) b = -b;

    float c = 0.0f;
    switch (op_c) {
        case 1u: c = 0.0f; break;
        case 2u: c = src; break;
        case 3u: c = dst; break;
        case 4u: c = src * 2.0f; break;
        case 5u: c = src_a; break;
        case 6u: c = dst_a; break;
        case 7u: c = cst; break;
        default: c = 0.0f; break;
    }
    if (inv_c) c = 1.0f - c;

    return a + b * c;
}

static NterpVec4 mali_blend_shader_cb(const NterpVec4 &src, const NterpVec4 &dst, void *user) noexcept {
    const auto *bd = static_cast<const MaliBlendDesc *>(user);
    if (!bd) return src;
    NterpVec4 s = src;
    if (bd->alpha_to_one) s.w = 1.0f;
    NterpVec4 out = dst;
    if (bd->mode == 3u) { /* Off */
        return dst;
    }
    if (bd->mode == 1u || (bd->mode == 0u && !bd->has_decoded_shader)) { /* Opaque (or Shader mode with null/inline-opaque descriptor) */
        if (bd->write_mask & 1u) out.x = s.x;
        if (bd->write_mask & 2u) out.y = s.y;
        if (bd->write_mask & 4u) out.z = s.z;
        if (bd->write_mask & 8u) out.w = s.w;
        return out;
    }
    /* Fixed-Function A + B * C */
    if (bd->write_mask & 1u) out.x = eval_mali_blend_ch(bd->rgb_fn, s.x, dst.x, s.w, dst.w, bd->constant);
    if (bd->write_mask & 2u) out.y = eval_mali_blend_ch(bd->rgb_fn, s.y, dst.y, s.w, dst.w, bd->constant);
    if (bd->write_mask & 4u) out.z = eval_mali_blend_ch(bd->rgb_fn, s.z, dst.z, s.w, dst.w, bd->constant);
    if (bd->write_mask & 8u) out.w = eval_mali_blend_ch(bd->alpha_fn, s.w, dst.w, s.w, dst.w, bd->constant);
    return out;
}

struct DepthStencilDesc {
    bool stencil_enable = false;
    bool has_raw = false;
    uint32_t raw[8] = {};
    bool depth_write = false;
    bool depth_test = false;
    bool depth_cull_enable = true;
    uint32_t depth_clamp_mode = 2u; /* 0=None, 1=[0,1], 2=Bounds, 3=Bounds+[0,1] */
    uint32_t depth_func = 7u; /* Always */
    bool depth_bias_enable = false;
    float depth_units = 0.0f;
    float depth_factor = 0.0f;
    float depth_bias_clamp = 0.0f;
    uint32_t front_cmp = 7u, front_sfail = 0u, front_dfail = 0u, front_dpass = 0u;
    uint32_t back_cmp = 7u, back_sfail = 0u, back_dfail = 0u, back_dpass = 0u;
    uint8_t front_wmask = 0xFFu, back_wmask = 0xFFu;
    uint8_t front_vmask = 0xFFu, back_vmask = 0xFFu;
    uint8_t front_ref = 0u, back_ref = 0u;
};

static bool eval_func_f(uint32_t func, float a, float b) noexcept {
    switch (func & 7u) {
        case 0u: return false;
        case 1u: return a < b;
        case 2u: return a == b;
        case 3u: return a <= b;
        case 4u: return a > b;
        case 5u: return a != b;
        case 6u: return a >= b;
        case 7u: return true;
        default: return true;
    }
}

static bool eval_func_u8(uint32_t func, uint8_t a, uint8_t b) noexcept {
    switch (func & 7u) {
        case 0u: return false;
        case 1u: return a < b;
        case 2u: return a == b;
        case 3u: return a <= b;
        case 4u: return a > b;
        case 5u: return a != b;
        case 6u: return a >= b;
        case 7u: return true;
        default: return true;
    }
}

static uint8_t apply_stencil_op(uint32_t op, uint8_t cur, uint8_t ref) noexcept {
    switch (op & 7u) {
        case 0u: return cur;
        case 1u: return ref;
        case 2u: return 0u;
        case 3u: return static_cast<uint8_t>(~cur);
        case 4u: return static_cast<uint8_t>(cur + 1u);
        case 5u: return static_cast<uint8_t>(cur - 1u);
        case 6u: return (cur == 255u) ? 255u : static_cast<uint8_t>(cur + 1u);
        case 7u: return (cur == 0u) ? 0u : static_cast<uint8_t>(cur - 1u);
        default: return cur;
    }
}

struct QueuedGfxDraw {
    bool is_fullscreen = false;
    bool is_idvs2 = false;
    uint64_t tiler_va = 0;

    uint64_t pos_shader_va = 0;
    uint64_t vary_shader_va = 0;
    uint64_t frag_shader_va = 0;
    std::vector<uint8_t> pos_code;
    std::vector<uint8_t> vary_code;
    std::vector<uint8_t> frag_code;
    uint64_t pos_code_hash = 0ULL;
    uint64_t vary_code_hash = 0ULL;
    uint64_t frag_code_hash = 0ULL;

    uint64_t pos_srt_va = 0, vary_srt_va = 0, frag_srt_va = 0;
    uint32_t pos_srt_count = 0, vary_srt_count = 0, frag_srt_count = 0;
    uint32_t pos_fau[256] = {}, vary_fau[256] = {}, frag_fau[256] = {};
    uint32_t pos_fau_cnt = 0, vary_fau_cnt = 0, frag_fau_cnt = 0;
    uint64_t pos_tls = 0, pos_wls = 0;
    uint32_t pos_tls_stride = 0;
    uint64_t vary_tls = 0, vary_wls = 0;
    uint32_t vary_tls_stride = 0;
    uint64_t frag_tls = 0, frag_wls = 0;
    uint32_t frag_tls_stride = 0;

    uint32_t first_vertex = 0;
    uint32_t vertex_count = 0;
    uint32_t instance_count = 1;
    uint32_t first_index = 0;
    int32_t base_vertex = 0;
    uint32_t base_instance = 0;
    uint32_t index_array_size = 0;
    uint64_t index_array_va = 0;

    uint32_t scissor_min_x = 0, scissor_min_y = 0;
    uint32_t scissor_max_x = 0xFFFFu, scissor_max_y = 0xFFFFu;
    float min_z = 0.0f, max_z = 1.0f;
    uint64_t occlusion_va = 0;
    uint32_t prim_flags = 0;
    uint32_t dcd_flags0 = 0;
    uint32_t dcd_flags1 = 0x00FF0001u;
    float prim_size = 1.0f;

    uint32_t blend_count = 0;
    MaliBlendDesc blends[8] = {};
    DepthStencilDesc ds{};
};

std::mutex g_gfx_queue_mu;
std::unordered_map<uint64_t, std::vector<QueuedGfxDraw>> g_gfx_queues;

static void parse_blend_and_ds_raw(struct vulkend_mem *mem,
                                   uint32_t as_nr,
                                   uint64_t raw_blend,
                                   uint64_t ds_va,
                                   QueuedGfxDraw &draw) noexcept {
    uint64_t blend_va = raw_blend & 0x0000FFFFFFFFFFF0ULL;
    uint32_t cnt = static_cast<uint32_t>(raw_blend & 0x7u);
    if (cnt == 0u && blend_va != 0) cnt = 1u;
    if (cnt > 8u) cnt = 8u;
    draw.blend_count = cnt;
    for (uint32_t i = 0; i < 8u; ++i) {
        draw.blends[i] = MaliBlendDesc{};
        if (blend_va != 0 && i < cnt) {
            uint32_t b[4] = {};
            if (vulkend_mem_read(mem, as_nr, blend_va + i * 16ULL, b, sizeof(b), VULKEND_ACCESS_READ).ok) {
                uint32_t mode = b[2] & 3u;
                uint8_t cmask = static_cast<uint8_t>((b[1] >> 28) & 0xFu);
                bool enable = ((b[0] >> 9) & 1u) != 0;
                draw.blends[i].mode = mode;
                draw.blends[i].write_mask = (mode == 3u) ? 0u : ((mode == 0u) ? (cmask ? cmask : 0xFu) : (enable ? cmask : (cmask ? cmask : 0xFu)));
                draw.blends[i].srgb = ((b[0] >> 10) & 1u) != 0;
                draw.blends[i].alpha_to_one = ((b[0] >> 8) & 1u) != 0;
                draw.blends[i].constant = static_cast<float>((b[0] >> 16) & 0xFFFFu) / 65535.0f;
                draw.blends[i].rgb_fn = b[1] & 0xFFFu;
                draw.blends[i].alpha_fn = (b[1] >> 12) & 0xFFFu;
                for (int k = 0; k < 4; ++k) draw.blends[i].raw[k] = b[k];
                if (mode == 0u) {
                    uint64_t bs_va = (draw.frag_shader_va & 0xFFFFFFFF00000000ULL) |
                                     static_cast<uint64_t>(b[3] & 0xFFFFFFF0u);
                    draw.blends[i].shader_pc = bs_va;
                    if (bs_va != 0) {
                        scan_gfx_shader(mem, as_nr, bs_va, draw.blends[i].shader_code, &draw.blends[i].shader_code_hash);
                        if (!draw.blends[i].shader_code.empty()) {
                            NterpVulkendAdapter dec_adapter{};
                            draw.blends[i].has_decoded_shader = (dec_adapter.decode_shader(
                                draw.blends[i].shader_code.data(),
                                draw.blends[i].shader_code.size(),
                                11u, &draw.blends[i].decoded_shader) == 0);
                        }
                    }
                }
            }
        }
    }

    ds_va &= 0x0000FFFFFFFFFFFFULL;
    if (ds_va != 0) {
        uint32_t ds[8] = {};
        if (vulkend_mem_read(mem, as_nr, ds_va, ds, sizeof(ds), VULKEND_ACCESS_READ).ok) {
            draw.ds.front_cmp = (ds[0] >> 4) & 7u;
            draw.ds.front_sfail = (ds[0] >> 7) & 7u;
            draw.ds.front_dfail = (ds[0] >> 10) & 7u;
            draw.ds.front_dpass = (ds[0] >> 13) & 7u;
            draw.ds.back_cmp = (ds[0] >> 16) & 7u;
            draw.ds.back_sfail = (ds[0] >> 19) & 7u;
            draw.ds.back_dfail = (ds[0] >> 22) & 7u;
            draw.ds.back_dpass = (ds[0] >> 25) & 7u;
            draw.ds.stencil_enable = ((ds[0] >> 31) & 1u) != 0;
            draw.ds.front_wmask = static_cast<uint8_t>(ds[1] & 0xFFu);
            draw.ds.back_wmask = static_cast<uint8_t>((ds[1] >> 8) & 0xFFu);
            draw.ds.front_vmask = static_cast<uint8_t>((ds[1] >> 16) & 0xFFu);
            draw.ds.back_vmask = static_cast<uint8_t>((ds[1] >> 24) & 0xFFu);
            draw.ds.front_ref = static_cast<uint8_t>(ds[2] & 0xFFu);
            draw.ds.back_ref = static_cast<uint8_t>((ds[2] >> 8) & 0xFFu);
            draw.ds.depth_cull_enable = ((ds[4] >> 22) & 1u) != 0;
            draw.ds.depth_clamp_mode = (ds[4] >> 23) & 3u;
            draw.ds.depth_write = ((ds[4] >> 27) & 1u) != 0;
            draw.ds.depth_bias_enable = ((ds[4] >> 28) & 1u) != 0;
            std::memcpy(&draw.ds.depth_units, &ds[5], sizeof(float));
            std::memcpy(&draw.ds.depth_factor, &ds[6], sizeof(float));
            std::memcpy(&draw.ds.depth_bias_clamp, &ds[7], sizeof(float));
            draw.ds.depth_func = (ds[4] >> 29) & 7u;
            draw.ds.depth_test = (draw.ds.depth_func != 7u) || draw.ds.depth_write;
            draw.ds.has_raw = true;
            for (int k = 0; k < 8; ++k) draw.ds.raw[k] = ds[k];
        }
    }
}

static void parse_blend_and_ds(struct vulkend_mem *mem,
                               uint32_t as_nr,
                               const struct csffw_emu_state *st,
                               QueuedGfxDraw &draw) noexcept {
    parse_blend_and_ds_raw(mem, as_nr, reg64(st, 50u), reg64(st, 52u), draw);
}

template <unsigned MantBits>
static uint32_t nterp_f32_to_ufloat_rte(float f) noexcept {
    static_assert(MantBits == 5u || MantBits == 6u, "only uf10 and uf11 supported");
    constexpr uint32_t kExpMask = 0x1Fu;
    constexpr uint32_t kInf = kExpMask << MantBits;
    constexpr uint32_t kNan = kInf | 1u;
    constexpr uint32_t kShift = 23u - MantBits;
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, 4u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if ((bits & 0x80000000u) != 0u) {
        return (exp == 0xFFu && mant != 0u) ? kNan : 0u;
    }
    if (exp == 0xFFu) {
        return mant ? kNan : kInf;
    }
    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) {
        return kInf;
    }
    if (e <= 0) {
        if (e < -static_cast<int>(MantBits + 1u)) return 0u;
        const uint32_t sig = 0x800000u | mant;
        const uint32_t rshift = kShift + static_cast<uint32_t>(1 - e);
        const uint32_t half = 1u << (rshift - 1u);
        const uint32_t rem = sig & ((1u << rshift) - 1u);
        uint32_t q = sig >> rshift;
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        return q;
    }
    const uint32_t half = 1u << (kShift - 1u);
    const uint32_t rem = mant & ((1u << kShift) - 1u);
    uint32_t q = mant >> kShift;
    if (rem > half || (rem == half && (q & 1u) != 0u)) {
        ++q;
        if (q == (1u << MantBits)) {
            q = 0u;
            ++e;
            if (e >= 31) return kInf;
        }
    }
    return (static_cast<uint32_t>(e) << MantBits) | q;
}

template <unsigned MantBits>
static float nterp_ufloat_to_f32(uint32_t v) noexcept {
    static_assert(MantBits == 5u || MantBits == 6u, "only uf10 and uf11 supported");
    constexpr uint32_t kMantMask = (1u << MantBits) - 1u;
    const uint32_t exp = (v >> MantBits) & 0x1Fu;
    const uint32_t mant = v & kMantMask;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) return 0.0f;
        return std::ldexp(static_cast<float>(mant), -14 - static_cast<int>(MantBits));
    }
    if (exp == 31u) {
        bits = 0x7F800000u | (mant << (23u - MantBits));
    } else {
        bits = ((exp - 15u + 127u) << 23) | (mant << (23u - MantBits));
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4u);
    return out;
}

/* Converts a float RGBA color to Mali writeback format bytes with swizzle & optional sRGB. */
static void pack_rgba_to_wb(const NterpVec4 &c, const uint32_t raw4[4], bool is_raw,
                            uint32_t int_fmt, uint32_t wb_fmt, uint32_t swizzle, bool srgb,
                            uint8_t out_px[16], uint32_t bpp) noexcept {
    std::memset(out_px, 0, 16u);
    if (is_raw || (wb_fmt <= 7u && wb_fmt != 5u && wb_fmt != 7u)) {
        std::memcpy(out_px, raw4, std::min<uint32_t>(bpp, 16u));
        return;
    }
    const bool is_float_int = (int_fmt >= 16u && int_fmt <= 20u);
    if (wb_fmt == 5u) { /* Non-raw RGBA16F (e.g. int_fmt=18) */
        uint16_t h[4] = {
            nterp_f32_to_f16_rte(c.x), nterp_f32_to_f16_rte(c.y),
            nterp_f32_to_f16_rte(c.z), nterp_f32_to_f16_rte(c.w),
        };
        std::memcpy(out_px, h, 8u);
        return;
    }
    if (wb_fmt == 7u) { /* Non-raw RGBA32F */
        float f[4] = { c.x, c.y, c.z, c.w };
        std::memcpy(out_px, f, 16u);
        return;
    }
    float ch[4] = {
        is_float_int ? c.x : (srgb ? linear_to_srgb(c.x) : clamp01(c.x)),
        is_float_int ? c.y : (srgb ? linear_to_srgb(c.y) : clamp01(c.y)),
        is_float_int ? c.z : (srgb ? linear_to_srgb(c.z) : clamp01(c.z)),
        is_float_int ? c.w : clamp01(c.w),
    };
    float sw[4] = { ch[0], ch[1], ch[2], ch[3] };
    if (swizzle != 0u) {
        for (int i = 0; i < 4; ++i) {
            uint32_t s = (swizzle >> (i * 3)) & 7u;
            if (s < 4u) sw[i] = ch[s];
            else if (s == 4u) sw[i] = 0.0f;
            else if (s == 5u) sw[i] = 1.0f;
        }
    }
    if (is_float_int) {
        switch (wb_fmt) {
            case 16u: {
                uint16_t h0 = nterp_f32_to_f16_rte(sw[0]);
                std::memcpy(out_px, &h0, 2u);
                return;
            }
            case 17u: {
                uint16_t h[2] = { nterp_f32_to_f16_rte(sw[0]), nterp_f32_to_f16_rte(sw[1]) };
                std::memcpy(out_px, h, 4u);
                return;
            }
            case 18u: {
                uint16_t h[3] = {
                    nterp_f32_to_f16_rte(sw[0]), nterp_f32_to_f16_rte(sw[1]), nterp_f32_to_f16_rte(sw[2]),
                };
                std::memcpy(out_px, h, 6u);
                return;
            }
            case 19u: {
                uint16_t h[4] = {
                    nterp_f32_to_f16_rte(sw[0]), nterp_f32_to_f16_rte(sw[1]),
                    nterp_f32_to_f16_rte(sw[2]), nterp_f32_to_f16_rte(sw[3]),
                };
                std::memcpy(out_px, h, 8u);
                return;
            }
            case 20u: {
                uint32_t v = (nterp_f32_to_ufloat_rte<6u>(sw[0]) & 0x7FFu) |
                             ((nterp_f32_to_ufloat_rte<6u>(sw[1]) & 0x7FFu) << 11) |
                             ((nterp_f32_to_ufloat_rte<5u>(sw[2]) & 0x3FFu) << 22);
                std::memcpy(out_px, &v, 4u);
                return;
            }
            default:
                break;
        }
    }
    auto u8 = [](float f) -> uint8_t {
        return static_cast<uint8_t>(std::lround(clamp01(f) * 255.0f));
    };
    switch (wb_fmt) {
        case 16u: out_px[0] = u8(sw[0]); break;
        case 17u: out_px[0] = u8(sw[0]); out_px[1] = u8(sw[1]); break;
        case 18u: out_px[0] = u8(sw[0]); out_px[1] = u8(sw[1]); out_px[2] = u8(sw[2]); break;
        case 19u: out_px[0] = u8(sw[0]); out_px[1] = u8(sw[1]); out_px[2] = u8(sw[2]); out_px[3] = u8(sw[3]); break;
        case 20u: {
            uint16_t v = static_cast<uint16_t>(
                (static_cast<uint32_t>(std::lround(sw[0] * 15.0f)) & 0xFu) |
                ((static_cast<uint32_t>(std::lround(sw[1] * 15.0f)) & 0xFu) << 4) |
                ((static_cast<uint32_t>(std::lround(sw[2] * 15.0f)) & 0xFu) << 8) |
                ((static_cast<uint32_t>(std::lround(sw[3] * 15.0f)) & 0xFu) << 12));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        case 21u: {
            uint16_t v = static_cast<uint16_t>(
                (static_cast<uint32_t>(std::lround(sw[0] * 31.0f)) & 0x1Fu) |
                ((static_cast<uint32_t>(std::lround(sw[1] * 63.0f)) & 0x3Fu) << 5) |
                ((static_cast<uint32_t>(std::lround(sw[2] * 31.0f)) & 0x1Fu) << 11));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        case 24u: { /* R10G10B10A2 */
            uint32_t v = (static_cast<uint32_t>(std::lround(sw[0] * 1023.0f)) & 0x3FFu) |
                         ((static_cast<uint32_t>(std::lround(sw[1] * 1023.0f)) & 0x3FFu) << 10) |
                         ((static_cast<uint32_t>(std::lround(sw[2] * 1023.0f)) & 0x3FFu) << 20) |
                         ((static_cast<uint32_t>(std::lround(sw[3] * 3.0f)) & 0x3u) << 30);
            std::memcpy(out_px, &v, 4u);
            break;
        }
        case 25u: { /* A2B10G10R10 */
            uint32_t v = (static_cast<uint32_t>(std::lround(sw[3] * 3.0f)) & 0x3u) |
                         ((static_cast<uint32_t>(std::lround(sw[2] * 1023.0f)) & 0x3FFu) << 2) |
                         ((static_cast<uint32_t>(std::lround(sw[1] * 1023.0f)) & 0x3FFu) << 12) |
                         ((static_cast<uint32_t>(std::lround(sw[0] * 1023.0f)) & 0x3FFu) << 22);
            std::memcpy(out_px, &v, 4u);
            break;
        }
        case 28u: {
            uint16_t v = static_cast<uint16_t>(
                (static_cast<uint32_t>(std::lround(sw[0] * 31.0f)) & 0x1Fu) |
                ((static_cast<uint32_t>(std::lround(sw[1] * 31.0f)) & 0x1Fu) << 5) |
                ((static_cast<uint32_t>(std::lround(sw[2] * 31.0f)) & 0x1Fu) << 10) |
                ((sw[3] >= 0.5f ? 1u : 0u) << 15));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        case 29u: {
            uint16_t v = static_cast<uint16_t>(
                (sw[3] >= 0.5f ? 1u : 0u) |
                ((static_cast<uint32_t>(std::lround(sw[2] * 31.0f)) & 0x1Fu) << 1) |
                ((static_cast<uint32_t>(std::lround(sw[1] * 31.0f)) & 0x1Fu) << 6) |
                ((static_cast<uint32_t>(std::lround(sw[0] * 31.0f)) & 0x1Fu) << 11));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        default:
            out_px[0] = u8(sw[0]); out_px[1] = u8(sw[1]); out_px[2] = u8(sw[2]); out_px[3] = u8(sw[3]);
            break;
    }
}

static NterpVec4 unpack_wb_to_rgba(const uint8_t in_px[16], uint32_t int_fmt, uint32_t wb_fmt,
                                   uint32_t swizzle, bool srgb) noexcept {
    const bool is_float_int = (int_fmt >= 16u && int_fmt <= 20u);
    float sw[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    if (is_float_int && wb_fmt >= 16u && wb_fmt <= 20u) {
        switch (wb_fmt) {
            case 16u: {
                uint16_t h0 = 0u; std::memcpy(&h0, in_px, 2u);
                sw[0] = nterp_f16_to_f32(h0);
                break;
            }
            case 17u: {
                uint16_t h[2] = {}; std::memcpy(h, in_px, 4u);
                sw[0] = nterp_f16_to_f32(h[0]);
                sw[1] = nterp_f16_to_f32(h[1]);
                break;
            }
            case 18u: {
                uint16_t h[3] = {}; std::memcpy(h, in_px, 6u);
                sw[0] = nterp_f16_to_f32(h[0]);
                sw[1] = nterp_f16_to_f32(h[1]);
                sw[2] = nterp_f16_to_f32(h[2]);
                break;
            }
            case 19u: {
                uint16_t h[4] = {}; std::memcpy(h, in_px, 8u);
                sw[0] = nterp_f16_to_f32(h[0]);
                sw[1] = nterp_f16_to_f32(h[1]);
                sw[2] = nterp_f16_to_f32(h[2]);
                sw[3] = nterp_f16_to_f32(h[3]);
                break;
            }
            case 20u: {
                uint32_t v = 0u; std::memcpy(&v, in_px, 4u);
                sw[0] = nterp_ufloat_to_f32<6u>(v & 0x7FFu);
                sw[1] = nterp_ufloat_to_f32<6u>((v >> 11) & 0x7FFu);
                sw[2] = nterp_ufloat_to_f32<5u>((v >> 22) & 0x3FFu);
                sw[3] = 1.0f;
                break;
            }
            default:
                break;
        }
        float ch[4] = { sw[0], sw[1], sw[2], sw[3] };
        if (swizzle != 0u) {
            for (int i = 0; i < 4; ++i) {
                uint32_t s = (swizzle >> (i * 3)) & 7u;
                if (s < 4u) ch[s] = sw[i];
            }
        }
        return {ch[0], ch[1], ch[2], ch[3]};
    }
    switch (wb_fmt) {
        case 16u: sw[0] = in_px[0] / 255.0f; break;
        case 17u: sw[0] = in_px[0] / 255.0f; sw[1] = in_px[1] / 255.0f; break;
        case 18u: sw[0] = in_px[0] / 255.0f; sw[1] = in_px[1] / 255.0f; sw[2] = in_px[2] / 255.0f; break;
        case 19u: sw[0] = in_px[0] / 255.0f; sw[1] = in_px[1] / 255.0f; sw[2] = in_px[2] / 255.0f; sw[3] = in_px[3] / 255.0f; break;
        case 20u: { /* R4G4B4A4 */
            uint16_t v = 0; std::memcpy(&v, in_px, 2u);
            sw[0] = (v & 0xFu) / 15.0f;
            sw[1] = ((v >> 4) & 0xFu) / 15.0f;
            sw[2] = ((v >> 8) & 0xFu) / 15.0f;
            sw[3] = ((v >> 12) & 0xFu) / 15.0f;
            break;
        }
        case 21u: {
            uint16_t v = 0; std::memcpy(&v, in_px, 2u);
            sw[0] = (v & 0x1Fu) / 31.0f;
            sw[1] = ((v >> 5) & 0x3Fu) / 63.0f;
            sw[2] = ((v >> 11) & 0x1Fu) / 31.0f;
            break;
        }
        case 24u: { /* R10G10B10A2 */
            uint32_t v = 0; std::memcpy(&v, in_px, 4u);
            sw[0] = (v & 0x3FFu) / 1023.0f;
            sw[1] = ((v >> 10) & 0x3FFu) / 1023.0f;
            sw[2] = ((v >> 20) & 0x3FFu) / 1023.0f;
            sw[3] = ((v >> 30) & 0x3u) / 3.0f;
            break;
        }
        case 25u: { /* A2B10G10R10 */
            uint32_t v = 0; std::memcpy(&v, in_px, 4u);
            sw[3] = (v & 0x3u) / 3.0f;
            sw[2] = ((v >> 2) & 0x3FFu) / 1023.0f;
            sw[1] = ((v >> 12) & 0x3FFu) / 1023.0f;
            sw[0] = ((v >> 22) & 0x3FFu) / 1023.0f;
            break;
        }
        case 28u: { /* R5G5B5A1 */
            uint16_t v = 0; std::memcpy(&v, in_px, 2u);
            sw[0] = (v & 0x1Fu) / 31.0f;
            sw[1] = ((v >> 5) & 0x1Fu) / 31.0f;
            sw[2] = ((v >> 10) & 0x1Fu) / 31.0f;
            sw[3] = ((v >> 15) & 1u) ? 1.0f : 0.0f;
            break;
        }
        case 29u: { /* A1B5G5R5 */
            uint16_t v = 0; std::memcpy(&v, in_px, 2u);
            sw[3] = (v & 1u) ? 1.0f : 0.0f;
            sw[2] = ((v >> 1) & 0x1Fu) / 31.0f;
            sw[1] = ((v >> 6) & 0x1Fu) / 31.0f;
            sw[0] = ((v >> 11) & 0x1Fu) / 31.0f;
            break;
        }
        default:
            sw[0] = in_px[0] / 255.0f; sw[1] = in_px[1] / 255.0f; sw[2] = in_px[2] / 255.0f; sw[3] = in_px[3] / 255.0f;
            break;
    }
    /* Invert swizzle back to internal RGBA order. */
    float ch[4] = { sw[0], sw[1], sw[2], sw[3] };
    if (swizzle != 0u) {
        for (int i = 0; i < 4; ++i) {
            uint32_t s = (swizzle >> (i * 3)) & 7u;
            if (s < 4u) ch[s] = sw[i];
        }
    }
    if (srgb) {
        ch[0] = srgb_to_linear(ch[0]);
        ch[1] = srgb_to_linear(ch[1]);
        ch[2] = srgb_to_linear(ch[2]);
    }
    return {ch[0], ch[1], ch[2], ch[3]};
}

static NterpVec4 decode_rtd_clear_rgba(uint32_t int_fmt, const uint32_t clr[4], bool srgb = false) noexcept {
    if (int_fmt == 35u || int_fmt == 18u || int_fmt == 19u) { /* RAW64 / RGB16F / RGBA16F: 4x packed f16 in clr[0..1] */
        return { nterp_f16_to_f32(static_cast<uint16_t>(clr[0] & 0xFFFFu)),
                 nterp_f16_to_f32(static_cast<uint16_t>((clr[0] >> 16) & 0xFFFFu)),
                 nterp_f16_to_f32(static_cast<uint16_t>(clr[1] & 0xFFFFu)),
                 nterp_f16_to_f32(static_cast<uint16_t>((clr[1] >> 16) & 0xFFFFu)) };
    }
    if (int_fmt == 16u || int_fmt == 17u) { /* R16F / RG16F */
        return { nterp_f16_to_f32(static_cast<uint16_t>(clr[0] & 0xFFFFu)),
                 (int_fmt == 17u) ? nterp_f16_to_f32(static_cast<uint16_t>((clr[0] >> 16) & 0xFFFFu)) : 0.0f,
                 0.0f, 1.0f };
    }
    if (int_fmt == 20u) { /* RG11F_B10F */
        return { nterp_ufloat_to_f32<6u>(clr[0] & 0x7FFu),
                 nterp_ufloat_to_f32<6u>((clr[0] >> 11) & 0x7FFu),
                 nterp_ufloat_to_f32<5u>((clr[0] >> 22) & 0x3FFu),
                 1.0f };
    }
    if (int_fmt == 0u || int_fmt >= 32u) {
        return { u32_to_f32(clr[0]), u32_to_f32(clr[1]), u32_to_f32(clr[2]), u32_to_f32(clr[3]) };
    }
    uint32_t c0 = clr[0];
    NterpVec4 out{};
    if (int_fmt == 2u) { /* R10G10B10A2 */
        out = { (c0 & 0x3FFu) / 1023.0f, ((c0 >> 10) & 0x3FFu) / 1023.0f,
                ((c0 >> 20) & 0x3FFu) / 1023.0f, ((c0 >> 30) & 0x3u) / 3.0f };
    } else if (int_fmt == 5u) {
        out = { ((c0 >> 5) & 0x1Fu) / 31.0f, ((c0 >> 14) & 0x3Fu) / 63.0f,
                ((c0 >> 25) & 0x1Fu) / 31.0f, 1.0f };
    } else if (int_fmt == 6u) {
        out = { ((c0 >> 5) & 0x1Fu) / 31.0f, ((c0 >> 15) & 0x1Fu) / 31.0f,
                ((c0 >> 25) & 0x1Fu) / 31.0f, ((c0 >> 31) & 1u) ? 1.0f : 0.0f };
    } else if (int_fmt == 4u) {
        out = { ((c0 >> 4) & 0xFu) / 15.0f, ((c0 >> 12) & 0xFu) / 15.0f,
                ((c0 >> 20) & 0xFu) / 15.0f, ((c0 >> 28) & 0xFu) / 15.0f };
    } else {
        out = { (c0 & 0xFFu) / 255.0f, ((c0 >> 8) & 0xFFu) / 255.0f,
                ((c0 >> 16) & 0xFFu) / 255.0f, ((c0 >> 24) & 0xFFu) / 255.0f };
    }
    /* Valhall stores sRGB-encoded RGB values directly in normalized fixed-point tile buffers
     * when RTD word1 bit 14 (srgb) is set. Decode to linear so downstream host Vulkan
     * VK_FORMAT_*_SRGB clear and nterp writeback (linear_to_srgb) do not double-encode. */
    if (srgb) {
        out.x = srgb_to_linear(out.x);
        out.y = srgb_to_linear(out.y);
        out.z = srgb_to_linear(out.z);
    }
    return out;
}

struct RtDescInfo {
    bool valid = false;
    bool write_en = false;
    bool clean_write = false;
    bool is_raw = false;
    bool srgb = false;
    bool afbc_ytr = false;
    bool afbc_split = false;
    bool afbc_wide = false;
    uint32_t int_fmt = 1u;
    uint32_t wb_fmt = 19u;
    uint32_t blk_fmt = 2u;
    uint32_t swizzle = 0u;
    uint32_t bpp = 4u;
    uint32_t row_stride = 0u;
    uint32_t wb_msaa = 0u;
    uint32_t surface_stride = 0u;
    uint32_t afbc_body_offset = 0u;
    uint64_t dst_va = 0u;
    uint32_t clr[4] = {};
    NterpVec4 clear_rgba{};
};

struct HostFb {
    uint32_t width = 0, height = 0;
    uint32_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
    uint32_t rt_count = 0;
    uint32_t zs_fmt = 0;
    uint32_t layer_index = 0;
    uint64_t frame_argument = 0;
    uint32_t sample_count = 1;
    uint32_t cur_sample_id = 0;
    RtDescInfo rts[8] = {};
    std::vector<NterpVec4> color[8];
    std::vector<NterpVec4> msaa_color[8];
    std::vector<uint32_t> raw_color[8]; /* 4 u32s per pixel for raw/integer RTs */
    std::vector<float> depth;
    std::vector<uint8_t> stencil;
};

static void msaa_sample_offset(uint32_t sample_count, uint32_t s, float *ox, float *oy) noexcept {
    static constexpr float kPos2[2][2] = {{0.75f, 0.75f}, {0.25f, 0.25f}};
    static constexpr float kPos4[4][2] = {
        {0.375f, 0.125f}, {0.875f, 0.375f}, {0.125f, 0.625f}, {0.625f, 0.875f}
    };
    static constexpr float kPos8[8][2] = {
        {0.5625f, 0.3125f}, {0.4375f, 0.6875f}, {0.8125f, 0.5625f}, {0.3125f, 0.1875f},
        {0.1875f, 0.8125f}, {0.0625f, 0.4375f}, {0.6875f, 0.9375f}, {0.9375f, 0.0625f}
    };
    if (sample_count == 2u && s < 2u) { *ox = kPos2[s][0]; *oy = kPos2[s][1]; return; }
    if (sample_count == 4u && s < 4u) { *ox = kPos4[s][0]; *oy = kPos4[s][1]; return; }
    if (sample_count == 8u && s < 8u) { *ox = kPos8[s][0]; *oy = kPos8[s][1]; return; }
    uint32_t g = (sample_count == 16u) ? 4u : 1u;
    *ox = (static_cast<float>(s % g) + 0.5f) / static_cast<float>(g);
    *oy = (static_cast<float>((s / g) % g) + 0.5f) / static_cast<float>(g);
}

static void exec_fragment_quad(NterpVulkendAdapter &adapter,
                               const vulkend_dispatch_ctx_t &frag_dctx,
                               const NterpDecodedShader &frag_shader,
                               const QueuedGfxDraw &draw,
                               const NterpQuadContext &quad,
                               const uint32_t tri_vidx[3],
                               bool front_facing,
                               std::vector<uint8_t> *vary_buf,
                               uint32_t vary_stride,
                               HostFb &fb,
                               uint64_t &occlusion_passed,
                               const uint16_t *sample_cov = nullptr,
                               uint32_t prim_id = 0u) noexcept {
    if (quad.coverage_mask == 0u) return;

    uint8_t live_mask = quad.coverage_mask;
    uint32_t px_idx[4] = {};
    for (uint8_t l = 0; l < 4u; ++l) {
        uint32_t px = quad.quad_x + (l & 1u);
        uint32_t py = quad.quad_y + ((l >> 1) & 1u);
        if (px < fb.width && py < fb.height) {
            px_idx[l] = py * fb.width + px;
        } else {
            live_mask &= static_cast<uint8_t>(~(1u << l));
        }
    }
    if (live_mask == 0u) return;

    auto clamp_draw_depth = [&draw, &fb](float z) noexcept {
        if (draw.ds.depth_clamp_mode == 2u || draw.ds.depth_clamp_mode == 3u) {
            if (std::isfinite(draw.min_z) && std::isfinite(draw.max_z) &&
                (draw.min_z != 0.0f || draw.max_z != 0.0f)) {
                float lo = std::min(draw.min_z, draw.max_z);
                float hi = std::max(draw.min_z, draw.max_z);
                z = std::clamp(z, lo, hi);
            }
        }
        if (draw.ds.depth_clamp_mode == 1u || draw.ds.depth_clamp_mode == 3u || fb.zs_fmt != 14u) {
            z = clamp01(z);
        }
        return z;
    };

    /* Mali v10 DCD Flags 0 bits [5:4] = ZS Update Operation (0=Force Early, 2=Weak Early, 3=Force Late). */
    const uint32_t zs_update_op = (draw.dcd_flags0 >> 4) & 3u;
    const bool force_early_zs = (zs_update_op == 0u);
    if (force_early_zs && (draw.ds.stencil_enable || draw.ds.depth_test || draw.ds.depth_write)) {
        for (uint8_t l = 0; l < 4u; ++l) {
            if (((live_mask >> l) & 1u) == 0u) continue;
            uint32_t idx = px_idx[l];
            float fz = clamp_draw_depth(quad.depth[l]);
            bool z_pass = true;
            if (draw.ds.stencil_enable) {
                uint32_t scmp = front_facing ? draw.ds.front_cmp : draw.ds.back_cmp;
                uint8_t sref = front_facing ? draw.ds.front_ref : draw.ds.back_ref;
                uint8_t svmask = front_facing ? draw.ds.front_vmask : draw.ds.back_vmask;
                uint8_t swmask = front_facing ? draw.ds.front_wmask : draw.ds.back_wmask;
                uint8_t cur_s = fb.stencil[idx];
                if (!eval_func_u8(scmp, static_cast<uint8_t>(sref & svmask), static_cast<uint8_t>(cur_s & svmask))) {
                    uint32_t op = front_facing ? draw.ds.front_sfail : draw.ds.back_sfail;
                    uint8_t ns = apply_stencil_op(op, cur_s, sref);
                    fb.stencil[idx] = static_cast<uint8_t>((cur_s & ~swmask) | (ns & swmask));
                    live_mask &= static_cast<uint8_t>(~(1u << l));
                    continue;
                }
            }
            if (draw.ds.depth_test) {
                z_pass = eval_func_f(draw.ds.depth_func, fz, fb.depth[idx]);
            }
            if (draw.ds.stencil_enable) {
                uint8_t sref = front_facing ? draw.ds.front_ref : draw.ds.back_ref;
                uint8_t swmask = front_facing ? draw.ds.front_wmask : draw.ds.back_wmask;
                uint8_t cur_s = fb.stencil[idx];
                uint32_t op = z_pass ? (front_facing ? draw.ds.front_dpass : draw.ds.back_dpass)
                                     : (front_facing ? draw.ds.front_dfail : draw.ds.back_dfail);
                uint8_t ns = apply_stencil_op(op, cur_s, sref);
                fb.stencil[idx] = static_cast<uint8_t>((cur_s & ~swmask) | (ns & swmask));
            }
            if (!z_pass) {
                live_mask &= static_cast<uint8_t>(~(1u << l));
                continue;
            }
            if (draw.ds.depth_write) {
                fb.depth[idx] = fz;
            }
        }
        if (live_mask == 0u) return;
    }

    NterpGfxStageCtx gfx_ctx{};
    gfx_ctx.stage = NterpGfxStageCtx::Stage::FRAGMENT;
    gfx_ctx.vary_buf = vary_buf;
    gfx_ctx.vary_stride = vary_stride;
    gfx_ctx.quad = &quad;
    gfx_ctx.tri_vidx[0] = tri_vidx[0];
    gfx_ctx.tri_vidx[1] = tri_vidx[1];
    gfx_ctx.tri_vidx[2] = tri_vidx[2];
    gfx_ctx.front_facing = front_facing;
    gfx_ctx.sample_mask = draw.dcd_flags1 & 0xFFFFu;
    if (gfx_ctx.sample_mask == 0u) gfx_ctx.sample_mask = 0xFFFFu;
    gfx_ctx.rt_count = fb.rt_count;

    for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
        gfx_ctx.rt_internal_fmt[rt] = fb.rts[rt].int_fmt;
        gfx_ctx.rt_is_raw[rt] = fb.rts[rt].is_raw ? 1u : 0u;
        gfx_ctx.rt_blend[rt].blend_enable = true;
        gfx_ctx.rt_blend[rt].write_mask = draw.blends[rt].write_mask;
        gfx_ctx.rt_blend[rt].blend_shader = mali_blend_shader_cb;
        gfx_ctx.rt_blend[rt].blend_shader_user = const_cast<MaliBlendDesc *>(&draw.blends[rt]);
        if (draw.blends[rt].mode == 0u && draw.blends[rt].has_decoded_shader) {
            gfx_ctx.rt_blend_shader[rt] = &draw.blends[rt].decoded_shader;
            gfx_ctx.rt_blend_shader_va[rt] = draw.blends[rt].shader_pc;
        }
        for (uint8_t l = 0; l < 4u; ++l) {
            if ((live_mask >> l) & 1u) {
                gfx_ctx.rt_color[rt][l] = fb.color[rt][px_idx[l]];
                if (fb.rts[rt].is_raw) {
                    std::memcpy(gfx_ctx.rt_raw[rt][l], &fb.raw_color[rt][px_idx[l] * 4u], 16u);
                }
            }
        }
    }
    for (uint8_t l = 0; l < 4u; ++l) {
        gfx_ctx.frag_depth[l] = quad.depth[l];
        gfx_ctx.frag_stencil[l] = ((live_mask >> l) & 1u) ? fb.stencil[px_idx[l]] : 0u;
    }

    static thread_local NterpWarpState warp{};
    warp.gpu_arch = frag_shader.arch;
    warp.num_lanes = 4u;
    warp.pc = 0u;
    warp.scoreboard_pending = 0u;
    std::memset(warp.gpr, 0, 4u * sizeof(warp.gpr[0]));
    bool is_point_draw = ((draw.prim_flags & 0xFu) == 1u);
    warp.active_mask = is_point_draw ? live_mask : 0xFu;
    warp.discard_mask = is_point_draw ? 0u : static_cast<uint32_t>((~live_mask) & 0xFu);
    warp.specials.resource_table_pointer = frag_dctx.srt_va;
    warp.specials.shader_base_va = draw.frag_shader_va;
    warp.specials.thread_local_pointer = draw.frag_tls;
    warp.specials.tls_stride_bytes = draw.frag_tls_stride;
    warp.specials.workgroup_local_pointer = draw.frag_wls;
    for (uint32_t rt = 0; rt < 8u; ++rt) {
        warp.specials.blend_descriptor[rt] =
            (static_cast<uint64_t>(draw.blends[rt].raw[3]) << 32) | draw.blends[rt].raw[2];
    }
    if (frag_dctx.fau_words && frag_dctx.fau_word_count > 0) {
        uint32_t n = std::min<uint32_t>(frag_dctx.fau_word_count, kNterpFauWords);
        std::memcpy(warp.fau_uniforms, frag_dctx.fau_words, n * sizeof(uint32_t));
    }
    for (uint8_t l = 0; l < 4u; ++l) {
        uint32_t px = quad.quad_x + (l & 1u);
        uint32_t py = quad.quad_y + ((l >> 1) & 1u);
        const uint32_t lane_cov = ((live_mask >> l) & 1u) ? 0x0000FFFFu : 0u;
        warp.gpr[l][57] = prim_id;
        warp.gpr[l][58] = front_facing ? 0u : 1u;
        warp.gpr[l][59] = ((py & 0xFFFFu) << 16) | (px & 0xFFFFu);
        warp.gpr[l][60] = lane_cov;
        warp.gpr[l][61] = lane_cov | ((fb.cur_sample_id & 0x1Fu) << 16);
        warp.gpr[l][62] = static_cast<uint32_t>(fb.frame_argument & 0xFFFFFFFFULL);
        warp.gpr[l][63] = static_cast<uint32_t>(fb.frame_argument >> 32);
    }

    if (adapter.execute_graphics_warp(&frag_dctx, frag_shader, warp, &gfx_ctx) != 0) {
        static int f_logged = 0;
        if (f_logged < 3) {
            f_logged++;
            std::fprintf(stderr, "  [gfx_frag_fault] fault=%u pc=0x%llx va=0x%llx\n",
                         static_cast<unsigned>(adapter.last_fault),
                         static_cast<unsigned long long>(adapter.last_fault_pc),
                         static_cast<unsigned long long>(adapter.last_fault_va));
        }
        return;
    }

    /* Commit surviving pixels after discard + depth/stencil test. */
    uint8_t surviving = static_cast<uint8_t>(live_mask & (~gfx_ctx.discard_mask) & (~warp.discard_mask));
    struct NterpTracePx {
        bool enabled = false;
        uint32_t x = 0, y = 0;
        NterpTracePx() {
            const char *env = std::getenv("PANTHOR_NTERP_TRACE_PX");
            if (env && std::sscanf(env, "%u,%u", &x, &y) == 2) enabled = true;
        }
    };
    static const NterpTracePx kTracePx;
    if (kTracePx.enabled) {
        for (uint8_t l = 0; l < 4u; ++l) {
            uint32_t px = quad.quad_x + (l & 1u);
            uint32_t py = quad.quad_y + ((l >> 1) & 1u);
            if (px == kTracePx.x && py == kTracePx.y && ((surviving >> l) & 1u)) {
                auto c = gfx_ctx.rt_color[0][l];
                std::fprintf(stderr,
                    "[nterp_trace_px] (%u,%u) frag_va=0x%llx insns=%zu rt0=(%.7f,%.7f,%.7f,%.7f) "
                    "bary=(%.6f,%.6f,%.6f) fau_n=%u\n",
                    px, py, static_cast<unsigned long long>(draw.frag_shader_va),
                    frag_shader.insns.size(), c.x, c.y, c.z, c.w,
                    quad.bary[l][0], quad.bary[l][1], quad.bary[l][2],
                    frag_dctx.fau_word_count);
                if (frag_dctx.fau_words && frag_dctx.fau_word_count > 0 && frag_shader.insns.size() > 1000) {
                    static int fau_dumped = 0;
                    if (fau_dumped < 1) {
                        fau_dumped++;
                        uint32_t nf = std::min<uint32_t>(frag_dctx.fau_word_count, 64u);
                        std::fprintf(stderr, "[nterp_trace_fau] n=%u", nf);
                        for (uint32_t fi = 0; fi < nf; ++fi) {
                            float fv = 0.0f;
                            std::memcpy(&fv, &frag_dctx.fau_words[fi], 4);
                            std::fprintf(stderr, " [%u]=0x%08x(%.6g)", fi, frag_dctx.fau_words[fi], fv);
                        }
                        std::fprintf(stderr, "\n");
                    }
                }
            }
        }
    }
    for (uint8_t l = 0; l < 4u; ++l) {
        if (((surviving >> l) & 1u) == 0u) continue;
        uint32_t idx = px_idx[l];
        float fz = clamp_draw_depth(gfx_ctx.frag_depth[l]);
        bool z_pass = true;
        bool s_pass = true;

        if (!force_early_zs) {
            if (draw.ds.stencil_enable) {
                uint32_t scmp = front_facing ? draw.ds.front_cmp : draw.ds.back_cmp;
                uint8_t sref = front_facing ? draw.ds.front_ref : draw.ds.back_ref;
                uint8_t svmask = front_facing ? draw.ds.front_vmask : draw.ds.back_vmask;
                uint8_t swmask = front_facing ? draw.ds.front_wmask : draw.ds.back_wmask;
                uint8_t cur_s = fb.stencil[idx];
                s_pass = eval_func_u8(scmp, static_cast<uint8_t>(sref & svmask), static_cast<uint8_t>(cur_s & svmask));
                if (!s_pass) {
                    uint32_t op = front_facing ? draw.ds.front_sfail : draw.ds.back_sfail;
                    uint8_t ns = apply_stencil_op(op, cur_s, sref);
                    fb.stencil[idx] = static_cast<uint8_t>((cur_s & ~swmask) | (ns & swmask));
                    continue;
                }
            }
            if (draw.ds.depth_test) {
                z_pass = eval_func_f(draw.ds.depth_func, fz, fb.depth[idx]);
            }
            if (draw.ds.stencil_enable) {
                uint8_t sref = front_facing ? draw.ds.front_ref : draw.ds.back_ref;
                uint8_t swmask = front_facing ? draw.ds.front_wmask : draw.ds.back_wmask;
                uint8_t cur_s = fb.stencil[idx];
                uint32_t op = z_pass ? (front_facing ? draw.ds.front_dpass : draw.ds.back_dpass)
                                     : (front_facing ? draw.ds.front_dfail : draw.ds.back_dfail);
                uint8_t ns = apply_stencil_op(op, cur_s, sref);
                fb.stencil[idx] = static_cast<uint8_t>((cur_s & ~swmask) | (ns & swmask));
            }
            if (!z_pass) continue;

            if (draw.ds.depth_write) {
                fb.depth[idx] = fz;
            }
        }
        occlusion_passed++;

        uint32_t rt_mask = (draw.dcd_flags1 >> 16) & 0xFFu;
        if (rt_mask == 0u) rt_mask = 0xFFu;
        for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
            if (((rt_mask >> rt) & 1u) == 0u) continue;
            if (((gfx_ctx.rt_written[rt] >> l) & 1u) == 0u) continue;
            if (fb.rts[rt].is_raw) {
                std::memcpy(&fb.raw_color[rt][idx * 4u], gfx_ctx.rt_raw[rt][l], 16u);
            } else {
                fb.color[rt][idx] = gfx_ctx.rt_color[rt][l];
                if (!fb.msaa_color[rt].empty() && fb.sample_count > 1u) {
                    const uint16_t smask = sample_cov
                        ? sample_cov[l]
                        : static_cast<uint16_t>((1u << fb.sample_count) - 1u);
                    for (uint32_t s = 0; s < fb.sample_count; ++s) {
                        if ((smask >> s) & 1u) {
                            fb.msaa_color[rt][idx * fb.sample_count + s] = gfx_ctx.rt_color[rt][l];
                        }
                    }
                }
            }
        }
    }
}

static thread_local uint32_t tl_lockstep_quad_stride = 1u;

static void rasterize_triangle_live(NterpVulkendAdapter &adapter,
                                    const vulkend_dispatch_ctx_t &frag_dctx,
                                    const NterpDecodedShader &frag_shader,
                                    const QueuedGfxDraw &draw,
                                    const NterpScreenVertex &v0,
                                    const NterpScreenVertex &v1,
                                    const NterpScreenVertex &v2,
                                    const uint32_t tri_vidx[3],
                                    std::vector<uint8_t> *vary_buf,
                                    uint32_t vary_stride,
                                    HostFb &fb,
                                    uint64_t &occlusion_passed,
                                    uint32_t prim_id = 0u) noexcept {
    float area2 = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
    if (std::fabs(area2) < 1e-8f) return;

    bool front_ccw = ((draw.dcd_flags0 >> 16) & 1u) != 0;
    bool cull_front = ((draw.dcd_flags0 >> 17) & 1u) != 0;
    bool cull_back = ((draw.dcd_flags0 >> 18) & 1u) != 0;
    bool is_front = front_ccw ? (area2 < 0.0f) : (area2 > 0.0f);
    if ((is_front && cull_front) || (!is_front && cull_back)) return;

    float inv_area = 1.0f / area2;
    float sign = (area2 > 0.0f) ? 1.0f : -1.0f;

    auto edge = [](float ax, float ay, float bx, float by, float px, float py) noexcept {
        return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
    };
    auto is_top_left = [sign](float ax, float ay, float bx, float by) noexcept {
        float dx = (bx - ax) * sign;
        float dy = (by - ay) * sign;
        return (dy < 0.0f) || (dy == 0.0f && dx > 0.0f);
    };
    bool tl0 = is_top_left(v1.x, v1.y, v2.x, v2.y);
    bool tl1 = is_top_left(v2.x, v2.y, v0.x, v0.y);
    bool tl2 = is_top_left(v0.x, v0.y, v1.x, v1.y);

    int32_t clip_x0 = static_cast<int32_t>(std::max(fb.min_x, draw.scissor_min_x));
    int32_t clip_y0 = static_cast<int32_t>(std::max(fb.min_y, draw.scissor_min_y));
    int32_t clip_x1 = static_cast<int32_t>(std::min(fb.max_x, draw.scissor_max_x));
    int32_t clip_y1 = static_cast<int32_t>(std::min(fb.max_y, draw.scissor_max_y));

    struct NterpRoiFilter {
        bool enabled = false;
        int32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        NterpRoiFilter() {
            const char *env = std::getenv("PANTHOR_NTERP_ROI");
            if (env && std::sscanf(env, "%d,%d,%d,%d", &x0, &y0, &x1, &y1) == 4) {
                enabled = true;
            }
        }
    };
    static const NterpRoiFilter kRoi;
    if (kRoi.enabled) {
        clip_x0 = std::max(clip_x0, kRoi.x0);
        clip_y0 = std::max(clip_y0, kRoi.y0);
        clip_x1 = std::min(clip_x1, kRoi.x1);
        clip_y1 = std::min(clip_y1, kRoi.y1);
    }

    int32_t min_x = std::max(clip_x0, static_cast<int32_t>(std::floor(std::min({v0.x, v1.x, v2.x}))));
    int32_t min_y = std::max(clip_y0, static_cast<int32_t>(std::floor(std::min({v0.y, v1.y, v2.y}))));
    int32_t max_x = std::min(clip_x1, static_cast<int32_t>(std::ceil(std::max({v0.x, v1.x, v2.x}))));
    int32_t max_y = std::min(clip_y1, static_cast<int32_t>(std::ceil(std::max({v0.y, v1.y, v2.y}))));
    if (min_x > max_x || min_y > max_y) return;

    uint32_t qx0 = static_cast<uint32_t>(min_x) & ~1u;
    uint32_t qy0 = static_cast<uint32_t>(min_y) & ~1u;
    uint32_t qx1 = static_cast<uint32_t>(max_x) & ~1u;
    uint32_t qy1 = static_cast<uint32_t>(max_y) & ~1u;

    const uint32_t ls_qstep = tl_lockstep_quad_stride;
    for (uint32_t qy = qy0; qy <= qy1; qy += 2u) {
        if (ls_qstep > 1u && (((qy >> 1) % ls_qstep) != 0u)) continue;
        for (uint32_t qx = qx0; qx <= qx1; qx += 2u) {
            if (ls_qstep > 1u && (((qx >> 1) % ls_qstep) != 0u)) continue;
            NterpQuadContext quad{};
            quad.quad_x = qx;
            quad.quad_y = qy;
            quad.tri[0] = &v0;
            quad.tri[1] = &v1;
            quad.tri[2] = &v2;

            uint16_t sample_cov[4] = {0u, 0u, 0u, 0u};
            const bool use_msaa = (fb.sample_count > 1u && fb.sample_count <= 16u);
            for (uint8_t l = 0; l < 4u; ++l) {
                uint32_t px = qx + (l & 1u);
                uint32_t py = qy + ((l >> 1) & 1u);
                float sx = static_cast<float>(px) + 0.5f;
                float sy = static_cast<float>(py) + 0.5f;

                float e0 = edge(v1.x, v1.y, v2.x, v2.y, sx, sy);
                float e1 = edge(v2.x, v2.y, v0.x, v0.y, sx, sy);
                float e2 = edge(v0.x, v0.y, v1.x, v1.y, sx, sy);

                quad.bary[l][0] = e0 * inv_area;
                quad.bary[l][1] = e1 * inv_area;
                quad.bary[l][2] = e2 * inv_area;
                quad.depth[l] = quad.bary[l][0] * v0.z + quad.bary[l][1] * v1.z + quad.bary[l][2] * v2.z;

                const bool in_clip =
                    static_cast<int32_t>(px) >= clip_x0 && static_cast<int32_t>(px) <= clip_x1 &&
                    static_cast<int32_t>(py) >= clip_y0 && static_cast<int32_t>(py) <= clip_y1;
                if (!in_clip) continue;
                if (use_msaa) {
                    uint16_t sm = 0u;
                    for (uint32_t s = 0; s < fb.sample_count; ++s) {
                        float ox = 0.5f, oy = 0.5f;
                        msaa_sample_offset(fb.sample_count, s, &ox, &oy);
                        float me0 = edge(v1.x, v1.y, v2.x, v2.y, static_cast<float>(px) + ox, static_cast<float>(py) + oy) * sign;
                        float me1 = edge(v2.x, v2.y, v0.x, v0.y, static_cast<float>(px) + ox, static_cast<float>(py) + oy) * sign;
                        float me2 = edge(v0.x, v0.y, v1.x, v1.y, static_cast<float>(px) + ox, static_cast<float>(py) + oy) * sign;
                        if ((me0 > 0.0f || (me0 == 0.0f && tl0)) &&
                            (me1 > 0.0f || (me1 == 0.0f && tl1)) &&
                            (me2 > 0.0f || (me2 == 0.0f && tl2))) {
                            sm |= static_cast<uint16_t>(1u << s);
                        }
                    }
                    sample_cov[l] = sm;
                    if (sm != 0u) quad.coverage_mask |= static_cast<uint8_t>(1u << l);
                } else {
                    float se0 = e0 * sign;
                    float se1 = e1 * sign;
                    float se2 = e2 * sign;
                    bool inside = (se0 > 0.0f || (se0 == 0.0f && tl0)) &&
                                  (se1 > 0.0f || (se1 == 0.0f && tl1)) &&
                                  (se2 > 0.0f || (se2 == 0.0f && tl2));
                    if (inside) quad.coverage_mask |= static_cast<uint8_t>(1u << l);
                }
            }
            if (quad.coverage_mask != 0u) {
                exec_fragment_quad(adapter, frag_dctx, frag_shader, draw, quad, tri_vidx,
                                   is_front, vary_buf, vary_stride, fb, occlusion_passed,
                                   use_msaa ? sample_cov : nullptr, prim_id);
            }
        }
    }
}

static void rasterize_point_live(NterpVulkendAdapter &adapter,
                                 const vulkend_dispatch_ctx_t &frag_dctx,
                                 const NterpDecodedShader &frag_shader,
                                 const QueuedGfxDraw &draw,
                                 const NterpScreenVertex &v,
                                 uint32_t vidx,
                                 std::vector<uint8_t> *vary_buf,
                                 uint32_t vary_stride,
                                 HostFb &fb,
                                 uint64_t &occlusion_passed) noexcept {
    int32_t clip_x0 = static_cast<int32_t>(std::max(fb.min_x, draw.scissor_min_x));
    int32_t clip_y0 = static_cast<int32_t>(std::max(fb.min_y, draw.scissor_min_y));
    int32_t clip_x1 = static_cast<int32_t>(std::min(fb.max_x, draw.scissor_max_x));
    int32_t clip_y1 = static_cast<int32_t>(std::min(fb.max_y, draw.scissor_max_y));
    if (clip_x0 > clip_x1 || clip_y0 > clip_y1) return;

    float ps = (std::isfinite(v.point_size) && v.point_size > 1.0f) ? v.point_size : 1.0f;
    if (ps <= 1.0f) {
        int32_t px = static_cast<int32_t>(std::floor(v.x));
        int32_t py = static_cast<int32_t>(std::floor(v.y));
        if (px < clip_x0 || px > clip_x1 || py < clip_y0 || py > clip_y1) return;

        NterpQuadContext quad{};
        quad.quad_x = static_cast<uint32_t>(px) & ~1u;
        quad.quad_y = static_cast<uint32_t>(py) & ~1u;
        quad.tri[0] = &v; quad.tri[1] = &v; quad.tri[2] = &v;
        uint8_t lane = static_cast<uint8_t>(((py & 1) << 1) | (px & 1));
        quad.coverage_mask = static_cast<uint8_t>(1u << lane);
        for (uint8_t l = 0; l < 4u; ++l) {
            quad.bary[l][0] = 1.0f; quad.bary[l][1] = 0.0f; quad.bary[l][2] = 0.0f;
            quad.depth[l] = v.z;
        }
        uint32_t tv[3] = {vidx, vidx, vidx};
        exec_fragment_quad(adapter, frag_dctx, frag_shader, draw, quad, tv, true,
                           vary_buf, vary_stride, fb, occlusion_passed);
        return;
    }

    float half = 0.5f * ps;
    float x_lo = v.x - half, x_hi = v.x + half;
    float y_lo = v.y - half, y_hi = v.y + half;
    int32_t min_x = std::max(clip_x0, static_cast<int32_t>(std::floor(x_lo)));
    int32_t max_x = std::min(clip_x1, static_cast<int32_t>(std::ceil(x_hi)));
    int32_t min_y = std::max(clip_y0, static_cast<int32_t>(std::floor(y_lo)));
    int32_t max_y = std::min(clip_y1, static_cast<int32_t>(std::ceil(y_hi)));
    if (min_x > max_x || min_y > max_y) return;

    uint32_t qx0 = static_cast<uint32_t>(min_x) & ~1u;
    uint32_t qy0 = static_cast<uint32_t>(min_y) & ~1u;
    uint32_t qx1 = static_cast<uint32_t>(max_x) & ~1u;
    uint32_t qy1 = static_cast<uint32_t>(max_y) & ~1u;
    uint32_t tv[3] = {vidx, vidx, vidx};
    for (uint32_t qy = qy0; qy <= qy1; qy += 2u) {
        for (uint32_t qx = qx0; qx <= qx1; qx += 2u) {
            NterpQuadContext quad{};
            quad.quad_x = qx;
            quad.quad_y = qy;
            quad.tri[0] = &v; quad.tri[1] = &v; quad.tri[2] = &v;
            for (uint8_t l = 0; l < 4u; ++l) {
                int32_t px = static_cast<int32_t>(qx + (l & 1u));
                int32_t py = static_cast<int32_t>(qy + ((l >> 1) & 1u));
                quad.bary[l][0] = 1.0f; quad.bary[l][1] = 0.0f; quad.bary[l][2] = 0.0f;
                quad.depth[l] = v.z;
                if (px >= clip_x0 && px <= clip_x1 && py >= clip_y0 && py <= clip_y1) {
                    float cx = static_cast<float>(px) + 0.5f;
                    float cy = static_cast<float>(py) + 0.5f;
                    if (cx >= x_lo && cx < x_hi && cy >= y_lo && cy < y_hi) {
                        quad.coverage_mask |= static_cast<uint8_t>(1u << l);
                    }
                }
            }
            if (quad.coverage_mask != 0u) {
                exec_fragment_quad(adapter, frag_dctx, frag_shader, draw, quad, tv, true,
                                   vary_buf, vary_stride, fb, occlusion_passed);
            }
        }
    }
}

static void rasterize_line_live(NterpVulkendAdapter &adapter,
                                const vulkend_dispatch_ctx_t &frag_dctx,
                                const NterpDecodedShader &frag_shader,
                                const QueuedGfxDraw &draw,
                                const NterpScreenVertex &v0,
                                const NterpScreenVertex &v1,
                                uint32_t vi0, uint32_t vi1,
                                std::vector<uint8_t> *vary_buf,
                                uint32_t vary_stride,
                                HostFb &fb,
                                uint64_t &occlusion_passed) noexcept {
    float dx = v1.x - v0.x;
    float dy = v1.y - v0.y;
    int32_t steps = static_cast<int32_t>(std::ceil(std::max(std::fabs(dx), std::fabs(dy))));
    if (steps <= 0) {
        rasterize_point_live(adapter, frag_dctx, frag_shader, draw, v0, vi0, vary_buf, vary_stride, fb, occlusion_passed);
        return;
    }
    int32_t clip_x0 = static_cast<int32_t>(std::max(fb.min_x, draw.scissor_min_x));
    int32_t clip_y0 = static_cast<int32_t>(std::max(fb.min_y, draw.scissor_min_y));
    int32_t clip_x1 = static_cast<int32_t>(std::min(fb.max_x, draw.scissor_max_x));
    int32_t clip_y1 = static_cast<int32_t>(std::min(fb.max_y, draw.scissor_max_y));
    uint32_t tv[3] = {vi0, vi1, vi1};
    for (int32_t s = 0; s <= steps; ++s) {
        float t = static_cast<float>(s) / static_cast<float>(steps);
        int32_t px = static_cast<int32_t>(std::floor(v0.x + dx * t));
        int32_t py = static_cast<int32_t>(std::floor(v0.y + dy * t));
        if (px < clip_x0 || px > clip_x1 || py < clip_y0 || py > clip_y1) continue;
        NterpQuadContext quad{};
        quad.quad_x = static_cast<uint32_t>(px) & ~1u;
        quad.quad_y = static_cast<uint32_t>(py) & ~1u;
        quad.tri[0] = &v0; quad.tri[1] = &v1; quad.tri[2] = &v1;
        uint8_t lane = static_cast<uint8_t>(((py & 1) << 1) | (px & 1));
        quad.coverage_mask = static_cast<uint8_t>(1u << lane);
        for (uint8_t l = 0; l < 4u; ++l) {
            quad.bary[l][0] = 1.0f - t; quad.bary[l][1] = t; quad.bary[l][2] = 0.0f;
            quad.depth[l] = v0.z * (1.0f - t) + v1.z * t;
        }
        exec_fragment_quad(adapter, frag_dctx, frag_shader, draw, quad, tv, true,
                           vary_buf, vary_stride, fb, occlusion_passed);
    }
}

static bool run_queued_draw(struct vulkend_mem *mem, uint32_t as_nr,
                            const QueuedGfxDraw &draw, HostFb &fb, int debug_log) noexcept {
    if (draw.frag_code.empty()) return false;
    /* Guest drivers reuse command-buffer descriptor pool VAs across draws. */
    NterpVulkendAdapter::invalidate_descriptor_caches();

    NterpVulkendAdapter adapter{};
    NterpDecodedShader frag_shader{};
    if (adapter.decode_shader(draw.frag_code.data(), draw.frag_code.size(), 11u, &frag_shader) != 0) {
        return false;
    }
    if (debug_log >= 2) {
        for (uint32_t rt = 0; rt < 8u; ++rt) {
            if (rt < draw.blend_count) {
                const auto &bd = draw.blends[rt];
                std::fprintf(stderr, "  [gfx_blend rt=%u mode=%u wm=0x%x srgb=%d a2o=%d cst=%.4f rgb_fn=0x%03x a_fn=0x%03x raw=(%08x %08x %08x %08x)]\n",
                             rt, bd.mode, bd.write_mask, bd.srgb ? 1 : 0, bd.alpha_to_one ? 1 : 0,
                             bd.constant, bd.rgb_fn, bd.alpha_fn, bd.raw[0], bd.raw[1], bd.raw[2], bd.raw[3]);
            }
            if (draw.blends[rt].mode == 0u && draw.blends[rt].has_decoded_shader) {
                std::fprintf(stderr, "  [gfx_blend_shader rt=%u va=0x%llx insns=%zu]\n",
                             rt, static_cast<unsigned long long>(draw.blends[rt].shader_pc),
                             draw.blends[rt].decoded_shader.insns.size());
                for (size_t k = 0; k < draw.blends[rt].decoded_shader.insns.size(); ++k) {
                    const auto &di = draw.blends[rt].decoded_shader.insns[k];
                    std::fprintf(stderr, "    bs[%02zx]: %016llx %-14s.%-5s dst=%u srcs=[%u,%u,%u] flow=%u\n",
                                 k * 8u, (unsigned long long)di.raw, kNterpOpMeta[di.opcode].name,
                                 kNterpOpMeta[di.opcode].variant, di.dst, di.src[0], di.src[1], di.src[2],
                                 static_cast<unsigned>((di.raw >> 59) & 0xFu));
                }
            }
        }
    }

    const uint8_t shader_arch = draw.is_idvs2 ? 12u : 11u;
    vulkend_dispatch_ctx_t frag_dctx{};
    frag_dctx.as_nr = as_nr;
    frag_dctx.gpu_arch = shader_arch;
    frag_dctx.code = draw.frag_code.data();
    frag_dctx.code_bytes = draw.frag_code.size();
    frag_dctx.fau_words = draw.frag_fau;
    frag_dctx.fau_word_count = draw.frag_fau_cnt;
    frag_dctx.srt_va = draw.frag_srt_va;
    frag_dctx.mem = mem;

    uint64_t occlusion_passed = 0;

    if (draw.is_fullscreen) {
        if (debug_log >= 4) {
            std::fprintf(stderr, "[nterp_csf_gfx] FULLSCREEN_FRAG va=0x%llx insns=%zu fau=%u srt=0x%llx\n",
                         static_cast<unsigned long long>(draw.frag_shader_va),
                         frag_shader.insns.size(), draw.frag_fau_cnt,
                         static_cast<unsigned long long>(draw.frag_srt_va));
            for (size_t i = 0; i < frag_shader.insns.size(); ++i) {
                const auto &in = frag_shader.insns[i];
                const auto &m = kNterpOpMeta[in.opcode];
                std::fprintf(stderr, "  %03zu: %016llx %-12s %-7s dst=%u srcs=[%u,%u,%u] swz=[%u,%u,%u]\n",
                             i * 8u, static_cast<unsigned long long>(in.raw),
                             m.name ? m.name : "?", m.variant ? m.variant : "",
                             in.dst, in.src[0], in.src[1], in.src[2],
                             in.swz[0], in.swz[1], in.swz[2]);
            }
            if (draw.frag_fau_cnt > 0u) {
                std::fprintf(stderr, "  FRAG_FAU(%u):", draw.frag_fau_cnt);
                for (uint32_t i = 0; i < std::min<uint32_t>(draw.frag_fau_cnt, 32u); ++i) {
                    std::fprintf(stderr, " u%u=0x%08x", i, draw.frag_fau[i]);
                }
                std::fprintf(stderr, "\n");
            }
        }
        uint32_t x0 = std::max(fb.min_x, draw.scissor_min_x);
        uint32_t y0 = std::max(fb.min_y, draw.scissor_min_y);
        uint32_t x1 = std::min(fb.max_x, draw.scissor_max_x);
        uint32_t y1 = std::min(fb.max_y, draw.scissor_max_y);
        if (x0 <= x1 && y0 <= y1) {
            NterpScreenVertex dummy{};
            uint32_t tv[3] = {0, 0, 0};
            const uint32_t ls_qstep = tl_lockstep_quad_stride;
            for (uint32_t qy = (y0 & ~1u); qy <= (y1 & ~1u); qy += 2u) {
                if (ls_qstep > 1u && (((qy >> 1) % ls_qstep) != 0u)) continue;
                for (uint32_t qx = (x0 & ~1u); qx <= (x1 & ~1u); qx += 2u) {
                    if (ls_qstep > 1u && (((qx >> 1) % ls_qstep) != 0u)) continue;
                    NterpQuadContext quad{};
                    quad.quad_x = qx;
                    quad.quad_y = qy;
                    quad.tri[0] = &dummy; quad.tri[1] = &dummy; quad.tri[2] = &dummy;
                    for (uint8_t l = 0; l < 4u; ++l) {
                        uint32_t px = qx + (l & 1u);
                        uint32_t py = qy + ((l >> 1) & 1u);
                        quad.bary[l][0] = 1.0f;
                        quad.depth[l] = 0.0f;
                        if (px >= x0 && px <= x1 && py >= y0 && py <= y1) {
                            quad.coverage_mask |= static_cast<uint8_t>(1u << l);
                        }
                    }
                    exec_fragment_quad(adapter, frag_dctx, frag_shader, draw, quad, tv, true,
                                       nullptr, 0u, fb, occlusion_passed);
                }
            }
        }
        return true;
    }

    if (draw.pos_code.empty() || draw.vertex_count == 0 || draw.instance_count == 0) {
        return false;
    }

    NterpDecodedShader pos_shader{};
    if (adapter.decode_shader(draw.pos_code.data(), draw.pos_code.size(), shader_arch, &pos_shader) != 0) {
        return false;
    }
    NterpDecodedShader vary_shader{};
    bool has_vary = false;
    if (!draw.vary_code.empty()) {
        has_vary = (adapter.decode_shader(draw.vary_code.data(), draw.vary_code.size(), shader_arch, &vary_shader) == 0);
    }

    vulkend_dispatch_ctx_t pos_dctx{};
    pos_dctx.as_nr = as_nr;
    pos_dctx.gpu_arch = shader_arch;
    pos_dctx.code = draw.pos_code.data();
    pos_dctx.code_bytes = draw.pos_code.size();
    pos_dctx.fau_words = draw.pos_fau;
    pos_dctx.fau_word_count = draw.pos_fau_cnt;
    pos_dctx.srt_va = draw.pos_srt_va;
    pos_dctx.mem = mem;

    vulkend_dispatch_ctx_t vary_dctx{};
    vary_dctx.as_nr = as_nr;
    vary_dctx.gpu_arch = 11u;
    vary_dctx.code = draw.vary_code.data();
    vary_dctx.code_bytes = draw.vary_code.size();
    vary_dctx.fau_words = draw.vary_fau;
    vary_dctx.fau_word_count = draw.vary_fau_cnt;
    vary_dctx.srt_va = draw.vary_srt_va;
    vary_dctx.mem = mem;

    const uint32_t idx_type = (draw.prim_flags >> 8) & 7u; /* 0=None, 1=U8, 2=U16, 3=U32 */
    const uint32_t draw_mode = draw.prim_flags & 0xFu;
    const uint32_t vcount = std::min<uint32_t>(draw.vertex_count, 65536u);
    const uint32_t icount = std::min<uint32_t>(draw.instance_count, 256u);

    std::vector<uint32_t> indices(vcount);
    for (uint32_t i = 0; i < vcount; ++i) {
        if (idx_type == 0u || draw.index_array_va == 0u) {
            indices[i] = static_cast<uint32_t>(static_cast<int32_t>(draw.first_vertex + i) + draw.base_vertex);
        } else if (idx_type == 1u) {
            uint8_t v = 0;
            vulkend_mem_read(mem, as_nr, draw.index_array_va + (static_cast<uint64_t>(draw.first_index) + i), &v, 1u, VULKEND_ACCESS_READ);
            indices[i] = static_cast<uint32_t>(static_cast<int32_t>(v) + draw.base_vertex);
        } else if (idx_type == 2u) {
            uint16_t v = 0;
            vulkend_mem_read(mem, as_nr, draw.index_array_va + (static_cast<uint64_t>(draw.first_index) + i) * 2ULL, &v, 2u, VULKEND_ACCESS_READ);
            indices[i] = static_cast<uint32_t>(static_cast<int32_t>(v) + draw.base_vertex);
        } else {
            uint32_t v = 0;
            vulkend_mem_read(mem, as_nr, draw.index_array_va + (static_cast<uint64_t>(draw.first_index) + i) * 4ULL, &v, 4u, VULKEND_ACCESS_READ);
            indices[i] = static_cast<uint32_t>(static_cast<int32_t>(v) + draw.base_vertex);
        }
    }

    constexpr uint32_t kPosStride = 128u;
    constexpr uint32_t kVaryStride = 256u;

    for (uint32_t inst = 0; inst < icount; ++inst) {
        uint32_t inst_id = draw.base_instance + inst;
        std::vector<uint8_t> pos_buf(static_cast<size_t>(vcount) * kPosStride, 0u);
        std::vector<uint8_t> vary_buf(has_vary ? static_cast<size_t>(vcount) * kVaryStride : 0u, 0u);
        std::vector<NterpScreenVertex> verts(vcount);

        NterpGfxStageCtx pos_ctx{};
        pos_ctx.stage = NterpGfxStageCtx::Stage::POSITION;
        pos_ctx.pos_buf = &pos_buf;
        pos_ctx.vary_buf = &vary_buf;
        pos_ctx.vary_stride = kVaryStride;

        for (uint32_t base = 0; base < vcount; base += 16u) {
            uint32_t lanes = std::min<uint32_t>(16u, vcount - base);
            NterpWarpState pw{};
            pw.init(pos_shader.arch, 16u);
            pw.active_mask = (lanes == 16u) ? 0xFFFFu : ((1u << lanes) - 1u);
            pw.specials.resource_table_pointer = pos_dctx.srt_va;
            pw.specials.shader_base_va = draw.pos_shader_va;
            pw.specials.thread_local_pointer = draw.pos_tls;
            pw.specials.tls_stride_bytes = draw.pos_tls_stride;
            pw.specials.workgroup_local_pointer = draw.pos_wls;
            if (draw.is_idvs2) {
                /* Valhall v12+ FAU_SHADER_OUTPUT bit 0 enables position output in combined VS. */
                pw.specials.shader_output = 1ULL;
            }
            if (pos_dctx.fau_words && pos_dctx.fau_word_count > 0) {
                uint32_t n = std::min<uint32_t>(pos_dctx.fau_word_count, kNterpFauWords);
                std::memcpy(pw.fau_uniforms, pos_dctx.fau_words, n * sizeof(uint32_t));
            }
            for (uint32_t l = 0; l < lanes; ++l) {
                uint32_t vi = base + l;
                pw.gpr[l][59] = vi * kPosStride;
                pw.gpr[l][60] = indices[vi];
                pw.gpr[l][61] = inst_id;
                pw.gpr[l][62] = vi;
            }
            int prc = adapter.execute_graphics_warp(&pos_dctx, pos_shader, pw, &pos_ctx);
            if (debug_log >= 2 && base == 0) {
                std::fprintf(stderr, "  [gfx_pos_regs] r0..r7=(%08x %08x %08x %08x | %08x %08x %08x %08x) u0..u7=(%08x %08x %08x %08x %08x %08x %08x %08x)\n",
                             pw.gpr[0][0], pw.gpr[0][1], pw.gpr[0][2], pw.gpr[0][3],
                             pw.gpr[0][4], pw.gpr[0][5], pw.gpr[0][6], pw.gpr[0][7],
                             draw.pos_fau[0], draw.pos_fau[1], draw.pos_fau[2], draw.pos_fau[3],
                             draw.pos_fau[4], draw.pos_fau[5], draw.pos_fau[6], draw.pos_fau[7]);
            }
            if ((debug_log >= 2 && prc != 0) || (debug_log >= 3 && base == 0)) {
                for (size_t k = 0; k < pos_shader.insns.size(); ++k) {
                    const auto &di = pos_shader.insns[k];
                    std::fprintf(stderr, "    pos[%02zx]: %016llx %-14s.%-5s dst=%u srcs=[%u,%u,%u]\n",
                                 k * 8u, (unsigned long long)di.raw, kNterpOpMeta[di.opcode].name, kNterpOpMeta[di.opcode].variant,
                                 di.dst, di.src[0], di.src[1], di.src[2]);
                }
                std::fprintf(stderr, "  [gfx_pos_fault] rc=%d fault=%u pc=0x%llx va=0x%llx\n",
                             prc, static_cast<unsigned>(adapter.last_fault),
                             static_cast<unsigned long long>(adapter.last_fault_pc),
                             static_cast<unsigned long long>(adapter.last_fault_va));
            }

            if (has_vary) {
                NterpGfxStageCtx vary_ctx{};
                vary_ctx.stage = NterpGfxStageCtx::Stage::VARYING;
                vary_ctx.pos_buf = &pos_buf;
                vary_ctx.vary_buf = &vary_buf;
                vary_ctx.vary_stride = kVaryStride;

                NterpWarpState vw{};
                vw.init(vary_shader.arch, 16u);
                vw.active_mask = pw.active_mask;
                vw.specials.resource_table_pointer = vary_dctx.srt_va;
                vw.specials.shader_base_va = draw.vary_shader_va;
                vw.specials.thread_local_pointer = draw.vary_tls;
                vw.specials.tls_stride_bytes = draw.vary_tls_stride;
                vw.specials.workgroup_local_pointer = draw.vary_wls;
                if (vary_dctx.fau_words && vary_dctx.fau_word_count > 0) {
                    uint32_t n = std::min<uint32_t>(vary_dctx.fau_word_count, kNterpFauWords);
                    std::memcpy(vw.fau_uniforms, vary_dctx.fau_words, n * sizeof(uint32_t));
                }
                for (uint32_t l = 0; l < lanes; ++l) {
                    uint32_t vi = base + l;
                    vw.gpr[l][59] = vi * kVaryStride;
                    vw.gpr[l][60] = indices[vi];
                    vw.gpr[l][61] = inst_id;
                    vw.gpr[l][62] = vi;
                }
                int vrc = adapter.execute_graphics_warp(&vary_dctx, vary_shader, vw, &vary_ctx);
                if (debug_log >= 2 && base == 0) {
                    std::fprintf(stderr, "  [gfx_vary] rc=%d fault=%u pc=0x%llx va=0x%llx vary_buf_sz=%zu\n",
                                 vrc, static_cast<unsigned>(adapter.last_fault),
                                 static_cast<unsigned long long>(adapter.last_fault_pc),
                                 static_cast<unsigned long long>(adapter.last_fault_va),
                                 vary_buf.size());
                    for (size_t k = 0; k < vary_shader.insns.size(); ++k) {
                        const auto &di = vary_shader.insns[k];
                        std::fprintf(stderr, "    vary[%02zx]: %016llx %-14s.%-5s dst=%u srcs=[%u,%u,%u]\n",
                                     k * 8u, (unsigned long long)di.raw, kNterpOpMeta[di.opcode].name, kNterpOpMeta[di.opcode].variant,
                                     di.dst, di.src[0], di.src[1], di.src[2]);
                    }
                    for (size_t k = 0; k < frag_shader.insns.size(); ++k) {
                        const auto &di = frag_shader.insns[k];
                        std::fprintf(stderr, "    frag[%02zx]: %016llx %-14s.%-5s dst=%u srcs=[%u,%u,%u]\n",
                                     k * 8u, (unsigned long long)di.raw, kNterpOpMeta[di.opcode].name, kNterpOpMeta[di.opcode].variant,
                                     di.dst, di.src[0], di.src[1], di.src[2]);
                    }
                    uint32_t nfau = std::min<uint32_t>(draw.frag_fau_cnt, 24u);
                    for (uint32_t fk = 0; fk < nfau; ++fk) {
                        float fv = 0.0f;
                        std::memcpy(&fv, &draw.frag_fau[fk], 4u);
                        std::fprintf(stderr, "    frag_fau[%02u]: 0x%08x (%.6g)\n", fk, draw.frag_fau[fk], fv);
                    }
                }
            }
        }

        for (uint32_t i = 0; i < vcount; ++i) {
            float xyzw[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            if (static_cast<size_t>(i) * kPosStride + 16u <= pos_buf.size()) {
                std::memcpy(xyzw, pos_buf.data() + static_cast<size_t>(i) * kPosStride, 16u);
            }
            verts[i].x = xyzw[0];
            verts[i].y = xyzw[1];
            verts[i].z = xyzw[2];
            verts[i].inv_w = (xyzw[3] != 0.0f) ? xyzw[3] : 1.0f;
            for (size_t ps_off : {16u, 64u}) {
                if (static_cast<size_t>(i) * kPosStride + ps_off + 2u <= pos_buf.size()) {
                    uint16_t ps_f16 = 0;
                    std::memcpy(&ps_f16, pos_buf.data() + static_cast<size_t>(i) * kPosStride + ps_off, 2u);
                    if (ps_f16 != 0u) {
                        float ps = nterp_f16_to_f32(ps_f16);
                        if (std::isfinite(ps) && ps > 0.0f) { verts[i].point_size = ps; break; }
                    }
                }
            }
            if (debug_log >= 3 && i == 0 && !has_vary) {
                for (size_t k = 0; k < frag_shader.insns.size(); ++k) {
                    const auto &di = frag_shader.insns[k];
                    std::fprintf(stderr, "    frag[%02zx]: %016llx %-14s.%-5s dst=%u srcs=[%u,%u,%u]\n",
                                 k * 8u, (unsigned long long)di.raw, kNterpOpMeta[di.opcode].name, kNterpOpMeta[di.opcode].variant,
                                 di.dst, di.src[0], di.src[1], di.src[2]);
                }
            }
            if (debug_log >= 2 && i < 6u) {
                std::fprintf(stderr, "  [gfx_vtx %u] pos=(%.2f, %.2f, %.4f, inv_w=%.4f)\n",
                             i, verts[i].x, verts[i].y, verts[i].z, verts[i].inv_w);
            }
        }

        std::vector<uint8_t> *vb_ptr = has_vary ? &vary_buf : nullptr;
        uint32_t vb_stride = has_vary ? kVaryStride : 0u;

        if (draw_mode == 1u) { /* Points */
            bool any_large_pt = false;
            for (uint32_t i = 0; i < vcount; ++i) {
                if (verts[i].point_size > 1.0f) { any_large_pt = true; break; }
            }
            if (vcount >= 512u && !debug_log && !any_large_pt) {
                /* Partition points by integer row parity so the two threads touch
                 * strictly disjoint framebuffer rows with zero pixel-write races. */
                uint64_t occ_even = 0u, occ_odd = 0u;
                std::thread t_odd([&]() {
                    NterpVulkendAdapter worker_adapter;
                    for (uint32_t i = 0; i < vcount; ++i) {
                        int32_t py = static_cast<int32_t>(std::floor(verts[i].y));
                        if ((py & 1) != 0) {
                            rasterize_point_live(worker_adapter, frag_dctx, frag_shader, draw, verts[i], i,
                                                 vb_ptr, vb_stride, fb, occ_odd);
                        }
                    }
                });
                for (uint32_t i = 0; i < vcount; ++i) {
                    int32_t py = static_cast<int32_t>(std::floor(verts[i].y));
                    if ((py & 1) == 0) {
                        rasterize_point_live(adapter, frag_dctx, frag_shader, draw, verts[i], i,
                                             vb_ptr, vb_stride, fb, occ_even);
                    }
                }
                t_odd.join();
                occlusion_passed += occ_even + occ_odd;
            } else {
                for (uint32_t i = 0; i < vcount; ++i) {
                    rasterize_point_live(adapter, frag_dctx, frag_shader, draw, verts[i], i,
                                         vb_ptr, vb_stride, fb, occlusion_passed);
                }
            }
        } else if (draw_mode == 2u) { /* Lines */
            for (uint32_t i = 0; i + 1u < vcount; i += 2u) {
                rasterize_line_live(adapter, frag_dctx, frag_shader, draw, verts[i], verts[i + 1u],
                                    i, i + 1u, vb_ptr, vb_stride, fb, occlusion_passed);
            }
        } else if (draw_mode == 4u || draw_mode == 6u) { /* LineStrip / LineLoop */
            for (uint32_t i = 0; i + 1u < vcount; ++i) {
                rasterize_line_live(adapter, frag_dctx, frag_shader, draw, verts[i], verts[i + 1u],
                                    i, i + 1u, vb_ptr, vb_stride, fb, occlusion_passed);
            }
            if (draw_mode == 6u && vcount >= 2u) {
                rasterize_line_live(adapter, frag_dctx, frag_shader, draw, verts[vcount - 1u], verts[0],
                                    vcount - 1u, 0u, vb_ptr, vb_stride, fb, occlusion_passed);
            }
        } else if (draw_mode == 10u) { /* TriangleStrip */
            for (uint32_t i = 0; i + 2u < vcount; ++i) {
                uint32_t i0 = i, i1 = (i & 1u) ? (i + 2u) : (i + 1u), i2 = (i & 1u) ? (i + 1u) : (i + 2u);
                uint32_t tv[3] = {i0, i1, i2};
                rasterize_triangle_live(adapter, frag_dctx, frag_shader, draw,
                                        verts[i0], verts[i1], verts[i2], tv,
                                        vb_ptr, vb_stride, fb, occlusion_passed, i);
            }
        } else if (draw_mode == 12u) { /* TriangleFan */
            for (uint32_t i = 1u; i + 1u < vcount; ++i) {
                uint32_t tv[3] = {0u, i, i + 1u};
                rasterize_triangle_live(adapter, frag_dctx, frag_shader, draw,
                                        verts[0], verts[i], verts[i + 1u], tv,
                                        vb_ptr, vb_stride, fb, occlusion_passed, i - 1u);
            }
        } else { /* Triangles (8) */
            for (uint32_t i = 0; i + 2u < vcount; i += 3u) {
                uint32_t tv[3] = {i, i + 1u, i + 2u};
                rasterize_triangle_live(adapter, frag_dctx, frag_shader, draw,
                                        verts[i], verts[i + 1u], verts[i + 2u], tv,
                                        vb_ptr, vb_stride, fb, occlusion_passed, i / 3u);
            }
        }
    }

    uint32_t occ_mode = (draw.dcd_flags0 >> 14) & 3u;
    if (occ_mode != 0u && draw.occlusion_va != 0u) {
        uint64_t cur = 0;
        vulkend_mem_read(mem, as_nr, draw.occlusion_va, &cur, sizeof(cur), VULKEND_ACCESS_READ);
        cur += (occ_mode == 1u) ? (occlusion_passed > 0u ? 1ULL : 0ULL) : occlusion_passed;
        vulkend_mem_write(mem, as_nr, draw.occlusion_va, &cur, sizeof(cur));
    }

    if (debug_log >= 2) {
        NterpVec4 mid = (fb.rt_count > 0 && fb.width > 128 && fb.height > 128) ? fb.color[0][100 * fb.width + 128] : NterpVec4{};
        NterpVec4 bg = (fb.rt_count > 0 && !fb.color[0].empty()) ? fb.color[0][0] : NterpVec4{};
        std::fprintf(stderr, "[nterp_csf_gfx] zs_fmt=%u dcd0=0x%x zs_upd=%u ds=(t=%d w=%d fn=%u) z_samp=(%.3f,%.3f,%.3f) b0_raw=(0x%08x,0x%08x,0x%08x,0x%08x)\n", fb.zs_fmt,
                     draw.dcd_flags0, (draw.dcd_flags0 >> 4) & 3u,
                     draw.ds.depth_test ? 1 : 0, draw.ds.depth_write ? 1 : 0, draw.ds.depth_func,
                     fb.depth.empty() ? -1.0f : fb.depth[0],
                     fb.depth.size() > 512 ? fb.depth[512] : -1.0f,
                     fb.depth.empty() ? -1.0f : fb.depth.back(),
                     draw.blends[0].raw[0], draw.blends[0].raw[1], draw.blends[0].raw[2], draw.blends[0].raw[3]);
        std::fprintf(stderr, "[nterp_csf_gfx] mid=(%.2f,%.2f,%.2f,%.2f) bg=(%.2f,%.2f,%.2f,%.2f) blend0=(mode=%u wm=0x%x) rt0=(wb=%u blk=%u swz=0x%x int=%u raw=%d)\n",
                     mid.x, mid.y, mid.z, mid.w, bg.x, bg.y, bg.z, bg.w,
                     draw.blends[0].mode, draw.blends[0].write_mask,
                     fb.rts[0].wb_fmt, fb.rts[0].blk_fmt, fb.rts[0].swizzle, fb.rts[0].int_fmt, fb.rts[0].is_raw ? 1 : 0);
        std::fprintf(stderr, "[nterp_csf_gfx] DRAW mode=%u v=%u i=%u passed=%llu pos=0x%llx frag=0x%llx\n",
                     draw_mode, vcount, icount, static_cast<unsigned long long>(occlusion_passed),
                     static_cast<unsigned long long>(draw.pos_shader_va),
                     static_cast<unsigned long long>(draw.frag_shader_va));
    }
    return true;
}

} // namespace

bool nterp_csf_gfx_queue_idvs(const struct csffw_emu_state *st,
                              const MaliCsfGpuRunInfo *info,
                              const struct valhall_decoded_dispatch *dec,
                              struct vulkend_mem *mem,
                              int debug_log) noexcept {
    if (!st || !info || !mem) return false;
    uint64_t tiler_va = reg64(st, 40u) & 0x0000FFFFFFFFFFFFULL;
    if (tiler_va == 0) return false;

    QueuedGfxDraw draw{};
    draw.is_fullscreen = false;
    draw.tiler_va = tiler_va;

    /* RUN_IDVS2 (0x0C, v12+ 5th-gen Mali) uses a 2-stage register layout:
     *   Vertex (merged pos+vary): SRT=r0:1, FAU=r8:9,  SPD=r16:17, TSD=r24:25
     *   Fragment:                 SRT=r2:3, FAU=r10:11, SPD=r18:19, TSD=r26:27
     *   Depth/Stencil=r52:53, Blend=r54:55, min_z/max_z=r46/r47. */
    const uint32_t as_nr = info->as_nr ? info->as_nr : st->as_nr;
    const bool is_idvs2 = (info->opcode == 0x0Cu);
    draw.is_idvs2 = is_idvs2;
    const bool vary_srt_sel = !is_idvs2 && (((info->insn >> 35) & 1u) != 0);
    const bool vary_fau_sel = !is_idvs2 && (((info->insn >> 36) & 1u) != 0);
    const bool vary_tsd_sel = !is_idvs2 && (((info->insn >> 37) & 1u) != 0);
    const bool frag_srt_sel = is_idvs2 ? (reg64(st, 2u) != 0ULL) : (((info->insn >> 38) & 1u) != 0);
    const bool frag_tsd_sel = is_idvs2 ? (reg64(st, 26u) != 0ULL) : (((info->insn >> 39) & 1u) != 0);

    draw.pos_shader_va = (dec && dec->shader_va) ? dec->shader_va : read_spd_shader_va(mem, as_nr, reg64(st, 16u));
    if (is_idvs2) {
        draw.vary_shader_va = 0ULL;
        draw.frag_shader_va = read_spd_shader_va(mem, as_nr, reg64(st, 18u));
    } else {
        draw.vary_shader_va = (dec && dec->vary_shader_va) ? dec->vary_shader_va : read_spd_shader_va(mem, as_nr, reg64(st, 18u));
        draw.frag_shader_va = (dec && dec->frag_shader_va) ? dec->frag_shader_va : read_spd_shader_va(mem, as_nr, reg64(st, 20u));
    }

    scan_gfx_shader(mem, as_nr, draw.pos_shader_va, draw.pos_code, &draw.pos_code_hash);
    if (draw.vary_shader_va != 0) scan_gfx_shader(mem, as_nr, draw.vary_shader_va, draw.vary_code, &draw.vary_code_hash);
    scan_gfx_shader(mem, as_nr, draw.frag_shader_va, draw.frag_code, &draw.frag_code_hash);

    { uint64_t raw_psrt = reg64(st, 0u); draw.pos_srt_va = raw_psrt & ~0x3FULL; draw.pos_srt_count = static_cast<uint32_t>(raw_psrt & 0x3Fu); }
    { uint64_t raw_vsrt = reg64(st, vary_srt_sel ? 2u : 0u); draw.vary_srt_va = raw_vsrt & ~0x3FULL; draw.vary_srt_count = static_cast<uint32_t>(raw_vsrt & 0x3Fu); }
    {
        uint32_t fsrt_reg = is_idvs2 ? (frag_srt_sel ? 2u : 0u) : (frag_srt_sel ? 4u : 0u);
        uint64_t raw_fsrt = reg64(st, fsrt_reg);
        draw.frag_srt_va = raw_fsrt & ~0x3FULL;
        draw.frag_srt_count = static_cast<uint32_t>(raw_fsrt & 0x3Fu);
    }

    read_fau_words(mem, as_nr, reg64(st, 8u), draw.pos_fau, &draw.pos_fau_cnt);
    if (is_idvs2) {
        draw.vary_fau_cnt = 0u;
        read_fau_words(mem, as_nr, reg64(st, 10u), draw.frag_fau, &draw.frag_fau_cnt);
    } else {
        read_fau_words(mem, as_nr, reg64(st, vary_fau_sel ? 10u : 8u), draw.vary_fau, &draw.vary_fau_cnt);
        read_fau_words(mem, as_nr, reg64(st, 12u), draw.frag_fau, &draw.frag_fau_cnt);
    }
    if (!draw.pos_code.empty())
        nterp_fuzz_tap_dump_shader("vertex", 11u, draw.pos_code.data(), draw.pos_code.size(),
                                   draw.pos_fau, draw.pos_fau_cnt);
    if (!draw.vary_code.empty())
        nterp_fuzz_tap_dump_shader("varying", 11u, draw.vary_code.data(), draw.vary_code.size(),
                                   draw.vary_fau, draw.vary_fau_cnt);
    if (!draw.frag_code.empty())
        nterp_fuzz_tap_dump_shader("fragment", 11u, draw.frag_code.data(), draw.frag_code.size(),
                                   draw.frag_fau, draw.frag_fau_cnt);
    if (!draw.pos_code.empty() && !draw.frag_code.empty())
        nterp_fuzz_tap_dump_graphics_pair(11u, draw.pos_code.data(), draw.pos_code.size(),
                                          draw.frag_code.data(), draw.frag_code.size());

    read_tsd_ptrs(mem, as_nr, reg64(st, 24u), &draw.pos_tls, &draw.pos_tls_stride, &draw.pos_wls, debug_log);
    read_tsd_ptrs(mem, as_nr, reg64(st, vary_tsd_sel ? 26u : 24u), &draw.vary_tls, &draw.vary_tls_stride, &draw.vary_wls, debug_log);
    read_tsd_ptrs(mem, as_nr, reg64(st, is_idvs2 ? (frag_tsd_sel ? 26u : 24u) : (frag_tsd_sel ? 28u : 24u)), &draw.frag_tls, &draw.frag_tls_stride, &draw.frag_wls, debug_log);

    draw.first_vertex = st->cshwif_regs[32];
    draw.vertex_count = st->cshwif_regs[33];
    draw.instance_count = st->cshwif_regs[34];
    draw.first_index = st->cshwif_regs[35];
    draw.base_instance = st->cshwif_regs[37];
    draw.base_vertex = static_cast<int32_t>(st->cshwif_regs[36]);
    draw.index_array_size = st->cshwif_regs[39];
    draw.index_array_va = reg64(st, 54u) & 0x0000FFFFFFFFFFFFULL;

    draw.scissor_min_x = st->cshwif_regs[42] & 0xFFFFu;
    draw.scissor_min_y = (st->cshwif_regs[42] >> 16) & 0xFFFFu;
    draw.scissor_max_x = st->cshwif_regs[43] & 0xFFFFu;
    draw.scissor_max_y = (st->cshwif_regs[43] >> 16) & 0xFFFFu;
    if (is_idvs2) {
        draw.min_z = u32_to_f32(st->cshwif_regs[46]);
        draw.max_z = u32_to_f32(st->cshwif_regs[47]);
        draw.occlusion_va = reg64(st, 48u) & 0x0000FFFFFFFFFFFFULL;
    } else {
        draw.min_z = u32_to_f32(st->cshwif_regs[44]);
        draw.max_z = u32_to_f32(st->cshwif_regs[45]);
        draw.occlusion_va = reg64(st, 46u) & 0x0000FFFFFFFFFFFFULL;
    }
    draw.prim_flags = st->cshwif_regs[56];
    draw.dcd_flags0 = st->cshwif_regs[57];
    draw.dcd_flags1 = st->cshwif_regs[58];
    if (((draw.prim_flags >> 11) & 3u) == 0u) {
        float ps = u32_to_f32(st->cshwif_regs[38]);
        if (std::isfinite(ps) && ps > 0.0f && ps <= 256.0f) draw.prim_size = ps;
    }

    if (is_idvs2) {
        parse_blend_and_ds_raw(mem, as_nr, reg64(st, 54u), reg64(st, 52u), draw);
    } else {
        parse_blend_and_ds(mem, as_nr, st, draw);
    }

    uint32_t flags_ovr = static_cast<uint32_t>(info->insn & 0xFFFFFFFFu);
    if (flags_ovr != 0u) draw.prim_flags |= flags_ovr;
    if (debug_log >= 3) {
        std::fprintf(stderr, "[nterp_csf_gfx] r38:39=0x%llx r48:49=0x%llx r50:51=0x%llx r52:53=0x%llx r54:55=0x%llx r59=0x%x\n",
                     (unsigned long long)reg64(st, 38u), (unsigned long long)reg64(st, 48u),
                     (unsigned long long)reg64(st, 50u), (unsigned long long)reg64(st, 52u),
                     (unsigned long long)reg64(st, 54u), st->cshwif_regs[59]);
    }
    if (debug_log >= 3) {
        std::fprintf(stderr, "[nterp_csf_gfx] frag_srt=0x%llx (sel=%d r0=0x%llx r4=0x%llx) frag_fau_raw=0x%llx cnt=%u u0..u3=(0x%x,0x%x,0x%x,0x%x)\n",
                     (unsigned long long)draw.frag_srt_va, frag_srt_sel ? 1 : 0,
                     (unsigned long long)reg64(st, 0u), (unsigned long long)reg64(st, 4u),
                     (unsigned long long)reg64(st, 12u), draw.frag_fau_cnt,
                     draw.frag_fau_cnt > 0 ? draw.frag_fau[0] : 0u,
                     draw.frag_fau_cnt > 1 ? draw.frag_fau[1] : 0u,
                     draw.frag_fau_cnt > 2 ? draw.frag_fau[2] : 0u,
                     draw.frag_fau_cnt > 3 ? draw.frag_fau[3] : 0u);
    }
    if (debug_log >= 2) {
        std::fprintf(stderr, "[nterp_csf_gfx] scissor=(%u,%u,%u,%u) z_range=(%.4f,%.4f) occ_va=0x%llx\n",
                     draw.scissor_min_x, draw.scissor_min_y, draw.scissor_max_x, draw.scissor_max_y,
                     draw.min_z, draw.max_z, static_cast<unsigned long long>(draw.occlusion_va));
        std::fprintf(stderr, "[nterp_csf_gfx] insn=0x%llx r32..r37=(%u,%u,%u,%d,%u,%u) r56=0x%x ovr=0x%x idx_va=0x%llx\n",
                     static_cast<unsigned long long>(info->insn),
                     st->cshwif_regs[32], st->cshwif_regs[33], st->cshwif_regs[34],
                     static_cast<int32_t>(st->cshwif_regs[35]), st->cshwif_regs[36], st->cshwif_regs[37],
                     st->cshwif_regs[56], flags_ovr, static_cast<unsigned long long>(draw.index_array_va));
        std::fprintf(stderr, "[nterp_csf_gfx] QUEUE_IDVS tiler=0x%llx v=%u i=%u pos=0x%llx(%zu) vary=0x%llx(%zu) frag=0x%llx(%zu)\n",
                     static_cast<unsigned long long>(tiler_va), draw.vertex_count, draw.instance_count,
                     static_cast<unsigned long long>(draw.pos_shader_va), draw.pos_code.size() / 8u,
                     static_cast<unsigned long long>(draw.vary_shader_va), draw.vary_code.size() / 8u,
                     static_cast<unsigned long long>(draw.frag_shader_va), draw.frag_code.size() / 8u);
    }

    std::lock_guard<std::mutex> lk(g_gfx_queue_mu);
    g_gfx_queues[tiler_va].push_back(std::move(draw));
    return true;
}

bool nterp_csf_gfx_queue_fullscreen(const struct csffw_emu_state *st,
                                    const MaliCsfGpuRunInfo *info,
                                    const struct valhall_decoded_dispatch *dec,
                                    struct vulkend_mem *mem,
                                    int debug_log) noexcept {
    if (!st || !info || !mem) return false;
    uint64_t tiler_va = reg64(st, 40u) & 0x0000FFFFFFFFFFFFULL;
    if (tiler_va == 0) return false;

    QueuedGfxDraw draw{};
    draw.is_fullscreen = true;
    draw.tiler_va = tiler_va;
    const uint32_t as_nr = info->as_nr ? info->as_nr : st->as_nr;

    /* CS RUN_FULLSCREEN (0x08) encodes the 64-bit DCD pointer register in bits [47:40].
     * When that DCD is valid, extract fragment SPD, SRT, FAU, TSD, blend, and depth/stencil
     * state directly from the 128-byte DCD (matching Valhall hardware and FBD pre/post DCDs). */
    const uint32_t dcd_reg = static_cast<uint32_t>((info->insn >> 40) & 0xFFu);
    const uint64_t dcd_va = (dcd_reg + 1u < st->max_regs)
        ? (reg64(st, dcd_reg) & 0x0000FFFFFFFFFFFFULL) : 0ULL;
    uint32_t dcd[32] = {};
    const bool have_dcd = (dcd_va != 0ULL) &&
        vulkend_mem_read(mem, as_nr, dcd_va, dcd, sizeof(dcd), VULKEND_ACCESS_READ).ok;

    if (have_dcd) {
        const uint64_t spd_va = ((static_cast<uint64_t>(dcd[27]) << 32) | dcd[26]) & 0x0000FFFFFFFFFFFFULL;
        draw.frag_shader_va = spd_va
            ? read_spd_shader_va(mem, as_nr, spd_va)
            : ((dec && dec->frag_shader_va) ? dec->frag_shader_va
                                            : read_spd_shader_va(mem, as_nr, reg64(st, 20u)));
        scan_gfx_shader(mem, as_nr, draw.frag_shader_va, draw.frag_code, &draw.frag_code_hash);
        const uint64_t raw_fsrt = ((static_cast<uint64_t>(dcd[25]) << 32) | dcd[24]) & 0x0000FFFFFFFFFFFFULL;
        draw.frag_srt_va = raw_fsrt & ~0x3FULL;
        draw.frag_srt_count = static_cast<uint32_t>(raw_fsrt & 0x3Fu);
        const uint64_t raw_fau = (static_cast<uint64_t>(dcd[31]) << 32) | dcd[30];
        read_fau_words(mem, as_nr, raw_fau, draw.frag_fau, &draw.frag_fau_cnt);
        const uint64_t tsd_va = ((static_cast<uint64_t>(dcd[29]) << 32) | dcd[28]) & 0x0000FFFFFFFFFFFFULL;
        read_tsd_ptrs(mem, as_nr, tsd_va, &draw.frag_tls, &draw.frag_tls_stride, &draw.frag_wls, debug_log);
        draw.dcd_flags0 = dcd[0];
        draw.dcd_flags1 = dcd[1];
        const uint64_t raw_blend = (static_cast<uint64_t>(dcd[13]) << 32) | dcd[12];
        const uint64_t ds_va = (static_cast<uint64_t>(dcd[11]) << 32) | dcd[10];
        parse_blend_and_ds_raw(mem, as_nr, raw_blend, ds_va, draw);
    } else {
        draw.frag_shader_va = (dec && dec->frag_shader_va) ? dec->frag_shader_va : read_spd_shader_va(mem, as_nr, reg64(st, 20u));
        scan_gfx_shader(mem, as_nr, draw.frag_shader_va, draw.frag_code, &draw.frag_code_hash);
        { uint64_t raw_fsrt = reg64(st, 4u); if ((raw_fsrt & ~0x3FULL) == 0) raw_fsrt = reg64(st, 0u); draw.frag_srt_va = raw_fsrt & ~0x3FULL; draw.frag_srt_count = static_cast<uint32_t>(raw_fsrt & 0x3Fu); }
        read_fau_words(mem, as_nr, reg64(st, 12u), draw.frag_fau, &draw.frag_fau_cnt);
        read_tsd_ptrs(mem, as_nr, reg64(st, 28u) ? reg64(st, 28u) : reg64(st, 24u), &draw.frag_tls, &draw.frag_tls_stride, &draw.frag_wls, debug_log);
        draw.dcd_flags0 = st->cshwif_regs[57];
        draw.dcd_flags1 = st->cshwif_regs[58];
    }

    draw.scissor_min_x = st->cshwif_regs[42] & 0xFFFFu;
    draw.scissor_min_y = (st->cshwif_regs[42] >> 16) & 0xFFFFu;
    draw.scissor_max_x = st->cshwif_regs[43] & 0xFFFFu;
    draw.scissor_max_y = (st->cshwif_regs[43] >> 16) & 0xFFFFu;

    if (debug_log >= 2) {
        std::fprintf(stderr, "[nterp_csf_gfx] QUEUE_FULLSCREEN tiler=0x%llx frag=0x%llx(%zu) box=(%u..%u,%u..%u)\n",
                     static_cast<unsigned long long>(tiler_va),
                     static_cast<unsigned long long>(draw.frag_shader_va), draw.frag_code.size() / 8u,
                     draw.scissor_min_x, draw.scissor_max_x, draw.scissor_min_y, draw.scissor_max_y);
    }

    std::lock_guard<std::mutex> lk(g_gfx_queue_mu);
    g_gfx_queues[tiler_va].push_back(std::move(draw));
    return true;
}


static uint32_t zs_format_bpp(uint32_t zs_fmt) noexcept {
    switch (zs_fmt) {
        case 1u: return 2u; /* D16 */
        case 2u: return 3u; /* D24 */
        case 4u: return 4u; /* D24X8 */
        case 5u: return 4u; /* D24S8 */
        case 14u: return 4u; /* D32 */
        default: return 0u;
    }
}

static void pack_zs_pixel(float z, uint8_t s, uint32_t zs_fmt, uint8_t out[4]) noexcept {
    std::memset(out, 0, 4u);
    switch (zs_fmt) {
        case 1u: { /* D16 */
            uint16_t v = static_cast<uint16_t>(std::lround(clamp01(z) * 65535.0f));
            std::memcpy(out, &v, 2u);
            break;
        }
        case 2u: { /* D24 */
            uint32_t v = static_cast<uint32_t>(std::lround(clamp01(z) * 16777215.0f)) & 0xFFFFFFu;
            out[0] = static_cast<uint8_t>(v & 0xFFu);
            out[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            out[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            break;
        }
        case 4u: { /* D24X8 */
            uint32_t v = static_cast<uint32_t>(std::lround(clamp01(z) * 16777215.0f)) & 0xFFFFFFu;
            std::memcpy(out, &v, 4u);
            break;
        }
        case 5u: { /* D24S8 */
            uint32_t v = (static_cast<uint32_t>(std::lround(clamp01(z) * 16777215.0f)) & 0xFFFFFFu) |
                         (static_cast<uint32_t>(s) << 24);
            std::memcpy(out, &v, 4u);
            break;
        }
        case 14u: { /* D32 */
            std::memcpy(out, &z, 4u);
            break;
        }
        default: break;
    }
}

static void unpack_zs_pixel(const uint8_t *in, uint32_t zs_fmt, float &z, uint8_t &s) noexcept {
    switch (zs_fmt) {
        case 1u: { /* D16 */
            uint16_t v = 0;
            std::memcpy(&v, in, 2u);
            z = static_cast<float>(v) / 65535.0f;
            break;
        }
        case 2u: { /* D24 */
            uint32_t v = static_cast<uint32_t>(in[0]) | (static_cast<uint32_t>(in[1]) << 8) |
                         (static_cast<uint32_t>(in[2]) << 16);
            z = static_cast<float>(v) / 16777215.0f;
            break;
        }
        case 4u: { /* D24X8 */
            uint32_t v = 0;
            std::memcpy(&v, in, 4u);
            z = static_cast<float>(v & 0xFFFFFFu) / 16777215.0f;
            break;
        }
        case 5u: { /* D24S8 */
            uint32_t v = 0;
            std::memcpy(&v, in, 4u);
            z = static_cast<float>(v & 0xFFFFFFu) / 16777215.0f;
            s = static_cast<uint8_t>((v >> 24) & 0xFFu);
            break;
        }
        case 14u: { /* D32 */
            std::memcpy(&z, in, 4u);
            break;
        }
        default: break;
    }
}

bool nterp_csf_gfx_try_fast_clear(struct vulkend_mem *mem,
                                  uint32_t as_nr,
                                  uint64_t fbd_va) noexcept {
    uint64_t base_va = fbd_va & ~0x3FULL;
    if (!mem || base_va == 0) return false;

    uint32_t fbp[16] = {};
    if (!vulkend_mem_read(mem, as_nr, base_va, fbp, sizeof(fbp), VULKEND_ACCESS_READ).ok) {
        return false;
    }
    const uint64_t tiler_va = ((static_cast<uint64_t>(fbp[15]) << 32) | fbp[14]) & 0x0000FFFFFFFFFFFFULL;
    {
        std::lock_guard<std::mutex> lk(g_gfx_queue_mu);
        auto it = g_gfx_queues.find(tiler_va);
        if (it != g_gfx_queues.end() && !it->second.empty()) {
            return false;
        }
    }

    const uint32_t width = (fbp[8] & 0xFFFFu) + 1u;
    const uint32_t height = ((fbp[8] >> 16) & 0xFFFFu) + 1u;
    const uint32_t min_x = fbp[9] & 0xFFFFu;
    const uint32_t min_y = (fbp[9] >> 16) & 0xFFFFu;
    uint32_t max_x = fbp[10] & 0xFFFFu;
    uint32_t max_y = (fbp[10] >> 16) & 0xFFFFu;
    if (max_x >= width) max_x = width - 1u;
    if (max_y >= height) max_y = height - 1u;
    if (min_x > max_x || min_y > max_y || width > 4096u || height > 4096u) {
        return false;
    }

    const uint32_t rt_count = std::min<uint32_t>(((fbp[11] >> 19) & 0xFu) + 1u, 8u);
    const bool has_zs_ext = ((fbp[12] >> 21) & 1u) != 0;
    const bool z_write_en = ((fbp[12] >> 18) & 1u) != 0;
    const bool s_write_en = ((fbp[12] >> 8) & 1u) != 0;
    if (has_zs_ext && (z_write_en || s_write_en)) {
        return false;
    }

    const uint64_t frame_dcds_va = ((static_cast<uint64_t>(fbp[7]) << 32) | fbp[6]) & 0x0000FFFFFFFFFFFFULL;
    const uint32_t pre0 = fbp[0] & 7u;
    const uint32_t pre1 = (fbp[0] >> 3) & 7u;
    const uint32_t post = (fbp[0] >> 6) & 7u;
    if (frame_dcds_va != 0u && (pre0 != 0u || pre1 != 0u || post != 0u)) {
        return false;
    }

    const uint64_t rt_base_va = base_va + 128ULL + (has_zs_ext ? 64ULL : 0ULL);
    RtDescInfo fast_rts[8] = {};
    for (uint32_t rt = 0; rt < rt_count; ++rt) {
        uint32_t rtd[16] = {};
        if (!vulkend_mem_read(mem, as_nr, rt_base_va + rt * 64ULL, rtd, sizeof(rtd), VULKEND_ACCESS_READ).ok) {
            continue;
        }
        RtDescInfo &ri = fast_rts[rt];
        ri.valid = true;
        ri.int_fmt = (rtd[0] >> 26) & 0x3Fu;
        ri.write_en = (rtd[1] & 1u) != 0;
        ri.wb_fmt = (rtd[1] >> 3) & 0x1Fu;
        ri.blk_fmt = (rtd[1] >> 8) & 0xFu;
        ri.wb_msaa = (rtd[1] >> 12) & 3u;
        ri.srgb = ((rtd[1] >> 14) & 1u) != 0;
        ri.swizzle = (rtd[1] >> 16) & 0xFFFu;
        ri.clean_write = ((rtd[1] >> 31) & 1u) != 0;
        ri.dst_va = (static_cast<uint64_t>(rtd[9]) << 32) | rtd[8];
        ri.bpp = color_format_bpp(ri.wb_fmt, ri.int_fmt);
        const uint32_t raw_rstride = rtd[10] & 0x07FFFFFFu;
        ri.row_stride = raw_rstride ? raw_rstride : (width * ri.bpp);
        const bool int_is_float = (ri.int_fmt >= 16u && ri.int_fmt <= 20u);
        ri.is_raw = !int_is_float && (ri.int_fmt == 0u || ri.int_fmt >= 32u || ri.wb_fmt <= 7u);
        for (int k = 0; k < 4; ++k) ri.clr[k] = rtd[12 + k];
        ri.clear_rgba = decode_rtd_clear_rgba(ri.int_fmt, ri.clr, ri.srgb);

        if (!ri.write_en || ri.dst_va == 0u) continue;
        if (!ri.clean_write) continue; /* Load-only with no draws is a no-op. */
        if (ri.blk_fmt != 2u || ri.bpp == 0u || ri.bpp > 16u) {
            return false;
        }
    }

    const uint32_t span_w = max_x - min_x + 1u;
    std::vector<uint8_t> row_buf;
    for (uint32_t rt = 0; rt < rt_count; ++rt) {
        const RtDescInfo &ri = fast_rts[rt];
        if (!ri.valid || !ri.write_en || ri.dst_va == 0u || !ri.clean_write) continue;
        uint8_t px[16] = {};
        pack_rgba_to_wb(ri.clear_rgba, ri.clr, ri.is_raw, ri.int_fmt, ri.wb_fmt, ri.swizzle, ri.srgb, px, ri.bpp);
        const size_t row_bytes = static_cast<size_t>(span_w) * ri.bpp;
        row_buf.resize(row_bytes);
        for (uint32_t x = 0; x < span_w; ++x) {
            std::memcpy(row_buf.data() + static_cast<size_t>(x) * ri.bpp, px, ri.bpp);
        }
        for (uint32_t y = min_y; y <= max_y; ++y) {
            uint64_t va = ri.dst_va + static_cast<uint64_t>(y) * ri.row_stride +
                          static_cast<uint64_t>(min_x) * ri.bpp;
            vulkend_mem_write(mem, as_nr, va, row_buf.data(), row_bytes);
        }
    }
    return true;
}

bool nterp_csf_gfx_exec_fragment(struct vulkend_mem *mem,
                                 uint32_t as_nr,
                                 uint64_t fbd_va,
                                 int debug_log) noexcept {
    if (nterp_csf_gfx_try_fast_clear(mem, as_nr, fbd_va)) {
        return true;
    }
    uint64_t base_va = fbd_va & ~0x3FULL;
    if (!mem || base_va == 0) return false;

    uint32_t fbp[16] = {};
    if (!vulkend_mem_read(mem, as_nr, base_va, fbp, sizeof(fbp), VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint64_t tiler_va = ((static_cast<uint64_t>(fbp[15]) << 32) | fbp[14]) & 0x0000FFFFFFFFFFFFULL;
    const uint32_t fbd_layer_idx = (fbp[0] >> 24) & 0xFFu;
    uint32_t tiler_layer_count = 1u;
    if (tiler_va != 0u) {
        uint32_t tw4 = 0u;
        if (vulkend_mem_read(mem, as_nr, tiler_va + 16ULL, &tw4, 4u, VULKEND_ACCESS_READ).ok) {
            tiler_layer_count = (tw4 & 0xFFu) + 1u;
        }
    }
    const bool last_layer = (fbd_layer_idx + 1u >= tiler_layer_count);

    std::vector<QueuedGfxDraw> draws;
    {
        std::lock_guard<std::mutex> lk(g_gfx_queue_mu);
        auto it = g_gfx_queues.find(tiler_va);
        if (it != g_gfx_queues.end()) {
            if (last_layer) {
                draws = std::move(it->second);
                g_gfx_queues.erase(it);
            } else {
                draws = it->second;
            }
        }
    }

    /* Handle both clear-only passes (draws.empty()) and draw passes directly so
       Linear, 16x16 U-interleaved, and AFBC writeback all share one path. */

    HostFb fb{};
    fb.width = (fbp[8] & 0xFFFFu) + 1u;
    fb.height = ((fbp[8] >> 16) & 0xFFFFu) + 1u;
    fb.min_x = fbp[9] & 0xFFFFu;
    fb.min_y = (fbp[9] >> 16) & 0xFFFFu;
    fb.max_x = fbp[10] & 0xFFFFu;
    fb.max_y = (fbp[10] >> 16) & 0xFFFFu;
    if (fb.max_x >= fb.width) fb.max_x = fb.width - 1u;
    if (fb.max_y >= fb.height) fb.max_y = fb.height - 1u;
    if (fb.min_x > fb.max_x || fb.min_y > fb.max_y || fb.width > 4096u || fb.height > 4096u) {
        return vulkend_exec_csf_fragment_pass(mem, as_nr, fbd_va);
    }

    fb.layer_index = (fbp[0] >> 24) & 0xFFu;
    {
        const uint64_t fa = (static_cast<uint64_t>(fbp[3]) << 32) | fbp[2];
        fb.frame_argument = (fa != 0ULL) ? fa : static_cast<uint64_t>(fb.layer_index);
    }
    fb.sample_count = 1u << (fbp[11] & 7u);
    fb.rt_count = std::min<uint32_t>(((fbp[11] >> 19) & 0xFu) + 1u, 8u);
    bool has_zs_ext = ((fbp[12] >> 21) & 1u) != 0;
    uint8_t s_clear = static_cast<uint8_t>(fbp[12] & 0xFFu);
    float z_clear = u32_to_f32(fbp[13]);
    uint64_t rt_base_va = base_va + 128ULL + (has_zs_ext ? 64ULL : 0ULL);

    bool z_write_en = ((fbp[12] >> 18) & 1u) != 0;
    bool z_preload_en = ((fbp[12] >> 19) & 1u) != 0;
    bool s_write_en = ((fbp[12] >> 8) & 1u) != 0;
    bool s_preload_en = ((fbp[12] >> 9) & 1u) != 0;

    const size_t npix = static_cast<size_t>(fb.width) * fb.height;
    fb.depth.assign(npix, z_clear);
    fb.stencil.assign(npix, s_clear);

    uint32_t zs_fmt = 0u, zs_blk_fmt = 0u, zs_row_stride = 0u, zs_afbc_body_off = 0u;
    uint64_t zs_va = 0u;
    if (has_zs_ext) {
        uint32_t zse[16] = {};
        if (vulkend_mem_read(mem, as_nr, base_va + 128ULL, zse, sizeof(zse), VULKEND_ACCESS_READ).ok) {
            zs_fmt = zse[0] & 0xFu;
            fb.zs_fmt = zs_fmt;
            zs_blk_fmt = (zse[0] >> 4) & 0xFu;
            zs_va = (static_cast<uint64_t>(zse[9]) << 32) | zse[8];
            zs_row_stride = zse[10];
            zs_afbc_body_off = zse[11];
        }
    }
    uint32_t zs_bpp = zs_format_bpp(zs_fmt);
    if (has_zs_ext && (z_preload_en || s_preload_en) && zs_va != 0u && zs_bpp > 0u) {
        if (zs_blk_fmt == 2u) { /* Linear */
            uint32_t rstride = zs_row_stride ? zs_row_stride : fb.width * zs_bpp;
            std::vector<uint8_t> row_buf(static_cast<size_t>(fb.max_x - fb.min_x + 1u) * zs_bpp);
            for (uint32_t y = fb.min_y; y <= fb.max_y; ++y) {
                uint64_t va = zs_va + static_cast<uint64_t>(y) * rstride + static_cast<uint64_t>(fb.min_x) * zs_bpp;
                if (vulkend_mem_read(mem, as_nr, va, row_buf.data(), row_buf.size(), VULKEND_ACCESS_READ).ok) {
                    for (uint32_t x = fb.min_x; x <= fb.max_x; ++x) {
                        size_t idx = static_cast<size_t>(y) * fb.width + x;
                        float dz = fb.depth[idx];
                        uint8_t ds = fb.stencil[idx];
                        unpack_zs_pixel(row_buf.data() + static_cast<size_t>(x - fb.min_x) * zs_bpp, zs_fmt, dz, ds);
                        if (z_preload_en) fb.depth[idx] = dz;
                        if (s_preload_en && zs_fmt == 5u) fb.stencil[idx] = ds;
                    }
                }
            }
        } else if (zs_blk_fmt == 1u) { /* Tiled U-Interleaved 16x16 */
            uint32_t tile_bytes = 256u * zs_bpp;
            uint32_t tiles_x = (fb.width + 15u) / 16u;
            uint32_t tile_row_stride = zs_row_stride ? zs_row_stride : (tiles_x * tile_bytes);
            std::vector<uint8_t> tbuf(tile_bytes);
            for (uint32_t ty = fb.min_y / 16u; ty <= fb.max_y / 16u; ++ty) {
                for (uint32_t tx = fb.min_x / 16u; tx <= fb.max_x / 16u; ++tx) {
                    uint64_t tva = zs_va + static_cast<uint64_t>(ty) * tile_row_stride + static_cast<uint64_t>(tx) * tile_bytes;
                    if (!vulkend_mem_read(mem, as_nr, tva, tbuf.data(), tbuf.size(), VULKEND_ACCESS_READ).ok) continue;
                    for (uint32_t ly = 0; ly < 16u; ++ly) {
                        uint32_t y = ty * 16u + ly;
                        if (y < fb.min_y || y > fb.max_y) continue;
                        for (uint32_t lx = 0; lx < 16u; ++lx) {
                            uint32_t x = tx * 16u + lx;
                            if (x < fb.min_x || x > fb.max_x) continue;
                            uint32_t uidx = morton_interleave_16x16(lx, ly);
                            size_t idx = static_cast<size_t>(y) * fb.width + x;
                            float dz = fb.depth[idx];
                            uint8_t ds = fb.stencil[idx];
                            unpack_zs_pixel(tbuf.data() + static_cast<size_t>(uidx) * zs_bpp, zs_fmt, dz, ds);
                            if (z_preload_en) fb.depth[idx] = dz;
                            if (s_preload_en && zs_fmt == 5u) fb.stencil[idx] = ds;
                        }
                    }
                }
            }
        }
    }

    for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
        uint32_t rtd[16] = {};
        if (!vulkend_mem_read(mem, as_nr, rt_base_va + rt * 64ULL, rtd, sizeof(rtd), VULKEND_ACCESS_READ).ok) {
            continue;
        }
        RtDescInfo &ri = fb.rts[rt];
        ri.valid = true;
        ri.int_fmt = (rtd[0] >> 26) & 0x3Fu;
        ri.write_en = (rtd[1] & 1u) != 0;
        ri.wb_fmt = (rtd[1] >> 3) & 0x1Fu;
        ri.blk_fmt = (rtd[1] >> 8) & 0xFu;
        ri.wb_msaa = (rtd[1] >> 12) & 3u;
        ri.srgb = ((rtd[1] >> 14) & 1u) != 0;
        for (const auto &d : draws) {
            if (rt < 8u && d.blends[rt].srgb) {
                if (!ri.srgb) {
                    static uint32_t s_nterp_blend_srgb_logs = 0u;
                    if (s_nterp_blend_srgb_logs < 8u) {
                        ++s_nterp_blend_srgb_logs;
                        std::fprintf(stderr, "[nterp_csf_gfx] BLEND_SRGB_PROMOTE_NTERP rt=%u rtd_srgb=0 blend_srgb=1\n", rt);
                    }
                    ri.srgb = true;
                }
                break;
            }
        }
        ri.swizzle = (rtd[1] >> 16) & 0xFFFu;
        ri.clean_write = ((rtd[1] >> 31) & 1u) != 0;
        ri.afbc_ytr = (rtd[2] & 1u) != 0;
        ri.afbc_split = ((rtd[2] >> 1) & 1u) != 0;
        ri.afbc_wide = ((rtd[2] >> 2) & 1u) != 0;
        ri.dst_va = (static_cast<uint64_t>(rtd[9]) << 32) | rtd[8];
        ri.bpp = color_format_bpp(ri.wb_fmt, ri.int_fmt);
        const uint32_t raw_rstride = rtd[10] & 0x07FFFFFFu;
        ri.row_stride = raw_rstride ? raw_rstride : (fb.width * ri.bpp);
        ri.surface_stride = rtd[11];
        ri.afbc_body_offset = rtd[11];
        const bool int_is_float = (ri.int_fmt >= 16u && ri.int_fmt <= 20u);
        ri.is_raw = !int_is_float && (ri.int_fmt == 0u || ri.int_fmt >= 32u || ri.wb_fmt <= 7u);
        for (int k = 0; k < 4; ++k) ri.clr[k] = rtd[12 + k];
        ri.clear_rgba = decode_rtd_clear_rgba(ri.int_fmt, ri.clr, ri.srgb);

        fb.color[rt].assign(npix, ri.clear_rgba);
        if (fb.sample_count > 1u && fb.sample_count <= 16u && !ri.is_raw) {
            fb.msaa_color[rt].assign(npix * fb.sample_count, ri.clear_rgba);
        }
        if (ri.is_raw) {
            fb.raw_color[rt].resize(npix * 4u);
            for (size_t p = 0; p < npix; ++p) {
                std::memcpy(&fb.raw_color[rt][p * 4u], ri.clr, 16u);
            }
        }

        /* When LOAD_OP_LOAD is used (clean_write == false), load existing surface contents. */
        if (!ri.clean_write && ri.dst_va != 0 && (ri.blk_fmt == 1u || ri.blk_fmt == 2u)) {
            for (uint32_t y = fb.min_y; y <= fb.max_y; ++y) {
                for (uint32_t x = fb.min_x; x <= fb.max_x; ++x) {
                    uint64_t va = 0;
                    if (ri.blk_fmt == 2u) {
                        va = ri.dst_va + static_cast<uint64_t>(y) * ri.row_stride + static_cast<uint64_t>(x) * ri.bpp;
                    } else {
                        uint32_t tx = x >> 4, ty = y >> 4;
                        va = ri.dst_va + static_cast<uint64_t>(ty) * ri.row_stride +
                             static_cast<uint64_t>(tx) * (256u * ri.bpp) +
                             static_cast<uint64_t>(morton_interleave_16x16(x & 15u, y & 15u)) * ri.bpp;
                    }
                    uint8_t px[16] = {};
                    if (vulkend_mem_read(mem, as_nr, va, px, ri.bpp, VULKEND_ACCESS_READ).ok) {
                        size_t idx = static_cast<size_t>(y) * fb.width + x;
                        if (ri.is_raw) {
                            std::memcpy(&fb.raw_color[rt][idx * 4u], px, std::min<uint32_t>(ri.bpp, 16u));
                        } else {
                            fb.color[rt][idx] = unpack_wb_to_rgba(px, ri.int_fmt, ri.wb_fmt, ri.swizzle, ri.srgb);
                        }
                    }
                }
            }
        } else if (ri.dst_va != 0 && (ri.blk_fmt == 12u || ri.blk_fmt == 13u) &&
                   ri.bpp >= 1u && ri.bpp <= 4u &&
                   (!ri.clean_write || fb.min_x > 0u || fb.min_y > 0u ||
                    fb.max_x + 1u < fb.width || fb.max_y + 1u < fb.height)) {
            vulkend_afbc_desc_t desc{};
            desc.width = fb.width;
            desc.height = fb.height;
            desc.bpp = ri.bpp;
            desc.sb_size = ri.afbc_wide ? VULKEND_AFBC_SB_32X8 : VULKEND_AFBC_SB_16X16;
            desc.ytr = ri.afbc_ytr;
            desc.split_block = ri.afbc_split;
            desc.tiled_headers = (ri.blk_fmt == 13u);
            size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
            if (vulkend_afbc_calc_layout(&desc, &hdr_bytes, &body_off, &total_bytes) == VULKEND_FAULT_NONE &&
                total_bytes <= (64u << 20)) {
                std::vector<uint8_t> afbc_buf(total_bytes, 0);
                if (vulkend_mem_read(mem, as_nr, ri.dst_va, afbc_buf.data(), hdr_bytes, VULKEND_ACCESS_READ).ok) {
                    size_t src_body_off = (ri.afbc_body_offset != 0u) ? ri.afbc_body_offset : body_off;
                    vulkend_mem_read(mem, as_nr, ri.dst_va + src_body_off,
                                     afbc_buf.data() + body_off, total_bytes - body_off, VULKEND_ACCESS_READ);
                    if (src_body_off != body_off) {
                        int64_t delta = static_cast<int64_t>(body_off) - static_cast<int64_t>(src_body_off);
                        for (size_t off = 0; off < hdr_bytes; off += 16u) {
                            uint32_t poff = 0;
                            std::memcpy(&poff, afbc_buf.data() + off, 4u);
                            if (poff != 0u && poff != 0xFFFFFFFFu) {
                                uint32_t adj = static_cast<uint32_t>(static_cast<int64_t>(poff) + delta);
                                std::memcpy(afbc_buf.data() + off, &adj, 4u);
                            }
                        }
                    }
                    std::vector<uint8_t> lin(static_cast<size_t>(fb.width) * fb.height * ri.bpp, 0);
                    if (vulkend_afbc_decode(&desc, afbc_buf.data(), afbc_buf.size(),
                                            lin.data(), fb.width * ri.bpp) == VULKEND_FAULT_NONE) {
                        for (uint32_t y = 0u; y < fb.height; ++y) {
                            for (uint32_t x = 0u; x < fb.width; ++x) {
                                const bool in_bbox = (x >= fb.min_x && x <= fb.max_x &&
                                                      y >= fb.min_y && y <= fb.max_y);
                                if (ri.clean_write && in_bbox) continue;
                                size_t idx = static_cast<size_t>(y) * fb.width + x;
                                const uint8_t *px = lin.data() + idx * ri.bpp;
                                if (ri.is_raw) {
                                    std::memcpy(&fb.raw_color[rt][idx * 4u], px, ri.bpp);
                                } else {
                                    fb.color[rt][idx] = unpack_wb_to_rgba(px, ri.int_fmt, ri.wb_fmt, ri.swizzle, ri.srgb);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (debug_log >= 4 && draws.empty()) {
        uint32_t fbp2[16] = {};
        vulkend_mem_read(mem, as_nr, base_va + 64ULL, fbp2, sizeof(fbp2), VULKEND_ACCESS_READ);
        std::fprintf(stderr, "[nterp_csf_gfx] FBD_EMPTY_DRAWS fbd=0x%llx tiler=0x%llx rt_cnt=%u wh=(%u,%u) fbp0..7=(%08x %08x %08x %08x %08x %08x %08x %08x) fbp11=0x%08x pre=(%08x %08x %08x %08x)\n",
                     static_cast<unsigned long long>(base_va), static_cast<unsigned long long>(tiler_va),
                     fb.rt_count, fb.width, fb.height,
                     fbp[0], fbp[1], fbp[2], fbp[3], fbp[4], fbp[5], fbp[6], fbp[7], fbp[11],
                     fbp2[0], fbp2[1], fbp2[2], fbp2[3]);
        for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
            uint32_t rtd[16] = {};
            vulkend_mem_read(mem, as_nr, rt_base_va + rt * 64ULL, rtd, sizeof(rtd), VULKEND_ACCESS_READ);
            std::fprintf(stderr, "  rtd[%u]: %08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x\n",
                         rt, rtd[0], rtd[1], rtd[2], rtd[3], rtd[4], rtd[5], rtd[6], rtd[7],
                         rtd[8], rtd[9], rtd[10], rtd[11]);
        }
    }
    auto run_frame_shader_dcd = [&](uint64_t dcd_va) {
        uint32_t d[32] = {};
        if (!vulkend_mem_read(mem, as_nr, dcd_va, d, sizeof(d), VULKEND_ACCESS_READ).ok) return;
        uint64_t spd_va = ((static_cast<uint64_t>(d[27]) << 32) | d[26]) & 0x0000FFFFFFFFFFFFULL;
        if (spd_va == 0) return;
        QueuedGfxDraw fd{};
        fd.is_fullscreen = true;
        fd.frag_shader_va = read_spd_shader_va(mem, as_nr, spd_va);
        if (fd.frag_shader_va == 0) return;
        scan_gfx_shader(mem, as_nr, fd.frag_shader_va, fd.frag_code, &fd.frag_code_hash);
        if (fd.frag_code.empty()) return;
        { uint64_t raw_fsrt = ((static_cast<uint64_t>(d[25]) << 32) | d[24]) & 0x0000FFFFFFFFFFFFULL; fd.frag_srt_va = raw_fsrt & ~0x3FULL; fd.frag_srt_count = static_cast<uint32_t>(raw_fsrt & 0x3Fu); }
        uint64_t raw_fau = (static_cast<uint64_t>(d[31]) << 32) | d[30];
        read_fau_words(mem, as_nr, raw_fau, fd.frag_fau, &fd.frag_fau_cnt);
        uint64_t tsd_va = ((static_cast<uint64_t>(d[29]) << 32) | d[28]) & 0x0000FFFFFFFFFFFFULL;
        read_tsd_ptrs(mem, as_nr, tsd_va, &fd.frag_tls, &fd.frag_tls_stride, &fd.frag_wls);
        fd.dcd_flags0 = d[0];
        fd.dcd_flags1 = d[1];
        fd.scissor_min_x = fb.min_x;
        fd.scissor_min_y = fb.min_y;
        fd.scissor_max_x = fb.max_x;
        fd.scissor_max_y = fb.max_y;
        uint64_t raw_blend = (static_cast<uint64_t>(d[13]) << 32) | d[12];
        uint64_t ds_va = (static_cast<uint64_t>(d[11]) << 32) | d[10];
        parse_blend_and_ds_raw(mem, as_nr, raw_blend, ds_va, fd);
        if (fb.sample_count > 1u && fb.sample_count <= 16u) {
            std::vector<NterpVec4> accum[8];
            for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
                accum[rt].assign(npix, NterpVec4{0.0f, 0.0f, 0.0f, 0.0f});
            }
            for (uint32_t s = 0; s < fb.sample_count; ++s) {
                fb.cur_sample_id = s;
                run_queued_draw(mem, as_nr, fd, fb, debug_log);
                for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
                    for (size_t i = 0; i < npix; ++i) {
                        accum[rt][i].x += fb.color[rt][i].x;
                        accum[rt][i].y += fb.color[rt][i].y;
                        accum[rt][i].z += fb.color[rt][i].z;
                        accum[rt][i].w += fb.color[rt][i].w;
                    }
                }
            }
            fb.cur_sample_id = 0u;
            const float inv_n = 1.0f / static_cast<float>(fb.sample_count);
            for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
                for (size_t i = 0; i < npix; ++i) {
                    fb.color[rt][i].x = accum[rt][i].x * inv_n;
                    fb.color[rt][i].y = accum[rt][i].y * inv_n;
                    fb.color[rt][i].z = accum[rt][i].z * inv_n;
                    fb.color[rt][i].w = accum[rt][i].w * inv_n;
                }
            }
        } else {
            run_queued_draw(mem, as_nr, fd, fb, debug_log);
        }
    };

    const uint64_t frame_dcds_va = ((static_cast<uint64_t>(fbp[7]) << 32) | fbp[6]) & 0x0000FFFFFFFFFFFFULL;
    const uint32_t pre0_mode = fbp[0] & 7u;
    const uint32_t pre1_mode = (fbp[0] >> 3) & 7u;
    const uint32_t post_mode = (fbp[0] >> 6) & 7u;
    if (frame_dcds_va != 0) {
        if (pre0_mode != 0u) run_frame_shader_dcd(frame_dcds_va + 0ULL);
        if (pre1_mode != 0u) run_frame_shader_dcd(frame_dcds_va + 128ULL);
    }

    for (const auto &d : draws) {
        run_queued_draw(mem, as_nr, d, fb, debug_log);
    }

    if (frame_dcds_va != 0 && post_mode != 0u) {
        run_frame_shader_dcd(frame_dcds_va + 256ULL);
    }

    /* Write back all active RTs (Linear and 16x16 U-Interleaved). */
    for (uint32_t rt = 0; rt < fb.rt_count; ++rt) {
        const RtDescInfo &ri = fb.rts[rt];
        if (!ri.valid || !ri.write_en || ri.dst_va == 0 ||
            (ri.blk_fmt != 1u && ri.blk_fmt != 2u && ri.blk_fmt != 12u && ri.blk_fmt != 13u)) {
            continue;
        }
        if (ri.blk_fmt == 12u || ri.blk_fmt == 13u) {
            if (debug_log >= 2) {
                std::fprintf(stderr, "[nterp_csf_gfx] AFBC_WB blk=%u bpp=%u ytr=%d split=%d wide=%d dst=0x%llx stride=%u body_off=%u\n",
                             ri.blk_fmt, ri.bpp, ri.afbc_ytr ? 1 : 0, ri.afbc_split ? 1 : 0, ri.afbc_wide ? 1 : 0,
                             static_cast<unsigned long long>(ri.dst_va), ri.row_stride, ri.afbc_body_offset);
            }
            if (ri.bpp >= 1u && ri.bpp <= 4u) {
                std::vector<uint8_t> lin(static_cast<size_t>(fb.width) * fb.height * ri.bpp, 0);
                for (uint32_t y = 0; y < fb.height; ++y) {
                    for (uint32_t x = 0; x < fb.width; ++x) {
                        size_t idx = static_cast<size_t>(y) * fb.width + x;
                        uint8_t px[16] = {};
                        const uint32_t *rawp = ri.is_raw ? &fb.raw_color[rt][idx * 4u] : ri.clr;
                        pack_rgba_to_wb(fb.color[rt][idx], rawp, ri.is_raw, ri.int_fmt, ri.wb_fmt, ri.swizzle, ri.srgb, px, ri.bpp);
                        std::memcpy(lin.data() + idx * ri.bpp, px, ri.bpp);
                    }
                }
                vulkend_afbc_desc_t desc{};
                desc.width = fb.width;
                desc.height = fb.height;
                desc.bpp = ri.bpp;
                desc.sb_size = ri.afbc_wide ? VULKEND_AFBC_SB_32X8 : VULKEND_AFBC_SB_16X16;
                desc.ytr = ri.afbc_ytr;
                desc.split_block = ri.afbc_split;
                desc.tiled_headers = (ri.blk_fmt == 13u);
                size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
                if (vulkend_afbc_calc_layout(&desc, &hdr_bytes, &body_off, &total_bytes) == VULKEND_FAULT_NONE &&
                    total_bytes <= (64u << 20)) {
                    std::vector<uint8_t> enc(total_bytes, 0);
                    if (vulkend_afbc_encode(&desc, lin.data(), fb.width * ri.bpp, enc.data(), enc.size()) == VULKEND_FAULT_NONE) {
                        size_t dst_body_off = (ri.afbc_body_offset != 0u) ? ri.afbc_body_offset : body_off;
                        if (dst_body_off != body_off) {
                            int64_t delta = static_cast<int64_t>(dst_body_off) - static_cast<int64_t>(body_off);
                            for (size_t off = 0; off < hdr_bytes; off += 16u) {
                                uint32_t poff = 0;
                                std::memcpy(&poff, enc.data() + off, 4u);
                                if (poff != 0u && poff != 0xFFFFFFFFu) {
                                    uint32_t adj = static_cast<uint32_t>(static_cast<int64_t>(poff) + delta);
                                    std::memcpy(enc.data() + off, &adj, 4u);
                                }
                            }
                            vulkend_mem_write(mem, as_nr, ri.dst_va, enc.data(), hdr_bytes);
                            vulkend_mem_write(mem, as_nr, ri.dst_va + dst_body_off,
                                              enc.data() + body_off, total_bytes - body_off);
                        } else {
                            vulkend_mem_write(mem, as_nr, ri.dst_va, enc.data(), enc.size());
                        }
                    }
                }
            }
            continue;
        }
        const bool msaa_layered = (!fb.msaa_color[rt].empty() && fb.sample_count > 1u &&
                                   ri.wb_msaa == 3u && ri.surface_stride > 0u);
        const bool msaa_average = (!fb.msaa_color[rt].empty() && fb.sample_count > 1u &&
                                   ri.wb_msaa == 1u && !draws.empty());
        const uint32_t wb_surfaces = msaa_layered ? fb.sample_count : 1u;
        auto get_wb_color = [&](size_t idx, uint32_t surf) -> NterpVec4 {
            if (msaa_layered) return fb.msaa_color[rt][idx * fb.sample_count + surf];
            if (msaa_average) {
                NterpVec4 acc{0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t s = 0; s < fb.sample_count; ++s) {
                    const auto &c = fb.msaa_color[rt][idx * fb.sample_count + s];
                    acc.x += c.x; acc.y += c.y; acc.z += c.z; acc.w += c.w;
                }
                const float inv = 1.0f / static_cast<float>(fb.sample_count);
                return NterpVec4{acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv};
            }
            return fb.color[rt][idx];
        };
        for (uint32_t surf = 0; surf < wb_surfaces; ++surf) {
            const uint64_t surf_dst_va = ri.dst_va + static_cast<uint64_t>(surf) * ri.surface_stride;
            if (ri.blk_fmt == 2u) {
                std::vector<uint8_t> row_buf(static_cast<size_t>(fb.max_x - fb.min_x + 1u) * ri.bpp);
                for (uint32_t y = fb.min_y; y <= fb.max_y; ++y) {
                    for (uint32_t x = fb.min_x; x <= fb.max_x; ++x) {
                        size_t idx = static_cast<size_t>(y) * fb.width + x;
                        uint8_t px[16] = {};
                        const uint32_t *rawp = ri.is_raw ? &fb.raw_color[rt][idx * 4u] : ri.clr;
                        pack_rgba_to_wb(get_wb_color(idx, surf), rawp, ri.is_raw, ri.int_fmt, ri.wb_fmt, ri.swizzle, ri.srgb, px, ri.bpp);
                        std::memcpy(row_buf.data() + static_cast<size_t>(x - fb.min_x) * ri.bpp, px, ri.bpp);
                    }
                    uint64_t va = surf_dst_va + static_cast<uint64_t>(y) * ri.row_stride + static_cast<uint64_t>(fb.min_x) * ri.bpp;
                    vulkend_mem_write(mem, as_nr, va, row_buf.data(), row_buf.size());
                }
            } else {
                uint32_t tile_bytes = 256u * ri.bpp;
                std::vector<uint8_t> tile_buf(tile_bytes);
                uint32_t tx0 = fb.min_x >> 4, tx1 = fb.max_x >> 4;
                uint32_t ty0 = fb.min_y >> 4, ty1 = fb.max_y >> 4;
                for (uint32_t ty = ty0; ty <= ty1; ++ty) {
                    for (uint32_t tx = tx0; tx <= tx1; ++tx) {
                        uint64_t tile_va = surf_dst_va + static_cast<uint64_t>(ty) * ri.row_stride +
                                           static_cast<uint64_t>(tx) * tile_bytes;
                        uint32_t x0 = tx << 4, y0 = ty << 4;
                        bool full_tile = (x0 >= fb.min_x && (x0 + 15u) <= fb.max_x &&
                                          y0 >= fb.min_y && (y0 + 15u) <= fb.max_y);
                        if (full_tile) {
                            for (uint32_t ly = 0; ly < 16u; ++ly) {
                                for (uint32_t lx = 0; lx < 16u; ++lx) {
                                    size_t idx = static_cast<size_t>(y0 + ly) * fb.width + (x0 + lx);
                                    uint8_t px[16] = {};
                                    const uint32_t *rawp = ri.is_raw ? &fb.raw_color[rt][idx * 4u] : ri.clr;
                                    pack_rgba_to_wb(get_wb_color(idx, surf), rawp, ri.is_raw, ri.int_fmt, ri.wb_fmt, ri.swizzle, ri.srgb, px, ri.bpp);
                                    std::memcpy(tile_buf.data() + static_cast<size_t>(morton_interleave_16x16(lx, ly)) * ri.bpp,
                                                px, ri.bpp);
                                }
                            }
                            vulkend_mem_write(mem, as_nr, tile_va, tile_buf.data(), tile_bytes);
                        } else {
                            uint32_t ly0 = (y0 < fb.min_y) ? (fb.min_y - y0) : 0u;
                            uint32_t ly1 = (y0 + 15u > fb.max_y) ? (fb.max_y - y0) : 15u;
                            uint32_t lx0 = (x0 < fb.min_x) ? (fb.min_x - x0) : 0u;
                            uint32_t lx1 = (x0 + 15u > fb.max_x) ? (fb.max_x - x0) : 15u;
                            for (uint32_t ly = ly0; ly <= ly1; ++ly) {
                                for (uint32_t lx = lx0; lx <= lx1; ++lx) {
                                    size_t idx = static_cast<size_t>(y0 + ly) * fb.width + (x0 + lx);
                                    uint8_t px[16] = {};
                                    const uint32_t *rawp = ri.is_raw ? &fb.raw_color[rt][idx * 4u] : ri.clr;
                                    pack_rgba_to_wb(get_wb_color(idx, surf), rawp, ri.is_raw, ri.int_fmt, ri.wb_fmt, ri.swizzle, ri.srgb, px, ri.bpp);
                                    uint64_t va = tile_va + static_cast<uint64_t>(morton_interleave_16x16(lx, ly)) * ri.bpp;
                                    vulkend_mem_write(mem, as_nr, va, px, ri.bpp);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /* Write back Depth/Stencil target when z_write_enable or s_write_enable is set. */
    if (has_zs_ext && (z_write_en || s_write_en) && zs_va != 0u && zs_bpp > 0u) {
        if (debug_log >= 2) {
            std::fprintf(stderr, "[nterp_csf_gfx] ZS_WB fmt=%u blk=%u bpp=%u dst=0x%llx stride=%u body_off=%u z_clr=%.4f z_pre=%d z_wr=%d box=(%u..%u,%u..%u)\n",
                         zs_fmt, zs_blk_fmt, zs_bpp, static_cast<unsigned long long>(zs_va), zs_row_stride, zs_afbc_body_off,
                         z_clear, z_preload_en ? 1 : 0, z_write_en ? 1 : 0, fb.min_x, fb.max_x, fb.min_y, fb.max_y);
        }
        if (zs_blk_fmt == 2u) { /* Linear */
            uint32_t rstride = zs_row_stride ? zs_row_stride : fb.width * zs_bpp;
            std::vector<uint8_t> row_buf(static_cast<size_t>(fb.max_x - fb.min_x + 1u) * zs_bpp);
            for (uint32_t y = fb.min_y; y <= fb.max_y; ++y) {
                for (uint32_t x = fb.min_x; x <= fb.max_x; ++x) {
                    size_t idx = static_cast<size_t>(y) * fb.width + x;
                    uint8_t px[4] = {};
                    pack_zs_pixel(fb.depth[idx], fb.stencil[idx], zs_fmt, px);
                    std::memcpy(row_buf.data() + static_cast<size_t>(x - fb.min_x) * zs_bpp, px, zs_bpp);
                }
                uint64_t va = zs_va + static_cast<uint64_t>(y) * rstride + static_cast<uint64_t>(fb.min_x) * zs_bpp;
                vulkend_mem_write(mem, as_nr, va, row_buf.data(), row_buf.size());
            }
        } else if (zs_blk_fmt == 1u) { /* Tiled U-Interleaved 16x16 */
            uint32_t tile_bytes = 256u * zs_bpp;
            uint32_t tiles_x = (fb.width + 15u) / 16u;
            uint32_t tile_row_stride = zs_row_stride ? zs_row_stride : (tiles_x * tile_bytes);
            std::vector<uint8_t> tbuf(tile_bytes, 0);
            for (uint32_t ty = fb.min_y / 16u; ty <= fb.max_y / 16u; ++ty) {
                for (uint32_t tx = fb.min_x / 16u; tx <= fb.max_x / 16u; ++tx) {
                    std::fill(tbuf.begin(), tbuf.end(), 0);
                    for (uint32_t ly = 0; ly < 16u; ++ly) {
                        uint32_t y = ty * 16u + ly;
                        if (y < fb.min_y || y > fb.max_y) continue;
                        for (uint32_t lx = 0; lx < 16u; ++lx) {
                            uint32_t x = tx * 16u + lx;
                            if (x < fb.min_x || x > fb.max_x) continue;
                            size_t idx = static_cast<size_t>(y) * fb.width + x;
                            uint8_t px[4] = {};
                            pack_zs_pixel(fb.depth[idx], fb.stencil[idx], zs_fmt, px);
                            uint32_t uidx = morton_interleave_16x16(lx, ly);
                            std::memcpy(tbuf.data() + static_cast<size_t>(uidx) * zs_bpp, px, zs_bpp);
                        }
                    }
                    uint64_t tva = zs_va + static_cast<uint64_t>(ty) * tile_row_stride + static_cast<uint64_t>(tx) * tile_bytes;
                    vulkend_mem_write(mem, as_nr, tva, tbuf.data(), tbuf.size());
                }
            }
        } else if (zs_blk_fmt == 12u || zs_blk_fmt == 13u) { /* AFBC ZS */
            std::vector<uint8_t> lin(static_cast<size_t>(fb.width) * fb.height * zs_bpp, 0);
            for (uint32_t y = 0; y < fb.height; ++y) {
                for (uint32_t x = 0; x < fb.width; ++x) {
                    size_t idx = static_cast<size_t>(y) * fb.width + x;
                    uint8_t px[4] = {};
                    pack_zs_pixel(fb.depth[idx], fb.stencil[idx], zs_fmt, px);
                    std::memcpy(lin.data() + idx * zs_bpp, px, zs_bpp);
                }
            }
            vulkend_afbc_desc_t desc{};
            desc.width = fb.width;
            desc.height = fb.height;
            desc.bpp = zs_bpp;
            desc.sb_size = VULKEND_AFBC_SB_16X16;
            desc.ytr = false;
            desc.split_block = false;
            desc.tiled_headers = (zs_blk_fmt == 13u);
            size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
            if (vulkend_afbc_calc_layout(&desc, &hdr_bytes, &body_off, &total_bytes) == VULKEND_FAULT_NONE &&
                total_bytes <= (64u << 20)) {
                std::vector<uint8_t> enc(total_bytes, 0);
                if (vulkend_afbc_encode(&desc, lin.data(), fb.width * zs_bpp, enc.data(), enc.size()) == VULKEND_FAULT_NONE) {
                    size_t dst_body_off = (zs_afbc_body_off != 0u) ? zs_afbc_body_off : body_off;
                    if (dst_body_off != body_off) {
                        int64_t delta = static_cast<int64_t>(dst_body_off) - static_cast<int64_t>(body_off);
                        for (size_t off = 0; off < hdr_bytes; off += 16u) {
                            uint32_t poff = 0;
                            std::memcpy(&poff, enc.data() + off, 4u);
                            if (poff != 0u && poff != 0xFFFFFFFFu) {
                                uint32_t adj = static_cast<uint32_t>(static_cast<int64_t>(poff) + delta);
                                std::memcpy(enc.data() + off, &adj, 4u);
                            }
                        }
                        vulkend_mem_write(mem, as_nr, zs_va, enc.data(), hdr_bytes);
                        vulkend_mem_write(mem, as_nr, zs_va + dst_body_off,
                                          enc.data() + body_off, total_bytes - body_off);
                    } else {
                        vulkend_mem_write(mem, as_nr, zs_va, enc.data(), enc.size());
                    }
                }
            }
        }
    }

    return true;
}

static uint64_t fnv1a_bytes(const uint8_t *data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

/* Maps Mali CSF v10+ (Internal Format, Writeback Format) to Mali PixelFormat code (specs/csf/v11.xml). */
static uint16_t map_wb_fmt_to_mali_format(uint32_t int_fmt, uint32_t wb_fmt) noexcept {
    const bool is_float_int = (int_fmt >= 16u && int_fmt <= 20u);
    if (is_float_int) {
        switch (wb_fmt) {
            case 16u: return 199u; /* R16F */
            case 17u: return 207u; /* RG16F */
            case 18u: return 215u; /* RGB16F */
            case 19u: return 223u; /* RGBA16F */
            case 20u: return 89u;  /* RG11F_B10F */
            case 5u:  return 223u; /* RAW64 -> RGBA16F */
            case 7u:  return 191u; /* RAW128 -> RGBA32F */
            default:  return 0u;
        }
    }
    switch (wb_fmt) {
        case 0u:  return 131u; /* RAW8  -> R8_UINT */
        case 1u:  return 132u; /* RAW16 -> R16_UINT */
        case 3u:  return 133u; /* RAW32 -> R32_UINT */
        case 5u:  return 141u; /* RAW64 -> RG32_UINT (raw 64-bit bits, no f16 unpack/swizzle) */
        case 7u:  return 157u; /* RAW128 -> RGBA32_UINT (raw 128-bit bits, no f32 quant/swizzle) */
        case 16u: return 163u; /* R8_UNORM */
        case 17u: return 171u; /* RG8_UNORM */
        case 18u: return 179u; /* RGB8_UNORM */
        case 19u: return 187u; /* RGBA8_UNORM */
        case 20u: return 186u; /* RGBA4_UNORM */
        case 21u: return 64u;  /* RGB565 */
        case 22u: return 179u; /* R8G8B8_FROM_R8G8B8A2 */
        case 24u: return 67u;  /* R10G10B10A2 -> RGB10_A2_UNORM */
        case 25u: return 68u;  /* A2B10G10R10 -> A2_BGR10_UNORM */
        case 28u: return 65u;  /* R5G5B5A1 -> RGB5_A1_UNORM */
        case 29u: return 66u;  /* A1B5G5R5 -> A1_BGR5_UNORM */
        default:  return 0u;
    }
}

static uint16_t map_zs_fmt_to_mali_format(uint32_t zs_fmt) noexcept {
    switch (zs_fmt) {
        case 1u:  return 75u;  /* D16 */
        case 2u:  return 77u;  /* D24 -> D24X8 */
        case 4u:  return 77u;  /* D24X8 */
        case 5u:  return 78u;  /* D24S8 */
        case 14u: return 76u;  /* D32F */
        default:  return 0u;
    }
}

static bool map_blk_fmt_to_vulkend(uint32_t blk_fmt, vulkend_block_format_t *out) noexcept {
    switch (blk_fmt) {
        case 1u:  *out = VULKEND_BLOCK_TILED_U_INTERLEAVED; return true;
        case 2u:  *out = VULKEND_BLOCK_LINEAR; return true;
        case 8u:  *out = VULKEND_BLOCK_INTERLEAVED_64K; return true;
        case 12u: *out = VULKEND_BLOCK_AFBC; return true;
        case 13u: *out = VULKEND_BLOCK_AFBC_TILED; return true;
        default:  return false;
    }
}

static VkCompareOp map_mali_compare_op(uint32_t fn) noexcept {
    switch (fn & 7u) {
        case 0u: return VK_COMPARE_OP_NEVER;
        case 1u: return VK_COMPARE_OP_LESS;
        case 2u: return VK_COMPARE_OP_EQUAL;
        case 3u: return VK_COMPARE_OP_LESS_OR_EQUAL;
        case 4u: return VK_COMPARE_OP_GREATER;
        case 5u: return VK_COMPARE_OP_NOT_EQUAL;
        case 6u: return VK_COMPARE_OP_GREATER_OR_EQUAL;
        default: return VK_COMPARE_OP_ALWAYS;
    }
}

static VkStencilOp map_mali_stencil_op(uint32_t op) noexcept {
    switch (op & 7u) {
        case 0u: return VK_STENCIL_OP_KEEP;
        case 1u: return VK_STENCIL_OP_REPLACE;
        case 2u: return VK_STENCIL_OP_ZERO;
        case 3u: return VK_STENCIL_OP_INVERT;
        case 4u: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
        case 5u: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
        case 6u: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
        case 7u: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
        default: return VK_STENCIL_OP_KEEP;
    }
}

static bool map_mali_blend_factor(uint32_t op_c, bool inv_c, bool is_alpha, VkBlendFactor *out) noexcept {
    switch (op_c) {
        case 1u: *out = inv_c ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ZERO; return true;
        case 2u: *out = inv_c ? VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR : VK_BLEND_FACTOR_SRC_COLOR; return true;
        case 3u: *out = inv_c ? VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR : VK_BLEND_FACTOR_DST_COLOR; return true;
        case 5u: *out = inv_c ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_SRC_ALPHA; return true;
        case 6u: *out = inv_c ? VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA : VK_BLEND_FACTOR_DST_ALPHA; return true;
        case 7u:
            *out = is_alpha
                ? (inv_c ? VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA : VK_BLEND_FACTOR_CONSTANT_ALPHA)
                : (inv_c ? VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR : VK_BLEND_FACTOR_CONSTANT_COLOR);
            return true;
        default: return false;
    }
}

static bool map_mali_fixed_blend_ch(uint32_t fn, bool is_alpha,
                                    VkBlendOp *out_op, VkBlendFactor *out_src, VkBlendFactor *out_dst) noexcept {
    const uint32_t op_a = fn & 3u;
    const bool neg_a = ((fn >> 3) & 1u) != 0;
    const uint32_t op_b = (fn >> 4) & 3u;
    const bool neg_b = ((fn >> 7) & 1u) != 0;
    const uint32_t op_c = (fn >> 8) & 7u;
    const bool inv_c = ((fn >> 11) & 1u) != 0;

    if (op_c == 1u && !inv_c) {
        if (neg_a) return false;
        *out_op = VK_BLEND_OP_ADD;
        if (op_a == 2u) { *out_src = VK_BLEND_FACTOR_ONE; *out_dst = VK_BLEND_FACTOR_ZERO; return true; }
        if (op_a == 3u) { *out_src = VK_BLEND_FACTOR_ZERO; *out_dst = VK_BLEND_FACTOR_ONE; return true; }
        *out_src = VK_BLEND_FACTOR_ZERO; *out_dst = VK_BLEND_FACTOR_ZERO; return true;
    }
    VkBlendFactor fc = VK_BLEND_FACTOR_ZERO;
    VkBlendFactor ifc = VK_BLEND_FACTOR_ONE;
    if (!map_mali_blend_factor(op_c, inv_c, is_alpha, &fc) ||
        !map_mali_blend_factor(op_c, !inv_c, is_alpha, &ifc)) {
        return false;
    }
    if (op_b == 0u) {
        if (op_a == 0u || op_a == 1u) {
            *out_op = neg_b ? VK_BLEND_OP_REVERSE_SUBTRACT : VK_BLEND_OP_SUBTRACT;
            *out_src = fc; *out_dst = fc; return true;
        }
        if (op_a == 3u && !neg_a && !neg_b) {
            *out_op = VK_BLEND_OP_ADD; *out_src = fc; *out_dst = ifc; return true;
        }
        if (op_a == 2u && !neg_a && neg_b) {
            *out_op = VK_BLEND_OP_ADD; *out_src = ifc; *out_dst = fc; return true;
        }
        return false;
    }
    if (op_b == 1u && !neg_b && (op_a == 0u || op_a == 1u)) {
        *out_op = VK_BLEND_OP_ADD; *out_src = fc; *out_dst = fc; return true;
    }
    if (op_b == 2u) {
        if ((op_a == 0u || op_a == 1u) && !neg_b) {
            *out_op = VK_BLEND_OP_ADD; *out_src = fc; *out_dst = VK_BLEND_FACTOR_ZERO; return true;
        }
        if (op_a == 3u && !neg_a) {
            *out_op = neg_b ? VK_BLEND_OP_REVERSE_SUBTRACT : VK_BLEND_OP_ADD;
            *out_src = fc; *out_dst = VK_BLEND_FACTOR_ONE; return true;
        }
        return false;
    }
    if (op_b == 3u) {
        if ((op_a == 0u || op_a == 1u) && !neg_b) {
            *out_op = VK_BLEND_OP_ADD; *out_src = VK_BLEND_FACTOR_ZERO; *out_dst = fc; return true;
        }
        if (op_a == 2u && !neg_a) {
            *out_op = neg_b ? VK_BLEND_OP_SUBTRACT : VK_BLEND_OP_ADD;
            *out_src = VK_BLEND_FACTOR_ONE; *out_dst = fc; return true;
        }
        return false;
    }
    return false;
}

static bool map_mali_topology(uint32_t prim_type, VkPrimitiveTopology *out) noexcept {
    switch (prim_type) {
        case 1u:  *out = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; return true;
        case 2u:  *out = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; return true;
        case 4u:  *out = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP; return true;
        case 8u:  *out = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; return true;
        case 10u: *out = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; return true;
        case 12u: *out = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN; return true;
        default:  return false;
    }
}

bool nterp_csf_gfx_prepare_vulkend(struct vulkend_mem *mem,
                                   uint32_t as_nr,
                                   uint64_t fbd_va,
                                   PreparedVulkendGfxPass *out,
                                   int debug_log) noexcept {
    if (!mem || !out) return false;
    /* P9.3 (v159): Preserve vector capacities across frames instead of destroying
     * and re-allocating PreparedVulkendGfxPass buffers on every RUN_FRAGMENT. */
    out->tiler_va = 0u;
    out->has_draws = false;
    out->consume_tiler = true;
    out->passes.clear();
    out->vs_faus.clear();
    out->vs_vary_faus.clear();
    out->fs_faus.clear();
    out->vbinds.clear();
    out->multi_vbinds.clear();

    uint64_t base_va = fbd_va & ~0x3FULL;
    if (base_va == 0) return false;

    uint32_t fbp[16] = {};
    if (!vulkend_mem_read(mem, as_nr, base_va, fbp, sizeof(fbp), VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint64_t tiler_va = ((static_cast<uint64_t>(fbp[15]) << 32) | fbp[14]) & 0x0000FFFFFFFFFFFFULL;
    out->tiler_va = tiler_va;
    const uint32_t fbd_layer_idx = (fbp[0] >> 24) & 0xFFu;
    const uint64_t fbd_frame_arg_raw = (static_cast<uint64_t>(fbp[3]) << 32) | fbp[2];
    const uint64_t fbd_frame_arg = (fbd_frame_arg_raw != 0ULL) ? fbd_frame_arg_raw : static_cast<uint64_t>(fbd_layer_idx);
    uint32_t tiler_layer_count = 1u;
    bool first_provoking_vertex = true;
    if (tiler_va != 0u) {
        uint32_t tw2 = 0u;
        if (vulkend_mem_read(mem, as_nr, tiler_va + 8ULL, &tw2, 4u, VULKEND_ACCESS_READ).ok) {
            first_provoking_vertex = ((tw2 >> 18) & 1u) != 0;
        }
        uint32_t tw4 = 0u;
        if (vulkend_mem_read(mem, as_nr, tiler_va + 16ULL, &tw4, 4u, VULKEND_ACCESS_READ).ok) {
            tiler_layer_count = (tw4 & 0xFFu) + 1u;
        }
    }
    out->consume_tiler = (fbd_layer_idx + 1u >= tiler_layer_count);

    static thread_local std::vector<QueuedGfxDraw> draws;
    draws.clear();
    {
        std::lock_guard<std::mutex> lk(g_gfx_queue_mu);
        auto it = g_gfx_queues.find(tiler_va);
        if (it != g_gfx_queues.end()) {
            draws = it->second;
        }
    }
    /* Vulkan permits vkCmdDraw(0, ...) / vkCmdDraw(..., 0, ...) as no-op draws; drop them cleanly. */
    draws.erase(std::remove_if(draws.begin(), draws.end(),
                               [](const QueuedGfxDraw &qd) {
                                   return !qd.is_fullscreen &&
                                          (qd.vertex_count == 0u || qd.instance_count == 0u);
                               }),
                draws.end());
    const uint64_t frame_dcds_va = ((static_cast<uint64_t>(fbp[7]) << 32) | fbp[6]) & 0x0000FFFFFFFFFFFFULL;
    const uint32_t pre0_mode = fbp[0] & 7u;
    const uint32_t pre1_mode = (fbp[0] >> 3) & 7u;
    const uint32_t post_mode = (fbp[0] >> 6) & 7u;
    const bool has_frame_dcds =
        (frame_dcds_va != 0u && (pre0_mode != 0u || pre1_mode != 0u || post_mode != 0u));
    if (draws.empty() && !has_frame_dcds) {
        out->has_draws = false;
        return false;
    }
    out->has_draws = !draws.empty();

    auto reject = [&](const char *why, uint64_t v0 = 0, uint64_t v1 = 0) -> bool {
        if (debug_log >= 1) {
            std::fprintf(stderr, "[nterp_csf_gfx] PREPARE_REJECT why=%s v0=0x%llx v1=0x%llx\n",
                         why, static_cast<unsigned long long>(v0), static_cast<unsigned long long>(v1));
        }
        return false;
    };

    const bool strict_emu = vulkend_strict_emu_enabled();
    if (strict_emu) {
        vulkend_desc_audit_finding_t finding{};
        if (vulkend_audit_fbd_words(fbp, 16u, &finding)) {
            vulkend_desc_audit_log(&finding, "gfx_prepare");
            return reject("strict_desc_audit_fbd", finding.word_index, finding.value);
        }
    }

    uint32_t width = (fbp[8] & 0xFFFFu) + 1u;
    uint32_t height = ((fbp[8] >> 16) & 0xFFFFu) + 1u;
    uint32_t min_x = fbp[9] & 0xFFFFu;
    uint32_t min_y = (fbp[9] >> 16) & 0xFFFFu;
    uint32_t max_x = fbp[10] & 0xFFFFu;
    uint32_t max_y = (fbp[10] >> 16) & 0xFFFFu;
    if (max_x >= width) max_x = width - 1u;
    if (max_y >= height) max_y = height - 1u;
    if (width == 0 || height == 0 || width > 4096u || height > 4096u ||
        min_x > max_x || min_y > max_y) {
        return reject("dims", (width << 16) | height, (min_x << 16) | max_x);
    }

    /* Decode optional pre0/pre1/post frame DCDs (e.g. DDK preload/clear/resolve fullscreen shaders)
     * into fullscreen QueuedGfxDraws so they execute inside the same vulkend graphics sequence. */
    if (has_frame_dcds) {
        auto decode_frame_dcd = [&](uint64_t dcd_va, QueuedGfxDraw *out_fd) -> bool {
            uint32_t d[32] = {};
            if (!vulkend_mem_read(mem, as_nr, dcd_va, d, sizeof(d), VULKEND_ACCESS_READ).ok) return false;
            uint64_t spd_va = ((static_cast<uint64_t>(d[27]) << 32) | d[26]) & 0x0000FFFFFFFFFFFFULL;
            if (spd_va == 0) return false;
            QueuedGfxDraw fd{};
            fd.is_fullscreen = true;
            fd.frag_shader_va = read_spd_shader_va(mem, as_nr, spd_va);
            if (fd.frag_shader_va == 0) return false;
            scan_gfx_shader(mem, as_nr, fd.frag_shader_va, fd.frag_code, &fd.frag_code_hash);
            if (fd.frag_code.empty()) return false;
            uint64_t raw_fsrt = ((static_cast<uint64_t>(d[25]) << 32) | d[24]) & 0x0000FFFFFFFFFFFFULL;
            fd.frag_srt_va = raw_fsrt & ~0x3FULL;
            fd.frag_srt_count = static_cast<uint32_t>(raw_fsrt & 0x3Fu);
            uint64_t raw_fau = (static_cast<uint64_t>(d[31]) << 32) | d[30];
            read_fau_words(mem, as_nr, raw_fau, fd.frag_fau, &fd.frag_fau_cnt);
            uint64_t tsd_va = ((static_cast<uint64_t>(d[29]) << 32) | d[28]) & 0x0000FFFFFFFFFFFFULL;
            read_tsd_ptrs(mem, as_nr, tsd_va, &fd.frag_tls, &fd.frag_tls_stride, &fd.frag_wls);
            fd.dcd_flags0 = d[0];
            fd.dcd_flags1 = d[1];
            fd.scissor_min_x = min_x;
            fd.scissor_min_y = min_y;
            fd.scissor_max_x = max_x;
            fd.scissor_max_y = max_y;
            uint64_t raw_blend = (static_cast<uint64_t>(d[13]) << 32) | d[12];
            uint64_t ds_va = (static_cast<uint64_t>(d[11]) << 32) | d[10];
            parse_blend_and_ds_raw(mem, as_nr, raw_blend, ds_va, fd);
            *out_fd = std::move(fd);
            return true;
        };
        std::vector<QueuedGfxDraw> pre_draws;
        QueuedGfxDraw fd{};
        if (pre0_mode != 0u && decode_frame_dcd(frame_dcds_va + 0ULL, &fd)) {
            pre_draws.push_back(std::move(fd));
        }
        if (pre1_mode != 0u && decode_frame_dcd(frame_dcds_va + 128ULL, &fd)) {
            pre_draws.push_back(std::move(fd));
        }
        if (!pre_draws.empty()) {
            draws.insert(draws.begin(),
                         std::make_move_iterator(pre_draws.begin()),
                         std::make_move_iterator(pre_draws.end()));
        }
        if (post_mode != 0u && decode_frame_dcd(frame_dcds_va + 256ULL, &fd)) {
            draws.push_back(std::move(fd));
        }
    }
    if (draws.empty()) {
        out->has_draws = false;
        return false;
    }
    out->has_draws = true;
    VkRect2D base_render_area = {
        {static_cast<int32_t>(min_x), static_cast<int32_t>(min_y)},
        {max_x - min_x + 1u, max_y - min_y + 1u},
    };

    uint32_t sample_count = 1u << (fbp[11] & 7u);
    uint32_t rt_count = std::min<uint32_t>(((fbp[11] >> 19) & 0xFu) + 1u, 8u);
    bool has_zs_ext = ((fbp[12] >> 21) & 1u) != 0;
    uint8_t s_clear = static_cast<uint8_t>(fbp[12] & 0xFFu);
    float z_clear = u32_to_f32(fbp[13]);
    bool z_write_en = ((fbp[12] >> 18) & 1u) != 0;
    bool z_preload_en = ((fbp[12] >> 19) & 1u) != 0;
    bool s_write_en = ((fbp[12] >> 8) & 1u) != 0;
    bool s_preload_en = ((fbp[12] >> 9) & 1u) != 0;
    uint64_t rt_base_va = base_va + 128ULL + (has_zs_ext ? 64ULL : 0ULL);

    const bool is_msaa = (sample_count > 1u);
    if (is_msaa) {
        if (sample_count > 16u || (sample_count & (sample_count - 1u)) != 0u) {
            return reject("msaa", sample_count, draws.size());
        }
        if (has_zs_ext && (z_preload_en || s_preload_en)) {
            return reject("msaa_zs_preload", sample_count);
        }
    }

    vulkend_depth_stencil_t base_ds{};
    if (has_zs_ext) {
        uint32_t zse[16] = {};
        if (!vulkend_mem_read(mem, as_nr, base_va + 128ULL, zse, sizeof(zse), VULKEND_ACCESS_READ).ok) {
            return false;
        }
        uint32_t zs_fmt = zse[0] & 0xFu;
        uint32_t zs_blk_fmt = (zse[0] >> 4) & 0xFu;
        uint32_t s_fmt = (zse[0] >> 16) & 0xFu;
        uint32_t s_blk_fmt = (zse[0] >> 20) & 0xFu;
        uint16_t mali_zs = map_zs_fmt_to_mali_format(zs_fmt);
        vulkend_block_format_t vbf = VULKEND_BLOCK_LINEAR;
        bool zs_transient = (!z_write_en && !z_preload_en && !s_write_en && !s_preload_en);
        bool stencil_only_target = (!z_write_en && !z_preload_en && (s_write_en || s_preload_en) &&
                                    (mali_zs == 0u || zs_blk_fmt == 0u));
        if (zs_transient) {
            if (mali_zs == 0u) mali_zs = 76u; /* D32F transient tile depth */
            vbf = VULKEND_BLOCK_LINEAR;
        } else if (stencil_only_target) {
            mali_zs = 93u; /* S8_UINT separate stencil target (vulkend_format_tile.cpp) */
            if (s_blk_fmt == 0u) {
                vbf = VULKEND_BLOCK_LINEAR;
            } else if (!map_blk_fmt_to_vulkend(s_blk_fmt, &vbf)) {
                return reject("zs_fmt", s_fmt, s_blk_fmt);
            }
        } else if (mali_zs == 0u || !map_blk_fmt_to_vulkend(zs_blk_fmt, &vbf)) {
            return reject("zs_fmt", zs_fmt, zs_blk_fmt);
        }
        base_ds.enabled = true;
        base_ds.mali_format = mali_zs;
        base_ds.block_format = vbf;
        base_ds.guest_va = zs_transient ? 0ULL
                         : (stencil_only_target
                                ? ((static_cast<uint64_t>(zse[13]) << 32) | zse[12])
                                : ((static_cast<uint64_t>(zse[9]) << 32) | zse[8]));
        base_ds.row_stride = stencil_only_target ? zse[14] : zse[10];
        if (!zs_transient && (vbf == VULKEND_BLOCK_AFBC || vbf == VULKEND_BLOCK_AFBC_TILED)) {
            base_ds.afbc_desc.width = width;
            base_ds.afbc_desc.height = height;
            base_ds.afbc_desc.bpp = zs_format_bpp(zs_fmt);
            base_ds.afbc_desc.sb_size = VULKEND_AFBC_SB_16X16;
            base_ds.afbc_desc.ytr = false;
            base_ds.afbc_desc.split_block = false;
            base_ds.afbc_desc.tiled_headers = (vbf == VULKEND_BLOCK_AFBC_TILED);
            base_ds.row_stride = zse[11]; /* AFBC body offset */
        }
        base_ds.depth_load_op = z_preload_en ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
        base_ds.depth_store_op = z_write_en ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        base_ds.stencil_load_op = s_preload_en ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
        base_ds.stencil_store_op = s_write_en ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        base_ds.clear_depth = z_clear;
        base_ds.clear_stencil = s_clear;
        if (is_msaa && (z_write_en || s_write_en)) {
            uint32_t zs_msaa = (zse[0] >> 8) & 3u;
            base_ds.depth_resolve_mode =
                (zs_msaa == 1u) ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            base_ds.stencil_resolve_mode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
        }
    }

    vulkend_color_rt_t base_rts[VULKEND_MAX_COLOR_RTS] = {};
    uint32_t out_rt_count = 0u;
    uint32_t base_rt_w0[VULKEND_MAX_COLOR_RTS] = {};
    uint32_t base_rt_wb_fmt[VULKEND_MAX_COLOR_RTS] = {};
    for (uint32_t rt = 0; rt < rt_count; ++rt) {
        uint32_t rtd[16] = {};
        if (!vulkend_mem_read(mem, as_nr, rt_base_va + rt * 64ULL, rtd, sizeof(rtd), VULKEND_ACCESS_READ).ok) {
            return false;
        }
        if (strict_emu) {
            vulkend_desc_audit_finding_t finding{};
            if (vulkend_audit_rt_words(rtd, 16u, &finding)) {
                vulkend_desc_audit_log(&finding, "gfx_prepare");
                return reject("strict_desc_audit_rt", rt, finding.value);
            }
        }
        uint32_t int_fmt = (rtd[0] >> 26) & 0x3Fu;
        bool write_en = (rtd[1] & 1u) != 0;
        uint32_t wb_fmt = (rtd[1] >> 3) & 0x1Fu;
        uint32_t blk_fmt = (rtd[1] >> 8) & 0xFu;
        bool srgb = ((rtd[1] >> 14) & 1u) != 0;
        for (const auto &d : draws) {
            if (rt < 8u && d.blends[rt].srgb) {
                if (!srgb) {
                    static uint32_t s_vk_blend_srgb_logs = 0u;
                    if (s_vk_blend_srgb_logs < 8u) {
                        ++s_vk_blend_srgb_logs;
                        std::fprintf(stderr, "[nterp_csf_gfx] BLEND_SRGB_PROMOTE_VULKEND rt=%u rtd_srgb=0 blend_srgb=1\n", rt);
                    }
                    srgb = true;
                }
                break;
            }
        }
        uint32_t swizzle = (rtd[1] >> 16) & 0xFFFu;
        bool clean_write = ((rtd[1] >> 31) & 1u) != 0;
        uint32_t wb_msaa = (rtd[1] >> 12) & 3u;
        const uint64_t rtd_va = (static_cast<uint64_t>(rtd[9]) << 32) | rtd[8];
        const bool rt_no_write = (blk_fmt == 0u) || (!write_en && rtd_va == 0ULL);
        bool is_raw = !rt_no_write && (int_fmt == 0u || int_fmt >= 32u || wb_fmt <= 7u);
        const bool supported_raw_rt = is_raw && (wb_fmt == 0u || wb_fmt == 1u || wb_fmt == 3u || wb_fmt == 5u || wb_fmt == 7u);
        if (is_raw && !supported_raw_rt) return reject("rt_raw", int_fmt, wb_fmt);
        const bool msaa_layered = (is_msaa && !rt_no_write && wb_msaa == 3u);
        if (is_msaa && !rt_no_write && msaa_layered && rtd[11] == 0u) {
            return reject("msaa_rt", clean_write ? 1u : 0u, wb_msaa);
        }

        uint16_t mali_fmt = rt_no_write ? 187u : map_wb_fmt_to_mali_format(int_fmt, wb_fmt);
        vulkend_block_format_t vbf = VULKEND_BLOCK_LINEAR;
        if (mali_fmt == 0u || (!rt_no_write && !map_blk_fmt_to_vulkend(blk_fmt, &vbf))) {
            return reject("rt_fmt", wb_fmt, blk_fmt);
        }
        /* v192: vulkend + valhall2spirv support general 12-bit Mali writeback swizzles
         * (4x3-bit lanes: 0=R, 1=G, 2=B, 3=A, 4=0.0, 5=1.0), including e.g. 0xb08 (R,G,0,1)
         * on RGBA16F (mali_fmt=223). Only reject reserved selector encodings (6 or 7). */
        bool swizzle_valid = (swizzle == 0u);
        if (!swizzle_valid) {
            swizzle_valid = true;
            for (uint32_t lane = 0u; lane < 4u; ++lane) {
                if (((swizzle >> (lane * 3u)) & 7u) > 5u) {
                    swizzle_valid = false;
                    break;
                }
            }
        }
        if (!swizzle_valid) {
            return reject("rt_swizzle", mali_fmt, swizzle);
        }

        uint32_t bpp = color_format_bpp(wb_fmt, int_fmt);
        uint32_t raw_rstride = rtd[10] & 0x07FFFFFFu;
        if (is_msaa && !rt_no_write && write_en && wb_msaa == 1u) {
            bool folded = false;
            for (uint32_t prev = 0u; prev < out_rt_count; ++prev) {
                if (base_rts[prev].msaa_layered && !base_rts[prev].has_resolve_alias &&
                    base_rt_w0[prev] == rtd[0] && base_rt_wb_fmt[prev] == wb_fmt) {
                    base_rts[prev].has_resolve_alias = true;
                    base_rts[prev].resolve_guest_va = rtd_va;
                    base_rts[prev].resolve_block_format = vbf;
                    base_rts[prev].resolve_row_stride = raw_rstride ? raw_rstride : (width * bpp);
                    if (vbf == VULKEND_BLOCK_AFBC || vbf == VULKEND_BLOCK_AFBC_TILED) {
                        base_rts[prev].resolve_afbc_desc.width = width;
                        base_rts[prev].resolve_afbc_desc.height = height;
                        base_rts[prev].resolve_afbc_desc.bpp = bpp;
                        base_rts[prev].resolve_afbc_desc.sb_size =
                            ((rtd[2] >> 2) & 1u) ? VULKEND_AFBC_SB_32X8 : VULKEND_AFBC_SB_16X16;
                        base_rts[prev].resolve_afbc_desc.ytr = (rtd[2] & 1u) != 0;
                        base_rts[prev].resolve_afbc_desc.split_block = ((rtd[2] >> 1) & 1u) != 0;
                        base_rts[prev].resolve_afbc_desc.tiled_headers = (vbf == VULKEND_BLOCK_AFBC_TILED);
                        base_rts[prev].resolve_row_stride = rtd[11];
                    }
                    if (debug_log >= 2) {
                        std::fprintf(stderr,
                                     "[nterp_csf_gfx] RTD_MSAA_RESOLVE_ALIAS rt=%u -> base_rt=%u va=0x%llx w0=%08x\n",
                                     rt, prev, static_cast<unsigned long long>(rtd_va), rtd[0]);
                    }
                    folded = true;
                    break;
                }
            }
            if (folded) continue;
        }

        vulkend_color_rt_t &crt = base_rts[out_rt_count];
        base_rt_w0[out_rt_count] = rtd[0];
        base_rt_wb_fmt[out_rt_count] = wb_fmt;
        ++out_rt_count;
        crt.mali_format = mali_fmt;
        crt.swizzle = static_cast<uint16_t>(swizzle);
        crt.srgb = srgb;
        crt.block_format = vbf;
        crt.guest_va = rt_no_write ? 0ULL : ((static_cast<uint64_t>(rtd[9]) << 32) | rtd[8]);
        if (rt_no_write) {
            crt.store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            crt.write_disable = true;
        }
        crt.row_stride = raw_rstride ? raw_rstride : (width * bpp);
        crt.msaa_layered = msaa_layered;
        crt.surface_stride = rtd[11];
        if (vbf == VULKEND_BLOCK_AFBC || vbf == VULKEND_BLOCK_AFBC_TILED) {
            crt.afbc_desc.width = width;
            crt.afbc_desc.height = height;
            crt.afbc_desc.bpp = bpp;
            crt.afbc_desc.sb_size = ((rtd[2] >> 2) & 1u) ? VULKEND_AFBC_SB_32X8 : VULKEND_AFBC_SB_16X16;
            crt.afbc_desc.ytr = (rtd[2] & 1u) != 0;
            crt.afbc_desc.split_block = ((rtd[2] >> 1) & 1u) != 0;
            crt.afbc_desc.tiled_headers = (vbf == VULKEND_BLOCK_AFBC_TILED);
            crt.row_stride = rtd[11]; /* AFBC body offset */

        }
        crt.load_op = rt_no_write ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                    : (clean_write ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD);
        crt.store_op = (write_en && !rt_no_write) ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        uint32_t clr[4] = {rtd[12], rtd[13], rtd[14], rtd[15]};
        if (is_raw && (wb_fmt == 0u || wb_fmt == 1u || wb_fmt == 3u || wb_fmt == 5u || wb_fmt == 7u)) {
            std::memcpy(crt.clear_color, clr, sizeof(crt.clear_color));
        } else {
            NterpVec4 crgba = decode_rtd_clear_rgba(int_fmt, clr, srgb);
            crt.clear_color[0] = crgba.x;
            crt.clear_color[1] = crgba.y;
            crt.clear_color[2] = crgba.z;
            crt.clear_color[3] = crgba.w;
        }
        if (debug_log >= 2) {
            std::fprintf(stderr,
                         "[nterp_csf_gfx] RTD[%u] va=0x%llx w_en=%d int_fmt=%u wb_fmt=%u blk=%u msaa=%u srgb=%d clean=%d raw=%d swz=0x%03x w0=%08x w1=%08x w2=%08x w3=%08x w10=%08x w11=%08x clr=(%08x %08x %08x %08x) -> (%.4f,%.4f,%.4f,%.4f)\n",
                         rt, static_cast<unsigned long long>(crt.guest_va), write_en ? 1 : 0,
                         int_fmt, wb_fmt, blk_fmt, wb_msaa, srgb ? 1 : 0, clean_write ? 1 : 0, is_raw ? 1 : 0,
                         swizzle, rtd[0], rtd[1], rtd[2], rtd[3], rtd[10], rtd[11], clr[0], clr[1], clr[2], clr[3],
                         crt.clear_color[0], crt.clear_color[1], crt.clear_color[2], crt.clear_color[3]);
        }
    }
    rt_count = out_rt_count;

    if (strict_emu) {
        for (size_t di = 0; di < draws.size(); ++di) {
            const QueuedGfxDraw &draw = draws[di];
            vulkend_desc_audit_finding_t finding{};
            if (vulkend_audit_dcd_flags0(draw.dcd_flags0, &finding)) {
                vulkend_desc_audit_log(&finding, "gfx_prepare");
                return reject("strict_desc_audit_dcd", di, finding.value);
            }
            for (uint32_t bi = 0; bi < draw.blend_count && bi < 8u; ++bi) {
                if (vulkend_audit_bd_words(draw.blends[bi].raw, 4u, &finding)) {
                    vulkend_desc_audit_log(&finding, "gfx_prepare");
                    return reject("strict_desc_audit_bd", bi, finding.value);
                }
            }
            if (draw.ds.has_raw && vulkend_audit_zsd_words(draw.ds.raw, 8u, &finding)) {
                vulkend_desc_audit_log(&finding, "gfx_prepare");
                return reject("strict_desc_audit_zsd", di, finding.value);
            }
        }
    }

    auto enc_v11_ld_attr_imm_v4 = [](uint8_t sr_reg, uint32_t attr_idx, uint8_t flow) -> uint64_t {
        return (static_cast<uint64_t>(flow & 0xFu) << 59) |
               (6ULL << 52) | (6ULL << 48) | (2ULL << 46) |
               (static_cast<uint64_t>(sr_reg & 0x3Fu) << 40) |
               (4ULL << 33) | (3ULL << 28) | (2ULL << 24) |
               (static_cast<uint64_t>(attr_idx & 0xFu) << 20) |
               (0xC0ULL << 8) | 0xC0ULL;
    };
    auto enc_v11_st_cvt_v4 = [](uint8_t sr_reg, uint32_t byte_off, uint8_t flow) -> uint64_t {
        return (static_cast<uint64_t>(flow & 0xFu) << 59) |
               0x0071400000000000ULL |
               (static_cast<uint64_t>(sr_reg & 0x3Fu) << 40) |
               (4ULL << 33) |
               (3ULL << 28) |
               (static_cast<uint64_t>(byte_off & 0xFFu) << 8);
    };
    auto append_u64 = [](std::vector<uint8_t> &buf, uint64_t w) {
        uint8_t b[8];
        std::memcpy(b, &w, 8u);
        buf.insert(buf.end(), b, b + 8u);
    };

    struct FsTexBailoutStats {
        std::atomic<uint64_t> total{0};
        std::atomic<uint64_t> sets_bda_tex{0};
        std::atomic<uint64_t> gpr_handle{0};
        std::atomic<uint64_t> dual_or_gather{0};
        std::atomic<uint64_t> slot_conflict{0};
        std::atomic<uint64_t> multi_tex_dim{0};
        std::atomic<uint64_t> stage_srt0{0};
        std::atomic<uint64_t> stage_rtd{0};
        std::atomic<uint64_t> stage_tex_rd{0};
        std::atomic<uint64_t> stage_geom{0};
        std::atomic<uint64_t> stage_fmt{0};
        std::atomic<uint64_t> stage_plane_rd{0};
        std::atomic<uint64_t> stage_plane0{0};
        std::atomic<uint64_t> stage_3d_afbc{0};
        std::atomic<uint64_t> stage_clump{0};
        std::atomic<uint64_t> native_msaa_hits{0};
        std::atomic<uint64_t> native_stencil_hits{0};
        std::atomic<uint64_t> fmt_hist[256];
        std::atomic<uint64_t> dim_hist[8];
        FsTexBailoutStats() {
            for (auto &x : fmt_hist) x.store(0, std::memory_order_relaxed);
            for (auto &x : dim_hist) x.store(0, std::memory_order_relaxed);
        }
        ~FsTexBailoutStats() {
            const char *prof = std::getenv("VULKEND_PROFILE");
            if (!prof || prof[0] == '0') return;
            const uint64_t tot = total.load(std::memory_order_relaxed);
            const uint64_t nm = native_msaa_hits.load(std::memory_order_relaxed);
            const uint64_t ns = native_stencil_hits.load(std::memory_order_relaxed);
            if (tot == 0u && nm == 0u && ns == 0u) return;
            std::fprintf(stderr,
                "[nterp:fs_tex_bailout] total=%llu native_msaa=%llu native_stencil=%llu sets_bda_tex=%llu gpr_handle=%llu "
                "dual_or_gather=%llu slot_conflict=%llu multi_tex_dim=%llu "
                "stage_srt0=%llu stage_rtd=%llu stage_tex_rd=%llu stage_geom=%llu "
                "stage_fmt=%llu stage_plane_rd=%llu stage_plane0=%llu "
                "stage_3d_afbc=%llu stage_clump=%llu",
                (unsigned long long)tot, (unsigned long long)nm, (unsigned long long)ns,
                (unsigned long long)sets_bda_tex.load(std::memory_order_relaxed),
                (unsigned long long)gpr_handle.load(std::memory_order_relaxed),
                (unsigned long long)dual_or_gather.load(std::memory_order_relaxed),
                (unsigned long long)slot_conflict.load(std::memory_order_relaxed),
                (unsigned long long)multi_tex_dim.load(std::memory_order_relaxed),
                (unsigned long long)stage_srt0.load(std::memory_order_relaxed),
                (unsigned long long)stage_rtd.load(std::memory_order_relaxed),
                (unsigned long long)stage_tex_rd.load(std::memory_order_relaxed),
                (unsigned long long)stage_geom.load(std::memory_order_relaxed),
                (unsigned long long)stage_fmt.load(std::memory_order_relaxed),
                (unsigned long long)stage_plane_rd.load(std::memory_order_relaxed),
                (unsigned long long)stage_plane0.load(std::memory_order_relaxed),
                (unsigned long long)stage_3d_afbc.load(std::memory_order_relaxed),
                (unsigned long long)stage_clump.load(std::memory_order_relaxed));
            for (uint32_t c = 0u; c < 256u; ++c) {
                uint64_t n = fmt_hist[c].load(std::memory_order_relaxed);
                if (n > 0u) std::fprintf(stderr, " fmt[0x%02x]=%llu", c, (unsigned long long)n);
            }
            for (uint32_t d = 0u; d < 8u; ++d) {
                uint64_t n = dim_hist[d].load(std::memory_order_relaxed);
                if (n > 0u) std::fprintf(stderr, " mdim[%u]=%llu", d, (unsigned long long)n);
            }
            std::fprintf(stderr, "\n");
        }
    };
    static FsTexBailoutStats s_fs_tex_bailout;
    const char *last_tex_stage_fail = "";
    uint32_t last_tex_stage_fmt = 0u;

    auto stage_srt_2d_texture = [&](uint64_t srt_va, uint32_t tbl, uint32_t idx,
                                    uint32_t smp_tbl, uint32_t smp_idx,
                                    uint32_t insn_dim, bool insn_array,
                                    bool is_tex_fetch,
                                    vulkend_texture_desc_t *td,
                                    vulkend_sampler_desc_t *sd) -> bool {
        auto trej = [&](const char *w, uint64_t a=0, uint64_t b=0) -> bool {
            last_tex_stage_fail = w;
            if (std::strcmp(w, "fmt") == 0) last_tex_stage_fmt = static_cast<uint32_t>(a & 0xFFu);
            if (debug_log >= 1) std::fprintf(stderr, "[tex_stage] fail=%s a=0x%llx b=0x%llx\n", w, (unsigned long long)a, (unsigned long long)b);
            return false;
        };
        if (srt_va == 0u) return trej("srt0");
        uint64_t rtd = 0;
        uint32_t rtd_idx = (tbl == 62u) ? idx : tbl;
        uint64_t rtd_va = (srt_va & ~0x3FULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
        if (!vulkend_mem_read(mem, as_nr, rtd_va, &rtd, 8u, VULKEND_ACCESS_READ).ok || rtd == 0) return trej("rtd", rtd_va, rtd);
        uint64_t table_va = rtd & 0x0000FFFFFFFFFFFFULL;
        uint64_t tex_va = (tbl == 62u) ? table_va : (table_va + static_cast<uint64_t>(idx) * 32ULL);
        uint32_t tex[8] = {};
        if (!vulkend_mem_read(mem, as_nr, tex_va, tex, 32u, VULKEND_ACCESS_READ).ok) return trej("tex_rd", tex_va);
        struct CachedTexStageEntry {
            const void *mem_ptr = nullptr;
            uint32_t as_nr = 0;
            uint64_t srt_va = 0;
            uint32_t tbl = 0, idx = 0, smp_tbl = 0, smp_idx = 0, insn_dim = 0;
            bool insn_array = false, is_tex_fetch = false, has_smp = false;
            uint64_t rtd = 0, smp_rtd = 0;
            uint32_t tex[8] = {};
            uint32_t plane[8] = {};
            uint32_t smp[8] = {};
            vulkend_texture_desc_t td{};
            vulkend_sampler_desc_t sd{};
            bool valid = false;
        };
        static thread_local CachedTexStageEntry s_tex_stage_cache[64];
        const size_t cache_slot = static_cast<size_t>(
            ((srt_va >> 4) ^ (static_cast<uint64_t>(tbl) << 3) ^ idx ^ (smp_idx << 5) ^ as_nr) & 63u);
        CachedTexStageEntry &ce = s_tex_stage_cache[cache_slot];
        if (ce.valid && ce.mem_ptr == mem && ce.as_nr == as_nr && ce.srt_va == srt_va &&
            ce.tbl == tbl && ce.idx == idx && ce.smp_tbl == smp_tbl && ce.smp_idx == smp_idx &&
            ce.insn_dim == insn_dim && ce.insn_array == insn_array &&
            ce.is_tex_fetch == is_tex_fetch && ce.rtd == rtd &&
            std::memcmp(ce.tex, tex, sizeof(tex)) == 0) {
            const uint64_t cached_surf_va = (static_cast<uint64_t>(tex[5]) << 32) | static_cast<uint64_t>(tex[4]);
            uint32_t cur_plane[8] = {};
            if (cached_surf_va != 0u &&
                vulkend_mem_read(mem, as_nr, cached_surf_va, cur_plane, 32u, VULKEND_ACCESS_READ).ok &&
                std::memcmp(ce.plane, cur_plane, sizeof(cur_plane)) == 0) {
                bool smp_match = true;
                if (!is_tex_fetch) {
                    const uint32_t sr_idx = (smp_tbl == 62u) ? smp_idx : smp_tbl;
                    const uint64_t sr_va = (srt_va & ~0x3FULL) + static_cast<uint64_t>(sr_idx) * 16ULL;
                    uint64_t cur_srtd = 0;
                    const bool cur_has = vulkend_mem_read(mem, as_nr, sr_va, &cur_srtd, 8u, VULKEND_ACCESS_READ).ok && cur_srtd != 0;
                    if (cur_has != ce.has_smp || cur_srtd != ce.smp_rtd) {
                        smp_match = false;
                    } else if (cur_has) {
                        const uint64_t st_va = cur_srtd & 0x0000FFFFFFFFFFFFULL;
                        const uint64_t sv = (smp_tbl == 62u) ? st_va : (st_va + static_cast<uint64_t>(smp_idx) * 32ULL);
                        uint32_t cur_smp[8] = {};
                        if (!vulkend_mem_read(mem, as_nr, sv, cur_smp, 32u, VULKEND_ACCESS_READ).ok ||
                            std::memcmp(ce.smp, cur_smp, sizeof(cur_smp)) != 0) {
                            smp_match = false;
                        }
                    }
                }
                if (smp_match) {
                    *td = ce.td;
                    *sd = ce.sd;
                    return true;
                }
            }
        }
        uint32_t tex_dim = (tex[0] >> 4) & 7u; /* 0=Cube, 1=1D, 2=2D, 3=3D */
        uint32_t tw = (tex[1] & 0xFFFFu) + 1u;
        uint32_t th = ((tex[1] >> 16) & 0xFFFFu) + 1u;
        uint32_t levels = ((tex[2] >> 16) & 0x1Fu) + 1u;
        const uint32_t log2_sc = (tex[3] >> 13) & 7u;
        uint32_t sc = 1u << log2_sc;
        uint32_t arr = (tex[6] & 0xFFFFu) + 1u;
        if (tex_dim == 0u) arr *= 6u; /* Cube stores cube count with 6 planes per cube. */
        uint32_t tdepth = (tex_dim == 3u) ? (((tex[7] >> 0) & 0xFFFFu) + 1u) : 1u;
        const bool is_msaa_2d_fetch =
            (sc > 1u && sc <= 16u && tex_dim == 2u && levels == 1u && is_tex_fetch &&
             insn_dim == 1u && arr * sc <= 256u);
        if (tex_dim > 3u || levels == 0u || levels > 16u || (sc != 1u && !is_msaa_2d_fetch) ||
            arr > 256u || tdepth > 256u || tw > 4096u || th > 4096u) {
            return trej("geom", (tex_dim<<16)|(levels<<8)|sc, (tw<<16)|th);
        }
        uint32_t fmt22 = (tex[0] >> 10) & 0x3FFFFFu;
        uint16_t mali_code = static_cast<uint16_t>((fmt22 >> 12) & 0xFFu);
        bool tex_srgb = ((fmt22 >> 20) & 1u) != 0;
        vulkend_format_info_t fi{};
        if (vulkend_lookup_mali_format(mali_code, tex_srgb, &fi) != VULKEND_FAULT_NONE) {
            return trej("fmt", mali_code, tex_srgb);
        }
        const bool supported_depth =
            fi.is_depth && !fi.is_stencil &&
            (fi.vk_format == VK_FORMAT_D16_UNORM || fi.vk_format == VK_FORMAT_D32_SFLOAT);
        /* v224 P6.2/P8.1-C: Allow native R8_UINT staging for 2D S8_UINT (fmt=0x5d) on both
         * TEX_FETCH and VAR_TEX_BUF_SINGLE/TEX_SINGLE (kills 1,088x BDA bailout on kinny 0xa1a20a45b2d6bafb). */
        const bool supported_stencil =
            fi.is_stencil && !fi.is_depth &&
            (fi.vk_format == VK_FORMAT_S8_UINT) && insn_dim == 1u && levels == 1u;
        if (fi.is_compressed || (fi.is_stencil && !supported_stencil) || (fi.is_depth && !supported_depth) ||
            fi.bytes_per_block == 0u) {
            return trej("fmt", mali_code, tex_srgb);
        }
        uint64_t surfaces_va = (static_cast<uint64_t>(tex[5]) << 32) | static_cast<uint64_t>(tex[4]);
        uint32_t plane[8] = {};
        if (surfaces_va == 0u || !vulkend_mem_read(mem, as_nr, surfaces_va, plane, 32u, VULKEND_ACCESS_READ).ok) return trej("plane_rd", surfaces_va);
        uint32_t plane_type = (plane[0] >> 4) & 0xFu;
        uint64_t plane_ptr = (static_cast<uint64_t>(plane[3] & 0xFFFFu) << 32) | static_cast<uint64_t>(plane[2]);
        if (plane_ptr == 0u) return trej("plane0");

        uint32_t slice_stride = plane[6];
        if (tdepth > 1u && plane_type == 6u) {
            return trej("3d_afbc", tdepth);
        }

        VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
        if (insn_dim == 0u) {
            view_type = insn_array ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
        } else if (insn_dim == 1u) {
            view_type = insn_array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        } else if (insn_dim == 2u) {
            view_type = VK_IMAGE_VIEW_TYPE_3D;
        } else if (insn_dim == 3u) {
            view_type = insn_array ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE;
        }

        if (is_msaa_2d_fetch && plane_type == 6u && slice_stride == 0u) {
            return trej("geom", (tex_dim<<16)|(levels<<8)|sc, (tw<<16)|th);
        }
        *td = vulkend_texture_desc_t{};
        td->slot = idx & 31u;
        td->view_type = is_msaa_2d_fetch ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : view_type;
        td->mali_format = mali_code;
        td->srgb = tex_srgb;
        td->width = tw;
        td->height = (insn_dim == 0u) ? 1u : th;
        td->depth = (insn_dim == 2u) ? tdepth : 1u;
        td->mip_levels = is_msaa_2d_fetch ? 1u : levels;
        td->array_layers = is_msaa_2d_fetch ? (arr * sc)
                                            : ((insn_dim == 3u || insn_array || arr > 1u) ? arr : 1u);
        td->guest_va = plane_ptr;
        td->surfaces_va = is_msaa_2d_fetch ? 0u : surfaces_va;
        td->log2_samples = is_msaa_2d_fetch ? static_cast<uint8_t>(log2_sc) : 0u;
        td->is_uint_tex = supported_stencil;
        td->row_stride = plane[4] & 0x07FFFFFFu;
        td->slice_stride = slice_stride;
        if (plane_type == 6u) {
            bool tiled_hdr = ((plane[0] >> 19) & 1u) != 0;
            td->block_format = tiled_hdr ? VULKEND_BLOCK_AFBC_TILED : VULKEND_BLOCK_AFBC;
            td->afbc_desc.width = tw;
            td->afbc_desc.height = th;
            td->afbc_desc.bpp = fi.bytes_per_block;
            td->afbc_desc.sb_size = (((plane[0] >> 8) & 7u) == 1u) ? VULKEND_AFBC_SB_32X8 : VULKEND_AFBC_SB_16X16;
            td->afbc_desc.ytr = ((plane[0] >> 16) & 1u) != 0;
            td->afbc_desc.tiled_headers = tiled_hdr;
        } else {
            uint32_t clump_ord = (plane[0] >> 8) & 0xFu;
            if (clump_ord == 0u || clump_ord == 2u) td->block_format = VULKEND_BLOCK_LINEAR;
            else if (clump_ord == 1u) td->block_format = VULKEND_BLOCK_TILED_U_INTERLEAVED;
            else if (clump_ord == 8u) td->block_format = VULKEND_BLOCK_INTERLEAVED_64K;
            else return trej("clump", clump_ord, plane_type);
        }
        auto map_swz = [](uint32_t s) -> VkComponentSwizzle {
            switch (s & 7u) {
                case 0u: return VK_COMPONENT_SWIZZLE_R;
                case 1u: return VK_COMPONENT_SWIZZLE_G;
                case 2u: return VK_COMPONENT_SWIZZLE_B;
                case 3u: return VK_COMPONENT_SWIZZLE_A;
                case 4u: return VK_COMPONENT_SWIZZLE_ZERO;
                case 5u: return VK_COMPONENT_SWIZZLE_ONE;
                default: return VK_COMPONENT_SWIZZLE_IDENTITY;
            }
        };
        auto swz4 = [](uint32_t r, uint32_t g, uint32_t b, uint32_t a) -> uint32_t {
            return r | (g << 3u) | (b << 6u) | (a << 9u);
        };
        auto mali_rgb_order_to_swz12 = [&](uint32_t order) -> uint32_t {
            /* Maps Mali Pixel Format RGB Component Order (specs/csf/v11.xml) to 12-bit swizzle. */
            switch (order & 0xFFu) {
                case 0u:   return swz4(0u, 1u, 2u, 3u); // RGBA
                case 2u:   return swz4(1u, 0u, 2u, 3u); // GRBA
                case 4u:   return swz4(2u, 1u, 0u, 3u); // BGRA
                case 8u:   return swz4(3u, 0u, 1u, 2u); // ARGB
                case 10u:  return swz4(3u, 1u, 0u, 2u); // AGRB
                case 12u:  return swz4(3u, 2u, 1u, 0u); // ABGR
                case 16u:  return swz4(0u, 1u, 2u, 5u); // RGB1
                case 18u:  return swz4(1u, 0u, 2u, 5u); // GRB1
                case 20u:  return swz4(2u, 1u, 0u, 5u); // BGR1
                case 24u:  return swz4(5u, 0u, 1u, 2u); // 1RGB
                case 26u:  return swz4(5u, 1u, 0u, 2u); // 1GRB
                case 28u:  return swz4(5u, 2u, 1u, 0u); // 1BGR
                case 226u: return swz4(0u, 0u, 0u, 0u); // RRRR
                case 227u: return swz4(0u, 0u, 0u, 5u); // RRR1
                case 228u: return swz4(0u, 0u, 0u, 3u); // RRRA
                case 229u: return swz4(4u, 4u, 4u, 3u); // 000A
                case 230u: return swz4(4u, 4u, 4u, 5u); // 0001
                case 231u: return swz4(4u, 4u, 4u, 4u); // 0000
                case 240u: return swz4(0u, 4u, 4u, 4u); // R000
                case 242u: return swz4(0u, 2u, 1u, 3u); // RBGA
                default:   return swz4(0u, 1u, 2u, 3u); // RGBA fallback
            }
        };
        const uint32_t base_fmt_swz = mali_rgb_order_to_swz12(fmt22 & 0xFFu);
        const uint32_t view_swz = tex[2] & 0xFFFu;
        uint32_t eff_swz = 0u;
        if (view_swz == 0u) {
            eff_swz = base_fmt_swz;
        } else {
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t vs = (view_swz >> (c * 3u)) & 7u;
                const uint32_t mapped = (vs <= 3u) ? ((base_fmt_swz >> (vs * 3u)) & 7u) : vs;
                eff_swz |= (mapped << (c * 3u));
            }
        }
        td->swizzle = {map_swz(eff_swz), map_swz(eff_swz >> 3),
                       map_swz(eff_swz >> 6), map_swz(eff_swz >> 9)};

        auto map_wrap = [](uint32_t w) -> VkSamplerAddressMode {
            switch (w) {
                case 8u: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
                case 12u: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
                case 11u:
                case 15u: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
                default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            }
        };
        *sd = vulkend_sampler_desc_t{};
        sd->slot = smp_idx & 31u;
        sd->min_filter = VK_FILTER_LINEAR;
        sd->mag_filter = VK_FILTER_LINEAR;
        sd->mip_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sd->address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sd->address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sd->address_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        uint32_t smp_rtd_idx = (smp_tbl == 62u) ? smp_idx : smp_tbl;
        uint64_t smp_rtd_va = (srt_va & ~0x3FULL) + static_cast<uint64_t>(smp_rtd_idx) * 16ULL;
        uint64_t smp_rtd = 0;
        bool has_smp_read = false;
        uint32_t smp[8] = {};
        if (!is_tex_fetch && vulkend_mem_read(mem, as_nr, smp_rtd_va, &smp_rtd, 8u, VULKEND_ACCESS_READ).ok && smp_rtd != 0) {
            uint64_t smp_tbl_va = smp_rtd & 0x0000FFFFFFFFFFFFULL;
            uint64_t smp_va = (smp_tbl == 62u) ? smp_tbl_va : (smp_tbl_va + static_cast<uint64_t>(smp_idx) * 32ULL);
            if (vulkend_mem_read(mem, as_nr, smp_va, smp, 32u, VULKEND_ACCESS_READ).ok) {
                has_smp_read = true;
                bool normalized = ((smp[0] >> 25) & 1u) != 0;
                sd->min_filter = (((smp[0] >> 27) & 1u) != 0) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
                sd->mag_filter = (((smp[0] >> 28) & 1u) != 0) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
                sd->address_u = map_wrap((smp[0] >> 16) & 0xFu);
                sd->address_v = map_wrap((smp[0] >> 12) & 0xFu);
                sd->address_w = map_wrap((smp[0] >> 8) & 0xFu);
                const bool smp_srgb_override = ((smp[0] >> 22) & 1u) != 0u;
                if (smp_srgb_override && td->srgb) {
                    static uint32_t s_gfx_srgb_ovr_logs = 0u;
                    if (s_gfx_srgb_ovr_logs < 8u) {
                        ++s_gfx_srgb_ovr_logs;
                        std::fprintf(stderr, "[nterp_csf_gfx] SAMPLER_SRGB_OVERRIDE tex_fmt=%u -> linear\n",
                                     static_cast<unsigned>(td->mali_format));
                    }
                    td->srgb = false;
                }
                sd->non_seamless_cube_map = ((smp[0] >> 23) & 1u) == 0u;
                sd->mip_mode = (((smp[0] >> 30) & 3u) == 3u) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
                sd->min_lod = static_cast<float>(smp[1] & 0x1FFFu) / 256.0f;
                sd->max_lod = static_cast<float>((smp[1] >> 16) & 0x1FFFu) / 256.0f;
                sd->lod_bias = static_cast<float>(static_cast<int16_t>(smp[2] & 0xFFFFu)) / 256.0f;
                const uint32_t red_mode = (smp[0] >> 4) & 3u;
                sd->reduction_mode = (red_mode == 2u) ? VK_SAMPLER_REDUCTION_MODE_MIN
                                   : (red_mode == 3u) ? VK_SAMPLER_REDUCTION_MODE_MAX
                                                      : VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
                const uint32_t cmp_func = (smp[1] >> 13) & 7u;
                /* PanVK writes 0 (Never) and ARM DDK writes 7 (Always) on non-shadow samplers.
                 * Mali evaluates (texel_depth <cmp> dref), whereas Vulkan OpImageSampleDref*
                 * evaluates (dref <cmp> texel_depth), so swap < (bit 0) and > (bit 2). */
                if (cmp_func != 0u && cmp_func != 7u) {
                    const uint32_t vk_cmp =
                        ((cmp_func & 1u) << 2u) | (cmp_func & 2u) | ((cmp_func & 4u) >> 2u);
                    sd->compare_enable = true;
                    sd->compare_op = static_cast<VkCompareOp>(vk_cmp);
                }
                const uint32_t max_aniso = ((smp[2] >> 16) & 0x1Fu) + 1u;
                if (max_aniso > 1u) {
                    sd->anisotropy_enable = true;
                    sd->max_anisotropy = static_cast<float>(max_aniso);
                }
                if (!normalized) {
                    const bool view_ok = (td->view_type == VK_IMAGE_VIEW_TYPE_1D ||
                                          td->view_type == VK_IMAGE_VIEW_TYPE_2D);
                    const bool wrap_ok =
                        (sd->address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ||
                         sd->address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) &&
                        (sd->address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ||
                         sd->address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER);
                    if (!view_ok || !wrap_ok || sd->min_filter != sd->mag_filter ||
                        sd->compare_enable || sd->anisotropy_enable) {
                        return trej("unnorm", smp[0], (static_cast<uint64_t>(smp_tbl) << 32) | smp_idx);
                    }
                    sd->unnormalized_coordinates = true;
                    sd->mip_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                    sd->min_lod = 0.0f;
                    sd->max_lod = 0.0f;
                    sd->lod_bias = 0.0f;
                }
                const uint32_t br = smp[4], bg = smp[5], bb = smp[6], ba = smp[7];
                if (br == 0u && bg == 0u && bb == 0u && ba == 0u) {
                    sd->border_color = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
                } else if (br == 0u && bg == 0u && bb == 0u && ba == 0x3F800000u) {
                    sd->border_color = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
                } else if (br == 0x3F800000u && bg == 0x3F800000u && bb == 0x3F800000u && ba == 0x3F800000u) {
                    sd->border_color = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
                } else if (br == 0u && bg == 0u && bb == 0u && ba == 1u) {
                    sd->border_color = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
                } else if (br == 1u && bg == 1u && bb == 1u && ba == 1u) {
                    sd->border_color = VK_BORDER_COLOR_INT_OPAQUE_WHITE;
                } else {
                    sd->border_color = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
                    sd->use_custom_border_color = true;
                    sd->custom_border_rgba[0] = br;
                    sd->custom_border_rgba[1] = bg;
                    sd->custom_border_rgba[2] = bb;
                    sd->custom_border_rgba[3] = ba;
                }
                if (debug_log >= 3) {
                    std::fprintf(stderr, "[tex_stage] smp0=0x%08x smp1=0x%08x smp2=0x%08x wrap=(%u,%u,%u) min=%u mag=%u mip=%u lod=[%.2f,%.2f] nscm=%u aniso=%.0f cmp=%u red=%u\n",
                                 smp[0], smp[1], smp[2],
                                 (smp[0] >> 16) & 0xFu, (smp[0] >> 12) & 0xFu, (smp[0] >> 8) & 0xFu,
                                 (unsigned)sd->min_filter, (unsigned)sd->mag_filter, (unsigned)sd->mip_mode,
                                 sd->min_lod, sd->max_lod, (unsigned)sd->non_seamless_cube_map,
                                 sd->max_anisotropy, cmp_func, red_mode);
                }
            }
        }
        if (debug_log >= 2) {
            /* Do not dereference td->guest_va here: unmapped/unbacked DDK texture pages can
             * trigger a host SIGSEGV retry storm under kbase_ko while holding kctx_lock. */
            std::fprintf(stderr,
                         "[tex_stage] ok tbl=%u idx=%u smp_tbl=%u smp_idx=%u slot=%u/%u %ux%u fmt=%u fmt22=0x%06x vswz=0x%03x eswz=0x%03x srgb=%d blk=%u stride=%u va=0x%llx\n",
                         tbl, idx, smp_tbl, smp_idx, td->slot, sd->slot,
                         td->width, td->height, td->mali_format, fmt22, view_swz, eff_swz, td->srgb ? 1 : 0,
                         static_cast<unsigned>(td->block_format),
                         td->row_stride, static_cast<unsigned long long>(td->guest_va));
        }
        ce.mem_ptr = mem;
        ce.as_nr = as_nr;
        ce.srt_va = srt_va;
        ce.tbl = tbl;
        ce.idx = idx;
        ce.smp_tbl = smp_tbl;
        ce.smp_idx = smp_idx;
        ce.insn_dim = insn_dim;
        ce.insn_array = insn_array;
        ce.is_tex_fetch = is_tex_fetch;
        ce.has_smp = has_smp_read;
        ce.rtd = rtd;
        ce.smp_rtd = smp_rtd;
        std::memcpy(ce.tex, tex, sizeof(tex));
        std::memcpy(ce.plane, plane, sizeof(plane));
        std::memcpy(ce.smp, smp, sizeof(smp));
        ce.td = *td;
        ce.sd = *sd;
        ce.valid = true;
        return true;
    };

    const size_t n = draws.size();
    out->passes.resize(n);
    out->vs_codes.resize(n);
    out->vary_codes.resize(n);
    out->fs_codes.resize(n);
    out->blend_codes.resize(n);
    out->vs_faus.resize(n);
    out->vs_vary_faus.resize(n);
    out->fs_faus.resize(n);
    out->host_vbs.resize(n);
    out->vbinds.resize(n);
    out->multi_vbinds.resize(n);
    out->vattrs.resize(n);
    out->tex_descs.resize(n);
    out->samp_descs.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out->vs_codes[i].clear();
        out->vary_codes[i].clear();
        out->fs_codes[i].clear();
        for (auto &bc : out->blend_codes[i]) bc.clear();
        out->host_vbs[i].clear();
        out->vattrs[i].clear();
        out->tex_descs[i].clear();
        out->samp_descs[i].clear();
    }

    for (size_t i = 0; i < n; ++i) {
        const QueuedGfxDraw &d = draws[i];
        if ((d.is_fullscreen && d.frag_code.empty()) || (!d.is_fullscreen && d.pos_code.empty())) {
            return reject("draw_code", d.is_fullscreen ? 1 : 0, d.pos_code.size());
        }
        VkPrimitiveTopology topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        if (!d.is_fullscreen) {
            if (d.vertex_count == 0 || d.instance_count == 0) {
                return reject("zero_vcount", d.vertex_count, d.instance_count);
            }
            if (!map_mali_topology(d.prim_flags & 0xFu, &topo)) {
                return reject("topology", d.prim_flags);
            }
        }

        /* v144 P4.4a: Memoized Valhall shader instruction scanner (eliminates per-draw
         * nterp_decode() + strncmp() loops on unchanged compiled shaders). */
        auto hash_shader_bytes = [](const std::vector<uint8_t> &code) -> uint64_t {
            uint64_t h = 14695981039346656037ULL ^ code.size();
            const size_t n8 = code.size() / 8u;
            for (size_t k = 0; k < n8; ++k) {
                uint64_t w = 0;
                std::memcpy(&w, code.data() + k * 8u, 8u);
                h ^= w;
                h *= 1099511628211ULL;
            }
            for (size_t k = n8 * 8u; k < code.size(); ++k) {
                h ^= code[k];
                h *= 1099511628211ULL;
            }
            return h;
        };
        struct FragTexSite {
            bool is_var_tex = false;
            bool is_dual = false;
            bool is_gather = false;
            bool is_fetch = false;
            bool is_ld_tex_imm = false;
            bool has_const_handle = false;
            uint64_t const_handle = 0ULL;
            uint32_t tdim = 0u;
            bool tarr = false;
            bool twide = false;
            bool has_s0 = false;
            uint8_t s0 = 0u;
            uint8_t fau_page = 0u;
        };
        struct VarTexFauOff {
            uint8_t src2 = 0u;
            uint8_t fau_page = 0u;
            bool is_var_buf = false;
            bool is_f16 = false;
        };
        struct CachedFragScan {
            std::vector<uint8_t> code;
            const char *reject_why = nullptr;
            uint64_t reject_a = 0;
            uint64_t reject_b = 0;
            bool reject_uses_draw_idx = false;
            bool needs_frag_bda = false;
            const char *needs_frag_bda_nm = nullptr;
            bool needs_frag_srt = false;
            const char *needs_frag_srt_nm = nullptr;
            bool sets_bda_tex = false;
            uint32_t var_mask = 0u;
            uint32_t var_f16_mask = 0u;
            uint8_t var_comp_flat[32] = {};
            uint8_t var_comp_smooth[32] = {};
            uint32_t var_mixed_flat_mask = 0u;
            bool has_var_tex_gpr = false;
            std::vector<VarTexFauOff> var_tex_fau_offs;
            std::vector<FragTexSite> tex_sites;
        };
        auto decode_valhall_small_const = [](uint8_t idx, uint8_t gpu_arch) -> uint32_t {
            static constexpr uint32_t kLut[32] = {
                0x00000000u, 0xFFFFFFFFu, 0x7FFFFFFFu, 0xFAFCFDFEu,
                0x01000000u, 0x80002000u, 0x70605030u, 0xC0B0A090u,
                0x03020100u, 0x07060504u, 0x0B0A0908u, 0x0F0E0D0Cu,
                0x13121110u, 0x17161514u, 0x1B1A1918u, 0x1F1E1D1Cu,
                0x3F800000u, 0x3DCCCCCDu, 0x3EA2F983u, 0x3F317218u,
                0x40490FDBu, 0x00000000u, 0x477FFF00u, 0x5C005BF8u,
                0x2E660000u, 0x34000000u, 0x38000000u, 0x3C000000u,
                0x40000000u, 0x44000000u, 0x48000000u, 0x42480000u,
            };
            idx &= 0x1Fu;
            if (idx == 21u && gpu_arch >= 11u) return 0x272428E0u;
            return kLut[idx];
        };
        auto var_tex_off_to_loc = [](uint32_t raw_off, bool is_var_buf) -> uint32_t {
            if (!is_var_buf) return raw_off & 0xFu;
            return ((raw_off & 15u) != 0u) ? (16u + ((raw_off / 16u) & 15u))
                                           : ((raw_off / 16u) & 15u);
        };
        static thread_local std::unordered_map<uint64_t, CachedFragScan> s_frag_scan_cache;
        const uint64_t frag_code_hash = d.frag_code_hash ? d.frag_code_hash : hash_shader_bytes(d.frag_code);
        const CachedFragScan *fscan = nullptr;
        if (auto it = s_frag_scan_cache.find(frag_code_hash);
            it != s_frag_scan_cache.end() && it->second.code == d.frag_code) {
            fscan = &it->second;
        } else {
            if (s_frag_scan_cache.size() >= 512u) s_frag_scan_cache.clear();
            CachedFragScan cs{};
            cs.code = d.frag_code;
            bool frag_has_ind_branch = false;
            std::unordered_set<size_t> frag_branch_targets;
            for (size_t poff = 0; poff + 8u <= d.frag_code.size(); poff += 8u) {
                uint64_t praw = 0;
                std::memcpy(&praw, d.frag_code.data() + poff, 8u);
                const uint32_t op8 = static_cast<uint32_t>((praw >> 48) & 0xFFu);
                if (op8 == 0x1Fu) {
                    const int32_t rel =
                        static_cast<int32_t>(static_cast<uint32_t>((praw >> 8) & 0x07FFFFFFu) << 5) >> 5;
                    const int64_t tgt = static_cast<int64_t>(poff) + static_cast<int64_t>(rel) * 8LL;
                    if (tgt >= 0 && static_cast<size_t>(tgt) < d.frag_code.size()) {
                        frag_branch_targets.insert(static_cast<size_t>(tgt));
                    }
                } else if (op8 == 0x1Eu) {
                    frag_has_ind_branch = true;
                }
            }
            bool gpr_cvalid[64] = {};
            uint32_t gpr_cval[64] = {};
            bool gpr_fvalid[64] = {};
            uint8_t gpr_fsrc[64] = {};
            uint8_t gpr_fpage[64] = {};
            for (size_t off = 0; off + 8u <= d.frag_code.size(); off += 8u) {
                if (frag_has_ind_branch || frag_branch_targets.count(off) != 0u) {
                    std::memset(gpr_cvalid, 0, sizeof(gpr_cvalid));
                    std::memset(gpr_fvalid, 0, sizeof(gpr_fvalid));
                }
                uint64_t raw = 0;
                std::memcpy(&raw, d.frag_code.data() + off, 8u);
                NterpInsn insn{};
                if (nterp_decode(raw, 11u, &insn) != NTERP_FAULT_NONE) {
                    cs.reject_why = "frag_decode";
                    cs.reject_a = off;
                    break;
                }
                const char *nm = kNterpOpMeta[insn.opcode].name;
                if (!nm) {
                    cs.reject_why = "frag_unknown";
                    cs.reject_a = off;
                    break;
                }
                if (std::strncmp(nm, "ST_PKA", 6) == 0 ||
                    std::strncmp(nm, "LD_ATTR", 7) == 0 ||
                    std::strncmp(nm, "LEA_ATTR", 8) == 0 ||
                    std::strncmp(nm, "ST_TEX", 6) == 0) {
                    cs.reject_why = nm;
                    cs.reject_uses_draw_idx = true;
                    cs.reject_b = 2;
                    break;
                }
                if (std::strncmp(nm, "TEX_GATHER", 10) == 0) {
                    if (!cs.needs_frag_srt) {
                        cs.needs_frag_srt = true;
                        cs.needs_frag_srt_nm = nm;
                    }
                    cs.sets_bda_tex = true;
                }
                if (std::strncmp(nm, "STORE", 5) == 0 ||
                    std::strncmp(nm, "ATOM", 4) == 0 ||
                    std::strncmp(nm, "LOAD", 4) == 0) {
                    if (!cs.needs_frag_bda) {
                        cs.needs_frag_bda = true;
                        cs.needs_frag_bda_nm = nm;
                    }
                }
                if (std::strncmp(nm, "LD_TEX", 6) == 0 || std::strncmp(nm, "LEA_TEX", 7) == 0) {
                    if (!cs.needs_frag_srt) {
                        cs.needs_frag_srt = true;
                        cs.needs_frag_srt_nm = nm;
                    }
                    /* W2.4b: Fragment LD_TEX_IMM with z=0 (small const 0xC0) can use native OpImageFetch
                     * on sampled tex_2d_[idx] when the texture format is non-integer. */
                    const bool is_ld_tex_imm_2d =
                        (std::strcmp(nm, "LD_TEX_IMM") == 0) &&
                        (insn.num_srcs < 2u || insn.src[1] == 0xC0u || insn.src[1] == 0xFFu);
                    if (is_ld_tex_imm_2d) {
                        uint32_t tbl = static_cast<uint32_t>((raw >> 16) & 0xFu);
                        if ((tbl & 12u) == 12u) tbl |= 60u;
                        const uint32_t idx = static_cast<uint32_t>((raw >> 20) & 0xFu);
                        if (tbl < 32u) {
                            FragTexSite ts{};
                            ts.is_fetch = true;
                            ts.is_ld_tex_imm = true;
                            ts.has_const_handle = true;
                            ts.const_handle = (static_cast<uint64_t>(tbl) << 27) |
                                              (static_cast<uint64_t>(idx) << 16);
                            ts.tdim = 1u; /* 2D */
                            ts.tarr = false;
                            ts.twide = false;
                            cs.tex_sites.push_back(ts);
                        } else {
                            cs.sets_bda_tex = true;
                        }
                    } else {
                        cs.sets_bda_tex = true;
                    }
                }
                if (std::strncmp(nm, "LD_VAR_BUF_IMM", 14) == 0) {
                    uint32_t boff = static_cast<uint32_t>((raw >> 8) & 0x7FFu);
                    const uint32_t src_fmt = static_cast<uint32_t>((raw >> 24) & 3u);
                    const uint32_t vecsize = static_cast<uint32_t>(((raw >> 28) & 3u) + 1u);
                    const bool is_f16_fmt = (src_fmt == 1u || src_fmt == 3u);
                    if ((boff & 3u) != 0u || ((boff & 7u) == 4u && is_f16_fmt) ||
                        boff + vecsize * 4u > 256u) {
                        cs.reject_why = "var_boff";
                        cs.reject_a = boff;
                        break;
                    }
                    const bool is_flat = (std::strstr(nm, "FLAT") != nullptr) || (src_fmt == 0u || src_fmt == 1u);
                    if ((boff & 7u) == 4u) {
                        for (uint32_t c = 0u; c < vecsize; ++c) {
                            const uint32_t w = (boff / 4u) + c;
                            const uint32_t loc = (w / 4u) & 15u;
                            const uint8_t cbit = static_cast<uint8_t>(1u << (w & 3u));
                            cs.var_mask |= (1u << loc);
                            if (is_flat) cs.var_comp_flat[loc] |= cbit;
                            else cs.var_comp_smooth[loc] |= cbit;
                        }
                    } else {
                        uint32_t loc = ((boff & 15u) != 0u) ? (16u + ((boff / 16u) & 15u)) : ((boff / 16u) & 15u);
                        const uint32_t nwords = is_f16_fmt ? ((vecsize + 1u) / 2u) : vecsize;
                        const uint8_t cmask = static_cast<uint8_t>((1u << std::min<uint32_t>(nwords, 4u)) - 1u);
                        if (is_f16_fmt) {
                            cs.var_f16_mask |= (1u << loc);
                        }
                        cs.var_mask |= (1u << loc);
                        if (is_flat) cs.var_comp_flat[loc] |= cmask;
                        else cs.var_comp_smooth[loc] |= cmask;
                    }
                } else if (std::strncmp(nm, "LD_VAR_IMM", 10) == 0) {
                    uint32_t loc = static_cast<uint32_t>((raw >> 16) & 0xFu);
                    const bool is_flat = (std::strstr(nm, "FLAT") != nullptr);
                    const uint32_t vecsize = static_cast<uint32_t>(((raw >> 28) & 3u) + 1u);
                    const uint8_t cmask = static_cast<uint8_t>((1u << std::min<uint32_t>(vecsize, 4u)) - 1u);
                    cs.var_mask |= (1u << loc);
                    if (is_flat) cs.var_comp_flat[loc] |= cmask;
                    else cs.var_comp_smooth[loc] |= cmask;
                } else if (std::strncmp(nm, "TEX_SINGLE", 10) == 0 ||
                           std::strncmp(nm, "TEX_DUAL", 8) == 0 ||
                           std::strncmp(nm, "TEX_GRADIENT", 12) == 0 ||
                           std::strncmp(nm, "TEX_WEIGHTS", 11) == 0 ||
                           std::strncmp(nm, "TEX_GATHER", 10) == 0 ||
                           std::strncmp(nm, "VAR_TEX", 7) == 0 ||
                           std::strncmp(nm, "TEX_FETCH", 9) == 0) {
                    const bool is_var_tex = (std::strncmp(nm, "VAR_TEX", 7) == 0);
                    if (is_var_tex) {
                        const bool is_var_buf = (((raw >> 48) & 8u) == 0u);
                        const bool is_f16 = (((raw >> 11) & 1u) != 0u);
                        if (insn.num_srcs >= 3u && insn.src[2] >= 0xC0u && insn.src[2] < 0xE0u) {
                            const uint32_t raw_off = decode_valhall_small_const(insn.src[2] & 0x1Fu, 11u);
                            const uint32_t loc = var_tex_off_to_loc(raw_off, is_var_buf);
                            cs.var_mask |= (1u << loc);
                            if (is_f16) cs.var_f16_mask |= (1u << loc);
                        } else if (insn.num_srcs >= 3u && insn.src[2] >= 0x80u && insn.src[2] < 0xC0u) {
                            cs.var_tex_fau_offs.push_back(VarTexFauOff{insn.src[2], insn.fau_page, is_var_buf, is_f16});
                        } else if (insn.num_srcs >= 3u && insn.src[2] < 0x80u) {
                            cs.has_var_tex_gpr = true;
                        } else {
                            cs.var_mask |= 1u;
                        }
                    }
                    FragTexSite ts{};
                    ts.is_var_tex = is_var_tex;
                    ts.is_dual = (std::strstr(nm, "DUAL") != nullptr);
                    ts.is_gather = (std::strstr(nm, "GATHER") != nullptr);
                    ts.is_fetch = (std::strncmp(nm, "TEX_FETCH", 9) == 0);
                    ts.tdim = static_cast<uint32_t>((raw >> 28) & 3u);
                    ts.tarr = ((raw >> 10) & 1u) != 0;
                    ts.twide = !ts.is_dual && (((raw >> 8) & 1u) != 0);
                    ts.has_s0 = (insn.num_srcs >= 1u);
                    ts.s0 = ts.has_s0 ? insn.src[0] : 0u;
                    ts.fau_page = insn.fau_page;
                    /* W2.4a: Resolve constant/FAU GPR texture handles (e.g. MOV_IMM r2, #0x00010000; TEX_FETCH s0=r2). */
                    if (ts.has_s0 && ts.s0 < 0x80u) {
                        const uint8_t r = static_cast<uint8_t>(ts.s0 & 0x3Fu);
                        if (!(ts.twide || ts.is_dual)) {
                            if (gpr_cvalid[r]) {
                                ts.has_const_handle = true;
                                ts.const_handle = static_cast<uint64_t>(gpr_cval[r]);
                            } else if (gpr_fvalid[r]) {
                                ts.s0 = gpr_fsrc[r];
                                ts.fau_page = gpr_fpage[r];
                            }
                        } else if (r < 63u) {
                            if (gpr_cvalid[r] && gpr_cvalid[r + 1u]) {
                                ts.has_const_handle = true;
                                ts.const_handle = static_cast<uint64_t>(gpr_cval[r]) |
                                                  (static_cast<uint64_t>(gpr_cval[r + 1u]) << 32);
                            }
                        }
                    }
                    cs.tex_sites.push_back(ts);
                }
                /* Update intra-block GPR constant/FAU tracking for W2.4a. */
                if (!frag_has_ind_branch) {
                    if (std::strcmp(nm, "MOV_IMM") == 0 && insn.dst < 64u) {
                        gpr_cvalid[insn.dst] = true;
                        gpr_cval[insn.dst] = static_cast<uint32_t>((raw >> 8) & 0xFFFFFFFFULL);
                        gpr_fvalid[insn.dst] = false;
                    } else if (std::strcmp(nm, "MOV") == 0 && insn.dst < 64u &&
                               insn.dest_kind == NTERP_DEST_FULL32 &&
                               insn.abs_mask == 0u && insn.neg_mask == 0u &&
                               insn.num_srcs >= 1u && insn.swz[0] == 0u) {
                        const uint8_t s0 = insn.src[0];
                        if (s0 >= 0xC0u && s0 < 0xE0u) {
                            gpr_cvalid[insn.dst] = true;
                            gpr_cval[insn.dst] = decode_valhall_small_const(s0 & 0x1Fu, 11u);
                            gpr_fvalid[insn.dst] = false;
                        } else if (s0 >= 0x80u && s0 < 0xC0u) {
                            gpr_cvalid[insn.dst] = false;
                            gpr_fvalid[insn.dst] = true;
                            gpr_fsrc[insn.dst] = s0;
                            gpr_fpage[insn.dst] = insn.fau_page;
                        } else if (s0 < 0x80u) {
                            const uint8_t sr = static_cast<uint8_t>(s0 & 0x3Fu);
                            gpr_cvalid[insn.dst] = gpr_cvalid[sr];
                            gpr_cval[insn.dst] = gpr_cval[sr];
                            gpr_fvalid[insn.dst] = gpr_fvalid[sr];
                            gpr_fsrc[insn.dst] = gpr_fsrc[sr];
                            gpr_fpage[insn.dst] = gpr_fpage[sr];
                        } else {
                            gpr_cvalid[insn.dst] = false;
                            gpr_fvalid[insn.dst] = false;
                        }
                    } else {
                        /* Conservatively clear written GPR(s). */
                        const uint8_t d0 = (insn.dst < 64u) ? insn.dst
                                                            : static_cast<uint8_t>((raw >> 40) & 0x3Fu);
                        const bool is_multi = (std::strncmp(nm, "TEX", 3) == 0 ||
                                               std::strncmp(nm, "VAR_TEX", 7) == 0 ||
                                               std::strncmp(nm, "LD_", 3) == 0 ||
                                               std::strncmp(nm, "LOAD", 4) == 0 ||
                                               std::strncmp(nm, "LEA_", 4) == 0 ||
                                               insn.dest_kind == NTERP_DEST_FULL64);
                        const uint8_t clr_n = is_multi ? 8u : 1u;
                        for (uint8_t k = 0u; k < clr_n && d0 + k < 64u; ++k) {
                            gpr_cvalid[d0 + k] = false;
                            gpr_fvalid[d0 + k] = false;
                        }
                        if (insn.dst < 64u) {
                            gpr_cvalid[insn.dst] = false;
                            gpr_fvalid[insn.dst] = false;
                        }
                    }
                }
            }
            for (uint32_t loc = 0u; loc < 16u; ++loc) {
                if (cs.var_comp_flat[loc] != 0u && cs.var_comp_smooth[loc] != 0u &&
                    ((cs.var_mask >> (31u - loc)) & 1u) == 0u) {
                    cs.var_mixed_flat_mask |= (1u << loc);
                }
            }
            auto [ins_it, _] = s_frag_scan_cache.insert_or_assign(frag_code_hash, std::move(cs));
            fscan = &ins_it->second;
        }
        if (fscan->reject_why) {
            return reject(fscan->reject_why, fscan->reject_uses_draw_idx ? i : fscan->reject_a, fscan->reject_b);
        }
        const bool frag_has_bda = (d.frag_srt_va != 0u || d.frag_fau_cnt >= 2u);
        if (fscan->needs_frag_bda && !frag_has_bda) {
            return reject(fscan->needs_frag_bda_nm, i, 2);
        }
        if (fscan->needs_frag_srt && d.frag_srt_va == 0u) {
            return reject(fscan->needs_frag_srt_nm, i, 2);
        }
        uint32_t frag_var_mask = fscan->var_mask;
        uint32_t frag_var_f16_mask = fscan->var_f16_mask;
        for (const auto &vf : fscan->var_tex_fau_offs) {
            const uint32_t widx = static_cast<uint32_t>(vf.fau_page) * 64u +
                                  static_cast<uint32_t>(vf.src2 - 0x80u);
            const uint32_t raw_off = (widx < 256u) ? d.frag_fau[widx] : 0u;
            const uint32_t loc = var_tex_off_to_loc(raw_off, vf.is_var_buf);
            frag_var_mask |= (1u << loc);
            if (vf.is_f16) frag_var_f16_mask |= (1u << loc);
        }
        if (fscan->has_var_tex_gpr) {
            frag_var_mask |= 0xFFFFu;
        }
        bool frag_uses_tex = false;
        bool frag_use_bda_tex = fscan->sets_bda_tex;
        const char *fs_tex_bail_reason = fscan->sets_bda_tex ? "sets_bda_tex" : nullptr;
        uint32_t fs_tex_bail_dim = 0u;
        struct StagedTexReq {
            uint32_t tex_tbl;
            uint32_t tex_idx;
            uint32_t smp_tbl;
            uint32_t smp_idx;
            uint32_t tdim;
            bool tarr;
            bool is_fetch;
            bool is_ld_tex_imm;
        };
        std::vector<StagedTexReq> tex_reqs;
        tex_reqs.reserve(fscan->tex_sites.size());
        bool tex_slot_used[32] = {};
        uint64_t tex_slot_key[32] = {};
        bool smp_slot_used[32] = {};
        uint64_t smp_slot_key[32] = {};
        for (const auto &ts : fscan->tex_sites) {
            uint64_t handle = 0ULL;
            bool gpr_handle = false;
            if (ts.has_const_handle) {
                handle = ts.const_handle;
            } else if (ts.has_s0) {
                if (ts.s0 >= 0x80u && ts.s0 < 0xC0u) {
                    uint32_t widx = static_cast<uint32_t>(ts.fau_page) * 64u + static_cast<uint32_t>(ts.s0 - 0x80u);
                    if (widx < 256u) {
                        handle = d.frag_fau[widx];
                        if ((ts.twide || ts.is_dual) && (widx + 1u) < 256u) {
                            handle |= (static_cast<uint64_t>(d.frag_fau[widx + 1u]) << 32);
                        }
                    }
                } else if (ts.s0 < 0x80u) {
                    gpr_handle = true;
                    if (d.frag_srt_va != 0u) {
                        if (!fs_tex_bail_reason) fs_tex_bail_reason = "gpr_handle";
                        frag_use_bda_tex = true;
                    } else {
                        return reject("tex_gpr_handle", ts.s0);
                    }
                }
            }
            if (ts.is_gather) {
                if (d.frag_srt_va != 0u) {
                    if (!fs_tex_bail_reason) fs_tex_bail_reason = "dual_or_gather";
                    frag_use_bda_tex = true;
                }
            }
            frag_uses_tex = true;
            if (frag_use_bda_tex || gpr_handle) continue;

            auto record_tex_req = [&](uint32_t cur_tex_tbl, uint32_t cur_tex_idx,
                                      uint32_t cur_smp_tbl, uint32_t cur_smp_idx) -> bool {
                const uint32_t tslot = cur_tex_idx & 31u;
                const uint32_t sslot = cur_smp_idx & 31u;
                const uint64_t tkey =
                    (static_cast<uint64_t>(cur_tex_tbl) << 24) |
                    static_cast<uint64_t>(cur_tex_idx) |
                    (static_cast<uint64_t>(ts.tdim & 3u) << 30) |
                    (static_cast<uint64_t>(ts.tarr ? 1u : 0u) << 32);
                const uint64_t skey =
                    (static_cast<uint64_t>(cur_smp_tbl) << 24) |
                    static_cast<uint64_t>(cur_smp_idx);
                bool conflict = false;
                if (tex_slot_used[tslot] && tex_slot_key[tslot] != tkey) conflict = true;
                if (!ts.is_fetch && smp_slot_used[sslot] && smp_slot_key[sslot] != skey) conflict = true;
                if (conflict) {
                    if (d.frag_srt_va != 0u) {
                        if (!fs_tex_bail_reason) fs_tex_bail_reason = "slot_conflict";
                        frag_use_bda_tex = true;
                        return true;
                    }
                    return false;
                }
                const bool new_tex = !tex_slot_used[tslot];
                const bool new_smp = !ts.is_fetch && !smp_slot_used[sslot];
                if (new_tex) {
                    tex_slot_used[tslot] = true;
                    tex_slot_key[tslot] = tkey;
                }
                if (new_smp) {
                    smp_slot_used[sslot] = true;
                    smp_slot_key[sslot] = skey;
                }
                if (new_tex || new_smp) {
                    tex_reqs.push_back({cur_tex_tbl, cur_tex_idx, cur_smp_tbl, cur_smp_idx,
                                        ts.tdim, ts.tarr, ts.is_fetch, ts.is_ld_tex_imm});
                }
                return true;
            };

            if (ts.is_dual) {
                const uint32_t lo = static_cast<uint32_t>(handle & 0xFFFFFFFFULL);
                const uint32_t hi = static_cast<uint32_t>(handle >> 32);
                if (!record_tex_req((lo >> 27) & 0x1Fu, (lo >> 16) & 0x7FFu,
                                    (lo >> 11) & 0x1Fu, lo & 0x7FFu)) {
                    return reject("multi_tex", i);
                }
                if (!frag_use_bda_tex &&
                    !record_tex_req((hi >> 27) & 0x1Fu, (hi >> 16) & 0x7FFu,
                                    (hi >> 11) & 0x1Fu, hi & 0x7FFu)) {
                    return reject("multi_tex", i);
                }
            } else if (ts.twide) {
                const uint32_t hi = static_cast<uint32_t>(handle >> 32);
                const uint32_t lo = static_cast<uint32_t>(handle & 0xFFFFFFFFULL);
                if (!record_tex_req((hi >> 24) & 0x3Fu, hi & 0xFFFFFFu,
                                    (lo >> 24) & 0x3Fu, lo & 0xFFFFFFu)) {
                    return reject("multi_tex", i);
                }
            } else {
                const uint32_t lo = static_cast<uint32_t>(handle & 0xFFFFFFFFULL);
                if (!record_tex_req((lo >> 27) & 0x1Fu, (lo >> 16) & 0x7FFu,
                                    (lo >> 11) & 0x1Fu, lo & 0x7FFu)) {
                    return reject("multi_tex", i);
                }
            }
        }



        if (frag_uses_tex && !frag_use_bda_tex) {
            std::vector<vulkend_texture_desc_t> staged_tds;
            std::vector<vulkend_sampler_desc_t> staged_sds;
            staged_tds.reserve(tex_reqs.size());
            staged_sds.reserve(tex_reqs.size());
            bool pushed_tex_slot[32] = {};
            bool pushed_smp_slot[32] = {};
            bool stage_ok = true;
            uint32_t fail_tbl = 0u, fail_idx = 0u;
            for (const auto &tr : tex_reqs) {
                vulkend_texture_desc_t td{};
                vulkend_sampler_desc_t sd{};
                if (!stage_srt_2d_texture(d.frag_srt_va, tr.tex_tbl, tr.tex_idx, tr.smp_tbl, tr.smp_idx,
                                          tr.tdim, tr.tarr, tr.is_fetch, &td, &sd)) {
                    stage_ok = false;
                    fail_tbl = tr.tex_tbl;
                    fail_idx = tr.tex_idx;
                    break;
                }
                if (tr.is_ld_tex_imm) {
                    auto is_int_vk_fmt = [](VkFormat f) -> bool {
                        switch (f) {
                            case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
                            case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
                            case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
                            case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
                            case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
                            case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT:
                            case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
                            case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
                            case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
                            case VK_FORMAT_A2B10G10R10_UINT_PACK32:
                                return true;
                            default:
                                return false;
                        }
                    };
                    vulkend_format_info_t tfi{};
                    const bool fmt_ok = (vulkend_lookup_mali_format(td.mali_format, td.srgb, &tfi) == VULKEND_FAULT_NONE);
                    if (!fmt_ok || is_int_vk_fmt(tfi.vk_format)) {
                        last_tex_stage_fail = "sets_bda_tex";
                        stage_ok = false;
                        fail_tbl = tr.tex_tbl;
                        fail_idx = tr.tex_idx;
                        break;
                    }
                }
                const uint32_t tslot = td.slot & 31u;
                const uint32_t sslot = sd.slot & 31u;
                if (!tr.is_fetch) {
                    td.has_paired_sampler = true;
                    td.paired_sampler_slot = sslot;
                }
                if (!pushed_tex_slot[tslot]) {
                    pushed_tex_slot[tslot] = true;
                    staged_tds.push_back(td);
                }
                if (!tr.is_fetch && !pushed_smp_slot[sslot]) {
                    pushed_smp_slot[sslot] = true;
                    staged_sds.push_back(sd);
                }
            }
            if (!stage_ok) {
                if (d.frag_srt_va != 0u) {
                    if (!fs_tex_bail_reason) fs_tex_bail_reason = last_tex_stage_fail;
                    frag_use_bda_tex = true;
                } else {
                    return reject("tex_stage", fail_tbl, fail_idx);
                }
            } else {
                for (const auto &td : staged_tds) {
                    if (td.log2_samples > 0u) s_fs_tex_bailout.native_msaa_hits.fetch_add(1u, std::memory_order_relaxed);
                    if (td.is_uint_tex) s_fs_tex_bailout.native_stencil_hits.fetch_add(1u, std::memory_order_relaxed);
                    out->tex_descs[i].push_back(td);
                }
                for (const auto &sd : staged_sds) out->samp_descs[i].push_back(sd);
            }
        }
        if (frag_use_bda_tex) {
            {
                static const bool s_diag_ft = []() {
                    const char *e = std::getenv("NTERP_DIAG_FS_TEX");
                    return e && e[0] != '0';
                }();
                static std::mutex s_diag_ft_mu;
                static std::unordered_set<uint64_t> s_diag_ft_seen;
                if (s_diag_ft) {
                    std::lock_guard<std::mutex> dlk(s_diag_ft_mu);
                    if (s_diag_ft_seen.size() < 16u && s_diag_ft_seen.insert(frag_code_hash).second) {
                        std::fprintf(stderr, "[nterp:diag:fs_tex] hash=0x%llx reason=%s code_sz=%zu\n",
                            (unsigned long long)frag_code_hash, fs_tex_bail_reason ? fs_tex_bail_reason : "?",
                            d.frag_code.size());
                        const size_t n_ins = d.frag_code.size() / 8u;
                        for (size_t k = 0u; k < n_ins; ++k) {
                            uint64_t rw = 0; std::memcpy(&rw, d.frag_code.data() + k * 8u, 8u);
                            NterpInsn di{}; nterp_decode(rw, 11u, &di);
                            const char *dnm = (di.opcode < kNterpTotalSpecs && kNterpOpMeta[di.opcode].name) ? kNterpOpMeta[di.opcode].name : "?";
                            if (std::strstr(dnm, "TEX") || std::strstr(dnm, "MOV") || std::strstr(dnm, "IADD") ||
                                std::strstr(dnm, "MKVEC") || std::strstr(dnm, "LSHIFT") || std::strstr(dnm, "LOAD")) {
                                std::fprintf(stderr, "  [%03zu] %016llx %-18s dst=0x%02x s0=0x%02x s1=0x%02x s2=0x%02x fau_p=%u\n",
                                    k, (unsigned long long)rw, dnm, di.dst,
                                    di.num_srcs > 0 ? di.src[0] : 0xFFu,
                                    di.num_srcs > 1 ? di.src[1] : 0xFFu,
                                    di.num_srcs > 2 ? di.src[2] : 0xFFu, di.fau_page);
                            }
                        }
                    }
                }
            }
            s_fs_tex_bailout.total.fetch_add(1u, std::memory_order_relaxed);
            const char *r = fs_tex_bail_reason ? fs_tex_bail_reason : "";
            if (std::strcmp(r, "sets_bda_tex") == 0) s_fs_tex_bailout.sets_bda_tex.fetch_add(1u, std::memory_order_relaxed);
            else if (std::strcmp(r, "gpr_handle") == 0) s_fs_tex_bailout.gpr_handle.fetch_add(1u, std::memory_order_relaxed);
            else if (std::strcmp(r, "dual_or_gather") == 0) s_fs_tex_bailout.dual_or_gather.fetch_add(1u, std::memory_order_relaxed);
            else if (std::strcmp(r, "slot_conflict") == 0) s_fs_tex_bailout.slot_conflict.fetch_add(1u, std::memory_order_relaxed);
            else if (std::strcmp(r, "multi_tex_dim") == 0) {
                s_fs_tex_bailout.multi_tex_dim.fetch_add(1u, std::memory_order_relaxed);
                s_fs_tex_bailout.dim_hist[fs_tex_bail_dim & 7u].fetch_add(1u, std::memory_order_relaxed);
            }
            else if (std::strcmp(r, "srt0") == 0) s_fs_tex_bailout.stage_srt0.fetch_add(1u, std::memory_order_relaxed);
            else if (std::strcmp(r, "rtd") == 0) s_fs_tex_bailout.stage_rtd.fetch_add(1u, std::memory_order_relaxed);
            else if (std::strcmp(r, "tex_rd") == 0) s_fs_tex_bailout.stage_tex_rd.fetch_add(1u, std::memory_order_relaxed);
            else if (std::strcmp(r, "geom") == 0) s_fs_tex_bailout.stage_geom.fetch_add(1u, std::memory_order_relaxed);
            else if (std::strcmp(r, "fmt") == 0) {
                s_fs_tex_bailout.stage_fmt.fetch_add(1u, std::memory_order_relaxed);
                s_fs_tex_bailout.fmt_hist[last_tex_stage_fmt & 0xFFu].fetch_add(1u, std::memory_order_relaxed);
            }
            else if (std::strcmp(r, "plane_rd") == 0) s_fs_tex_bailout.stage_plane_rd.fetch_add(1u, std::memory_order_relaxed);
            else if (std::strcmp(r, "plane0") == 0) s_fs_tex_bailout.stage_plane0.fetch_add(1u, std::memory_order_relaxed);
            else if (std::strcmp(r, "3d_afbc") == 0) s_fs_tex_bailout.stage_3d_afbc.fetch_add(1u, std::memory_order_relaxed);
            else if (std::strcmp(r, "clump") == 0) s_fs_tex_bailout.stage_clump.fetch_add(1u, std::memory_order_relaxed);
        }

        if (d.is_fullscreen && (frag_var_mask & ~1u) != 0u) {
            return reject("fs_vary", frag_var_mask);
        }

        /* Check if pos_code is a canonical ST_CVT VS or an IDVS shader eligible for native GPU VS lowering. */
        bool pos_is_canonical = !d.is_fullscreen;
        bool pos_saw_st_cvt = false;
        bool pos_saw_idvs_out = false;
        bool vs_uses_attr = false;
        static const bool s_native_gpu_idvs_env_disabled = []() {
            const char *ngi = std::getenv("PANTHOR_NATIVE_GPU_IDVS");
            return ngi != nullptr && ngi[0] == '0';
        }();
        bool native_gpu_idvs_ok = !d.is_fullscreen && !d.is_idvs2;
        const char *native_reject_why = "ok";
        if (s_native_gpu_idvs_env_disabled) {
            native_gpu_idvs_ok = false;
            native_reject_why = "env_disabled";
        }
        bool vs_uses_lea_buf = false;
        bool vs_use_bda_tex = false;
        struct VsAttrSite {
            uint8_t tbl = 0u;
            uint8_t idx = 0u;
            uint8_t reg_fmt = 0u;
            uint8_t s0 = 0xFFu;
            uint8_t s1 = 0xFFu;
        };
        bool vs_has_non_imm_attr = false;
        std::vector<VsAttrSite> vs_pos_attr_sites;
        std::vector<VsAttrSite> vs_vary_attr_sites;
        struct CachedIdvsScan {
            std::vector<uint8_t> code;
            bool is_pos = false;
            bool decode_ok = false;
            bool saw_st_cvt = false;
            bool saw_idvs_out = false;
            bool uses_lea_buf = false;
            bool uses_attr = false;
            bool has_non_imm_attr = false;
            std::vector<VsAttrSite> attr_sites;
            bool breaks_canonical = false;
            bool has_tex_single_or_fetch = false;
            const char *tex_single_or_fetch_nm = nullptr;
            bool hard_native_reject = false;
            const char *hard_reject_why = nullptr;
        };
        static thread_local std::unordered_map<uint64_t, CachedIdvsScan> s_idvs_scan_cache;
        auto scan_idvs_stage = [&](const std::vector<uint8_t> &code, uint64_t cached_hash, bool is_pos) -> bool {
            const uint64_t h = cached_hash ? cached_hash : hash_shader_bytes(code);
            const uint64_t ckey = h ^ (is_pos ? 0x504F5331ULL : 0x56415231ULL);
            const CachedIdvsScan *iscan = nullptr;
            if (auto it = s_idvs_scan_cache.find(ckey);
                it != s_idvs_scan_cache.end() && it->second.is_pos == is_pos && it->second.code == code) {
                iscan = &it->second;
            } else {
                if (s_idvs_scan_cache.size() >= 512u) s_idvs_scan_cache.clear();
                CachedIdvsScan cs{};
                cs.code = code;
                cs.is_pos = is_pos;
                cs.decode_ok = true;
                uint64_t idvs_out_addr_regs = 0ULL;
                // Sound fixed-point forward intersection dataflow over the Valhall CFG
                // tracking registers proven equal to gl_VertexIndex (r60/r62) and
                // gl_InstanceIndex (r61) through identity register moves/copies (including
                // across loops and forward/backward branches).
                const size_t n_ins = code.size() / 8u;
                std::vector<NterpInsn> decoded_insns(n_ins);
                std::vector<const char *> decoded_names(n_ins, nullptr);
                std::vector<uint64_t> kill_masks(n_ins, 0ULL);
                std::vector<int8_t> copy_lo_src(n_ins, -1);
                std::vector<int8_t> copy_hi_src(n_ins, -1);
                std::vector<std::vector<size_t>> cfg_preds(n_ins);
                bool has_ind_branch = false;
                for (size_t pc = 0u; pc < n_ins; ++pc) {
                    uint64_t raw = 0;
                    std::memcpy(&raw, code.data() + pc * 8u, 8u);
                    if (nterp_decode(raw, 11u, &decoded_insns[pc]) != NTERP_FAULT_NONE) {
                        cs.decode_ok = false;
                        break;
                    }
                    const NterpInsn &insn = decoded_insns[pc];
                    const char *nm = kNterpOpMeta[insn.opcode].name;
                    if (!nm) {
                        cs.decode_ok = false;
                        break;
                    }
                    decoded_names[pc] = nm;
                    const uint32_t op8 = static_cast<uint32_t>((raw >> 48) & 0xFFu);
                    const uint32_t flow = static_cast<uint32_t>((raw >> 59) & 0xFu);
                    const bool is_end = (flow == 15u);
                    if (op8 == 0x1Eu) {
                        has_ind_branch = true;
                    } else if (op8 == 0x1Fu) {
                        if (!is_end) {
                            const int32_t rel =
                                static_cast<int32_t>(static_cast<uint32_t>((raw >> 8) & 0x07FFFFFFu) << 5) >> 5;
                            const int64_t tgt = static_cast<int64_t>(pc) + 1LL + static_cast<int64_t>(rel);
                            const bool branch_if_zero = ((raw >> 36) & 1u) != 0u;
                            const uint8_t cond_s0 = (insn.num_srcs >= 1u) ? insn.src[0] : 0xFFu;
                            const bool always_take = (cond_s0 == 0xC0u && branch_if_zero);
                            const bool never_take = (cond_s0 == 0xC0u && !branch_if_zero);
                            if (!never_take && tgt >= 0 && static_cast<size_t>(tgt) < n_ins) {
                                cfg_preds[static_cast<size_t>(tgt)].push_back(pc);
                            }
                            if (!always_take && pc + 1u < n_ins) {
                                cfg_preds[pc + 1u].push_back(pc);
                            }
                        }
                    } else if (!is_end && pc + 1u < n_ins) {
                        cfg_preds[pc + 1u].push_back(pc);
                    }
                    if (insn.dst < 64u) {
                        const bool no_mods = (insn.abs_mask == 0u && insn.neg_mask == 0u);
                        const bool is_iadd = (std::strcmp(nm, "IADD") == 0);
                        const bool is_or_xor = (std::strcmp(nm, "OR") == 0 || std::strcmp(nm, "XOR") == 0);
                        const bool is_i64_copy =
                            (insn.dest_kind == NTERP_DEST_FULL64) && no_mods &&
                            (is_iadd || is_or_xor) && insn.num_srcs >= 2u;
                        const bool is_mov32 =
                            (insn.dest_kind == NTERP_DEST_FULL32) && no_mods &&
                            (std::strcmp(nm, "MOV") == 0) && insn.num_srcs >= 1u &&
                            insn.src[0] < 0x80u && insn.swz[0] == 0u;
                        const bool is_alu32_zero =
                            (insn.dest_kind == NTERP_DEST_FULL32) && no_mods &&
                            (is_iadd || is_or_xor) && insn.num_srcs >= 2u;
                        const bool is_iadd_imm0 =
                            (insn.dest_kind == NTERP_DEST_FULL32) && no_mods &&
                            (std::strcmp(nm, "IADD_IMM") == 0) && insn.imm32 == 0u &&
                            insn.num_srcs >= 1u && insn.src[0] < 0x80u && insn.swz[0] == 0u;
                        auto find_id_gpr = [&]() -> int {
                            if (is_iadd) {
                                if (insn.src[0] < 0x80u && insn.src[1] == 0xC0u && insn.swz[0] == 0u) return 0;
                                if (insn.src[1] < 0x80u && insn.src[0] == 0xC0u && insn.swz[1] == 0u) return 1;
                                return -1;
                            }
                            const bool not_res = ((raw >> 30) & 1u) != 0u;
                            const bool not2 = ((raw >> 35) & 1u) != 0u;
                            if (not_res || not2 || insn.num_srcs < 3u) return -1;
                            if (insn.src[0] < 0x80u && insn.src[1] == 0xC0u &&
                                insn.src[2] == 0xC0u && insn.swz[0] == 0u) {
                                return 0;
                            }
                            return -1;
                        };
                        if (is_i64_copy && insn.dst < 63u) {
                            const int gpr_idx = find_id_gpr();
                            if (gpr_idx >= 0) {
                                const uint8_t sr = static_cast<uint8_t>(insn.src[gpr_idx] & 0x3Fu);
                                if (sr < 63u) {
                                    copy_lo_src[pc] = static_cast<int8_t>(sr);
                                    copy_hi_src[pc] = static_cast<int8_t>(sr + 1u);
                                }
                            }
                        } else if (is_mov32 || is_iadd_imm0) {
                            copy_lo_src[pc] = static_cast<int8_t>(insn.src[0] & 0x3Fu);
                        } else if (is_alu32_zero) {
                            const int gpr_idx = find_id_gpr();
                            if (gpr_idx >= 0) {
                                copy_lo_src[pc] = static_cast<int8_t>(insn.src[gpr_idx] & 0x3Fu);
                            }
                        }
                    }
                    if (insn.dst < 64u && insn.dest_kind != NTERP_DEST_NONE) {
                        uint8_t nregs = (insn.dest_kind == NTERP_DEST_FULL64) ? 2u : 1u;
                        if (std::strncmp(nm, "LD_CVT", 6) == 0 ||
                            std::strncmp(nm, "LD_ATTR", 7) == 0 ||
                            std::strncmp(nm, "LD_TEX", 6) == 0) {
                            const uint32_t vecsize = static_cast<uint32_t>(((raw >> 28) & 3u) + 1u);
                            const uint32_t reg_fmt = static_cast<uint32_t>((raw >> 24) & 7u);
                            const bool is_16 = (reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u);
                            nregs = static_cast<uint8_t>(std::min<uint32_t>(is_16 ? ((vecsize + 1u) / 2u) : vecsize, 4u));
                        } else if (std::strncmp(nm, "LD_VAR", 6) == 0) {
                            const uint32_t vecsize = static_cast<uint32_t>(((raw >> 28) & 3u) + 1u);
                            const bool is_f16 = (std::strstr(nm, "f16") != nullptr);
                            nregs = static_cast<uint8_t>(is_f16 ? ((vecsize + 1u) / 2u) : vecsize);
                        } else if (std::strncmp(nm, "LD_PKA", 6) == 0 || std::strncmp(nm, "LOAD", 4) == 0) {
                            const uint32_t sr_cnt = static_cast<uint32_t>((raw >> 33) & 7u);
                            if (sr_cnt >= 1u && sr_cnt <= 4u) nregs = static_cast<uint8_t>(sr_cnt);
                            else if (std::strstr(nm, ".i128") != nullptr) nregs = 4u;
                            else if (std::strstr(nm, ".i96") != nullptr) nregs = 3u;
                            else if (std::strstr(nm, ".i64") != nullptr || std::strstr(nm, ".i48") != nullptr) nregs = 2u;
                            else if (std::strstr(nm, ".i32") != nullptr || std::strstr(nm, ".i24") != nullptr ||
                                     std::strstr(nm, ".i16") != nullptr || std::strstr(nm, ".i8") != nullptr) nregs = 1u;
                            else nregs = 4u;
                        } else if (std::strncmp(nm, "LD_", 3) == 0) {
                            nregs = 4u;
                        } else if (std::strncmp(nm, "LEA_ATTR", 8) == 0 || std::strncmp(nm, "LEA_TEX", 7) == 0) {
                            nregs = 3u;
                        } else if (std::strncmp(nm, "LEA_", 4) == 0) {
                            nregs = 2u;
                        } else if (std::strncmp(nm, "TEX_DUAL", 8) == 0) {
                            nregs = 8u;
                        } else if (std::strncmp(nm, "TEX", 3) == 0) {
                            nregs = 4u;
                        }
                        uint64_t km = 0ULL;
                        for (uint8_t r = 0u; r < nregs && static_cast<uint32_t>(insn.dst) + r < 64u; ++r) {
                            km |= (1ULL << static_cast<uint8_t>(insn.dst + r));
                        }
                        kill_masks[pc] = km;
                    }
                }
                std::vector<uint64_t> in_vtx(n_ins, 0ULL), out_vtx(n_ins, 0ULL);
                std::vector<uint64_t> in_inst(n_ins, 0ULL), out_inst(n_ins, 0ULL);
                if (cs.decode_ok && !has_ind_branch && n_ins > 0u) {
                    std::vector<uint8_t> visited(n_ins, 0u);
                    bool changed = true;
                    for (uint32_t iter = 0u; changed && iter < 16u; ++iter) {
                        changed = false;
                        for (size_t pc = 0u; pc < n_ins; ++pc) {
                            uint64_t v = 0ULL;
                            uint64_t iv = 0ULL;
                            if (pc == 0u) {
                                v = (1ULL << 60) | (1ULL << 62);
                                iv = (1ULL << 61);
                                for (size_t p : cfg_preds[0u]) {
                                    if (visited[p]) {
                                        v &= out_vtx[p];
                                        iv &= out_inst[p];
                                    }
                                }
                            } else {
                                bool any_pred = false;
                                v = ~0ULL;
                                iv = ~0ULL;
                                for (size_t p : cfg_preds[pc]) {
                                    if (visited[p]) {
                                        any_pred = true;
                                        v &= out_vtx[p];
                                        iv &= out_inst[p];
                                    }
                                }
                                if (!any_pred) {
                                    continue;
                                }
                            }
                            in_vtx[pc] = v;
                            in_inst[pc] = iv;
                            const NterpInsn &insn = decoded_insns[pc];
                            const bool lo_v = (copy_lo_src[pc] >= 0) && (((v >> copy_lo_src[pc]) & 1ULL) != 0ULL);
                            const bool lo_i = (copy_lo_src[pc] >= 0) && (((iv >> copy_lo_src[pc]) & 1ULL) != 0ULL);
                            const bool hi_v = (copy_hi_src[pc] >= 0) && (((v >> copy_hi_src[pc]) & 1ULL) != 0ULL);
                            const bool hi_i = (copy_hi_src[pc] >= 0) && (((iv >> copy_hi_src[pc]) & 1ULL) != 0ULL);
                            v &= ~kill_masks[pc];
                            iv &= ~kill_masks[pc];
                            if (copy_lo_src[pc] >= 0 && insn.dst < 64u) {
                                if (lo_v) v |= (1ULL << insn.dst);
                                if (lo_i) iv |= (1ULL << insn.dst);
                            }
                            if (copy_hi_src[pc] >= 0 && insn.dst < 63u) {
                                if (hi_v) v |= (1ULL << (insn.dst + 1u));
                                if (hi_i) iv |= (1ULL << (insn.dst + 1u));
                            }
                            if (!visited[pc] || v != out_vtx[pc] || iv != out_inst[pc]) {
                                visited[pc] = 1u;
                                out_vtx[pc] = v;
                                out_inst[pc] = iv;
                                changed = true;
                            }
                        }
                    }
                }
                for (size_t pc = 0u; cs.decode_ok && pc < n_ins; ++pc) {
                    uint64_t raw = 0;
                    std::memcpy(&raw, code.data() + pc * 8u, 8u);
                    const NterpInsn &insn = decoded_insns[pc];
                    const char *nm = decoded_names[pc];
                    if (is_pos && std::strcmp(nm, "ST_CVT") == 0) cs.saw_st_cvt = true;
                    if (std::strncmp(nm, "LEA_BUF", 7) == 0) {
                        if (is_pos) cs.breaks_canonical = true;
                        cs.uses_lea_buf = true;
                        uint32_t tbl = static_cast<uint32_t>((raw >> 8) & 0xFu);
                        if ((tbl & 12u) == 12u) tbl |= 60u;
                        const uint32_t idx = static_cast<uint32_t>((raw >> 12) & 0xFu);
                        const uint8_t dst = (insn.dst < 64u) ? insn.dst
                                                             : static_cast<uint8_t>((raw >> 40) & 0x3Fu);
                        if (dst < 64u) {
                            if ((tbl == 61u && idx <= 1u) || tbl == 60u) {
                                idvs_out_addr_regs |= (1ULL << dst);
                            } else {
                                idvs_out_addr_regs &= ~(1ULL << dst);
                            }
                        }
                    }
                    if (std::strncmp(nm, "LD_ATTR", 7) == 0 ||
                        std::strncmp(nm, "LEA_ATTR", 8) == 0) {
                        if (is_pos) cs.breaks_canonical = true;
                        cs.uses_attr = true;
                        if (std::strncmp(nm, "LD_ATTR_IMM", 11) == 0) {
                            uint32_t atbl = static_cast<uint32_t>((raw >> 16) & 0xFu);
                            if ((atbl & 12u) == 12u) atbl |= 60u;
                            const uint32_t aidx = static_cast<uint32_t>((raw >> 20) & 0xFu);
                            const uint32_t rfmt = static_cast<uint32_t>((raw >> 24) & 7u);
                            uint8_t s0 = (insn.num_srcs >= 1u) ? insn.src[0] : 0xFFu;
                            uint8_t s1 = (insn.num_srcs >= 2u) ? insn.src[1] : 0xFFu;
                            if (s0 < 0x80u && ((in_vtx[pc] >> (s0 & 0x3Fu)) & 1ULL) != 0ULL) {
                                s0 = 60u;
                            }
                            if (s1 < 0x80u && ((in_inst[pc] >> (s1 & 0x3Fu)) & 1ULL) != 0ULL) {
                                s1 = 61u;
                            }
                            cs.attr_sites.push_back({static_cast<uint8_t>(atbl), static_cast<uint8_t>(aidx),
                                                     static_cast<uint8_t>(rfmt), s0, s1});
                        } else {
                            cs.has_non_imm_attr = true;
                        }
                    }
                    if (is_pos && (std::strncmp(nm, "LOAD", 4) == 0 ||
                                   std::strncmp(nm, "STORE", 5) == 0 ||
                                   std::strncmp(nm, "ATOM", 4) == 0)) {
                        cs.breaks_canonical = true;
                    }
                    if (std::strncmp(nm, "STORE", 5) == 0) {
                        const bool has_s0 = (insn.num_srcs >= 1u && insn.src[0] < 0x80u);
                        const uint8_t addr_r = has_s0 ? static_cast<uint8_t>(insn.src[0] & 0x3Fu) : 0xFFu;
                        if (addr_r < 64u && ((idvs_out_addr_regs >> addr_r) & 1ULL) != 0ULL) {
                            if (is_pos) cs.saw_idvs_out = true;
                        } else {
                            if (!cs.hard_native_reject) {
                                cs.hard_native_reject = true;
                                cs.hard_reject_why = "STORE_non_idvs";
                            }
                        }
                    } else if (std::strncmp(nm, "TEX_SINGLE", 10) == 0 ||
                               std::strncmp(nm, "TEX_DUAL", 8) == 0 ||
                               std::strncmp(nm, "TEX_GRADIENT", 12) == 0 ||
                               std::strncmp(nm, "TEX_WEIGHTS", 11) == 0 ||
                               std::strncmp(nm, "TEX_GATHER", 10) == 0 ||
                               std::strncmp(nm, "TEX_FETCH", 9) == 0) {
                        if (!cs.has_tex_single_or_fetch) {
                            cs.has_tex_single_or_fetch = true;
                            cs.tex_single_or_fetch_nm = nm;
                        }
                    } else if (std::strncmp(nm, "ATOM", 4) == 0 ||
                               std::strncmp(nm, "TEX", 3) == 0 ||
                               std::strncmp(nm, "LD_TILE", 7) == 0 ||
                               std::strncmp(nm, "BLEND", 5) == 0) {
                        if (!cs.hard_native_reject) {
                            cs.hard_native_reject = true;
                            cs.hard_reject_why = nm;
                        }
                    }
                    if (kill_masks[pc] != 0ULL && std::strncmp(nm, "LEA_BUF", 7) != 0) {
                        idvs_out_addr_regs &= ~kill_masks[pc];
                    }
                }
                auto [ins_it, _] = s_idvs_scan_cache.insert_or_assign(ckey, std::move(cs));
                iscan = &ins_it->second;
            }
            if (!iscan->decode_ok) return false;
            if (iscan->saw_st_cvt) pos_saw_st_cvt = true;
            if (iscan->saw_idvs_out) pos_saw_idvs_out = true;
            if (iscan->uses_lea_buf) vs_uses_lea_buf = true;
            if (iscan->uses_attr) vs_uses_attr = true;
            if (iscan->has_non_imm_attr) vs_has_non_imm_attr = true;
            for (const auto &as : iscan->attr_sites) {
                (is_pos ? vs_pos_attr_sites : vs_vary_attr_sites).push_back(as);
            }
            if (iscan->breaks_canonical) pos_is_canonical = false;
            if (iscan->hard_native_reject) {
                if (native_gpu_idvs_ok) native_reject_why = iscan->hard_reject_why;
                native_gpu_idvs_ok = false;
            }
            if (iscan->has_tex_single_or_fetch) {
                if (d.pos_srt_va != 0u || d.vary_srt_va != 0u) {
                    vs_use_bda_tex = true;
                    if (is_pos) pos_is_canonical = false;
                } else {
                    if (native_gpu_idvs_ok) native_reject_why = iscan->tex_single_or_fetch_nm;
                    native_gpu_idvs_ok = false;
                }
            }
            return true;
        };
        if (!d.is_fullscreen) {
            if (!scan_idvs_stage(d.pos_code, d.pos_code_hash, true)) {
                return reject("pos_decode", i);
            }
            if (!d.vary_code.empty() && frag_var_mask != 0u && !scan_idvs_stage(d.vary_code, d.vary_code_hash, false)) {
                if (native_gpu_idvs_ok) native_reject_why = "vary_decode";
                native_gpu_idvs_ok = false;
            }
        }
        if (!pos_saw_st_cvt && !pos_saw_idvs_out) {
            pos_is_canonical = false;
            if (native_gpu_idvs_ok) native_reject_why = "no_pos_out";
            native_gpu_idvs_ok = false;
        }
        static const int s_exec_debug_lvl = []() {
            const char *dbg = std::getenv("PANTHOR_EXEC_DEBUG");
            return dbg ? std::atoi(dbg) : 0;
        }();
        if (s_exec_debug_lvl >= 2 && !d.is_fullscreen) {
            const int dbg_lvl = s_exec_debug_lvl;
            std::fprintf(stderr,
                         "[nterp_gfx] IDVS_ROUTE draw=%zu mode=%s canonical=%d native_ok=%d why=%s "
                         "verts=%u pos_srt=0x%llx(%u) vary_srt=0x%llx(%u) frag_srt=0x%llx(%u)\n",
                         i, (pos_is_canonical || native_gpu_idvs_ok) ? "gpu_idvs" : "cpu_idvs",
                         pos_is_canonical ? 1 : 0, native_gpu_idvs_ok ? 1 : 0, native_reject_why, d.vertex_count,
                         (unsigned long long)d.pos_srt_va, d.pos_srt_count,
                         (unsigned long long)d.vary_srt_va, d.vary_srt_count,
                         (unsigned long long)d.frag_srt_va, d.frag_srt_count);
            if (dbg_lvl >= 3) {
                auto dump_code = [](const char *tag, const std::vector<uint8_t> &code) {
                    for (size_t off = 0; off + 8u <= code.size(); off += 8u) {
                        uint64_t raw = 0;
                        std::memcpy(&raw, code.data() + off, 8u);
                        NterpInsn insn{};
                        if (nterp_decode(raw, 11u, &insn) == NTERP_FAULT_NONE) {
                            std::fprintf(stderr, "    %s[%02zu] %-18s raw=0x%016llx dst=%u srcs=(%u,%u,%u) fau_pg=%u\n",
                                         tag, off / 8u, kNterpOpMeta[insn.opcode].name, (unsigned long long)raw,
                                         insn.dst, insn.src[0], insn.src[1], insn.src[2], insn.fau_page);
                        }
                    }
                };
                dump_code("pos", d.pos_code);
                dump_code("vary", d.vary_code);
            }
        }

        vulkend_graphics_pass_t &p = out->passes[i];
        p.as_nr = as_nr;
        p.has_pre_frame_shader = (frame_dcds_va != 0 && (pre0_mode != 0u || pre1_mode != 0u));
        p.fbd_va = base_va;
        p.width = width;
        p.height = height;
        p.rt_count = rt_count;
        p.sample_count = sample_count;
        p.sample_mask = d.is_fullscreen ? 0xFFFFFFFFu : (d.dcd_flags1 & 0xFFFFu);
        p.alpha_to_coverage = !d.is_fullscreen && (((d.dcd_flags0 >> 22) & 1u) != 0);
        p.alpha_to_one = !d.is_fullscreen && (rt_count > 0u) && d.blends[0].alpha_to_one;
        p.sample_shading_enable = !d.is_fullscreen && (sample_count > 1u) && (((d.dcd_flags0 >> 11) & 1u) != 0);
        p.min_sample_shading = p.sample_shading_enable ? 1.0f : 0.0f;
        p.topology = topo;
        p.line_width = (!d.is_fullscreen &&
                        (topo == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
                         topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP))
                           ? d.prim_size : 1.0f;
        p.provoking_vertex_last = !d.is_fullscreen && !first_provoking_vertex;
        p.primitive_restart_enable = d.is_fullscreen ? false : (((d.prim_flags >> 19) & 1u) != 0);

        if (d.is_fullscreen) {
            p.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            p.cull_mode = VK_CULL_MODE_NONE;
        } else {
            bool front_ccw = ((d.dcd_flags0 >> 16) & 1u) != 0;
            bool cull_front = ((d.dcd_flags0 >> 17) & 1u) != 0;
            bool cull_back = ((d.dcd_flags0 >> 18) & 1u) != 0;
            p.front_face = front_ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
            p.cull_mode = (cull_front ? static_cast<VkCullModeFlags>(VK_CULL_MODE_FRONT_BIT) : 0u) |
                          (cull_back ? static_cast<VkCullModeFlags>(VK_CULL_MODE_BACK_BIT) : 0u);
        }

        p.viewport.x = 0.0f;
        p.viewport.y = 0.0f;
        p.viewport.width = static_cast<float>(width);
        p.viewport.height = static_cast<float>(height);
        p.viewport.minDepth = 0.0f;
        p.viewport.maxDepth = 1.0f;
        const bool want_bounds_clamp = !d.is_fullscreen && (d.ds.depth_clamp_mode == 2u || d.ds.depth_clamp_mode == 3u);
        if (want_bounds_clamp && std::isfinite(d.min_z) && std::isfinite(d.max_z) &&
            d.min_z >= 0.0f && d.min_z <= 1.0f && d.max_z >= 0.0f && d.max_z <= 1.0f &&
            (d.min_z != 0.0f || d.max_z != 0.0f)) {
            p.viewport.minDepth = d.min_z;
            p.viewport.maxDepth = d.max_z;
        }

        p.render_area = base_render_area;
        p.frag_use_bda_tex = frag_use_bda_tex;
        p.vs_use_bda_tex = vs_use_bda_tex;
        for (const auto &td : out->tex_descs[i]) {
            const uint32_t ts = td.slot & 31u;
            if (td.log2_samples > 0u) {
                p.fs_tex_msaa_mask |= (1u << ts);
                p.fs_tex_msaa_log2[ts] = td.log2_samples;
            }
            if (td.is_uint_tex) {
                p.fs_tex_uint_mask |= (1u << ts);
            }
        }
        uint32_t sx0 = std::max(std::min(d.scissor_min_x, width - 1u), min_x);
        uint32_t sy0 = std::max(std::min(d.scissor_min_y, height - 1u), min_y);
        uint32_t sx1 = std::min(std::min(d.scissor_max_x, width - 1u), max_x);
        uint32_t sy1 = std::min(std::min(d.scissor_max_y, height - 1u), max_y);
        if (sx0 <= sx1 && sy0 <= sy1) {
            p.scissor.offset.x = static_cast<int32_t>(sx0);
            p.scissor.offset.y = static_cast<int32_t>(sy0);
            p.scissor.extent.width = sx1 - sx0 + 1u;
            p.scissor.extent.height = sy1 - sy0 + 1u;
        } else {
            p.scissor = base_render_area;
        }

        for (uint32_t rt = 0; rt < rt_count; ++rt) {
            p.rts[rt] = base_rts[rt];
            if (i > 0) {
                p.rts[rt].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
            }
            const MaliBlendDesc &bd = d.blends[rt];
            p.rts[rt].blend_enable = false;
            p.rts[rt].write_mask = bd.write_mask ? bd.write_mask : 0xFu;
            if (bd.mode == 3u) {
                p.rts[rt].write_disable = true;
            } else if (bd.mode == 2u) {
                if (bd.alpha_to_one ||
                    !map_mali_fixed_blend_ch(bd.rgb_fn, false,
                                             &p.rts[rt].color_blend_op,
                                             &p.rts[rt].src_color_factor,
                                             &p.rts[rt].dst_color_factor) ||
                    !map_mali_fixed_blend_ch(bd.alpha_fn, true,
                                             &p.rts[rt].alpha_blend_op,
                                             &p.rts[rt].src_alpha_factor,
                                             &p.rts[rt].dst_alpha_factor)) {
                    return reject("blend_mode", rt, bd.mode);
                }
                p.rts[rt].blend_enable = true;
                for (int k = 0; k < 4; ++k) p.blend_constants[k] = bd.constant;
            }
            if (bd.mode == 0u && bd.has_decoded_shader && !bd.shader_code.empty()) {
                out->blend_codes[i][rt] = bd.shader_code;
                p.rts[rt].blend_shader_code = out->blend_codes[i][rt].data();
                p.rts[rt].blend_shader_bytes = out->blend_codes[i][rt].size();
                p.rts[rt].blend_shader_hash = bd.shader_code_hash
                    ? bd.shader_code_hash
                    : fnv1a_bytes(out->blend_codes[i][rt].data(), out->blend_codes[i][rt].size());
            }
        }

        p.ds = base_ds;
        p.ds.depth_clamp_enable = !d.is_fullscreen && (d.ds.depth_clamp_mode != 0u);
        p.ds.depth_clip_disable = !d.is_fullscreen && !d.ds.depth_cull_enable;
        p.ds.depth_bias_enable = !d.is_fullscreen && d.ds.depth_bias_enable;
        p.ds.depth_bias_constant = d.ds.depth_units;
        p.ds.depth_bias_slope = d.ds.depth_factor;
        p.ds.depth_bias_clamp = d.ds.depth_bias_clamp;
        p.early_fragment_tests = (((d.dcd_flags0 >> 4) & 3u) == 0u);
        if (p.ds.enabled) {
            if (i > 0 || (i == 0 && pre0_mode != 0u && pre1_mode != 0u &&
                          !d.ds.depth_write && !d.ds.stencil_enable)) {
                p.ds.depth_load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
                p.ds.stencil_load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
            }
            p.ds.depth_test_enable = d.ds.depth_test;
            p.ds.depth_write_enable = d.ds.depth_write;
            p.ds.depth_compare_op = map_mali_compare_op(d.ds.depth_func);
            p.ds.stencil_test_enable = d.ds.stencil_enable;
            p.ds.front.compare_op = map_mali_compare_op(d.ds.front_cmp);
            p.ds.front.fail_op = map_mali_stencil_op(d.ds.front_sfail);
            p.ds.front.depth_fail_op = map_mali_stencil_op(d.ds.front_dfail);
            p.ds.front.pass_op = map_mali_stencil_op(d.ds.front_dpass);
            p.ds.front.compare_mask = d.ds.front_vmask;
            p.ds.front.write_mask = d.ds.front_wmask;
            p.ds.front.reference = d.ds.front_ref;
            p.ds.back.compare_op = map_mali_compare_op(d.ds.back_cmp);
            p.ds.back.fail_op = map_mali_stencil_op(d.ds.back_sfail);
            p.ds.back.depth_fail_op = map_mali_stencil_op(d.ds.back_dfail);
            p.ds.back.pass_op = map_mali_stencil_op(d.ds.back_dpass);
            p.ds.back.compare_mask = d.ds.back_vmask;
            p.ds.back.write_mask = d.ds.back_wmask;
            p.ds.back.reference = d.ds.back_ref;
        }

        if (d.is_fullscreen) {
            /* RUN_FULLSCREEN (0x08): synthesize a clip-space fullscreen triangle paired
             * with a canonical pass-through Valhall VS so the host rasterizes every pixel
             * inside the scissor rectangle using the guest Valhall fragment shader. */
            /* Counter-clockwise in Vulkan screen space (+Y down) so gl_FrontFacing is true. */
            const bool emit_v0 = ((frag_var_mask & 1u) != 0u);
            if (emit_v0) {
                const float fw = static_cast<float>(width);
                const float fh = static_cast<float>(height);
                out->host_vbs[i] = {
                    -1.0f, -1.0f, 0.0f, 1.0f,   0.0f,      0.0f,      0.0f, 1.0f,
                    -1.0f,  3.0f, 0.0f, 1.0f,   0.0f,      2.0f * fh, 0.0f, 1.0f,
                     3.0f, -1.0f, 0.0f, 1.0f,   2.0f * fw, 0.0f,      0.0f, 1.0f,
                };
            } else {
                out->host_vbs[i] = {
                    -1.0f, -1.0f, 0.0f, 1.0f,
                    -1.0f,  3.0f, 0.0f, 1.0f,
                     3.0f, -1.0f, 0.0f, 1.0f,
                };
            }
            out->vbinds[i] = vulkend_vertex_binding_t{};
            out->vbinds[i].binding = 0u;
            out->vbinds[i].host_data = out->host_vbs[i].data();
            out->vbinds[i].size_bytes = static_cast<uint32_t>(out->host_vbs[i].size() * sizeof(float));
            out->vbinds[i].stride = emit_v0 ? 32u : 16u;
            out->vbinds[i].input_rate = VK_VERTEX_INPUT_RATE_VERTEX;

            out->vattrs[i].resize(emit_v0 ? 2u : 1u);
            out->vattrs[i][0].location = 0u;
            out->vattrs[i][0].binding = 0u;
            out->vattrs[i][0].format = VK_FORMAT_R32G32B32A32_SFLOAT;
            out->vattrs[i][0].offset = 0u;
            if (emit_v0) {
                out->vattrs[i][1].location = 1u;
                out->vattrs[i][1].binding = 0u;
                out->vattrs[i][1].format = VK_FORMAT_R32G32B32A32_SFLOAT;
                out->vattrs[i][1].offset = 16u;
            }

            p.vertex_bindings = &out->vbinds[i];
            p.vertex_binding_count = 1u;
            p.vertex_attrs = out->vattrs[i].data();
            p.vertex_attr_count = static_cast<uint32_t>(out->vattrs[i].size());

            append_u64(out->vs_codes[i], enc_v11_ld_attr_imm_v4(0u, 0u, 0u));
            append_u64(out->vs_codes[i], enc_v11_st_cvt_v4(0u, 0u, 15u));
            if (emit_v0) {
                append_u64(out->vary_codes[i], enc_v11_ld_attr_imm_v4(0u, 1u, 0u));
                append_u64(out->vary_codes[i], enc_v11_st_cvt_v4(0u, 0u, 15u));
            }
            p.indexed = false;
            p.vertex_count = 3u;
            p.first_vertex = 0u;
            p.instance_count = 1u;
            p.first_instance = 0u;
        } else if (pos_is_canonical || native_gpu_idvs_ok) {
            out->vs_codes[i] = d.pos_code;
            out->vary_codes[i] = (frag_var_mask != 0u) ? d.vary_code : std::vector<uint8_t>{};
            p.vs_code_hash = d.pos_code_hash;
            if (!pos_is_canonical) {
                std::memcpy(out->vs_vary_faus[i].data(), d.vary_fau, sizeof(d.vary_fau));
                p.vs_vary_fau_words = out->vs_vary_faus[i].data();
                p.vs_vary_fau_word_count = d.vary_fau_cnt;
                p.vs_srdt_va = d.pos_srt_va;
                p.vs_srt_table_count = d.pos_srt_va ? (d.pos_srt_count ? d.pos_srt_count : 8u) : 0u;
                p.vs_vary_srdt_va = d.vary_srt_va;
                p.vs_vary_srt_table_count = d.vary_srt_va ? (d.vary_srt_count ? d.vary_srt_count : 8u) : 0u;
                p.idvs_screen_space_pos = true;
                p.idvs_frag_var_f16_mask = frag_var_f16_mask;
                p.idvs_frag_var_mixed_flat_mask = fscan->var_mixed_flat_mask;
                struct VsAttrStats {
                    std::atomic<uint64_t> total{0}, resolved{0}, non_imm{0}, reg_fmt{0}, src_reg{0};
                    std::atomic<uint64_t> srt_fail{0}, fmt_fail{0}, order_fail{0}, freq_fail{0}, conflict{0};
                    ~VsAttrStats() {
                        const char *prof = std::getenv("VULKEND_PROFILE");
                        if (!prof || prof[0] == '0') return;
                        const uint64_t t = total.load(std::memory_order_relaxed);
                        if (t == 0u) return;
                        std::fprintf(stderr,
                            "[nterp:vs_attr] total=%llu resolved=%llu non_imm=%llu reg_fmt=%llu "
                            "src_reg=%llu srt_fail=%llu fmt_fail=%llu order_fail=%llu freq_fail=%llu conflict=%llu\n",
                            (unsigned long long)t,
                            (unsigned long long)resolved.load(std::memory_order_relaxed),
                            (unsigned long long)non_imm.load(std::memory_order_relaxed),
                            (unsigned long long)reg_fmt.load(std::memory_order_relaxed),
                            (unsigned long long)src_reg.load(std::memory_order_relaxed),
                            (unsigned long long)srt_fail.load(std::memory_order_relaxed),
                            (unsigned long long)fmt_fail.load(std::memory_order_relaxed),
                            (unsigned long long)order_fail.load(std::memory_order_relaxed),
                            (unsigned long long)freq_fail.load(std::memory_order_relaxed),
                            (unsigned long long)conflict.load(std::memory_order_relaxed));
                    }
                };
                static VsAttrStats s_vs_attr_stats;
                auto is_native_float_vfmt = [](VkFormat f) -> bool {
                    switch (f) {
                        case VK_FORMAT_R8_UNORM:
                        case VK_FORMAT_R8_SNORM:
                        case VK_FORMAT_R8G8_UNORM:
                        case VK_FORMAT_R8G8_SNORM:
                        case VK_FORMAT_R8G8B8A8_UNORM:
                        case VK_FORMAT_R8G8B8A8_SNORM:
                        case VK_FORMAT_B8G8R8A8_UNORM:
                        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
                        case VK_FORMAT_A2B10G10R10_SNORM_PACK32:
                        case VK_FORMAT_R16_UNORM:
                        case VK_FORMAT_R16_SNORM:
                        case VK_FORMAT_R16_SFLOAT:
                        case VK_FORMAT_R16G16_UNORM:
                        case VK_FORMAT_R16G16_SNORM:
                        case VK_FORMAT_R16G16_SFLOAT:
                        case VK_FORMAT_R16G16B16A16_UNORM:
                        case VK_FORMAT_R16G16B16A16_SNORM:
                        case VK_FORMAT_R16G16B16A16_SFLOAT:
                        case VK_FORMAT_R32_SFLOAT:
                        case VK_FORMAT_R32G32_SFLOAT:
                        case VK_FORMAT_R32G32B32_SFLOAT:
                        case VK_FORMAT_R32G32B32A32_SFLOAT:
                            return true;
                        default:
                            return false;
                    }
                };
                bool resolved_native_attrs = false;
                if (vs_uses_attr) {
                    s_vs_attr_stats.total.fetch_add(1u, std::memory_order_relaxed);
                    bool ok = !vs_has_non_imm_attr && (!vs_pos_attr_sites.empty() || !vs_vary_attr_sites.empty());
                    if (!ok) {
                        s_vs_attr_stats.non_imm.fetch_add(1u, std::memory_order_relaxed);
                    }
                    struct ResolvedAttr {
                        bool present = false;
                        uint64_t base_va = 0u;
                        uint32_t size_bytes = 0u;
                        uint32_t stride = 0u;
                        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
                        VkVertexInputRate rate = VK_VERTEX_INPUT_RATE_VERTEX;
                    };
                    ResolvedAttr locs[16] = {};
                    auto resolve_stage_attrs = [&](uint64_t srt_va, const std::vector<VsAttrSite> &sites) -> bool {
                        if (sites.empty()) return true;
                        if (srt_va == 0u) {
                            s_vs_attr_stats.srt_fail.fetch_add(1u, std::memory_order_relaxed);
                            return false;
                        }
                        for (const auto &as : sites) {
                            if (as.reg_fmt != 2u) {
                                s_vs_attr_stats.reg_fmt.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            const uint8_t s0r = (as.s0 < 0x80u) ? static_cast<uint8_t>(as.s0 & 0x3Fu) : as.s0;
                            const uint8_t s1r = (as.s1 < 0x80u) ? static_cast<uint8_t>(as.s1 & 0x3Fu) : as.s1;
                            if (as.idx >= 16u) {
                                s_vs_attr_stats.srt_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            uint32_t res_w[4] = {};
                            const uint64_t rtd_va = (srt_va & ~0x3FULL) + static_cast<uint64_t>(as.tbl) * 16ULL;
                            if (!vulkend_mem_read(mem, as_nr, rtd_va, res_w, 16u, VULKEND_ACCESS_READ).ok) {
                                s_vs_attr_stats.srt_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            const uint64_t tbl_va = ((static_cast<uint64_t>(res_w[1] & 0xFFFFu) << 32) | res_w[0]);
                            const uint64_t tbl_sz = (static_cast<uint64_t>(res_w[3]) << 32) | res_w[2];
                            if (tbl_va == 0u || (static_cast<uint64_t>(as.idx) + 1ULL) * 32ULL > tbl_sz) {
                                s_vs_attr_stats.srt_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            uint32_t aw[8] = {};
                            if (!vulkend_mem_read(mem, as_nr, tbl_va + static_cast<uint64_t>(as.idx) * 32ULL,
                                                  aw, 32u, VULKEND_ACCESS_READ).ok ||
                                (aw[0] & 0xFu) != 5u) {
                                s_vs_attr_stats.srt_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            const uint32_t fmt22 = (aw[0] >> 10) & 0x3FFFFFu;
                            const uint32_t buf_tbl = aw[1] & 0x3Fu;
                            const uint32_t freq = (aw[1] >> 6) & 3u;
                            const uint32_t div_r = (aw[1] >> 24) & 0x1Fu;
                            const uint32_t div_e = (aw[1] >> 29) & 1u;
                            const int32_t offset = static_cast<int32_t>(aw[2]);
                            const uint32_t buf_idx = aw[3];
                            const uint32_t stride = aw[4];
                            const uint32_t div_d = aw[5];
                            if (freq > 1u || (freq == 1u && (div_r != 0u || div_e != 0u || div_d > 1u))) {
                                s_vs_attr_stats.freq_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            /* Mali IDVS: r60/r62 = gl_VertexIndex, r61 = gl_InstanceIndex (bit 6 = discard).
                             * Per-vertex attributes ignore s1 (instance_id); per-instance attributes ignore s0. */
                            if ((freq == 0u && s0r != 60u && s0r != 62u && s0r != 0xFFu) ||
                                (freq == 1u && s1r != 61u && s1r != 0xFFu)) {
                                static const bool s_diag_va = []() {
                                    const char *e = std::getenv("NTERP_DIAG_VS_ATTR");
                                    return e && e[0] != '0';
                                }();
                                static std::atomic<uint32_t> s_diag_va_cnt{0};
                                if (s_diag_va && s_diag_va_cnt.fetch_add(1u, std::memory_order_relaxed) < 16u) {
                                    std::fprintf(stderr,
                                        "[nterp:diag:vs_attr] src_reg pos_hash=0x%llx vary_hash=0x%llx freq=%u s0=0x%02x(r%u) s1=0x%02x(r%u) tbl=%u idx=%u stride=%u pos_sz=%zu vary_sz=%zu\n",
                                        (unsigned long long)d.pos_code_hash, (unsigned long long)d.vary_code_hash,
                                        freq, as.s0, s0r, as.s1, s1r, as.tbl, as.idx, stride,
                                        d.pos_code.size(), d.vary_code.size());
                                    const auto &code_ref = (&sites == &vs_pos_attr_sites) ? d.pos_code : d.vary_code;
                                    const size_t n_ins = std::min<size_t>(code_ref.size() / 8u, 256u);
                                    for (size_t k = 0u; k < n_ins; ++k) {
                                        uint64_t rw = 0; std::memcpy(&rw, code_ref.data() + k * 8u, 8u);
                                        NterpInsn di{}; nterp_decode(rw, 11u, &di);
                                        const char *dnm = (di.opcode < kNterpTotalSpecs && kNterpOpMeta[di.opcode].name) ? kNterpOpMeta[di.opcode].name : "?";
                                        std::fprintf(stderr, "  [%02zu] %016llx %-18s dst=0x%02x s0=0x%02x s1=0x%02x s2=0x%02x\n",
                                            k, (unsigned long long)rw, dnm, di.dst,
                                            di.num_srcs > 0 ? di.src[0] : 0xFFu,
                                            di.num_srcs > 1 ? di.src[1] : 0xFFu,
                                            di.num_srcs > 2 ? di.src[2] : 0xFFu);
                                    }
                                }
                                s_vs_attr_stats.src_reg.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            const uint32_t rgb_order = fmt22 & 0xFFu;
                            if (rgb_order != 0u && rgb_order != 16u && rgb_order != 240u && rgb_order != 227u) {
                                s_vs_attr_stats.order_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            const uint16_t mali_code = static_cast<uint16_t>((fmt22 >> 12) & 0xFFu);
                            const bool is_srgb = ((fmt22 >> 20) & 1u) != 0;
                            vulkend_format_info_t fi{};
                            if (is_srgb ||
                                vulkend_lookup_mali_format(mali_code, false, &fi) != VULKEND_FAULT_NONE ||
                                !is_native_float_vfmt(fi.vk_format)) {
                                s_vs_attr_stats.fmt_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            uint32_t bres_w[4] = {};
                            const uint64_t brtd_va = (srt_va & ~0x3FULL) + static_cast<uint64_t>(buf_tbl) * 16ULL;
                            if (!vulkend_mem_read(mem, as_nr, brtd_va, bres_w, 16u, VULKEND_ACCESS_READ).ok) {
                                s_vs_attr_stats.srt_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            const uint64_t btbl_va = ((static_cast<uint64_t>(bres_w[1] & 0xFFFFu) << 32) | bres_w[0]);
                            const uint64_t btbl_sz = (static_cast<uint64_t>(bres_w[3]) << 32) | bres_w[2];
                            if (btbl_va == 0u || (static_cast<uint64_t>(buf_idx) + 1ULL) * 32ULL > btbl_sz) {
                                s_vs_attr_stats.srt_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            uint32_t bw[8] = {};
                            if (!vulkend_mem_read(mem, as_nr, btbl_va + static_cast<uint64_t>(buf_idx) * 32ULL,
                                                  bw, 32u, VULKEND_ACCESS_READ).ok) {
                                s_vs_attr_stats.srt_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            const uint32_t btype = bw[0] & 0xFu;
                            const uint64_t buf_sz = static_cast<uint64_t>(bw[1]);
                            const uint64_t buf_va = (static_cast<uint64_t>(bw[3]) << 32) | bw[2];
                            if ((btype != 8u && btype != 9u) || buf_va == 0u || buf_sz == 0u) {
                                s_vs_attr_stats.srt_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            const int64_t signed_va = static_cast<int64_t>(buf_va) + static_cast<int64_t>(offset);
                            if (signed_va <= 0) {
                                s_vs_attr_stats.srt_fail.fetch_add(1u, std::memory_order_relaxed);
                                return false;
                            }
                            const uint64_t base_va = static_cast<uint64_t>(signed_va);
                            const uint64_t rem_bytes = (offset >= 0 && buf_sz > static_cast<uint64_t>(offset))
                                ? (buf_sz - static_cast<uint64_t>(offset))
                                : buf_sz;
                            const uint32_t eff_bytes = static_cast<uint32_t>(
                                std::min<uint64_t>(rem_bytes ? rem_bytes : 4096ULL, 64ULL << 20));
                            const VkVertexInputRate rate =
                                (freq == 1u) ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
                            ResolvedAttr &slot = locs[as.idx];
                            if (slot.present) {
                                if (slot.base_va != base_va || slot.stride != stride ||
                                    slot.vk_fmt != fi.vk_format || slot.rate != rate) {
                                    s_vs_attr_stats.conflict.fetch_add(1u, std::memory_order_relaxed);
                                    return false;
                                }
                            } else {
                                slot.present = true;
                                slot.base_va = base_va;
                                slot.size_bytes = eff_bytes;
                                slot.stride = stride;
                                slot.vk_fmt = fi.vk_format;
                                slot.rate = rate;
                            }
                        }
                        return true;
                    };
                    if (ok &&
                        resolve_stage_attrs(d.pos_srt_va, vs_pos_attr_sites) &&
                        resolve_stage_attrs(d.vary_srt_va ? d.vary_srt_va : d.pos_srt_va, vs_vary_attr_sites)) {
                        out->multi_vbinds[i].clear();
                        out->vattrs[i].clear();
                        for (uint32_t loc = 0u; loc < 16u; ++loc) {
                            if (!locs[loc].present) continue;
                            const uint32_t bi = static_cast<uint32_t>(out->multi_vbinds[i].size());
                            vulkend_vertex_binding_t vb{};
                            vb.binding = bi;
                            vb.guest_va = locs[loc].base_va;
                            vb.size_bytes = locs[loc].size_bytes;
                            vb.stride = locs[loc].stride;
                            vb.input_rate = locs[loc].rate;
                            out->multi_vbinds[i].push_back(vb);
                            vulkend_vertex_attr_t va{};
                            va.location = loc;
                            va.binding = bi;
                            va.format = locs[loc].vk_fmt;
                            va.offset = 0u;
                            out->vattrs[i].push_back(va);
                        }
                        if (!out->multi_vbinds[i].empty()) {
                            p.vertex_bindings = out->multi_vbinds[i].data();
                            p.vertex_binding_count = static_cast<uint32_t>(out->multi_vbinds[i].size());
                            p.vertex_attrs = out->vattrs[i].data();
                            p.vertex_attr_count = static_cast<uint32_t>(out->vattrs[i].size());
                            resolved_native_attrs = true;
                            s_vs_attr_stats.resolved.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                }
                p.vs_use_bda_attr = vs_uses_attr && !resolved_native_attrs;
                p.vs_code_va = d.pos_shader_va;
                p.vs_vary_code_va = d.vary_shader_va;
            }
            uint32_t idx_type = (d.prim_flags >> 8) & 3u;
            if (idx_type != 0u && d.index_array_va != 0u) {
                p.indexed = true;
                p.index_buffer_va = d.index_array_va;
                const uint32_t elem_sz = (idx_type == 1u) ? 1u : (idx_type == 2u) ? 2u : 4u;
                const uint32_t min_bytes = (d.first_index + d.vertex_count) * elem_sz;
                p.index_buffer_bytes = (min_bytes > 0u) ? min_bytes : d.index_array_size;
                p.index_type = (idx_type == 1u) ? VK_INDEX_TYPE_UINT8_EXT :
                               (idx_type == 2u) ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
                p.index_count = d.vertex_count;
                p.first_index = d.first_index;
                p.vertex_offset = d.base_vertex;
            } else {
                p.indexed = false;
                p.vertex_count = d.vertex_count;
                p.first_vertex = static_cast<uint32_t>(static_cast<int32_t>(d.first_vertex) + d.base_vertex);
            }
            p.instance_count = d.instance_count;
            p.first_instance = d.base_instance;
        } else {
            /* Live Mali IDVS bridge: evaluate pos_code + vary_code per vertex to stage
             * exact clip-space gl_Position + varyings into a host vertex buffer, paired
             * with a canonical pass-through Valhall VS so valhall2spirv + Lavapipe execute
             * rasterization and the real guest Valhall fragment shader natively. */
            const bool list_topo = (topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST ||
                                    topo == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
                                    topo == VK_PRIMITIVE_TOPOLOGY_POINT_LIST);
            const bool expandable_strip_topo = (topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
                                                topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ||
                                                topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP);
            const uint64_t total_verts64 = static_cast<uint64_t>(d.vertex_count) * static_cast<uint64_t>(d.instance_count);
            if ((d.instance_count > 1u && !list_topo && !expandable_strip_topo) ||
                total_verts64 > 65536ULL || p.primitive_restart_enable) {
                return reject("idvs_limits", d.vertex_count, d.instance_count);
            }
            NterpVulkendAdapter adapter{};
            const uint8_t prep_arch = d.is_idvs2 ? 12u : 11u;
            NterpDecodedShader pos_shader{};
            if (adapter.decode_shader(d.pos_code.data(), d.pos_code.size(), prep_arch, &pos_shader) != 0) {
                return reject("idvs_pos_dec", i);
            }
            NterpDecodedShader vary_shader{};
            bool has_vary = (!d.vary_code.empty() &&
                             adapter.decode_shader(d.vary_code.data(), d.vary_code.size(), prep_arch, &vary_shader) == 0);

            vulkend_dispatch_ctx_t pos_dctx{};
            pos_dctx.as_nr = as_nr;
            pos_dctx.gpu_arch = prep_arch;
            pos_dctx.code = d.pos_code.data();
            pos_dctx.code_bytes = d.pos_code.size();
            pos_dctx.fau_words = d.pos_fau;
            pos_dctx.fau_word_count = d.pos_fau_cnt;
            pos_dctx.srt_va = d.pos_srt_va;
            pos_dctx.mem = mem;

            vulkend_dispatch_ctx_t vary_dctx{};
            vary_dctx.as_nr = as_nr;
            vary_dctx.gpu_arch = 11u;
            vary_dctx.code = d.vary_code.data();
            vary_dctx.code_bytes = d.vary_code.size();
            vary_dctx.fau_words = d.vary_fau;
            vary_dctx.fau_word_count = d.vary_fau_cnt;
            vary_dctx.srt_va = d.vary_srt_va;
            vary_dctx.mem = mem;

            const uint32_t vcount = d.vertex_count;
            const uint32_t idx_type = (d.prim_flags >> 8) & 7u;
            std::vector<uint32_t> indices(vcount);
            if (idx_type == 0u || d.index_array_va == 0u) {
                for (uint32_t vi = 0; vi < vcount; ++vi) {
                    indices[vi] = static_cast<uint32_t>(static_cast<int32_t>(d.first_vertex + vi) + d.base_vertex);
                }
            } else {
                const size_t elem_sz = (idx_type == 1u) ? 1u : (idx_type == 2u) ? 2u : 4u;
                std::vector<uint8_t> raw_idx(static_cast<size_t>(vcount) * elem_sz);
                if (!vulkend_mem_read(mem, as_nr,
                                      d.index_array_va + static_cast<uint64_t>(d.first_index) * elem_sz,
                                      raw_idx.data(), raw_idx.size(), VULKEND_ACCESS_READ).ok) {
                    return reject("idx_read", vcount);
                }
                for (uint32_t vi = 0; vi < vcount; ++vi) {
                    uint32_t v = 0u;
                    if (idx_type == 1u) {
                        v = raw_idx[vi];
                    } else if (idx_type == 2u) {
                        uint16_t v16 = 0u;
                        std::memcpy(&v16, raw_idx.data() + static_cast<size_t>(vi) * 2u, 2u);
                        v = v16;
                    } else {
                        std::memcpy(&v, raw_idx.data() + static_cast<size_t>(vi) * 4u, 4u);
                    }
                    indices[vi] = static_cast<uint32_t>(static_cast<int32_t>(v) + d.base_vertex);
                }
            }

            const uint32_t total_verts = static_cast<uint32_t>(total_verts64);
            constexpr uint32_t kPosStride = 128u;
            constexpr uint32_t kVaryStride = 256u;
            std::vector<uint8_t> pos_buf(static_cast<size_t>(total_verts) * kPosStride, 0u);
            std::vector<uint8_t> vary_buf(has_vary ? static_cast<size_t>(total_verts) * kVaryStride : 0u, 0u);
            NterpGfxStageCtx pos_ctx{};
            pos_ctx.stage = NterpGfxStageCtx::Stage::POSITION;
            pos_ctx.pos_buf = &pos_buf;
            pos_ctx.vary_buf = &vary_buf;
            pos_ctx.vary_stride = kVaryStride;

            for (uint32_t base = 0; base < total_verts; base += 16u) {
                uint32_t lanes = std::min<uint32_t>(16u, total_verts - base);
                NterpWarpState pw{};
                pw.init(pos_shader.arch, 16u);
                pw.active_mask = (lanes == 16u) ? 0xFFFFu : ((1u << lanes) - 1u);
                pw.specials.resource_table_pointer = pos_dctx.srt_va;
                pw.specials.shader_base_va = d.pos_shader_va;
                pw.specials.thread_local_pointer = d.pos_tls;
                pw.specials.tls_stride_bytes = d.pos_tls_stride;
                pw.specials.workgroup_local_pointer = d.pos_wls;
                if (d.is_idvs2) {
                    pw.specials.shader_output = 1ULL;
                }
                if (pos_dctx.fau_words && pos_dctx.fau_word_count > 0) {
                    std::memcpy(pw.fau_uniforms, pos_dctx.fau_words,
                                std::min<uint32_t>(pos_dctx.fau_word_count, kNterpFauWords) * sizeof(uint32_t));
                }
                for (uint32_t l = 0; l < lanes; ++l) {
                    uint32_t gvi = base + l;
                    uint32_t inst = gvi / vcount;
                    uint32_t vi = gvi % vcount;
                    pw.gpr[l][59] = gvi * kPosStride;
                    pw.gpr[l][60] = indices[vi];
                    pw.gpr[l][61] = d.base_instance + inst;
                    pw.gpr[l][62] = vi;
                }
                if (adapter.execute_graphics_warp(&pos_dctx, pos_shader, pw, &pos_ctx) != 0) {
                    return reject("idvs_pos_exec", base);
                }
                if (has_vary) {
                    NterpGfxStageCtx vary_ctx{};
                    vary_ctx.stage = NterpGfxStageCtx::Stage::VARYING;
                    vary_ctx.pos_buf = &pos_buf;
                    vary_ctx.vary_buf = &vary_buf;
                    vary_ctx.vary_stride = kVaryStride;
                    NterpWarpState vw{};
                    vw.init(vary_shader.arch, 16u);
                    vw.active_mask = pw.active_mask;
                    vw.specials.resource_table_pointer = vary_dctx.srt_va;
                    vw.specials.shader_base_va = d.vary_shader_va;
                    vw.specials.thread_local_pointer = d.vary_tls;
                    vw.specials.tls_stride_bytes = d.vary_tls_stride;
                    vw.specials.workgroup_local_pointer = d.vary_wls;
                    if (vary_dctx.fau_words && vary_dctx.fau_word_count > 0) {
                        std::memcpy(vw.fau_uniforms, vary_dctx.fau_words,
                                    std::min<uint32_t>(vary_dctx.fau_word_count, kNterpFauWords) * sizeof(uint32_t));
                    }
                    for (uint32_t l = 0; l < lanes; ++l) {
                        uint32_t gvi = base + l;
                        uint32_t inst = gvi / vcount;
                        uint32_t vi = gvi % vcount;
                        vw.gpr[l][59] = gvi * kVaryStride;
                        vw.gpr[l][60] = indices[vi];
                        vw.gpr[l][61] = d.base_instance + inst;
                        vw.gpr[l][62] = vi;
                    }
                    if (adapter.execute_graphics_warp(&vary_dctx, vary_shader, vw, &vary_ctx) != 0) {
                        return reject("idvs_vary_exec", base);
                    }
                }
            }

            std::vector<uint32_t> active_locs;
            for (uint32_t loc = 0u; loc < 32u; ++loc) {
                if ((frag_var_mask >> loc) & 1u) active_locs.push_back(loc);
            }
            const uint32_t num_vars = static_cast<uint32_t>(active_locs.size());
            const uint32_t has_point_size = (topo == VK_PRIMITIVE_TOPOLOGY_POINT_LIST) ? 1u : 0u;
            const uint32_t floats_per_vert = (1u + num_vars + has_point_size) * 4u;
            out->host_vbs[i].assign(static_cast<size_t>(total_verts) * floats_per_vert, 0.0f);
            std::vector<uint8_t> bad_vert(total_verts, 0u);
            uint32_t bad_vert_count = 0u;
            for (uint32_t vi = 0; vi < total_verts; ++vi) {
                float xyzw[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                std::memcpy(xyzw, pos_buf.data() + static_cast<size_t>(vi) * kPosStride, 16u);
                if (!std::isfinite(xyzw[0]) || !std::isfinite(xyzw[1]) ||
                    !std::isfinite(xyzw[2]) || !std::isfinite(xyzw[3]) || xyzw[3] <= 0.0f) {
                    bad_vert[vi] = 1u;
                    ++bad_vert_count;
                    float *dst = out->host_vbs[i].data() + static_cast<size_t>(vi) * floats_per_vert;
                    dst[0] = 0.0f;
                    dst[1] = 0.0f;
                    dst[2] = -2.0f;
                    dst[3] = 1.0f;
                    continue;
                }
                float w = 1.0f / xyzw[3];
                float ndc_x = (xyzw[0] / static_cast<float>(width)) * 2.0f - 1.0f;
                float ndc_y = (xyzw[1] / static_cast<float>(height)) * 2.0f - 1.0f;
                float *dst = out->host_vbs[i].data() + static_cast<size_t>(vi) * floats_per_vert;
                float z_ndc = xyzw[2];
                if (p.viewport.minDepth != 0.0f || p.viewport.maxDepth != 1.0f) {
                    float dz = p.viewport.maxDepth - p.viewport.minDepth;
                    if (std::fabs(dz) > 1e-7f) {
                        z_ndc = (xyzw[2] - p.viewport.minDepth) / dz;
                    }
                }
                if (!p.ds.depth_clamp_enable && !p.ds.depth_clip_disable) {
                    if (z_ndc < 0.0f && z_ndc >= -1e-3f) z_ndc = 0.0f;
                    else if (z_ndc > 1.0f && z_ndc <= 1.001f) z_ndc = 1.0f;
                }
                dst[0] = ndc_x * w;
                dst[1] = ndc_y * w;
                dst[2] = z_ndc * w;
                dst[3] = w;
                for (uint32_t k = 0u; k < num_vars; ++k) {
                    uint32_t loc = active_locs[k];
                    uint32_t boff = (loc >= 16u) ? ((loc - 16u) * 16u + 8u) : (loc * 16u);
                    if (has_vary) {
                        const size_t base_off = static_cast<size_t>(vi) * kVaryStride + boff;
                        if (((frag_var_f16_mask >> loc) & 1u) != 0u) {
                            if (base_off + 8u <= vary_buf.size()) {
                                for (uint32_t c = 0u; c < 4u; ++c) {
                                    uint16_t h = 0u;
                                    std::memcpy(&h, vary_buf.data() + base_off + c * 2u, 2u);
                                    dst[(1u + k) * 4u + c] = nterp_f16_to_f32(h);
                                }
                            }
                        } else if (base_off + 16u <= vary_buf.size()) {
                            std::memcpy(dst + (1u + k) * 4u, vary_buf.data() + base_off, 16u);
                        }
                    }
                }
                if (has_point_size) {
                    float pt_sz = 1.0f;
                    for (size_t ps_off : {16u, 64u}) {
                        if (static_cast<size_t>(vi) * kPosStride + ps_off + 2u <= pos_buf.size()) {
                            uint16_t ps_f16 = 0u;
                            std::memcpy(&ps_f16, pos_buf.data() + static_cast<size_t>(vi) * kPosStride + ps_off, 2u);
                            if (ps_f16 != 0u) {
                                float ps = nterp_f16_to_f32(ps_f16);
                                if (std::isfinite(ps) && ps > 0.0f) { pt_sz = ps; break; }
                            }
                        }
                    }
                    dst[(1u + num_vars) * 4u + 0u] = pt_sz;
                }
            }
            if (bad_vert_count > 0u && topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST) {
                for (uint32_t t = 0u; t + 2u < total_verts; t += 3u) {
                    if (bad_vert[t] || bad_vert[t + 1u] || bad_vert[t + 2u]) {
                        for (uint32_t c = 0u; c < 3u; ++c) {
                            float *dst = out->host_vbs[i].data() + static_cast<size_t>(t + c) * floats_per_vert;
                            dst[0] = 0.0f;
                            dst[1] = 0.0f;
                            dst[2] = -2.0f;
                            dst[3] = 1.0f;
                        }
                    }
                }
            }

            uint32_t draw_verts = total_verts;
            if (d.instance_count > 1u && expandable_strip_topo) {
                /* Expand per-instance strip/fan primitives into flat list vertices so a single
                 * non-instanced host draw preserves per-instance primitive boundaries and winding. */
                std::vector<float> expanded;
                const auto push_vert = [&](uint32_t src_vi) {
                    const float *vp = out->host_vbs[i].data() + static_cast<size_t>(src_vi) * floats_per_vert;
                    expanded.insert(expanded.end(), vp, vp + floats_per_vert);
                };
                if (topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP && vcount >= 3u) {
                    expanded.reserve(static_cast<size_t>(d.instance_count) * (vcount - 2u) * 3u * floats_per_vert);
                    for (uint32_t inst = 0u; inst < d.instance_count; ++inst) {
                        const uint32_t base = inst * vcount;
                        for (uint32_t k = 0u; k + 2u < vcount; ++k) {
                            if ((k & 1u) == 0u) {
                                push_vert(base + k);
                                push_vert(base + k + 1u);
                                push_vert(base + k + 2u);
                            } else {
                                push_vert(base + k + 1u);
                                push_vert(base + k);
                                push_vert(base + k + 2u);
                            }
                        }
                    }
                    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                } else if (topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN && vcount >= 3u) {
                    expanded.reserve(static_cast<size_t>(d.instance_count) * (vcount - 2u) * 3u * floats_per_vert);
                    for (uint32_t inst = 0u; inst < d.instance_count; ++inst) {
                        const uint32_t base = inst * vcount;
                        for (uint32_t k = 0u; k + 2u < vcount; ++k) {
                            push_vert(base);
                            push_vert(base + k + 1u);
                            push_vert(base + k + 2u);
                        }
                    }
                    p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                } else if (topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP && vcount >= 2u) {
                    expanded.reserve(static_cast<size_t>(d.instance_count) * (vcount - 1u) * 2u * floats_per_vert);
                    for (uint32_t inst = 0u; inst < d.instance_count; ++inst) {
                        const uint32_t base = inst * vcount;
                        for (uint32_t k = 0u; k + 1u < vcount; ++k) {
                            push_vert(base + k);
                            push_vert(base + k + 1u);
                        }
                    }
                    p.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
                }
                draw_verts = static_cast<uint32_t>(expanded.size() / floats_per_vert);
                out->host_vbs[i] = std::move(expanded);
            }

            out->vbinds[i] = vulkend_vertex_binding_t{};
            out->vbinds[i].binding = 0u;
            out->vbinds[i].host_data = out->host_vbs[i].data();
            out->vbinds[i].size_bytes = static_cast<uint32_t>(out->host_vbs[i].size() * sizeof(float));
            out->vbinds[i].stride = floats_per_vert * sizeof(float);
            out->vbinds[i].input_rate = VK_VERTEX_INPUT_RATE_VERTEX;

            out->vattrs[i].resize(1u + num_vars + has_point_size);
            for (uint32_t a = 0u; a < 1u + num_vars + has_point_size; ++a) {
                out->vattrs[i][a].location = a;
                out->vattrs[i][a].binding = 0u;
                out->vattrs[i][a].format = VK_FORMAT_R32G32B32A32_SFLOAT;
                out->vattrs[i][a].offset = a * 16u;
            }
            p.vertex_bindings = &out->vbinds[i];
            p.vertex_binding_count = 1u;
            p.vertex_attrs = out->vattrs[i].data();
            p.vertex_attr_count = static_cast<uint32_t>(out->vattrs[i].size());

            append_u64(out->vs_codes[i], enc_v11_ld_attr_imm_v4(0u, 0u, 0u));
            append_u64(out->vs_codes[i], enc_v11_st_cvt_v4(0u, 0u, has_point_size ? 0u : 15u));
            if (has_point_size) {
                append_u64(out->vs_codes[i], enc_v11_ld_attr_imm_v4(0u, 1u + num_vars, 0u));
                append_u64(out->vs_codes[i], enc_v11_st_cvt_v4(0u, 16u, 15u));
            }
            for (uint32_t k = 0u; k < num_vars; ++k) {
                uint32_t loc = active_locs[k];
                uint32_t boff = (loc >= 16u) ? ((loc - 16u) * 16u + 8u) : (loc * 16u);
                uint8_t fl = (k + 1u == num_vars) ? 15u : 0u;
                append_u64(out->vary_codes[i], enc_v11_ld_attr_imm_v4(0u, 1u + k, 0u));
                append_u64(out->vary_codes[i], enc_v11_st_cvt_v4(0u, boff, fl));
            }
            p.indexed = false;
            p.vertex_count = draw_verts;
            p.first_vertex = 0u;
            p.instance_count = 1u;
            p.first_instance = 0u;
        }

        if (d.frag_code.empty()) {
            static const uint64_t kNopEndShader = 0x7891C00000000000ULL;
            out->fs_codes[i].resize(sizeof(kNopEndShader));
            std::memcpy(out->fs_codes[i].data(), &kNopEndShader, sizeof(kNopEndShader));
        } else {
            out->fs_codes[i] = d.frag_code;
        }
        p.vs_code = out->vs_codes[i].data();
        p.vs_code_bytes = out->vs_codes[i].size();
        if (p.vs_code_hash == 0ULL) {
            p.vs_code_hash = fnv1a_bytes(p.vs_code, p.vs_code_bytes);
        }
        if (!out->vary_codes[i].empty()) {
            p.vs_secondary_code = out->vary_codes[i].data();
            p.vs_secondary_bytes = out->vary_codes[i].size();
            const uint64_t vary_h = ((pos_is_canonical || native_gpu_idvs_ok) && d.vary_code_hash != 0ULL)
                ? d.vary_code_hash
                : fnv1a_bytes(p.vs_secondary_code, p.vs_secondary_bytes);
            p.vs_code_hash ^= vary_h * 1099511628211ULL;
        }
        p.frame_argument = fbd_frame_arg;
        p.fs_code = out->fs_codes[i].data();
        p.fs_code_bytes = out->fs_codes[i].size();
        p.fs_code_hash = (!d.frag_code.empty() && d.frag_code_hash != 0ULL)
            ? d.frag_code_hash
            : fnv1a_bytes(p.fs_code, p.fs_code_bytes);
        for (uint32_t rt = 0u; rt < 8u; ++rt) {
            if (!out->blend_codes[i][rt].empty()) {
                const uint64_t bh = p.rts[rt].blend_shader_hash
                    ? p.rts[rt].blend_shader_hash
                    : fnv1a_bytes(out->blend_codes[i][rt].data(), out->blend_codes[i][rt].size());
                p.fs_code_hash ^= bh * (1099511628211ULL + rt);
            }
        }

        std::memcpy(out->vs_faus[i].data(), d.pos_fau, sizeof(d.pos_fau));
        std::memcpy(out->fs_faus[i].data(), d.frag_fau, sizeof(d.frag_fau));
        p.vs_fau_words = out->vs_faus[i].data();
        p.vs_fau_word_count = d.pos_fau_cnt;
        p.fs_fau_words = out->fs_faus[i].data();
        p.fs_fau_word_count = d.frag_fau_cnt;

        if (!out->tex_descs[i].empty()) {
            p.textures = out->tex_descs[i].data();
            p.texture_count = static_cast<uint32_t>(out->tex_descs[i].size());
            p.samplers = out->samp_descs[i].data();
            p.sampler_count = static_cast<uint32_t>(out->samp_descs[i].size());
        }
        p.occlusion_query_va = d.occlusion_va;
        p.fs_srdt_va = d.frag_srt_va;
        p.fs_srt_table_count = d.frag_srt_va ? (d.frag_srt_count ? d.frag_srt_count : 1u) : 0u;
    }

    if (debug_log >= 2) {
        std::fprintf(stderr, "[nterp_csf_gfx] PREPARE_VULKEND fbd=0x%llx tiler=0x%llx draws=%zu wh=(%u,%u) rts=%u zs=%d\n",
                     static_cast<unsigned long long>(base_va),
                     static_cast<unsigned long long>(tiler_va),
                     n, width, height, rt_count, has_zs_ext ? 1 : 0);
        if (n > 0) {
            const auto &p0 = out->passes[0];
            std::fprintf(stderr, "  p0: vcnt=%u topo=%u cull=%u ff=%u sc=(%d,%d,%u,%u) ds=(en=%d dt=%d dw=%d op=%u clr=%.2f) rt0=(fmt=%u blk=%u swz=0x%x wm=0x%x)\n",
                         p0.vertex_count, (unsigned)p0.topology, p0.cull_mode, (unsigned)p0.front_face,
                         p0.scissor.offset.x, p0.scissor.offset.y, p0.scissor.extent.width, p0.scissor.extent.height,
                         p0.ds.enabled?1:0, p0.ds.depth_test_enable?1:0, p0.ds.depth_write_enable?1:0, (unsigned)p0.ds.depth_compare_op, p0.ds.clear_depth,
                         p0.rts[0].mali_format, (unsigned)p0.rts[0].block_format, p0.rts[0].swizzle, p0.rts[0].write_mask);
            std::fprintf(stderr, "  p0 blend_bytes=%zu mode=%u has_bs=%d vs_bytes=%zu vary_bytes=%zu fs_bytes=%zu\n", p0.rts[0].blend_shader_bytes, draws[0].blends[0].mode, draws[0].blends[0].has_decoded_shader?1:0, p0.vs_code_bytes, p0.vs_secondary_bytes, p0.fs_code_bytes);
            if (debug_log >= 3) {
                std::fprintf(stderr, "  p0 fs_srdt=0x%llx fs_fau_cnt=%u:",
                             (unsigned long long)p0.fs_srdt_va, p0.fs_fau_word_count);
                for (uint32_t fi = 0; fi < std::min<uint32_t>(p0.fs_fau_word_count, 16u); ++fi) {
                    std::fprintf(stderr, " [%u]=0x%x", fi, p0.fs_fau_words[fi]);
                }
                std::fprintf(stderr, "\n");
                for (size_t off = 0; off + 8u <= p0.fs_code_bytes; off += 8u) {
                    uint64_t raw = 0;
                    std::memcpy(&raw, p0.fs_code + off, 8u);
                    NterpInsn insn{};
                    if (nterp_decode(raw, 11u, &insn) == NTERP_FAULT_NONE) {
                        std::fprintf(stderr, "    fs[%02zu] %-18s raw=0x%016llx dst=%u srcs=(%u,%u,%u) fau_pg=%u\n",
                                     off / 8u, kNterpOpMeta[insn.opcode].name, (unsigned long long)raw,
                                     insn.dst, insn.src[0], insn.src[1], insn.src[2], insn.fau_page);
                    }
                }
            }
            if (!out->host_vbs[0].empty()) {
                for (size_t vi = 0; vi < std::min<size_t>(6, p0.vertex_count); ++vi) {
                    size_t stride_f = out->vbinds[0].stride / 4u;
                    const float *vf = out->host_vbs[0].data() + vi * stride_f;
                    std::fprintf(stderr, "  v[%zu] = (%.6g, %.6g, %.9g, %.6g) stride_f=%zu", vi, vf[0], vf[1], vf[2], vf[3], stride_f);
                    if (stride_f >= 8u) std::fprintf(stderr, " var0=(%.6g,%.6g,%.6g,%.6g)", vf[4], vf[5], vf[6], vf[7]);
                    std::fprintf(stderr, "\n");
                }
            }
        }
    }
    return true;
}

bool nterp_csf_gfx_prepare_vulkend_clear_only(struct vulkend_mem *mem,
                                              uint32_t as_nr,
                                              uint64_t fbd_va,
                                              PreparedVulkendGfxPass *out,
                                              bool *out_is_noop,
                                              int debug_log) noexcept {
    if (out_is_noop) *out_is_noop = false;
    if (!mem || !out) return false;
    out->tiler_va = 0u;
    out->has_draws = false;
    out->consume_tiler = false;
    out->passes.clear();
    out->vs_faus.clear();
    out->vs_vary_faus.clear();
    out->fs_faus.clear();
    out->vbinds.clear();
    out->multi_vbinds.clear();

    const uint64_t base_va = fbd_va & ~0x3FULL;
    if (base_va == 0u) return false;
    uint32_t fbp[16] = {};
    if (!vulkend_mem_read(mem, as_nr, base_va, fbp, sizeof(fbp), VULKEND_ACCESS_READ).ok) {
        return false;
    }
    auto reject = [&](const char *why, uint64_t v0 = 0, uint64_t v1 = 0) -> bool {
        if (debug_log >= 1) {
            std::fprintf(stderr, "[nterp_csf_gfx] CLEAR_ONLY_REJECT why=%s v0=0x%llx v1=0x%llx\n",
                         why, static_cast<unsigned long long>(v0), static_cast<unsigned long long>(v1));
        }
        return false;
    };

    const uint32_t width = (fbp[8] & 0xFFFFu) + 1u;
    const uint32_t height = ((fbp[8] >> 16) & 0xFFFFu) + 1u;
    const uint32_t min_x = fbp[9] & 0xFFFFu;
    const uint32_t min_y = (fbp[9] >> 16) & 0xFFFFu;
    uint32_t max_x = fbp[10] & 0xFFFFu;
    uint32_t max_y = (fbp[10] >> 16) & 0xFFFFu;
    if (max_x >= width) max_x = width - 1u;
    if (max_y >= height) max_y = height - 1u;
    if (width == 0u || height == 0u || width > 4096u || height > 4096u ||
        min_x > max_x || min_y > max_y) {
        return reject("dims", (width << 16) | height, (min_x << 16) | max_x);
    }

    const uint32_t sample_count = 1u << (fbp[11] & 7u);
    if (sample_count > 16u || (sample_count & (sample_count - 1u)) != 0u) {
        return reject("msaa", sample_count);
    }
    const uint32_t rt_count = std::min<uint32_t>(((fbp[11] >> 19) & 0xFu) + 1u, 8u);
    const bool has_zs_ext = ((fbp[12] >> 21) & 1u) != 0;
    const uint8_t s_clear = static_cast<uint8_t>(fbp[12] & 0xFFu);
    const float z_clear = u32_to_f32(fbp[13]);
    const bool z_write_en = ((fbp[12] >> 18) & 1u) != 0;
    const bool z_preload_en = ((fbp[12] >> 19) & 1u) != 0;
    const bool s_write_en = ((fbp[12] >> 8) & 1u) != 0;
    const bool s_preload_en = ((fbp[12] >> 9) & 1u) != 0;
    const uint64_t rt_base_va = base_va + 128ULL + (has_zs_ext ? 64ULL : 0ULL);

    vulkend_graphics_pass_t pass{};
    pass.as_nr = as_nr;
    pass.fbd_va = fbd_va;
    pass.width = width;
    pass.height = height;
    pass.sample_count = sample_count;
    pass.clear_only = true;
    pass.render_area = {
        {static_cast<int32_t>(min_x), static_cast<int32_t>(min_y)},
        {max_x - min_x + 1u, max_y - min_y + 1u},
    };

    bool any_clear = false;
    if (has_zs_ext && ((z_write_en && !z_preload_en) || (s_write_en && !s_preload_en))) {
        uint32_t zse[16] = {};
        if (!vulkend_mem_read(mem, as_nr, base_va + 128ULL, zse, sizeof(zse), VULKEND_ACCESS_READ).ok) {
            return false;
        }
        const uint32_t zs_fmt = zse[0] & 0xFu;
        const uint32_t zs_blk_fmt = (zse[0] >> 4) & 0xFu;
        const uint32_t s_fmt = (zse[0] >> 16) & 0xFu;
        const uint32_t s_blk_fmt = (zse[0] >> 20) & 0xFu;
        uint16_t mali_zs = map_zs_fmt_to_mali_format(zs_fmt);
        vulkend_block_format_t vbf = VULKEND_BLOCK_LINEAR;
        const bool stencil_only = (!z_write_en && !z_preload_en && (s_write_en || s_preload_en) &&
                                   (mali_zs == 0u || zs_blk_fmt == 0u));
        if (stencil_only) {
            mali_zs = 93u; /* S8_UINT separate stencil target */
            if (s_blk_fmt != 0u && !map_blk_fmt_to_vulkend(s_blk_fmt, &vbf)) {
                return reject("zs_fmt", s_fmt, s_blk_fmt);
            }
        } else if (mali_zs == 0u || !map_blk_fmt_to_vulkend(zs_blk_fmt, &vbf)) {
            return reject("zs_fmt", zs_fmt, zs_blk_fmt);
        }
        pass.ds.enabled = true;
        pass.ds.mali_format = mali_zs;
        pass.ds.block_format = vbf;
        pass.ds.guest_va = stencil_only
                               ? ((static_cast<uint64_t>(zse[13]) << 32) | zse[12])
                               : ((static_cast<uint64_t>(zse[9]) << 32) | zse[8]);
        pass.ds.row_stride = stencil_only ? zse[14] : zse[10];
        if (vbf == VULKEND_BLOCK_AFBC || vbf == VULKEND_BLOCK_AFBC_TILED) {
            pass.ds.afbc_desc.width = width;
            pass.ds.afbc_desc.height = height;
            pass.ds.afbc_desc.bpp = zs_format_bpp(zs_fmt);
            pass.ds.afbc_desc.sb_size = VULKEND_AFBC_SB_16X16;
            pass.ds.afbc_desc.tiled_headers = (vbf == VULKEND_BLOCK_AFBC_TILED);
            pass.ds.row_stride = zse[11];
        }
        pass.ds.depth_load_op = (z_write_en && !z_preload_en) ? VK_ATTACHMENT_LOAD_OP_CLEAR
                              : (z_preload_en ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        pass.ds.depth_store_op = z_write_en ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        pass.ds.stencil_load_op = (s_write_en && !s_preload_en) ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                : (s_preload_en ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        pass.ds.stencil_store_op = s_write_en ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        pass.ds.clear_depth = z_clear;
        pass.ds.clear_stencil = s_clear;
        any_clear = true;
    }

    uint32_t out_rts = 0u;
    for (uint32_t rt = 0; rt < rt_count; ++rt) {
        uint32_t rtd[16] = {};
        if (!vulkend_mem_read(mem, as_nr, rt_base_va + rt * 64ULL, rtd, sizeof(rtd), VULKEND_ACCESS_READ).ok) {
            return false;
        }
        const uint32_t int_fmt = (rtd[0] >> 26) & 0x3Fu;
        const bool write_en = (rtd[1] & 1u) != 0;
        const uint32_t wb_fmt = (rtd[1] >> 3) & 0x1Fu;
        const uint32_t blk_fmt = (rtd[1] >> 8) & 0xFu;
        const uint32_t wb_msaa = (rtd[1] >> 12) & 3u;
        const bool srgb = ((rtd[1] >> 14) & 1u) != 0;
        const uint32_t swizzle = (rtd[1] >> 16) & 0xFFFu;
        const bool clean_write = ((rtd[1] >> 31) & 1u) != 0;
        if (!write_en || blk_fmt == 0u || !clean_write) {
            continue;
        }
        const bool msaa_layered = (sample_count > 1u && wb_msaa == 3u);
        if (msaa_layered && rtd[11] == 0u) {
            return reject("msaa_rt", 1u, wb_msaa);
        }
        const bool is_raw = (int_fmt == 0u || int_fmt >= 32u || wb_fmt <= 7u);
        const uint16_t mali_fmt = map_wb_fmt_to_mali_format(int_fmt, wb_fmt);
        vulkend_block_format_t vbf = VULKEND_BLOCK_LINEAR;
        if (mali_fmt == 0u || !map_blk_fmt_to_vulkend(blk_fmt, &vbf)) {
            return reject("rt_fmt", wb_fmt, blk_fmt);
        }
        vulkend_color_rt_t &crt = pass.rts[out_rts++];
        crt.mali_format = mali_fmt;
        crt.swizzle = static_cast<uint16_t>(swizzle);
        crt.srgb = srgb;
        crt.block_format = vbf;
        crt.guest_va = (static_cast<uint64_t>(rtd[9]) << 32) | rtd[8];
        const uint32_t bpp = color_format_bpp(wb_fmt, int_fmt);
        const uint32_t raw_rstride = rtd[10] & 0x07FFFFFFu;
        crt.row_stride = raw_rstride ? raw_rstride : (width * bpp);
        crt.msaa_layered = msaa_layered;
        crt.surface_stride = rtd[11];
        if (vbf == VULKEND_BLOCK_AFBC || vbf == VULKEND_BLOCK_AFBC_TILED) {
            crt.afbc_desc.width = width;
            crt.afbc_desc.height = height;
            crt.afbc_desc.bpp = bpp;
            crt.afbc_desc.sb_size = ((rtd[2] >> 2) & 1u) ? VULKEND_AFBC_SB_32X8 : VULKEND_AFBC_SB_16X16;
            crt.afbc_desc.ytr = (rtd[2] & 1u) != 0;
            crt.afbc_desc.split_block = ((rtd[2] >> 1) & 1u) != 0;
            crt.afbc_desc.tiled_headers = (vbf == VULKEND_BLOCK_AFBC_TILED);
            crt.row_stride = rtd[11];
        }
        crt.load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        crt.store_op = VK_ATTACHMENT_STORE_OP_STORE;
        uint32_t clr[4] = {rtd[12], rtd[13], rtd[14], rtd[15]};
        if (is_raw && (wb_fmt == 0u || wb_fmt == 1u || wb_fmt == 3u)) {
            std::memcpy(crt.clear_color, clr, sizeof(crt.clear_color));
        } else {
            const NterpVec4 crgba = decode_rtd_clear_rgba(int_fmt, clr, srgb);
            crt.clear_color[0] = crgba.x;
            crt.clear_color[1] = crgba.y;
            crt.clear_color[2] = crgba.z;
            crt.clear_color[3] = crgba.w;
        }
        any_clear = true;
    }
    pass.rt_count = out_rts;
    if (!any_clear) {
        if (out_is_noop) *out_is_noop = true;
        return true;
    }
    out->passes.push_back(pass);
    return true;
}

ScopedLockstepQuadStride::ScopedLockstepQuadStride(uint32_t stride) noexcept
    : prev_stride_(tl_lockstep_quad_stride) {
    tl_lockstep_quad_stride = (stride > 1u) ? stride : 1u;
}

ScopedLockstepQuadStride::~ScopedLockstepQuadStride() noexcept {
    tl_lockstep_quad_stride = prev_stride_;
}

void nterp_csf_gfx_consume_tiler_queue(uint64_t tiler_va) noexcept {
    std::lock_guard<std::mutex> lk(g_gfx_queue_mu);
    g_gfx_queues.erase(tiler_va);
}

void nterp_csf_gfx_clear_queues() noexcept {
    std::lock_guard<std::mutex> lk(g_gfx_queue_mu);
    g_gfx_queues.clear();
}


void nterp_gfx_shader_cache_stats(uint64_t *out_hits, uint64_t *out_misses) noexcept {
    if (out_hits) *out_hits = tl_gfx_shader_cache.hits;
    if (out_misses) *out_misses = tl_gfx_shader_cache.misses;
}

void nterp_gfx_shader_cache_reset() noexcept {
    for (auto &e : tl_gfx_shader_cache.entries) {
        e = GfxShaderCacheEntry{};
    }
    tl_gfx_shader_cache.tick = 0;
    tl_gfx_shader_cache.hits = 0;
    tl_gfx_shader_cache.misses = 0;
}

size_t nterp_scan_gfx_shader_cached(struct vulkend_mem *mem, uint32_t as_nr, uint64_t shader_va,
                                    std::vector<uint8_t> &out_code, uint64_t *out_hash) noexcept {
    return scan_gfx_shader(mem, as_nr, shader_va, out_code, out_hash);
}

} // namespace nterp

#include "nterp/nterp_vulkend_adapter.h"
#include "nterp/nterp_alu.h"
#include "nterp/nterp_control_flow.h"
#include "nterp/nterp_mem.h"
#include "nterp/nterp_scoreboard.h"
#include "nterp/nterp_softfloat.h"
#include "nterp/nterp_warp.h"
#include "vulkend/vulkend_format_tile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace nterp {

namespace {

static bool str_eq(const char *a, const char *b) noexcept {
    return a && b && std::strcmp(a, b) == 0;
}

static bool str_contains(const char *hay, const char *needle) noexcept {
    return hay && needle && std::strstr(hay, needle) != nullptr;
}

static uint64_t read_u64_le(const uint8_t *p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static float bits_to_f32(uint32_t bits) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
}

static uint32_t f32_to_bits(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4u);
    return bits;
}

static float f16_to_f32(uint16_t h) noexcept {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            float v = static_cast<float>(mant) / 1024.0f * (1.0f / 16384.0f);
            bits = f32_to_bits(sign ? -v : v);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return bits_to_f32(bits);
}

static uint16_t f32_to_f16(float f) noexcept {
    uint32_t bits = f32_to_bits(f);
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -14) {
        if (exp < -24) return sign;
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    return static_cast<uint16_t>(sign | ((exp + 15) << 10) | ((mant + 0x1000u) >> 13));
}

static uint32_t apply_int_swz32(uint32_t v, uint8_t swz, bool is_signed) noexcept {
    switch (swz) {
        case 0: return v;
        case 2: {
            uint16_t h = static_cast<uint16_t>(v & 0xFFFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h)))
                             : static_cast<uint32_t>(h);
        }
        case 3: {
            uint16_t h = static_cast<uint16_t>((v >> 16) & 0xFFFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h)))
                             : static_cast<uint32_t>(h);
        }
        case 4: {
            uint8_t b = static_cast<uint8_t>(v & 0xFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b)))
                             : static_cast<uint32_t>(b);
        }
        case 5: {
            uint8_t b = static_cast<uint8_t>((v >> 8) & 0xFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b)))
                             : static_cast<uint32_t>(b);
        }
        case 6: {
            uint8_t b = static_cast<uint8_t>((v >> 16) & 0xFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b)))
                             : static_cast<uint32_t>(b);
        }
        case 7: {
            uint8_t b = static_cast<uint8_t>((v >> 24) & 0xFFu);
            return is_signed ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(b)))
                             : static_cast<uint32_t>(b);
        }
        default: return v;
    }
}

static uint64_t read_src64_widened(const NterpWarpState &warp, uint8_t lane,
                                   uint8_t src_enc, uint8_t fau_page,
                                   uint8_t swz, bool is_signed) noexcept {
    if (swz == 8u) {
        uint32_t v = static_cast<uint32_t>(nterp_read_src64(warp, lane, src_enc, fau_page) & 0xFFFFFFFFULL);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    if (swz == 9u) {
        uint32_t v = static_cast<uint32_t>(nterp_read_src64(warp, lane, src_enc, fau_page) >> 32);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    if (swz >= 2u && swz <= 7u) {
        uint32_t v = apply_int_swz32(nterp_read_src32(warp, lane, src_enc, fau_page), swz, is_signed);
        return is_signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)))
                         : static_cast<uint64_t>(v);
    }
    return nterp_read_src64(warp, lane, src_enc, fau_page);
}

static bool eval_icmp(uint32_t a, uint32_t b, uint8_t cmpf, bool is_signed) noexcept {
    int32_t sa = static_cast<int32_t>(a);
    int32_t sb = static_cast<int32_t>(b);
    switch (cmpf & 7u) {
        case 0: return a == b;
        case 1: return is_signed ? (sa > sb) : (a > b);
        case 2: return is_signed ? (sa >= sb) : (a >= b);
        case 3: return a != b;
        case 4: return is_signed ? (sa < sb) : (a < b);
        case 5: return is_signed ? (sa <= sb) : (a <= b);
        case 6: return a != b;
        case 7: return true;
        default: return false;
    }
}

static bool eval_fcmp(uint32_t a_bits, uint32_t b_bits, uint8_t cmpf) noexcept {
    float a = bits_to_f32(a_bits);
    float b = bits_to_f32(b_bits);
    switch (cmpf & 7u) {
        case 0: return a == b;
        case 1: return a > b;
        case 2: return a >= b;
        case 3: return a != b;
        case 4: return a < b;
        case 5: return a <= b;
        case 6: return (a == b) || (a < b) || (a > b); /* ordered */
        case 7: return std::isnan(a) || std::isnan(b); /* unordered */
        default: return false;
    }
}

static size_t mem_width_bytes(const char *variant) noexcept {
    if (!variant || !variant[0]) return 4u;
    if (str_contains(variant, "i128") || str_contains(variant, "128")) return 16u;
    if (str_contains(variant, "i96") || str_contains(variant, "96")) return 12u;
    if (str_contains(variant, "i64") || str_contains(variant, "64")) return 8u;
    if (str_contains(variant, "i48") || str_contains(variant, "48")) return 6u;
    if (str_contains(variant, "i32") || str_contains(variant, "32")) return 4u;
    if (str_contains(variant, "i24") || str_contains(variant, "24")) return 3u;
    if (str_contains(variant, "i16") || str_contains(variant, "16")) return 2u;
    if (str_contains(variant, "i8") || str_contains(variant, "8")) return 1u;
    return 4u;
}

struct SrtCache {
    static constexpr size_t kCap = 16u;
    uint32_t keys[kCap];
    uint64_t vals[kCap];
    uint8_t  valid[kCap];
    SrtCache() noexcept { std::memset(valid, 0, sizeof(valid)); }
};

static uint64_t resolve_srt_buffer_va(const vulkend_dispatch_ctx_t *dispatch,
                                      SrtCache *cache,
                                      uint32_t table_idx, uint32_t entry_idx) noexcept {
    uint32_t key = (table_idx << 16) | (entry_idx & 0xFFFFu);
    size_t slot = (table_idx * 7u + entry_idx) & (SrtCache::kCap - 1u);
    if (cache && cache->valid[slot] && cache->keys[slot] == key) {
        return cache->vals[slot];
    }
    uint64_t res = 0;
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0) {
        if (dispatch && entry_idx < dispatch->ssbo_count) {
            res = dispatch->ssbo_vas[entry_idx];
        }
    } else {
        /* Mali CSF v10+ Resource Table Descriptor: 16 bytes (Address in bits [55:0]),
         * Buffer Descriptor: 32 bytes (Type/flags in word 0, Size in word 1, Address in words 2..3).
         * Table 62 (0x3E) is a 1-level direct RTD lookup; tables 0..59 are 2-level. */
        uint64_t rtd = 0;
        uint32_t rtd_idx = (table_idx == 62u) ? entry_idx : table_idx;
        uint64_t rtd_va = (dispatch->srt_va & ~0x3FULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
        vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va, &rtd, 8u, VULKEND_ACCESS_READ);
        if (!st.ok || rtd == 0) {
            if (entry_idx < dispatch->ssbo_count) res = dispatch->ssbo_vas[entry_idx];
        } else if (table_idx == 62u) {
            res = rtd & 0x0000FFFFFFFFFFFFULL;
        } else {
            uint64_t table_va = rtd & 0x0000FFFFFFFFFFFFULL;
            uint32_t desc[4] = {};
            uint64_t entry_va = table_va + static_cast<uint64_t>(entry_idx) * 32ULL;
            st = vulkend_mem_read(dispatch->mem, dispatch->as_nr, entry_va, desc, 16u, VULKEND_ACCESS_READ);
            if (st.ok) {
                res = (static_cast<uint64_t>(desc[3]) << 32) | static_cast<uint64_t>(desc[2]);
            }
        }
    }
    if (cache) {
        cache->keys[slot] = key;
        cache->vals[slot] = res;
        cache->valid[slot] = 1u;
    }
    return res;
}

static uint32_t clump_format_bpp(uint32_t clump_fmt) noexcept {
    switch (clump_fmt) {
        case 0: return 1u;  /* RAW8 */
        case 1: return 2u;  /* RAW16 */
        case 2: return 4u;  /* RAW32 */
        case 3: return 8u;  /* RAW64 */
        case 4: return 16u; /* RAW128 */
        case 8: return 3u;  /* RAW24 */
        case 9: return 6u;  /* RAW48 */
        case 10: return 12u; /* RAW96 */
        default: return 4u;
    }
}

static uint32_t morton_16x16_idx(uint32_t lx, uint32_t ly) noexcept {
    lx &= 15u;
    ly &= 15u;
    uint32_t yx = ly ^ lx;
    return ((ly & 1u) << 0) | ((yx & 1u) << 1) |
           ((ly & 2u) << 1) | ((yx & 2u) << 2) |
           ((ly & 4u) << 2) | ((yx & 4u) << 3) |
           ((ly & 8u) << 3) | ((yx & 8u) << 4);
}

static uint32_t apply_v2i16_swz(uint32_t v, uint8_t swz) noexcept {
    uint16_t h0 = static_cast<uint16_t>(v & 0xFFFFu);
    uint16_t h1 = static_cast<uint16_t>((v >> 16) & 0xFFFFu);
    switch (swz & 3u) {
        case 0: return (static_cast<uint32_t>(h0) << 16) | h0; /* h00 */
        case 1: return (static_cast<uint32_t>(h0) << 16) | h1; /* h10 */
        case 2: return v; /* h01 (identity) */
        case 3: return (static_cast<uint32_t>(h1) << 16) | h1; /* h11 */
        default: return v;
    }
}

static uint32_t clper_inactive_val(uint8_t mode) noexcept {
    switch (mode & 0xFu) {
        case 0: return 0u;
        case 1: return 0xFFFFFFFFu;
        case 2: return 1u;
        case 3: return 0x00010001u;
        case 4: return 0x80000000u;
        case 5: return 0x7FFFFFFFu;
        case 10: return 0x3F800000u;
        case 12: return 0xFF800000u;
        case 13: return 0x7F800000u;
        default: return 0u;
    }
}

static uint32_t quantize_unorm(float f, uint32_t bits) noexcept {
    uint32_t max_v = (1u << bits) - 1u;
    if (!(f > 0.0f)) return 0u;
    if (f >= 1.0f) return max_v;
    return static_cast<uint32_t>(f * static_cast<float>(max_v) + 0.5f);
}

static int32_t quantize_snorm(float f, uint32_t bits) noexcept {
    int32_t max_v = static_cast<int32_t>((1u << (bits - 1u)) - 1u);
    if (f <= -1.0f) return -max_v;
    if (f >= 1.0f) return max_v;
    return static_cast<int32_t>(f * static_cast<float>(max_v) + (f >= 0.0f ? 0.5f : -0.5f));
}

static float unorm_to_f32(uint32_t v, uint32_t bits) noexcept {
    uint32_t max_v = (1u << bits) - 1u;
    return static_cast<float>(v & max_v) / static_cast<float>(max_v);
}

static float snorm_to_f32(int32_t v, uint32_t bits) noexcept {
    int32_t max_v = static_cast<int32_t>((1u << (bits - 1u)) - 1u);
    float f = static_cast<float>(v) / static_cast<float>(max_v);
    if (f < -1.0f) f = -1.0f;
    if (f > 1.0f) f = 1.0f;
    return f;
}

/**
 * Decodes a pixel from raw memory bytes into 4 logical RGBA 32-bit values
 * (float bits for UNORM/SNORM/SFLOAT formats, or uint32/int32 for integer formats),
 * applying the 12-bit Mali channel swizzle encoded in fmt22[11:0].
 */
struct MaliFmtLutEntry {
    bool known = false;
    vulkend_format_info_t fi{};
};

static const MaliFmtLutEntry *get_mali_fmt_lut() noexcept {
    static MaliFmtLutEntry lut[256];
    static bool inited = false;
    if (!inited) {
        for (uint16_t c = 0; c < 256u; ++c) {
            lut[c].known = (vulkend_lookup_mali_format(c, false, &lut[c].fi) == VULKEND_FAULT_NONE);
        }
        inited = true;
    }
    return lut;
}

static void unpack_mali_pixel(uint32_t fmt22, const uint8_t *in_buf, uint32_t bpp,
                              uint32_t out_rgba[4], bool *out_is_float) noexcept {
    uint32_t code = (fmt22 >> 12) & 0xFFu;
    const MaliFmtLutEntry &fe = get_mali_fmt_lut()[code];
    const vulkend_format_info_t &fi = fe.fi;
    bool known = fe.known;

    uint32_t raw_ch[4] = {0u, 0u, 0u, 0x3F800000u};
    bool is_float = true;

    if (!known) {
        is_float = false;
        uint32_t nwords = std::min<uint32_t>(4u, (bpp + 3u) / 4u);
        for (uint32_t r = 0; r < nwords; ++r) {
            uint32_t w = 0;
            size_t chunk = std::min<size_t>(4u, bpp - r * 4u);
            std::memcpy(&w, in_buf + r * 4u, chunk);
            raw_ch[r] = w;
        }
    } else {
        switch (fi.vk_format) {
            case VK_FORMAT_R8_UNORM:
            case VK_FORMAT_R8G8_UNORM:
            case VK_FORMAT_R8G8B8_UNORM:
            case VK_FORMAT_R8G8B8A8_UNORM: {
                uint32_t nc = fi.bytes_per_block;
                for (uint32_t c = 0; c < nc && c < 4u; ++c)
                    raw_ch[c] = f32_to_bits(unorm_to_f32(in_buf[c], 8u));
                break;
            }
            case VK_FORMAT_R8_SNORM:
            case VK_FORMAT_R8G8_SNORM:
            case VK_FORMAT_R8G8B8_SNORM:
            case VK_FORMAT_R8G8B8A8_SNORM: {
                uint32_t nc = fi.bytes_per_block;
                for (uint32_t c = 0; c < nc && c < 4u; ++c)
                    raw_ch[c] = f32_to_bits(snorm_to_f32(static_cast<int8_t>(in_buf[c]), 8u));
                break;
            }
            case VK_FORMAT_R8_UINT:
            case VK_FORMAT_R8G8_UINT:
            case VK_FORMAT_R8G8B8_UINT:
            case VK_FORMAT_R8G8B8A8_UINT: {
                is_float = false;
                raw_ch[3] = 1u;
                uint32_t nc = fi.bytes_per_block;
                for (uint32_t c = 0; c < nc && c < 4u; ++c) raw_ch[c] = in_buf[c];
                break;
            }
            case VK_FORMAT_R8_SINT:
            case VK_FORMAT_R8G8_SINT:
            case VK_FORMAT_R8G8B8_SINT:
            case VK_FORMAT_R8G8B8A8_SINT: {
                is_float = false;
                raw_ch[3] = 1u;
                uint32_t nc = fi.bytes_per_block;
                for (uint32_t c = 0; c < nc && c < 4u; ++c)
                    raw_ch[c] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(in_buf[c])));
                break;
            }
            case VK_FORMAT_R16_UNORM:
            case VK_FORMAT_R16G16_UNORM:
            case VK_FORMAT_R16G16B16_UNORM:
            case VK_FORMAT_R16G16B16A16_UNORM: {
                uint32_t nc = fi.bytes_per_block / 2u;
                for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                    uint16_t v = 0;
                    std::memcpy(&v, in_buf + c * 2u, 2u);
                    raw_ch[c] = f32_to_bits(unorm_to_f32(v, 16u));
                }
                break;
            }
            case VK_FORMAT_R16_SNORM:
            case VK_FORMAT_R16G16_SNORM:
            case VK_FORMAT_R16G16B16_SNORM:
            case VK_FORMAT_R16G16B16A16_SNORM: {
                uint32_t nc = fi.bytes_per_block / 2u;
                for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                    int16_t v = 0;
                    std::memcpy(&v, in_buf + c * 2u, 2u);
                    raw_ch[c] = f32_to_bits(snorm_to_f32(v, 16u));
                }
                break;
            }
            case VK_FORMAT_R16_UINT:
            case VK_FORMAT_R16G16_UINT:
            case VK_FORMAT_R16G16B16_UINT:
            case VK_FORMAT_R16G16B16A16_UINT: {
                is_float = false;
                raw_ch[3] = 1u;
                uint32_t nc = fi.bytes_per_block / 2u;
                for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                    uint16_t v = 0;
                    std::memcpy(&v, in_buf + c * 2u, 2u);
                    raw_ch[c] = v;
                }
                break;
            }
            case VK_FORMAT_R16_SINT:
            case VK_FORMAT_R16G16_SINT:
            case VK_FORMAT_R16G16B16_SINT:
            case VK_FORMAT_R16G16B16A16_SINT: {
                is_float = false;
                raw_ch[3] = 1u;
                uint32_t nc = fi.bytes_per_block / 2u;
                for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                    int16_t v = 0;
                    std::memcpy(&v, in_buf + c * 2u, 2u);
                    raw_ch[c] = static_cast<uint32_t>(static_cast<int32_t>(v));
                }
                break;
            }
            case VK_FORMAT_R16_SFLOAT:
            case VK_FORMAT_R16G16_SFLOAT:
            case VK_FORMAT_R16G16B16_SFLOAT:
            case VK_FORMAT_R16G16B16A16_SFLOAT: {
                uint32_t nc = fi.bytes_per_block / 2u;
                for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                    uint16_t v = 0;
                    std::memcpy(&v, in_buf + c * 2u, 2u);
                    raw_ch[c] = f32_to_bits(f16_to_f32(v));
                }
                break;
            }
            case VK_FORMAT_R32_SFLOAT:
            case VK_FORMAT_R32G32_SFLOAT:
            case VK_FORMAT_R32G32B32_SFLOAT:
            case VK_FORMAT_R32G32B32A32_SFLOAT: {
                uint32_t nc = fi.bytes_per_block / 4u;
                for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                    std::memcpy(&raw_ch[c], in_buf + c * 4u, 4u);
                }
                break;
            }
            case VK_FORMAT_R32_UINT:
            case VK_FORMAT_R32G32_UINT:
            case VK_FORMAT_R32G32B32_UINT:
            case VK_FORMAT_R32G32B32A32_UINT:
            case VK_FORMAT_R32_SINT:
            case VK_FORMAT_R32G32_SINT:
            case VK_FORMAT_R32G32B32_SINT:
            case VK_FORMAT_R32G32B32A32_SINT: {
                is_float = false;
                raw_ch[3] = 1u;
                uint32_t nc = fi.bytes_per_block / 4u;
                for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                    std::memcpy(&raw_ch[c], in_buf + c * 4u, 4u);
                }
                break;
            }
            case VK_FORMAT_R5G6B5_UNORM_PACK16: {
                uint16_t p = 0;
                std::memcpy(&p, in_buf, 2u);
                raw_ch[0] = f32_to_bits(unorm_to_f32((p >> 0) & 0x1Fu, 5u));
                raw_ch[1] = f32_to_bits(unorm_to_f32((p >> 5) & 0x3Fu, 6u));
                raw_ch[2] = f32_to_bits(unorm_to_f32((p >> 11) & 0x1Fu, 5u));
                raw_ch[3] = 0x3F800000u;
                break;
            }
            case VK_FORMAT_R5G5B5A1_UNORM_PACK16: {
                uint16_t p = 0;
                std::memcpy(&p, in_buf, 2u);
                raw_ch[0] = f32_to_bits(unorm_to_f32((p >> 0) & 0x1Fu, 5u));
                raw_ch[1] = f32_to_bits(unorm_to_f32((p >> 5) & 0x1Fu, 5u));
                raw_ch[2] = f32_to_bits(unorm_to_f32((p >> 10) & 0x1Fu, 5u));
                raw_ch[3] = f32_to_bits(unorm_to_f32((p >> 15) & 0x1u, 1u));
                break;
            }
            case VK_FORMAT_A1R5G5B5_UNORM_PACK16: {
                /* Mali A1_BGR5_UNORM (code 66): bit 0 = A1, bits [5:1] = ch0, [10:6] = ch1, [15:11] = ch2 */
                uint16_t p = 0;
                std::memcpy(&p, in_buf, 2u);
                raw_ch[3] = f32_to_bits(unorm_to_f32((p >> 0) & 0x1u, 1u));
                raw_ch[0] = f32_to_bits(unorm_to_f32((p >> 1) & 0x1Fu, 5u));
                raw_ch[1] = f32_to_bits(unorm_to_f32((p >> 6) & 0x1Fu, 5u));
                raw_ch[2] = f32_to_bits(unorm_to_f32((p >> 11) & 0x1Fu, 5u));
                break;
            }
            case VK_FORMAT_R4G4B4A4_UNORM_PACK16: {
                uint16_t p = 0;
                std::memcpy(&p, in_buf, 2u);
                raw_ch[0] = f32_to_bits(unorm_to_f32((p >> 0) & 0xFu, 4u));
                raw_ch[1] = f32_to_bits(unorm_to_f32((p >> 4) & 0xFu, 4u));
                raw_ch[2] = f32_to_bits(unorm_to_f32((p >> 8) & 0xFu, 4u));
                raw_ch[3] = f32_to_bits(unorm_to_f32((p >> 12) & 0xFu, 4u));
                break;
            }
            case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            case VK_FORMAT_A2R10G10B10_UNORM_PACK32: {
                uint32_t p = 0;
                std::memcpy(&p, in_buf, 4u);
                raw_ch[0] = f32_to_bits(unorm_to_f32((p >> 0) & 0x3FFu, 10u));
                raw_ch[1] = f32_to_bits(unorm_to_f32((p >> 10) & 0x3FFu, 10u));
                raw_ch[2] = f32_to_bits(unorm_to_f32((p >> 20) & 0x3FFu, 10u));
                raw_ch[3] = f32_to_bits(unorm_to_f32((p >> 30) & 0x3u, 2u));
                break;
            }
            case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            case VK_FORMAT_A2R10G10B10_UINT_PACK32: {
                is_float = false;
                uint32_t p = 0;
                std::memcpy(&p, in_buf, 4u);
                raw_ch[0] = (p >> 0) & 0x3FFu;
                raw_ch[1] = (p >> 10) & 0x3FFu;
                raw_ch[2] = (p >> 20) & 0x3FFu;
                raw_ch[3] = (p >> 30) & 0x3u;
                break;
            }
            default: {
                is_float = false;
                uint32_t nwords = std::min<uint32_t>(4u, (bpp + 3u) / 4u);
                for (uint32_t r = 0; r < nwords; ++r) {
                    uint32_t w = 0;
                    size_t chunk = std::min<size_t>(4u, bpp - r * 4u);
                    std::memcpy(&w, in_buf + r * 4u, chunk);
                    raw_ch[r] = w;
                }
                break;
            }
        }
    }

    for (uint32_t c = 0; c < 4u; ++c) out_rgba[c] = raw_ch[c];
    if (out_is_float) *out_is_float = is_float;
}

/**
 * Packs 4 logical RGBA 32-bit register values into raw memory bytes according to
 * the Mali pixel format code and swizzle in fmt22.
 */
static void pack_mali_pixel(uint32_t fmt22, uint32_t reg_fmt, const uint32_t in_rgba[4],
                            uint32_t bpp, uint8_t out_buf[16]) noexcept {
    std::memset(out_buf, 0, 16u);
    uint32_t code = (fmt22 >> 12) & 0xFFu;
    vulkend_format_info_t fi{};
    bool known = (vulkend_lookup_mali_format(static_cast<uint16_t>(code), false, &fi) == VULKEND_FAULT_NONE);

    uint32_t ch[4] = {in_rgba[0], in_rgba[1], in_rgba[2], in_rgba[3]};

    auto as_f32 = [&](uint32_t idx) noexcept -> float {
        if (reg_fmt == 4u) return static_cast<float>(static_cast<int32_t>(ch[idx]));
        if (reg_fmt == 6u) return static_cast<float>(ch[idx]);
        return bits_to_f32(ch[idx]);
    };

    if (!known) {
        uint32_t nregs = std::min<uint32_t>(4u, (bpp + 3u) / 4u);
        for (uint32_t r = 0; r < nregs; ++r) std::memcpy(out_buf + r * 4u, &ch[r], 4u);
        return;
    }

    switch (fi.vk_format) {
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8B8_UNORM:
        case VK_FORMAT_R8G8B8A8_UNORM: {
            uint32_t nc = fi.bytes_per_block;
            for (uint32_t c = 0; c < nc && c < 4u; ++c)
                out_buf[c] = static_cast<uint8_t>(quantize_unorm(as_f32(c), 8u));
            break;
        }
        case VK_FORMAT_R8_SNORM:
        case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R8G8B8_SNORM:
        case VK_FORMAT_R8G8B8A8_SNORM: {
            uint32_t nc = fi.bytes_per_block;
            for (uint32_t c = 0; c < nc && c < 4u; ++c)
                out_buf[c] = static_cast<uint8_t>(static_cast<int8_t>(quantize_snorm(as_f32(c), 8u)));
            break;
        }
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8B8_UINT:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8B8_SINT:
        case VK_FORMAT_R8G8B8A8_SINT: {
            uint32_t nc = fi.bytes_per_block;
            for (uint32_t c = 0; c < nc && c < 4u; ++c)
                out_buf[c] = static_cast<uint8_t>(ch[c] & 0xFFu);
            break;
        }
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16B16_UNORM:
        case VK_FORMAT_R16G16B16A16_UNORM: {
            uint32_t nc = fi.bytes_per_block / 2u;
            for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                uint16_t v = static_cast<uint16_t>(quantize_unorm(as_f32(c), 16u));
                std::memcpy(out_buf + c * 2u, &v, 2u);
            }
            break;
        }
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16B16_SNORM:
        case VK_FORMAT_R16G16B16A16_SNORM: {
            uint32_t nc = fi.bytes_per_block / 2u;
            for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                int16_t v = static_cast<int16_t>(quantize_snorm(as_f32(c), 16u));
                std::memcpy(out_buf + c * 2u, &v, 2u);
            }
            break;
        }
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16B16_UINT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16B16_SINT:
        case VK_FORMAT_R16G16B16A16_SINT: {
            uint32_t nc = fi.bytes_per_block / 2u;
            for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                uint16_t v = static_cast<uint16_t>(ch[c] & 0xFFFFu);
                std::memcpy(out_buf + c * 2u, &v, 2u);
            }
            break;
        }
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R16G16B16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_SFLOAT: {
            uint32_t nc = fi.bytes_per_block / 2u;
            for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                uint16_t v = f32_to_f16(as_f32(c));
                std::memcpy(out_buf + c * 2u, &v, 2u);
            }
            break;
        }
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32B32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32B32_UINT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32_SINT:
        case VK_FORMAT_R32G32B32A32_SINT: {
            uint32_t nc = fi.bytes_per_block / 4u;
            for (uint32_t c = 0; c < nc && c < 4u; ++c) {
                std::memcpy(out_buf + c * 4u, &ch[c], 4u);
            }
            break;
        }
        case VK_FORMAT_R5G6B5_UNORM_PACK16: {
            uint16_t p = static_cast<uint16_t>(
                (quantize_unorm(as_f32(0), 5u) << 0) |
                (quantize_unorm(as_f32(1), 6u) << 5) |
                (quantize_unorm(as_f32(2), 5u) << 11));
            std::memcpy(out_buf, &p, 2u);
            break;
        }
        case VK_FORMAT_R5G5B5A1_UNORM_PACK16: {
            uint16_t p = static_cast<uint16_t>(
                (quantize_unorm(as_f32(0), 5u) << 0) |
                (quantize_unorm(as_f32(1), 5u) << 5) |
                (quantize_unorm(as_f32(2), 5u) << 10) |
                (quantize_unorm(as_f32(3), 1u) << 15));
            std::memcpy(out_buf, &p, 2u);
            break;
        }
        case VK_FORMAT_A1R5G5B5_UNORM_PACK16: {
            uint16_t p = static_cast<uint16_t>(
                (quantize_unorm(as_f32(3), 1u) << 0) |
                (quantize_unorm(as_f32(0), 5u) << 1) |
                (quantize_unorm(as_f32(1), 5u) << 6) |
                (quantize_unorm(as_f32(2), 5u) << 11));
            std::memcpy(out_buf, &p, 2u);
            break;
        }
        case VK_FORMAT_R4G4B4A4_UNORM_PACK16: {
            uint16_t p = static_cast<uint16_t>(
                (quantize_unorm(as_f32(0), 4u) << 0) |
                (quantize_unorm(as_f32(1), 4u) << 4) |
                (quantize_unorm(as_f32(2), 4u) << 8) |
                (quantize_unorm(as_f32(3), 4u) << 12));
            std::memcpy(out_buf, &p, 2u);
            break;
        }
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32: {
            uint32_t p = (quantize_unorm(as_f32(0), 10u) << 0) |
                         (quantize_unorm(as_f32(1), 10u) << 10) |
                         (quantize_unorm(as_f32(2), 10u) << 20) |
                         (quantize_unorm(as_f32(3), 2u) << 30);
            std::memcpy(out_buf, &p, 4u);
            break;
        }
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_A2R10G10B10_UINT_PACK32: {
            uint32_t p = ((ch[0] & 0x3FFu) << 0) |
                         ((ch[1] & 0x3FFu) << 10) |
                         ((ch[2] & 0x3FFu) << 20) |
                         ((ch[3] & 0x3u) << 30);
            std::memcpy(out_buf, &p, 4u);
            break;
        }
        default: {
            uint32_t nregs = std::min<uint32_t>(4u, (bpp + 3u) / 4u);
            for (uint32_t r = 0; r < nregs; ++r) std::memcpy(out_buf + r * 4u, &ch[r], 4u);
            break;
        }
    }
}

struct TexSurfaceInfo {
    uint32_t fmt22 = 0;
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t max_z = 1;
    uint32_t array_size = 1;
    uint32_t levels = 1;
    uint32_t clump_ord = 0;
    uint32_t bpp = 4;
    uint64_t surfaces_va = 0;
    uint64_t plane_ptr = 0;
    uint32_t row_stride = 0;
    uint32_t slice_stride = 0;
    bool is_afbc = false;
    bool afbc_ytr = false;
    bool afbc_tiled_hdr = false;
    uint32_t afbc_sb_size = 0;
    const uint8_t *page0_host = nullptr;
    uint32_t page0_avail = 0;
};

static thread_local uint64_t g_desc_cache_epoch = 1u;

struct TexDescCacheEntry {
    uint64_t epoch = 0;
    const void *mem = nullptr;
    uint64_t srt_va = 0;
    uint32_t tbl = ~0u;
    uint32_t idx = ~0u;
    bool ok = false;
    TexSurfaceInfo info{};
};
static thread_local TexDescCacheEntry g_tex_desc_cache[8192];

static bool read_tex_surface_info_uncached(const vulkend_dispatch_ctx_t *dispatch,
                                           uint32_t tbl, uint32_t idx,
                                           TexSurfaceInfo *out) noexcept;

static bool read_tex_surface_info(const vulkend_dispatch_ctx_t *dispatch,
                                  uint32_t tbl, uint32_t idx,
                                  TexSurfaceInfo *out) noexcept {
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0 || !out) return false;
    size_t slot = static_cast<size_t>((tbl * 131u + idx + (idx >> 1)) & 8191u);
    TexDescCacheEntry &e = g_tex_desc_cache[slot];
    if (e.epoch == g_desc_cache_epoch && e.mem == dispatch->mem &&
        e.srt_va == dispatch->srt_va && e.tbl == tbl && e.idx == idx) {
        if (e.ok) *out = e.info;
        return e.ok;
    }
    bool ok = read_tex_surface_info_uncached(dispatch, tbl, idx, out);
    e.epoch = g_desc_cache_epoch;
    e.mem = dispatch->mem;
    e.srt_va = dispatch->srt_va;
    e.tbl = tbl;
    e.idx = idx;
    e.ok = ok;
    if (ok) e.info = *out;
    return ok;
}

static bool read_tex_surface_info_uncached(const vulkend_dispatch_ctx_t *dispatch,
                                           uint32_t tbl, uint32_t idx,
                                           TexSurfaceInfo *out) noexcept {
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0 || !out) return false;
    uint64_t rtd = 0;
    uint32_t rtd_idx = (tbl == 62u) ? idx : tbl;
    uint64_t rtd_va = (dispatch->srt_va & ~0x3FULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va, &rtd, 8u, VULKEND_ACCESS_READ).ok || rtd == 0) {
        return false;
    }
    uint64_t table_va = rtd & 0x0000FFFFFFFFFFFFULL;
    uint64_t tex_va = (tbl == 62u) ? table_va : (table_va + static_cast<uint64_t>(idx) * 32ULL);
    uint32_t tex[8] = {};
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, tex_va, tex, 32u, VULKEND_ACCESS_READ).ok) {
        return false;
    }
    out->fmt22 = (tex[0] >> 10) & 0x3FFFFFu;
    out->width = (tex[1] & 0xFFFFu) + 1u;
    out->height = ((tex[1] >> 16) & 0xFFFFu) + 1u;
    out->levels = ((tex[2] >> 16) & 0x1Fu) + 1u;
    out->surfaces_va = (static_cast<uint64_t>(tex[5]) << 32) | static_cast<uint64_t>(tex[4]);
    out->array_size = (tex[6] & 0xFFFFu) + 1u;
    uint32_t depth = (tex[7] & 0xFFFFu) + 1u;
    out->max_z = std::max(out->array_size, depth);

    uint32_t plane[8] = {};
    if (out->surfaces_va == 0 ||
        !vulkend_mem_read(dispatch->mem, dispatch->as_nr, out->surfaces_va, plane, 32u, VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint32_t plane_type = (plane[0] >> 4) & 0xFu;
    out->plane_ptr = (static_cast<uint64_t>(plane[3]) << 32) | static_cast<uint64_t>(plane[2]);
    if (plane_type == 6u) { /* AFBC Plane (specs/csf/v10.xml :: AFBC Plane) */
        out->is_afbc = true;
        out->afbc_sb_size = (plane[0] >> 8) & 7u;
        out->afbc_ytr = ((plane[0] >> 16) & 1u) != 0;
        out->afbc_tiled_hdr = ((plane[0] >> 19) & 1u) != 0;
        uint32_t code = (out->fmt22 >> 12) & 0xFFu;
        vulkend_format_info_t fi{};
        if (vulkend_lookup_mali_format(static_cast<uint16_t>(code), false, &fi) == VULKEND_FAULT_NONE && fi.bytes_per_block > 0u) {
            out->bpp = fi.bytes_per_block;
        } else {
            out->bpp = 4u;
        }
        out->row_stride = plane[4];
        out->slice_stride = plane[6];
    } else {
        out->clump_ord = (plane[0] >> 8) & 0xFu;
        uint32_t clump_fmt = (plane[0] >> 24) & 0xFFu;
        out->bpp = clump_format_bpp(clump_fmt);
        out->row_stride = plane[4];
        out->slice_stride = plane[6];
        if (out->plane_ptr != 0) {
            vulkend_page_info_t pi{};
            if (vulkend_mem_check_page(dispatch->mem, dispatch->as_nr, out->plane_ptr,
                                       VULKEND_ACCESS_READ, &pi).ok && pi.valid && pi.host_ptr) {
                uint32_t off = static_cast<uint32_t>(out->plane_ptr & 4095u);
                out->page0_host = static_cast<const uint8_t *>(pi.host_ptr) + off;
                out->page0_avail = 4096u - off;
            }
        }
    }
    return true;
}

static uint64_t calc_texel_va(const vulkend_dispatch_ctx_t *dispatch,
                              const TexSurfaceInfo &si, uint32_t x, uint32_t y, uint32_t z) noexcept {
    if (si.plane_ptr == 0 || x >= si.width || y >= si.height || z >= si.max_z) return 0ULL;
    uint64_t base_ptr = si.plane_ptr;
    uint32_t row_stride = si.row_stride;
    uint32_t slice_stride = si.slice_stride;
    uint32_t clump_ord = si.clump_ord;
    uint32_t bpp = si.bpp;
    uint32_t z_off = z;
    if (z > 0u && si.array_size > 1u && dispatch && dispatch->mem && si.surfaces_va != 0) {
        /* Mali v10 array textures store one 32-byte Generic Plane descriptor per (layer, mip_level). */
        uint64_t layer_plane_va = si.surfaces_va + static_cast<uint64_t>(z) * static_cast<uint64_t>(si.levels) * 32ULL;
        uint32_t plane[8] = {};
        if (vulkend_mem_read(dispatch->mem, dispatch->as_nr, layer_plane_va, plane, 32u, VULKEND_ACCESS_READ).ok) {
            uint64_t lp = (static_cast<uint64_t>(plane[3]) << 32) | static_cast<uint64_t>(plane[2]);
            if (lp != 0) {
                base_ptr = lp;
                clump_ord = (plane[0] >> 8) & 0xFu;
                bpp = clump_format_bpp((plane[0] >> 24) & 0xFFu);
                row_stride = plane[4];
                slice_stride = plane[6];
                z_off = 0u;
            }
        }
    }
    if (clump_ord == 1u) {
        uint32_t tx = x >> 4;
        uint32_t ty = y >> 4;
        uint32_t u_idx = morton_16x16_idx(x & 15u, y & 15u);
        uint32_t t_stride = (row_stride > 0u) ? row_stride : ((si.width + 15u) / 16u) * 256u * bpp;
        return base_ptr + static_cast<uint64_t>(z_off) * slice_stride +
               static_cast<uint64_t>(ty) * t_stride +
               static_cast<uint64_t>(tx) * 256ULL * bpp +
               static_cast<uint64_t>(u_idx) * bpp;
    }
    uint32_t r_stride = (row_stride > 0u) ? row_stride : si.width * bpp;
    return base_ptr + static_cast<uint64_t>(z_off) * slice_stride +
           static_cast<uint64_t>(y) * r_stride +
           static_cast<uint64_t>(x) * bpp;
}

static bool resolve_lea_tex_addr(const vulkend_dispatch_ctx_t *dispatch,
                                 uint32_t tbl, uint32_t idx,
                                 uint32_t x, uint32_t y, uint32_t z,
                                 uint64_t *out_va, uint32_t *out_cvt) noexcept {
    TexSurfaceInfo si{};
    if (!read_tex_surface_info(dispatch, tbl, idx, &si)) return false;
    if (out_cvt) *out_cvt = si.fmt22 | ((si.bpp & 0xFFu) << 24);
    if (out_va) *out_va = calc_texel_va(dispatch, si, x, y, z);
    return true;
}

/**
 * Decodes a Valhall texture handle (from TEX_FETCH / TEX_SINGLE / TEX_GATHER src0)
 * into (table_idx, entry_idx) in the Shader Resource Table.
 */
static void decode_tex_handle(uint64_t handle, bool wide_indices,
                              uint32_t *out_tbl, uint32_t *out_idx) noexcept {
    if (wide_indices) {
        /* Mali Valhall v10+ wide 64-bit handle: hi32 = texture (tbl[31:24], idx[23:0]), lo32 = sampler. */
        uint32_t hi = static_cast<uint32_t>(handle >> 32);
        *out_tbl = (hi >> 24) & 0x3Fu;
        *out_idx = hi & 0xFFFFFFu;
    } else {
        uint32_t lo = static_cast<uint32_t>(handle & 0xFFFFFFFFULL);
        /* Mali Valhall v10+ non-wide 32-bit image handle:
         * bits [31:27] = texture table (5 bits), bits [26:16] = texture index (11 bits);
         * bits [15:11] = sampler table (5 bits), bits [10:0]  = sampler index (11 bits). */
        *out_tbl = (lo >> 27) & 0x1Fu;
        *out_idx = (lo >> 16) & 0x7FFu;
    }
}

struct SamplerInfo {
    uint32_t wrap_s = 9u; /* Clamp to Edge */
    uint32_t wrap_t = 9u;
    uint32_t wrap_r = 9u;
    bool normalized = true;
    bool min_nearest = true;
    bool mag_nearest = true;
    uint32_t border_rgba[4] = {0u, 0u, 0u, 0x3F800000u};
};

struct SamplerDescCacheEntry {
    uint64_t epoch = 0;
    const void *mem = nullptr;
    uint64_t srt_va = 0;
    uint64_t handle = 0;
    bool wide = false;
    bool ok = false;
    SamplerInfo info{};
};
static thread_local SamplerDescCacheEntry g_smp_desc_cache[8192];

static bool read_sampler_info_uncached(const vulkend_dispatch_ctx_t *dispatch,
                                       uint64_t handle, bool wide_indices,
                                       SamplerInfo *out) noexcept;

static bool read_sampler_info(const vulkend_dispatch_ctx_t *dispatch,
                              uint64_t handle, bool wide_indices,
                              SamplerInfo *out) noexcept {
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0 || !out) return false;
    size_t slot = static_cast<size_t>(((handle >> 16) ^ handle ^ (handle >> 1)) & 8191u);
    SamplerDescCacheEntry &e = g_smp_desc_cache[slot];
    if (e.epoch == g_desc_cache_epoch && e.mem == dispatch->mem &&
        e.srt_va == dispatch->srt_va && e.handle == handle && e.wide == wide_indices) {
        if (e.ok) *out = e.info;
        return e.ok;
    }
    bool ok = read_sampler_info_uncached(dispatch, handle, wide_indices, out);
    e.epoch = g_desc_cache_epoch;
    e.mem = dispatch->mem;
    e.srt_va = dispatch->srt_va;
    e.handle = handle;
    e.wide = wide_indices;
    e.ok = ok;
    if (ok) e.info = *out;
    return ok;
}

static bool read_sampler_info_uncached(const vulkend_dispatch_ctx_t *dispatch,
                                       uint64_t handle, bool wide_indices,
                                       SamplerInfo *out) noexcept {
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0 || !out) return false;
    uint32_t tbl = 0, idx = 0;
    if (wide_indices) {
        uint32_t lo = static_cast<uint32_t>(handle & 0xFFFFFFFFULL);
        tbl = (lo >> 24) & 0x3Fu;
        idx = lo & 0xFFFFFFu;
    } else {
        uint32_t lo = static_cast<uint32_t>(handle & 0xFFFFu);
        tbl = (lo >> 11) & 0x1Fu;
        idx = lo & 0x7FFu;
    }
    uint32_t rtd_idx = (tbl == 62u) ? idx : tbl;
    uint64_t rtd_va = (dispatch->srt_va & ~0x3FULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
    uint64_t rtd_entry[2] = {};
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va,
                          rtd_entry, sizeof(rtd_entry), VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint64_t table_va = rtd_entry[0] & 0x0000FFFFFFFFFFFFULL;
    if (table_va == 0) return false;
    uint64_t smp_va = (tbl == 62u) ? table_va : (table_va + static_cast<uint64_t>(idx) * 32ULL);
    uint32_t smp[8] = {};
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, smp_va,
                          smp, sizeof(smp), VULKEND_ACCESS_READ).ok) {
        return false;
    }
    out->wrap_r = (smp[0] >> 8) & 0xFu;
    out->wrap_t = (smp[0] >> 12) & 0xFu;
    out->wrap_s = (smp[0] >> 16) & 0xFu;
    out->normalized = ((smp[0] >> 25) & 1u) != 0;
    out->min_nearest = ((smp[0] >> 27) & 1u) != 0;
    out->mag_nearest = ((smp[0] >> 28) & 1u) != 0;
    out->border_rgba[0] = smp[4];
    out->border_rgba[1] = smp[5];
    out->border_rgba[2] = smp[6];
    out->border_rgba[3] = smp[7];
    return true;
}

static int32_t apply_wrap_coord(int32_t i, uint32_t dim, uint32_t wrap_mode, bool *is_border) noexcept {
    if (dim == 0) return 0;
    int32_t n = static_cast<int32_t>(dim);
    switch (wrap_mode) {
        case 8u: { /* Repeat */
            int32_t m = i % n;
            return (m < 0) ? (m + n) : m;
        }
        case 12u: { /* Mirrored Repeat */
            int32_t period = 2 * n;
            int32_t m = i % period;
            if (m < 0) m += period;
            return (m >= n) ? (period - 1 - m) : m;
        }
        case 11u: /* Clamp to Border */
        case 15u: /* Mirrored Clamp to Border */
            if (wrap_mode == 15u && i < 0) i = -1 - i;
            if (i < 0 || i >= n) {
                if (is_border) *is_border = true;
                return 0;
            }
            return i;
        case 13u: /* Mirrored Clamp to Edge */
            if (i < 0) i = -1 - i;
            return (i >= n) ? (n - 1) : i;
        case 9u: /* Clamp to Edge */
        default:
            if (i < 0) return 0;
            if (i >= n) return n - 1;
            return i;
    }
}

static bool sample_texel_rgba(const vulkend_dispatch_ctx_t *dispatch,
                              const TexSurfaceInfo &si,
                              int32_t ix, int32_t iy, int32_t iz,
                              bool clamp_edge,
                              uint32_t out_rgba[4]) noexcept {
    if (clamp_edge) {
        if (ix < 0) ix = 0;
        if (iy < 0) iy = 0;
        if (iz < 0) iz = 0;
        if (static_cast<uint32_t>(ix) >= si.width) ix = static_cast<int32_t>(si.width - 1u);
        if (static_cast<uint32_t>(iy) >= si.height) iy = static_cast<int32_t>(si.height - 1u);
        if (static_cast<uint32_t>(iz) >= si.max_z) iz = static_cast<int32_t>(si.max_z - 1u);
    } else if (ix < 0 || iy < 0 || iz < 0 ||
               static_cast<uint32_t>(ix) >= si.width ||
               static_cast<uint32_t>(iy) >= si.height ||
               static_cast<uint32_t>(iz) >= si.max_z) {
        out_rgba[0] = out_rgba[1] = out_rgba[2] = 0u;
        out_rgba[3] = 0x3F800000u;
        return true;
    }
    uint8_t buf[16] = {};
    uint32_t bpp = std::min<uint32_t>(si.bpp, 16u);
    if (si.is_afbc && si.plane_ptr != 0 && bpp >= 1u && bpp <= 4u) {
        const uint32_t sb_w = (si.afbc_sb_size == 1u) ? 32u : (si.afbc_sb_size == 2u ? 64u : 16u);
        const uint32_t sb_h = (si.afbc_sb_size == 1u) ? 8u  : (si.afbc_sb_size == 2u ? 4u  : 16u);
        const uint32_t sb_cols = (si.width + sb_w - 1u) / sb_w;
        const uint32_t ux = static_cast<uint32_t>(ix);
        const uint32_t uy = static_cast<uint32_t>(iy);
        const uint32_t sbx = ux / sb_w;
        const uint32_t sby = uy / sb_h;
        uint32_t hidx = 0u;
        if (si.afbc_tiled_hdr) {
            uint32_t tile_cols = (sb_cols + 7u) / 8u;
            hidx = ((sby / 8u) * tile_cols + (sbx / 8u)) * 64u + (sby % 8u) * 8u + (sbx % 8u);
        } else {
            hidx = sby * sb_cols + sbx;
        }
        uint8_t hdr[16] = {};
        if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                              si.plane_ptr + static_cast<uint64_t>(hidx) * 16ULL,
                              hdr, 16u, VULKEND_ACCESS_READ).ok) {
            out_rgba[0] = out_rgba[1] = out_rgba[2] = out_rgba[3] = 0u;
            return false;
        }
        auto get_sub_sz = [&](uint32_t sidx) -> uint32_t {
            uint32_t bit_off = 32u + sidx * 6u;
            uint32_t bo = bit_off / 8u, bi = bit_off % 8u;
            uint32_t v = static_cast<uint32_t>(hdr[bo]) |
                         (bo + 1u < 16u ? (static_cast<uint32_t>(hdr[bo + 1u]) << 8) : 0u);
            return (v >> bi) & 0x3Fu;
        };
        auto inv_ytr = [&](uint8_t px[4]) {
            if (!si.afbc_ytr || bpp < 3u) return;
            uint8_t y = px[0], u = px[1], v = px[2];
            px[0] = static_cast<uint8_t>(y + u);
            px[1] = y;
            px[2] = static_cast<uint8_t>(y + v);
        };
        uint32_t payload_off = 0u;
        std::memcpy(&payload_off, hdr, 4u);
        if (payload_off == 0xFFFFFFFFu) {
            std::memcpy(buf, hdr + 8, bpp);
            inv_ytr(buf);
        } else if (payload_off != 0u) {
            const uint32_t sub_cols = sb_w / 4u;
            const uint32_t lx = ux % sb_w;
            const uint32_t ly = uy % sb_h;
            const uint32_t target_sidx = (ly / 4u) * sub_cols + (lx / 4u);
            uint64_t sub_off = 0ULL;
            for (uint32_t s = 0; s < target_sidx; ++s) {
                uint32_t sz = get_sub_sz(s);
                if (sz == 1u) sub_off += 16ULL * bpp;
                else sub_off += sz;
            }
            uint32_t tsz = get_sub_sz(target_sidx);
            if (tsz == 1u) {
                uint64_t px_va = si.plane_ptr + payload_off + sub_off +
                                 static_cast<uint64_t>((ly % 4u) * 4u + (lx % 4u)) * bpp;
                if (vulkend_mem_read(dispatch->mem, dispatch->as_nr, px_va, buf, bpp, VULKEND_ACCESS_READ).ok) {
                    inv_ytr(buf);
                }
            }
        }
        unpack_mali_pixel(si.fmt22, buf, bpp, out_rgba, nullptr);
        return true;
    }
    uint64_t va = calc_texel_va(dispatch, si, static_cast<uint32_t>(ix),
                                static_cast<uint32_t>(iy),
                                static_cast<uint32_t>(iz));
    if (va == 0) {
        out_rgba[0] = out_rgba[1] = out_rgba[2] = out_rgba[3] = 0u;
        return false;
    }
    if (si.page0_host && va >= si.plane_ptr && (va - si.plane_ptr) + bpp <= si.page0_avail) {
        unpack_mali_pixel(si.fmt22, si.page0_host + (va - si.plane_ptr), bpp, out_rgba, nullptr);
        return true;
    }
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, va, buf, bpp, VULKEND_ACCESS_READ).ok) {
        out_rgba[0] = out_rgba[1] = out_rgba[2] = out_rgba[3] = 0u;
        return false;
    }
    unpack_mali_pixel(si.fmt22, buf, bpp, out_rgba, nullptr);
    return true;
}

static bool exec_tex_op(NterpWarpState &warp,
                        const NterpInsn &insn,
                        const char *op_name,
                        const vulkend_dispatch_ctx_t *dispatch) noexcept {
    const uint8_t nlanes = warp.num_lanes;
    const uint32_t active = warp.active_mask;
    const uint8_t sr_in = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint8_t sr_out = static_cast<uint8_t>((insn.raw >> 16) & 0x3Fu);
    const uint32_t write_mask = static_cast<uint32_t>((insn.raw >> 22) & 0xFu);
    const uint32_t dim = static_cast<uint32_t>((insn.raw >> 28) & 3u);
    const bool array_en = ((insn.raw >> 10) & 1u) != 0;
    const bool wide = ((insn.raw >> 8) & 1u) != 0;
    const bool reg_w32 = ((insn.raw >> 46) & 1u) != 0;
    const bool is_fetch = str_eq(op_name, "TEX_FETCH");
    const bool is_gather = str_eq(op_name, "TEX_GATHER");
    const uint32_t gather_comp = static_cast<uint32_t>((insn.raw >> 14) & 3u);

    const uint32_t active_clamped = (nlanes >= 32u) ? active : (active & ((1u << nlanes) - 1u));
    for (uint32_t bm_l = active_clamped; bm_l != 0u; bm_l &= (bm_l - 1u)) {
        const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm_l));
        uint64_t handle = nterp_read_src64(warp, l, insn.src[0], insn.fau_page);
        uint32_t tbl = 0, idx = 0;
        decode_tex_handle(handle, wide, &tbl, &idx);

        TexSurfaceInfo si{};
        uint32_t out_vals[4] = {0u, 0u, 0u, 0u};
        if (read_tex_surface_info(dispatch, tbl, idx, &si)) {
            if (is_fetch) {
                int32_t x = static_cast<int32_t>(warp.gpr[l][sr_in]);
                int32_t y = (dim >= 1u && sr_in + 1u < 64u) ? static_cast<int32_t>(warp.gpr[l][sr_in + 1u]) : 0;
                int32_t z = 0;
                if ((dim == 2u || array_en)) {
                    uint32_t z_reg = sr_in + ((dim == 0u) ? 1u : 2u);
                    if (z_reg < 64u) z = static_cast<int32_t>(warp.gpr[l][z_reg]);
                }
                sample_texel_rgba(dispatch, si, x, y, z, false, out_vals);
            } else if (is_gather) {
                float u = bits_to_f32(warp.gpr[l][sr_in]);
                float v = (sr_in + 1u < 64u) ? bits_to_f32(warp.gpr[l][sr_in + 1u]) : 0.0f;
                int32_t z = (array_en && sr_in + 2u < 64u) ? static_cast<int32_t>(warp.gpr[l][sr_in + 2u]) : 0;
                int32_t i0 = static_cast<int32_t>(std::floor(u * static_cast<float>(si.width) - 0.5f));
                int32_t j0 = static_cast<int32_t>(std::floor(v * static_cast<float>(si.height) - 0.5f));
                uint32_t t00[4], t10[4], t11[4], t01[4];
                sample_texel_rgba(dispatch, si, i0,     j0,     z, true, t00);
                sample_texel_rgba(dispatch, si, i0 + 1, j0,     z, true, t10);
                sample_texel_rgba(dispatch, si, i0 + 1, j0 + 1, z, true, t11);
                sample_texel_rgba(dispatch, si, i0,     j0 + 1, z, true, t01);
                out_vals[0] = t01[gather_comp];
                out_vals[1] = t11[gather_comp];
                out_vals[2] = t10[gather_comp];
                out_vals[3] = t00[gather_comp];
            } else {
                /* TEX_SINGLE */
                SamplerInfo smp{};
                read_sampler_info(dispatch, handle, wide, &smp);
                float u = bits_to_f32(warp.gpr[l][sr_in]);
                float v = (dim >= 1u && sr_in + 1u < 64u) ? bits_to_f32(warp.gpr[l][sr_in + 1u]) : 0.0f;
                float su = smp.normalized ? (u * static_cast<float>(si.width)) : u;
                float sv = (dim >= 1u) ? (smp.normalized ? (v * static_cast<float>(si.height)) : v) : 0.0f;
                float sw = 0.0f;
                int32_t array_z = 0;
                if (dim == 2u && sr_in + 2u < 64u) {
                    float w = bits_to_f32(warp.gpr[l][sr_in + 2u]);
                    sw = smp.normalized ? (w * static_cast<float>(si.max_z)) : w;
                } else if (array_en) {
                    uint32_t z_reg = sr_in + ((dim == 0u) ? 1u : 2u);
                    if (z_reg < 64u) {
                        array_z = static_cast<int32_t>(std::floor(bits_to_f32(warp.gpr[l][z_reg]) + 0.5f));
                        if (array_z < 0) array_z = 0;
                        if (static_cast<uint32_t>(array_z) >= si.max_z) array_z = static_cast<int32_t>(si.max_z - 1u);
                    }
                }

                auto sample_tap = [&](int32_t tx, int32_t ty, int32_t tz, uint32_t dst[4]) {
                    bool tap_border = false;
                    int32_t wx = apply_wrap_coord(tx, si.width, smp.wrap_s, &tap_border);
                    int32_t wy = (dim >= 1u) ? apply_wrap_coord(ty, si.height, smp.wrap_t, &tap_border) : 0;
                    int32_t wz = (dim == 2u) ? apply_wrap_coord(tz, si.max_z, smp.wrap_r, &tap_border) : array_z;
                    if (tap_border) {
                        for (int c = 0; c < 4; ++c) dst[c] = smp.border_rgba[c];
                    } else {
                        sample_texel_rgba(dispatch, si, wx, wy, wz, true, dst);
                    }
                };

                static int tex_dbg = -1;
                if (tex_dbg < 0) {
                    const char *e = std::getenv("PANTHOR_EXEC_DEBUG");
                    tex_dbg = e ? std::atoi(e) : 0;
                }
                if (tex_dbg >= 3 && l == 0) {
                    std::fprintf(stderr, "[tex_single] dim=%u arr=%d wide=%d tbl=%u idx=%u w=%u h=%u z=%u ord=%u bpp=%u fmt22=0x%x u=%.6f su=%.4f wrap=(%u,%u,%u) norm=%d near=(%d,%d)\n",
                                 dim, array_en ? 1 : 0, wide ? 1 : 0, tbl, idx, si.width, si.height, si.max_z, si.clump_ord, si.bpp, si.fmt22,
                                 u, su, smp.wrap_s, smp.wrap_t, smp.wrap_r, smp.normalized ? 1 : 0, smp.min_nearest ? 1 : 0, smp.mag_nearest ? 1 : 0);
                }
                const bool linear_filter = (!smp.min_nearest || !smp.mag_nearest);
                if (!linear_filter) {
                    int32_t ix = static_cast<int32_t>(std::floor(su));
                    int32_t iy = (dim >= 1u) ? static_cast<int32_t>(std::floor(sv)) : 0;
                    int32_t iz = (dim == 2u) ? static_cast<int32_t>(std::floor(sw)) : array_z;
                    sample_tap(ix, iy, iz, out_vals);
                } else if (dim == 0u) {
                    float fx = su - 0.5f;
                    int32_t x0 = static_cast<int32_t>(std::floor(fx));
                    float ax = fx - static_cast<float>(x0);
                    uint32_t t0[4], t1[4];
                    sample_tap(x0, 0, array_z, t0);
                    sample_tap(x0 + 1, 0, array_z, t1);
                    for (int c = 0; c < 4; ++c) {
                        float r = bits_to_f32(t0[c]) * (1.0f - ax) + bits_to_f32(t1[c]) * ax;
                        out_vals[c] = f32_to_bits(r);
                    }
                } else if (dim == 1u) {
                    float fx = su - 0.5f;
                    float fy = sv - 0.5f;
                    int32_t x0 = static_cast<int32_t>(std::floor(fx));
                    int32_t y0 = static_cast<int32_t>(std::floor(fy));
                    float ax = fx - static_cast<float>(x0);
                    float ay = fy - static_cast<float>(y0);
                    uint32_t t00[4], t10[4], t01[4], t11[4];
                    sample_tap(x0,     y0,     array_z, t00);
                    sample_tap(x0 + 1, y0,     array_z, t10);
                    sample_tap(x0,     y0 + 1, array_z, t01);
                    sample_tap(x0 + 1, y0 + 1, array_z, t11);
                    for (int c = 0; c < 4; ++c) {
                        float top = bits_to_f32(t00[c]) * (1.0f - ax) + bits_to_f32(t10[c]) * ax;
                        float bot = bits_to_f32(t01[c]) * (1.0f - ax) + bits_to_f32(t11[c]) * ax;
                        out_vals[c] = f32_to_bits(top * (1.0f - ay) + bot * ay);
                    }
                } else {
                    float fx = su - 0.5f;
                    float fy = sv - 0.5f;
                    float fz = sw - 0.5f;
                    int32_t x0 = static_cast<int32_t>(std::floor(fx));
                    int32_t y0 = static_cast<int32_t>(std::floor(fy));
                    int32_t z0 = static_cast<int32_t>(std::floor(fz));
                    float ax = fx - static_cast<float>(x0);
                    float ay = fy - static_cast<float>(y0);
                    float az = fz - static_cast<float>(z0);
                    uint32_t t[8][4];
                    for (int dz = 0; dz < 2; ++dz)
                        for (int dy = 0; dy < 2; ++dy)
                            for (int dx = 0; dx < 2; ++dx)
                                sample_tap(x0 + dx, y0 + dy, z0 + dz, t[dz * 4 + dy * 2 + dx]);
                    for (int c = 0; c < 4; ++c) {
                        float c00 = bits_to_f32(t[0][c]) * (1.0f - ax) + bits_to_f32(t[1][c]) * ax;
                        float c10 = bits_to_f32(t[2][c]) * (1.0f - ax) + bits_to_f32(t[3][c]) * ax;
                        float c01 = bits_to_f32(t[4][c]) * (1.0f - ax) + bits_to_f32(t[5][c]) * ax;
                        float c11 = bits_to_f32(t[6][c]) * (1.0f - ax) + bits_to_f32(t[7][c]) * ax;
                        float c0 = c00 * (1.0f - ay) + c10 * ay;
                        float c1 = c01 * (1.0f - ay) + c11 * ay;
                        out_vals[c] = f32_to_bits(c0 * (1.0f - az) + c1 * az);
                    }
                }
            }
        }

        if (reg_w32) {
            uint32_t dst_off = 0u;
            for (uint32_t c = 0; c < 4u; ++c) {
                if (((write_mask >> c) & 1u) != 0u) {
                    if (sr_out + dst_off < 64u) warp.gpr[l][sr_out + dst_off] = out_vals[c];
                    dst_off++;
                }
            }
        } else {
            uint16_t hvals[4] = {};
            uint32_t cnt = 0u;
            for (uint32_t c = 0; c < 4u; ++c) {
                if (((write_mask >> c) & 1u) != 0u) {
                    hvals[cnt++] = f32_to_f16(bits_to_f32(out_vals[c]));
                }
            }
            for (uint32_t r = 0; r * 2u < cnt && sr_out + r < 64u; ++r) {
                uint32_t packed = static_cast<uint32_t>(hvals[r * 2u]) |
                                  ((r * 2u + 1u < cnt) ? (static_cast<uint32_t>(hvals[r * 2u + 1u]) << 16) : 0u);
                warp.gpr[l][sr_out + r] = packed;
            }
        }
    }
    warp.pc += 8u;
    return true;
}

static uint32_t mali_pixel_fmt_bpp(uint32_t fmt22, uint32_t fallback_stride) noexcept {
    uint32_t code = (fmt22 >> 12) & 0xFFu;
    if (code <= 4u) return 1u << code; /* RAW8..RAW128 */
    vulkend_format_info_t fi{};
    if (vulkend_lookup_mali_format(static_cast<uint16_t>(code), false, &fi) == VULKEND_FAULT_NONE &&
        fi.bytes_per_block >= 1u && fi.bytes_per_block <= 16u) {
        return fi.bytes_per_block;
    }
    if (fallback_stride >= 1u && fallback_stride <= 16u) return fallback_stride;
    return 4u;
}

static bool gfx_buf_try_write(NterpGfxStageCtx *gfx_ctx, uint64_t va,
                              const void *data, size_t size) noexcept {
    if (!gfx_ctx) return false;
    std::vector<uint8_t> *buf = nullptr;
    uint64_t off = 0;
    if (va >= kNterpGfxPosBufVaBase && va < kNterpGfxPosBufVaBase + kNterpGfxBufVaRange) {
        buf = gfx_ctx->pos_buf;
        off = va - kNterpGfxPosBufVaBase;
    } else if (va >= kNterpGfxVaryBufVaBase && va < kNterpGfxVaryBufVaBase + kNterpGfxBufVaRange) {
        buf = gfx_ctx->vary_buf;
        off = va - kNterpGfxVaryBufVaBase;
    } else {
        return false;
    }
    if (!buf || off + size > kNterpGfxBufVaRange) return true;
    if (off + size > buf->size()) {
        buf->resize(static_cast<size_t>(off + size), 0u);
    }
    std::memcpy(buf->data() + off, data, size);
    return true;
}

static bool gfx_buf_try_read(const NterpGfxStageCtx *gfx_ctx, uint64_t va,
                             void *out, size_t size) noexcept {
    if (!gfx_ctx) return false;
    const std::vector<uint8_t> *buf = nullptr;
    uint64_t off = 0;
    if (va >= kNterpGfxPosBufVaBase && va < kNterpGfxPosBufVaBase + kNterpGfxBufVaRange) {
        buf = gfx_ctx->pos_buf;
        off = va - kNterpGfxPosBufVaBase;
    } else if (va >= kNterpGfxVaryBufVaBase && va < kNterpGfxVaryBufVaBase + kNterpGfxBufVaRange) {
        buf = gfx_ctx->vary_buf;
        off = va - kNterpGfxVaryBufVaBase;
    } else {
        return false;
    }
    std::memset(out, 0, size);
    if (buf && off < buf->size()) {
        size_t avail = std::min<size_t>(size, buf->size() - static_cast<size_t>(off));
        std::memcpy(out, buf->data() + off, avail);
    }
    return true;
}

static bool resolve_attr_addr(const vulkend_dispatch_ctx_t *dispatch,
                              SrtCache *srt_cache,
                              uint32_t attr_tbl, uint32_t attr_idx,
                              uint32_t vert_idx, uint32_t inst_idx,
                              uint64_t *out_va, uint32_t *out_cvt,
                              uint32_t *out_bpp) noexcept {
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0) return false;
    uint64_t rtd = 0;
    uint32_t rtd_idx = (attr_tbl == 62u) ? attr_idx : attr_tbl;
    uint64_t rtd_va = (dispatch->srt_va & ~0x3FULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va, &rtd, 8u, VULKEND_ACCESS_READ).ok || rtd == 0) {
        return false;
    }
    uint64_t table_va = rtd & 0x0000FFFFFFFFFFFFULL;
    uint64_t attr_va = (attr_tbl == 62u) ? table_va : (table_va + static_cast<uint64_t>(attr_idx) * 32ULL);
    uint32_t attr[8] = {};
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, attr_va, attr, 32u, VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint32_t fmt22 = (attr[0] >> 10) & 0x3FFFFFu;
    uint32_t buf_tbl = attr[1] & 0x3Fu;
    uint32_t freq = (attr[1] >> 6) & 3u;
    int32_t offset = static_cast<int32_t>(attr[2]);
    uint32_t buf_idx = attr[3];
    uint32_t stride = attr[4];
    uint32_t elem_idx = (freq == 1u) ? inst_idx : vert_idx;
    if (freq == 1u) {
        /* Mali non-power-of-two instance divisor: R=(attr[1]>>24)&0x1F, E=(attr[1]>>29)&1, D=attr[5]. */
        uint32_t div_r = (attr[1] >> 24) & 0x1Fu;
        uint32_t div_e = (attr[1] >> 29) & 1u;
        uint32_t div_d = attr[5];
        if (div_d != 0u) {
            uint64_t prod = static_cast<uint64_t>(elem_idx) * static_cast<uint64_t>(div_d);
            elem_idx = static_cast<uint32_t>((prod >> 32) >> div_r);
        } else if (div_r != 0u && div_e == 0u) {
            elem_idx >>= div_r;
        }
    }
    uint64_t buf_va = resolve_srt_buffer_va(dispatch, srt_cache, buf_tbl, buf_idx);
    if (buf_va == 0) return false;
    uint64_t elem_va = static_cast<uint64_t>(
        static_cast<int64_t>(buf_va) + static_cast<int64_t>(offset) +
        static_cast<int64_t>(elem_idx) * static_cast<int64_t>(stride));
    uint32_t bpp = mali_pixel_fmt_bpp(fmt22, stride);
    if (out_va) *out_va = elem_va;
    if (out_cvt) *out_cvt = fmt22 | ((bpp & 0xFFu) << 24);
    if (out_bpp) *out_bpp = bpp;
    return true;
}


enum FastAluOp : uint8_t {
    FALU_FALLBACK = 0,
    FALU_MOV,
    FALU_MOV_IMM,
    FALU_IADD32,
    FALU_ISUB32,
    FALU_IMUL32,
    FALU_LSHIFT32,
    FALU_AND32,
    FALU_OR32,
    FALU_XOR32,
    FALU_ICMP,
    FALU_FADD_F32,
    FALU_FMUL_F32,
    FALU_FMA_F32,
    FALU_CLZ32,
};

static inline uint32_t read_src32_fast(const NterpWarpState &warp, uint8_t lane,
                                       uint8_t src_enc, uint8_t fau_page) noexcept {
    if (src_enc < 0x80u) return warp.gpr[lane][src_enc & 0x3Fu];
    if (src_enc < 0xC0u) return warp.fau_uniforms[((static_cast<uint32_t>(fau_page) & 3u) << 6) | (src_enc & 0x3Fu)];
    return nterp_read_src32(warp, lane, src_enc, fau_page);
}

static inline void write_gpr32_fast(NterpWarpState &warp, uint8_t lane, uint8_t dst_reg,
                                    uint32_t val, uint8_t dest_kind, uint8_t dest_width) noexcept {
    if (dest_kind == NTERP_DEST_FULL32 && dest_width == 3u) {
        warp.gpr[lane][dst_reg] = val;
        return;
    }
    nterp_stage_c_write32(warp, lane, dst_reg, val,
                          static_cast<NterpDestKind>(dest_kind), dest_width);
}

enum FastSpecialOp : uint8_t {
    OPSP_OTHER = 0,
    OPSP_ALU,
    OPSP_NOP,
    OPSP_TEX,
    OPSP_LEA_BUF_IMM,
    OPSP_WMASK,
    OPSP_CLPER,
    OPSP_LD_CVT,
    OPSP_BRANCH,
};

struct OpFastEntry {
    uint8_t is_pure_alu = 0;
    uint8_t is_64 = 0;
    uint8_t is_signed = 0;
    uint8_t cmp_and = 0;
    uint8_t cmp_or = 0;
    uint8_t alu_op = FALU_FALLBACK;
    uint8_t special_op = OPSP_OTHER;
    uint8_t branch_flags = 0;
};

static const OpFastEntry *get_op_fast_table() noexcept {
    static OpFastEntry tbl[kNterpTotalSpecs];
    static bool inited = false;
    if (!inited) {
        for (size_t i = 0; i < kNterpTotalSpecs; ++i) {
            const NterpOpMeta &m = kNterpOpMeta[i];
            OpFastEntry &e = tbl[i];
            const char *nm = m.name ? m.name : "";
            const char *vr = m.variant ? m.variant : "";
            e.is_64 = str_contains(vr, "64") ? 1u : 0u;
            e.is_signed = (str_contains(vr, "s32") || str_contains(vr, "s64") ||
                           str_contains(vr, "s16") || str_contains(vr, "s8")) ? 1u : 0u;
            e.cmp_and = str_contains(nm, "ICMP_AND") ? 1u : 0u;
            e.cmp_or = str_contains(nm, "ICMP_OR") ? 1u : 0u;

            bool special = (m.sem_class >= NTERP_SEM_CONTROL_FLOW ||
                            str_eq(nm, "BARRIER") || str_eq(nm, "WMASK") ||
                            str_eq(nm, "CLPER") || str_eq(nm, "CLPER_OR") ||
                            str_eq(nm, "JUMP") || str_eq(nm, "DISCARD") ||
                            str_eq(nm, "ATEST") || str_eq(nm, "BLEND") ||
                            str_eq(nm, "LD_TILE") || str_eq(nm, "ST_TILE") ||
                            str_eq(nm, "ZS_EMIT") || str_eq(nm, "LD_VAR_SPECIAL") ||
                            str_contains(nm, "TEX") || str_contains(nm, "LEA_") ||
                            str_contains(nm, "LD_") || str_contains(nm, "ST_") ||
                            str_contains(nm, "LOAD") || str_contains(nm, "STORE") ||
                            str_contains(nm, "ATOM") || str_contains(nm, "BRANCH") ||
                            str_contains(nm, "CALL") || str_contains(nm, "RET"));
            e.is_pure_alu = special ? 0u : 1u;
            if (e.is_pure_alu) {
                e.special_op = OPSP_ALU;
            } else if (m.sem_class == NTERP_SEM_NOP) {
                e.special_op = OPSP_NOP;
            } else if (str_eq(nm, "TEX_FETCH") || str_eq(nm, "TEX_SINGLE") || str_eq(nm, "TEX_GATHER")) {
                e.special_op = OPSP_TEX;
            } else if (str_eq(nm, "LEA_BUF_IMM") || str_eq(nm, "LEA_PKA")) {
                e.special_op = OPSP_LEA_BUF_IMM;
            } else if (str_eq(nm, "WMASK")) {
                e.special_op = OPSP_WMASK;
            } else if (str_eq(nm, "CLPER") || str_eq(nm, "CLPER_OR")) {
                e.special_op = OPSP_CLPER;
            } else if (str_eq(nm, "LD_CVT") || str_eq(nm, "ST_CVT")) {
                e.special_op = OPSP_LD_CVT;
            } else if (m.sem_class == NTERP_SEM_CONTROL_FLOW && str_contains(nm, "BRANCH")) {
                e.special_op = OPSP_BRANCH;
                if (str_contains(nm, "BRANCHZ")) e.branch_flags |= 1u;
                else if (str_contains(nm, "BRANCHNZ")) e.branch_flags |= 2u;
                if (str_eq(nm, "BRANCH")) e.branch_flags |= 4u;
            }
            if (e.is_pure_alu && !e.is_64) {
                bool is_v2 = str_contains(vr, "v2") || str_contains(vr, "f16") || str_contains(vr, "i8") || str_contains(vr, "v4");
                if (str_eq(nm, "MOV")) e.alu_op = FALU_MOV;
                else if (str_eq(nm, "MOV_IMM")) e.alu_op = FALU_MOV_IMM;
                else if (!is_v2 && m.sem_class == NTERP_SEM_ALU_INT && str_eq(nm, "IADD")) e.alu_op = FALU_IADD32;
                else if (!is_v2 && m.sem_class == NTERP_SEM_ALU_INT && str_eq(nm, "ISUB")) e.alu_op = FALU_ISUB32;
                else if (!is_v2 && m.sem_class == NTERP_SEM_ALU_INT && str_eq(nm, "IMUL")) e.alu_op = FALU_IMUL32;
                else if (!is_v2 && str_eq(nm, "LSHIFT")) e.alu_op = FALU_LSHIFT32;
                else if (!is_v2 && str_eq(nm, "AND")) e.alu_op = FALU_AND32;
                else if (!is_v2 && str_eq(nm, "OR")) e.alu_op = FALU_OR32;
                else if (!is_v2 && str_eq(nm, "XOR")) e.alu_op = FALU_XOR32;
                else if (str_contains(nm, "ICMP")) e.alu_op = FALU_ICMP;
                else if (!is_v2 && str_eq(nm, "FADD")) e.alu_op = FALU_FADD_F32;
                else if (!is_v2 && str_eq(nm, "FMUL")) e.alu_op = FALU_FMUL_F32;
                else if (!is_v2 && str_eq(nm, "FMA")) e.alu_op = FALU_FMA_F32;
                else if (!is_v2 && str_eq(nm, "CLZ")) e.alu_op = FALU_CLZ32;
            }
        }
        inited = true;
    }
    return tbl;
}

static NterpCfStatus exec_warp_insn(NterpWarpState &warp,
                                    NterpReconvStack &reconv,
                                    NterpScoreboard &sb,
                                    const NterpInsn &insn,
                                    const vulkend_dispatch_ctx_t *dispatch,
                                    SrtCache *srt_cache,
                                    uint64_t code_bytes,
                                    NterpFault *out_fault,
                                    uint64_t *out_fault_va,
                                    NterpGfxStageCtx *gfx_ctx = nullptr) noexcept {
    const NterpOpMeta &meta = kNterpOpMeta[insn.opcode];
    const uint8_t nlanes = warp.num_lanes;
    const uint32_t active = warp.active_mask;
    const uint32_t non_helper = nterp_non_helper_mask(warp);
    const OpFastEntry &op_fast = get_op_fast_table()[insn.opcode];
    switch (op_fast.special_op) {
        case OPSP_ALU:
            goto alu_fast_path;
        case OPSP_NOP:
            warp.pc += 8u;
            return NterpCfStatus::CONTINUE;
        case OPSP_TEX:
            exec_tex_op(warp, insn, meta.name, dispatch);
            return NterpCfStatus::CONTINUE;
        case OPSP_LEA_BUF_IMM:
            goto lea_buf_fast_path;
        case OPSP_WMASK:
            goto wmask_fast_path;
        case OPSP_CLPER:
            goto clper_fast_path;
        case OPSP_LD_CVT:
            goto ld_cvt_fast_path;
        case OPSP_BRANCH: {
            const uint32_t am = (nlanes >= 32u) ? active : (active & ((1u << nlanes) - 1u));
            int32_t raw_off = static_cast<int32_t>(insn.imm32 & 0x07FFFFFFu);
            if (raw_off & 0x04000000) raw_off |= ~0x07FFFFFF;
            bool is_z;
            if (op_fast.branch_flags & 1u) is_z = true;
            else if (op_fast.branch_flags & 2u) is_z = false;
            else is_z = (((insn.raw >> 36) & 1u) != 0);
            int32_t rel_from_pc = (op_fast.branch_flags & 4u) ? (raw_off + 1) : raw_off;
            if (am != 0u && (am & (am - 1u)) == 0u) {
                const uint8_t l = static_cast<uint8_t>(__builtin_ctz(am));
                uint32_t cv = read_src32_fast(warp, l, insn.src[0], insn.fau_page);
                bool take = is_z ? (cv == 0u) : (cv != 0u);
                if (take) {
                    int64_t disp = static_cast<int64_t>(rel_from_pc) * 8LL;
                    if (disp < 0 && static_cast<uint64_t>(-disp) > warp.pc) {
                        if (out_fault) *out_fault = NTERP_FAULT_INSTR_INVALID_PC;
                        return NterpCfStatus::FAULT;
                    }
                    warp.pc = static_cast<uint64_t>(static_cast<int64_t>(warp.pc) + disp);
                } else {
                    warp.pc += 8u;
                }
                return NterpCfStatus::CONTINUE;
            }
            uint32_t cond_vals[kNterpMaxLanes] = {};
            for (uint32_t bm = am; bm != 0u; bm &= (bm - 1u)) {
                const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
                cond_vals[l] = read_src32_fast(warp, l, insn.src[0], insn.fau_page);
            }
            uint64_t target_pc = static_cast<uint64_t>(static_cast<int64_t>(warp.pc) + static_cast<int64_t>(rel_from_pc) * 8LL);
            NterpFault f = NTERP_FAULT_NONE;
            NterpCfStatus cf = nterp_exec_branch(warp, reconv,
                                                 is_z ? NterpBranchMode::BRANCHZ : NterpBranchMode::BRANCHNZ,
                                                 rel_from_pc,
                                                 target_pc > warp.pc ? target_pc : warp.pc + 8u,
                                                 cond_vals, &f);
            if (cf == NterpCfStatus::FAULT && f != NTERP_FAULT_NONE) {
                if (out_fault) *out_fault = f;
                return NterpCfStatus::FAULT;
            }
            return NterpCfStatus::CONTINUE;
        }
        default:
            break;
    }

    if (insn.sem_class == NTERP_SEM_NOP) {
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (insn.sem_class == NTERP_SEM_SYNC || str_eq(meta.name, "BARRIER")) {
        sb.wait(warp, 0xFFu);
        warp.pc += 8u;
        if (str_eq(meta.name, "BARRIER")) {
            return NterpCfStatus::BARRIER_WAIT;
        }
        return NterpCfStatus::CONTINUE;
    }

    if (insn.sem_class == NTERP_SEM_CONTROL_FLOW) {
        if (str_contains(meta.name, "BRANCH")) {
            uint32_t cond_vals[kNterpMaxLanes] = {};
            for (uint8_t l = 0; l < nlanes; ++l) {
                if (((active >> l) & 1u) == 0) continue;
                cond_vals[l] = nterp_read_src32(warp, l, insn.src[0], insn.fau_page);
            }
            int32_t raw_off = static_cast<int32_t>(insn.imm32 & 0x07FFFFFFu);
            if (raw_off & 0x04000000) raw_off |= ~0x07FFFFFF;
            bool is_negated = ((insn.raw >> 36) & 1u) != 0;
            NterpBranchMode bmode = NterpBranchMode::BRANCHNZ;
            if (str_contains(meta.name, "BRANCHZ")) {
                bmode = NterpBranchMode::BRANCHZ;
            } else if (str_contains(meta.name, "BRANCHNZ")) {
                bmode = NterpBranchMode::BRANCHNZ;
            } else {
                bmode = is_negated ? NterpBranchMode::BRANCHZ : NterpBranchMode::BRANCHNZ;
            }
            int32_t rel_from_pc = str_eq(meta.name, "BRANCH") ? (raw_off + 1) : raw_off;
            uint64_t target_pc = static_cast<uint64_t>(static_cast<int64_t>(warp.pc) + static_cast<int64_t>(rel_from_pc) * 8LL);
            NterpFault f = NTERP_FAULT_NONE;
            NterpCfStatus cf = nterp_exec_branch(warp, reconv, bmode, rel_from_pc,
                                                 target_pc > warp.pc ? target_pc : warp.pc + 8u,
                                                 cond_vals, &f);
            if (cf == NterpCfStatus::FAULT && f != NTERP_FAULT_NONE) {
                if (out_fault) *out_fault = f;
                return NterpCfStatus::FAULT;
            }
            return NterpCfStatus::CONTINUE;
        }
        if (str_eq(meta.name, "DISCARD")) {
            uint8_t cmpf = static_cast<uint8_t>((insn.raw >> 32) & 7u);
            for (uint8_t l = 0; l < nlanes; ++l) {
                if (((active >> l) & 1u) == 0) continue;
                uint32_t a = nterp_read_src32(warp, l, insn.src[0], insn.fau_page);
                uint32_t b = nterp_read_src32(warp, l, insn.src[1], insn.fau_page);
                if ((insn.abs_mask & 1u) != 0) a &= 0x7FFFFFFFu;
                if ((insn.neg_mask & 1u) != 0) a ^= 0x80000000u;
                if ((insn.abs_mask & 2u) != 0) b &= 0x7FFFFFFFu;
                if ((insn.neg_mask & 2u) != 0) b ^= 0x80000000u;
                if (eval_fcmp(a, b, cmpf)) {
                    warp.discard_mask |= (1u << l);
                    if (gfx_ctx && l < 4u) gfx_ctx->discard_mask |= static_cast<uint8_t>(1u << l);
                }
            }
            warp.pc += 8u;
            return NterpCfStatus::CONTINUE;
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_eq(meta.name, "TEX_FETCH") || str_eq(meta.name, "TEX_SINGLE") || str_eq(meta.name, "TEX_GATHER")) {
        exec_tex_op(warp, insn, meta.name, dispatch);
        return NterpCfStatus::CONTINUE;
    }

lea_buf_fast_path:
    if (op_fast.special_op == OPSP_LEA_BUF_IMM || str_eq(meta.name, "LEA_PKA") || str_eq(meta.name, "LEA_BUF_IMM")) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        const uint32_t am_lea = (nlanes >= 32u) ? active : (active & ((1u << nlanes) - 1u));
        for (uint32_t bm = am_lea; bm != 0u; bm &= (bm - 1u)) {
            const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
            uint32_t byte_off = (insn.num_srcs >= 1u)
                                    ? read_src32_fast(warp, l, insn.src[0], insn.fau_page)
                                    : 0u;
            uint32_t tbl = 0, idx = 0;
            if (str_eq(meta.name, "LEA_PKA") && insn.num_srcs >= 2u) {
                uint32_t pkt = nterp_read_src32(warp, l, insn.src[1], insn.fau_page);
                tbl = (pkt >> 24) & 0x3Fu;
                idx = pkt & 0xFFFFFFu;
            } else {
                tbl = static_cast<uint32_t>((insn.raw >> 8) & 0xFu);
                if ((tbl & 12u) == 12u) tbl |= 60u;
                idx = static_cast<uint32_t>((insn.raw >> 12) & 0xFu);
            }
            uint64_t base_va = 0;
            if (gfx_ctx && tbl == 61u && idx == 0u) {
                base_va = (gfx_ctx->stage == NterpGfxStageCtx::Stage::VARYING)
                              ? kNterpGfxVaryBufVaBase
                              : kNterpGfxPosBufVaBase;
            } else if (gfx_ctx && (tbl == 60u || (tbl == 61u && idx == 1u))) {
                base_va = kNterpGfxVaryBufVaBase;
            } else {
                base_va = resolve_srt_buffer_va(dispatch, srt_cache, tbl, idx);
            }
            uint64_t ea = base_va + static_cast<uint64_t>(byte_off);
            if (dst_reg + 1u < 64u) {
                nterp_stage_c_write64(warp, l, dst_reg, ea);
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_eq(meta.name, "LD_PKA") || str_eq(meta.name, "ST_PKA")) {
        const bool is_st = str_eq(meta.name, "ST_PKA");
        const size_t xfer_bytes = mem_width_bytes(meta.variant);
        const bool sign_ext = ((insn.raw >> 39) & 1u) != 0;
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        for (uint8_t l = 0; l < nlanes; ++l) {
            uint32_t mask = is_st ? non_helper : active;
            if (((mask >> l) & 1u) == 0) continue;
            uint32_t byte_off = (insn.num_srcs >= 1u)
                                    ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page)
                                    : 0u;
            uint32_t pkt = (insn.num_srcs >= 2u)
                               ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page)
                               : 0u;
            uint32_t tbl = (pkt >> 24) & 0x3Fu;
            uint32_t idx = pkt & 0xFFFFFFu;
            uint64_t base_va = resolve_srt_buffer_va(dispatch, srt_cache, tbl, idx);
            uint64_t lane_va = base_va + static_cast<uint64_t>(byte_off);
            if (is_st) {
                uint8_t buf[16] = {};
                uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                for (uint32_t r = 0; r < nregs && r < 4u; ++r) {
                    uint32_t w = (sr_reg + r < 64u) ? warp.gpr[l][sr_reg + r] : 0u;
                    std::memcpy(buf + r * 4u, &w, 4u);
                }
                if (gfx_buf_try_write(gfx_ctx, lane_va, buf, xfer_bytes)) {
                    continue;
                }
                vulkend_mem_status_t st = vulkend_mem_write(dispatch->mem, dispatch->as_nr,
                                                            lane_va, buf, xfer_bytes);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = lane_va;
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return NterpCfStatus::FAULT;
                }
            } else {
                uint8_t buf[16] = {};
                vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                           lane_va, buf, xfer_bytes, VULKEND_ACCESS_READ);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = lane_va;
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return NterpCfStatus::FAULT;
                }
                if (sr_reg < 64u) {
                    if (xfer_bytes <= 4u) {
                        uint32_t v = 0;
                        std::memcpy(&v, buf, xfer_bytes);
                        if (sign_ext && xfer_bytes == 1u) v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(v & 0xFFu)));
                        else if (sign_ext && xfer_bytes == 2u) v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu)));
                        static int pka_dbg = -1;
                        if (pka_dbg < 0) {
                            const char *e = std::getenv("PANTHOR_EXEC_DEBUG");
                            pka_dbg = e ? std::atoi(e) : 0;
                        }
                        if (pka_dbg >= 3 && l == 0) {
                            std::fprintf(stderr, "[ld_pka] srt=0x%llx pkt=0x%08x tbl=%u idx=%u off=%u base=0x%llx va=0x%llx val=0x%08x\n",
                                         (unsigned long long)(dispatch ? dispatch->srt_va : 0ULL),
                                         pkt, tbl, idx, byte_off,
                                         (unsigned long long)base_va, (unsigned long long)lane_va, v);
                        }
                        nterp_stage_c_write32(warp, l, sr_reg, v,
                                              static_cast<NterpDestKind>(insn.dest_kind), insn.dest_width);
                    } else {
                        uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                        for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                            uint32_t w = 0;
                            std::memcpy(&w, buf + r * 4u, 4u);
                            warp.gpr[l][sr_reg + r] = w;
                        }
                    }
                }
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

wmask_fast_path:
    if (op_fast.special_op == OPSP_WMASK || str_eq(meta.name, "WMASK")) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint8_t sg_enc = static_cast<uint8_t>((insn.raw >> 36) & 0xFu);
        uint32_t sg_size = 2u << (sg_enc & 3u);
        if (sg_size > nlanes) sg_size = nlanes;
        const uint32_t am = (nlanes >= 32u) ? active : (active & ((1u << nlanes) - 1u));
        if (am != 0u && (am & (am - 1u)) == 0u) {
            const uint8_t l = static_cast<uint8_t>(__builtin_ctz(am));
            uint32_t pred = (insn.num_srcs >= 1u) ? read_src32_fast(warp, l, insn.src[0], insn.fau_page) : 1u;
            uint32_t ballot = (pred != 0u) ? (1u << (l & (sg_size - 1u))) : 0u;
            if (dst_reg < 64u) write_gpr32_fast(warp, l, dst_reg, ballot, insn.dest_kind, 3u);
            warp.pc += 8u;
            return NterpCfStatus::CONTINUE;
        }
        uint32_t preds[kNterpMaxLanes] = {};
        for (uint32_t bm = am; bm != 0u; bm &= (bm - 1u)) {
            const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
            preds[l] = (insn.num_srcs >= 1u) ? read_src32_fast(warp, l, insn.src[0], insn.fau_page) : 1u;
        }
        for (uint32_t bm = am; bm != 0u; bm &= (bm - 1u)) {
            const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
            uint32_t sg_base = l & ~(sg_size - 1u);
            uint32_t ballot = 0;
            for (uint32_t k = 0; k < sg_size && (sg_base + k) < nlanes; ++k) {
                uint32_t sl = sg_base + k;
                if (((am >> sl) & 1u) != 0 && preds[sl] != 0u) {
                    ballot |= (1u << k);
                }
            }
            if (dst_reg < 64u) write_gpr32_fast(warp, l, dst_reg, ballot, insn.dest_kind, 3u);
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

clper_fast_path:
    if (op_fast.special_op == OPSP_CLPER || str_eq(meta.name, "CLPER") || str_eq(meta.name, "CLPER_OR")) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint8_t inactive_mode = static_cast<uint8_t>((insn.raw >> 22) & 0xFu);
        uint8_t lanes1 = static_cast<uint8_t>((insn.raw >> 26) & 0xFu);
        uint8_t lane_op = static_cast<uint8_t>((insn.raw >> 32) & 0xFu);
        uint8_t sg_enc = static_cast<uint8_t>((insn.raw >> 36) & 0xFu);
        uint32_t sg_size = 2u << (sg_enc & 3u);
        if (sg_size > nlanes) sg_size = nlanes;
        uint32_t inactive_v = clper_inactive_val(inactive_mode);

        uint32_t s0_all[kNterpMaxLanes] = {};
        uint32_t s1_all[kNterpMaxLanes] = {};
        const uint32_t am_clp = (nlanes >= 32u) ? active : (active & ((1u << nlanes) - 1u));
        for (uint32_t bm = am_clp; bm != 0u; bm &= (bm - 1u)) {
            const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm));
            s0_all[l] = read_src32_fast(warp, l, insn.src[0], insn.fau_page);
            uint32_t raw_s1 = (insn.num_srcs >= 2u) ? read_src32_fast(warp, l, insn.src[1], insn.fau_page) : 0u;
            uint32_t byte_idx = (lanes1 >= 4u && lanes1 <= 7u) ? (lanes1 - 4u) : (lanes1 & 3u);
            s1_all[l] = (raw_s1 >> (byte_idx * 8u)) & 0xFFu;
        }
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint32_t sg_base = l & ~(sg_size - 1u);
            uint32_t sg_off = l - sg_base;
            uint32_t arg = s1_all[l];
            int32_t src_off = 0;
            bool oob = false;
            switch (lane_op) {
                case 0: /* none (direct) */
                    src_off = static_cast<int32_t>(arg & (sg_size - 1u));
                    if (arg >= sg_size) oob = true;
                    break;
                case 1: /* xor */
                    src_off = static_cast<int32_t>(sg_off ^ (arg & (sg_size - 1u)));
                    break;
                case 2: /* accumulate (down) */
                    src_off = static_cast<int32_t>(sg_off) + static_cast<int32_t>(arg);
                    if (src_off < 0 || static_cast<uint32_t>(src_off) >= sg_size) oob = true;
                    break;
                case 3: /* shift (up) */
                    src_off = static_cast<int32_t>(sg_off) - static_cast<int32_t>(arg);
                    if (src_off < 0 || static_cast<uint32_t>(src_off) >= sg_size) oob = true;
                    break;
                case 4: /* rotate */
                    src_off = static_cast<int32_t>((sg_off + arg) & (sg_size - 1u));
                    break;
                default:
                    src_off = static_cast<int32_t>(arg & (sg_size - 1u));
                    break;
            }
            uint32_t src_lane = sg_base + static_cast<uint32_t>(src_off);
            uint32_t out_v = (!oob && src_lane < nlanes && ((active >> src_lane) & 1u) != 0)
                                 ? s0_all[src_lane]
                                 : inactive_v;
            if (dst_reg < 64u) {
                nterp_stage_c_write32(warp, l, dst_reg, out_v,
                                      static_cast<NterpDestKind>(insn.dest_kind), 3u);
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_eq(meta.name, "LEA_ATTR_IMM") || str_eq(meta.name, "LEA_ATTR") ||
        str_eq(meta.name, "LD_ATTR_IMM") || str_eq(meta.name, "LD_ATTR")) {
        const bool is_lea = str_eq(meta.name, "LEA_ATTR_IMM") || str_eq(meta.name, "LEA_ATTR");
        const bool is_imm = str_eq(meta.name, "LEA_ATTR_IMM") || str_eq(meta.name, "LD_ATTR_IMM");
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint32_t vert_idx = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0u;
            uint32_t inst_idx = (insn.num_srcs >= 2u) ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page) : 0u;
            uint32_t tbl = 0, idx = 0;
            if (is_imm) {
                tbl = static_cast<uint32_t>((insn.raw >> 16) & 0xFu);
                if ((tbl & 12u) == 12u) tbl |= 60u;
                idx = static_cast<uint32_t>((insn.raw >> 20) & 0xFu);
            } else {
                uint32_t pkt = (insn.src[2] != 0xFFu) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
                tbl = (pkt >> 24) & 0x3Fu;
                idx = pkt & 0xFFFFFFu;
            }
            uint64_t elem_va = 0;
            uint32_t cvt_desc = 0;
            uint32_t bpp = 4u;
            if (!resolve_attr_addr(dispatch, srt_cache, tbl, idx, vert_idx, inst_idx, &elem_va, &cvt_desc, &bpp)) {
                if (out_fault_va) *out_fault_va = dispatch->srt_va;
                if (out_fault) *out_fault = NTERP_FAULT_MMU_TRANSLATION;
                return NterpCfStatus::FAULT;
            }
            if (is_lea) {
                if (sr_reg + 2u < 64u) {
                    warp.gpr[l][sr_reg + 0u] = static_cast<uint32_t>(elem_va & 0xFFFFFFFFULL);
                    warp.gpr[l][sr_reg + 1u] = static_cast<uint32_t>(elem_va >> 32);
                    warp.gpr[l][sr_reg + 2u] = cvt_desc;
                }
            } else {
                uint8_t in_buf[16] = {};
                if (bpp > 16u) bpp = 16u;
                vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                           elem_va, in_buf, bpp, VULKEND_ACCESS_READ);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = elem_va;
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return NterpCfStatus::FAULT;
                }
                uint32_t rgba[4] = {};
                unpack_mali_pixel(cvt_desc & 0x3FFFFFu, in_buf, bpp, rgba, nullptr);
                for (uint32_t c = 0; c < vecsize && sr_reg + c < 64u; ++c) {
                    warp.gpr[l][sr_reg + c] = rgba[c];
                }
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_eq(meta.name, "LD_TEX") || str_eq(meta.name, "LD_TEX_IMM")) {
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        const bool is_imm = str_eq(meta.name, "LD_TEX_IMM");
        uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
        uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint32_t xy = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0u;
            uint32_t zw = (insn.num_srcs >= 2u) ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page) : 0u;
            uint32_t x = xy & 0xFFFFu;
            uint32_t y = (xy >> 16) & 0xFFFFu;
            uint32_t z = (zw >> 16) & 0xFFFFu;
            uint32_t tbl = 0, idx = 0;
            if (is_imm) {
                tbl = static_cast<uint32_t>((insn.raw >> 16) & 0xFu);
                if ((tbl & 12u) == 12u) tbl |= 60u;
                idx = static_cast<uint32_t>((insn.raw >> 20) & 0xFu);
            } else {
                uint32_t pkt = (insn.src[2] != 0xFFu) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
                tbl = (pkt >> 24) & 0x3Fu;
                idx = pkt & 0xFFFFFFu;
            }
            TexSurfaceInfo si{};
            if (!read_tex_surface_info(dispatch, tbl, idx, &si)) {
                if (out_fault_va) *out_fault_va = dispatch->srt_va;
                if (out_fault) *out_fault = NTERP_FAULT_MMU_TRANSLATION;
                return NterpCfStatus::FAULT;
            }
            uint32_t mali_fmt = (si.fmt22 >> 12) & 0xFFu;
            bool is_raw = (mali_fmt <= 4u) || (mali_fmt == 8u) || (mali_fmt == 9u) || (mali_fmt == 10u);
            if (is_raw && !si.is_afbc) {
                uint32_t bpp = std::min<uint32_t>(si.bpp, 16u);
                if (bpp == 0u) bpp = mali_pixel_fmt_bpp(si.fmt22, vecsize * ((reg_fmt & 1u) ? 2u : 4u));
                uint32_t nregs = (bpp + 3u) / 4u;
                uint64_t va = calc_texel_va(dispatch, si, x, y, z);
                uint8_t in_buf[16] = {};
                if (va != 0u) {
                    vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr, va, in_buf, bpp, VULKEND_ACCESS_READ);
                    if (!st.ok) {
                        if (out_fault_va) *out_fault_va = va;
                        if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                        ? NTERP_FAULT_MMU_PERMISSION
                                                        : NTERP_FAULT_MMU_TRANSLATION;
                        return NterpCfStatus::FAULT;
                    }
                }
                for (uint32_t r = 0; r < nregs && r < 4u && sr_reg + r < 64u; ++r) {
                    uint32_t w = 0u;
                    size_t chunk = std::min<size_t>(4u, bpp - r * 4u);
                    std::memcpy(&w, in_buf + r * 4u, chunk);
                    warp.gpr[l][sr_reg + r] = w;
                }
            } else {
                uint32_t rgba[4] = {0u, 0u, 0u, 0x3F800000u};
                sample_texel_rgba(dispatch, si, static_cast<int32_t>(x), static_cast<int32_t>(y),
                                  static_cast<int32_t>(z), false, rgba);
                if (reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u) {
                    uint32_t nregs = (vecsize + 1u) / 2u;
                    for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                        uint16_t lo = (reg_fmt == 3u) ? f32_to_f16(bits_to_f32(rgba[r * 2u]))
                                                      : static_cast<uint16_t>(rgba[r * 2u] & 0xFFFFu);
                        uint16_t hi = (r * 2u + 1u < vecsize)
                                          ? ((reg_fmt == 3u) ? f32_to_f16(bits_to_f32(rgba[r * 2u + 1u]))
                                                             : static_cast<uint16_t>(rgba[r * 2u + 1u] & 0xFFFFu))
                                          : 0u;
                        warp.gpr[l][sr_reg + r] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                    }
                } else {
                    for (uint32_t c = 0; c < vecsize && c < 4u && sr_reg + c < 64u; ++c) {
                        warp.gpr[l][sr_reg + c] = rgba[c];
                    }
                }
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_eq(meta.name, "LEA_TEX") || str_eq(meta.name, "LEA_TEX_IMM")) {
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        const bool is_imm = str_eq(meta.name, "LEA_TEX_IMM");
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint32_t xy = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0u;
            uint32_t zw = (insn.num_srcs >= 2u) ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page) : 0u;
            uint32_t x = xy & 0xFFFFu;
            uint32_t y = (xy >> 16) & 0xFFFFu;
            uint32_t z = (zw >> 16) & 0xFFFFu;
            uint32_t tbl = 0, idx = 0;
            if (is_imm) {
                tbl = static_cast<uint32_t>((insn.raw >> 16) & 0xFu);
                if ((tbl & 12u) == 12u) tbl |= 60u;
                idx = static_cast<uint32_t>((insn.raw >> 20) & 0xFu);
            } else {
                uint32_t pkt = (insn.src[2] != 0xFFu) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
                tbl = (pkt >> 24) & 0x3Fu;
                idx = pkt & 0xFFFFFFu;
            }
            uint64_t texel_va = 0;
            uint32_t cvt_desc = 0;
            if (!resolve_lea_tex_addr(dispatch, tbl, idx, x, y, z, &texel_va, &cvt_desc)) {
                if (out_fault_va) *out_fault_va = dispatch->srt_va;
                if (out_fault) *out_fault = NTERP_FAULT_MMU_TRANSLATION;
                return NterpCfStatus::FAULT;
            }
            if (sr_reg + 2u < 64u) {
                warp.gpr[l][sr_reg + 0u] = static_cast<uint32_t>(texel_va & 0xFFFFFFFFULL);
                warp.gpr[l][sr_reg + 1u] = static_cast<uint32_t>(texel_va >> 32);
                warp.gpr[l][sr_reg + 2u] = cvt_desc;
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

ld_cvt_fast_path:
    if (str_eq(meta.name, "ST_CVT") || str_eq(meta.name, "LD_CVT")) {
        const bool is_st = str_eq(meta.name, "ST_CVT");
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint32_t byte_off = static_cast<uint32_t>((insn.raw >> 8) & 0xFFu);
        uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
        uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
        for (uint8_t l = 0; l < nlanes; ++l) {
            uint32_t mask = is_st ? non_helper : active;
            if (((mask >> l) & 1u) == 0) continue;
            uint64_t base_va = nterp_read_src64(warp, l, insn.src[0], insn.fau_page);
            uint32_t cvt = (insn.src[2] != 0xFFu) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
            if (base_va == 0) {
                if (!is_st && sr_reg < 64u) {
                    for (uint32_t c = 0; c < vecsize && sr_reg + c < 64u; ++c) warp.gpr[l][sr_reg + c] = 0u;
                }
                continue;
            }
            uint64_t lane_va = base_va + byte_off;
            uint32_t fmt22 = cvt & 0x3FFFFFu;
            uint32_t bpp = (cvt >> 24) & 0xFFu;
            uint32_t mali_fmt = (cvt >> 12) & 0xFFu;
            bool raw_bit = ((cvt >> 22) & 1u) != 0;
            bool is_raw = raw_bit || (mali_fmt <= 4u) || (mali_fmt == 8u) || (mali_fmt == 9u) || (mali_fmt == 10u);
            if (bpp == 0 || bpp > 16u) {
                bpp = mali_pixel_fmt_bpp(fmt22, vecsize * ((reg_fmt & 1u) ? 2u : 4u));
            }
            if (is_st) {
                uint8_t out_buf[16] = {};
                if (is_raw) {
                    uint32_t nregs = (bpp + 3u) / 4u;
                    for (uint32_t r = 0; r < nregs && r < 4u && sr_reg + r < 64u; ++r) {
                        std::memcpy(out_buf + r * 4u, &warp.gpr[l][sr_reg + r], 4u);
                    }
                } else {
                    uint32_t rgba[4] = {0u, 0u, 0u, 0x3F800000u};
                    if (reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u) {
                        /* 16-bit packed components (2 per 32-bit staging reg) */
                        for (uint32_t c = 0; c < vecsize && c < 4u; ++c) {
                            uint32_t r = c / 2u;
                            uint32_t w = (sr_reg + r < 64u) ? warp.gpr[l][sr_reg + r] : 0u;
                            uint16_t h = static_cast<uint16_t>((c & 1u) ? (w >> 16) : (w & 0xFFFFu));
                            if (reg_fmt == 3u) rgba[c] = f32_to_bits(f16_to_f32(h));
                            else if (reg_fmt == 5u) rgba[c] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(h)));
                            else rgba[c] = static_cast<uint32_t>(h);
                        }
                    } else {
                        for (uint32_t c = 0; c < vecsize && c < 4u && sr_reg + c < 64u; ++c) {
                            rgba[c] = warp.gpr[l][sr_reg + c];
                        }
                    }
                    pack_mali_pixel(fmt22, reg_fmt, rgba, bpp, out_buf);
                }
                vulkend_mem_status_t st = vulkend_mem_write(dispatch->mem, dispatch->as_nr, lane_va, out_buf, bpp);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = lane_va;
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return NterpCfStatus::FAULT;
                }
            } else {
                uint8_t in_buf[16] = {};
                vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr, lane_va, in_buf, bpp, VULKEND_ACCESS_READ);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = lane_va;
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return NterpCfStatus::FAULT;
                }
                if (is_raw) {
                    uint32_t nregs = (bpp + 3u) / 4u;
                    for (uint32_t r = 0; r < nregs && r < 4u && sr_reg + r < 64u; ++r) {
                        uint32_t w = 0;
                        size_t chunk = std::min<size_t>(4u, bpp - r * 4u);
                        std::memcpy(&w, in_buf + r * 4u, chunk);
                        warp.gpr[l][sr_reg + r] = w;
                    }
                } else {
                    uint32_t rgba[4] = {};
                    unpack_mali_pixel(fmt22, in_buf, bpp, rgba, nullptr);
                    if (reg_fmt == 3u || reg_fmt == 5u || reg_fmt == 7u) {
                        uint32_t nregs = (vecsize + 1u) / 2u;
                        for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                            uint16_t lo = (reg_fmt == 3u) ? f32_to_f16(bits_to_f32(rgba[r * 2u]))
                                                          : static_cast<uint16_t>(rgba[r * 2u] & 0xFFFFu);
                            uint16_t hi = (r * 2u + 1u < vecsize)
                                              ? ((reg_fmt == 3u) ? f32_to_f16(bits_to_f32(rgba[r * 2u + 1u]))
                                                                 : static_cast<uint16_t>(rgba[r * 2u + 1u] & 0xFFFFu))
                                              : 0u;
                            warp.gpr[l][sr_reg + r] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                        }
                    } else {
                        for (uint32_t c = 0; c < vecsize && c < 4u && sr_reg + c < 64u; ++c) {
                            warp.gpr[l][sr_reg + c] = rgba[c];
                        }
                    }
                }
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_eq(meta.name, "ATEST")) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint32_t cov = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0xFFFFu;
            float alpha = (insn.num_srcs >= 2u) ? bits_to_f32(nterp_read_src32(warp, l, insn.src[1], insn.fau_page)) : 1.0f;
            if ((warp.discard_mask >> l) & 1u) {
                cov = 0u;
            } else if (gfx_ctx) {
                cov &= gfx_ctx->sample_mask;
                if (gfx_ctx->alpha_to_coverage && alpha <= 0.0f) {
                    cov = 0u;
                    warp.discard_mask |= (1u << l);
                    if (l < 4u) gfx_ctx->discard_mask |= static_cast<uint8_t>(1u << l);
                }
            }
            if (dst_reg < 64u) {
                warp.gpr[l][dst_reg] = cov;
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_eq(meta.name, "BLEND")) {
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint32_t rt = static_cast<uint32_t>((insn.raw >> 8) & 0x7u);
        uint32_t sr_cnt = static_cast<uint32_t>(((insn.raw >> 33) & 0x7u));
        if (gfx_ctx && rt < 8u) {
            if (!gfx_ctx->in_blend_shader && gfx_ctx->rt_blend_shader[rt] != nullptr) {
                /* Execute programmable Valhall blend shader (mode == 0). */
                uint32_t bs_mask = 0u;
                for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
                    if (((non_helper >> l) & 1u) == 0) continue;
                    uint32_t cov = (insn.src[2] != 0xFFu)
                                       ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page)
                                       : warp.gpr[l][60];
                    if ((cov & 0xFFFFu) != 0u) bs_mask |= (1u << l);
                }
                if (bs_mask != 0u) {
                    NterpWarpState bs_warp = warp;
                    bs_warp.pc = 0u;
                    bs_warp.active_mask = bs_mask;
                    bs_warp.discard_mask = 0u;
                    bs_warp.specials.shader_base_va = gfx_ctx->rt_blend_shader_va[rt];
                    if (sr_reg != 0u) {
                        for (uint8_t l = 0; l < 4u; ++l) {
                            for (uint32_t c = 0; c < 4u && sr_reg + c < 64u; ++c) {
                                bs_warp.gpr[l][c] = warp.gpr[l][sr_reg + c];
                            }
                        }
                    }
                    const NterpDecodedShader &bs = *gfx_ctx->rt_blend_shader[rt];
                    const uint64_t bs_bytes = static_cast<uint64_t>(bs.insns.size()) * 8ULL;
                    NterpReconvStack bs_reconv{};
                    NterpScoreboard bs_sb{};
                    bs_sb.reset();
                    gfx_ctx->in_blend_shader = true;
                    for (uint32_t bs_step = 0; bs_step < 4096u; ++bs_step) {
                        if (bs_warp.pc >= bs_bytes || bs_warp.active_mask == 0u) {
                            if (bs_reconv.depth > 0) {
                                nterp_check_reconverge(bs_warp, bs_reconv);
                                if (bs_warp.pc < bs_bytes && bs_warp.active_mask != 0u) continue;
                            }
                            break;
                        }
                        const NterpInsn &bs_insn = bs.insns[bs_warp.pc / 8u];
                        NterpFault bf = NTERP_FAULT_NONE;
                        uint64_t bva = 0;
                        NterpCfStatus bcf = exec_warp_insn(bs_warp, bs_reconv, bs_sb, bs_insn,
                                                           dispatch, srt_cache, bs_bytes,
                                                           &bf, &bva, gfx_ctx);
                        if (bcf == NterpCfStatus::FAULT) break;
                        if (bs_insn.flow == 15u) {
                            if (bs_reconv.depth > 0) {
                                nterp_check_reconverge(bs_warp, bs_reconv);
                                if (bs_warp.pc < bs_bytes && bs_warp.active_mask != 0u) continue;
                            }
                            break;
                        }
                        nterp_check_reconverge(bs_warp, bs_reconv);
                    }
                    gfx_ctx->in_blend_shader = false;
                }
                warp.pc += 8u;
                return NterpCfStatus::CONTINUE;
            }
            for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
                if (((non_helper >> l) & 1u) == 0) continue;
                uint32_t cov = (insn.src[2] != 0xFFu) ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : warp.gpr[l][60];
                if ((cov & 0xFFFFu) == 0u) continue;
                if (gfx_ctx->rt_is_raw[rt]) {
                    for (uint32_t c = 0; c < 4u; ++c) {
                        gfx_ctx->rt_raw[rt][l][c] = (sr_reg + c < 64u) ? warp.gpr[l][sr_reg + c] : 0u;
                    }
                    gfx_ctx->rt_written[rt] |= static_cast<uint8_t>(1u << l);
                } else {
                    NterpVec4 src_c{};
                    if (sr_cnt == 2u) {
                        /* Packed f16x4 in 2 staging regs */
                        uint32_t w0 = (sr_reg + 0u < 64u) ? warp.gpr[l][sr_reg + 0u] : 0u;
                        uint32_t w1 = (sr_reg + 1u < 64u) ? warp.gpr[l][sr_reg + 1u] : 0u;
                        src_c.x = f16_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
                        src_c.y = f16_to_f32(static_cast<uint16_t>(w0 >> 16));
                        src_c.z = f16_to_f32(static_cast<uint16_t>(w1 & 0xFFFFu));
                        src_c.w = f16_to_f32(static_cast<uint16_t>(w1 >> 16));
                    } else {
                        src_c.x = (sr_reg + 0u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 0u]) : 0.0f;
                        src_c.y = (sr_reg + 1u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 1u]) : 0.0f;
                        src_c.z = (sr_reg + 2u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 2u]) : 0.0f;
                        src_c.w = (sr_reg + 3u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 3u]) : 1.0f;
                    }
                    if (gfx_ctx->in_blend_shader) {
                        /* Blend shader emits an opaque BLEND to commit the already-blended pixel. */
                        gfx_ctx->rt_color[rt][l] = src_c;
                    } else {
                        gfx_ctx->rt_color[rt][l] = nterp_blend_pixel(src_c, gfx_ctx->rt_color[rt][l], gfx_ctx->rt_blend[rt]);
                    }
                    gfx_ctx->rt_written[rt] |= static_cast<uint8_t>(1u << l);
                }
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_eq(meta.name, "JUMP")) {
        if (gfx_ctx && gfx_ctx->in_blend_shader) {
            warp.pc = code_bytes;
            return NterpCfStatus::CONTINUE;
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_eq(meta.name, "LD_TILE") || str_eq(meta.name, "ST_TILE")) {
        const bool is_st = str_eq(meta.name, "ST_TILE");
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
        uint32_t rt = 0u;
        if (insn.num_srcs >= 3u && insn.src[2] != 0xFFu) {
            uint32_t cvt = nterp_read_src32(warp, 0u, insn.src[2], insn.fau_page);
            rt = (cvt >> 4) & 0x7u;
        }
        if (gfx_ctx && rt < 8u) {
            for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
                uint32_t mask = is_st ? non_helper : active;
                if (((mask >> l) & 1u) == 0) continue;
                if (is_st) {
                    NterpVec4 c{};
                    c.x = (sr_reg + 0u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 0u]) : 0.0f;
                    c.y = (sr_reg + 1u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 1u]) : 0.0f;
                    c.z = (sr_reg + 2u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 2u]) : 0.0f;
                    c.w = (sr_reg + 3u < 64u) ? bits_to_f32(warp.gpr[l][sr_reg + 3u]) : 1.0f;
                    gfx_ctx->rt_color[rt][l] = c;
                    gfx_ctx->rt_written[rt] |= static_cast<uint8_t>(1u << l);
                } else {
                    const NterpVec4 &c = gfx_ctx->rt_color[rt][l];
                    uint32_t sr_cnt = static_cast<uint32_t>((insn.raw >> 33) & 0x7u);
                    uint32_t regfmt = static_cast<uint32_t>((insn.raw >> 24) & 0x7u);
                    if (sr_cnt == 2u || regfmt == 3u) {
                        /* Packed v2f16 in 2 staging registers (used by Valhall blend shaders). */
                        uint32_t w0 = static_cast<uint32_t>(f32_to_f16(c.x)) |
                                      (static_cast<uint32_t>(f32_to_f16(c.y)) << 16);
                        uint32_t w1 = static_cast<uint32_t>(f32_to_f16(c.z)) |
                                      (static_cast<uint32_t>(f32_to_f16(c.w)) << 16);
                        if (sr_reg + 0u < 64u) warp.gpr[l][sr_reg + 0u] = w0;
                        if (sr_reg + 1u < 64u) warp.gpr[l][sr_reg + 1u] = w1;
                    } else {
                        uint32_t out_w[4] = { f32_to_bits(c.x), f32_to_bits(c.y), f32_to_bits(c.z), f32_to_bits(c.w) };
                        for (uint32_t k = 0; k < vecsize && sr_reg + k < 64u; ++k) {
                            warp.gpr[l][sr_reg + k] = out_w[k];
                        }
                    }
                }
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_eq(meta.name, "ZS_EMIT")) {
        if (gfx_ctx) {
            bool emit_z = ((insn.raw >> 24) & 1u) != 0;
            bool emit_s = ((insn.raw >> 25) & 1u) != 0;
            for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
                if (((non_helper >> l) & 1u) == 0) continue;
                if (emit_z && insn.num_srcs >= 1u) {
                    gfx_ctx->frag_depth[l] = bits_to_f32(nterp_read_src32(warp, l, insn.src[0], insn.fau_page));
                }
                if (emit_s && insn.num_srcs >= 2u) {
                    gfx_ctx->frag_stencil[l] = static_cast<uint8_t>(nterp_read_src32(warp, l, insn.src[1], insn.fau_page) & 0xFFu);
                }
                gfx_ctx->frag_zs_emitted |= static_cast<uint8_t>(1u << l);
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_eq(meta.name, "LD_VAR_SPECIAL")) {
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint32_t var_kind = static_cast<uint32_t>((insn.raw >> 12) & 0xFu);
        uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
        for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            float vals[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            if (gfx_ctx && gfx_ctx->quad) {
                const NterpQuadContext &q = *gfx_ctx->quad;
                if (var_kind == 0u || var_kind == 2u) { /* FragCoord */
                    vals[0] = static_cast<float>(q.quad_x + (l & 1u)) + 0.5f;
                    vals[1] = static_cast<float>(q.quad_y + ((l >> 1) & 1u)) + 0.5f;
                    vals[2] = q.depth[l];
                    float inv_w = (q.tri[0] && q.tri[1] && q.tri[2])
                        ? (q.bary[l][0] * q.tri[0]->inv_w + q.bary[l][1] * q.tri[1]->inv_w + q.bary[l][2] * q.tri[2]->inv_w)
                        : 1.0f;
                    vals[3] = inv_w;
                } else if (var_kind == 1u) { /* PointCoord */
                    vals[0] = 0.5f; vals[1] = 0.5f;
                }
            }
            for (uint32_t c = 0; c < vecsize && sr_reg + c < 64u; ++c) {
                warp.gpr[l][sr_reg + c] = f32_to_bits(vals[c]);
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (str_contains(meta.name, "LD_VAR")) {
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        const bool is_buf = str_contains(meta.name, "BUF");
        const uint32_t src_fmt = is_buf ? static_cast<uint32_t>((insn.raw >> 24) & 3u) : 2u;
        const bool is_flat = str_contains(meta.name, "FLAT") || (is_buf && (src_fmt == 0u || src_fmt == 1u));
        const bool is_f16 = str_contains(meta.variant, "f16");
        const bool src_is_f16 = is_f16 || (is_buf && (src_fmt == 1u || src_fmt == 3u));
        uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
        uint32_t byte_off = 0u;
        if (str_contains(meta.name, "BUF_IMM")) {
            byte_off = (dispatch->gpu_arch >= 11u)
                ? static_cast<uint32_t>((insn.raw >> 8) & 0x7FFu)
                : static_cast<uint32_t>((insn.raw >> 16) & 0xFFu);
        } else if (str_contains(meta.name, "IMM")) {
            byte_off = static_cast<uint32_t>(((insn.raw >> 16) & 0xFu) * 16u);
        } else if (insn.num_srcs >= 2u && insn.src[1] != 0xFFu) {
            byte_off = nterp_read_src32(warp, 0u, insn.src[1], insn.fau_page);
        }
        const uint32_t elem_sz = src_is_f16 ? 2u : 4u;
        for (uint8_t l = 0; l < nlanes && l < 4u; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint32_t out_words[4] = {};
            if (gfx_ctx && gfx_ctx->vary_buf && gfx_ctx->quad && gfx_ctx->vary_stride > 0u) {
                const NterpQuadContext &q = *gfx_ctx->quad;
                auto read_v_f32 = [&](uint32_t vi, uint32_t comp) -> float {
                    size_t off = static_cast<size_t>(gfx_ctx->tri_vidx[vi]) * gfx_ctx->vary_stride +
                                 byte_off + comp * elem_sz;
                    if (off + elem_sz > gfx_ctx->vary_buf->size()) return 0.0f;
                    if (src_is_f16) {
                        uint16_t h = 0;
                        std::memcpy(&h, gfx_ctx->vary_buf->data() + off, 2u);
                        return f16_to_f32(h);
                    }
                    uint32_t w = 0;
                    std::memcpy(&w, gfx_ctx->vary_buf->data() + off, 4u);
                    return bits_to_f32(w);
                };
                if (is_flat) {
                    for (uint32_t c = 0; c < vecsize && c < 4u; ++c) {
                        size_t off = static_cast<size_t>(gfx_ctx->tri_vidx[0]) * gfx_ctx->vary_stride +
                                     byte_off + c * elem_sz;
                        if (off + elem_sz <= gfx_ctx->vary_buf->size()) {
                            if (src_is_f16 && !is_f16) {
                                uint16_t h = 0;
                                std::memcpy(&h, gfx_ctx->vary_buf->data() + off, 2u);
                                out_words[c] = f32_to_bits(f16_to_f32(h));
                            } else if (src_is_f16) {
                                uint16_t h = 0;
                                std::memcpy(&h, gfx_ctx->vary_buf->data() + off, 2u);
                                out_words[c] = h;
                            } else {
                                std::memcpy(&out_words[c], gfx_ctx->vary_buf->data() + off, 4u);
                            }
                        }
                    }
                } else {
                    float w0 = q.tri[0] ? q.tri[0]->inv_w : 1.0f;
                    float w1 = q.tri[1] ? q.tri[1]->inv_w : 1.0f;
                    float w2 = q.tri[2] ? q.tri[2]->inv_w : 1.0f;
                    float b0 = q.bary[l][0] * w0;
                    float b1 = q.bary[l][1] * w1;
                    float b2 = q.bary[l][2] * w2;
                    float bsum = b0 + b1 + b2;
                    float inv_bsum = (std::fabs(bsum) > 1e-12f) ? (1.0f / bsum) : 0.0f;
                    for (uint32_t c = 0; c < vecsize && c < 4u; ++c) {
                        float v = (b0 * read_v_f32(0u, c) + b1 * read_v_f32(1u, c) + b2 * read_v_f32(2u, c)) * inv_bsum;
                        out_words[c] = f32_to_bits(v);
                    }
                }
            }
            if (is_f16 && !is_flat) {
                uint32_t nregs = (vecsize + 1u) / 2u;
                for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                    uint16_t h0 = f32_to_f16(bits_to_f32(out_words[r * 2u]));
                    uint16_t h1 = (r * 2u + 1u < vecsize) ? f32_to_f16(bits_to_f32(out_words[r * 2u + 1u])) : 0u;
                    warp.gpr[l][sr_reg + r] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                }
            } else {
                for (uint32_t c = 0; c < vecsize && sr_reg + c < 64u; ++c) {
                    warp.gpr[l][sr_reg + c] = out_words[c];
                }
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    if (insn.sem_class == NTERP_SEM_MEMORY || insn.sem_class == NTERP_SEM_ATOMIC) {
        const bool is_store = str_contains(meta.name, "STORE") || str_contains(meta.name, "ST_");
        const bool is_atom = str_contains(meta.name, "ATOM") || str_contains(meta.name, "ACMPXCHG") || str_eq(meta.name, "AXCHG");
        const size_t xfer_bytes = mem_width_bytes(meta.variant);
        const bool sign_ext = ((insn.raw >> 39) & 1u) != 0;
        int32_t byte_off = is_atom
            ? static_cast<int32_t>(static_cast<uint8_t>((insn.raw >> 8) & 0xFFu)) * 4
            : static_cast<int32_t>(static_cast<int16_t>(insn.imm32 & 0xFFFFu));
        uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);

        for (uint8_t l = 0; l < nlanes; ++l) {
            uint32_t mask = (is_store || is_atom) ? non_helper : active;
            if (((mask >> l) & 1u) == 0) continue;

            uint64_t base_va = 0;
            bool synthetic_stride = false;
            if (insn.num_srcs > 0 && insn.src[0] != 0xFFu) {
                base_va = nterp_read_src64(warp, l, insn.src[0], insn.fau_page);
                if (dispatch->ssbo_count > 0 && base_va == dispatch->ssbo_vas[0] &&
                    (insn.src[0] & 0x3Fu) == 0u && code_bytes <= 24u) {
                    synthetic_stride = true;
                }
            } else if (dispatch->ssbo_count > 0) {
                base_va = dispatch->ssbo_vas[0];
                synthetic_stride = true;
            }
            uint64_t lane_va = static_cast<uint64_t>(
                static_cast<int64_t>(base_va) +
                (synthetic_stride ? static_cast<int64_t>(warp.gpr[l][60]) * static_cast<int64_t>(xfer_bytes) : 0LL) +
                static_cast<int64_t>(byte_off));

            if (is_atom) {
                uint64_t old_val = 0;
                size_t aw = (xfer_bytes >= 8u) ? 8u : 4u;
                vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                           lane_va, &old_val, aw, VULKEND_ACCESS_READ);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = lane_va;
                    if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                    ? NTERP_FAULT_MMU_PERMISSION
                                                    : NTERP_FAULT_MMU_TRANSLATION;
                    return NterpCfStatus::FAULT;
                }
                uint8_t sr_in = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
                uint8_t sr_out = static_cast<uint8_t>((insn.raw >> 16) & 0x3Fu);
                uint64_t arg = (aw == 8u && sr_in + 1u < 64u)
                                   ? (static_cast<uint64_t>(warp.gpr[l][sr_in]) |
                                      (static_cast<uint64_t>(warp.gpr[l][sr_in + 1u]) << 32))
                                   : static_cast<uint64_t>(warp.gpr[l][sr_in]);
                uint64_t new_val = old_val;
                bool do_write = true;
                bool do_return = false;
                uint8_t ret_reg = sr_out;

                if (str_eq(meta.name, "ATOM1") || str_eq(meta.name, "ATOM1_RETURN")) {
                    uint32_t atom1_opc = static_cast<uint32_t>((insn.raw >> 22) & 0x7u);
                    switch (atom1_opc) {
                        case 0: new_val = old_val + 1ULL; break; /* ainc */
                        case 1: new_val = old_val - 1ULL; break; /* adec */
                        case 2: new_val = std::max<uint64_t>(old_val, 1ULL); break; /* aumax1 */
                        case 3:
                            new_val = (aw == 8u)
                                ? static_cast<uint64_t>(std::max<int64_t>(static_cast<int64_t>(old_val), 1LL))
                                : static_cast<uint64_t>(static_cast<uint32_t>(std::max<int32_t>(static_cast<int32_t>(old_val), 1)));
                            break; /* asmax1 */
                        case 4: new_val = old_val | 1ULL; break; /* aor1 */
                        default: new_val = old_val + 1ULL; break;
                    }
                    do_return = str_eq(meta.name, "ATOM1_RETURN");
                    ret_reg = sr_in; /* S2 class writes back to staging_register_index [45:40] */
                } else if (str_eq(meta.name, "ACMPXCHG")) {
                    uint64_t cmp_val = arg;
                    uint64_t swap_val = 0;
                    if (aw == 8u && sr_in + 3u < 64u) {
                        swap_val = static_cast<uint64_t>(warp.gpr[l][sr_in + 2u]) |
                                   (static_cast<uint64_t>(warp.gpr[l][sr_in + 3u]) << 32);
                    } else if (sr_in + 1u < 64u) {
                        swap_val = static_cast<uint64_t>(warp.gpr[l][sr_in + 1u]);
                    }
                    if (old_val == cmp_val) new_val = swap_val;
                    else do_write = false;
                    do_return = true;
                    ret_reg = sr_out;
                } else if (str_eq(meta.name, "AXCHG")) {
                    new_val = arg;
                    do_return = true;
                    ret_reg = sr_out;
                } else {
                    uint32_t atom_opc = static_cast<uint32_t>((insn.raw >> 22) & 0xFu);
                    switch (atom_opc) {
                        case 0: case 1: case 2: new_val = old_val + arg; break; /* aadd */
                        case 8: /* asmin */
                            new_val = (aw == 8u)
                                ? static_cast<uint64_t>(std::min<int64_t>(static_cast<int64_t>(old_val), static_cast<int64_t>(arg)))
                                : static_cast<uint64_t>(static_cast<uint32_t>(std::min<int32_t>(static_cast<int32_t>(old_val), static_cast<int32_t>(arg))));
                            break;
                        case 9: /* asmax */
                            new_val = (aw == 8u)
                                ? static_cast<uint64_t>(std::max<int64_t>(static_cast<int64_t>(old_val), static_cast<int64_t>(arg)))
                                : static_cast<uint64_t>(static_cast<uint32_t>(std::max<int32_t>(static_cast<int32_t>(old_val), static_cast<int32_t>(arg))));
                            break;
                        case 10: new_val = std::min(old_val, arg); break; /* aumin */
                        case 11: new_val = std::max(old_val, arg); break; /* aumax */
                        case 12: new_val = old_val & arg; break; /* aand */
                        case 13: new_val = old_val | arg; break; /* aor */
                        case 14: new_val = old_val ^ arg; break; /* axor */
                        case 15: new_val = arg; break; /* axchg */
                        default: new_val = old_val + arg; break;
                    }
                    do_return = str_contains(meta.name, "RETURN");
                    ret_reg = sr_out;
                }

                if (do_write) {
                    st = vulkend_mem_write(dispatch->mem, dispatch->as_nr, lane_va, &new_val, aw);
                    if (!st.ok) {
                        if (out_fault_va) *out_fault_va = lane_va;
                        if (out_fault) *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                                        ? NTERP_FAULT_MMU_PERMISSION
                                                        : NTERP_FAULT_MMU_TRANSLATION;
                        return NterpCfStatus::FAULT;
                    }
                }
                if (do_return && ret_reg < 64u) {
                    if (aw == 8u && ret_reg + 1u < 64u) nterp_stage_c_write64(warp, l, ret_reg, old_val);
                    else warp.gpr[l][ret_reg] = static_cast<uint32_t>(old_val);
                }
            } else if (is_store) {
                uint8_t buf[16] = {};
                uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                for (uint32_t r = 0; r < nregs && r < 4u; ++r) {
                    uint32_t w = (sr_reg + r < 64u) ? warp.gpr[l][sr_reg + r] : 0u;
                    std::memcpy(buf + r * 4u, &w, 4u);
                }
                if (gfx_buf_try_write(gfx_ctx, lane_va, buf, xfer_bytes)) {
                    continue;
                }
                vulkend_mem_status_t st = vulkend_mem_write(dispatch->mem, dispatch->as_nr,
                                                            lane_va, buf, xfer_bytes);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = lane_va;
                    if (out_fault) {
                        *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                         ? NTERP_FAULT_MMU_PERMISSION
                                         : NTERP_FAULT_MMU_TRANSLATION;
                    }
                    return NterpCfStatus::FAULT;
                }
            } else {
                uint8_t buf[16] = {};
                if (!gfx_buf_try_read(gfx_ctx, lane_va, buf, xfer_bytes)) {
                vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                                           lane_va, buf, xfer_bytes,
                                                           VULKEND_ACCESS_READ);
                if (!st.ok) {
                    if (out_fault_va) *out_fault_va = lane_va;
                    if (out_fault) {
                        *out_fault = (st.fault_kind == VULKEND_FAULT_MMU_PERMISSION)
                                         ? NTERP_FAULT_MMU_PERMISSION
                                         : NTERP_FAULT_MMU_TRANSLATION;
                    }
                    return NterpCfStatus::FAULT;
                }
                }
                if (sr_reg < 64u) {
                    if (xfer_bytes <= 4u) {
                        uint32_t v = 0;
                        std::memcpy(&v, buf, xfer_bytes);
                        if (sign_ext && xfer_bytes == 1u) {
                            v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(v & 0xFFu)));
                        } else if (sign_ext && xfer_bytes == 2u) {
                            v = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu)));
                        }
                        nterp_stage_c_write32(warp, l, sr_reg, v,
                                              static_cast<NterpDestKind>(insn.dest_kind),
                                              insn.dest_width);
                    } else {
                        uint32_t nregs = static_cast<uint32_t>((xfer_bytes + 3u) / 4u);
                        for (uint32_t r = 0; r < nregs && sr_reg + r < 64u; ++r) {
                            uint32_t w = 0;
                            std::memcpy(&w, buf + r * 4u, 4u);
                            warp.gpr[l][sr_reg + r] = w;
                        }
                    }
                }
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

alu_fast_path:
    const bool is_64_op = (op_fast.is_64 != 0);
    const bool is_signed_op = (op_fast.is_signed != 0);

    if (is_64_op && (str_contains(meta.name, "IADD") || str_contains(meta.name, "ISUB") ||
                     str_contains(meta.name, "IMUL") || str_eq(meta.name, "SHADD") ||
                     str_eq(meta.name, "SEG_ADD"))) {
        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        uint32_t sh = str_eq(meta.name, "SHADD") ? static_cast<uint32_t>((insn.raw >> 20) & 7u) : 0u;
        for (uint8_t l = 0; l < nlanes; ++l) {
            if (((active >> l) & 1u) == 0) continue;
            uint64_t a = read_src64_widened(warp, l, insn.src[0], insn.fau_page, insn.swz[0], is_signed_op);
            uint64_t b = read_src64_widened(warp, l, insn.src[1], insn.fau_page, insn.swz[1], is_signed_op);
            uint64_t r = 0;
            if (str_contains(meta.name, "ISUB")) r = a - b;
            else if (str_contains(meta.name, "IMUL")) r = a * b;
            else r = a + (b << sh);
            if (dst_reg + 1u < 64u) {
                nterp_stage_c_write64(warp, l, dst_reg, r);
            }
        }
        warp.pc += 8u;
        return NterpCfStatus::CONTINUE;
    }

    const uint32_t active_clamped = (nlanes >= 32u) ? active : (active & ((1u << nlanes) - 1u));
    for (uint32_t m_lane = active_clamped; m_lane != 0u; m_lane &= (m_lane - 1u)) {
        const uint8_t l = static_cast<uint8_t>(__builtin_ctz(m_lane));

        uint32_t raw_s0 = (insn.num_srcs >= 1u) ? read_src32_fast(warp, l, insn.src[0], insn.fau_page) : 0u;
        uint32_t imm_val = (meta.imm_w > 0) ? insn.imm32 : static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
        uint32_t raw_s1 = (insn.num_srcs >= 2u) ? read_src32_fast(warp, l, insn.src[1], insn.fau_page) : imm_val;
        uint32_t raw_s2 = (insn.src[2] != 0xFFu) ? read_src32_fast(warp, l, insn.src[2], insn.fau_page) : 0u;

        uint32_t s0 = apply_int_swz32(raw_s0, insn.swz[0], is_signed_op);
        uint32_t s1 = apply_int_swz32(raw_s1, insn.swz[1], is_signed_op);
        uint32_t s2 = apply_int_swz32(raw_s2, insn.swz[2], is_signed_op);
        uint32_t res = s0;

        auto apply_fp32_mod = [](uint32_t bits, uint8_t swz, bool do_abs, bool do_neg) noexcept -> uint32_t {
            if (swz == 1u) bits = f32_to_bits(f16_to_f32(static_cast<uint16_t>(bits & 0xFFFFu)));
            else if (swz == 2u) bits = f32_to_bits(f16_to_f32(static_cast<uint16_t>(bits >> 16)));
            if (do_abs) bits &= 0x7FFFFFFFu;
            if (do_neg) bits ^= 0x80000000u;
            return bits;
        };

        auto apply_v2f16_mod = [](uint32_t bits, uint8_t swz, bool do_abs, bool do_neg) noexcept -> uint32_t {
            uint32_t v = apply_v2i16_swz(bits, swz);
            if (do_abs) v &= 0x7FFF7FFFu;
            if (do_neg) v ^= 0x80008000u;
            return v;
        };

        bool fast_done = true;
        switch (op_fast.alu_op) {
            case FALU_MOV:
                res = (insn.num_srcs >= 1u) ? s0 : insn.imm32;
                break;
            case FALU_MOV_IMM:
                res = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
                break;
            case FALU_IADD32:
                res = s0 + s1;
                break;
            case FALU_ISUB32:
                res = s0 - s1;
                break;
            case FALU_IMUL32:
                res = s0 * s1;
                break;
            case FALU_LSHIFT32: {
                bool not2 = ((insn.raw >> 29) & 1u) != 0;
                bool not_res = ((insn.raw >> 30) & 1u) != 0;
                uint32_t c2 = not2 ? ~s2 : s2;
                res = (s0 << (s1 & 0x1Fu)) | c2;
                if (not_res) res = ~res;
                break;
            }
            case FALU_AND32: {
                bool not2 = ((insn.raw >> 29) & 1u) != 0;
                bool not_res = ((insn.raw >> 30) & 1u) != 0;
                uint32_t c2 = not2 ? ~s2 : s2;
                res = s0 & (insn.num_srcs >= 3u ? c2 : (not2 ? ~s1 : s1));
                if (not_res) res = ~res;
                break;
            }
            case FALU_OR32: {
                bool not2 = ((insn.raw >> 29) & 1u) != 0;
                bool not_res = ((insn.raw >> 30) & 1u) != 0;
                uint32_t c2 = not2 ? ~s2 : s2;
                res = s0 | (insn.num_srcs >= 3u ? c2 : (not2 ? ~s1 : s1));
                if (not_res) res = ~res;
                break;
            }
            case FALU_XOR32: {
                bool not2 = ((insn.raw >> 29) & 1u) != 0;
                bool not_res = ((insn.raw >> 30) & 1u) != 0;
                uint32_t c2 = not2 ? ~s2 : s2;
                res = s0 ^ (insn.num_srcs >= 3u ? c2 : (not2 ? ~s1 : s1));
                if (not_res) res = ~res;
                break;
            }
            case FALU_ICMP: {
                bool cond = eval_icmp(s0, s1, insn.cmpf_muxf, is_signed_op);
                if (op_fast.cmp_and) cond = cond && (s2 != 0u);
                else if (op_fast.cmp_or) cond = cond || (s2 != 0u);
                uint32_t rt = static_cast<uint32_t>((insn.raw >> 30) & 3u);
                if (rt == 2u) res = cond ? 0xFFFFFFFFu : 0u;
                else if (rt == 1u) res = cond ? 0x3F800000u : 0u;
                else res = cond ? 1u : 0u;
                break;
            }
            case FALU_FADD_F32: {
                uint32_t a = apply_fp32_mod(raw_s0, insn.swz[0], ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
                uint32_t b = apply_fp32_mod(raw_s1, insn.swz[1], ((insn.raw >> 37) & 1u) != 0, ((insn.raw >> 36) & 1u) != 0);
                uint32_t ea = a & 0x7F800000u, eb = b & 0x7F800000u;
                if (ea != 0x7F800000u && eb != 0x7F800000u && (ea != 0u || (a & 0x7FFFFFu) == 0u) && (eb != 0u || (b & 0x7FFFFFu) == 0u)) {
                    res = f32_to_bits(bits_to_f32(a) + bits_to_f32(b));
                } else {
                    res = sf32_fadd_rscale(a, b, 0);
                }
                uint8_t cl = static_cast<uint8_t>((insn.raw >> 32) & 3u);
                if (cl != 0) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
                break;
            }
            case FALU_FMUL_F32: {
                uint32_t a = apply_fp32_mod(raw_s0, insn.swz[0], ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
                uint32_t b = apply_fp32_mod(raw_s1, insn.swz[1], ((insn.raw >> 37) & 1u) != 0, ((insn.raw >> 36) & 1u) != 0);
                uint32_t ea = a & 0x7F800000u, eb = b & 0x7F800000u;
                if (ea != 0x7F800000u && eb != 0x7F800000u && (ea != 0u || (a & 0x7FFFFFu) == 0u) && (eb != 0u || (b & 0x7FFFFFu) == 0u)) {
                    res = f32_to_bits(bits_to_f32(a) * bits_to_f32(b));
                } else {
                    res = sf32_fmul_rscale(a, b, 0);
                }
                uint8_t cl = static_cast<uint8_t>((insn.raw >> 32) & 3u);
                if (cl != 0) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
                break;
            }
            case FALU_FMA_F32: {
                uint32_t a = apply_fp32_mod(raw_s0, insn.swz[0], ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
                uint32_t b = apply_fp32_mod(raw_s1, insn.swz[1], ((insn.raw >> 37) & 1u) != 0, ((insn.raw >> 36) & 1u) != 0);
                uint32_t c = apply_fp32_mod(raw_s2, insn.swz[2], ((insn.raw >> 35) & 1u) != 0, ((insn.raw >> 34) & 1u) != 0);
                res = sf32_fma_rscale(a, b, c, 0);
                uint8_t cl = static_cast<uint8_t>((insn.raw >> 32) & 3u);
                if (cl != 0) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
                break;
            }
            case FALU_CLZ32:
                res = (s0 == 0u) ? 32u : static_cast<uint32_t>(__builtin_clz(s0));
                break;
            default:
                fast_done = false;
                break;
        }
        if (fast_done) {
        } else if (str_eq(meta.name, "FADD") || str_eq(meta.name, "FMUL") ||
            str_eq(meta.name, "FMIN") || str_eq(meta.name, "FMAX")) {
            uint8_t cl = static_cast<uint8_t>((insn.raw >> 32) & 3u);
            if (str_contains(meta.variant, "v2f16") || str_contains(meta.variant, "f16")) {
                uint32_t va = apply_v2f16_mod(raw_s0, insn.swz[0], ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
                uint32_t vb = apply_v2f16_mod(raw_s1, insn.swz[1], ((insn.raw >> 37) & 1u) != 0, ((insn.raw >> 36) & 1u) != 0);
                uint16_t out_h[2] = {};
                for (int h = 0; h < 2; ++h) {
                    uint32_t a = f32_to_bits(f16_to_f32(static_cast<uint16_t>((va >> (h * 16)) & 0xFFFFu)));
                    uint32_t b = f32_to_bits(f16_to_f32(static_cast<uint16_t>((vb >> (h * 16)) & 0xFFFFu)));
                    uint32_t r = 0;
                    if (str_eq(meta.name, "FADD")) r = sf32_fadd_rscale(a, b, 0);
                    else if (str_eq(meta.name, "FMUL")) r = sf32_fmul_rscale(a, b, 0);
                    else if (str_eq(meta.name, "FMIN")) r = sf32_min(a, b);
                    else r = sf32_max(a, b);
                    if (cl != 0) r = sf32_clamp(r, static_cast<NterpClampMode>(cl));
                    out_h[h] = f32_to_f16(bits_to_f32(r));
                }
                res = static_cast<uint32_t>(out_h[0]) | (static_cast<uint32_t>(out_h[1]) << 16);
            } else {
                uint32_t a = apply_fp32_mod(raw_s0, insn.swz[0], ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
                uint32_t b = apply_fp32_mod(raw_s1, insn.swz[1], ((insn.raw >> 37) & 1u) != 0, ((insn.raw >> 36) & 1u) != 0);
                if (str_eq(meta.name, "FADD")) res = sf32_fadd_rscale(a, b, 0);
                else if (str_eq(meta.name, "FMUL")) res = sf32_fmul_rscale(a, b, 0);
                else if (str_eq(meta.name, "FMIN")) res = sf32_min(a, b);
                else res = sf32_max(a, b);
                if (cl != 0) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
            }
        } else if (str_eq(meta.name, "FNEG")) {
            if (str_contains(meta.variant, "v2")) res = raw_s0 ^ 0x80008000u;
            else res = raw_s0 ^ 0x80000000u;
        } else if (str_eq(meta.name, "FABS")) {
            if (str_contains(meta.variant, "v2")) res = raw_s0 & 0x7FFF7FFFu;
            else res = raw_s0 & 0x7FFFFFFFu;
        } else if (str_eq(meta.name, "FRCP") || str_eq(meta.name, "FRCP_APPROX")) {
            uint32_t a = apply_fp32_mod(raw_s0, insn.swz[0], ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
            res = sf32_frcp(a);
        } else if (str_eq(meta.name, "FRSQ") || str_eq(meta.name, "FRSQ_APPROX")) {
            uint32_t a = apply_fp32_mod(raw_s0, insn.swz[0], ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
            res = sf32_frsq(a);
        } else if (str_eq(meta.name, "FEXP")) {
            res = sf32_fexp(raw_s0);
        } else if (str_eq(meta.name, "FLOGD")) {
            res = sf32_flogd(raw_s0);
        } else if (str_eq(meta.name, "FROUND")) {
            uint8_t rm = static_cast<uint8_t>((insn.raw >> 30) & 3u);
            res = sf32_fround(raw_s0, static_cast<NterpRoundMode>(rm));
        } else if (str_eq(meta.name, "FMA")) {
            uint8_t cl = static_cast<uint8_t>((insn.raw >> 32) & 3u);
            if (str_contains(meta.variant, "v2f16") || str_contains(meta.variant, "f16")) {
                uint32_t va = apply_v2f16_mod(raw_s0, insn.swz[0], ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
                uint32_t vb = apply_v2f16_mod(raw_s1, insn.swz[1], ((insn.raw >> 37) & 1u) != 0, ((insn.raw >> 36) & 1u) != 0);
                uint32_t vc = apply_v2f16_mod(raw_s2, insn.swz[2], ((insn.raw >> 35) & 1u) != 0, ((insn.raw >> 34) & 1u) != 0);
                uint16_t out_h[2] = {};
                for (int h = 0; h < 2; ++h) {
                    uint32_t a = f32_to_bits(f16_to_f32(static_cast<uint16_t>((va >> (h * 16)) & 0xFFFFu)));
                    uint32_t b = f32_to_bits(f16_to_f32(static_cast<uint16_t>((vb >> (h * 16)) & 0xFFFFu)));
                    uint32_t c = f32_to_bits(f16_to_f32(static_cast<uint16_t>((vc >> (h * 16)) & 0xFFFFu)));
                    uint32_t r = sf32_fma_rscale(a, b, c, 0);
                    if (cl != 0) r = sf32_clamp(r, static_cast<NterpClampMode>(cl));
                    out_h[h] = f32_to_f16(bits_to_f32(r));
                }
                res = static_cast<uint32_t>(out_h[0]) | (static_cast<uint32_t>(out_h[1]) << 16);
            } else {
                uint32_t a = apply_fp32_mod(raw_s0, insn.swz[0], ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
                uint32_t b = apply_fp32_mod(raw_s1, insn.swz[1], ((insn.raw >> 37) & 1u) != 0, ((insn.raw >> 36) & 1u) != 0);
                uint32_t c = apply_fp32_mod(raw_s2, insn.swz[2], ((insn.raw >> 35) & 1u) != 0, ((insn.raw >> 34) & 1u) != 0);
                res = sf32_fma_rscale(a, b, c, 0);
                if (cl != 0) res = sf32_clamp(res, static_cast<NterpClampMode>(cl));
            }
        } else if (str_contains(meta.name, "FCMP")) {
            uint32_t a = apply_fp32_mod(raw_s0, insn.swz[0], ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
            uint32_t b = apply_fp32_mod(raw_s1, insn.swz[1], ((insn.raw >> 37) & 1u) != 0, ((insn.raw >> 36) & 1u) != 0);
            bool cond = eval_fcmp(a, b, insn.cmpf_muxf);
            if (str_contains(meta.name, "FCMP_AND")) cond = cond && (s2 != 0u);
            else if (str_contains(meta.name, "FCMP_OR")) cond = cond || (s2 != 0u);
            uint32_t rt = static_cast<uint32_t>((insn.raw >> 30) & 3u);
            if (rt == 2u) res = cond ? 0xFFFFFFFFu : 0u;
            else if (rt == 1u) res = cond ? 0x3F800000u : 0u;
            else res = cond ? 1u : 0u;
        } else if (str_eq(meta.name, "F32_TO_F16")) {
            uint32_t a = apply_fp32_mod(raw_s0, insn.swz[0], ((insn.raw >> 39) & 1u) != 0, ((insn.raw >> 38) & 1u) != 0);
            uint8_t cl = static_cast<uint8_t>((insn.raw >> 32) & 3u);
            if (cl != 0) a = sf32_clamp(a, static_cast<NterpClampMode>(cl));
            res = static_cast<uint32_t>(f32_to_f16(bits_to_f32(a)));
        } else if (str_eq(meta.name, "F16_TO_F32")) {
            uint16_t h = (insn.swz[0] == 1u) ? static_cast<uint16_t>(raw_s0 >> 16)
                                             : static_cast<uint16_t>(raw_s0 & 0xFFFFu);
            uint32_t a = f32_to_bits(f16_to_f32(h));
            if (((insn.raw >> 39) & 1u) != 0) a &= 0x7FFFFFFFu;
            if (((insn.raw >> 38) & 1u) != 0) a ^= 0x80000000u;
            uint8_t cl = static_cast<uint8_t>((insn.raw >> 32) & 3u);
            if (cl != 0) a = sf32_clamp(a, static_cast<NterpClampMode>(cl));
            res = a;
        } else if (str_contains(meta.name, "F32_TO_S32")) {
            res = static_cast<uint32_t>(sf32_to_s32(raw_s0, NTERP_ROUND_RTZ));
        } else if (str_contains(meta.name, "F32_TO_U32")) {
            res = sf32_to_u32(raw_s0, NTERP_ROUND_RTZ);
        } else if (str_contains(meta.name, "S32_TO_F32")) {
            res = f32_to_bits(static_cast<float>(static_cast<int32_t>(s0)));
        } else if (str_contains(meta.name, "U32_TO_F32")) {
            res = f32_to_bits(static_cast<float>(s0));
        } else if (str_eq(meta.name, "ADR")) {
            res = s0 + static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
        } else if (str_eq(meta.name, "MOV_IMM")) {
            res = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu);
        } else if (str_eq(meta.name, "MOV")) {
            res = (insn.num_srcs >= 1u) ? s0 : insn.imm32;
        } else if (str_contains(meta.name, "ICMP")) {
            bool cond = eval_icmp(s0, s1, insn.cmpf_muxf, is_signed_op);
            if (str_contains(meta.name, "ICMP_AND")) {
                cond = cond && (s2 != 0u);
            } else if (str_contains(meta.name, "ICMP_OR")) {
                cond = cond || (s2 != 0u);
            }
            uint32_t rt = static_cast<uint32_t>((insn.raw >> 30) & 3u);
            if (rt == 2u) res = cond ? 0xFFFFFFFFu : 0u;
            else if (rt == 1u) res = cond ? 0x3F800000u : 0u;
            else res = cond ? 1u : 0u;
        } else if (str_contains(meta.name, "CSEL")) {
            /* R4_CSEL encodes src3 in bits [31:24] and cmpf in bits [34:32] */
            uint8_t src3_enc = static_cast<uint8_t>((insn.raw >> 24) & 0xFFu);
            uint32_t raw_s3 = nterp_read_src32(warp, l, src3_enc, insn.fau_page);
            uint8_t cmpf = static_cast<uint8_t>((insn.raw >> 32) & 7u);
            if (str_contains(meta.variant, "f32")) {
                bool cond = eval_fcmp(raw_s0, raw_s1, cmpf);
                res = cond ? raw_s2 : raw_s3;
            } else if (str_contains(meta.variant, "v2")) {
                uint16_t a0 = static_cast<uint16_t>(raw_s0 & 0xFFFFu), a1 = static_cast<uint16_t>(raw_s0 >> 16);
                uint16_t b0 = static_cast<uint16_t>(raw_s1 & 0xFFFFu), b1 = static_cast<uint16_t>(raw_s1 >> 16);
                bool c0 = str_contains(meta.variant, "f16")
                              ? eval_fcmp(f32_to_bits(f16_to_f32(a0)), f32_to_bits(f16_to_f32(b0)), cmpf)
                              : eval_icmp(is_signed_op ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(a0))) : a0,
                                          is_signed_op ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(b0))) : b0,
                                          cmpf, is_signed_op);
                bool c1 = str_contains(meta.variant, "f16")
                              ? eval_fcmp(f32_to_bits(f16_to_f32(a1)), f32_to_bits(f16_to_f32(b1)), cmpf)
                              : eval_icmp(is_signed_op ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(a1))) : a1,
                                          is_signed_op ? static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(b1))) : b1,
                                          cmpf, is_signed_op);
                uint16_t r0 = static_cast<uint16_t>(c0 ? (raw_s2 & 0xFFFFu) : (raw_s3 & 0xFFFFu));
                uint16_t r1 = static_cast<uint16_t>(c1 ? (raw_s2 >> 16) : (raw_s3 >> 16));
                res = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
            } else {
                bool cond = eval_icmp(s0, s1, cmpf, is_signed_op);
                res = cond ? raw_s2 : raw_s3;
            }
        } else if (str_contains(meta.name, "MKVEC")) {
            if (str_contains(meta.variant, "v2i8")) {
                uint32_t lane0 = static_cast<uint32_t>((insn.raw >> 38) & 3u);
                uint32_t lane1 = static_cast<uint32_t>((insn.raw >> 36) & 3u);
                uint32_t b0 = (raw_s0 >> (lane0 * 8u)) & 0xFFu;
                uint32_t b1 = (raw_s1 >> (lane1 * 8u)) & 0xFFu;
                res = b0 | (b1 << 8) | ((raw_s2 & 0xFFFFu) << 16);
            } else {
                uint32_t lane0 = static_cast<uint32_t>((insn.raw >> 28) & 1u);
                uint32_t lane1 = static_cast<uint32_t>((insn.raw >> 26) & 1u);
                uint32_t h0 = (raw_s0 >> (lane0 * 16u)) & 0xFFFFu;
                uint32_t h1 = (raw_s1 >> (lane1 * 16u)) & 0xFFFFu;
                res = h0 | (h1 << 16);
            }
        } else if (insn.sem_class == NTERP_SEM_ALU_SEL || str_contains(meta.name, "MUX")) {
            res = alu_mux_i32(s0, s1, s2, static_cast<NterpMuxf>(insn.cmpf_muxf & 3u));
        } else if (str_eq(meta.name, "SHADD")) {
            uint32_t sh = static_cast<uint32_t>((insn.raw >> 20) & 7u);
            res = s0 + (s1 << sh);
        } else if (str_eq(meta.name, "CLZ")) {
            res = (s0 == 0u) ? 32u : static_cast<uint32_t>(__builtin_clz(s0));
        } else if (str_eq(meta.name, "POPCOUNT") || str_eq(meta.name, "POPCNT")) {
            res = static_cast<uint32_t>(__builtin_popcount(s0));
        } else if (str_eq(meta.name, "BITREV")) {
            uint32_t x = s0;
            x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
            x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
            x = ((x & 0x0F0F0F0Fu) << 4) | ((x >> 4) & 0x0F0F0F0Fu);
            x = ((x & 0x00FF00FFu) << 8) | ((x >> 8) & 0x00FF00FFu);
            res = (x << 16) | (x >> 16);
        } else if (str_eq(meta.name, "AND_IMM")) {
            uint32_t imm = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFULL);
            res = s0 & imm;
        } else if (str_eq(meta.name, "OR_IMM")) {
            uint32_t imm = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFULL);
            res = s0 | imm;
        } else if (str_eq(meta.name, "XOR_IMM")) {
            uint32_t imm = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFULL);
            res = s0 ^ imm;
        } else if (str_eq(meta.name, "IADD_IMM")) {
            uint32_t imm = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFULL);
            if (str_contains(meta.variant, "v2")) {
                res = alu_iadd_v2i16(s0, imm);
            } else {
                res = s0 + imm;
            }
        } else if (insn.sem_class == NTERP_SEM_ALU_INT) {
            if (str_contains(meta.name, "SUB")) res = s0 - s1;
            else if (str_contains(meta.name, "MUL")) res = s0 * s1;
            else if (str_contains(meta.name, "IABS")) {
                int32_t sv = static_cast<int32_t>(s0);
                res = static_cast<uint32_t>(sv < 0 ? -sv : sv);
            } else if (str_contains(meta.name, "IMIN")) {
                res = is_signed_op ? static_cast<uint32_t>(std::min(static_cast<int32_t>(s0), static_cast<int32_t>(s1)))
                                   : std::min(s0, s1);
            } else if (str_contains(meta.name, "IMAX")) {
                res = is_signed_op ? static_cast<uint32_t>(std::max(static_cast<int32_t>(s0), static_cast<int32_t>(s1)))
                                   : std::max(s0, s1);
            } else res = s0 + s1;
        } else if (insn.sem_class == NTERP_SEM_ALU_BITWISE || insn.sem_class == NTERP_SEM_ALU_SHIFT) {
            bool is_v2_bw = str_contains(meta.variant, "v2");
            uint32_t bw0 = is_v2_bw ? apply_v2i16_swz(raw_s0, insn.swz[0]) : s0;
            uint32_t bw1 = is_v2_bw ? apply_v2i16_swz(raw_s1, insn.swz[1]) : s1;
            bool not2 = ((insn.raw >> 29) & 1u) != 0;
            bool not_res = ((insn.raw >> 30) & 1u) != 0;
            uint32_t c2 = not2 ? ~s2 : s2;
            uint32_t sh = bw1 & 0x1Fu;
            if (str_contains(meta.name, "LSHIFT_OR")) res = (bw0 << sh) | c2;
            else if (str_contains(meta.name, "LSHIFT_AND")) res = (bw0 << sh) & c2;
            else if (str_contains(meta.name, "LSHIFT_XOR")) res = (bw0 << sh) ^ c2;
            else if (str_contains(meta.name, "LSHIFT")) res = (bw0 << sh) | c2;
            else if (str_contains(meta.name, "ARSHIFT")) res = alu_arshift_i32(bw0, bw1, true);
            else if (str_contains(meta.name, "RSHIFT_OR")) res = (is_signed_op ? static_cast<uint32_t>(static_cast<int32_t>(bw0) >> sh) : (bw0 >> sh)) | c2;
            else if (str_contains(meta.name, "RSHIFT_AND")) res = (is_signed_op ? static_cast<uint32_t>(static_cast<int32_t>(bw0) >> sh) : (bw0 >> sh)) & c2;
            else if (str_contains(meta.name, "RSHIFT_XOR")) res = (is_signed_op ? static_cast<uint32_t>(static_cast<int32_t>(bw0) >> sh) : (bw0 >> sh)) ^ c2;
            else if (str_contains(meta.name, "RSHIFT")) res = alu_rshift_i32(bw0, bw1, true);
            else if (str_contains(meta.name, "AND")) res = bw0 & (insn.num_srcs >= 3u ? c2 : (not2 ? ~bw1 : bw1));
            else if (str_contains(meta.name, "OR")) res = bw0 | (insn.num_srcs >= 3u ? c2 : (not2 ? ~bw1 : bw1));
            else if (str_contains(meta.name, "XOR")) res = bw0 ^ (insn.num_srcs >= 3u ? c2 : (not2 ? ~bw1 : bw1));
            else if (str_eq(meta.name, "SWZ")) res = bw0;
            else res = ~bw0;
            if (not_res) res = ~res;
        } else if (insn.sem_class == NTERP_SEM_ALU_SWAR) {
            bool is_v4 = str_contains(meta.variant, "v4") || str_contains(meta.variant, "i8");
            if (is_v4) {
                res = str_contains(meta.name, "SUB") ? alu_isub_v4i8(s0, s1) : alu_iadd_v4i8(s0, s1);
            } else {
                uint32_t a = apply_v2i16_swz(raw_s0, insn.swz[0]);
                uint32_t b = (insn.num_srcs >= 2u) ? apply_v2i16_swz(raw_s1, insn.swz[1]) : 0u;
                res = str_contains(meta.name, "SUB") ? alu_isub_v2i16(a, b) : alu_iadd_v2i16(a, b);
            }
        } else if (insn.sem_class == NTERP_SEM_ALU_FP) {
            bool ftz_in = (insn.flags & 1u) != 0;
            bool ftz_out = (insn.flags & 2u) != 0;
            uint32_t a = ftz_in ? sf32_ftz(s0) : s0;
            uint32_t b = ftz_in ? sf32_ftz(s1) : s1;
            uint32_t c = ftz_in ? sf32_ftz(s2) : s2;
            if (str_contains(meta.name, "FMA")) res = sf32_fma_rscale(a, b, c, 0);
            else if (str_contains(meta.name, "FMUL")) res = sf32_fma_rscale(a, b, 0u, 0);
            else if (str_contains(meta.name, "FMIN")) res = sf32_min(a, b);
            else if (str_contains(meta.name, "FMAX")) res = sf32_max(a, b);
            else res = sf32_fadd_rscale(a, b, 0);
            if (ftz_out) res = sf32_ftz(res);
        }

        uint8_t dst_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
        if (dst_reg < 64u) {
            uint8_t dw = (meta.dest_width_w > 0) ? insn.dest_width : 3u;
            uint8_t dk = insn.dest_kind;
            if (op_fast.alu_op == FALU_MOV_IMM && meta.dest_width_w > 0 && dw != 3u) {
                dk = NTERP_DEST_PACKED_V2_MASK;
            } else if (insn.sem_class != NTERP_SEM_ALU_FP && dk == NTERP_DEST_FULL32) {
                dw = 3u;
            }
            write_gpr32_fast(warp, l, dst_reg, res, dk, dw);
        }
    }

    warp.pc += 8u;
    (void)code_bytes;
    return NterpCfStatus::CONTINUE;
}

static void init_compute_warp(NterpWarpState &warp,
                              const vulkend_dispatch_ctx_t *dispatch,
                              uint8_t arch, uint8_t warp_width,
                              uint64_t wls_base_va, uint64_t tls_base_va,
                              uint32_t wx, uint32_t wy, uint32_t wz,
                              uint32_t lsx, uint32_t lsy, uint32_t lsz,
                              uint32_t widx) noexcept {
    warp.init(arch, warp_width);
    warp.specials.resource_table_pointer = dispatch->srt_va;
    warp.specials.workgroup_local_pointer = wls_base_va;
    warp.specials.thread_local_pointer = tls_base_va;
    if (dispatch->fau_words && dispatch->fau_word_count > 0) {
        uint32_t copy_n = std::min<uint32_t>(dispatch->fau_word_count, kNterpFauWords);
        std::memcpy(warp.fau_uniforms, dispatch->fau_words, copy_n * sizeof(uint32_t));
    }

    const uint32_t total_local = lsx * lsy * lsz;
    const uint32_t lane_base = widx * warp_width;
    uint32_t active_mask = 0;
    for (uint8_t l = 0; l < warp_width; ++l) {
        uint32_t lid = lane_base + l;
        if (lid >= total_local) break;
        active_mask |= (1u << l);
        uint32_t lx = lid % lsx;
        uint32_t ly = (lid / lsx) % lsy;
        uint32_t lz = lid / (lsx * lsy);

        uint32_t global_x = wx * lsx + lx;
        uint32_t global_y = wy * lsy + ly;
        uint32_t global_z = wz * lsz + lz;

        warp.gpr[l][55] = ((ly & 0xFFFFu) << 16) | (lx & 0xFFFFu);
        warp.gpr[l][56] = lz & 0xFFFFu;
        warp.gpr[l][57] = wx;
        warp.gpr[l][58] = wy;
        warp.gpr[l][59] = wz;
        warp.gpr[l][60] = global_x;
        warp.gpr[l][61] = global_y;
        warp.gpr[l][62] = global_z;

        if (dispatch->ssbo_count >= 1u) {
            warp.gpr[l][0] = static_cast<uint32_t>(dispatch->ssbo_vas[0] & 0xFFFFFFFFu);
            warp.gpr[l][1] = static_cast<uint32_t>(dispatch->ssbo_vas[0] >> 32);
        }
        if (dispatch->ssbo_count >= 2u) {
            warp.gpr[l][2] = static_cast<uint32_t>(dispatch->ssbo_vas[1] & 0xFFFFFFFFu);
            warp.gpr[l][3] = static_cast<uint32_t>(dispatch->ssbo_vas[1] >> 32);
        }
    }
    warp.active_mask = active_mask;
}

static int adapter_execute_direct_cb(void *ctx, const struct vulkend_dispatch_ctx *dispatch) {
    auto *adapter = static_cast<NterpVulkendAdapter *>(ctx);
    if (!adapter) return -1;
    return adapter->execute_dispatch(dispatch);
}

} // namespace

int NterpVulkendAdapter::execute_dispatch(const vulkend_dispatch_ctx_t *dispatch) noexcept {
    last_fault = NTERP_FAULT_NONE;
    last_fault_pc = 0;

    if (!dispatch || !dispatch->code || dispatch->code_bytes < 8u ||
        (dispatch->code_bytes % 8u) != 0u || !dispatch->mem) {
        last_fault = NTERP_FAULT_DATA_INVALID;
        return -1;
    }

    const uint8_t arch = static_cast<uint8_t>(std::clamp<uint32_t>(dispatch->gpu_arch, 9u, 14u));
    const size_t num_insns = dispatch->code_bytes / 8u;
    std::vector<NterpInsn> decoded(num_insns);

    for (size_t i = 0; i < num_insns; ++i) {
        uint64_t raw = read_u64_le(dispatch->code + i * 8u);
        NterpFault f = nterp_decode(raw, arch, &decoded[i]);
        if (f != NTERP_FAULT_NONE) {
            last_fault = f;
            last_fault_pc = i * 8u;
            return -1;
        }
    }

    const uint32_t wgx = std::max<uint32_t>(dispatch->wg_count[0], 1u);
    const uint32_t wgy = std::max<uint32_t>(dispatch->wg_count[1], 1u);
    const uint32_t wgz = std::max<uint32_t>(dispatch->wg_count[2], 1u);
    const uint32_t lsx = std::max<uint32_t>(dispatch->wg_size[0], 1u);
    const uint32_t lsy = std::max<uint32_t>(dispatch->wg_size[1], 1u);
    const uint32_t lsz = std::max<uint32_t>(dispatch->wg_size[2], 1u);
    const uint32_t total_local = lsx * lsy * lsz;
    const uint8_t warp_width = (arch >= 14u) ? 32u : 16u;
    const uint32_t warps_per_wg = (total_local + warp_width - 1u) / warp_width;

    invalidate_descriptor_caches();
    SrtCache srt_cache{};
    constexpr uint32_t kMaxSteps = 65536u;

    bool has_barrier = false;
    for (size_t i = 0; i < num_insns; ++i) {
        const char *nm = kNterpOpMeta[decoded[i].opcode].name;
        if (str_eq(nm, "BARRIER")) {
            has_barrier = true;
            break;
        }
    }

    if (warps_per_wg <= 1u || !has_barrier) {
        const uint32_t wg_warps = std::min<uint32_t>(warps_per_wg, kNterpMaxWorkgroupWarps);
        NterpWarpState warp{};
        for (uint32_t wz = 0; wz < wgz; ++wz) {
            for (uint32_t wy = 0; wy < wgy; ++wy) {
                for (uint32_t wx = 0; wx < wgx; ++wx) {
                    for (uint32_t widx = 0; widx < wg_warps; ++widx) {
                    init_compute_warp(warp, dispatch, arch, warp_width,
                                      wls_base_va, tls_base_va, wx, wy, wz, lsx, lsy, lsz, widx);
                    NterpReconvStack reconv{};
                    NterpScoreboard sb{};
                    sb.reset();

                    uint32_t step = 0;
                    while (step < kMaxSteps) {
                        if (warp.pc >= dispatch->code_bytes || warp.active_mask == 0u) {
                            if (reconv.depth > 0) {
                                nterp_check_reconverge(warp, reconv);
                                if (warp.pc < dispatch->code_bytes && warp.active_mask != 0u) {
                                    continue;
                                }
                            }
                            break;
                        }
                        if ((warp.pc & 7u) != 0u) {
                            last_fault = NTERP_FAULT_INSTR_INVALID_PC;
                            last_fault_pc = warp.pc;
                            return -1;
                        }
                        const NterpInsn &insn = decoded[warp.pc / 8u];
                        NterpFault f = NTERP_FAULT_NONE;
                        uint64_t fva = 0;
                        NterpCfStatus cf = exec_warp_insn(warp, reconv, sb, insn, dispatch, &srt_cache,
                                                          dispatch->code_bytes, &f, &fva);
                        if (cf == NterpCfStatus::FAULT) {
                            last_fault = f;
                            last_fault_pc = warp.pc;
                            last_fault_va = fva;
                            return -1;
                        }
                        instructions_executed++;
                        step++;
                        if (insn.flow == 15u) {
                            if (reconv.depth > 0) {
                                nterp_check_reconverge(warp, reconv);
                                if (warp.pc < dispatch->code_bytes && warp.active_mask != 0u) {
                                    continue;
                                }
                            }
                            break;
                        }
                        nterp_check_reconverge(warp, reconv);
                    }
                    warps_executed++;
                    }
                }
            }
        }
    } else {
        const uint32_t wg_warps = std::min<uint32_t>(warps_per_wg, kNterpMaxWorkgroupWarps);
        std::vector<NterpWarpState> warps(wg_warps);
        std::vector<NterpReconvStack> reconvs(wg_warps);
        std::vector<NterpScoreboard> sbs(wg_warps);

        for (uint32_t wz = 0; wz < wgz; ++wz) {
            for (uint32_t wy = 0; wy < wgy; ++wy) {
                for (uint32_t wx = 0; wx < wgx; ++wx) {
                    for (uint32_t widx = 0; widx < wg_warps; ++widx) {
                        init_compute_warp(warps[widx], dispatch, arch, warp_width,
                                          wls_base_va, tls_base_va, wx, wy, wz, lsx, lsy, lsz, widx);
                        reconvs[widx].reset();
                        sbs[widx].reset();
                    }

                    NterpWorkgroup wg{};
                    wg.init(wg_warps, warps.data(), reconvs.data());
                    NterpFault wg_fault = wg.run(
                        [&](uint32_t widx, NterpWarpState &w, NterpReconvStack &rc, NterpFault *out_f) -> NterpCfStatus {
                            if (w.pc >= dispatch->code_bytes || w.active_mask == 0u) {
                                if (rc.depth > 0) {
                                    nterp_check_reconverge(w, rc);
                                    if (w.pc < dispatch->code_bytes && w.active_mask != 0u) {
                                        return NterpCfStatus::CONTINUE;
                                    }
                                }
                                return NterpCfStatus::END_WARP;
                            }
                            if ((w.pc & 7u) != 0u) {
                                if (out_f) *out_f = NTERP_FAULT_INSTR_INVALID_PC;
                                last_fault_pc = w.pc;
                                return NterpCfStatus::FAULT;
                            }
                            const NterpInsn &insn = decoded[w.pc / 8u];
                            NterpFault f = NTERP_FAULT_NONE;
                            uint64_t fva = 0;
                            NterpCfStatus cf = exec_warp_insn(w, rc, sbs[widx], insn, dispatch, &srt_cache,
                                                              dispatch->code_bytes, &f, &fva);
                            if (cf == NterpCfStatus::FAULT) {
                                if (out_f) *out_f = f;
                                last_fault_pc = w.pc;
                                last_fault_va = fva;
                                return NterpCfStatus::FAULT;
                            }
                            instructions_executed++;
                            if (insn.flow == 15u) {
                                if (rc.depth > 0) {
                                    nterp_check_reconverge(w, rc);
                                    if (w.pc < dispatch->code_bytes && w.active_mask != 0u) {
                                        return NterpCfStatus::CONTINUE;
                                    }
                                }
                                return NterpCfStatus::END_WARP;
                            }
                            return cf;
                        },
                        kMaxSteps);
                    if (wg_fault != NTERP_FAULT_NONE) {
                        last_fault = wg_fault;
                        return -1;
                    }
                    warps_executed += wg_warps;
                }
            }
        }
    }

    dispatches_executed++;
    return 0;
}

int NterpVulkendAdapter::decode_shader(const uint8_t *code, size_t code_bytes, uint8_t arch,
                                       NterpDecodedShader *out_shader) noexcept {
    last_fault = NTERP_FAULT_NONE;
    last_fault_pc = 0;
    if (!out_shader || !code || code_bytes < 8u || (code_bytes % 8u) != 0u) {
        last_fault = NTERP_FAULT_DATA_INVALID;
        return -1;
    }
    const uint8_t clamped_arch = static_cast<uint8_t>(std::clamp<uint32_t>(arch, 9u, 14u));
    const size_t num_insns = code_bytes / 8u;
    out_shader->arch = clamped_arch;
    out_shader->insns.resize(num_insns);
    for (size_t i = 0; i < num_insns; ++i) {
        uint64_t raw = read_u64_le(code + i * 8u);
        NterpFault f = nterp_decode(raw, clamped_arch, &out_shader->insns[i]);
        if (f != NTERP_FAULT_NONE) {
            last_fault = f;
            last_fault_pc = i * 8u;
            return -1;
        }
    }
    return 0;
}

void NterpVulkendAdapter::invalidate_descriptor_caches() noexcept {
    ++g_desc_cache_epoch;
    if (g_desc_cache_epoch == 0u) g_desc_cache_epoch = 1u;
}

int NterpVulkendAdapter::execute_graphics_warp(const vulkend_dispatch_ctx_t *dispatch,
                                               const NterpDecodedShader &shader,
                                               NterpWarpState &warp,
                                               NterpGfxStageCtx *gfx_ctx) noexcept {
    last_fault = NTERP_FAULT_NONE;
    last_fault_pc = 0;
    last_fault_va = 0;
    if (!dispatch || !dispatch->mem || shader.insns.empty()) {
        last_fault = NTERP_FAULT_DATA_INVALID;
        return -1;
    }
    const uint64_t code_bytes = static_cast<uint64_t>(shader.insns.size()) * 8ULL;
    const OpFastEntry *fast_tbl = get_op_fast_table();
    if (!gfx_ctx) {
        /* Standalone warp calls without a draw context must not reuse stale descriptors. */
        invalidate_descriptor_caches();
    }
    static thread_local uint64_t tl_srt_epoch = 0;
    static thread_local const void *tl_srt_mem = nullptr;
    static thread_local uint64_t tl_srt_va = 0;
    static thread_local SrtCache srt_cache{};
    if (tl_srt_epoch != g_desc_cache_epoch || tl_srt_mem != dispatch->mem || tl_srt_va != dispatch->srt_va) {
        std::memset(srt_cache.valid, 0, sizeof(srt_cache.valid));
        tl_srt_epoch = g_desc_cache_epoch;
        tl_srt_mem = dispatch->mem;
        tl_srt_va = dispatch->srt_va;
    }
    NterpReconvStack reconv{};
    NterpScoreboard sb{};
    sb.reset();

    constexpr uint32_t kMaxSteps = 524288u;
    uint32_t step = 0;
    while (step < kMaxSteps) {
        if (warp.pc >= code_bytes || warp.active_mask == 0u) {
            if (reconv.depth > 0) {
                nterp_check_reconverge(warp, reconv);
                if (warp.pc < code_bytes && warp.active_mask != 0u) {
                    continue;
                }
            }
            break;
        }
        if ((warp.pc & 7u) != 0u) {
            last_fault = NTERP_FAULT_INSTR_INVALID_PC;
            last_fault_pc = warp.pc;
            return -1;
        }
        const NterpInsn &insn = shader.insns[warp.pc >> 3];
        if (reconv.depth == 0u && (warp.active_mask & (warp.active_mask - 1u)) == 0u) {
            const OpFastEntry &fe = fast_tbl[insn.opcode];
            const uint8_t l0 = static_cast<uint8_t>(__builtin_ctz(warp.active_mask));
            if (fe.special_op == OPSP_BRANCH) {
                int32_t raw_off = static_cast<int32_t>(insn.imm32 & 0x07FFFFFFu);
                if (raw_off & 0x04000000) raw_off |= ~0x07FFFFFF;
                bool is_z = (fe.branch_flags & 1u) ? true :
                            ((fe.branch_flags & 2u) ? false : (((insn.raw >> 36) & 1u) != 0));
                uint32_t cv = read_src32_fast(warp, l0, insn.src[0], insn.fau_page);
                if (is_z ? (cv == 0u) : (cv != 0u)) {
                    int32_t rel = (fe.branch_flags & 4u) ? (raw_off + 1) : raw_off;
                    int64_t disp = static_cast<int64_t>(rel) * 8LL;
                    if (disp >= 0 || static_cast<uint64_t>(-disp) <= warp.pc) {
                        warp.pc = static_cast<uint64_t>(static_cast<int64_t>(warp.pc) + disp);
                        ++step;
                        continue;
                    }
                } else {
                    warp.pc += 8u;
                    ++step;
                    continue;
                }
            } else if (fe.special_op == OPSP_ALU && fe.alu_op != FALU_FALLBACK &&
                       insn.dst < 64u && insn.dest_kind == NTERP_DEST_FULL32 &&
                       ((insn.sem_class != NTERP_SEM_ALU_FP && fe.alu_op != FALU_MOV_IMM) || insn.dest_width == 3u)) {
                uint32_t r0 = (insn.num_srcs >= 1u) ? read_src32_fast(warp, l0, insn.src[0], insn.fau_page) : 0u;
                uint32_t r1 = (insn.num_srcs >= 2u) ? read_src32_fast(warp, l0, insn.src[1], insn.fau_page) : 0u;
                uint32_t r2 = (insn.src[2] != 0xFFu) ? read_src32_fast(warp, l0, insn.src[2], insn.fau_page) : 0u;
                uint32_t s0 = insn.swz[0] ? apply_int_swz32(r0, insn.swz[0], fe.is_signed != 0) : r0;
                uint32_t s1 = insn.swz[1] ? apply_int_swz32(r1, insn.swz[1], fe.is_signed != 0) : r1;
                uint32_t s2 = insn.swz[2] ? apply_int_swz32(r2, insn.swz[2], fe.is_signed != 0) : r2;
                uint32_t res = 0;
                bool handled = true;
                switch (fe.alu_op) {
                    case FALU_MOV: res = (insn.num_srcs >= 1u) ? s0 : insn.imm32; break;
                    case FALU_MOV_IMM: res = static_cast<uint32_t>((insn.raw >> 8) & 0xFFFFFFFFu); break;
                    case FALU_IADD32: res = s0 + s1; break;
                    case FALU_ISUB32: res = s0 - s1; break;
                    case FALU_IMUL32: res = s0 * s1; break;
                    case FALU_LSHIFT32: {
                        bool not2 = ((insn.raw >> 29) & 1u) != 0;
                        bool not_res = ((insn.raw >> 30) & 1u) != 0;
                        res = (s0 << (s1 & 0x1Fu)) | (not2 ? ~s2 : s2);
                        if (not_res) res = ~res;
                        break;
                    }
                    case FALU_AND32: {
                        bool not2 = ((insn.raw >> 29) & 1u) != 0;
                        bool not_res = ((insn.raw >> 30) & 1u) != 0;
                        res = s0 & (insn.num_srcs >= 3u ? (not2 ? ~s2 : s2) : (not2 ? ~s1 : s1));
                        if (not_res) res = ~res;
                        break;
                    }
                    case FALU_OR32: {
                        bool not2 = ((insn.raw >> 29) & 1u) != 0;
                        bool not_res = ((insn.raw >> 30) & 1u) != 0;
                        res = s0 | (insn.num_srcs >= 3u ? (not2 ? ~s2 : s2) : (not2 ? ~s1 : s1));
                        if (not_res) res = ~res;
                        break;
                    }
                    case FALU_XOR32: {
                        bool not2 = ((insn.raw >> 29) & 1u) != 0;
                        bool not_res = ((insn.raw >> 30) & 1u) != 0;
                        res = s0 ^ (insn.num_srcs >= 3u ? (not2 ? ~s2 : s2) : (not2 ? ~s1 : s1));
                        if (not_res) res = ~res;
                        break;
                    }
                    case FALU_CLZ32:
                        res = (s0 == 0u) ? 32u : static_cast<uint32_t>(__builtin_clz(s0));
                        break;
                    case FALU_ICMP: {
                        bool cond = eval_icmp(s0, s1, insn.cmpf_muxf, fe.is_signed != 0);
                        if (fe.cmp_and) cond = cond && (s2 != 0u);
                        else if (fe.cmp_or) cond = cond || (s2 != 0u);
                        uint32_t rt = static_cast<uint32_t>((insn.raw >> 30) & 3u);
                        res = (rt == 2u) ? (cond ? 0xFFFFFFFFu : 0u) :
                              (rt == 1u) ? (cond ? 0x3F800000u : 0u) : (cond ? 1u : 0u);
                        break;
                    }
                    case FALU_FADD_F32:
                        if (((insn.raw >> 32) & 0xFFu) == 0u && insn.swz[0] == 0u && insn.swz[1] == 0u &&
                            (r0 & 0x7F800000u) != 0x7F800000u && (r1 & 0x7F800000u) != 0x7F800000u &&
                            ((r0 & 0x7F800000u) != 0u || (r0 & 0x7FFFFFu) == 0u) &&
                            ((r1 & 0x7F800000u) != 0u || (r1 & 0x7FFFFFu) == 0u)) {
                            res = f32_to_bits(bits_to_f32(r0) + bits_to_f32(r1));
                        } else {
                            handled = false;
                        }
                        break;
                    default:
                        handled = false;
                        break;
                }
                if (handled) {
                    warp.gpr[l0][insn.dst] = res;
                    warp.pc += 8u;
                    ++step;
                    continue;
                }
            }
        }
        NterpFault f = NTERP_FAULT_NONE;
        uint64_t fva = 0;
        NterpCfStatus cf = exec_warp_insn(warp, reconv, sb, insn, dispatch, &srt_cache,
                                          code_bytes, &f, &fva, gfx_ctx);
        if (cf == NterpCfStatus::FAULT) {
            last_fault = f;
            last_fault_pc = warp.pc;
            last_fault_va = fva;
            return -1;
        }
        instructions_executed++;
        step++;
        if (insn.flow == 15u) {
            if (reconv.depth > 0) {
                nterp_check_reconverge(warp, reconv);
                if (warp.pc < code_bytes && warp.active_mask != 0u) {
                    continue;
                }
            }
            break;
        }
        nterp_check_reconverge(warp, reconv);
    }
    warps_executed++;
    return 0;
}

static int adapter_execute_graphics_direct_cb(void *ctx,
                                            struct vulkend_mem *mem,
                                            const struct vulkend_graphics_pass *pass) {
    if (!ctx || !mem || !pass) return -1;
    return static_cast<NterpVulkendAdapter *>(ctx)->execute_graphics_pass(mem, pass);
}

int NterpVulkendAdapter::execute_graphics_pass(struct vulkend_mem *mem,
                                               const struct vulkend_graphics_pass *pass) noexcept {
    if (!mem || !pass || pass->width == 0 || pass->height == 0 ||
        pass->rt_count == 0 || pass->rt_count > VULKEND_MAX_COLOR_RTS) {
        return -1;
    }

    const uint32_t w = pass->width;
    const uint32_t h = pass->height;
    const size_t npix = static_cast<size_t>(w) * h;
    std::vector<NterpVec4> fb_color[VULKEND_MAX_COLOR_RTS];
    vulkend_format_info_t rt_fmts[VULKEND_MAX_COLOR_RTS] = {};

    for (uint32_t i = 0; i < pass->rt_count; ++i) {
        const vulkend_color_rt_t &rt = pass->rts[i];
        if (vulkend_lookup_mali_format(rt.mali_format, rt.srgb, &rt_fmts[i]) != VULKEND_FAULT_NONE) {
            return -1;
        }
        NterpVec4 clr{rt.clear_color[0], rt.clear_color[1], rt.clear_color[2], rt.clear_color[3]};
        fb_color[i].assign(npix, clr);
    }

    /* Execute fragment shader quads if a Valhall fragment binary is provided. */
    if (pass->fs_code && pass->fs_code_bytes >= 8u && (pass->fs_code_bytes % 8u) == 0u) {
        NterpDecodedShader fs_shader{};
        if (decode_shader(pass->fs_code, pass->fs_code_bytes, 11u, &fs_shader) != 0) {
            return -1;
        }
        vulkend_dispatch_ctx_t fs_dctx{};
        fs_dctx.as_nr = pass->as_nr;
        fs_dctx.gpu_arch = 11u;
        fs_dctx.code = pass->fs_code;
        fs_dctx.code_bytes = pass->fs_code_bytes;
        fs_dctx.fau_words = pass->fs_fau_words;
        fs_dctx.fau_word_count = pass->fs_fau_word_count;
        fs_dctx.mem = mem;

        const uint32_t x0 = static_cast<uint32_t>(std::max<int32_t>(0, pass->scissor.offset.x));
        const uint32_t y0 = static_cast<uint32_t>(std::max<int32_t>(0, pass->scissor.offset.y));
        const uint32_t x1 = (pass->scissor.extent.width > 0)
            ? std::min<uint32_t>(w, x0 + pass->scissor.extent.width) : w;
        const uint32_t y1 = (pass->scissor.extent.height > 0)
            ? std::min<uint32_t>(h, y0 + pass->scissor.extent.height) : h;

        NterpScreenVertex dummy{};
        for (uint32_t qy = (y0 & ~1u); qy < y1; qy += 2u) {
            for (uint32_t qx = (x0 & ~1u); qx < x1; qx += 2u) {
                NterpQuadContext quad{};
                quad.quad_x = qx;
                quad.quad_y = qy;
                quad.tri[0] = &dummy; quad.tri[1] = &dummy; quad.tri[2] = &dummy;
                uint8_t live = 0;
                for (uint8_t l = 0; l < 4u; ++l) {
                    uint32_t px = qx + (l & 1u);
                    uint32_t py = qy + ((l >> 1) & 1u);
                    quad.bary[l][0] = 1.0f;
                    if (px >= x0 && px < x1 && py >= y0 && py < y1) {
                        live |= static_cast<uint8_t>(1u << l);
                    }
                }
                if (live == 0) continue;
                quad.coverage_mask = live;

                NterpGfxStageCtx gfx_ctx{};
                gfx_ctx.stage = NterpGfxStageCtx::Stage::FRAGMENT;
                gfx_ctx.quad = &quad;
                for (uint32_t i = 0; i < pass->rt_count; ++i) {
                    gfx_ctx.rt_internal_fmt[i] = 1u;
                    gfx_ctx.rt_blend[i].blend_enable = false;
                    gfx_ctx.rt_blend[i].write_mask = pass->rts[i].write_mask ? pass->rts[i].write_mask : 0xFu;
                    for (uint8_t l = 0; l < 4u; ++l) {
                        if ((live >> l) & 1u) {
                            size_t idx = static_cast<size_t>(qy + ((l >> 1) & 1u)) * w + (qx + (l & 1u));
                            gfx_ctx.rt_color[i][l] = fb_color[i][idx];
                        }
                    }
                }
                NterpWarpState warp{};
                warp.init(fs_shader.arch, 16u);
                warp.active_mask = 0xFu;
                warp.discard_mask = static_cast<uint32_t>((~live) & 0xFu);
                if (fs_dctx.fau_words && fs_dctx.fau_word_count > 0) {
                    uint32_t n = std::min<uint32_t>(fs_dctx.fau_word_count, kNterpFauWords);
                    std::memcpy(warp.fau_uniforms, fs_dctx.fau_words, n * sizeof(uint32_t));
                }
                for (uint8_t l = 0; l < 4u; ++l) {
                    uint32_t px = qx + (l & 1u);
                    uint32_t py = qy + ((l >> 1) & 1u);
                    warp.gpr[l][59] = ((py & 0xFFFFu) << 16) | (px & 0xFFFFu);
                    warp.gpr[l][60] = ((live >> l) & 1u) ? 0x0000FFFFu : 0u;
                    warp.gpr[l][61] = 1u;
                }
                if (execute_graphics_warp(&fs_dctx, fs_shader, warp, &gfx_ctx) != 0) {
                    return -1;
                }
                for (uint32_t i = 0; i < pass->rt_count; ++i) {
                    uint32_t wm = gfx_ctx.rt_written[i] & live & ~warp.discard_mask;
                    for (uint8_t l = 0; l < 4u; ++l) {
                        if ((wm >> l) & 1u) {
                            size_t idx = static_cast<size_t>(qy + ((l >> 1) & 1u)) * w + (qx + (l & 1u));
                            fb_color[i][idx] = gfx_ctx.rt_color[i][l];
                        }
                    }
                }
            }
        }
    }

    auto to_u8 = [](float v) -> uint8_t {
        if (v <= 0.0f) return 0u;
        if (v >= 1.0f) return 255u;
        return static_cast<uint8_t>(std::lround(v * 255.0f));
    };

    for (uint32_t i = 0; i < pass->rt_count; ++i) {
        const vulkend_color_rt_t &rt = pass->rts[i];
        if (rt.store_op != VK_ATTACHMENT_STORE_OP_STORE || rt.guest_va == 0) continue;
        const uint32_t bpp = rt_fmts[i].bytes_per_block;
        if (bpp != 4u) continue;
        const uint32_t tight_stride = w * bpp;
        std::vector<uint8_t> linear(static_cast<size_t>(tight_stride) * h, 0u);
        for (size_t p = 0; p < npix; ++p) {
            linear[p * 4u + 0u] = to_u8(fb_color[i][p].x);
            linear[p * 4u + 1u] = to_u8(fb_color[i][p].y);
            linear[p * 4u + 2u] = to_u8(fb_color[i][p].z);
            linear[p * 4u + 3u] = to_u8(fb_color[i][p].w);
        }
        if (rt.block_format == VULKEND_BLOCK_AFBC || rt.block_format == VULKEND_BLOCK_AFBC_TILED) {
            vulkend_afbc_desc_t d = rt.afbc_desc;
            d.width = w; d.height = h; d.bpp = bpp;
            if (rt.block_format == VULKEND_BLOCK_AFBC_TILED) d.tiled_headers = true;
            size_t total = 0;
            if (vulkend_afbc_calc_layout(&d, nullptr, nullptr, &total) != VULKEND_FAULT_NONE) return -1;
            std::vector<uint8_t> enc(total, 0u);
            if (vulkend_afbc_encode(&d, linear.data(), tight_stride, enc.data(), enc.size()) != VULKEND_FAULT_NONE) {
                return -1;
            }
            if (!vulkend_mem_write(mem, pass->as_nr, rt.guest_va, enc.data(), enc.size()).ok) return -1;
        } else if (rt.block_format == VULKEND_BLOCK_TILED_U_INTERLEAVED) {
            uint32_t tx = (w + 15u) / 16u, ty = (h + 15u) / 16u;
            std::vector<uint8_t> tiled(static_cast<size_t>(tx) * ty * 256u * bpp, 0u);
            if (vulkend_morton_retile(linear.data(), linear.size(), tiled.data(), tiled.size(),
                                      w, h, bpp, tight_stride) != VULKEND_FAULT_NONE) {
                return -1;
            }
            if (!vulkend_mem_write(mem, pass->as_nr, rt.guest_va, tiled.data(), tiled.size()).ok) return -1;
        } else {
            uint32_t stride = rt.row_stride ? rt.row_stride : tight_stride;
            for (uint32_t y = 0; y < h; ++y) {
                if (!vulkend_mem_write(mem, pass->as_nr, rt.guest_va + static_cast<uint64_t>(y) * stride,
                                       linear.data() + static_cast<size_t>(y) * tight_stride,
                                       tight_stride).ok) {
                    return -1;
                }
            }
        }
    }
    return 0;
}

vulkend_shader_provider_ops_t nterp_make_vulkend_provider_ops() noexcept {
    vulkend_shader_provider_ops_t ops{};
    ops.name = "nterp_direct";
    ops.translate_to_spirv = nullptr;
    ops.free_spirv = nullptr;
    ops.execute_direct = adapter_execute_direct_cb;
    ops.execute_graphics_direct = adapter_execute_graphics_direct_cb;
    return ops;
}

} // namespace nterp

#include "nterp_tex_fmt.h"
#include "nterp_eval_gen.h"
#include "vulkend/vulkend_format_tile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

namespace nterp {

namespace {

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

template <unsigned MantBits>
static uint32_t f32_to_ufloat(float f) noexcept {
    static_assert(MantBits == 5u || MantBits == 6u, "only uf10 and uf11 supported");
    constexpr uint32_t kInf = 0x1Fu << MantBits;
    constexpr uint32_t kMaxFinite = (30u << MantBits) | ((1u << MantBits) - 1u);
    if (std::isnan(f)) return kInf | (1u << (MantBits - 1u));
    if (f <= 0.0f) return 0u;
    if (std::isinf(f)) return kInf;
    uint32_t bits = f32_to_bits(f);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp > 15) return kMaxFinite;
    if (exp < -14) {
        int32_t shift = (-14 - exp) + static_cast<int32_t>(23u - MantBits);
        if (shift >= 25) return 0u;
        uint32_t full = 0x800000u | mant;
        uint32_t half_lsb = 1u << (shift - 1);
        uint32_t q = (full + half_lsb) >> shift;
        return std::min<uint32_t>(q, (1u << MantBits) - 1u);
    }
    uint32_t shift = 23u - MantBits;
    uint32_t rounded = mant + (1u << (shift - 1u));
    int32_t e = exp + 15;
    uint32_t q = rounded >> shift;
    if (q >= (1u << MantBits)) {
        q = 0u;
        ++e;
        if (e >= 31) return kMaxFinite;
    }
    return (static_cast<uint32_t>(e) << MantBits) | q;
}

} // namespace

uint64_t resolve_srt_buffer_va(const vulkend_dispatch_ctx_t *dispatch,
                                      SrtCache *cache,
                                      uint32_t table_idx, uint32_t entry_idx,
                                      uint32_t *out_stride) noexcept {
    uint32_t key = (table_idx << 16) | (entry_idx & 0xFFFFu);
    size_t slot = (table_idx * 7u + entry_idx) & (SrtCache::kCap - 1u);
    if (cache && cache->valid[slot] && cache->keys[slot] == key) {
        if (out_stride) *out_stride = cache->strides[slot];
        return cache->vals[slot];
    }
    uint64_t res = 0;
    uint32_t stride = 1u;
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0) {
        if (dispatch && entry_idx < dispatch->ssbo_count) {
            res = dispatch->ssbo_vas[entry_idx];
        }
    } else {
        /* Mali CSF v10+ Resource Table Descriptor: 16 bytes (Address in bits [55:0]),
         * Buffer Descriptor: 32 bytes (Type in word 0[3:0]=9, Buffer type in word 0[7:4]:
         * 1=Simple, 3=Structure with element Stride in word 4, Size in word 1, Address in words 2..3).
         * Table 62 (0x3E) is a 1-level direct RTD lookup; tables 0..59 are 2-level. */
        uint64_t rtd = 0;
        uint32_t rtd_idx = (table_idx == 62u) ? entry_idx : table_idx;
        uint64_t rtd_va = (dispatch->srt_va & ~0xFULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
        vulkend_mem_status_t st = vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va, &rtd, 8u, VULKEND_ACCESS_READ);
        if (!st.ok || rtd == 0) {
            if (entry_idx < dispatch->ssbo_count) res = dispatch->ssbo_vas[entry_idx];
        } else if (table_idx == 62u) {
            res = rtd & 0x00FFFFFFFFFFFFFFULL;
        } else {
            uint64_t table_va = rtd & 0x00FFFFFFFFFFFFFFULL;
            uint32_t desc[5] = {};
            uint64_t entry_va = table_va + static_cast<uint64_t>(entry_idx) * 32ULL;
            st = vulkend_mem_read(dispatch->mem, dispatch->as_nr, entry_va, desc, sizeof(desc), VULKEND_ACCESS_READ);
            if (st.ok) {
                res = (static_cast<uint64_t>(desc[3]) << 32) | static_cast<uint64_t>(desc[2]);
                uint32_t desc_type = desc[0] & 0xFu;
                uint32_t buf_type = (desc[0] >> 4) & 0xFu;
                if ((desc_type == 8u || desc_type == 9u) && buf_type == 3u && desc[4] != 0u) {
                    stride = desc[4];
                }
            }
        }
    }
    if (cache) {
        cache->keys[slot] = key;
        cache->vals[slot] = res;
        cache->strides[slot] = stride;
        cache->valid[slot] = 1u;
    }
    if (out_stride) *out_stride = stride;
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

void unpack_mali_pixel(uint32_t fmt22, const uint8_t *in_buf, uint32_t bpp,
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
            case VK_FORMAT_B10G11R11_UFLOAT_PACK32: {
                /* 11-bit R [10:0] (5e+6m), 11-bit G [21:11] (5e+6m), 10-bit B [31:22] (5e+5m).
                 * Shifting into the top bits of non-negative fp16 preserves normals, subnormals, 0, Inf, NaN. */
                uint32_t p = 0;
                std::memcpy(&p, in_buf, 4u);
                raw_ch[0] = f32_to_bits(f16_to_f32(static_cast<uint16_t>(((p >> 0) & 0x7FFu) << 4)));
                raw_ch[1] = f32_to_bits(f16_to_f32(static_cast<uint16_t>(((p >> 11) & 0x7FFu) << 4)));
                raw_ch[2] = f32_to_bits(f16_to_f32(static_cast<uint16_t>(((p >> 22) & 0x3FFu) << 5)));
                raw_ch[3] = 0x3F800000u;
                break;
            }
            case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: {
                uint32_t p = 0;
                std::memcpy(&p, in_buf, 4u);
                int32_t exp = static_cast<int32_t>((p >> 27) & 0x1Fu) - 24;
                float scale = std::ldexp(1.0f, exp);
                raw_ch[0] = f32_to_bits(static_cast<float>((p >> 0) & 0x1FFu) * scale);
                raw_ch[1] = f32_to_bits(static_cast<float>((p >> 9) & 0x1FFu) * scale);
                raw_ch[2] = f32_to_bits(static_cast<float>((p >> 18) & 0x1FFu) * scale);
                raw_ch[3] = 0x3F800000u;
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

    const bool is_srgb = ((fmt22 >> 20) & 1u) != 0u;
    if (is_float && is_srgb) {
        for (uint32_t c = 0; c < 3u; ++c) {
            float v = bits_to_f32(raw_ch[c]);
            float lin = (v <= 0.04045f)
                            ? (v / 12.92f)
                            : static_cast<float>(std::pow((static_cast<double>(v) + 0.055) / 1.055, 2.4));
            raw_ch[c] = f32_to_bits(lin);
        }
    }
    for (uint32_t c = 0; c < 4u; ++c) out_rgba[c] = raw_ch[c];
    if (out_is_float) *out_is_float = is_float;
}

/**
 * Packs 4 logical RGBA 32-bit register values into raw memory bytes according to
 * the Mali pixel format code and swizzle in fmt22.
 */
void pack_mali_pixel(uint32_t fmt22, uint32_t reg_fmt, const uint32_t in_rgba[4],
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
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: {
            uint32_t p = (f32_to_ufloat<6u>(as_f32(0)) << 0) |
                         (f32_to_ufloat<6u>(as_f32(1)) << 11) |
                         (f32_to_ufloat<5u>(as_f32(2)) << 22);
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
    uint32_t tex_dim = 2; /* 0=Cube, 1=1D, 2=2D, 3=3D */
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t max_z = 1;
    uint32_t array_size = 1;
    uint32_t levels = 1;
    uint32_t sample_count = 1;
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
static thread_local std::unique_ptr<TexDescCacheEntry[]> g_tex_desc_cache;

static bool read_tex_surface_info_uncached(const vulkend_dispatch_ctx_t *dispatch,
                                           uint32_t tbl, uint32_t idx,
                                           TexSurfaceInfo *out) noexcept;

static bool read_tex_surface_info(const vulkend_dispatch_ctx_t *dispatch,
                                  uint32_t tbl, uint32_t idx,
                                  TexSurfaceInfo *out) noexcept {
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0 || !out) return false;
    if (!g_tex_desc_cache) {
        g_tex_desc_cache.reset(new (std::nothrow) TexDescCacheEntry[8192]);
        if (!g_tex_desc_cache)
            return read_tex_surface_info_uncached(dispatch, tbl, idx, out);
    }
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
    uint64_t rtd_va = (dispatch->srt_va & ~0xFULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va, &rtd, 8u, VULKEND_ACCESS_READ).ok || rtd == 0) {
        return false;
    }
    uint64_t table_va = rtd & 0x00FFFFFFFFFFFFFFULL;
    uint64_t tex_va = (tbl == 62u) ? table_va : (table_va + static_cast<uint64_t>(idx) * 32ULL);
    uint32_t tex[8] = {};
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, tex_va, tex, 32u, VULKEND_ACCESS_READ).ok) {
        return false;
    }
    out->fmt22 = (tex[0] >> 10) & 0x3FFFFFu;
    out->width = (tex[1] & 0xFFFFu) + 1u;
    out->height = ((tex[1] >> 16) & 0xFFFFu) + 1u;
    out->levels = ((tex[2] >> 16) & 0x1Fu) + 1u;
    out->sample_count = 1u << ((tex[3] >> 13) & 7u);
    out->surfaces_va = (static_cast<uint64_t>(tex[5]) << 32) | static_cast<uint64_t>(tex[4]);
    const uint32_t tex_dim = (tex[0] >> 4) & 7u; /* 0=Cube, 1=1D, 2=2D, 3=3D */
    out->tex_dim = tex_dim;
    out->array_size = (tex[6] & 0xFFFFu) + 1u;
    if (tex_dim == 0u) {
        /* Mali Cube Texture descriptors store cube count in array_size with 6 planes per cube. */
        out->array_size *= 6u;
    }
    uint32_t depth = (tex[7] & 0xFFFFu) + 1u;
    out->max_z = std::max(out->array_size, depth);

    uint32_t plane[8] = {};
    if (out->surfaces_va == 0 ||
        !vulkend_mem_read(dispatch->mem, dispatch->as_nr, out->surfaces_va, plane, 32u, VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint32_t plane_type = (plane[0] >> 4) & 0xFu;
    out->plane_ptr = (static_cast<uint64_t>(plane[3] & 0xFFFFu) << 32) | static_cast<uint64_t>(plane[2]);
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
        out->row_stride = plane[4] & 0x07FFFFFFu;
        out->slice_stride = plane[6];
    } else {
        out->clump_ord = (plane[0] >> 8) & 0xFu;
        uint32_t clump_fmt = (plane[0] >> 24) & 0xFFu;
        out->bpp = clump_format_bpp(clump_fmt);
        out->row_stride = plane[4] & 0x07FFFFFFu;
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
                              const TexSurfaceInfo &si, uint32_t x, uint32_t y, uint32_t z,
                              uint32_t sample = 0u) noexcept {
    if (si.plane_ptr == 0 || x >= si.width || y >= si.height || z >= si.max_z) return 0ULL;
    if (sample >= si.sample_count) return 0ULL;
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
            uint64_t lp = (static_cast<uint64_t>(plane[3] & 0xFFFFu) << 32) | static_cast<uint64_t>(plane[2]);
            if (lp != 0) {
                base_ptr = lp;
                clump_ord = (plane[0] >> 8) & 0xFu;
                bpp = clump_format_bpp((plane[0] >> 24) & 0xFFu);
                row_stride = plane[4] & 0x07FFFFFFu;
                slice_stride = plane[6];
                z_off = 0u;
            }
        }
    }
    /* Mali MSAA Generic Planes lay out consecutive samples spaced by slice_stride within each layer. */
    const uint64_t slice_off = (si.sample_count > 1u)
        ? (static_cast<uint64_t>(z_off) * si.sample_count + sample) * slice_stride
        : static_cast<uint64_t>(z_off) * slice_stride;
    if (clump_ord == 1u) {
        uint32_t tx = x >> 4;
        uint32_t ty = y >> 4;
        uint32_t u_idx = morton_16x16_idx(x & 15u, y & 15u);
        uint32_t t_stride = (row_stride > 0u) ? row_stride : ((si.width + 15u) / 16u) * 256u * bpp;
        return base_ptr + slice_off +
               static_cast<uint64_t>(ty) * t_stride +
               static_cast<uint64_t>(tx) * 256ULL * bpp +
               static_cast<uint64_t>(u_idx) * bpp;
    }
    if (clump_ord == 8u) {
        uint32_t tw = 0u, th = 0u;
        if (vulkend_interleaved_64k_tile_dims(bpp, &tw, &th)) {
            uint32_t tx = x / tw;
            uint32_t ty = y / th;
            uint32_t pidx = vulkend_interleaved_64k_pixel_index(x % tw, y % th, bpp);
            uint32_t t_stride = (row_stride > 0u) ? row_stride : ((si.width + tw - 1u) / tw) * 65536u;
            return base_ptr + slice_off +
                   static_cast<uint64_t>(ty) * t_stride +
                   static_cast<uint64_t>(tx) * 65536ULL +
                   static_cast<uint64_t>(pidx) * bpp;
        }
    }
    uint32_t r_stride = (row_stride > 0u) ? row_stride : si.width * bpp;
    return base_ptr + slice_off +
           static_cast<uint64_t>(y) * r_stride +
           static_cast<uint64_t>(x) * bpp;
}

static inline uint32_t unpack_tex_coord_z(uint32_t tex_dim, uint32_t zw) noexcept {
    /* Valhall LEA_TEX / LD_TEX src1 packs 3D z-slice in [15:0] and array layer in [31:16]. */
    return (tex_dim == 3u) ? (zw & 0xFFFFu) : ((zw >> 16) & 0xFFFFu);
}

bool resolve_lea_tex_addr(const vulkend_dispatch_ctx_t *dispatch,
                                 uint32_t tbl, uint32_t idx,
                                 uint32_t x, uint32_t y, uint32_t zw,
                                 uint64_t *out_va, uint32_t *out_cvt) noexcept {
    TexSurfaceInfo si{};
    if (!read_tex_surface_info(dispatch, tbl, idx, &si)) return false;
    uint32_t z = unpack_tex_coord_z(si.tex_dim, zw);
    uint32_t sample = (si.sample_count > 1u && si.tex_dim != 3u) ? (zw & 0xFFFFu) : 0u;
    if (out_cvt) *out_cvt = si.fmt22 | ((si.bpp & 0xFFu) << 24);
    if (out_va) *out_va = calc_texel_va(dispatch, si, x, y, z, sample);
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
    bool srgb_override = false;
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
static thread_local std::unique_ptr<SamplerDescCacheEntry[]> g_smp_desc_cache;

static bool read_sampler_info_uncached(const vulkend_dispatch_ctx_t *dispatch,
                                       uint64_t handle, bool wide_indices,
                                       SamplerInfo *out) noexcept;

static bool read_sampler_info(const vulkend_dispatch_ctx_t *dispatch,
                              uint64_t handle, bool wide_indices,
                              SamplerInfo *out) noexcept {
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0 || !out) return false;
    if (!g_smp_desc_cache) {
        g_smp_desc_cache.reset(new (std::nothrow) SamplerDescCacheEntry[8192]);
        if (!g_smp_desc_cache)
            return read_sampler_info_uncached(dispatch, handle, wide_indices, out);
    }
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
    uint64_t rtd_va = (dispatch->srt_va & ~0xFULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
    uint64_t rtd_entry[2] = {};
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va,
                          rtd_entry, sizeof(rtd_entry), VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint64_t table_va = rtd_entry[0] & 0x00FFFFFFFFFFFFFFULL;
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
    out->srgb_override = ((smp[0] >> 22) & 1u) != 0;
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
                              uint32_t out_rgba[4],
                              uint32_t sample = 0u) noexcept {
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
    if (si.is_afbc && si.plane_ptr != 0 &&
        (bpp == 1u || bpp == 2u || bpp == 3u || bpp == 4u || bpp == 8u || bpp == 16u)) {
        const uint32_t sb_w = (si.afbc_sb_size == 1u) ? 32u : (si.afbc_sb_size == 2u ? 64u : 16u);
        const uint32_t sb_h = (si.afbc_sb_size == 1u) ? 8u  : (si.afbc_sb_size == 2u ? 4u  : 16u);
        const uint32_t sb_cols = (si.width + sb_w - 1u) / sb_w;
        const uint32_t ux = static_cast<uint32_t>(ix);
        const uint32_t uy = static_cast<uint32_t>(iy);
        const uint32_t hidx = vulkend_afbc_header_index(ux / sb_w, uy / sb_h, sb_cols, si.afbc_tiled_hdr);
        uint64_t afbc_plane_ptr = si.plane_ptr;
        if (iz > 0 && si.array_size > 1u && si.surfaces_va != 0) {
            uint64_t layer_plane_va = si.surfaces_va +
                static_cast<uint64_t>(iz) * static_cast<uint64_t>(si.levels) * 32ULL;
            uint32_t lp_words[8] = {};
            if (vulkend_mem_read(dispatch->mem, dispatch->as_nr, layer_plane_va, lp_words, 32u, VULKEND_ACCESS_READ).ok) {
                uint64_t lp = (static_cast<uint64_t>(lp_words[3] & 0xFFFFu) << 32) | static_cast<uint64_t>(lp_words[2]);
                if (lp != 0) afbc_plane_ptr = lp;
            }
        }
        uint8_t hdr[16] = {};
        if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                              afbc_plane_ptr + static_cast<uint64_t>(hidx) * 16ULL,
                              hdr, 16u, VULKEND_ACCESS_READ).ok) {
            out_rgba[0] = out_rgba[1] = out_rgba[2] = out_rgba[3] = 0u;
            return false;
        }
        uint32_t payload_off = 0u;
        std::memcpy(&payload_off, hdr, 4u);
        bool hdr_4_7_zero = (hdr[4] == 0u && hdr[5] == 0u && hdr[6] == 0u && hdr[7] == 0u);
        if (bpp <= 4u && (payload_off == 0xFFFFFFFFu || (payload_off == 0u && hdr_4_7_zero))) {
            std::memcpy(buf, hdr + 8, bpp);
            if (payload_off == 0xFFFFFFFFu && si.afbc_ytr && bpp >= 3u) {
                uint8_t y = buf[0], u = buf[1], v = buf[2];
                buf[0] = static_cast<uint8_t>(y + u);
                buf[1] = y;
                buf[2] = static_cast<uint8_t>(y + v);
            }
        } else if (payload_off != 0u) {
            const uint32_t sub_cols = sb_w / 4u;
            const uint32_t lx = ux % sb_w;
            const uint32_t ly = uy % sb_h;
            const uint32_t target_sidx = (ly / 4u) * sub_cols + (lx / 4u);
            uint32_t tsz = 0u, sub_off = 0u, sub_bytes = 0u;
            if (vulkend_afbc_subblock_info(hdr, target_sidx, bpp, &tsz, &sub_off, &sub_bytes) == VULKEND_FAULT_NONE) {
                uint8_t sub_raw[256] = {};
                uint8_t sub_dec[256] = {};
                bool read_ok = (sub_bytes == 0u) ||
                    vulkend_mem_read(dispatch->mem, dispatch->as_nr,
                                     afbc_plane_ptr + payload_off + sub_off,
                                     sub_raw, sub_bytes, VULKEND_ACCESS_READ).ok;
                if (read_ok &&
                    vulkend_afbc_decode_subblock(tsz, sub_raw, sub_bytes, bpp, si.afbc_ytr, sub_dec) == VULKEND_FAULT_NONE) {
                    std::memcpy(buf, sub_dec + ((ly % 4u) * 4u + (lx % 4u)) * bpp, bpp);
                }
            }
        }
        unpack_mali_pixel(si.fmt22, buf, bpp, out_rgba, nullptr);
        return true;
    }
    uint64_t va = calc_texel_va(dispatch, si, static_cast<uint32_t>(ix),
                                static_cast<uint32_t>(iy),
                                static_cast<uint32_t>(iz), sample);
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

static void project_cube_coord(float rx, float ry, float rz,
                               float *out_u, float *out_v, int32_t *out_face) noexcept {
    const float ax = std::fabs(rx);
    const float ay = std::fabs(ry);
    const float az = std::fabs(rz);
    float sc = 0.0f, tc = 0.0f, ma = 1.0f;
    int32_t face = 0;
    if (ax >= ay && ax >= az) {
        ma = ax;
        if (rx >= 0.0f) { face = 0; sc = -rz; tc = -ry; }
        else            { face = 1; sc =  rz; tc = -ry; }
    } else if (ay >= ax && ay >= az) {
        ma = ay;
        if (ry >= 0.0f) { face = 2; sc =  rx; tc =  rz; }
        else            { face = 3; sc =  rx; tc = -rz; }
    } else {
        ma = az;
        if (rz >= 0.0f) { face = 4; sc =  rx; tc = -ry; }
        else            { face = 5; sc = -rx; tc = -ry; }
    }
    const float inv_ma = (ma > 0.0f) ? (0.5f / ma) : 0.0f;
    *out_u = sc * inv_ma + 0.5f;
    *out_v = tc * inv_ma + 0.5f;
    *out_face = face;
}

bool exec_tex_op(NterpWarpState &warp,
                 const NterpInsn &insn,
                 uint16_t eval_op,
                 const vulkend_dispatch_ctx_t *dispatch,
                 const NterpGfxStageCtx *gfx_ctx) noexcept {
    const uint8_t nlanes = warp.num_lanes;
    const uint32_t active = warp.active_mask;
    const uint32_t iclass = static_cast<uint32_t>((insn.raw >> 52) & 0x1Fu);
    const bool is_var_tex = (iclass == 0x13u); /* Valhall S3A: VAR_TEX[_BUF]_{SINGLE,GATHER,GRADIENT,DUAL} */
    const bool is_var_buf = is_var_tex && (((insn.raw >> 48) & 8u) == 0u);
    const bool var_src_f16 = is_var_tex && (((insn.raw >> 11) & 1u) != 0);
    const bool var_proj_en = is_var_tex && (((insn.raw >> 9) & 1u) != 0) && (((insn.raw >> 28) & 3u) != 3u);
    const char *op_name = (insn.opcode < kNterpTotalSpecs) ? kNterpOpMeta[insn.opcode].name : nullptr;
    const bool is_dual = (op_name != nullptr && std::strstr(op_name, "DUAL") != nullptr);

    const uint8_t sr_in = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint8_t sr_out = is_var_tex
        ? static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu)
        : static_cast<uint8_t>((insn.raw >> 16) & 0x3Fu);
    const bool reg_w32 = is_var_tex
        ? (((insn.raw >> 24) & 1u) != 0)
        : (((insn.raw >> 46) & 1u) != 0);
    const bool sec_w32 = is_var_tex
        ? (((insn.raw >> 25) & 1u) != 0)
        : (((insn.raw >> 47) & 1u) != 0);
    uint32_t write_mask = static_cast<uint32_t>((insn.raw >> 22) & 0xFu);
    uint32_t pri_regs = 0u;
    uint32_t sec_write_mask = 0u;
    if (is_dual) {
        const uint32_t total_regs = static_cast<uint32_t>(((insn.raw >> 36) & 7u) + 1u);
        if (is_var_tex) {
            write_mask = 0xFu;
            pri_regs = reg_w32 ? 4u : 2u;
        } else {
            if (write_mask == 0u) write_mask = 0xFu;
            const uint32_t pri_pop = static_cast<uint32_t>(__builtin_popcount(write_mask));
            pri_regs = pri_pop ? (((pri_pop - 1u) >> (reg_w32 ? 0u : 1u)) + 1u) : 0u;
        }
        const uint32_t sec_regs = (total_regs > pri_regs) ? (total_regs - pri_regs) : 0u;
        const uint32_t sec_chans = std::min<uint32_t>(4u, sec_regs << (sec_w32 ? 0u : 1u));
        sec_write_mask = sec_chans ? ((1u << sec_chans) - 1u) : 0u;
    } else if (is_var_tex) {
        const uint32_t nregs = static_cast<uint32_t>(((insn.raw >> 36) & 7u) + 1u);
        const uint32_t ncomps = std::min<uint32_t>(4u, nregs << (reg_w32 ? 0u : 1u));
        write_mask = (1u << ncomps) - 1u;
    }
    const uint32_t dim = static_cast<uint32_t>((insn.raw >> 28) & 3u);
    const bool array_en = ((insn.raw >> 10) & 1u) != 0;
    const bool wide = !is_dual && (((insn.raw >> 8) & 1u) != 0);
    const bool is_fetch = (eval_op == NTERP_EOP_TEX_FETCH);
    const bool is_gather = (eval_op == NTERP_EOP_TEX_GATHER);
    const uint8_t s0 = (insn.num_srcs >= 1u) ? insn.src[0] : 0xFFu;
    const bool s0_even_pair = ((s0 & 1u) == 0u) && (s0 < 63u || (s0 >= 0x80u && s0 < 0xBFu));
    const uint32_t gather_comp = static_cast<uint32_t>((insn.raw >> 14) & 3u);

    const uint32_t active_clamped = (nlanes >= 32u) ? active : (active & ((1u << nlanes) - 1u));
    bool have_last_handle = false;
    uint64_t last_handle = 0;
    bool last_si_ok = false;
    TexSurfaceInfo last_si{};
    bool have_last_smp = false;
    SamplerInfo last_smp{};
    for (uint32_t bm_l = active_clamped; bm_l != 0u; bm_l &= (bm_l - 1u)) {
        const uint8_t l = static_cast<uint8_t>(__builtin_ctz(bm_l));
        uint64_t handle = nterp_read_src64(warp, l, insn.src[0], insn.fau_page);
        if (!have_last_handle || handle != last_handle) {
            uint32_t tbl = 0, idx = 0;
            decode_tex_handle(handle, wide, &tbl, &idx);
            last_handle = handle;
            have_last_handle = true;
            last_si_ok = read_tex_surface_info(dispatch, tbl, idx, &last_si);
            have_last_smp = false;
        }
        TexSurfaceInfo si = last_si;
        uint32_t out_vals[4] = {0u, 0u, 0u, 0u};
        if (last_si_ok) {
            if (is_fetch) {
                int32_t x = static_cast<int32_t>(warp.gpr[l][sr_in]);
                int32_t y = (dim >= 1u && sr_in + 1u < 64u) ? static_cast<int32_t>(warp.gpr[l][sr_in + 1u]) : 0;
                int32_t z = 0;
                if ((dim == 2u || array_en)) {
                    uint32_t z_reg = sr_in + ((dim == 0u) ? 1u : 2u);
                    if (z_reg < 64u) z = static_cast<int32_t>(warp.gpr[l][z_reg]);
                }
                const bool texel_off = ((insn.raw >> 11) & 1u) != 0;
                uint32_t sample = 0u;
                if (si.sample_count > 1u) {
                    if (texel_off) {
                        uint32_t samp_reg = sr_in + ((dim == 0u) ? 1u : 2u) + (array_en ? 1u : 0u);
                        if (samp_reg < 64u) sample = (warp.gpr[l][samp_reg] >> 16) & 0xFFu;
                    } else if (!wide) {
                        sample = static_cast<uint32_t>((handle >> 40) & 0xFFu);
                    }
                }
                sample_texel_rgba(dispatch, si, x, y, z, false, out_vals, sample);
            } else if (is_gather) {
                float u = bits_to_f32(warp.gpr[l][sr_in]);
                float v = (sr_in + 1u < 64u) ? bits_to_f32(warp.gpr[l][sr_in + 1u]) : 0.0f;
                int32_t z = (array_en && sr_in + 2u < 64u) ? static_cast<int32_t>(warp.gpr[l][sr_in + 2u]) : 0;
                int32_t i0 = static_cast<int32_t>(std::floor(u * static_cast<float>(si.width) - 0.5f));
                int32_t j0 = static_cast<int32_t>(std::floor(v * static_cast<float>(si.height) - 0.5f));
                auto extract_s4_n = [](uint32_t w, uint32_t sh) -> int32_t {
                    return static_cast<int32_t>(w << (28u - sh)) >> 28;
                };
                const bool g_texel_off = ((insn.raw >> 11) & 1u) != 0;
                const uint32_t g_off_reg = sr_in + 2u + (array_en ? 1u : 0u);
                if (g_texel_off && g_off_reg < 64u) {
                    const uint32_t ow = warp.gpr[l][g_off_reg];
                    i0 += extract_s4_n(ow, 0u);
                    j0 += extract_s4_n(ow, 8u);
                } else if (!g_texel_off && !wide && s0_even_pair) {
                    const uint32_t h_hi = static_cast<uint32_t>(handle >> 32);
                    if ((h_hi & 0xFFFFF000u) == 0u) {
                        i0 += extract_s4_n(h_hi, 0u);
                        j0 += extract_s4_n(h_hi, 4u);
                    }
                }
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
                if (!have_last_smp) {
                    read_sampler_info(dispatch, handle, wide, &last_smp);
                    have_last_smp = true;
                }
                const SamplerInfo &smp = last_smp;
                if (smp.srgb_override) {
                    si.fmt22 &= ~(1u << 20);
                }
                float raw_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (is_var_tex) {
                    uint32_t ncoords = (dim == 0u) ? 1u : (dim == 1u ? 2u : 3u);
                    if (array_en && ncoords < 4u) ncoords++;
                    if (var_proj_en && ncoords < 4u) ncoords++;
                    uint32_t raw_off = (insn.num_srcs >= 3u && insn.src[2] != 0xFFu)
                        ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
                    uint32_t byte_off = is_var_buf ? raw_off : (raw_off * 16u);
                    uint32_t elem_sz = var_src_f16 ? 2u : 4u;
                    if (gfx_ctx && gfx_ctx->vary_buf && gfx_ctx->quad && gfx_ctx->vary_stride > 0u && l < 4u) {
                        const NterpQuadContext &q = *gfx_ctx->quad;
                        auto read_vf = [&](uint32_t vi, uint32_t comp) -> float {
                            size_t off = static_cast<size_t>(gfx_ctx->tri_vidx[vi]) * gfx_ctx->vary_stride +
                                         byte_off + comp * elem_sz;
                            if (off + elem_sz > gfx_ctx->vary_buf->size()) return 0.0f;
                            if (var_src_f16) {
                                uint16_t h = 0;
                                std::memcpy(&h, gfx_ctx->vary_buf->data() + off, 2u);
                                return f16_to_f32(h);
                            }
                            uint32_t w = 0;
                            std::memcpy(&w, gfx_ctx->vary_buf->data() + off, 4u);
                            return bits_to_f32(w);
                        };
                        float w0 = q.tri[0] ? q.tri[0]->inv_w : 1.0f;
                        float w1 = q.tri[1] ? q.tri[1]->inv_w : 1.0f;
                        float w2 = q.tri[2] ? q.tri[2]->inv_w : 1.0f;
                        float b0 = q.bary[l][0] * w0;
                        float b1 = q.bary[l][1] * w1;
                        float b2 = q.bary[l][2] * w2;
                        float bsum = b0 + b1 + b2;
                        float inv_bsum = (std::fabs(bsum) > 1e-12f) ? (1.0f / bsum) : 0.0f;
                        for (uint32_t c = 0; c < ncoords && c < 4u; ++c) {
                            raw_c[c] = (b0 * read_vf(0u, c) + b1 * read_vf(1u, c) + b2 * read_vf(2u, c)) * inv_bsum;
                        }
                        if (var_proj_en && ncoords >= 2u && std::fabs(raw_c[ncoords - 1u]) > 1e-12f) {
                            float inv_p = 1.0f / raw_c[ncoords - 1u];
                            for (uint32_t c = 0; c + 1u < ncoords; ++c) raw_c[c] *= inv_p;
                        }
                    } else if (gfx_ctx && gfx_ctx->quad && (!gfx_ctx->vary_buf || gfx_ctx->vary_stride == 0u) && l < 4u) {
                        /* RUN_FULLSCREEN (no varying buffer): hardware supplies pixel-center
                         * fragment coordinates (px + 0.5, py + 0.5, depth, 1.0) to VAR_TEX_SINGLE. */
                        const uint32_t px = gfx_ctx->quad->quad_x + (l & 1u);
                        const uint32_t py = gfx_ctx->quad->quad_y + ((l >> 1) & 1u);
                        raw_c[0] = static_cast<float>(px) + 0.5f;
                        raw_c[1] = static_cast<float>(py) + 0.5f;
                        raw_c[2] = gfx_ctx->quad->depth[l];
                        raw_c[3] = 1.0f;
                    }
                } else {
                    raw_c[0] = bits_to_f32(warp.gpr[l][sr_in]);
                    if (dim >= 1u && sr_in + 1u < 64u) raw_c[1] = bits_to_f32(warp.gpr[l][sr_in + 1u]);
                    if (dim >= 2u && sr_in + 2u < 64u) raw_c[2] = bits_to_f32(warp.gpr[l][sr_in + 2u]);
                    if (array_en) {
                        uint32_t z_off = (dim == 0u) ? 1u : ((dim == 1u) ? 2u : 3u);
                        if (sr_in + z_off < 64u) raw_c[z_off] = bits_to_f32(warp.gpr[l][sr_in + z_off]);
                    }
                }

                float u = raw_c[0];
                float v = (dim >= 1u) ? raw_c[1] : 0.0f;
                float sw = 0.0f;
                int32_t array_z = 0;
                const bool is_cube = (dim == 3u);
                if (is_cube) {
                    int32_t face = 0;
                    if (is_var_tex) {
                        project_cube_coord(raw_c[0], raw_c[1], raw_c[2], &u, &v, &face);
                    } else {
                        /* Non-VAR TEX_SINGLE.cube receives pre-projected (u, v) and integer face in sr_in+2. */
                        face = (sr_in + 2u < 64u) ? static_cast<int32_t>(warp.gpr[l][sr_in + 2u] & 7u) : 0;
                        if (face > 5) face = 5;
                    }
                    int32_t cube_layer = 0;
                    if (array_en) {
                        cube_layer = static_cast<int32_t>(std::floor(raw_c[3] + 0.5f));
                        if (cube_layer < 0) cube_layer = 0;
                    }
                    array_z = cube_layer * 6 + face;
                    if (static_cast<uint32_t>(array_z) >= si.max_z) {
                        array_z = static_cast<int32_t>(si.max_z - 1u);
                    }
                } else if (dim == 2u) {
                    sw = smp.normalized ? (raw_c[2] * static_cast<float>(si.max_z)) : raw_c[2];
                } else if (array_en) {
                    float z_val = (dim == 0u) ? raw_c[1] : raw_c[2];
                    array_z = static_cast<int32_t>(std::floor(z_val + 0.5f));
                    if (array_z < 0) array_z = 0;
                    if (static_cast<uint32_t>(array_z) >= si.max_z) array_z = static_cast<int32_t>(si.max_z - 1u);
                }
                float su = (smp.normalized || is_cube) ? (u * static_cast<float>(si.width)) : u;
                float sv = (dim >= 1u) ? ((smp.normalized || is_cube) ? (v * static_cast<float>(si.height)) : v) : 0.0f;
                if (!is_var_tex && !is_cube) {
                    auto extract_s4_n = [](uint32_t w, uint32_t sh) -> int32_t {
                        return static_cast<int32_t>(w << (28u - sh)) >> 28;
                    };
                    const bool s_texel_off = ((insn.raw >> 11) & 1u) != 0;
                    const bool s_compare_en = ((insn.raw >> 12) & 1u) != 0;
                    const uint32_t s_ncoords = (dim == 0u) ? 1u : (dim == 1u ? 2u : 3u);
                    const uint32_t s_off_reg = sr_in + s_ncoords + (array_en ? 1u : 0u) + (s_compare_en ? 1u : 0u);
                    if (s_texel_off && s_off_reg < 64u) {
                        const uint32_t ow = warp.gpr[l][s_off_reg];
                        su += static_cast<float>(extract_s4_n(ow, 0u));
                        if (dim >= 1u) sv += static_cast<float>(extract_s4_n(ow, 8u));
                        if (dim == 2u) sw += static_cast<float>(extract_s4_n(ow, 16u));
                    } else if (!s_texel_off && !wide && s0_even_pair) {
                        const uint32_t h_hi = static_cast<uint32_t>(handle >> 32);
                        if ((h_hi & 0xFFFFF000u) == 0u) {
                            su += static_cast<float>(extract_s4_n(h_hi, 0u));
                            if (dim >= 1u) sv += static_cast<float>(extract_s4_n(h_hi, 4u));
                            if (dim == 2u) sw += static_cast<float>(extract_s4_n(h_hi, 8u));
                        }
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
                    uint32_t dtbl = 0, didx = 0;
                    decode_tex_handle(handle, wide, &dtbl, &didx);
                    std::fprintf(stderr, "[tex_single] dim=%u arr=%d wide=%d tbl=%u idx=%u w=%u h=%u z=%u lvls=%u ss=%u ord=%u bpp=%u fmt22=0x%x u=%.6f su=%.4f az=%d wrap=(%u,%u,%u) norm=%d near=(%d,%d)\n",
                                 dim, array_en ? 1 : 0, wide ? 1 : 0, dtbl, didx, si.width, si.height, si.max_z, si.levels, si.slice_stride, si.clump_ord, si.bpp, si.fmt22,
                                 u, su, array_z, smp.wrap_s, smp.wrap_t, smp.wrap_r, smp.normalized ? 1 : 0, smp.min_nearest ? 1 : 0, smp.mag_nearest ? 1 : 0);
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
                } else if (dim == 1u || dim == 3u) {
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

        auto write_out_regs = [&](uint8_t base_sr, uint32_t wmask, bool w32, const uint32_t vals[4]) {
            if (w32) {
                uint32_t dst_off = 0u;
                for (uint32_t c = 0; c < 4u; ++c) {
                    if (((wmask >> c) & 1u) != 0u) {
                        if (base_sr + dst_off < 64u) warp.gpr[l][base_sr + dst_off] = vals[c];
                        dst_off++;
                    }
                }
            } else {
                uint16_t hvals[4] = {};
                uint32_t cnt = 0u;
                for (uint32_t c = 0; c < 4u; ++c) {
                    if (((wmask >> c) & 1u) != 0u) {
                        hvals[cnt++] = f32_to_f16(bits_to_f32(vals[c]));
                    }
                }
                for (uint32_t r = 0; r * 2u < cnt && base_sr + r < 64u; ++r) {
                    uint32_t packed = static_cast<uint32_t>(hvals[r * 2u]) |
                                      ((r * 2u + 1u < cnt) ? (static_cast<uint32_t>(hvals[r * 2u + 1u]) << 16) : 0u);
                    warp.gpr[l][base_sr + r] = packed;
                }
            }
        };
        uint32_t sec_out_vals[4] = {0u, 0u, 0u, 0u};
        if (is_dual && sec_write_mask != 0u) {
            const uint64_t sec_h = (handle >> 32) & 0xFFFFFFFFULL;
            uint32_t stbl = 0u, sidx = 0u;
            decode_tex_handle(sec_h, false, &stbl, &sidx);
            TexSurfaceInfo sec_si{};
            if (read_tex_surface_info(dispatch, stbl, sidx, &sec_si)) {
                SamplerInfo sec_smp{};
                read_sampler_info(dispatch, sec_h, false, &sec_smp);
                if (sec_smp.srgb_override) {
                    sec_si.fmt22 &= ~(1u << 20);
                }
                float raw_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (is_var_tex) {
                    uint32_t ncoords = (dim == 0u) ? 1u : (dim == 1u ? 2u : 3u);
                    if (array_en && ncoords < 4u) ncoords++;
                    if (var_proj_en && ncoords < 4u) ncoords++;
                    uint32_t raw_off = (insn.num_srcs >= 3u && insn.src[2] != 0xFFu)
                        ? nterp_read_src32(warp, l, insn.src[2], insn.fau_page) : 0u;
                    uint32_t byte_off = is_var_buf ? raw_off : (raw_off * 16u);
                    uint32_t elem_sz = var_src_f16 ? 2u : 4u;
                    if (gfx_ctx && gfx_ctx->vary_buf && gfx_ctx->quad && gfx_ctx->vary_stride > 0u && l < 4u) {
                        const NterpQuadContext &q = *gfx_ctx->quad;
                        auto read_vf = [&](uint32_t vi, uint32_t comp) -> float {
                            size_t off = static_cast<size_t>(gfx_ctx->tri_vidx[vi]) * gfx_ctx->vary_stride +
                                         byte_off + comp * elem_sz;
                            if (off + elem_sz > gfx_ctx->vary_buf->size()) return 0.0f;
                            if (var_src_f16) {
                                uint16_t h = 0;
                                std::memcpy(&h, gfx_ctx->vary_buf->data() + off, 2u);
                                return f16_to_f32(h);
                            }
                            uint32_t w = 0;
                            std::memcpy(&w, gfx_ctx->vary_buf->data() + off, 4u);
                            return bits_to_f32(w);
                        };
                        float w0 = q.tri[0] ? q.tri[0]->inv_w : 1.0f;
                        float w1 = q.tri[1] ? q.tri[1]->inv_w : 1.0f;
                        float w2 = q.tri[2] ? q.tri[2]->inv_w : 1.0f;
                        float b0 = q.bary[l][0] * w0;
                        float b1 = q.bary[l][1] * w1;
                        float b2 = q.bary[l][2] * w2;
                        float bsum = b0 + b1 + b2;
                        float inv_bsum = (std::fabs(bsum) > 1e-12f) ? (1.0f / bsum) : 0.0f;
                        for (uint32_t c = 0; c < ncoords && c < 4u; ++c) {
                            raw_c[c] = (b0 * read_vf(0u, c) + b1 * read_vf(1u, c) + b2 * read_vf(2u, c)) * inv_bsum;
                        }
                        if (var_proj_en && ncoords >= 2u && std::fabs(raw_c[ncoords - 1u]) > 1e-12f) {
                            float inv_p = 1.0f / raw_c[ncoords - 1u];
                            for (uint32_t c = 0; c + 1u < ncoords; ++c) raw_c[c] *= inv_p;
                        }
                    } else if (gfx_ctx && gfx_ctx->quad && l < 4u) {
                        raw_c[0] = static_cast<float>(gfx_ctx->quad->quad_x + (l & 1u)) + 0.5f;
                        raw_c[1] = static_cast<float>(gfx_ctx->quad->quad_y + ((l >> 1) & 1u)) + 0.5f;
                        raw_c[2] = gfx_ctx->quad->depth[l];
                        raw_c[3] = 1.0f;
                    }
                } else {
                    raw_c[0] = bits_to_f32(warp.gpr[l][sr_in]);
                    if (dim >= 1u && sr_in + 1u < 64u) raw_c[1] = bits_to_f32(warp.gpr[l][sr_in + 1u]);
                    if (dim >= 2u && sr_in + 2u < 64u) raw_c[2] = bits_to_f32(warp.gpr[l][sr_in + 2u]);
                }
                const float su = sec_smp.normalized ? (raw_c[0] * static_cast<float>(sec_si.width)) : raw_c[0];
                const float sv = (dim >= 1u) ? (sec_smp.normalized ? (raw_c[1] * static_cast<float>(sec_si.height)) : raw_c[1]) : 0.0f;
                const int32_t az = (array_en && dim == 1u)
                    ? std::clamp(static_cast<int32_t>(std::floor(raw_c[2] + 0.5f)), 0, static_cast<int32_t>(sec_si.max_z - 1u))
                    : 0;
                auto sec_tap = [&](int32_t tx, int32_t ty, uint32_t dst[4]) {
                    bool tb = false;
                    int32_t wx = apply_wrap_coord(tx, sec_si.width, sec_smp.wrap_s, &tb);
                    int32_t wy = (dim >= 1u) ? apply_wrap_coord(ty, sec_si.height, sec_smp.wrap_t, &tb) : 0;
                    if (tb) {
                        for (int c = 0; c < 4; ++c) dst[c] = sec_smp.border_rgba[c];
                    } else {
                        sample_texel_rgba(dispatch, sec_si, wx, wy, az, true, dst);
                    }
                };
                if (!sec_smp.min_nearest || !sec_smp.mag_nearest) {
                    const float fx = su - 0.5f, fy = sv - 0.5f;
                    const int32_t x0 = static_cast<int32_t>(std::floor(fx));
                    const int32_t y0 = static_cast<int32_t>(std::floor(fy));
                    const float ax = fx - static_cast<float>(x0), ay = fy - static_cast<float>(y0);
                    uint32_t t00[4], t10[4], t01[4], t11[4];
                    sec_tap(x0, y0, t00);
                    sec_tap(x0 + 1, y0, t10);
                    sec_tap(x0, y0 + 1, t01);
                    sec_tap(x0 + 1, y0 + 1, t11);
                    for (int c = 0; c < 4; ++c) {
                        const float top = bits_to_f32(t00[c]) * (1.0f - ax) + bits_to_f32(t10[c]) * ax;
                        const float bot = bits_to_f32(t01[c]) * (1.0f - ax) + bits_to_f32(t11[c]) * ax;
                        sec_out_vals[c] = f32_to_bits(top * (1.0f - ay) + bot * ay);
                    }
                } else {
                    sec_tap(static_cast<int32_t>(std::floor(su)),
                            (dim >= 1u) ? static_cast<int32_t>(std::floor(sv)) : 0,
                            sec_out_vals);
                }
            }
        }
        write_out_regs(sr_out, write_mask, reg_w32, out_vals);
        if (is_dual && sec_write_mask != 0u && sr_out + pri_regs < 64u) {
            write_out_regs(static_cast<uint8_t>(sr_out + pri_regs), sec_write_mask, sec_w32, sec_out_vals);
        }
    }
    warp.pc += 8u;
    return true;
}

uint32_t mali_pixel_fmt_bpp(uint32_t fmt22, uint32_t fallback_stride) noexcept {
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

bool gfx_buf_try_write(NterpGfxStageCtx *gfx_ctx, uint64_t va,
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

bool gfx_buf_try_read(const NterpGfxStageCtx *gfx_ctx, uint64_t va,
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

bool resolve_attr_addr(const vulkend_dispatch_ctx_t *dispatch,
                              SrtCache *srt_cache,
                              uint32_t attr_tbl, uint32_t attr_idx,
                              uint32_t vert_idx, uint32_t inst_idx,
                              uint64_t *out_va, uint32_t *out_cvt,
                              uint32_t *out_bpp,
                              bool *out_is_synth,
                              uint32_t *out_synth_val) noexcept {
    if (out_is_synth) *out_is_synth = false;
    if (out_synth_val) *out_synth_val = 0u;
    if (!dispatch || !dispatch->mem || dispatch->srt_va == 0) return false;
    uint64_t rtd = 0;
    uint32_t rtd_idx = (attr_tbl == 62u) ? attr_idx : attr_tbl;
    uint64_t rtd_va = (dispatch->srt_va & ~0xFULL) + static_cast<uint64_t>(rtd_idx) * 16ULL;
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, rtd_va, &rtd, 8u, VULKEND_ACCESS_READ).ok || rtd == 0) {
        return false;
    }
    uint64_t table_va = rtd & 0x00FFFFFFFFFFFFFFULL;
    uint64_t attr_va = (attr_tbl == 62u) ? table_va : (table_va + static_cast<uint64_t>(attr_idx) * 32ULL);
    uint32_t attr[8] = {};
    if (!vulkend_mem_read(dispatch->mem, dispatch->as_nr, attr_va, attr, 32u, VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint32_t attr_type = (attr[0] >> 4) & 0xFu;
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
    if (buf_va == 0) {
        if (attr_type == 5u) {
            /* Attribute Type 5 (1D Primitive Index Buffer) with no backing buffer:
             * non-indexed draw synthesizes vertex_id = prim_id * stride + offset. */
            const uint32_t synth_val = static_cast<uint32_t>(
                static_cast<int64_t>(offset) +
                static_cast<int64_t>(elem_idx) * static_cast<int64_t>(stride));
            const uint32_t bpp = mali_pixel_fmt_bpp(fmt22, stride);
            if (out_va) *out_va = 0ULL;
            if (out_cvt) *out_cvt = fmt22 | ((bpp & 0xFFu) << 24);
            if (out_bpp) *out_bpp = bpp;
            if (out_is_synth) *out_is_synth = true;
            if (out_synth_val) *out_synth_val = synth_val;
            return true;
        }
        return false;
    }
    uint64_t elem_va = static_cast<uint64_t>(
        static_cast<int64_t>(buf_va) + static_cast<int64_t>(offset) +
        static_cast<int64_t>(elem_idx) * static_cast<int64_t>(stride));
    uint32_t bpp = mali_pixel_fmt_bpp(fmt22, stride);
    if (out_va) *out_va = elem_va;
    if (out_cvt) *out_cvt = fmt22 | ((bpp & 0xFFu) << 24);
    if (out_bpp) *out_bpp = bpp;
    return true;
}
bool exec_ld_tex_op(NterpWarpState &warp,
                    const NterpInsn &insn,
                    bool is_imm,
                    const vulkend_dispatch_ctx_t *dispatch,
                    NterpFault *out_fault,
                    uint64_t *out_fault_va) noexcept {
    const uint8_t nlanes = warp.num_lanes;
    const uint32_t active = warp.active_mask;
    uint8_t sr_reg = (insn.dst < 64u) ? insn.dst : static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    uint32_t reg_fmt = static_cast<uint32_t>((insn.raw >> 24) & 7u);
    uint32_t vecsize = static_cast<uint32_t>(((insn.raw >> 28) & 3u) + 1u);
    for (uint8_t l = 0; l < nlanes; ++l) {
        if (((active >> l) & 1u) == 0) continue;
        uint32_t xy = (insn.num_srcs >= 1u) ? nterp_read_src32(warp, l, insn.src[0], insn.fau_page) : 0u;
        uint32_t zw = (insn.num_srcs >= 2u) ? nterp_read_src32(warp, l, insn.src[1], insn.fau_page) : 0u;
        uint32_t x = xy & 0xFFFFu;
        uint32_t y = (xy >> 16) & 0xFFFFu;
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
            return false;
        }
        uint32_t z = unpack_tex_coord_z(si.tex_dim, zw);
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
                    return false;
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
    return true;
}

uint64_t nterp_desc_cache_epoch() noexcept {
    return g_desc_cache_epoch;
}

void nterp_bump_desc_cache_epoch() noexcept {
    ++g_desc_cache_epoch;
    if (g_desc_cache_epoch == 0u) g_desc_cache_epoch = 1u;
}

} // namespace nterp

#include "vulkend/vulkend_format_tile.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {

struct FormatEntry {
    uint16_t mali_fmt;
    VkFormat vk_lin;
    VkFormat vk_srgb;
    uint8_t  bpb;
    uint8_t  bw;
    uint8_t  bh;
    bool     compressed;
    bool     depth;
    bool     stencil;
    const char *name;
};

// Authoritative Mali CSF v10+ PixelFormat -> VkFormat table (specs/csf/v10.xml :: Format).
// 116+ distinct hardware format codes; zero silent RGBA8 fallback.
static constexpr FormatEntry kMaliFormatTable[] = {
    // Compressed ETC2 / BCn / ASTC
    {  1, VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,    VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK,    8, 4, 4, true, false, false, "ETC2_RGB8" },
    {  2, VK_FORMAT_EAC_R11_UNORM_BLOCK,        VK_FORMAT_UNDEFINED,                 8, 4, 4, true, false, false, "ETC2_R11_UNORM" },
    {  3, VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,  VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK, 16, 4, 4, true, false, false, "ETC2_RGBA8" },
    {  4, VK_FORMAT_EAC_R11G11_UNORM_BLOCK,     VK_FORMAT_UNDEFINED,                16, 4, 4, true, false, false, "ETC2_RG11_UNORM" },
    {  7, VK_FORMAT_BC1_RGBA_UNORM_BLOCK,       VK_FORMAT_BC1_RGBA_SRGB_BLOCK,       8, 4, 4, true, false, false, "BC1_UNORM" },
    {  8, VK_FORMAT_BC2_UNORM_BLOCK,            VK_FORMAT_BC2_SRGB_BLOCK,           16, 4, 4, true, false, false, "BC2_UNORM" },
    {  9, VK_FORMAT_BC3_UNORM_BLOCK,            VK_FORMAT_BC3_SRGB_BLOCK,           16, 4, 4, true, false, false, "BC3_UNORM" },
    { 10, VK_FORMAT_BC4_UNORM_BLOCK,            VK_FORMAT_UNDEFINED,                 8, 4, 4, true, false, false, "BC4_UNORM" },
    { 11, VK_FORMAT_BC4_SNORM_BLOCK,            VK_FORMAT_UNDEFINED,                 8, 4, 4, true, false, false, "BC4_SNORM" },
    { 12, VK_FORMAT_BC5_UNORM_BLOCK,            VK_FORMAT_UNDEFINED,                16, 4, 4, true, false, false, "BC5_UNORM" },
    { 13, VK_FORMAT_BC5_SNORM_BLOCK,            VK_FORMAT_UNDEFINED,                16, 4, 4, true, false, false, "BC5_SNORM" },
    { 14, VK_FORMAT_BC6H_UFLOAT_BLOCK,          VK_FORMAT_UNDEFINED,                16, 4, 4, true, false, false, "BC6H_UF16" },
    { 15, VK_FORMAT_BC6H_SFLOAT_BLOCK,          VK_FORMAT_UNDEFINED,                16, 4, 4, true, false, false, "BC6H_SF16" },
    { 16, VK_FORMAT_BC7_UNORM_BLOCK,            VK_FORMAT_BC7_SRGB_BLOCK,           16, 4, 4, true, false, false, "BC7_UNORM" },
    { 17, VK_FORMAT_EAC_R11_SNORM_BLOCK,        VK_FORMAT_UNDEFINED,                 8, 4, 4, true, false, false, "ETC2_R11_SNORM" },
    { 18, VK_FORMAT_EAC_R11G11_SNORM_BLOCK,     VK_FORMAT_UNDEFINED,                16, 4, 4, true, false, false, "ETC2_RG11_SNORM" },
    { 19, VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK,  VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK,  8, 4, 4, true, false, false, "ETC2_RGB8A1" },
    { 20, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,       VK_FORMAT_ASTC_4x4_SRGB_BLOCK,      16, 4, 4, true, false, false, "ASTC_3D_LDR" },
    { 21, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,      VK_FORMAT_UNDEFINED,                16, 4, 4, true, false, false, "ASTC_3D_HDR" },
    { 22, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,       VK_FORMAT_ASTC_4x4_SRGB_BLOCK,      16, 4, 4, true, false, false, "ASTC_2D_LDR" },
    { 23, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,      VK_FORMAT_UNDEFINED,                16, 4, 4, true, false, false, "ASTC_2D_HDR" },
    { 30, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,       VK_FORMAT_ASTC_4x4_SRGB_BLOCK,      16, 4, 4, true, false, false, "ASTC_2D_NARROW" },
    { 31, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,       VK_FORMAT_ASTC_4x4_SRGB_BLOCK,      16, 4, 4, true, false, false, "ASTC_3D_NARROW" },

    // YUV / Multiplanar
    { 34, VK_FORMAT_G8B8G8R8_422_UNORM,         VK_FORMAT_UNDEFINED,                 4, 2, 1, false, false, false, "YUYV8" },
    { 35, VK_FORMAT_B8G8R8G8_422_UNORM,         VK_FORMAT_UNDEFINED,                 4, 2, 1, false, false, false, "VYUY8" },
    { 36, VK_FORMAT_G8_B8R8_2PLANE_422_UNORM,   VK_FORMAT_UNDEFINED,                 2, 2, 1, false, false, false, "Y8_UV8_422" },
    { 37, VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM,  VK_FORMAT_UNDEFINED,                 2, 2, 1, false, false, false, "Y8_U8_V8_422" },
    { 38, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,   VK_FORMAT_UNDEFINED,                 2, 2, 2, false, false, false, "Y8_UV8_420" },
    { 39, VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,  VK_FORMAT_UNDEFINED,                 2, 2, 2, false, false, false, "Y8_U8_V8_420" },
    { 46, VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16, VK_FORMAT_UNDEFINED,  4, 2, 1, false, false, false, "Y10_UV10_422" },
    { 47, VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16, VK_FORMAT_UNDEFINED,  4, 2, 2, false, false, false, "Y10_UV10_420" },
    { 53, VK_FORMAT_G16_B16R16_2PLANE_422_UNORM, VK_FORMAT_UNDEFINED,                4, 2, 1, false, false, false, "Y16_UV16_422" },
    { 55, VK_FORMAT_G16_B16R16_2PLANE_420_UNORM, VK_FORMAT_UNDEFINED,                4, 2, 2, false, false, false, "Y16_UV16_420" },

    // Packed RGB / Depth / Stencil / Shared-Exponent
    { 64, VK_FORMAT_R5G6B5_UNORM_PACK16,        VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "RGB565" },
    { 65, VK_FORMAT_R5G5B5A1_UNORM_PACK16,      VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "RGB5_A1_UNORM" },
    { 66, VK_FORMAT_A1R5G5B5_UNORM_PACK16,      VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "A1_BGR5_UNORM" },
    { 67, VK_FORMAT_A2B10G10R10_UNORM_PACK32,   VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RGB10_A2_UNORM" },
    { 68, VK_FORMAT_A2R10G10B10_UNORM_PACK32,   VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "A2_BGR10_UNORM" },
    { 69, VK_FORMAT_A2B10G10R10_SNORM_PACK32,   VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RGB10_A2_SNORM" },
    { 70, VK_FORMAT_A2R10G10B10_SNORM_PACK32,   VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "A2_BGR10_SNORM" },
    { 71, VK_FORMAT_A2B10G10R10_UINT_PACK32,    VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RGB10_A2UI" },
    { 72, VK_FORMAT_A2R10G10B10_UINT_PACK32,    VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "A2_BGR10UI" },
    { 73, VK_FORMAT_A2B10G10R10_SINT_PACK32,    VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RGB10_A2I" },
    { 74, VK_FORMAT_A2R10G10B10_SINT_PACK32,    VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "A2_BGR10I" },
    { 75, VK_FORMAT_D16_UNORM,                  VK_FORMAT_UNDEFINED,                 2, 1, 1, false, true,  false, "Z16_UNORM" },
    { 76, VK_FORMAT_D32_SFLOAT,                 VK_FORMAT_UNDEFINED,                 4, 1, 1, false, true,  false, "Z32" },
    { 77, VK_FORMAT_X8_D24_UNORM_PACK32,        VK_FORMAT_UNDEFINED,                 4, 1, 1, false, true,  false, "Z24X8_UNORM" },
    { 78, VK_FORMAT_D24_UNORM_S8_UINT,          VK_FORMAT_UNDEFINED,                 4, 1, 1, false, true,  true,  "X8Z24" },
    { 81, VK_FORMAT_R32_SINT,                   VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "R32_FIXED" },
    { 82, VK_FORMAT_R32G32_SINT,                VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RG32_FIXED" },
    { 83, VK_FORMAT_R32G32B32_SINT,             VK_FORMAT_UNDEFINED,                12, 1, 1, false, false, false, "RGB32_FIXED" },
    { 84, VK_FORMAT_R32G32B32A32_SINT,          VK_FORMAT_UNDEFINED,                16, 1, 1, false, false, false, "RGBA32_FIXED" },
    { 89, VK_FORMAT_B10G11R11_UFLOAT_PACK32,    VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "R11F_G11F_B10F" },
    { 90, VK_FORMAT_B10G11R11_UFLOAT_PACK32,    VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "B10F_G11F_R11F" },
    { 91, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,     VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "R9F_G9F_B9F_E5F" },
    { 92, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,     VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "E5F_B9F_G9F_R9F" },
    { 93, VK_FORMAT_S8_UINT,                    VK_FORMAT_UNDEFINED,                 1, 1, 1, false, false, true,  "S8" },

    // SNORM
    {  99, VK_FORMAT_R8_SNORM,                  VK_FORMAT_UNDEFINED,                 1, 1, 1, false, false, false, "R8_SNORM" },
    { 100, VK_FORMAT_R16_SNORM,                 VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "R16_SNORM" },
    { 101, VK_FORMAT_R32_SINT,                  VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "R32_SNORM" },
    { 107, VK_FORMAT_R8G8_SNORM,                VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "RG8_SNORM" },
    { 108, VK_FORMAT_R16G16_SNORM,              VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RG16_SNORM" },
    { 109, VK_FORMAT_R32G32_SINT,               VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RG32_SNORM" },
    { 115, VK_FORMAT_R8G8B8_SNORM,              VK_FORMAT_UNDEFINED,                 3, 1, 1, false, false, false, "RGB8_SNORM" },
    { 116, VK_FORMAT_R16G16B16_SNORM,           VK_FORMAT_UNDEFINED,                 6, 1, 1, false, false, false, "RGB16_SNORM" },
    { 117, VK_FORMAT_R32G32B32_SINT,            VK_FORMAT_UNDEFINED,                12, 1, 1, false, false, false, "RGB32_SNORM" },
    { 123, VK_FORMAT_R8G8B8A8_SNORM,            VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RGBA8_SNORM" },
    { 124, VK_FORMAT_R16G16B16A16_SNORM,        VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RGBA16_SNORM" },
    { 125, VK_FORMAT_R32G32B32A32_SINT,         VK_FORMAT_UNDEFINED,                16, 1, 1, false, false, false, "RGBA32_SNORM" },

    // UINT
    { 131, VK_FORMAT_R8_UINT,                   VK_FORMAT_UNDEFINED,                 1, 1, 1, false, false, false, "R8UI" },
    { 132, VK_FORMAT_R16_UINT,                  VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "R16UI" },
    { 133, VK_FORMAT_R32_UINT,                  VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "R32UI" },
    { 138, VK_FORMAT_R4G4_UNORM_PACK8,          VK_FORMAT_UNDEFINED,                 1, 1, 1, false, false, false, "RG4UI" },
    { 139, VK_FORMAT_R8G8_UINT,                 VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "RG8UI" },
    { 140, VK_FORMAT_R16G16_UINT,               VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RG16UI" },
    { 141, VK_FORMAT_R32G32_UINT,               VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RG32UI" },
    { 147, VK_FORMAT_R8G8B8_UINT,               VK_FORMAT_UNDEFINED,                 3, 1, 1, false, false, false, "RGB8UI" },
    { 148, VK_FORMAT_R16G16B16_UINT,            VK_FORMAT_UNDEFINED,                 6, 1, 1, false, false, false, "RGB16UI" },
    { 149, VK_FORMAT_R32G32B32_UINT,            VK_FORMAT_UNDEFINED,                12, 1, 1, false, false, false, "RGB32UI" },
    { 154, VK_FORMAT_R4G4B4A4_UNORM_PACK16,     VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "RGBA4UI" },
    { 155, VK_FORMAT_R8G8B8A8_UINT,             VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RGBA8UI" },
    { 156, VK_FORMAT_R16G16B16A16_UINT,         VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RGBA16UI" },
    { 157, VK_FORMAT_R32G32B32A32_UINT,         VK_FORMAT_UNDEFINED,                16, 1, 1, false, false, false, "RGBA32UI" },

    // UNORM & F32
    { 163, VK_FORMAT_R8_UNORM,                  VK_FORMAT_R8_SRGB,                   1, 1, 1, false, false, false, "R8_UNORM" },
    { 164, VK_FORMAT_R16_UNORM,                 VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "R16_UNORM" },
    { 165, VK_FORMAT_R32_UINT,                  VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "R32_UNORM" },
    { 167, VK_FORMAT_R32_SFLOAT,                VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "R32F" },
    { 170, VK_FORMAT_R4G4_UNORM_PACK8,          VK_FORMAT_UNDEFINED,                 1, 1, 1, false, false, false, "RG4_UNORM" },
    { 171, VK_FORMAT_R8G8_UNORM,                VK_FORMAT_R8G8_SRGB,                 2, 1, 1, false, false, false, "RG8_UNORM" },
    { 172, VK_FORMAT_R16G16_UNORM,              VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RG16_UNORM" },
    { 173, VK_FORMAT_R32G32_UINT,               VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RG32_UNORM" },
    { 175, VK_FORMAT_R32G32_SFLOAT,             VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RG32F" },
    { 179, VK_FORMAT_R8G8B8_UNORM,              VK_FORMAT_R8G8B8_SRGB,               3, 1, 1, false, false, false, "RGB8_UNORM" },
    { 180, VK_FORMAT_R16G16B16_UNORM,           VK_FORMAT_UNDEFINED,                 6, 1, 1, false, false, false, "RGB16_UNORM" },
    { 181, VK_FORMAT_R32G32B32_UINT,            VK_FORMAT_UNDEFINED,                12, 1, 1, false, false, false, "RGB32_UNORM" },
    { 183, VK_FORMAT_R32G32B32_SFLOAT,          VK_FORMAT_UNDEFINED,                12, 1, 1, false, false, false, "RGB32F" },
    { 186, VK_FORMAT_R4G4B4A4_UNORM_PACK16,     VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "RGBA4_UNORM" },
    { 187, VK_FORMAT_R8G8B8A8_UNORM,            VK_FORMAT_R8G8B8A8_SRGB,             4, 1, 1, false, false, false, "RGBA8_UNORM" },
    { 188, VK_FORMAT_R16G16B16A16_UNORM,        VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RGBA16_UNORM" },
    { 189, VK_FORMAT_R32G32B32A32_UINT,         VK_FORMAT_UNDEFINED,                16, 1, 1, false, false, false, "RGBA32_UNORM" },
    { 191, VK_FORMAT_R32G32B32A32_SFLOAT,       VK_FORMAT_UNDEFINED,                16, 1, 1, false, false, false, "RGBA32F" },

    // SINT & F16
    { 195, VK_FORMAT_R8_SINT,                   VK_FORMAT_UNDEFINED,                 1, 1, 1, false, false, false, "R8I" },
    { 196, VK_FORMAT_R16_SINT,                  VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "R16I" },
    { 197, VK_FORMAT_R32_SINT,                  VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "R32I" },
    { 199, VK_FORMAT_R16_SFLOAT,                VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "R16F" },
    { 203, VK_FORMAT_R8G8_SINT,                 VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "RG8I" },
    { 204, VK_FORMAT_R16G16_SINT,               VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RG16I" },
    { 205, VK_FORMAT_R32G32_SINT,               VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RG32I" },
    { 207, VK_FORMAT_R16G16_SFLOAT,             VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RG16F" },
    { 211, VK_FORMAT_R8G8B8_SINT,               VK_FORMAT_UNDEFINED,                 3, 1, 1, false, false, false, "RGB8I" },
    { 212, VK_FORMAT_R16G16B16_SINT,            VK_FORMAT_UNDEFINED,                 6, 1, 1, false, false, false, "RGB16I" },
    { 213, VK_FORMAT_R32G32B32_SINT,            VK_FORMAT_UNDEFINED,                12, 1, 1, false, false, false, "RGB32I" },
    { 215, VK_FORMAT_R16G16B16_SFLOAT,          VK_FORMAT_UNDEFINED,                 6, 1, 1, false, false, false, "RGB16F" },
    { 219, VK_FORMAT_R8G8B8A8_SINT,             VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RGBA8I" },
    { 220, VK_FORMAT_R16G16B16A16_SINT,         VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RGBA16I" },
    { 221, VK_FORMAT_R32G32B32A32_SINT,         VK_FORMAT_UNDEFINED,                16, 1, 1, false, false, false, "RGBA32I" },
    { 223, VK_FORMAT_R16G16B16A16_SFLOAT,       VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RGBA16F" },

    // Special RTZ / AU / PU / TB variants
    { 224, VK_FORMAT_R5G5B5A1_UNORM_PACK16,     VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "RGB5_A1_AU" },
    { 225, VK_FORMAT_R5G5B5A1_UNORM_PACK16,     VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "RGB5_A1_PU" },
    { 226, VK_FORMAT_R5G6B5_UNORM_PACK16,       VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "R5G6B5_AU" },
    { 227, VK_FORMAT_R5G6B5_UNORM_PACK16,       VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "R5G6B5_PU" },
    { 231, VK_FORMAT_R32_SFLOAT,                VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "R32F_RTZ" },
    { 232, VK_FORMAT_R4G4B4A4_UNORM_PACK16,     VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "RGBA4_AU" },
    { 233, VK_FORMAT_R4G4B4A4_UNORM_PACK16,     VK_FORMAT_UNDEFINED,                 2, 1, 1, false, false, false, "RGBA4_PU" },
    { 237, VK_FORMAT_R8G8B8A8_UNORM,            VK_FORMAT_R8G8B8A8_SRGB,             4, 1, 1, false, false, false, "RGBA8_TB" },
    { 238, VK_FORMAT_A2B10G10R10_UNORM_PACK32,  VK_FORMAT_UNDEFINED,                 4, 1, 1, false, false, false, "RGB10_A2_TB" },
    { 239, VK_FORMAT_R32G32_SFLOAT,             VK_FORMAT_UNDEFINED,                 8, 1, 1, false, false, false, "RG32F_RTZ" },
    { 247, VK_FORMAT_R32G32B32_SFLOAT,          VK_FORMAT_UNDEFINED,                12, 1, 1, false, false, false, "RGB32F_RTZ" },
    { 255, VK_FORMAT_R32G32B32A32_SFLOAT,       VK_FORMAT_UNDEFINED,                16, 1, 1, false, false, false, "RGBA32F_RTZ" },
};

static inline bool valid_bpp(uint32_t bpp) {
    return bpp == 1u || bpp == 2u || bpp == 4u || bpp == 8u || bpp == 16u;
}

static inline void afbc_sb_dims(vulkend_afbc_sb_size_t sb, uint32_t *w, uint32_t *h) {
    switch (sb) {
        case VULKEND_AFBC_SB_16X16: *w = 16; *h = 16; break;
        case VULKEND_AFBC_SB_32X8:  *w = 32; *h = 8;  break;
        case VULKEND_AFBC_SB_64X4:  *w = 64; *h = 4;  break;
        default:                    *w = 0;  *h = 0;  break;
    }
}

// 8x8 tiled superblock header index (AFBC v1.2+ tiled headers)
static inline uint32_t afbc_header_index(uint32_t sbx, uint32_t sby, uint32_t sb_cols, bool tiled_headers) {
    if (!tiled_headers) {
        return sby * sb_cols + sbx;
    }
    uint32_t tiles_x = (sb_cols + 7u) / 8u;
    uint32_t tx = sbx / 8u, ty = sby / 8u;
    uint32_t lx = sbx & 7u, ly = sby & 7u;
    return (ty * tiles_x + tx) * 64u + ly * 8u + lx;
}

static inline uint32_t afbc_get_subblock_size(const uint8_t hdr[16], uint32_t idx) {
    // 16 x 6-bit fields packed in header bytes 4..15 (96 bits)
    uint32_t bit = idx * 6u;
    uint32_t byte_idx = 4u + (bit / 8u);
    uint32_t shift = bit & 7u;
    uint32_t raw = static_cast<uint32_t>(hdr[byte_idx]);
    if (byte_idx + 1u < 16u) raw |= static_cast<uint32_t>(hdr[byte_idx + 1u]) << 8;
    return (raw >> shift) & 0x3Fu;
}

static inline void afbc_set_subblock_size(uint8_t hdr[16], uint32_t idx, uint32_t val6) {
    uint32_t bit = idx * 6u;
    uint32_t byte_idx = 4u + (bit / 8u);
    uint32_t shift = bit & 7u;
    val6 &= 0x3Fu;
    hdr[byte_idx] |= static_cast<uint8_t>((val6 << shift) & 0xFFu);
    if (shift > 2u && byte_idx + 1u < 16u) {
        hdr[byte_idx + 1u] |= static_cast<uint8_t>(val6 >> (8u - shift));
    }
}

// Reversible YTR transform for 3/4-byte RGB(A) pixels:
// Forward: Y = G, U = (R - G) & 0xFF, V = (B - G) & 0xFF
// Inverse: G = Y, R = (Y + U) & 0xFF, B = (Y + V) & 0xFF
static inline void ytr_forward(uint8_t *px, uint32_t bpp) {
    if (bpp < 3u || bpp > 4u) return;
    uint8_t r = px[0], g = px[1], b = px[2];
    px[0] = g;
    px[1] = static_cast<uint8_t>(r - g);
    px[2] = static_cast<uint8_t>(b - g);
}

static inline bool afbc_valid_bpp(uint32_t bpp) {
    return bpp == 1u || bpp == 2u || bpp == 3u || bpp == 4u || bpp == 8u || bpp == 16u;
}

static inline void ytr_inverse(uint8_t *px, uint32_t bpp) {
    if (bpp < 3u || bpp > 4u) return;
    uint8_t y = px[0], u = px[1], v = px[2];
    px[0] = static_cast<uint8_t>(y + u);
    px[1] = y;
    px[2] = static_cast<uint8_t>(y + v);
}

struct AfbcBitWriter {
    uint8_t *buf;
    size_t cap;
    size_t byte_pos;
    uint64_t acc;
    uint32_t acc_bits;

    AfbcBitWriter(uint8_t *b, size_t c) : buf(b), cap(c), byte_pos(0u), acc(0u), acc_bits(0u) {}

    inline bool write_bits(uint32_t val, uint32_t nbits) {
        if (nbits == 0u) return true;
        acc |= (static_cast<uint64_t>(val) & ((1ULL << nbits) - 1ULL)) << acc_bits;
        acc_bits += nbits;
        if (acc_bits >= 32u) {
            if (byte_pos + 4u <= cap) {
                uint32_t lo = static_cast<uint32_t>(acc);
                std::memcpy(buf + byte_pos, &lo, 4u);
                byte_pos += 4u;
                acc >>= 32u;
                acc_bits -= 32u;
            } else {
                while (acc_bits >= 8u) {
                    if (byte_pos >= cap) return false;
                    buf[byte_pos++] = static_cast<uint8_t>(acc & 0xFFu);
                    acc >>= 8u;
                    acc_bits -= 8u;
                }
            }
        }
        return true;
    }

    inline bool flush() {
        while (acc_bits > 0u) {
            if (byte_pos >= cap) return false;
            buf[byte_pos++] = static_cast<uint8_t>(acc & 0xFFu);
            acc >>= 8u;
            acc_bits = (acc_bits >= 8u) ? (acc_bits - 8u) : 0u;
        }
        return true;
    }
};

struct AfbcBitReader {
    const uint8_t *buf;
    size_t len;
    size_t byte_pos;
    uint64_t acc;
    uint32_t acc_bits;

    AfbcBitReader(const uint8_t *b, size_t l) : buf(b), len(l), byte_pos(0u), acc(0u), acc_bits(0u) {}

    inline void refill() {
        if (acc_bits <= 32u && byte_pos + 4u <= len) {
            uint32_t w = 0u;
            std::memcpy(&w, buf + byte_pos, 4u);
            acc |= static_cast<uint64_t>(w) << acc_bits;
            byte_pos += 4u;
            acc_bits += 32u;
        } else {
            while (acc_bits < 32u && byte_pos < len) {
                acc |= static_cast<uint64_t>(buf[byte_pos++]) << acc_bits;
                acc_bits += 8u;
            }
        }
    }

    inline bool read_bits(uint32_t nbits, uint32_t *out) {
        if (nbits == 0u) {
            *out = 0u;
            return true;
        }
        if (acc_bits < nbits) refill();
        if (acc_bits < nbits) return false;
        *out = static_cast<uint32_t>(acc & ((1ULL << nbits) - 1ULL));
        acc >>= nbits;
        acc_bits -= nbits;
        return true;
    }

    inline uint32_t read_bits_fast(uint32_t nbits, uint64_t mask) {
        if (acc_bits < nbits) refill();
        const uint32_t v = static_cast<uint32_t>(acc & mask);
        acc >>= nbits;
        acc_bits -= nbits;
        return v;
    }
};

// Persistent AFBC worker pool (v235 S4C.2a): eliminates per-call pthread_create,
// TLS allocation (_dl_allocate_tls_init), and stack munmap in afbc_encode_impl
// and vulkend_afbc_decode. Caller executes chunk 0 inline; workers execute [1..nchunks).
class AfbcThreadPool {
public:
    static AfbcThreadPool &instance() {
        static AfbcThreadPool pool;
        return pool;
    }

    uint32_t max_threads() const { return max_threads_; }

    // Runs fn(chunk_idx) for chunk_idx in [0, nchunks). Safe if called recursively
    // or concurrently (re-entrant/contended callers execute inline without blocking).
    void run(uint32_t nchunks, const std::function<void(uint32_t)> &fn) {
        if (nchunks <= 1u || max_threads_ <= 1u) {
            for (uint32_t c = 0u; c < nchunks; ++c) fn(c);
            return;
        }
        thread_local bool in_pool_call = false;
        if (in_pool_call) {
            for (uint32_t c = 0u; c < nchunks; ++c) fn(c);
            return;
        }
        std::unique_lock<std::mutex> call_lock(call_mu_, std::try_to_lock);
        if (!call_lock.owns_lock()) {
            for (uint32_t c = 0u; c < nchunks; ++c) fn(c);
            return;
        }
        in_pool_call = true;
        ensure_workers_started();
        if (workers_.empty()) {
            for (uint32_t c = 0u; c < nchunks; ++c) fn(c);
            in_pool_call = false;
            return;
        }
        const uint32_t active_workers =
            std::min<uint32_t>(nchunks - 1u, static_cast<uint32_t>(workers_.size()));
        const uint32_t total_chunks = active_workers + 1u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &fn;
            cur_chunks_ = total_chunks;
            remaining_.store(active_workers, std::memory_order_release);
            ++gen_;
        }
        cv_work_.notify_all();

        // Execute chunk 0 (and any overflow chunks if nchunks > total_chunks) inline.
        fn(0u);
        for (uint32_t c = total_chunks; c < nchunks; ++c) fn(c);

        if (remaining_.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() {
                return remaining_.load(std::memory_order_acquire) == 0u;
            });
        }
        cur_fn_ = nullptr;
        in_pool_call = false;
    }

private:
    AfbcThreadPool() {
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        max_threads_ = std::min<uint32_t>(8u, hw);
    }

    ~AfbcThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto &w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void ensure_workers_started() {
        if (started_ || max_threads_ <= 1u) return;
        started_ = true;
        const uint32_t nworkers = max_threads_ - 1u;
        workers_.reserve(nworkers);
        for (uint32_t wi = 0u; wi < nworkers; ++wi) {
            const uint32_t chunk_id = wi + 1u;
            workers_.emplace_back([this, chunk_id]() {
                uint64_t seen_gen = 0u;
                for (;;) {
                    const std::function<void(uint32_t)> *fn_ptr = nullptr;
                    uint32_t chunks = 0u;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                        if (stop_) return;
                        seen_gen = gen_;
                        fn_ptr = cur_fn_;
                        chunks = cur_chunks_;
                    }
                    if (fn_ptr && chunk_id < chunks) {
                        (*fn_ptr)(chunk_id);
                        if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                            std::lock_guard<std::mutex> lk(mu_);
                            cv_done_.notify_one();
                        }
                    }
                }
            });
        }
    }

    uint32_t max_threads_ = 1u;
    bool started_ = false;
    bool stop_ = false;
    uint64_t gen_ = 0u;
    uint32_t cur_chunks_ = 0u;
    const std::function<void(uint32_t)> *cur_fn_ = nullptr;
    std::atomic<uint32_t> remaining_{0u};
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
};

static inline uint32_t afbc_bits_for_range(uint32_t range) {
#if defined(__GNUC__) || defined(__clang__)
    return range ? (32u - static_cast<uint32_t>(__builtin_clz(range))) : 0u;
#else
    uint32_t bits = 0u;
    while (range > 0u) {
        ++bits;
        range >>= 1;
    }
    return bits;
#endif
}

// Encodes a 4x4 subblock (16 * bpp bytes in post-YTR order) using lossless per-channel
// base+delta compression when it fits in [2..63] bytes and beats uncompressed storage.
// Returns the 6-bit sz_code (0=zero, 1=uncompressed, 2..63=compressed byte count).
static bool afbc_fast_encode_enabled() {
    static const bool enabled = []() {
        const char *e = std::getenv("VULKEND_AFBC_FAST_ENCODE");
        if (!e || !e[0]) return false;
        return (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'y' || e[0] == 'Y');
    }();
    return enabled;
}

static bool afbc_bounded_fast_disabled() {
    static const bool disabled = []() {
        const char *e = std::getenv("VULKEND_AFBC_FAST_ENCODE");
        if (!e || !e[0]) return false;
        return (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N');
    }();
    return disabled;
}

static uint32_t afbc_encode_subblock_4x4(const uint8_t *sub_px,
                                         uint32_t bpp,
                                         uint8_t *out_buf,
                                         size_t out_cap,
                                         size_t *out_written,
                                         bool allow_fast,
                                         bool force_fast = false) {
    const size_t uncomp_bytes = static_cast<size_t>(16u) * bpp;
    if (force_fast || (allow_fast && afbc_fast_encode_enabled())) {
        uint64_t any = 0u;
        for (size_t i = 0u; i + 8u <= uncomp_bytes; i += 8u) {
            uint64_t w = 0u;
            std::memcpy(&w, sub_px + i, 8u);
            any |= w;
        }
        if (any == 0u) {
            *out_written = 0u;
            return 0u;
        }
        /* Fast constant-4x4 check: avoids emitting full uncompressed payload on flat
         * regions (UI/sky/cleared targets) so fast-encode stays compact and avoids
         * overflowing tightly sized guest AFBC allocations. */
        bool all_same = true;
        if (bpp == 4u) {
            uint32_t p0 = 0u;
            std::memcpy(&p0, sub_px, 4u);
            for (uint32_t i = 1u; i < 16u; ++i) {
                uint32_t pi = 0u;
                std::memcpy(&pi, sub_px + i * 4u, 4u);
                if (pi != p0) {
                    all_same = false;
                    break;
                }
            }
        } else {
            for (uint32_t i = 1u; i < 16u; ++i) {
                if (std::memcmp(sub_px, sub_px + static_cast<size_t>(i) * bpp, bpp) != 0) {
                    all_same = false;
                    break;
                }
            }
        }
        if (all_same) {
            const size_t comp_bytes = (static_cast<size_t>(bpp) * 12u + 7u) / 8u;
            if (comp_bytes >= 2u && comp_bytes <= 63u && comp_bytes < uncomp_bytes && comp_bytes <= out_cap) {
                AfbcBitWriter bw(out_buf, comp_bytes);
                bool ok = true;
                for (uint32_t c = 0u; c < bpp && ok; ++c) ok = bw.write_bits(0u, 4u);
                for (uint32_t c = 0u; c < bpp && ok; ++c) ok = bw.write_bits(sub_px[c], 8u);
                if (ok && bw.flush()) {
                    *out_written = comp_bytes;
                    return static_cast<uint32_t>(comp_bytes);
                }
            }
        }
        std::memcpy(out_buf, sub_px, uncomp_bytes);
        *out_written = uncomp_bytes;
        return 1u;
    }

    uint8_t min_v[16] = {};
    uint8_t bc[16] = {};
    uint32_t total_delta_bits = 0u;
    uint8_t or_all = 0u;
    if (bpp == 4u) {
        uint8_t lo0 = 255u, hi0 = 0u, lo1 = 255u, hi1 = 0u;
        uint8_t lo2 = 255u, hi2 = 0u, lo3 = 255u, hi3 = 0u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint8_t v0 = sub_px[i * 4u + 0u];
            const uint8_t v1 = sub_px[i * 4u + 1u];
            const uint8_t v2 = sub_px[i * 4u + 2u];
            const uint8_t v3 = sub_px[i * 4u + 3u];
            if (v0 < lo0) lo0 = v0;
            if (v0 > hi0) hi0 = v0;
            if (v1 < lo1) lo1 = v1;
            if (v1 > hi1) hi1 = v1;
            if (v2 < lo2) lo2 = v2;
            if (v2 > hi2) hi2 = v2;
            if (v3 < lo3) lo3 = v3;
            if (v3 > hi3) hi3 = v3;
        }
        or_all = static_cast<uint8_t>(hi0 | hi1 | hi2 | hi3);
        if (or_all == 0u) {
            *out_written = 0u;
            return 0u;
        }
        min_v[0] = lo0; min_v[1] = lo1; min_v[2] = lo2; min_v[3] = lo3;
        bc[0] = static_cast<uint8_t>(afbc_bits_for_range(static_cast<uint32_t>(hi0 - lo0)));
        bc[1] = static_cast<uint8_t>(afbc_bits_for_range(static_cast<uint32_t>(hi1 - lo1)));
        bc[2] = static_cast<uint8_t>(afbc_bits_for_range(static_cast<uint32_t>(hi2 - lo2)));
        bc[3] = static_cast<uint8_t>(afbc_bits_for_range(static_cast<uint32_t>(hi3 - lo3)));
        total_delta_bits = 16u * (static_cast<uint32_t>(bc[0]) + bc[1] + bc[2] + bc[3]);
    } else {
        for (uint32_t c = 0u; c < bpp; ++c) {
            uint8_t lo = 255u, hi = 0u;
            for (uint32_t i = 0u; i < 16u; ++i) {
                uint8_t v = sub_px[i * bpp + c];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            or_all |= hi;
            min_v[c] = lo;
            bc[c] = static_cast<uint8_t>(afbc_bits_for_range(static_cast<uint32_t>(hi - lo)));
            total_delta_bits += 16u * bc[c];
        }
        if (or_all == 0u) {
            *out_written = 0u;
            return 0u;
        }
    }

    const size_t total_bits = static_cast<size_t>(bpp) * 12u + total_delta_bits;
    const size_t comp_bytes = (total_bits + 7u) / 8u;
    if (comp_bytes >= 2u && comp_bytes <= 63u && comp_bytes < uncomp_bytes && comp_bytes <= out_cap) {
        AfbcBitWriter bw(out_buf, comp_bytes);
        bool ok = true;
        for (uint32_t c = 0u; c < bpp && ok; ++c) ok = bw.write_bits(bc[c], 4u);
        for (uint32_t c = 0u; c < bpp && ok; ++c) ok = bw.write_bits(min_v[c], 8u);
        if (bpp == 4u) {
            for (uint32_t c = 0u; c < 4u && ok; ++c) {
                const uint32_t bits = bc[c];
                if (bits == 0u) continue;
                const uint8_t mv = min_v[c];
                for (uint32_t i = 0u; i < 16u && ok; ++i) {
                    ok = bw.write_bits(static_cast<uint32_t>(sub_px[i * 4u + c] - mv), bits);
                }
            }
        } else {
            for (uint32_t c = 0u; c < bpp && ok; ++c) {
                const uint32_t bits = bc[c];
                if (bits == 0u) continue;
                const uint8_t mv = min_v[c];
                for (uint32_t i = 0u; i < 16u && ok; ++i) {
                    ok = bw.write_bits(static_cast<uint32_t>(sub_px[i * bpp + c] - mv), bits);
                }
            }
        }
        if (ok && bw.flush()) {
            *out_written = comp_bytes;
            return static_cast<uint32_t>(comp_bytes);
        }
    }

    std::memcpy(out_buf, sub_px, uncomp_bytes);
    *out_written = uncomp_bytes;
    return 1u;
}

} // namespace

namespace {

struct MortonLut16x16 {
    uint8_t idx[16][16];
    int32_t idx32[16][16];

    constexpr MortonLut16x16() : idx{}, idx32{} {
        for (uint32_t ly = 0; ly < 16u; ++ly) {
            for (uint32_t lx = 0; lx < 16u; ++lx) {
                uint32_t yx = ly ^ lx;
                uint32_t m = ((ly & 1u) << 0) | ((yx & 1u) << 1) |
                             ((ly & 2u) << 1) | ((yx & 2u) << 2) |
                             ((ly & 4u) << 2) | ((yx & 4u) << 3) |
                             ((ly & 8u) << 3) | ((yx & 8u) << 4);
                idx[ly][lx] = static_cast<uint8_t>(m);
                idx32[ly][lx] = static_cast<int32_t>(m);
            }
        }
    }
};

constexpr MortonLut16x16 kMortonLut{};

struct Px16 { uint64_t lo, hi; };

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static void detile_full_16x16_bpp4_avx2(const uint8_t *tile_ptr,
                                        uint8_t *dst_base,
                                        uint32_t linear_row_stride) {
    const auto *src32 = reinterpret_cast<const int *>(tile_ptr);
    for (uint32_t ly = 0; ly < 16u; ++ly) {
        const __m256i idx_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&kMortonLut.idx32[ly][0]));
        const __m256i idx_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&kMortonLut.idx32[ly][8]));
        const __m256i v_lo = _mm256_i32gather_epi32(src32, idx_lo, 4);
        const __m256i v_hi = _mm256_i32gather_epi32(src32, idx_hi, 4);
        uint8_t *dst_row = dst_base + static_cast<size_t>(ly) * linear_row_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_row), v_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_row + 32u), v_hi);
    }
}

static bool host_has_avx2() {
    static const bool avail = (__builtin_cpu_supports("avx2") != 0);
    return avail;
}
#endif

template <typename T>
static inline void detile_tile_typed(const uint8_t *tile_ptr,
                                     uint8_t *linear_dst,
                                     uint32_t linear_row_stride,
                                     uint32_t x0, uint32_t x_end,
                                     uint32_t y0, uint32_t y_end) {
    const auto *t_src = reinterpret_cast<const T *>(tile_ptr);
    for (uint32_t y = y0; y < y_end; ++y) {
        uint8_t *dst_row = linear_dst + static_cast<size_t>(y) * linear_row_stride + static_cast<size_t>(x0) * sizeof(T);
        const uint8_t *lut_row = kMortonLut.idx[y & 15u];
        const uint32_t n = x_end - x0;
        for (uint32_t lx = 0; lx < n; ++lx) {
            T val;
            std::memcpy(&val, t_src + lut_row[lx], sizeof(T));
            std::memcpy(dst_row + static_cast<size_t>(lx) * sizeof(T), &val, sizeof(T));
        }
    }
}

template <typename T>
static inline void retile_tile_typed(const uint8_t *linear_src,
                                     uint8_t *tile_ptr,
                                     uint32_t linear_row_stride,
                                     uint32_t x0, uint32_t x_end,
                                     uint32_t y0, uint32_t y_end) {
    auto *t_dst = reinterpret_cast<T *>(tile_ptr);
    for (uint32_t y = y0; y < y_end; ++y) {
        const uint8_t *src_row = linear_src + static_cast<size_t>(y) * linear_row_stride + static_cast<size_t>(x0) * sizeof(T);
        const uint8_t *lut_row = kMortonLut.idx[y & 15u];
        const uint32_t n = x_end - x0;
        for (uint32_t lx = 0; lx < n; ++lx) {
            T val;
            std::memcpy(&val, src_row + static_cast<size_t>(lx) * sizeof(T), sizeof(T));
            std::memcpy(t_dst + lut_row[lx], &val, sizeof(T));
        }
    }
}

} // namespace


extern "C" {

size_t vulkend_supported_format_count(void) {
    return sizeof(kMaliFormatTable) / sizeof(kMaliFormatTable[0]);
}

vulkend_fault_kind_t vulkend_lookup_mali_format(uint16_t mali_format,
                                                bool srgb,
                                                vulkend_format_info_t *out) {
    if (!out) return VULKEND_FAULT_DATA_INVALID;
    struct MaliFmtLut { int16_t idx[256]; };
    static const MaliFmtLut kLut = []() {
        MaliFmtLut lut{};
        for (int i = 0; i < 256; ++i) lut.idx[i] = -1;
        const size_t n = sizeof(kMaliFormatTable) / sizeof(kMaliFormatTable[0]);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t f = kMaliFormatTable[i].mali_fmt;
            if (f < 256u && lut.idx[f] == -1) {
                lut.idx[f] = static_cast<int16_t>(i);
            }
        }
        return lut;
    }();
    auto fill_out = [&](const auto &e) -> vulkend_fault_kind_t {
        VkFormat vk = (srgb && e.vk_srgb != VK_FORMAT_UNDEFINED) ? e.vk_srgb : e.vk_lin;
        if (srgb && e.vk_srgb == VK_FORMAT_UNDEFINED) {
            return VULKEND_FAULT_DATA_INVALID;
        }
        out->mali_format = e.mali_fmt;
        out->vk_format = vk;
        out->bytes_per_block = e.bpb;
        out->block_w = e.bw;
        out->block_h = e.bh;
        out->is_compressed = e.compressed;
        out->is_depth = e.depth;
        out->is_stencil = e.stencil;
        out->is_srgb = srgb;
        out->name = e.name;
        return VULKEND_FAULT_NONE;
    };
    if (mali_format < 256u) {
        const int16_t i = kLut.idx[mali_format];
        if (i >= 0) return fill_out(kMaliFormatTable[i]);
        std::memset(out, 0, sizeof(*out));
        return VULKEND_FAULT_DATA_INVALID;
    }
    for (const auto &e : kMaliFormatTable) {
        if (e.mali_fmt == mali_format) {
            return fill_out(e);
        }
    }
    std::memset(out, 0, sizeof(*out));
    return VULKEND_FAULT_DATA_INVALID;
}

uint32_t vulkend_morton_16x16_index(uint32_t lx, uint32_t ly) {
    return kMortonLut.idx[ly & 15u][lx & 15u];
}

vulkend_fault_kind_t vulkend_morton_detile_strided(const uint8_t *tiled_src,
                                                   size_t tiled_size,
                                                   uint8_t *linear_dst,
                                                   size_t linear_size,
                                                   uint32_t width,
                                                   uint32_t height,
                                                   uint32_t bpp,
                                                   uint32_t tiled_row_stride,
                                                   uint32_t linear_row_stride) {
    if (!tiled_src || !linear_dst || width == 0 || height == 0 || !valid_bpp(bpp)) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    if (linear_row_stride < width * bpp) return VULKEND_FAULT_DATA_INVALID;
    const uint32_t tiles_x = (width + 15u) / 16u;
    const uint32_t tiles_y = (height + 15u) / 16u;
    const size_t tile_bytes = static_cast<size_t>(256u) * bpp;
    const size_t min_row_pitch = static_cast<size_t>(tiles_x) * tile_bytes;
    const size_t row_pitch = (tiled_row_stride >= min_row_pitch)
                                 ? static_cast<size_t>(tiled_row_stride)
                                 : min_row_pitch;
    const size_t req_tiled = static_cast<size_t>(tiles_y - 1u) * row_pitch + min_row_pitch;
    const size_t req_linear = static_cast<size_t>(height - 1u) * linear_row_stride + static_cast<size_t>(width) * bpp;
    if (tiled_size < req_tiled || linear_size < req_linear) {
        return VULKEND_FAULT_DATA_INVALID;
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_avx2 = (bpp == 4u) && host_has_avx2();
#endif
    for (uint32_t ty = 0; ty < tiles_y; ++ty) {
        const uint32_t y0 = ty * 16u;
        const uint32_t y_end = std::min(y0 + 16u, height);
        const bool full_y = (y_end - y0) == 16u;
        const uint8_t *tile_row_base = tiled_src + static_cast<size_t>(ty) * row_pitch;
        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            const uint32_t x0 = tx * 16u;
            const uint32_t x_end = std::min(x0 + 16u, width);
            const uint8_t *tile_ptr = tile_row_base + static_cast<size_t>(tx) * tile_bytes;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (use_avx2 && full_y && (x_end - x0) == 16u) {
                uint8_t *dst_base = linear_dst + static_cast<size_t>(y0) * linear_row_stride +
                                    static_cast<size_t>(x0) * 4u;
                detile_full_16x16_bpp4_avx2(tile_ptr, dst_base, linear_row_stride);
                continue;
            }
#else
            (void)full_y;
#endif
            switch (bpp) {
                case 1u:  detile_tile_typed<uint8_t>(tile_ptr, linear_dst, linear_row_stride, x0, x_end, y0, y_end); break;
                case 2u:  detile_tile_typed<uint16_t>(tile_ptr, linear_dst, linear_row_stride, x0, x_end, y0, y_end); break;
                case 4u:  detile_tile_typed<uint32_t>(tile_ptr, linear_dst, linear_row_stride, x0, x_end, y0, y_end); break;
                case 8u:  detile_tile_typed<uint64_t>(tile_ptr, linear_dst, linear_row_stride, x0, x_end, y0, y_end); break;
                case 16u: detile_tile_typed<Px16>(tile_ptr, linear_dst, linear_row_stride, x0, x_end, y0, y_end); break;
                default: break;
            }
        }
    }
    return VULKEND_FAULT_NONE;
}

vulkend_fault_kind_t vulkend_morton_detile(const uint8_t *tiled_src,
                                           size_t tiled_size,
                                           uint8_t *linear_dst,
                                           size_t linear_size,
                                           uint32_t width,
                                           uint32_t height,
                                           uint32_t bpp,
                                           uint32_t linear_row_stride) {
    return vulkend_morton_detile_strided(tiled_src, tiled_size, linear_dst, linear_size,
                                         width, height, bpp, 0u, linear_row_stride);
}

vulkend_fault_kind_t vulkend_morton_retile_strided(const uint8_t *linear_src,
                                                   size_t linear_size,
                                                   uint8_t *tiled_dst,
                                                   size_t tiled_size,
                                                   uint32_t width,
                                                   uint32_t height,
                                                   uint32_t bpp,
                                                   uint32_t linear_row_stride,
                                                   uint32_t tiled_row_stride) {
    if (!linear_src || !tiled_dst || width == 0 || height == 0 || !valid_bpp(bpp)) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    if (linear_row_stride < width * bpp) return VULKEND_FAULT_DATA_INVALID;
    const uint32_t tiles_x = (width + 15u) / 16u;
    const uint32_t tiles_y = (height + 15u) / 16u;
    const size_t tile_bytes = static_cast<size_t>(256u) * bpp;
    const size_t min_row_pitch = static_cast<size_t>(tiles_x) * tile_bytes;
    const size_t row_pitch = (tiled_row_stride >= min_row_pitch)
                                 ? static_cast<size_t>(tiled_row_stride)
                                 : min_row_pitch;
    const size_t req_tiled = static_cast<size_t>(tiles_y - 1u) * row_pitch + min_row_pitch;
    const size_t req_linear = static_cast<size_t>(height - 1u) * linear_row_stride + static_cast<size_t>(width) * bpp;
    if (tiled_size < req_tiled || linear_size < req_linear) {
        return VULKEND_FAULT_DATA_INVALID;
    }

    for (uint32_t ty = 0; ty < tiles_y; ++ty) {
        const uint32_t y0 = ty * 16u;
        const uint32_t y_end = std::min(y0 + 16u, height);
        uint8_t *tile_row_base = tiled_dst + static_cast<size_t>(ty) * row_pitch;
        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            const uint32_t x0 = tx * 16u;
            const uint32_t x_end = std::min(x0 + 16u, width);
            uint8_t *tile_ptr = tile_row_base + static_cast<size_t>(tx) * tile_bytes;
            switch (bpp) {
                case 1u:  retile_tile_typed<uint8_t>(linear_src, tile_ptr, linear_row_stride, x0, x_end, y0, y_end); break;
                case 2u:  retile_tile_typed<uint16_t>(linear_src, tile_ptr, linear_row_stride, x0, x_end, y0, y_end); break;
                case 4u:  retile_tile_typed<uint32_t>(linear_src, tile_ptr, linear_row_stride, x0, x_end, y0, y_end); break;
                case 8u:  retile_tile_typed<uint64_t>(linear_src, tile_ptr, linear_row_stride, x0, x_end, y0, y_end); break;
                case 16u: retile_tile_typed<Px16>(linear_src, tile_ptr, linear_row_stride, x0, x_end, y0, y_end); break;
                default: break;
            }
        }
    }
    return VULKEND_FAULT_NONE;
}

vulkend_fault_kind_t vulkend_morton_retile(const uint8_t *linear_src,
                                           size_t linear_size,
                                           uint8_t *tiled_dst,
                                           size_t tiled_size,
                                           uint32_t width,
                                           uint32_t height,
                                           uint32_t bpp,
                                           uint32_t linear_row_stride) {
    return vulkend_morton_retile_strided(linear_src, linear_size, tiled_dst, tiled_size,
                                         width, height, bpp, linear_row_stride, 0u);
}

size_t vulkend_surface_guest_byte_size(const vulkend_surface_layout_t *layout) {
    if (!layout || layout->width == 0u || layout->height == 0u || layout->bpp == 0u) return 0u;
    if (layout->block_format == VULKEND_BLOCK_AFBC || layout->block_format == VULKEND_BLOCK_AFBC_TILED) {
        vulkend_afbc_desc_t d = layout->afbc;
        if (d.width == 0u) d.width = layout->width;
        if (d.height == 0u) d.height = layout->height;
        d.bpp = layout->bpp;
        if (layout->block_format == VULKEND_BLOCK_AFBC_TILED) d.tiled_headers = true;
        size_t hdr = 0u, body = 0u, total = 0u;
        if (vulkend_afbc_calc_layout(&d, &hdr, &body, &total) == VULKEND_FAULT_NONE) {
            return total;
        }
        return 0u;
    }
    if (layout->block_format == VULKEND_BLOCK_TILED_U_INTERLEAVED) {
        const uint32_t tx = (layout->width + 15u) / 16u;
        const uint32_t ty = (layout->height + 15u) / 16u;
        const size_t min_pitch = static_cast<size_t>(tx) * 256u * layout->bpp;
        const size_t row_pitch = (layout->guest_row_stride >= min_pitch)
                                     ? static_cast<size_t>(layout->guest_row_stride)
                                     : min_pitch;
        return static_cast<size_t>(ty) * row_pitch;
    }
    if (layout->block_format == VULKEND_BLOCK_INTERLEAVED_64K) {
        uint32_t tw = 0u, th = 0u;
        if (!vulkend_interleaved_64k_tile_dims(layout->bpp, &tw, &th)) return 0u;
        const uint32_t tx = (layout->width + tw - 1u) / tw;
        const uint32_t ty = (layout->height + th - 1u) / th;
        const size_t min_pitch = static_cast<size_t>(tx) * 65536u;
        const size_t row_pitch = (layout->guest_row_stride >= min_pitch)
                                     ? static_cast<size_t>(layout->guest_row_stride)
                                     : min_pitch;
        return static_cast<size_t>(ty) * row_pitch;
    }
    const size_t stride = layout->guest_row_stride
                              ? static_cast<size_t>(layout->guest_row_stride)
                              : (static_cast<size_t>(layout->width) * layout->bpp);
    return static_cast<size_t>(layout->height) * stride;
}

bool vulkend_interleaved_64k_tile_dims(uint32_t bpp, uint32_t *out_w, uint32_t *out_h) {
    uint32_t tw = 0, th = 0;
    switch (bpp) {
        case 1u:  tw = 256u; th = 256u; break;
        case 2u:  tw = 256u; th = 128u; break;
        case 4u:  tw = 128u; th = 128u; break;
        case 8u:  tw = 128u; th = 64u;  break;
        case 16u: tw = 64u;  th = 64u;  break;
        default:  return false;
    }
    if (out_w) *out_w = tw;
    if (out_h) *out_h = th;
    return true;
}

uint32_t vulkend_interleaved_64k_pixel_index(uint32_t lx, uint32_t ly, uint32_t bpp) {
    uint32_t wx = 0, hy = 0;
    switch (bpp) {
        case 1u:  wx = 8u; hy = 8u; break;
        case 2u:  wx = 8u; hy = 7u; break;
        case 4u:  wx = 7u; hy = 7u; break;
        case 8u:  wx = 7u; hy = 6u; break;
        case 16u: wx = 6u; hy = 6u; break;
        default:  return 0u;
    }
    const uint32_t ux = lx & ((1u << wx) - 1u);
    const uint32_t uy = ly & ((1u << hy) - 1u);
    const uint32_t yx = uy ^ ux;
    uint32_t m = 0u;
    for (uint32_t i = 0u; i < hy; ++i) {
        m |= ((uy >> i) & 1u) << (2u * i);
        m |= ((yx >> i) & 1u) << (2u * i + 1u);
    }
    if (wx > hy) {
        m |= ((ux >> hy) & 1u) << (2u * hy);
    }
    return m;
}

vulkend_fault_kind_t vulkend_interleaved_64k_detile(const uint8_t *tiled_src,
                                                    size_t tiled_size,
                                                    uint8_t *linear_dst,
                                                    size_t linear_size,
                                                    uint32_t width,
                                                    uint32_t height,
                                                    uint32_t bpp,
                                                    uint32_t tiled_row_stride,
                                                    uint32_t linear_row_stride) {
    uint32_t tw = 0, th = 0;
    if (!tiled_src || !linear_dst || width == 0u || height == 0u ||
        !vulkend_interleaved_64k_tile_dims(bpp, &tw, &th)) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    if (linear_row_stride < width * bpp ||
        linear_size < static_cast<size_t>(height) * linear_row_stride) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    const uint32_t tiles_x = (width + tw - 1u) / tw;
    const uint32_t tiles_y = (height + th - 1u) / th;
    const size_t tile_bytes = 65536u;
    const size_t row_pitch = (tiled_row_stride >= tiles_x * tile_bytes)
        ? static_cast<size_t>(tiled_row_stride)
        : static_cast<size_t>(tiles_x) * tile_bytes;
    if (tiled_size < static_cast<size_t>(tiles_y) * row_pitch) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    for (uint32_t ty = 0u; ty < tiles_y; ++ty) {
        const uint32_t y0 = ty * th;
        const uint32_t y_end = std::min(y0 + th, height);
        for (uint32_t tx = 0u; tx < tiles_x; ++tx) {
            const uint32_t x0 = tx * tw;
            const uint32_t x_end = std::min(x0 + tw, width);
            const uint8_t *tile_ptr = tiled_src + static_cast<size_t>(ty) * row_pitch +
                                      static_cast<size_t>(tx) * tile_bytes;
            for (uint32_t py = y0; py < y_end; ++py) {
                uint8_t *dst_row = linear_dst + static_cast<size_t>(py) * linear_row_stride;
                const uint32_t ly = py - y0;
                for (uint32_t px = x0; px < x_end; ++px) {
                    const uint32_t pidx = vulkend_interleaved_64k_pixel_index(px - x0, ly, bpp);
                    std::memcpy(dst_row + static_cast<size_t>(px) * bpp,
                                tile_ptr + static_cast<size_t>(pidx) * bpp, bpp);
                }
            }
        }
    }
    return VULKEND_FAULT_NONE;
}

vulkend_fault_kind_t vulkend_interleaved_64k_retile(const uint8_t *linear_src,
                                                    size_t linear_size,
                                                    uint8_t *tiled_dst,
                                                    size_t tiled_size,
                                                    uint32_t width,
                                                    uint32_t height,
                                                    uint32_t bpp,
                                                    uint32_t linear_row_stride,
                                                    uint32_t tiled_row_stride) {
    uint32_t tw = 0, th = 0;
    if (!linear_src || !tiled_dst || width == 0u || height == 0u ||
        !vulkend_interleaved_64k_tile_dims(bpp, &tw, &th)) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    if (linear_row_stride < width * bpp ||
        linear_size < static_cast<size_t>(height) * linear_row_stride) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    const uint32_t tiles_x = (width + tw - 1u) / tw;
    const uint32_t tiles_y = (height + th - 1u) / th;
    const size_t tile_bytes = 65536u;
    const size_t row_pitch = (tiled_row_stride >= tiles_x * tile_bytes)
        ? static_cast<size_t>(tiled_row_stride)
        : static_cast<size_t>(tiles_x) * tile_bytes;
    const size_t needed = static_cast<size_t>(tiles_y) * row_pitch;
    if (tiled_size < needed) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    std::memset(tiled_dst, 0, needed);
    for (uint32_t ty = 0u; ty < tiles_y; ++ty) {
        const uint32_t y0 = ty * th;
        const uint32_t y_end = std::min(y0 + th, height);
        for (uint32_t tx = 0u; tx < tiles_x; ++tx) {
            const uint32_t x0 = tx * tw;
            const uint32_t x_end = std::min(x0 + tw, width);
            uint8_t *tile_ptr = tiled_dst + static_cast<size_t>(ty) * row_pitch +
                                static_cast<size_t>(tx) * tile_bytes;
            for (uint32_t py = y0; py < y_end; ++py) {
                const uint8_t *src_row = linear_src + static_cast<size_t>(py) * linear_row_stride;
                const uint32_t ly = py - y0;
                for (uint32_t px = x0; px < x_end; ++px) {
                    const uint32_t pidx = vulkend_interleaved_64k_pixel_index(px - x0, ly, bpp);
                    std::memcpy(tile_ptr + static_cast<size_t>(pidx) * bpp,
                                src_row + static_cast<size_t>(px) * bpp, bpp);
                }
            }
        }
    }
    return VULKEND_FAULT_NONE;
}

vulkend_fault_kind_t vulkend_afbc_calc_layout(const vulkend_afbc_desc_t *desc,
                                              size_t *out_header_bytes,
                                              size_t *out_body_offset,
                                              size_t *out_total_bytes) {
    if (!desc || desc->width == 0 || desc->height == 0 || !afbc_valid_bpp(desc->bpp)) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    uint32_t sb_w = 0, sb_h = 0;
    afbc_sb_dims(desc->sb_size, &sb_w, &sb_h);
    if (sb_w == 0) return VULKEND_FAULT_DATA_INVALID;

    uint32_t sb_cols = (desc->width + sb_w - 1u) / sb_w;
    uint32_t sb_rows = (desc->height + sb_h - 1u) / sb_h;
    uint32_t hdr_slots = desc->tiled_headers
        ? (((sb_cols + 7u) / 8u) * 8u) * (((sb_rows + 7u) / 8u) * 8u)
        : (sb_cols * sb_rows);

    size_t hdr_bytes = static_cast<size_t>(hdr_slots) * 16u;
    size_t align = desc->tiled_headers ? 4096u : 64u;
    size_t body_off = (hdr_bytes + align - 1u) & ~(align - 1u);
    size_t body_bytes = static_cast<size_t>(sb_cols) * sb_rows * 256u * desc->bpp;
    if (out_header_bytes) *out_header_bytes = hdr_bytes;
    if (out_body_offset)  *out_body_offset = body_off;
    if (out_total_bytes)  *out_total_bytes = body_off + body_bytes;
    return VULKEND_FAULT_NONE;
}

vulkend_fault_kind_t vulkend_afbc_validate_headers(const vulkend_afbc_desc_t *desc,
                                                   const uint8_t *hdr_buf,
                                                   size_t hdr_size,
                                                   size_t max_surface_bytes,
                                                   size_t *out_required_bytes,
                                                   vulkend_afbc_hdr_diag_t *out_diag) {
    if (out_diag) std::memset(out_diag, 0, sizeof(*out_diag));
    if (!desc || !hdr_buf) {
        if (out_diag) out_diag->reason = 1u;
        return VULKEND_FAULT_DATA_INVALID;
    }
    size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
    auto st = vulkend_afbc_calc_layout(desc, &hdr_bytes, &body_off, &total_bytes);
    if (st != VULKEND_FAULT_NONE || hdr_size < hdr_bytes) {
        if (out_diag) {
            out_diag->body_off = body_off;
            out_diag->bound_bytes = max_surface_bytes;
            out_diag->reason = 1u;
        }
        return VULKEND_FAULT_DATA_INVALID;
    }
    uint32_t sb_w = 0, sb_h = 0;
    afbc_sb_dims(desc->sb_size, &sb_w, &sb_h);
    const uint32_t sb_cols = (desc->width + sb_w - 1u) / sb_w;
    const uint32_t sb_rows = (desc->height + sb_h - 1u) / sb_h;
    const uint32_t num_subs = (sb_w / 4u) * (sb_h / 4u);

    size_t max_end = body_off;
    for (uint32_t sby = 0u; sby < sb_rows; ++sby) {
        for (uint32_t sbx = 0u; sbx < sb_cols; ++sbx) {
            const uint32_t hidx = afbc_header_index(sbx, sby, sb_cols, desc->tiled_headers);
            const size_t hoff = static_cast<size_t>(hidx) * 16u;
            if (hoff + 16u > hdr_size) {
                if (out_diag) {
                    out_diag->first_bad_sbx = sbx;
                    out_diag->first_bad_sby = sby;
                    out_diag->body_off = body_off;
                    out_diag->bound_bytes = max_surface_bytes;
                    out_diag->reason = 1u;
                }
                return VULKEND_FAULT_DATA_INVALID;
            }
            const uint8_t *hdr = hdr_buf + hoff;
            uint32_t payload_off = 0u;
            std::memcpy(&payload_off, hdr, 4u);
            const bool hdr_4_7_zero = (hdr[4] == 0u && hdr[5] == 0u && hdr[6] == 0u && hdr[7] == 0u);
            const bool is_solid_hdr =
                (desc->bpp <= 8u && (payload_off == 0xFFFFFFFFu || (payload_off == 0u && hdr_4_7_zero))) ||
                (desc->bpp <= 16u && payload_off == 0u && hdr_4_7_zero);
            if (is_solid_hdr) continue;

            if (payload_off < body_off) {
                if (out_diag) {
                    out_diag->first_bad_sbx = sbx;
                    out_diag->first_bad_sby = sby;
                    out_diag->first_bad_poff = payload_off;
                    out_diag->body_off = body_off;
                    out_diag->bound_bytes = max_surface_bytes;
                    out_diag->reason = 2u;
                }
                return VULKEND_FAULT_DATA_INVALID;
            }
            uint32_t sb_bytes = 0u;
            for (uint32_t s = 0u; s < num_subs; ++s) {
                const uint32_t sz_code = afbc_get_subblock_size(hdr, s);
                sb_bytes += (sz_code == 1u) ? (16u * desc->bpp) : sz_code;
            }
            const size_t end_off = static_cast<size_t>(payload_off) + static_cast<size_t>(sb_bytes);
            if (end_off < static_cast<size_t>(payload_off) || end_off > max_surface_bytes) {
                if (out_diag) {
                    out_diag->first_bad_sbx = sbx;
                    out_diag->first_bad_sby = sby;
                    out_diag->first_bad_poff = payload_off;
                    out_diag->first_bad_sb_bytes = sb_bytes;
                    out_diag->body_off = body_off;
                    out_diag->bound_bytes = max_surface_bytes;
                    out_diag->reason = 3u;
                }
                return VULKEND_FAULT_DATA_INVALID;
            }
            if (end_off > max_end) max_end = end_off;
        }
    }
    if (out_required_bytes) *out_required_bytes = max_end;
    if (out_diag) {
        out_diag->body_off = body_off;
        out_diag->bound_bytes = max_surface_bytes;
        out_diag->reason = 0u;
    }
    return VULKEND_FAULT_NONE;
}

vulkend_fault_kind_t vulkend_afbc_encode(const vulkend_afbc_desc_t *desc,
                                         const uint8_t *linear_src,
                                         uint32_t linear_row_stride,
                                         uint8_t *afbc_dst,
                                         size_t afbc_dst_size) {
    return vulkend_afbc_encode_ex(desc, linear_src, linear_row_stride, afbc_dst, afbc_dst_size, true);
}

static vulkend_fault_kind_t afbc_encode_impl(const vulkend_afbc_desc_t *desc,
                                             const uint8_t *linear_src,
                                             uint32_t linear_row_stride,
                                             uint8_t *afbc_dst,
                                             size_t afbc_dst_size,
                                             bool allow_fast,
                                             bool bounded_fast,
                                             size_t max_total_bytes) {
    if (!desc || !linear_src || !afbc_dst) return VULKEND_FAULT_DATA_INVALID;
    if (linear_row_stride < desc->width * desc->bpp) return VULKEND_FAULT_DATA_INVALID;

    size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
    auto st = vulkend_afbc_calc_layout(desc, &hdr_bytes, &body_off, &total_bytes);
    if (st != VULKEND_FAULT_NONE || afbc_dst_size < total_bytes) {
        return VULKEND_FAULT_DATA_INVALID;
    }

    uint32_t sb_w = 0, sb_h = 0;
    afbc_sb_dims(desc->sb_size, &sb_w, &sb_h);
    uint32_t sb_cols = (desc->width + sb_w - 1u) / sb_w;
    uint32_t sb_rows = (desc->height + sb_h - 1u) / sb_h;
    uint32_t sub_cols = sb_w / 4u;
    uint32_t sub_rows = sb_h / 4u;

    std::memset(afbc_dst, 0, body_off);

    auto encode_sb_range = [&](uint32_t sby0, uint32_t sby1, uint8_t *body_out, size_t body_cap,
                               size_t base_off_for_hdr, size_t chunk_need_save) -> size_t {
        size_t local_cursor = 0u;
        size_t saved_bytes = 0u;
        const size_t sb_uncomp_bytes = static_cast<size_t>(sb_w) * sb_h * desc->bpp;
        const size_t sub_uncomp_bytes = static_cast<size_t>(16u) * desc->bpp;
        const uint32_t bpp = desc->bpp;
        const uint32_t sub_row_bytes = 4u * bpp;
        const bool do_ytr = desc->ytr;
        uint8_t solid_row[16 * 16] = {}; // max sb_w=16 * max bpp=8 (only used when bpp<=8)
        for (uint32_t sby = sby0; sby < sby1; ++sby) {
            const uint32_t base_y = sby * sb_h;
            const bool y_interior = (base_y + sb_h <= desc->height);
            for (uint32_t sbx = 0; sbx < sb_cols; ++sbx) {
                const uint32_t hidx = afbc_header_index(sbx, sby, sb_cols, desc->tiled_headers);
                uint8_t *hdr = afbc_dst + static_cast<size_t>(hidx) * 16u;

                const uint32_t base_x = sbx * sb_w;
                const bool interior = y_interior && (base_x + sb_w <= desc->width);
                const uint8_t *first_px_ptr = linear_src + static_cast<size_t>(base_y) * linear_row_stride +
                                              static_cast<size_t>(base_x) * bpp;
                bool solid = (bpp <= 8u);
                if (solid) {
                    if (interior && bpp == 4u) {
                        uint32_t p0 = 0u;
                        std::memcpy(&p0, first_px_ptr, 4u);
                        for (uint32_t ly = 0; ly < sb_h && solid; ++ly) {
                            const uint8_t *row_p = linear_src + static_cast<size_t>(base_y + ly) * linear_row_stride +
                                                   static_cast<size_t>(base_x) * 4u;
                            for (uint32_t lx = 0; lx < sb_w; ++lx) {
                                uint32_t px = 0u;
                                std::memcpy(&px, row_p + lx * 4u, 4u);
                                if (px != p0) {
                                    solid = false;
                                    break;
                                }
                            }
                        }
                    } else if (interior && sb_w * bpp <= sizeof(solid_row)) {
                        const uint32_t row_bytes = sb_w * bpp;
                        if (sb_w > 1u && std::memcmp(first_px_ptr, first_px_ptr + bpp, bpp) != 0) {
                            solid = false;
                        } else {
                            for (uint32_t lx = 0; lx < sb_w; ++lx) {
                                std::memcpy(solid_row + lx * bpp, first_px_ptr, bpp);
                            }
                            for (uint32_t ly = 0; ly < sb_h; ++ly) {
                                const uint8_t *row_p = linear_src + static_cast<size_t>(base_y + ly) * linear_row_stride +
                                                       static_cast<size_t>(base_x) * bpp;
                                if (std::memcmp(row_p, solid_row, row_bytes) != 0) {
                                    solid = false;
                                    break;
                                }
                            }
                        }
                    } else {
                        for (uint32_t ly = 0; ly < sb_h && solid; ++ly) {
                            const uint32_t py = std::min(base_y + ly, desc->height - 1u);
                            const uint8_t *row = linear_src + static_cast<size_t>(py) * linear_row_stride;
                            for (uint32_t lx = 0; lx < sb_w; ++lx) {
                                const uint32_t px = std::min(base_x + lx, desc->width - 1u);
                                if (std::memcmp(row + static_cast<size_t>(px) * bpp, first_px_ptr, bpp) != 0) {
                                    solid = false;
                                    break;
                                }
                            }
                        }
                    }
                }

                if (solid) {
                    const uint32_t copy_n = std::min<uint32_t>(bpp, 8u);
                    std::memcpy(hdr + 8, first_px_ptr, copy_n);
                    saved_bytes += sb_uncomp_bytes;
                    continue;
                }

                const uint32_t off32 = static_cast<uint32_t>(base_off_for_hdr + local_cursor);
                std::memcpy(hdr + 0, &off32, 4);
                const bool fast_raw_sb = interior && !do_ytr &&
                    ((bounded_fast && saved_bytes >= chunk_need_save) ||
                     (allow_fast && afbc_fast_encode_enabled())) &&
                    (local_cursor + sb_uncomp_bytes <= body_cap);
                if (fast_raw_sb) {
                    // Direct linear_src -> body_out uncompressed 4x4 subblocks (zero sub_px double-copy).
                    uint8_t *dst_p = body_out + local_cursor;
                    for (uint32_t sub_y = 0; sub_y < sub_rows; ++sub_y) {
                        for (uint32_t sub_x = 0; sub_x < sub_cols; ++sub_x) {
                            const uint32_t sidx = sub_y * sub_cols + sub_x;
                            const uint8_t *sb_base = linear_src +
                                static_cast<size_t>(base_y + sub_y * 4u) * linear_row_stride +
                                static_cast<size_t>(base_x + sub_x * 4u) * bpp;
                            for (uint32_t py_l = 0; py_l < 4u; ++py_l) {
                                std::memcpy(dst_p + py_l * sub_row_bytes,
                                            sb_base + static_cast<size_t>(py_l) * linear_row_stride,
                                            sub_row_bytes);
                            }
                            dst_p += sub_uncomp_bytes;
                            afbc_set_subblock_size(hdr, sidx, 1u);
                        }
                    }
                    local_cursor += sb_uncomp_bytes;
                    continue;
                }
                uint8_t sub_px[256] = {};
                for (uint32_t sub_y = 0; sub_y < sub_rows; ++sub_y) {
                    for (uint32_t sub_x = 0; sub_x < sub_cols; ++sub_x) {
                        const uint32_t sidx = sub_y * sub_cols + sub_x;
                        if (interior) {
                            const uint8_t *sb_base = linear_src +
                                static_cast<size_t>(base_y + sub_y * 4u) * linear_row_stride +
                                static_cast<size_t>(base_x + sub_x * 4u) * bpp;
                            for (uint32_t py_l = 0; py_l < 4u; ++py_l) {
                                std::memcpy(sub_px + py_l * sub_row_bytes,
                                            sb_base + static_cast<size_t>(py_l) * linear_row_stride,
                                            sub_row_bytes);
                            }
                            if (do_ytr) {
                                for (uint32_t p = 0u; p < 16u; ++p) {
                                    ytr_forward(sub_px + p * bpp, bpp);
                                }
                            }
                        } else {
                            for (uint32_t py_l = 0; py_l < 4u; ++py_l) {
                                const uint32_t py = std::min(base_y + sub_y * 4u + py_l, desc->height - 1u);
                                const uint8_t *row = linear_src + static_cast<size_t>(py) * linear_row_stride;
                                for (uint32_t px_l = 0; px_l < 4u; ++px_l) {
                                    const uint32_t px = std::min(base_x + sub_x * 4u + px_l, desc->width - 1u);
                                    uint8_t *dst_px = sub_px + (py_l * 4u + px_l) * bpp;
                                    std::memcpy(dst_px, row + static_cast<size_t>(px) * bpp, bpp);
                                    if (do_ytr) ytr_forward(dst_px, bpp);
                                }
                            }
                        }
                        size_t written = 0u;
                        const bool use_force_fast = bounded_fast && (saved_bytes >= chunk_need_save);
                        const uint32_t sz_code = afbc_encode_subblock_4x4(
                            sub_px, bpp, body_out + local_cursor, body_cap - local_cursor, &written,
                            allow_fast, use_force_fast);
                        if (written < sub_uncomp_bytes) {
                            saved_bytes += (sub_uncomp_bytes - written);
                        }
                        afbc_set_subblock_size(hdr, sidx, sz_code);
                        local_cursor += written;
                    }
                }
            }
        }
        return local_cursor;
    };

    const size_t need_save_total = (bounded_fast && max_total_bytes > 0u && total_bytes > max_total_bytes)
                                       ? (total_bytes - max_total_bytes)
                                       : 0u;
    const uint64_t total_px = static_cast<uint64_t>(desc->width) * desc->height;
    // v235 S4C.2a: With persistent AfbcThreadPool (zero pthread_create/munmap), parallelize
    // both full delta-compressed encode (>= 256x256) and bounded_fast encode (>= 512x512).
    const uint64_t min_par_px = bounded_fast ? (512ULL * 512ULL) : (256ULL * 256ULL);
    auto &pool = AfbcThreadPool::instance();
    const uint32_t max_threads = (total_px >= min_par_px && sb_rows >= 16u)
                                     ? pool.max_threads()
                                     : 1u;
    if (max_threads <= 1u) {
        (void)encode_sb_range(0u, sb_rows, afbc_dst + body_off, afbc_dst_size - body_off,
                              body_off, need_save_total);
        return VULKEND_FAULT_NONE;
    }

    const uint32_t nchunks = std::min<uint32_t>(max_threads, sb_rows);
    const size_t chunk_need_save = (need_save_total + nchunks - 1u) / nchunks;
    const size_t max_sb_bytes = static_cast<size_t>(sb_w) * sb_h * desc->bpp + 64u;
    static thread_local std::vector<std::vector<uint8_t>> chunk_bufs;
    if (chunk_bufs.size() < nchunks) chunk_bufs.resize(nchunks);
    std::vector<size_t> chunk_sizes(nchunks, 0u);
    std::vector<uint32_t> row_start(nchunks, 0u), row_end(nchunks, 0u);
    for (uint32_t t = 0u; t < nchunks; ++t) {
        row_start[t] = (sb_rows * t) / nchunks;
        row_end[t] = (sb_rows * (t + 1u)) / nchunks;
        const size_t chunk_cap = static_cast<size_t>(row_end[t] - row_start[t]) * sb_cols * max_sb_bytes;
        if (chunk_bufs[t].size() < chunk_cap) chunk_bufs[t].resize(chunk_cap);
    }
    /* Capture a raw pointer to the calling thread's TLS vector array so worker
     * threads do not re-evaluate `thread_local chunk_bufs` on their own (empty) TLS. */
    std::vector<uint8_t> *const bufs_ptr = chunk_bufs.data();
    pool.run(nchunks, [&](uint32_t t) {
        chunk_sizes[t] = encode_sb_range(row_start[t], row_end[t],
                                         bufs_ptr[t].data(), bufs_ptr[t].size(), 1u, chunk_need_save);
    });

    size_t cursor = body_off;
    for (uint32_t t = 0u; t < nchunks; ++t) {
        if (cursor + chunk_sizes[t] > afbc_dst_size) {
            return VULKEND_FAULT_DATA_INVALID;
        }
        if (chunk_sizes[t] > 0u) {
            std::memcpy(afbc_dst + cursor, bufs_ptr[t].data(), chunk_sizes[t]);
        }
        const uint32_t base_off = static_cast<uint32_t>(cursor);
        for (uint32_t sby = row_start[t]; sby < row_end[t]; ++sby) {
            for (uint32_t sbx = 0u; sbx < sb_cols; ++sbx) {
                const uint32_t hidx = afbc_header_index(sbx, sby, sb_cols, desc->tiled_headers);
                uint8_t *hdr = afbc_dst + static_cast<size_t>(hidx) * 16u;
                uint32_t off32 = 0u;
                std::memcpy(&off32, hdr, 4u);
                if (off32 == 0u) continue;
                off32 = (off32 - 1u) + base_off;
                std::memcpy(hdr, &off32, 4u);
            }
        }
        cursor += chunk_sizes[t];
    }
    return VULKEND_FAULT_NONE;
}

vulkend_fault_kind_t vulkend_afbc_encode_ex(const vulkend_afbc_desc_t *desc,
                                            const uint8_t *linear_src,
                                            uint32_t linear_row_stride,
                                            uint8_t *afbc_dst,
                                            size_t afbc_dst_size,
                                            bool allow_fast) {
    return afbc_encode_impl(desc, linear_src, linear_row_stride, afbc_dst, afbc_dst_size,
                            allow_fast, false, 0u);
}

vulkend_fault_kind_t vulkend_afbc_encode_bounded(const vulkend_afbc_desc_t *desc,
                                                 const uint8_t *linear_src,
                                                 uint32_t linear_row_stride,
                                                 uint8_t *afbc_dst,
                                                 size_t afbc_dst_size,
                                                 size_t max_total_bytes) {
    const bool use_bounded_fast = !afbc_bounded_fast_disabled();
    return afbc_encode_impl(desc, linear_src, linear_row_stride, afbc_dst, afbc_dst_size,
                            use_bounded_fast, use_bounded_fast, max_total_bytes);
}

uint32_t vulkend_afbc_header_index(uint32_t sbx,
                                   uint32_t sby,
                                   uint32_t sb_cols,
                                   bool tiled_headers) {
    return afbc_header_index(sbx, sby, sb_cols, tiled_headers);
}

vulkend_fault_kind_t vulkend_afbc_subblock_info(const uint8_t hdr[16],
                                                uint32_t sub_idx,
                                                uint32_t bpp,
                                                uint32_t *out_sz_code,
                                                uint32_t *out_sub_offset,
                                                uint32_t *out_sub_bytes) {
    if (!hdr || sub_idx >= 16u || !afbc_valid_bpp(bpp)) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    uint32_t offset = 0u;
    for (uint32_t s = 0u; s < sub_idx; ++s) {
        uint32_t sz = afbc_get_subblock_size(hdr, s);
        if (sz == 1u) offset += 16u * bpp;
        else offset += sz;
    }
    uint32_t sz_code = afbc_get_subblock_size(hdr, sub_idx);
    uint32_t sub_bytes = (sz_code == 1u) ? (16u * bpp) : sz_code;
    if (out_sz_code) *out_sz_code = sz_code;
    if (out_sub_offset) *out_sub_offset = offset;
    if (out_sub_bytes) *out_sub_bytes = sub_bytes;
    return VULKEND_FAULT_NONE;
}

static inline vulkend_fault_kind_t afbc_decode_subblock_inline(uint32_t sz_code,
                                                               const uint8_t *sub_data,
                                                               size_t sub_size,
                                                               uint32_t bpp,
                                                               bool ytr,
                                                               uint8_t *out_4x4) {
    const size_t uncomp_bytes = static_cast<size_t>(16u) * bpp;
    if (sz_code == 0u) {
        std::memset(out_4x4, 0, uncomp_bytes);
        return VULKEND_FAULT_NONE;
    }
    if (!sub_data) return VULKEND_FAULT_DATA_INVALID;
    if (sz_code == 1u) {
        if (sub_size < uncomp_bytes) return VULKEND_FAULT_DATA_INVALID;
        std::memcpy(out_4x4, sub_data, uncomp_bytes);
        if (ytr && bpp >= 3u && bpp <= 4u) {
            for (uint32_t i = 0u; i < 16u; ++i) {
                ytr_inverse(out_4x4 + i * bpp, bpp);
            }
        }
        return VULKEND_FAULT_NONE;
    }

    // Delta-compressed 4x4 subblock (sz_code in [2..63] bytes):
    // [C x 4-bit bit_count][C x 8-bit base_val][per-channel 16 x bit_count-bit deltas].
    if (sub_size < sz_code) return VULKEND_FAULT_DATA_INVALID;
    AfbcBitReader br(sub_data, sz_code);
    if (bpp == 4u) {
        if (sz_code < 6u) return VULKEND_FAULT_DATA_INVALID;
        const uint32_t bc16 = br.read_bits_fast(16u, 0xFFFFu);
        const uint32_t bc0 = bc16 & 0xFu;
        const uint32_t bc1 = (bc16 >> 4u) & 0xFu;
        const uint32_t bc2 = (bc16 >> 8u) & 0xFu;
        const uint32_t bc3 = (bc16 >> 12u) & 0xFu;
        if (bc0 > 8u || bc1 > 8u || bc2 > 8u || bc3 > 8u) {
            return VULKEND_FAULT_DATA_INVALID;
        }
        const size_t req_bits = 48u + static_cast<size_t>(bc0 + bc1 + bc2 + bc3) * 16u;
        if ((req_bits + 7u) / 8u > sz_code) {
            return VULKEND_FAULT_DATA_INVALID;
        }
        const uint32_t bv32 = br.read_bits_fast(32u, 0xFFFFFFFFu);
        const uint32_t bc_arr[4] = {bc0, bc1, bc2, bc3};
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t bits = bc_arr[c];
            const uint32_t bv = (bv32 >> (c * 8u)) & 0xFFu;
            if (bits == 0u) {
                const uint8_t b8 = static_cast<uint8_t>(bv);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    out_4x4[i * 4u + c] = b8;
                }
            } else {
                const uint64_t mask = (1ULL << bits) - 1ULL;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t delta = br.read_bits_fast(bits, mask);
                    out_4x4[i * 4u + c] = static_cast<uint8_t>((bv + delta) & 0xFFu);
                }
            }
        }
        if (ytr) {
            for (uint32_t i = 0u; i < 16u; ++i) {
                ytr_inverse(out_4x4 + i * 4u, 4u);
            }
        }
        return VULKEND_FAULT_NONE;
    }

    uint32_t bc[16] = {};
    uint32_t total_delta_bits = 0u;
    for (uint32_t c = 0u; c < bpp; ++c) {
        if (!br.read_bits(4u, &bc[c]) || bc[c] > 8u) {
            return VULKEND_FAULT_DATA_INVALID;
        }
        total_delta_bits += 16u * bc[c];
    }
    const size_t req_bits = static_cast<size_t>(bpp) * 12u + total_delta_bits;
    if ((req_bits + 7u) / 8u > sz_code) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    uint32_t base_v[16] = {};
    for (uint32_t c = 0u; c < bpp; ++c) {
        base_v[c] = br.read_bits_fast(8u, 0xFFu);
    }
    for (uint32_t c = 0u; c < bpp; ++c) {
        const uint32_t bits = bc[c];
        const uint32_t bv = base_v[c];
        if (bits == 0u) {
            const uint8_t b8 = static_cast<uint8_t>(bv);
            for (uint32_t i = 0u; i < 16u; ++i) {
                out_4x4[i * bpp + c] = b8;
            }
        } else {
            const uint64_t mask = (1ULL << bits) - 1ULL;
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t delta = br.read_bits_fast(bits, mask);
                out_4x4[i * bpp + c] = static_cast<uint8_t>((bv + delta) & 0xFFu);
            }
        }
    }
    if (ytr && bpp >= 3u && bpp <= 4u) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            ytr_inverse(out_4x4 + i * bpp, bpp);
        }
    }
    return VULKEND_FAULT_NONE;
}

vulkend_fault_kind_t vulkend_afbc_decode_subblock(uint32_t sz_code,
                                                  const uint8_t *sub_data,
                                                  size_t sub_size,
                                                  uint32_t bpp,
                                                  bool ytr,
                                                  uint8_t *out_4x4) {
    if (!out_4x4 || !afbc_valid_bpp(bpp)) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    return afbc_decode_subblock_inline(sz_code, sub_data, sub_size, bpp, ytr, out_4x4);
}

vulkend_fault_kind_t vulkend_afbc_decode(const vulkend_afbc_desc_t *desc,
                                         const uint8_t *afbc_src,
                                         size_t afbc_src_size,
                                         uint8_t *linear_dst,
                                         uint32_t linear_row_stride) {
    if (!desc || !afbc_src || !linear_dst) return VULKEND_FAULT_DATA_INVALID;
    if (linear_row_stride < desc->width * desc->bpp) return VULKEND_FAULT_DATA_INVALID;

    size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
    auto st = vulkend_afbc_calc_layout(desc, &hdr_bytes, &body_off, &total_bytes);
    if (st != VULKEND_FAULT_NONE || afbc_src_size < body_off) {
        return VULKEND_FAULT_DATA_INVALID;
    }

    uint32_t sb_w = 0, sb_h = 0;
    afbc_sb_dims(desc->sb_size, &sb_w, &sb_h);
    uint32_t sb_cols = (desc->width + sb_w - 1u) / sb_w;
    uint32_t sb_rows = (desc->height + sb_h - 1u) / sb_h;
    uint32_t sub_cols = sb_w / 4u;
    uint32_t sub_rows = sb_h / 4u;

    auto decode_sb_range = [&](uint32_t sby0, uint32_t sby1) -> vulkend_fault_kind_t {
        uint8_t sub_out[256] = {};
        uint8_t solid_row[16 * 16] = {};
        const uint32_t bpp = desc->bpp;
        const uint32_t sub_row_bytes = 4u * bpp;
        for (uint32_t sby = sby0; sby < sby1; ++sby) {
            const uint32_t base_y = sby * sb_h;
            const bool y_interior = (base_y + sb_h <= desc->height);
            for (uint32_t sbx = 0; sbx < sb_cols; ++sbx) {
                const uint32_t hidx = vulkend_afbc_header_index(sbx, sby, sb_cols, desc->tiled_headers);
                const size_t hdr_off = static_cast<size_t>(hidx) * 16u;
                if (hdr_off + 16u > afbc_src_size) return VULKEND_FAULT_DATA_INVALID;
                const uint8_t *hdr = afbc_src + hdr_off;

                uint32_t payload_off = 0;
                std::memcpy(&payload_off, hdr + 0, 4);
                const uint32_t base_x = sbx * sb_w;
                const bool interior = y_interior && (base_x + sb_w <= desc->width);

                const bool hdr_4_7_zero = (hdr[4] == 0u && hdr[5] == 0u && hdr[6] == 0u && hdr[7] == 0u);
                const bool is_solid_hdr =
                    (bpp <= 8u && (payload_off == 0xFFFFFFFFu || (payload_off == 0u && hdr_4_7_zero))) ||
                    (bpp <= 16u && payload_off == 0u && hdr_4_7_zero);
                if (is_solid_hdr) {
                    uint8_t px[16] = {};
                    const uint32_t copy_n = std::min<uint32_t>(bpp, 8u);
                    std::memcpy(px, hdr + 8, copy_n);
                    if (desc->ytr && payload_off == 0xFFFFFFFFu) {
                        ytr_inverse(px, bpp);
                    }
                    if (interior && sb_w * bpp <= sizeof(solid_row)) {
                        const uint32_t row_bytes = sb_w * bpp;
                        for (uint32_t lx = 0; lx < sb_w; ++lx) {
                            std::memcpy(solid_row + lx * bpp, px, bpp);
                        }
                        for (uint32_t ly = 0; ly < sb_h; ++ly) {
                            std::memcpy(linear_dst + static_cast<size_t>(base_y + ly) * linear_row_stride +
                                            static_cast<size_t>(base_x) * bpp,
                                        solid_row, row_bytes);
                        }
                    } else {
                        for (uint32_t ly = 0; ly < sb_h; ++ly) {
                            if (base_y + ly >= desc->height) break;
                            uint8_t *row = linear_dst + static_cast<size_t>(base_y + ly) * linear_row_stride;
                            for (uint32_t lx = 0; lx < sb_w; ++lx) {
                                if (base_x + lx >= desc->width) break;
                                std::memcpy(row + static_cast<size_t>(base_x + lx) * bpp, px, bpp);
                            }
                        }
                    }
                    continue;
                }

                if (payload_off < body_off || payload_off >= afbc_src_size) {
                    return VULKEND_FAULT_DATA_INVALID;
                }

                size_t cursor = payload_off;
                for (uint32_t sub_y = 0; sub_y < sub_rows; ++sub_y) {
                    for (uint32_t sub_x = 0; sub_x < sub_cols; ++sub_x) {
                        const uint32_t sidx = sub_y * sub_cols + sub_x;
                        const uint32_t sz_code = afbc_get_subblock_size(hdr, sidx);
                        const uint32_t sub_bytes = (sz_code == 1u) ? (16u * bpp) : sz_code;
                        if (cursor + sub_bytes > afbc_src_size) {
                            return VULKEND_FAULT_DATA_INVALID;
                        }
                        if (interior && sz_code == 1u && !desc->ytr) {
                            const uint8_t *raw_p = afbc_src + cursor;
                            uint8_t *dst_base = linear_dst +
                                static_cast<size_t>(base_y + sub_y * 4u) * linear_row_stride +
                                static_cast<size_t>(base_x + sub_x * 4u) * bpp;
                            for (uint32_t py_l = 0; py_l < 4u; ++py_l) {
                                std::memcpy(dst_base + static_cast<size_t>(py_l) * linear_row_stride,
                                            raw_p + py_l * sub_row_bytes,
                                            sub_row_bytes);
                            }
                            cursor += sub_bytes;
                            continue;
                        }
                        auto sub_st = afbc_decode_subblock_inline(
                            sz_code,
                            (sub_bytes > 0u) ? (afbc_src + cursor) : nullptr,
                            sub_bytes,
                            bpp,
                            desc->ytr,
                            sub_out);
                        if (sub_st != VULKEND_FAULT_NONE) {
                            return sub_st;
                        }
                        cursor += sub_bytes;
                        if (interior) {
                            uint8_t *dst_base = linear_dst +
                                static_cast<size_t>(base_y + sub_y * 4u) * linear_row_stride +
                                static_cast<size_t>(base_x + sub_x * 4u) * bpp;
                            for (uint32_t py_l = 0; py_l < 4u; ++py_l) {
                                std::memcpy(dst_base + static_cast<size_t>(py_l) * linear_row_stride,
                                            sub_out + py_l * sub_row_bytes,
                                            sub_row_bytes);
                            }
                        } else {
                            for (uint32_t py_l = 0; py_l < 4u; ++py_l) {
                                const uint32_t py = base_y + sub_y * 4u + py_l;
                                if (py >= desc->height) break;
                                uint8_t *row = linear_dst + static_cast<size_t>(py) * linear_row_stride;
                                for (uint32_t px_l = 0; px_l < 4u; ++px_l) {
                                    const uint32_t px = base_x + sub_x * 4u + px_l;
                                    if (px >= desc->width) break;
                                    std::memcpy(row + static_cast<size_t>(px) * bpp,
                                                sub_out + (py_l * 4u + px_l) * bpp, bpp);
                                }
                            }
                        }
                    }
                }
            }
        }
        return VULKEND_FAULT_NONE;
    };

    const uint64_t total_px = static_cast<uint64_t>(desc->width) * desc->height;
    auto &pool = AfbcThreadPool::instance();
    const uint32_t max_threads = (total_px >= (256ULL * 256ULL) && sb_rows >= 16u)
                                     ? pool.max_threads()
                                     : 1u;
    if (max_threads <= 1u) {
        return decode_sb_range(0u, sb_rows);
    }

    const uint32_t nchunks = std::min<uint32_t>(max_threads, sb_rows);
    std::atomic<uint32_t> first_err{static_cast<uint32_t>(VULKEND_FAULT_NONE)};
    pool.run(nchunks, [&](uint32_t t) {
        const uint32_t r0 = (sb_rows * t) / nchunks;
        const uint32_t r1 = (sb_rows * (t + 1u)) / nchunks;
        const auto rc = decode_sb_range(r0, r1);
        if (rc != VULKEND_FAULT_NONE) {
            uint32_t expected = static_cast<uint32_t>(VULKEND_FAULT_NONE);
            first_err.compare_exchange_strong(expected, static_cast<uint32_t>(rc));
        }
    });
    return static_cast<vulkend_fault_kind_t>(first_err.load());
}

vulkend_fault_kind_t vulkend_afrc_calc_layout(const vulkend_afrc_desc_t *desc,
                                              uint32_t *out_cu_bytes,
                                              uint32_t *out_tiles_x,
                                              uint32_t *out_tiles_y,
                                              size_t *out_total_bytes) {
    if (!desc || desc->width == 0 || desc->height == 0) return VULKEND_FAULT_DATA_INVALID;
    uint32_t cu_bytes = 0;
    switch (desc->block_size) {
        case VULKEND_AFRC_BS_16: cu_bytes = 16u; break;
        case VULKEND_AFRC_BS_24: cu_bytes = 24u; break;
        case VULKEND_AFRC_BS_32: cu_bytes = 32u; break;
        default: return VULKEND_FAULT_DATA_INVALID;
    }
    // Validate AFRC Format (specs/csf/v10.xml :: AFRC Format)
    uint8_t f = desc->afrc_format;
    bool valid_fmt = (f <= 7u) || (f == 11u) || (f == 15u) || (f >= 64u && f <= 95u);
    if (!valid_fmt) return VULKEND_FAULT_DATA_INVALID;

    uint32_t tx = (desc->width + 3u) / 4u;
    uint32_t ty = (desc->height + 3u) / 4u;
    if (out_cu_bytes)    *out_cu_bytes = cu_bytes;
    if (out_tiles_x)     *out_tiles_x = tx;
    if (out_tiles_y)     *out_tiles_y = ty;
    if (out_total_bytes) *out_total_bytes = static_cast<size_t>(tx) * ty * cu_bytes;
    return VULKEND_FAULT_NONE;
}

vulkend_fault_kind_t vulkend_afrc_decode(const vulkend_afrc_desc_t *desc,
                                         const uint8_t *afrc_src,
                                         size_t afrc_src_size,
                                         uint8_t *linear_dst,
                                         uint32_t linear_row_stride) {
    if (!desc || !afrc_src || !linear_dst) return VULKEND_FAULT_DATA_INVALID;
    uint32_t cu_bytes = 0, tx = 0, ty = 0;
    size_t req_bytes = 0;
    auto st = vulkend_afrc_calc_layout(desc, &cu_bytes, &tx, &ty, &req_bytes);
    if (st != VULKEND_FAULT_NONE || afrc_src_size < req_bytes) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    uint32_t bpp = ((desc->afrc_format & 3u) + 1u); // R8=1, RG8=2, RGB8=3, RGBA8=4
    if (linear_row_stride < desc->width * bpp) return VULKEND_FAULT_DATA_INVALID;

    std::fprintf(stderr,
                 "[EMU_FAIL_LOUD] [AFRC_UNSUPPORTED] fmt=0x%x block_size=%u cu_bytes=%u img=%ux%u\n",
                 static_cast<unsigned>(desc->afrc_format),
                 static_cast<unsigned>(desc->block_size),
                 cu_bytes, desc->width, desc->height);
    return VULKEND_FAULT_DATA_INVALID;
}


static inline uint8_t clamp_u8_i32(int32_t v) {
    if (v < 0) return 0u;
    if (v > 255) return 255u;
    return static_cast<uint8_t>(v);
}

static inline int32_t etc2_extend_4to8(uint32_t v) { return static_cast<int32_t>((v << 4) | v); }
static inline int32_t etc2_extend_5to8(uint32_t v) { return static_cast<int32_t>((v << 3) | (v >> 2)); }
static inline int32_t etc2_extend_6to8(uint32_t v) { return static_cast<int32_t>((v << 2) | (v >> 4)); }
static inline int32_t etc2_extend_7to8(uint32_t v) { return static_cast<int32_t>((v << 1) | (v >> 6)); }

static void decode_etc2_rgb_block(const uint8_t blk[8], uint8_t out_rgba[16 * 4]) {
    static constexpr int32_t kModTable[8][4] = {
        {  2,   8,  -2,   -8}, {  5,  17,  -5,  -17}, {  9,  29,  -9,  -29}, { 13,  42, -13,  -42},
        { 18,  60, -18,  -60}, { 24,  80, -24,  -80}, { 33, 106, -33, -106}, { 47, 183, -47, -183},
    };
    static constexpr int32_t kDistTable[8] = {3, 6, 11, 16, 23, 32, 41, 64};

    const uint32_t hi = (static_cast<uint32_t>(blk[0]) << 24) | (static_cast<uint32_t>(blk[1]) << 16) |
                        (static_cast<uint32_t>(blk[2]) << 8)  |  static_cast<uint32_t>(blk[3]);
    const uint32_t lo = (static_cast<uint32_t>(blk[4]) << 24) | (static_cast<uint32_t>(blk[5]) << 16) |
                        (static_cast<uint32_t>(blk[6]) << 8)  |  static_cast<uint32_t>(blk[7]);
    const bool diff = ((hi >> 1) & 1u) != 0u;
    const bool flip = (hi & 1u) != 0u;

    int32_t r0 = static_cast<int32_t>((hi >> 27) & 0x1Fu);
    int32_t dr = static_cast<int32_t>((hi >> 24) & 0x07u); if (dr >= 4) dr -= 8;
    int32_t g0 = static_cast<int32_t>((hi >> 19) & 0x1Fu);
    int32_t dg = static_cast<int32_t>((hi >> 16) & 0x07u); if (dg >= 4) dg -= 8;
    int32_t b0 = static_cast<int32_t>((hi >> 11) & 0x1Fu);
    int32_t db = static_cast<int32_t>((hi >> 8)  & 0x07u); if (db >= 4) db -= 8;

    auto get_pix_idx = [&](uint32_t x, uint32_t y) -> uint32_t {
        const uint32_t bit = x * 4u + y;
        return (((lo >> (bit + 16u)) & 1u) << 1) | ((lo >> bit) & 1u);
    };

    if (diff && (r0 + dr < 0 || r0 + dr > 31)) {
        // ETC2 T-mode
        const uint32_t r1a = (hi >> 27) & 0x3u;
        const uint32_t r1b = (hi >> 24) & 0x3u;
        const uint32_t r1 = (r1a << 2) | r1b;
        const uint32_t g1 = (hi >> 20) & 0xFu;
        const uint32_t b1 = (hi >> 16) & 0xFu;
        const uint32_t r2 = (hi >> 12) & 0xFu;
        const uint32_t g2 = (hi >> 8)  & 0xFu;
        const uint32_t b2 = (hi >> 4)  & 0xFu;
        const uint32_t da = (hi >> 2)  & 0x3u;
        const uint32_t db_bit = hi & 0x1u;
        const int32_t dist = kDistTable[(da << 1) | db_bit];
        const int32_t c0[3] = {etc2_extend_4to8(r1), etc2_extend_4to8(g1), etc2_extend_4to8(b1)};
        const int32_t c2[3] = {etc2_extend_4to8(r2), etc2_extend_4to8(g2), etc2_extend_4to8(b2)};
        const int32_t pal[4][3] = {
            {c0[0], c0[1], c0[2]},
            {c2[0] + dist, c2[1] + dist, c2[2] + dist},
            {c2[0], c2[1], c2[2]},
            {c2[0] - dist, c2[1] - dist, c2[2] - dist},
        };
        for (uint32_t y = 0; y < 4u; ++y) {
            for (uint32_t x = 0; x < 4u; ++x) {
                const uint32_t pi = get_pix_idx(x, y);
                uint8_t *dst = out_rgba + (y * 4u + x) * 4u;
                dst[0] = clamp_u8_i32(pal[pi][0]);
                dst[1] = clamp_u8_i32(pal[pi][1]);
                dst[2] = clamp_u8_i32(pal[pi][2]);
                dst[3] = 255u;
            }
        }
        return;
    }

    if (diff && (g0 + dg < 0 || g0 + dg > 31)) {
        // ETC2 H-mode
        const uint32_t r1 = (hi >> 27) & 0xFu;
        const uint32_t g1 = (((hi >> 24) & 0x7u) << 1) | ((hi >> 20) & 0x1u);
        const uint32_t b1 = (((hi >> 19) & 0x1u) << 3) | ((hi >> 15) & 0x7u);
        const uint32_t r2 = (hi >> 11) & 0xFu;
        const uint32_t g2 = (hi >> 7)  & 0xFu;
        const uint32_t b2 = (hi >> 3)  & 0xFu;
        const uint32_t c1_val = (r1 << 8) | (g1 << 4) | b1;
        const uint32_t c2_val = (r2 << 8) | (g2 << 4) | b2;
        const uint32_t da = ((hi >> 2) & 0x1u);
        const uint32_t db_bit = (hi & 0x1u);
        const uint32_t d_idx = (da << 2) | (db_bit << 1) | (c1_val >= c2_val ? 1u : 0u);
        const int32_t dist = kDistTable[d_idx];
        const int32_t c1[3] = {etc2_extend_4to8(r1), etc2_extend_4to8(g1), etc2_extend_4to8(b1)};
        const int32_t c2[3] = {etc2_extend_4to8(r2), etc2_extend_4to8(g2), etc2_extend_4to8(b2)};
        const int32_t pal[4][3] = {
            {c1[0] + dist, c1[1] + dist, c1[2] + dist},
            {c1[0] - dist, c1[1] - dist, c1[2] - dist},
            {c2[0] + dist, c2[1] + dist, c2[2] + dist},
            {c2[0] - dist, c2[1] - dist, c2[2] - dist},
        };
        for (uint32_t y = 0; y < 4u; ++y) {
            for (uint32_t x = 0; x < 4u; ++x) {
                const uint32_t pi = get_pix_idx(x, y);
                uint8_t *dst = out_rgba + (y * 4u + x) * 4u;
                dst[0] = clamp_u8_i32(pal[pi][0]);
                dst[1] = clamp_u8_i32(pal[pi][1]);
                dst[2] = clamp_u8_i32(pal[pi][2]);
                dst[3] = 255u;
            }
        }
        return;
    }

    if (diff && (b0 + db < 0 || b0 + db > 31)) {
        // ETC2 Planar mode
        const int32_t ro = etc2_extend_6to8((hi >> 25) & 0x3Fu);
        const int32_t go = etc2_extend_7to8((((hi >> 24) & 0x1u) << 6) | ((hi >> 17) & 0x3Fu));
        const int32_t bo = etc2_extend_6to8((((hi >> 16) & 0x1u) << 5) | (((hi >> 11) & 0x3u) << 3) |
                                            (((hi >> 7) & 0x7u)));
        const int32_t rh = etc2_extend_6to8((((hi >> 2) & 0x1Fu) << 1) | (hi & 0x1u));
        const int32_t gh = etc2_extend_7to8((lo >> 25) & 0x7Fu);
        const int32_t bh = etc2_extend_6to8((lo >> 19) & 0x3Fu);
        const int32_t rv = etc2_extend_6to8((lo >> 13) & 0x3Fu);
        const int32_t gv = etc2_extend_7to8((lo >> 6)  & 0x7Fu);
        const int32_t bv = etc2_extend_6to8(lo & 0x3Fu);
        for (uint32_t y = 0; y < 4u; ++y) {
            for (uint32_t x = 0; x < 4u; ++x) {
                uint8_t *dst = out_rgba + (y * 4u + x) * 4u;
                dst[0] = clamp_u8_i32((static_cast<int32_t>(x) * (rh - ro) + static_cast<int32_t>(y) * (rv - ro) + 4 * ro + 2) >> 2);
                dst[1] = clamp_u8_i32((static_cast<int32_t>(x) * (gh - go) + static_cast<int32_t>(y) * (gv - go) + 4 * go + 2) >> 2);
                dst[2] = clamp_u8_i32((static_cast<int32_t>(x) * (bh - bo) + static_cast<int32_t>(y) * (bv - bo) + 4 * bo + 2) >> 2);
                dst[3] = 255u;
            }
        }
        return;
    }

    // ETC1 Individual / Differential mode
    int32_t base[2][3];
    if (diff) {
        base[0][0] = etc2_extend_5to8(static_cast<uint32_t>(r0));
        base[0][1] = etc2_extend_5to8(static_cast<uint32_t>(g0));
        base[0][2] = etc2_extend_5to8(static_cast<uint32_t>(b0));
        base[1][0] = etc2_extend_5to8(static_cast<uint32_t>(r0 + dr));
        base[1][1] = etc2_extend_5to8(static_cast<uint32_t>(g0 + dg));
        base[1][2] = etc2_extend_5to8(static_cast<uint32_t>(b0 + db));
    } else {
        base[0][0] = etc2_extend_4to8((hi >> 28) & 0xFu);
        base[1][0] = etc2_extend_4to8((hi >> 24) & 0xFu);
        base[0][1] = etc2_extend_4to8((hi >> 20) & 0xFu);
        base[1][1] = etc2_extend_4to8((hi >> 16) & 0xFu);
        base[0][2] = etc2_extend_4to8((hi >> 12) & 0xFu);
        base[1][2] = etc2_extend_4to8((hi >> 8)  & 0xFu);
    }
    const uint32_t tbl[2] = {(hi >> 5) & 7u, (hi >> 2) & 7u};
    for (uint32_t y = 0; y < 4u; ++y) {
        for (uint32_t x = 0; x < 4u; ++x) {
            const uint32_t sub = flip ? (y >= 2u ? 1u : 0u) : (x >= 2u ? 1u : 0u);
            const uint32_t pi = get_pix_idx(x, y);
            const int32_t m = kModTable[tbl[sub]][pi];
            uint8_t *dst = out_rgba + (y * 4u + x) * 4u;
            dst[0] = clamp_u8_i32(base[sub][0] + m);
            dst[1] = clamp_u8_i32(base[sub][1] + m);
            dst[2] = clamp_u8_i32(base[sub][2] + m);
            dst[3] = 255u;
        }
    }
}

static void decode_eac_alpha_block(const uint8_t blk[8], uint8_t out_rgba[16 * 4]) {
    static constexpr int32_t kAlphaMod[16][8] = {
        {-3,-6,-9,-15, 2, 5, 8,14}, {-3,-7,-10,-13, 2, 6, 9,12},
        {-2,-5,-8,-13, 1, 4, 7,12}, {-2,-4, -6,-13, 1, 3, 5,12},
        {-3,-6,-8,-12, 2, 5, 7,11}, {-3,-7, -9,-11, 2, 6, 8,10},
        {-4,-7,-8,-11, 3, 6, 7,10}, {-3,-5, -8,-11, 2, 4, 7,10},
        {-2,-6,-8,-10, 1, 5, 7, 9}, {-2,-5, -8,-10, 1, 4, 7, 9},
        {-2,-4,-8,-10, 1, 3, 7, 9}, {-2,-5, -7,-10, 1, 4, 6, 9},
        {-3,-4,-7,-10, 2, 3, 6, 9}, {-1,-2, -3,-10, 0, 1, 2, 9},
        {-4,-6,-8, -9, 3, 5, 7, 8}, {-3,-5, -7, -9, 2, 4, 6, 8},
    };
    const int32_t base = static_cast<int32_t>(blk[0]);
    const int32_t mult = static_cast<int32_t>((blk[1] >> 4) & 0xFu);
    const uint32_t tbl = blk[1] & 0xFu;
    uint64_t bits = 0ULL;
    for (uint32_t i = 2u; i < 8u; ++i) bits = (bits << 8) | static_cast<uint64_t>(blk[i]);
    for (uint32_t x = 0; x < 4u; ++x) {
        for (uint32_t y = 0; y < 4u; ++y) {
            const uint32_t linear = x * 4u + y;
            const uint32_t idx = static_cast<uint32_t>((bits >> (45u - linear * 3u)) & 7u);
            out_rgba[(y * 4u + x) * 4u + 3u] = clamp_u8_i32(base + kAlphaMod[tbl][idx] * mult);
        }
    }
}

vulkend_fault_kind_t vulkend_decode_etc2_rgba8(const uint8_t *etc2_src,
                                               size_t etc2_size,
                                               uint32_t width,
                                               uint32_t height,
                                               bool has_alpha,
                                               uint8_t *rgba_dst,
                                               uint32_t dst_row_stride) {
    if (!etc2_src || !rgba_dst || width == 0u || height == 0u) return VULKEND_FAULT_DATA_INVALID;
    if (dst_row_stride < width * 4u) return VULKEND_FAULT_DATA_INVALID;
    const uint32_t bx = (width + 3u) / 4u;
    const uint32_t by = (height + 3u) / 4u;
    const size_t blk_bytes = has_alpha ? 16u : 8u;
    if (etc2_size < static_cast<size_t>(bx) * by * blk_bytes) return VULKEND_FAULT_DATA_INVALID;

    uint8_t blk_px[16 * 4];
    for (uint32_t y = 0u; y < by; ++y) {
        for (uint32_t x = 0u; x < bx; ++x) {
            const uint8_t *bptr = etc2_src + (static_cast<size_t>(y) * bx + x) * blk_bytes;
            if (has_alpha) {
                decode_etc2_rgb_block(bptr + 8u, blk_px);
                decode_eac_alpha_block(bptr, blk_px);
            } else {
                decode_etc2_rgb_block(bptr, blk_px);
            }
            for (uint32_t ly = 0u; ly < 4u; ++ly) {
                const uint32_t py = y * 4u + ly;
                if (py >= height) break;
                uint8_t *row = rgba_dst + static_cast<size_t>(py) * dst_row_stride;
                for (uint32_t lx = 0u; lx < 4u; ++lx) {
                    const uint32_t px = x * 4u + lx;
                    if (px >= width) break;
                    std::memcpy(row + static_cast<size_t>(px) * 4u, blk_px + (ly * 4u + lx) * 4u, 4u);
                }
            }
        }
    }
    return VULKEND_FAULT_NONE;
}

vulkend_fault_kind_t vulkend_ycbcr_to_rgba8(vulkend_ycbcr_layout_t layout,
                                            uint32_t width,
                                            uint32_t height,
                                            const uint8_t *y_plane,
                                            uint32_t y_stride,
                                            const uint8_t *u_or_uv_plane,
                                            uint32_t uv_stride,
                                            const uint8_t *v_plane,
                                            uint32_t v_stride,
                                            bool bt709,
                                            bool full_range,
                                            uint8_t *rgba_dst,
                                            uint32_t dst_row_stride) {
    if (!y_plane || !u_or_uv_plane || !rgba_dst || width == 0u || height == 0u) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    if (layout == VULKEND_YCBCR_I420 && !v_plane) return VULKEND_FAULT_DATA_INVALID;
    if (dst_row_stride < width * 4u) return VULKEND_FAULT_DATA_INVALID;

    const float kr = bt709 ? 0.2126f : 0.2990f;
    const float kb = bt709 ? 0.0722f : 0.1140f;
    const float kg = 1.0f - kr - kb;
    const float cr_r = 2.0f * (1.0f - kr);
    const float cb_b = 2.0f * (1.0f - kb);
    const float cr_g = -2.0f * kr * (1.0f - kr) / kg;
    const float cb_g = -2.0f * kb * (1.0f - kb) / kg;

    for (uint32_t y = 0u; y < height; ++y) {
        const uint8_t *yrow = y_plane + static_cast<size_t>(y) * y_stride;
        const uint32_t cy = y >> 1;
        uint8_t *drow = rgba_dst + static_cast<size_t>(y) * dst_row_stride;
        for (uint32_t x = 0u; x < width; ++x) {
            const uint32_t cx = x >> 1;
            const float y_raw = static_cast<float>(yrow[x]);
            float u_raw = 128.0f, v_raw = 128.0f;
            if (layout == VULKEND_YCBCR_NV12) {
                const uint8_t *uvrow = u_or_uv_plane + static_cast<size_t>(cy) * uv_stride;
                u_raw = static_cast<float>(uvrow[cx * 2u + 0u]);
                v_raw = static_cast<float>(uvrow[cx * 2u + 1u]);
            } else {
                u_raw = static_cast<float>(u_or_uv_plane[static_cast<size_t>(cy) * uv_stride + cx]);
                v_raw = static_cast<float>(v_plane[static_cast<size_t>(cy) * v_stride + cx]);
            }
            const float yf = full_range ? (y_raw / 255.0f) : ((y_raw - 16.0f) / 219.0f);
            const float cb = full_range ? ((u_raw - 128.0f) / 255.0f) : ((u_raw - 128.0f) / 224.0f);
            const float cr = full_range ? ((v_raw - 128.0f) / 255.0f) : ((v_raw - 128.0f) / 224.0f);
            const float rf = yf + cr_r * cr;
            const float gf = yf + cb_g * cb + cr_g * cr;
            const float bf = yf + cb_b * cb;
            drow[x * 4u + 0u] = clamp_u8_i32(static_cast<int32_t>(rf * 255.0f + 0.5f));
            drow[x * 4u + 1u] = clamp_u8_i32(static_cast<int32_t>(gf * 255.0f + 0.5f));
            drow[x * 4u + 2u] = clamp_u8_i32(static_cast<int32_t>(bf * 255.0f + 0.5f));
            drow[x * 4u + 3u] = 255u;
        }
    }
    return VULKEND_FAULT_NONE;
}

} // extern "C"

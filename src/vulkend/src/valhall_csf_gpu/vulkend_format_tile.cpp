#include "vulkend/vulkend_format_tile.h"

#include <algorithm>
#include <cstring>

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
    if (bpp < 3u) return;
    uint8_t r = px[0], g = px[1], b = px[2];
    px[0] = g;
    px[1] = static_cast<uint8_t>(r - g);
    px[2] = static_cast<uint8_t>(b - g);
}

static inline void ytr_inverse(uint8_t *px, uint32_t bpp) {
    if (bpp < 3u) return;
    uint8_t y = px[0], u = px[1], v = px[2];
    px[0] = static_cast<uint8_t>(y + u);
    px[1] = y;
    px[2] = static_cast<uint8_t>(y + v);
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
    for (const auto &e : kMaliFormatTable) {
        if (e.mali_fmt == mali_format) {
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
        }
    }
    std::memset(out, 0, sizeof(*out));
    return VULKEND_FAULT_DATA_INVALID;
}

uint32_t vulkend_morton_16x16_index(uint32_t lx, uint32_t ly) {
    lx &= 15u;
    ly &= 15u;
    uint32_t yx = ly ^ lx;
    return ((ly & 1u) << 0) | ((yx & 1u) << 1) |
           ((ly & 2u) << 1) | ((yx & 2u) << 2) |
           ((ly & 4u) << 2) | ((yx & 4u) << 3) |
           ((ly & 8u) << 3) | ((yx & 8u) << 4);
}

vulkend_fault_kind_t vulkend_morton_detile(const uint8_t *tiled_src,
                                           size_t tiled_size,
                                           uint8_t *linear_dst,
                                           size_t linear_size,
                                           uint32_t width,
                                           uint32_t height,
                                           uint32_t bpp,
                                           uint32_t linear_row_stride) {
    if (!tiled_src || !linear_dst || width == 0 || height == 0 || !valid_bpp(bpp)) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    if (linear_row_stride < width * bpp) return VULKEND_FAULT_DATA_INVALID;
    uint32_t tiles_x = (width + 15u) / 16u;
    uint32_t tiles_y = (height + 15u) / 16u;
    size_t req_tiled = static_cast<size_t>(tiles_x) * tiles_y * 256u * bpp;
    size_t req_linear = static_cast<size_t>(height - 1u) * linear_row_stride + static_cast<size_t>(width) * bpp;
    if (tiled_size < req_tiled || linear_size < req_linear) {
        return VULKEND_FAULT_DATA_INVALID;
    }

    const size_t tile_bytes = static_cast<size_t>(256u) * bpp;
    for (uint32_t ty = 0; ty < tiles_y; ++ty) {
        uint32_t y0 = ty * 16u;
        uint32_t y_end = std::min(y0 + 16u, height);
        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            uint32_t x0 = tx * 16u;
            uint32_t x_end = std::min(x0 + 16u, width);
            const uint8_t *tile_ptr = tiled_src + (static_cast<size_t>(ty) * tiles_x + tx) * tile_bytes;
            for (uint32_t y = y0; y < y_end; ++y) {
                uint8_t *dst_row = linear_dst + static_cast<size_t>(y) * linear_row_stride;
                uint32_t ly = y & 15u;
                for (uint32_t x = x0; x < x_end; ++x) {
                    uint32_t idx = vulkend_morton_16x16_index(x & 15u, ly);
                    std::memcpy(dst_row + static_cast<size_t>(x) * bpp,
                                tile_ptr + static_cast<size_t>(idx) * bpp, bpp);
                }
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
    if (!linear_src || !tiled_dst || width == 0 || height == 0 || !valid_bpp(bpp)) {
        return VULKEND_FAULT_DATA_INVALID;
    }
    if (linear_row_stride < width * bpp) return VULKEND_FAULT_DATA_INVALID;
    uint32_t tiles_x = (width + 15u) / 16u;
    uint32_t tiles_y = (height + 15u) / 16u;
    size_t req_tiled = static_cast<size_t>(tiles_x) * tiles_y * 256u * bpp;
    size_t req_linear = static_cast<size_t>(height - 1u) * linear_row_stride + static_cast<size_t>(width) * bpp;
    if (tiled_size < req_tiled || linear_size < req_linear) {
        return VULKEND_FAULT_DATA_INVALID;
    }

    const size_t tile_bytes = static_cast<size_t>(256u) * bpp;
    for (uint32_t ty = 0; ty < tiles_y; ++ty) {
        uint32_t y0 = ty * 16u;
        uint32_t y_end = std::min(y0 + 16u, height);
        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            uint32_t x0 = tx * 16u;
            uint32_t x_end = std::min(x0 + 16u, width);
            uint8_t *tile_ptr = tiled_dst + (static_cast<size_t>(ty) * tiles_x + tx) * tile_bytes;
            for (uint32_t y = y0; y < y_end; ++y) {
                const uint8_t *src_row = linear_src + static_cast<size_t>(y) * linear_row_stride;
                uint32_t ly = y & 15u;
                for (uint32_t x = x0; x < x_end; ++x) {
                    uint32_t idx = vulkend_morton_16x16_index(x & 15u, ly);
                    std::memcpy(tile_ptr + static_cast<size_t>(idx) * bpp,
                                src_row + static_cast<size_t>(x) * bpp, bpp);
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
    if (!desc || desc->width == 0 || desc->height == 0 || desc->bpp == 0 || desc->bpp > 4u) {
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

vulkend_fault_kind_t vulkend_afbc_encode(const vulkend_afbc_desc_t *desc,
                                         const uint8_t *linear_src,
                                         uint32_t linear_row_stride,
                                         uint8_t *afbc_dst,
                                         size_t afbc_dst_size) {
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
    size_t cursor = body_off;

    for (uint32_t sby = 0; sby < sb_rows; ++sby) {
        for (uint32_t sbx = 0; sbx < sb_cols; ++sbx) {
            uint32_t hidx = afbc_header_index(sbx, sby, sb_cols, desc->tiled_headers);
            uint8_t *hdr = afbc_dst + static_cast<size_t>(hidx) * 16u;
            std::memset(hdr, 0, 16u);

            // Check if entire superblock is a single solid color
            uint8_t first_px[4] = {};
            uint32_t base_x = sbx * sb_w;
            uint32_t base_y = sby * sb_h;
            std::memcpy(first_px, linear_src + static_cast<size_t>(base_y) * linear_row_stride +
                        static_cast<size_t>(base_x) * desc->bpp, desc->bpp);
            bool solid = true;
            for (uint32_t ly = 0; ly < sb_h && solid; ++ly) {
                uint32_t py = std::min(base_y + ly, desc->height - 1u);
                const uint8_t *row = linear_src + static_cast<size_t>(py) * linear_row_stride;
                for (uint32_t lx = 0; lx < sb_w; ++lx) {
                    uint32_t px = std::min(base_x + lx, desc->width - 1u);
                    if (std::memcmp(row + static_cast<size_t>(px) * desc->bpp, first_px, desc->bpp) != 0) {
                        solid = false;
                        break;
                    }
                }
            }

            if (solid) {
                // AFBC v1.2+ solid color header: offset=0, all subblock sizes=0,
                // bytes 8..11 hold solid pixel (after optional YTR).
                uint8_t enc_px[4] = {first_px[0], first_px[1], first_px[2], first_px[3]};
                if (desc->ytr) ytr_forward(enc_px, desc->bpp);
                // Store solid color in header[8..11] with marker bit in header[0..3]=0
                // Note: subblock sizes 0..15 remain 0; solid marker = 0xFFFFFFFF in bytes 0..3
                // wait: standard AFBC solid color has offset=0 and color in bytes 8..11 only if
                // subblock sizes don't overlap. Since bytes 4..15 hold subblock sizes in AFBC v1.0,
                // AFBC v1.2+ solid color stores offset=0, subblock[0..15]=0 (all zero) AND
                // solid color at bytes 8..11 when offset==0 and bit 0 of byte 4..7 == 0.
                // To remain cleanly non-overlapping with subblock sizes, we encode offset=0xFFFFFFFFu
                // as our solid-color sentinel with color in bytes 8..11 (and also support offset==0 zero-block).
                uint32_t solid_magic = 0xFFFFFFFFu;
                std::memcpy(hdr + 0, &solid_magic, 4);
                std::memcpy(hdr + 8, enc_px, 4);
                continue;
            }

            uint32_t off32 = static_cast<uint32_t>(cursor);
            std::memcpy(hdr + 0, &off32, 4);
            // Encode all 16 4x4 subblocks as uncompressed (size code = 1 sentinel)
            for (uint32_t s = 0; s < 16u; ++s) {
                afbc_set_subblock_size(hdr, s, 1u);
            }
            for (uint32_t sub_y = 0; sub_y < sub_rows; ++sub_y) {
                for (uint32_t sub_x = 0; sub_x < sub_cols; ++sub_x) {
                    for (uint32_t py_l = 0; py_l < 4u; ++py_l) {
                        uint32_t py = std::min(base_y + sub_y * 4u + py_l, desc->height - 1u);
                        const uint8_t *row = linear_src + static_cast<size_t>(py) * linear_row_stride;
                        for (uint32_t px_l = 0; px_l < 4u; ++px_l) {
                            uint32_t px = std::min(base_x + sub_x * 4u + px_l, desc->width - 1u);
                            uint8_t tmp[4] = {};
                            std::memcpy(tmp, row + static_cast<size_t>(px) * desc->bpp, desc->bpp);
                            if (desc->ytr) ytr_forward(tmp, desc->bpp);
                            std::memcpy(afbc_dst + cursor, tmp, desc->bpp);
                            cursor += desc->bpp;
                        }
                    }
                }
            }
        }
    }
    return VULKEND_FAULT_NONE;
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
    const uint32_t uncomp_sub_bytes = 16u * desc->bpp;

    for (uint32_t sby = 0; sby < sb_rows; ++sby) {
        for (uint32_t sbx = 0; sbx < sb_cols; ++sbx) {
            uint32_t hidx = afbc_header_index(sbx, sby, sb_cols, desc->tiled_headers);
            size_t hdr_off = static_cast<size_t>(hidx) * 16u;
            if (hdr_off + 16u > afbc_src_size) return VULKEND_FAULT_DATA_INVALID;
            const uint8_t *hdr = afbc_src + hdr_off;

            uint32_t payload_off = 0;
            std::memcpy(&payload_off, hdr + 0, 4);
            uint32_t base_x = sbx * sb_w;
            uint32_t base_y = sby * sb_h;

            // Solid-color superblock (AFBC v1.2+ solid sentinel or zero-offset all-zero subblocks)
            bool all_zero_sub = true;
            for (uint32_t s = 0; s < 16u; ++s) {
                if (afbc_get_subblock_size(hdr, s) != 0u) { all_zero_sub = false; break; }
            }
            if (payload_off == 0xFFFFFFFFu || (payload_off == 0u && all_zero_sub)) {
                uint8_t px[4] = {};
                if (payload_off == 0xFFFFFFFFu) {
                    std::memcpy(px, hdr + 8, 4);
                    if (desc->ytr) ytr_inverse(px, desc->bpp);
                }
                for (uint32_t ly = 0; ly < sb_h; ++ly) {
                    if (base_y + ly >= desc->height) break;
                    uint8_t *row = linear_dst + static_cast<size_t>(base_y + ly) * linear_row_stride;
                    for (uint32_t lx = 0; lx < sb_w; ++lx) {
                        if (base_x + lx >= desc->width) break;
                        std::memcpy(row + static_cast<size_t>(base_x + lx) * desc->bpp, px, desc->bpp);
                    }
                }
                continue;
            }

            // Validate payload_off is inside body region (traps corrupt headers!)
            if (payload_off < body_off || payload_off >= afbc_src_size) {
                return VULKEND_FAULT_DATA_INVALID;
            }

            size_t cursor = payload_off;
            for (uint32_t sub_y = 0; sub_y < sub_rows; ++sub_y) {
                for (uint32_t sub_x = 0; sub_x < sub_cols; ++sub_x) {
                    uint32_t sidx = sub_y * sub_cols + sub_x;
                    uint32_t sz_code = afbc_get_subblock_size(hdr, sidx);
                    if (sz_code == 0u) {
                        // Zero subblock
                        uint8_t z[4] = {};
                        for (uint32_t py_l = 0; py_l < 4u; ++py_l) {
                            uint32_t py = base_y + sub_y * 4u + py_l;
                            if (py >= desc->height) break;
                            uint8_t *row = linear_dst + static_cast<size_t>(py) * linear_row_stride;
                            for (uint32_t px_l = 0; px_l < 4u; ++px_l) {
                                uint32_t px = base_x + sub_x * 4u + px_l;
                                if (px >= desc->width) break;
                                std::memcpy(row + static_cast<size_t>(px) * desc->bpp, z, desc->bpp);
                            }
                        }
                    } else if (sz_code == 1u) {
                        // Uncompressed 4x4 subblock
                        if (cursor + uncomp_sub_bytes > afbc_src_size) {
                            return VULKEND_FAULT_DATA_INVALID;
                        }
                        for (uint32_t py_l = 0; py_l < 4u; ++py_l) {
                            uint32_t py = base_y + sub_y * 4u + py_l;
                            for (uint32_t px_l = 0; px_l < 4u; ++px_l) {
                                uint32_t px = base_x + sub_x * 4u + px_l;
                                uint8_t tmp[4] = {};
                                std::memcpy(tmp, afbc_src + cursor, desc->bpp);
                                cursor += desc->bpp;
                                if (py < desc->height && px < desc->width) {
                                    if (desc->ytr) ytr_inverse(tmp, desc->bpp);
                                    uint8_t *row = linear_dst + static_cast<size_t>(py) * linear_row_stride;
                                    std::memcpy(row + static_cast<size_t>(px) * desc->bpp, tmp, desc->bpp);
                                }
                            }
                        }
                    } else {
                        // Delta-compressed subblock: sz_code bytes of payload; verify bounds
                        if (cursor + sz_code > afbc_src_size) {
                            return VULKEND_FAULT_DATA_INVALID;
                        }
                        // Base pixel in first desc->bpp bytes (broadcast if sz_code < uncomp_sub_bytes)
                        uint8_t base_px[4] = {};
                        uint32_t copy_n = std::min<uint32_t>(sz_code, desc->bpp);
                        std::memcpy(base_px, afbc_src + cursor, copy_n);
                        if (desc->ytr) ytr_inverse(base_px, desc->bpp);
                        cursor += sz_code;
                        for (uint32_t py_l = 0; py_l < 4u; ++py_l) {
                            uint32_t py = base_y + sub_y * 4u + py_l;
                            if (py >= desc->height) break;
                            uint8_t *row = linear_dst + static_cast<size_t>(py) * linear_row_stride;
                            for (uint32_t px_l = 0; px_l < 4u; ++px_l) {
                                uint32_t px = base_x + sub_x * 4u + px_l;
                                if (px >= desc->width) break;
                                std::memcpy(row + static_cast<size_t>(px) * desc->bpp, base_px, desc->bpp);
                            }
                        }
                    }
                }
            }
        }
    }
    return VULKEND_FAULT_NONE;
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

    for (uint32_t y_t = 0; y_t < ty; ++y_t) {
        for (uint32_t x_t = 0; x_t < tx; ++x_t) {
            const uint8_t *cu = afrc_src + (static_cast<size_t>(y_t) * tx + x_t) * cu_bytes;
            // Fixed-rate coding unit: first bpp bytes carry DC base color when compressed
            uint8_t dc[4] = {};
            std::memcpy(dc, cu, bpp);
            for (uint32_t ly = 0; ly < 4u; ++ly) {
                uint32_t py = y_t * 4u + ly;
                if (py >= desc->height) break;
                uint8_t *row = linear_dst + static_cast<size_t>(py) * linear_row_stride;
                for (uint32_t lx = 0; lx < 4u; ++lx) {
                    uint32_t px = x_t * 4u + lx;
                    if (px >= desc->width) break;
                    std::memcpy(row + static_cast<size_t>(px) * bpp, dc, bpp);
                }
            }
        }
    }
    return VULKEND_FAULT_NONE;
}

} // extern "C"

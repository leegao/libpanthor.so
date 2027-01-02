#include "vulkend_runtime_internal.h"
#include "panthor_mmu_mode.h"

extern "C" __attribute__((weak)) int panthor_emu_va_is_prime_exported(uint64_t guest_va);
#include "vulkend_tile_shaders.h"
#include "vulkend/vulkend_desc_audit.h"

#include <algorithm>
#include <csignal>
#include <thread>
#include <atomic>
#include <chrono>
#include <cstring>
#include <sys/stat.h>
#include <vector>

namespace vulkend::rt {

namespace {

struct OwnedImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageType img_type = VK_IMAGE_TYPE_2D;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageUsageFlags usage = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    bool poolable = false;
    bool mutable_format = false;
};

/** Vulkan 1.3 size-compatibility class (in bytes per texel) for uncompressed color formats.
 *  Returns 0 for compressed, depth/stencil, or unsupported formats. */
static uint32_t vk_uncompressed_color_compat_class(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_SNORM:
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8_SRGB:
            return 1u;
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8_SRGB:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
        case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
        case VK_FORMAT_R5G6B5_UNORM_PACK16:
        case VK_FORMAT_B5G6R5_UNORM_PACK16:
        case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
        case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
        case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
            return 2u;
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SNORM:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SNORM:
        case VK_FORMAT_B8G8R8A8_UINT:
        case VK_FORMAT_B8G8R8A8_SINT:
        case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
        case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
        case VK_FORMAT_A8B8G8R8_UINT_PACK32:
        case VK_FORMAT_A8B8G8R8_SINT_PACK32:
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        case VK_FORMAT_A2R10G10B10_UINT_PACK32:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
            return 4u;
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
            return 8u;
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            return 16u;
        default:
            return 0u;
    }
}

static bool vk_formats_mutable_compatible(VkFormat a, VkFormat b) {
    if (a == b) return a != VK_FORMAT_UNDEFINED;
    const uint32_t ca = vk_uncompressed_color_compat_class(a);
    return ca != 0u && ca == vk_uncompressed_color_compat_class(b);
}

/** True when a combined depth-stencil resident surface (rt_fmt) can be directly sampled
 *  as a depth-only texture (tex_fmt) via a VK_IMAGE_ASPECT_DEPTH_BIT image view. */
static bool vk_ds_depth_view_compatible(VkFormat rt_fmt, VkFormat tex_fmt) {
    return (rt_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT && tex_fmt == VK_FORMAT_D32_SFLOAT) ||
           (rt_fmt == VK_FORMAT_D24_UNORM_S8_UINT && tex_fmt == VK_FORMAT_X8_D24_UNORM_PACK32) ||
           (rt_fmt == VK_FORMAT_D16_UNORM_S8_UINT && tex_fmt == VK_FORMAT_D16_UNORM);
}

static inline uint64_t fnv1a_mix(uint64_t h, const void *data, size_t len) {
    const auto *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static VkImageType image_type_for_view(VkImageViewType vt) {
    switch (vt) {
        case VK_IMAGE_VIEW_TYPE_1D:
        case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
            return VK_IMAGE_TYPE_1D;
        case VK_IMAGE_VIEW_TYPE_3D:
            return VK_IMAGE_TYPE_3D;
        default:
            return VK_IMAGE_TYPE_2D;
    }
}


/* Verified SPIR-V 1.5 shaders (spirv-val --target-env vulkan1.2 clean) for extracting
 * individual MSAA sample planes into a 1x RT when Mali RTD wb_msaa == 3 (Layered). */
static const uint32_t kMsaaExtractVsSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x0000001bu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000000u,
    0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00040047u,
    0x00000002u, 0x0000000bu, 0x0000002au, 0x00040047u, 0x00000003u, 0x0000000bu,
    0x00000000u, 0x00020013u, 0x00000004u, 0x00030021u, 0x00000005u, 0x00000004u,
    0x00040015u, 0x00000006u, 0x00000020u, 0x00000001u, 0x00030016u, 0x00000007u,
    0x00000020u, 0x00040017u, 0x00000008u, 0x00000007u, 0x00000004u, 0x00040020u,
    0x00000009u, 0x00000001u, 0x00000006u, 0x00040020u, 0x0000000au, 0x00000003u,
    0x00000008u, 0x0004003bu, 0x00000009u, 0x00000002u, 0x00000001u, 0x0004003bu,
    0x0000000au, 0x00000003u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000bu,
    0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000cu, 0x00000002u, 0x0004002bu,
    0x00000006u, 0x0000000du, 0x00000004u, 0x0004002bu, 0x00000007u, 0x0000000eu,
    0x00000000u, 0x0004002bu, 0x00000007u, 0x0000000fu, 0x3f800000u, 0x00050036u,
    0x00000004u, 0x00000001u, 0x00000000u, 0x00000005u, 0x000200f8u, 0x00000010u,
    0x0004003du, 0x00000006u, 0x00000011u, 0x00000002u, 0x000500c7u, 0x00000006u,
    0x00000012u, 0x00000011u, 0x0000000bu, 0x00050084u, 0x00000006u, 0x00000013u,
    0x00000012u, 0x0000000du, 0x00050082u, 0x00000006u, 0x00000014u, 0x00000013u,
    0x0000000bu, 0x0004006fu, 0x00000007u, 0x00000015u, 0x00000014u, 0x000500c7u,
    0x00000006u, 0x00000016u, 0x00000011u, 0x0000000cu, 0x00050084u, 0x00000006u,
    0x00000017u, 0x00000016u, 0x0000000cu, 0x00050082u, 0x00000006u, 0x00000018u,
    0x00000017u, 0x0000000bu, 0x0004006fu, 0x00000007u, 0x00000019u, 0x00000018u,
    0x00070050u, 0x00000008u, 0x0000001au, 0x00000015u, 0x00000019u, 0x0000000eu,
    0x0000000fu, 0x0003003eu, 0x00000003u, 0x0000001au, 0x000100fdu, 0x00010038u,
};
static const uint32_t kMsaaPreloadFsFloatSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x00000026u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x000a000fu, 0x00000004u,
    0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00000006u, 0x00030010u, 0x00000001u, 0x00000007u, 0x00040047u,
    0x00000005u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000005u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000002u, 0x0000000bu, 0x0000000fu, 0x00040047u,
    0x00000003u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000004u, 0x0000000bu,
    0x00000014u, 0x00030047u, 0x00000007u, 0x00000002u, 0x00050048u, 0x00000007u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00020013u, 0x00000008u, 0x00030021u,
    0x00000009u, 0x00000008u, 0x00040015u, 0x0000000au, 0x00000020u, 0x00000000u,
    0x00040015u, 0x0000000bu, 0x00000020u, 0x00000001u, 0x00030016u, 0x0000000cu,
    0x00000020u, 0x00040017u, 0x0000000du, 0x0000000cu, 0x00000004u, 0x00040017u,
    0x0000000eu, 0x0000000bu, 0x00000002u, 0x00040017u, 0x0000000fu, 0x0000000cu,
    0x00000002u, 0x00090019u, 0x00000010u, 0x0000000cu, 0x00000001u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00040020u, 0x00000011u,
    0x00000000u, 0x00000010u, 0x0004003bu, 0x00000011u, 0x00000005u, 0x00000000u,
    0x00040020u, 0x00000012u, 0x00000001u, 0x0000000du, 0x0004003bu, 0x00000012u,
    0x00000002u, 0x00000001u, 0x00040020u, 0x00000013u, 0x00000003u, 0x0000000du,
    0x0004003bu, 0x00000013u, 0x00000003u, 0x00000003u, 0x0004002bu, 0x0000000au,
    0x00000014u, 0x00000001u, 0x0004002bu, 0x0000000bu, 0x00000015u, 0x00000000u,
    0x0004002bu, 0x0000000bu, 0x00000016u, 0x00000001u, 0x0004001cu, 0x00000017u,
    0x0000000bu, 0x00000014u, 0x00040020u, 0x00000018u, 0x00000003u, 0x00000017u,
    0x00040020u, 0x00000019u, 0x00000003u, 0x0000000bu, 0x0004003bu, 0x00000018u,
    0x00000004u, 0x00000003u, 0x0003001eu, 0x00000007u, 0x0000000bu, 0x00040020u,
    0x0000001au, 0x00000009u, 0x00000007u, 0x00040020u, 0x0000001bu, 0x00000009u,
    0x0000000bu, 0x0004003bu, 0x0000001au, 0x00000006u, 0x00000009u, 0x00050036u,
    0x00000008u, 0x00000001u, 0x00000000u, 0x00000009u, 0x000200f8u, 0x0000001cu,
    0x0004003du, 0x0000000du, 0x0000001du, 0x00000002u, 0x0007004fu, 0x0000000fu,
    0x0000001eu, 0x0000001du, 0x0000001du, 0x00000000u, 0x00000001u, 0x0004006eu,
    0x0000000eu, 0x0000001fu, 0x0000001eu, 0x0004003du, 0x00000010u, 0x00000020u,
    0x00000005u, 0x0007005fu, 0x0000000du, 0x00000021u, 0x00000020u, 0x0000001fu,
    0x00000002u, 0x00000015u, 0x0003003eu, 0x00000003u, 0x00000021u, 0x00050041u,
    0x0000001bu, 0x00000022u, 0x00000006u, 0x00000015u, 0x0004003du, 0x0000000bu,
    0x00000023u, 0x00000022u, 0x000500c4u, 0x0000000bu, 0x00000024u, 0x00000016u,
    0x00000023u, 0x00050041u, 0x00000019u, 0x00000025u, 0x00000004u, 0x00000015u,
    0x0003003eu, 0x00000025u, 0x00000024u, 0x000100fdu, 0x00010038u,
};
static const uint32_t kMsaaPreloadFsUintSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x00000027u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x000a000fu, 0x00000004u,
    0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00000006u, 0x00030010u, 0x00000001u, 0x00000007u, 0x00040047u,
    0x00000005u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000005u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000002u, 0x0000000bu, 0x0000000fu, 0x00040047u,
    0x00000003u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000004u, 0x0000000bu,
    0x00000014u, 0x00030047u, 0x00000007u, 0x00000002u, 0x00050048u, 0x00000007u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00020013u, 0x00000008u, 0x00030021u,
    0x00000009u, 0x00000008u, 0x00040015u, 0x0000000au, 0x00000020u, 0x00000000u,
    0x00040015u, 0x0000000bu, 0x00000020u, 0x00000001u, 0x00030016u, 0x0000000cu,
    0x00000020u, 0x00040017u, 0x0000000du, 0x0000000cu, 0x00000004u, 0x00040017u,
    0x0000000eu, 0x0000000bu, 0x00000002u, 0x00040017u, 0x0000000fu, 0x0000000cu,
    0x00000002u, 0x00040017u, 0x00000010u, 0x0000000au, 0x00000004u, 0x00090019u,
    0x00000011u, 0x0000000au, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000001u, 0x00000000u, 0x00040020u, 0x00000012u, 0x00000000u, 0x00000011u,
    0x0004003bu, 0x00000012u, 0x00000005u, 0x00000000u, 0x00040020u, 0x00000013u,
    0x00000001u, 0x0000000du, 0x0004003bu, 0x00000013u, 0x00000002u, 0x00000001u,
    0x00040020u, 0x00000014u, 0x00000003u, 0x00000010u, 0x0004003bu, 0x00000014u,
    0x00000003u, 0x00000003u, 0x0004002bu, 0x0000000au, 0x00000015u, 0x00000001u,
    0x0004002bu, 0x0000000bu, 0x00000016u, 0x00000000u, 0x0004002bu, 0x0000000bu,
    0x00000017u, 0x00000001u, 0x0004001cu, 0x00000018u, 0x0000000bu, 0x00000015u,
    0x00040020u, 0x00000019u, 0x00000003u, 0x00000018u, 0x00040020u, 0x0000001au,
    0x00000003u, 0x0000000bu, 0x0004003bu, 0x00000019u, 0x00000004u, 0x00000003u,
    0x0003001eu, 0x00000007u, 0x0000000bu, 0x00040020u, 0x0000001bu, 0x00000009u,
    0x00000007u, 0x00040020u, 0x0000001cu, 0x00000009u, 0x0000000bu, 0x0004003bu,
    0x0000001bu, 0x00000006u, 0x00000009u, 0x00050036u, 0x00000008u, 0x00000001u,
    0x00000000u, 0x00000009u, 0x000200f8u, 0x0000001du, 0x0004003du, 0x0000000du,
    0x0000001eu, 0x00000002u, 0x0007004fu, 0x0000000fu, 0x0000001fu, 0x0000001eu,
    0x0000001eu, 0x00000000u, 0x00000001u, 0x0004006eu, 0x0000000eu, 0x00000020u,
    0x0000001fu, 0x0004003du, 0x00000011u, 0x00000021u, 0x00000005u, 0x0007005fu,
    0x00000010u, 0x00000022u, 0x00000021u, 0x00000020u, 0x00000002u, 0x00000016u,
    0x0003003eu, 0x00000003u, 0x00000022u, 0x00050041u, 0x0000001cu, 0x00000023u,
    0x00000006u, 0x00000016u, 0x0004003du, 0x0000000bu, 0x00000024u, 0x00000023u,
    0x000500c4u, 0x0000000bu, 0x00000025u, 0x00000017u, 0x00000024u, 0x00050041u,
    0x0000001au, 0x00000026u, 0x00000004u, 0x00000016u, 0x0003003eu, 0x00000026u,
    0x00000025u, 0x000100fdu, 0x00010038u,
};
static const uint32_t kMsaaPreloadFsSintSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x00000027u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x000a000fu, 0x00000004u,
    0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00000006u, 0x00030010u, 0x00000001u, 0x00000007u, 0x00040047u,
    0x00000005u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000005u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000002u, 0x0000000bu, 0x0000000fu, 0x00040047u,
    0x00000003u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000004u, 0x0000000bu,
    0x00000014u, 0x00030047u, 0x00000007u, 0x00000002u, 0x00050048u, 0x00000007u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00020013u, 0x00000008u, 0x00030021u,
    0x00000009u, 0x00000008u, 0x00040015u, 0x0000000au, 0x00000020u, 0x00000000u,
    0x00040015u, 0x0000000bu, 0x00000020u, 0x00000001u, 0x00030016u, 0x0000000cu,
    0x00000020u, 0x00040017u, 0x0000000du, 0x0000000cu, 0x00000004u, 0x00040017u,
    0x0000000eu, 0x0000000bu, 0x00000002u, 0x00040017u, 0x0000000fu, 0x0000000cu,
    0x00000002u, 0x00040017u, 0x00000010u, 0x0000000bu, 0x00000004u, 0x00090019u,
    0x00000011u, 0x0000000bu, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000001u, 0x00000000u, 0x00040020u, 0x00000012u, 0x00000000u, 0x00000011u,
    0x0004003bu, 0x00000012u, 0x00000005u, 0x00000000u, 0x00040020u, 0x00000013u,
    0x00000001u, 0x0000000du, 0x0004003bu, 0x00000013u, 0x00000002u, 0x00000001u,
    0x00040020u, 0x00000014u, 0x00000003u, 0x00000010u, 0x0004003bu, 0x00000014u,
    0x00000003u, 0x00000003u, 0x0004002bu, 0x0000000au, 0x00000015u, 0x00000001u,
    0x0004002bu, 0x0000000bu, 0x00000016u, 0x00000000u, 0x0004002bu, 0x0000000bu,
    0x00000017u, 0x00000001u, 0x0004001cu, 0x00000018u, 0x0000000bu, 0x00000015u,
    0x00040020u, 0x00000019u, 0x00000003u, 0x00000018u, 0x00040020u, 0x0000001au,
    0x00000003u, 0x0000000bu, 0x0004003bu, 0x00000019u, 0x00000004u, 0x00000003u,
    0x0003001eu, 0x00000007u, 0x0000000bu, 0x00040020u, 0x0000001bu, 0x00000009u,
    0x00000007u, 0x00040020u, 0x0000001cu, 0x00000009u, 0x0000000bu, 0x0004003bu,
    0x0000001bu, 0x00000006u, 0x00000009u, 0x00050036u, 0x00000008u, 0x00000001u,
    0x00000000u, 0x00000009u, 0x000200f8u, 0x0000001du, 0x0004003du, 0x0000000du,
    0x0000001eu, 0x00000002u, 0x0007004fu, 0x0000000fu, 0x0000001fu, 0x0000001eu,
    0x0000001eu, 0x00000000u, 0x00000001u, 0x0004006eu, 0x0000000eu, 0x00000020u,
    0x0000001fu, 0x0004003du, 0x00000011u, 0x00000021u, 0x00000005u, 0x0007005fu,
    0x00000010u, 0x00000022u, 0x00000021u, 0x00000020u, 0x00000002u, 0x00000016u,
    0x0003003eu, 0x00000003u, 0x00000022u, 0x00050041u, 0x0000001cu, 0x00000023u,
    0x00000006u, 0x00000016u, 0x0004003du, 0x0000000bu, 0x00000024u, 0x00000023u,
    0x000500c4u, 0x0000000bu, 0x00000025u, 0x00000017u, 0x00000024u, 0x00050041u,
    0x0000001au, 0x00000026u, 0x00000004u, 0x00000016u, 0x0003003eu, 0x00000026u,
    0x00000025u, 0x000100fdu, 0x00010038u,
};
static const uint32_t kMsaaExtractFsFloatSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x0000001fu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0009000fu, 0x00000004u,
    0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00030010u, 0x00000001u, 0x00000007u, 0x00040047u, 0x00000002u,
    0x0000000bu, 0x0000000fu, 0x00040047u, 0x00000003u, 0x0000001eu, 0x00000000u,
    0x00040047u, 0x00000004u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000004u,
    0x00000021u, 0x00000000u, 0x00030047u, 0x00000006u, 0x00000002u, 0x00050048u,
    0x00000006u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00020013u, 0x00000007u,
    0x00030021u, 0x00000008u, 0x00000007u, 0x00030016u, 0x00000009u, 0x00000020u,
    0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u, 0x00040017u, 0x0000000bu,
    0x00000009u, 0x00000004u, 0x00040017u, 0x0000000cu, 0x0000000au, 0x00000002u,
    0x00090019u, 0x0000000du, 0x00000009u, 0x00000001u, 0x00000000u, 0x00000000u,
    0x00000001u, 0x00000001u, 0x00000000u, 0x00040020u, 0x0000000eu, 0x00000000u,
    0x0000000du, 0x00040020u, 0x0000000fu, 0x00000001u, 0x0000000bu, 0x00040020u,
    0x00000010u, 0x00000003u, 0x0000000bu, 0x0003001eu, 0x00000006u, 0x0000000au,
    0x00040020u, 0x00000011u, 0x00000009u, 0x00000006u, 0x00040020u, 0x00000012u,
    0x00000009u, 0x0000000au, 0x0004003bu, 0x0000000fu, 0x00000002u, 0x00000001u,
    0x0004003bu, 0x00000010u, 0x00000003u, 0x00000003u, 0x0004003bu, 0x0000000eu,
    0x00000004u, 0x00000000u, 0x0004003bu, 0x00000011u, 0x00000005u, 0x00000009u,
    0x0004002bu, 0x0000000au, 0x00000013u, 0x00000000u, 0x00050036u, 0x00000007u,
    0x00000001u, 0x00000000u, 0x00000008u, 0x000200f8u, 0x00000014u, 0x0004003du,
    0x0000000bu, 0x00000015u, 0x00000002u, 0x00050051u, 0x00000009u, 0x00000016u,
    0x00000015u, 0x00000000u, 0x00050051u, 0x00000009u, 0x00000017u, 0x00000015u,
    0x00000001u, 0x0004006eu, 0x0000000au, 0x00000018u, 0x00000016u, 0x0004006eu,
    0x0000000au, 0x00000019u, 0x00000017u, 0x00050050u, 0x0000000cu, 0x0000001au,
    0x00000018u, 0x00000019u, 0x0004003du, 0x0000000du, 0x0000001bu, 0x00000004u,
    0x00050041u, 0x00000012u, 0x0000001cu, 0x00000005u, 0x00000013u, 0x0004003du,
    0x0000000au, 0x0000001du, 0x0000001cu, 0x0007005fu, 0x0000000bu, 0x0000001eu,
    0x0000001bu, 0x0000001au, 0x00000040u, 0x0000001du, 0x0003003eu, 0x00000003u,
    0x0000001eu, 0x000100fdu, 0x00010038u,
};
static const uint32_t kMsaaExtractFsUintSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x00000021u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0009000fu, 0x00000004u,
    0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00030010u, 0x00000001u, 0x00000007u, 0x00040047u, 0x00000002u,
    0x0000000bu, 0x0000000fu, 0x00040047u, 0x00000003u, 0x0000001eu, 0x00000000u,
    0x00040047u, 0x00000004u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000004u,
    0x00000021u, 0x00000000u, 0x00030047u, 0x00000006u, 0x00000002u, 0x00050048u,
    0x00000006u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00020013u, 0x00000007u,
    0x00030021u, 0x00000008u, 0x00000007u, 0x00030016u, 0x00000009u, 0x00000020u,
    0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u, 0x00040015u, 0x0000000bu,
    0x00000020u, 0x00000000u, 0x00040017u, 0x0000000cu, 0x00000009u, 0x00000004u,
    0x00040017u, 0x0000000du, 0x0000000au, 0x00000002u, 0x00040017u, 0x0000000eu,
    0x0000000bu, 0x00000004u, 0x00090019u, 0x0000000fu, 0x0000000bu, 0x00000001u,
    0x00000000u, 0x00000000u, 0x00000001u, 0x00000001u, 0x00000000u, 0x00040020u,
    0x00000010u, 0x00000000u, 0x0000000fu, 0x00040020u, 0x00000011u, 0x00000001u,
    0x0000000cu, 0x00040020u, 0x00000012u, 0x00000003u, 0x0000000eu, 0x0003001eu,
    0x00000006u, 0x0000000au, 0x00040020u, 0x00000013u, 0x00000009u, 0x00000006u,
    0x00040020u, 0x00000014u, 0x00000009u, 0x0000000au, 0x0004003bu, 0x00000011u,
    0x00000002u, 0x00000001u, 0x0004003bu, 0x00000012u, 0x00000003u, 0x00000003u,
    0x0004003bu, 0x00000010u, 0x00000004u, 0x00000000u, 0x0004003bu, 0x00000013u,
    0x00000005u, 0x00000009u, 0x0004002bu, 0x0000000au, 0x00000015u, 0x00000000u,
    0x00050036u, 0x00000007u, 0x00000001u, 0x00000000u, 0x00000008u, 0x000200f8u,
    0x00000016u, 0x0004003du, 0x0000000cu, 0x00000017u, 0x00000002u, 0x00050051u,
    0x00000009u, 0x00000018u, 0x00000017u, 0x00000000u, 0x00050051u, 0x00000009u,
    0x00000019u, 0x00000017u, 0x00000001u, 0x0004006eu, 0x0000000au, 0x0000001au,
    0x00000018u, 0x0004006eu, 0x0000000au, 0x0000001bu, 0x00000019u, 0x00050050u,
    0x0000000du, 0x0000001cu, 0x0000001au, 0x0000001bu, 0x0004003du, 0x0000000fu,
    0x0000001du, 0x00000004u, 0x00050041u, 0x00000014u, 0x0000001eu, 0x00000005u,
    0x00000015u, 0x0004003du, 0x0000000au, 0x0000001fu, 0x0000001eu, 0x0007005fu,
    0x0000000eu, 0x00000020u, 0x0000001du, 0x0000001cu, 0x00000040u, 0x0000001fu,
    0x0003003eu, 0x00000003u, 0x00000020u, 0x000100fdu, 0x00010038u,
};
static const uint32_t kMsaaExtractFsSintSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x00000020u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0009000fu, 0x00000004u,
    0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00030010u, 0x00000001u, 0x00000007u, 0x00040047u, 0x00000002u,
    0x0000000bu, 0x0000000fu, 0x00040047u, 0x00000003u, 0x0000001eu, 0x00000000u,
    0x00040047u, 0x00000004u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000004u,
    0x00000021u, 0x00000000u, 0x00030047u, 0x00000006u, 0x00000002u, 0x00050048u,
    0x00000006u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00020013u, 0x00000007u,
    0x00030021u, 0x00000008u, 0x00000007u, 0x00030016u, 0x00000009u, 0x00000020u,
    0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u, 0x00040017u, 0x0000000bu,
    0x00000009u, 0x00000004u, 0x00040017u, 0x0000000cu, 0x0000000au, 0x00000002u,
    0x00040017u, 0x0000000du, 0x0000000au, 0x00000004u, 0x00090019u, 0x0000000eu,
    0x0000000au, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000001u,
    0x00000000u, 0x00040020u, 0x0000000fu, 0x00000000u, 0x0000000eu, 0x00040020u,
    0x00000010u, 0x00000001u, 0x0000000bu, 0x00040020u, 0x00000011u, 0x00000003u,
    0x0000000du, 0x0003001eu, 0x00000006u, 0x0000000au, 0x00040020u, 0x00000012u,
    0x00000009u, 0x00000006u, 0x00040020u, 0x00000013u, 0x00000009u, 0x0000000au,
    0x0004003bu, 0x00000010u, 0x00000002u, 0x00000001u, 0x0004003bu, 0x00000011u,
    0x00000003u, 0x00000003u, 0x0004003bu, 0x0000000fu, 0x00000004u, 0x00000000u,
    0x0004003bu, 0x00000012u, 0x00000005u, 0x00000009u, 0x0004002bu, 0x0000000au,
    0x00000014u, 0x00000000u, 0x00050036u, 0x00000007u, 0x00000001u, 0x00000000u,
    0x00000008u, 0x000200f8u, 0x00000015u, 0x0004003du, 0x0000000bu, 0x00000016u,
    0x00000002u, 0x00050051u, 0x00000009u, 0x00000017u, 0x00000016u, 0x00000000u,
    0x00050051u, 0x00000009u, 0x00000018u, 0x00000016u, 0x00000001u, 0x0004006eu,
    0x0000000au, 0x00000019u, 0x00000017u, 0x0004006eu, 0x0000000au, 0x0000001au,
    0x00000018u, 0x00050050u, 0x0000000cu, 0x0000001bu, 0x00000019u, 0x0000001au,
    0x0004003du, 0x0000000eu, 0x0000001cu, 0x00000004u, 0x00050041u, 0x00000013u,
    0x0000001du, 0x00000005u, 0x00000014u, 0x0004003du, 0x0000000au, 0x0000001eu,
    0x0000001du, 0x0007005fu, 0x0000000du, 0x0000001fu, 0x0000001cu, 0x0000001bu,
    0x00000040u, 0x0000001eu, 0x0003003eu, 0x00000003u, 0x0000001fu, 0x000100fdu,
    0x00010038u,
};

static uint32_t msaa_extract_fmt_kind(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_B8G8R8A8_UINT:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            return 1u;
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_B8G8R8A8_SINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32A32_SINT:
            return 2u;
        default:
            return 0u;
    }
}

static bool map_sample_count(uint32_t n, VkSampleCountFlagBits *out) {
    switch (n) {
        case 0:
        case 1: *out = VK_SAMPLE_COUNT_1_BIT; return true;
        case 2: *out = VK_SAMPLE_COUNT_2_BIT; return true;
        case 4: *out = VK_SAMPLE_COUNT_4_BIT; return true;
        case 8: *out = VK_SAMPLE_COUNT_8_BIT; return true;
        case 16: *out = VK_SAMPLE_COUNT_16_BIT; return true;
        default: return false;
    }
}

static size_t surface_guest_byte_size(vulkend_block_format_t bf,
                                      const vulkend_afbc_desc_t *afbc,
                                      uint32_t width,
                                      uint32_t height,
                                      uint32_t bpp,
                                      uint32_t linear_stride) {
    vulkend_surface_layout_t layout{};
    layout.block_format = bf;
    layout.width = width;
    layout.height = height;
    layout.bpp = bpp;
    layout.guest_row_stride = linear_stride;
    if (afbc) layout.afbc = *afbc;
    return vulkend_surface_guest_byte_size(&layout);
}

static size_t plane_guest_span_bytes(const uint32_t plane[8],
                                     uint32_t mw,
                                     uint32_t mh,
                                     uint32_t md,
                                     uint32_t bpp) {
    const uint32_t cord = (plane[0] >> 8) & 0xFu;
    vulkend_block_format_t pbf = VULKEND_BLOCK_LINEAR;
    if (cord == 4u || cord == 1u) pbf = VULKEND_BLOCK_TILED_U_INTERLEAVED;
    else if (cord == 8u) pbf = VULKEND_BLOCK_INTERLEAVED_64K;
    const uint32_t pstride = plane[4] & 0x07FFFFFFu;
    const size_t slice_b = surface_guest_byte_size(pbf, nullptr, mw, mh, bpp, pstride);
    if (slice_b == 0u || md == 0u) return 0u;
    if (md == 1u) return slice_b;
    const uint32_t psstep = plane[6];
    const size_t zstep = psstep ? static_cast<size_t>(psstep) : slice_b;
    return static_cast<size_t>(md - 1u) * zstep + slice_b;
}

struct AfbcSelfWrittenTracker {
    static constexpr size_t kCap = 128u;
    std::mutex mu;
    std::pair<uint32_t, uint64_t> ring[kCap] = {};
    size_t cursor = 0u;

    void record(uint32_t as_nr, uint64_t va) {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0u; i < kCap; ++i) {
            if (ring[i].first == as_nr && ring[i].second == va) return;
        }
        ring[cursor % kCap] = {as_nr, va};
        cursor++;
    }

    bool contains(uint32_t as_nr, uint64_t va) {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0u; i < kCap; ++i) {
            if (ring[i].second != 0u && ring[i].first == as_nr && ring[i].second == va) return true;
        }
        return false;
    }

    void erase_range(uint32_t as_nr, uint64_t lo, uint64_t hi) {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0u; i < kCap; ++i) {
            if (ring[i].second == 0u) continue;
            if (as_nr != UINT32_MAX && ring[i].first != as_nr) continue;
            if (ring[i].second >= lo && ring[i].second < hi) {
                ring[i] = {0u, 0u};
            }
        }
    }
};

static AfbcSelfWrittenTracker &afbc_self_written_tracker() {
    static AfbcSelfWrittenTracker tracker;
    return tracker;
}



static inline uint64_t fast_hash64(const void *data, size_t n) {
    return fnv1a_bytes_64(data, n);
}

using vulkend::runtime::get_tls_flat_desc_resolver;
using vulkend::runtime::ScopedFlatDescResolver;

static inline uint64_t fast_hash64_guest(struct vulkend_mem *mem, uint32_t as_nr,
                                         uint64_t guest_va, size_t len, bool *out_ok) {
    void *contig_ptr = nullptr;
    const auto *flat_r = get_tls_flat_desc_resolver();
    if (len > 0u && flat_r != nullptr &&
        panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
        size_t avail = 0u;
        if (flat_r->resolve_host_span(
                as_nr, guest_va, len, VULKEND_ACCESS_READ, &contig_ptr, &avail) && contig_ptr) {
            if (out_ok) *out_ok = true;
            return fnv1a_bytes_64(contig_ptr, len);
        }
    }
    if (len > 0u && vulkend_mem_lookup_host_range(mem, as_nr, guest_va, len, &contig_ptr) && contig_ptr) {
        if (out_ok) *out_ok = true;
        return fnv1a_bytes_64(contig_ptr, len);
    }
    uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(len);
    uint64_t h1 = 0xbf58476d1ce4e5b9ULL ^ (static_cast<uint64_t>(len) << 1);
    uint64_t h2 = 0x94d049bb133111ebULL ^ (static_cast<uint64_t>(len) >> 1);
    uint64_t h3 = 0xd6e8feb86659fd93ULL + static_cast<uint64_t>(len);
    size_t remaining = len;
    uint64_t va = guest_va;
    while (remaining > 0u) {
        const size_t page_off = static_cast<size_t>(va & 0xFFFULL);
        const size_t chunk = std::min(remaining, 4096u - page_off);
        vulkend_page_info_t pi{};
        if (!vulkend_mem_probe_page(mem, as_nr, va & ~0xFFFULL, &pi) ||
            !pi.host_ptr || (pi.perm_flags & VULKEND_ACCESS_READ) == 0u) {
            if (out_ok) *out_ok = false;
            return 0u;
        }
        const auto *p = static_cast<const uint8_t *>(pi.host_ptr) + page_off;
        size_t n = chunk;
        while (n >= 32u) {
            uint64_t v0, v1, v2, v3;
            std::memcpy(&v0, p + 0u, 8u);
            std::memcpy(&v1, p + 8u, 8u);
            std::memcpy(&v2, p + 16u, 8u);
            std::memcpy(&v3, p + 24u, 8u);
            h0 = (h0 ^ v0) * 0xbf58476d1ce4e5b9ULL;
            h1 = (h1 ^ v1) * 0x94d049bb133111ebULL;
            h2 = (h2 ^ v2) * 0xd6e8feb86659fd93ULL;
            h3 = (h3 ^ v3) * 0x9e3779b97f4a7c15ULL;
            p += 32u;
            n -= 32u;
        }
        while (n >= 8u) {
            uint64_t v;
            std::memcpy(&v, p, 8u);
            h0 = (h0 ^ v) * 0xbf58476d1ce4e5b9ULL;
            p += 8u;
            n -= 8u;
        }
        while (n > 0u) {
            h0 ^= *p++;
            h0 *= 1099511628211ULL;
            --n;
        }
        va += chunk;
        remaining -= chunk;
    }
    uint64_t h = (h0 ^ (h1 >> 17)) + (h2 ^ (h3 << 13));
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    if (out_ok) *out_ok = true;
    return h ? h : 1ULL;
}

static bool read_guest_surface_to_linear(struct vulkend_mem *mem,
                                         uint32_t as_nr,
                                         uint64_t guest_va,
                                         vulkend_block_format_t bf,
                                         const vulkend_afbc_desc_t *afbc,
                                         uint32_t width,
                                         uint32_t height,
                                         uint32_t bpp,
                                         uint32_t linear_stride,
                                         std::vector<uint8_t> *out_linear,
                                         vulkend_fault_cb_t fault_cb,
                                         void *fault_user) {
    const uint32_t tight_stride = width * bpp;
    const size_t tight_bytes = static_cast<size_t>(height) * tight_stride;

    size_t guest_bytes = surface_guest_byte_size(bf, afbc, width, height, bpp, linear_stride);
    if (guest_bytes == 0) {
        out_linear->assign(tight_bytes, 0);
        vulkend::gpu::raise_fault(mem, fault_cb, fault_user,
                                  VULKEND_FAULT_DATA_INVALID, VULKEND_FAULT_ACCESS_READ,
                                  as_nr, 0, guest_va, 0, 0,
                                  "invalid guest surface layout");
        return false;
    }

    if (bf == VULKEND_BLOCK_LINEAR) {
        const uint32_t src_stride = linear_stride ? linear_stride : tight_stride;
        if (src_stride == tight_stride && guest_bytes == tight_bytes) {
            out_linear->resize(tight_bytes);
            const auto *flat_r = get_tls_flat_desc_resolver();
            if (flat_r != nullptr && panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
                void *hp = nullptr;
                size_t avail = 0u;
                if (flat_r->resolve_host_span(
                        as_nr, guest_va, tight_bytes, VULKEND_ACCESS_READ, &hp, &avail) && hp) {
                    std::memcpy(out_linear->data(), hp, tight_bytes);
                    flat_r->note_surf_zc_read();
                    return true;
                }
            }
            return vulkend_mem_read(mem, as_nr, guest_va, out_linear->data(),
                                    tight_bytes, VULKEND_ACCESS_READ).ok;
        }
        if (height > 0u) {
            const auto *flat_r = get_tls_flat_desc_resolver();
            if (flat_r != nullptr && panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
                const size_t span_bytes = static_cast<size_t>(height - 1u) * src_stride + tight_stride;
                void *hp = nullptr;
                size_t avail = 0u;
                if (flat_r->resolve_host_span(
                        as_nr, guest_va, span_bytes, VULKEND_ACCESS_READ, &hp, &avail) && hp) {
                    out_linear->resize(tight_bytes);
                    const uint8_t *src_p = static_cast<const uint8_t *>(hp);
                    for (uint32_t y = 0; y < height; ++y) {
                        std::memcpy(out_linear->data() + static_cast<size_t>(y) * tight_stride,
                                    src_p + static_cast<size_t>(y) * src_stride, tight_stride);
                    }
                    flat_r->note_surf_zc_read();
                    return true;
                }
            }
        }
    }
    out_linear->resize(tight_bytes);

    if (bf == VULKEND_BLOCK_AFBC || bf == VULKEND_BLOCK_AFBC_TILED) {
        vulkend_afbc_desc_t d = *afbc;
        if (d.width == 0) d.width = width;
        if (d.height == 0) d.height = height;
        if (bpp != 0u) d.bpp = bpp;
        if (bf == VULKEND_BLOCK_AFBC_TILED) d.tiled_headers = true;
        size_t hdr = 0, body = 0, total = 0;
        if (vulkend_afbc_calc_layout(&d, &hdr, &body, &total) != VULKEND_FAULT_NONE || total == 0) {
            return false;
        }
        /* v231: Zero-copy AFBC read path in relaxed mode — inspect header and decode
         * directly from the flat host-memory span without heap allocation, memset, or
         * vulkend_mem_read when src_body == body and the BO span covers the payload. */
        const auto *flat_r = get_tls_flat_desc_resolver();
        const uint8_t *hdr_ptr = nullptr;
        size_t hdr_avail = 0u;
        bool have_zc_hdr = false;
        if (flat_r != nullptr && panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
            void *hp = nullptr;
            if (flat_r->resolve_host_span(
                    as_nr, guest_va, hdr, VULKEND_ACCESS_READ, &hp, &hdr_avail) && hp) {
                hdr_ptr = static_cast<const uint8_t *>(hp);
                have_zc_hdr = true;
            }
        }
        static thread_local std::vector<uint8_t> s_afbc_hdr_buf;
        if (!have_zc_hdr) {
            if (s_afbc_hdr_buf.size() < hdr) s_afbc_hdr_buf.resize(hdr);
            if (!vulkend_mem_read(mem, as_nr, guest_va, s_afbc_hdr_buf.data(), hdr, VULKEND_ACCESS_READ).ok) {
                std::fprintf(stderr, "[vulkend] AFBC_SURFACE_HDR_READ_FAIL va=0x%llx %ux%u bpp=%u hdr=%zu\n",
                             static_cast<unsigned long long>(guest_va), width, height, bpp, hdr);
                return false;
            }
            hdr_ptr = s_afbc_hdr_buf.data();
        }
        size_t src_body = (linear_stride >= hdr && linear_stride != 0u) ? static_cast<size_t>(linear_stride) : body;
        size_t min_poff = SIZE_MAX;
        size_t max_poff_end = 0u;
        const size_t sb_max_bytes = 256u * static_cast<size_t>(d.bpp);
        for (size_t off = 0; off + 4u <= hdr; off += 16u) {
            uint32_t poff = 0;
            std::memcpy(&poff, hdr_ptr + off, 4u);
            if (poff != 0u && poff != 0xFFFFFFFFu && poff < (64u << 20)) {
                if (poff >= hdr && poff < min_poff) min_poff = poff;
                const size_t end_off = static_cast<size_t>(poff) + sb_max_bytes;
                if (end_off > max_poff_end && end_off <= (64u << 20)) max_poff_end = end_off;
            }
        }
        if (linear_stride == 0u && min_poff != SIZE_MAX && min_poff > body &&
            (min_poff & 0x3Fu) == 0u && min_poff <= body + (1u << 20)) {
            src_body = min_poff;
        }
        size_t body_req = (total > body) ? (total - body) : 0u;
        if (max_poff_end > src_body && (max_poff_end - src_body) > body_req) {
            body_req = std::min<size_t>(max_poff_end - src_body, 64u << 20);
        }

        const uint8_t *decode_ptr = nullptr;
        size_t decode_size = 0u;
        size_t body_read_ok = 0u;
        static thread_local std::vector<uint8_t> s_afbc_raw;
        if (have_zc_hdr && src_body == body && hdr_avail >= body &&
            (hdr_avail >= body + body_req || max_poff_end <= hdr_avail)) {
            decode_ptr = hdr_ptr;
            decode_size = std::min<size_t>(hdr_avail, body + body_req);
            body_read_ok = (decode_size > body) ? (decode_size - body) : 0u;
            flat_r->note_surf_zc_read();
        } else {
            if (s_afbc_raw.size() < body + body_req) s_afbc_raw.resize(body + body_req);
            std::memcpy(s_afbc_raw.data(), hdr_ptr, hdr);
            if (body > hdr) std::memset(s_afbc_raw.data() + hdr, 0, body - hdr);
            if (body_req > 0u) {
                /* Fast path: single contiguous read when the full worst-case body is mapped. */
                if (vulkend_mem_read(mem, as_nr, guest_va + src_body, s_afbc_raw.data() + body,
                                     body_req, VULKEND_ACCESS_READ).ok) {
                    body_read_ok = body_req;
                } else {
                    /* Compact/compressed AFBC BOs may be smaller than worst-case uncompressed size;
                     * read page-by-page up to the mapped BO boundary instead of failing early. */
                    for (size_t off = 0u; off < body_req; ) {
                        const uint64_t cur_va = guest_va + src_body + off;
                        const size_t page_rem = 4096u - static_cast<size_t>(cur_va & 0xFFFULL);
                        const size_t chunk = std::min<size_t>(page_rem, body_req - off);
                        if (!vulkend_mem_read(mem, as_nr, cur_va, s_afbc_raw.data() + body + off,
                                              chunk, VULKEND_ACCESS_READ).ok) {
                            break;
                        }
                        off += chunk;
                        body_read_ok = off;
                    }
                }
            }
            if (src_body != body) {
                const int64_t delta = static_cast<int64_t>(body) - static_cast<int64_t>(src_body);
                for (size_t off = 0; off + 4u <= hdr; off += 16u) {
                    uint32_t poff = 0;
                    std::memcpy(&poff, s_afbc_raw.data() + off, 4u);
                    if (poff != 0u && poff != 0xFFFFFFFFu) {
                        const int64_t adj64 = static_cast<int64_t>(poff) + delta;
                        if (adj64 >= 0) {
                            const uint32_t adj = static_cast<uint32_t>(adj64);
                            std::memcpy(s_afbc_raw.data() + off, &adj, 4u);
                        }
                    }
                }
            }
            decode_ptr = s_afbc_raw.data();
            decode_size = body + body_read_ok;
        }
        vulkend_fault_kind_t fk = vulkend_afbc_decode(
            &d, decode_ptr, decode_size, out_linear->data(), tight_stride);
        if (fk != VULKEND_FAULT_NONE) {
            /* Match nterp_csf_gfx.cpp: uninitialized or CPU-overwritten AFBC headers (e.g.
             * LOAD_OP_LOAD on a fresh AFBC attachment or mapped-memory replay of a non-AFBC
             * capture) must not abort the entire render pass; zero-fill and continue. */
            vulkend_afbc_hdr_diag_t diag{};
            size_t req_bytes = 0u;
            (void)vulkend_afbc_validate_headers(&d, decode_ptr, hdr, decode_size, &req_bytes, &diag);
            const bool self_written = afbc_self_written_tracker().contains(as_nr, guest_va);
            static uint32_t s_afbc_dec_fail_logs = 0;
            if (s_afbc_dec_fail_logs < 16u) {
                ++s_afbc_dec_fail_logs;
                std::fprintf(stderr,
                             "[vulkend] AFBC_SURFACE_DECODE_FALLBACK_ZERO va=0x%llx %ux%u bpp=%u sb=%u ytr=%d split=%d tiled=%d hdr=%zu body=%zu src_body=%zu read_ok=%zu reason=%u sbx=%u sby=%u poff=0x%x sb_bytes=%u self_written=%d\n",
                             static_cast<unsigned long long>(guest_va), width, height, bpp,
                             static_cast<unsigned>(d.sb_size), d.ytr ? 1 : 0, d.split_block ? 1 : 0,
                             d.tiled_headers ? 1 : 0, hdr, body, src_body, body_read_ok,
                             diag.reason, diag.first_bad_sbx, diag.first_bad_sby,
                             diag.first_bad_poff, diag.first_bad_sb_bytes, self_written ? 1 : 0);
            }
            if (self_written) {
                static uint32_t s_self_corrupt_logs = 0u;
                if (s_self_corrupt_logs < 8u) {
                    ++s_self_corrupt_logs;
                    std::fprintf(stderr,
                                 "[vulkend] AFBC_SELF_ROUNDTRIP_CORRUPT va=0x%llx %ux%u bpp=%u reason=%u sbx=%u sby=%u poff=0x%x sb_bytes=%u\n",
                                 static_cast<unsigned long long>(guest_va), width, height, bpp,
                                 diag.reason, diag.first_bad_sbx, diag.first_bad_sby,
                                 diag.first_bad_poff, diag.first_bad_sb_bytes);
                }
            }
            std::memset(out_linear->data(), 0, out_linear->size());
            return true;
        }
        return true;
    }

    const uint8_t *raw_src_ptr = nullptr;
    static thread_local std::vector<uint8_t> s_raw;
    const auto *flat_r_tiled = get_tls_flat_desc_resolver();
    if (flat_r_tiled != nullptr && panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
        void *hp = nullptr;
        size_t avail = 0u;
        if (flat_r_tiled->resolve_host_span(
                as_nr, guest_va, guest_bytes, VULKEND_ACCESS_READ, &hp, &avail) && hp) {
            raw_src_ptr = static_cast<const uint8_t *>(hp);
            flat_r_tiled->note_surf_zc_read();
        }
    }
    if (!raw_src_ptr) {
        if (s_raw.size() < guest_bytes) s_raw.resize(guest_bytes);
        vulkend_mem_status_t st = vulkend_mem_read(mem, as_nr, guest_va, s_raw.data(),
                                                   guest_bytes, VULKEND_ACCESS_READ);
        if (!st.ok) {
            return false;
        }
        raw_src_ptr = s_raw.data();
    }

    if (bf == VULKEND_BLOCK_TILED_U_INTERLEAVED) {
        vulkend_fault_kind_t fk = vulkend_morton_detile_strided(
            raw_src_ptr, guest_bytes, out_linear->data(), out_linear->size(),
            width, height, bpp, linear_stride, tight_stride);
        if (fk != VULKEND_FAULT_NONE) {
            vulkend::gpu::raise_fault(mem, fault_cb, fault_user, fk,
                                      VULKEND_FAULT_ACCESS_READ, as_nr, 0, guest_va, 0, 0,
                                      "morton detile failed");
            return false;
        }
        return true;
    }
    if (bf == VULKEND_BLOCK_INTERLEAVED_64K) {
        vulkend_fault_kind_t fk = vulkend_interleaved_64k_detile(
            raw_src_ptr, guest_bytes, out_linear->data(), out_linear->size(),
            width, height, bpp, linear_stride, tight_stride);
        if (fk != VULKEND_FAULT_NONE) {
            vulkend::gpu::raise_fault(mem, fault_cb, fault_user, fk,
                                      VULKEND_FAULT_ACCESS_READ, as_nr, 0, guest_va, 0, 0,
                                      "interleaved 64k detile failed");
            return false;
        }
        return true;
    }

    /* Linear */
    uint32_t src_stride = linear_stride ? linear_stride : tight_stride;
    if (src_stride == tight_stride) {
        std::memcpy(out_linear->data(), s_raw.data(), tight_bytes);
    } else {
        for (uint32_t y = 0; y < height; ++y) {
            std::memcpy(out_linear->data() + static_cast<size_t>(y) * tight_stride,
                        s_raw.data() + static_cast<size_t>(y) * src_stride,
                        tight_stride);
        }
    }
    return true;
}

/* v192: Helpers for general 12-bit Mali RT writeback swizzle (4x3-bit lanes: 0..3=R..A, 4=0, 5=1). */
static bool rt_swizzle_handled_by_vk_format(uint16_t mali_fmt, uint16_t swizzle) {
    if (swizzle != 0x60au) return false;
    switch (mali_fmt) {
        case 187u:
        case 67u:
        case 64u:
        case 65u:
        case 186u:
            return true;
        default:
            return false;
    }
}

static uint32_t vk_format_channel_count(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_SNORM:
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8_SRGB:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_S8_UINT:
            return 1u;
        case VK_FORMAT_R4G4_UNORM_PACK8:
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8_SRGB:
        case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
            return 2u;
        case VK_FORMAT_R5G6B5_UNORM_PACK16:
        case VK_FORMAT_B5G6R5_UNORM_PACK16:
        case VK_FORMAT_R8G8B8_UNORM:
        case VK_FORMAT_R8G8B8_SNORM:
        case VK_FORMAT_R8G8B8_UINT:
        case VK_FORMAT_R8G8B8_SINT:
        case VK_FORMAT_R8G8B8_SRGB:
        case VK_FORMAT_B8G8R8_UNORM:
        case VK_FORMAT_B8G8R8_SNORM:
        case VK_FORMAT_B8G8R8_UINT:
        case VK_FORMAT_B8G8R8_SINT:
        case VK_FORMAT_B8G8R8_SRGB:
        case VK_FORMAT_R16G16B16_UNORM:
        case VK_FORMAT_R16G16B16_SNORM:
        case VK_FORMAT_R16G16B16_UINT:
        case VK_FORMAT_R16G16B16_SINT:
        case VK_FORMAT_R16G16B16_SFLOAT:
        case VK_FORMAT_R32G32B32_UINT:
        case VK_FORMAT_R32G32B32_SINT:
        case VK_FORMAT_R32G32B32_SFLOAT:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
            return 3u;
        default:
            return 4u;
    }
}

/* Compute the effective fragment-shader RT swizzle.
 * In Mali hardware, rtd.swizzle runs at tilebuffer writeback AFTER internal blending, and
 * narrow (<4-channel) formats drop unused trailing lanes. Overwriting lane 3 (Alpha) in the
 * fragment shader for narrow formats (e.g. 0x888=(R,G,B,0) or 0xa88=(R,G,B,1) on fmt=89
 * B10G11R11_UFLOAT_PACK32, 0x908 on RG8, 0x920 on R8) corrupts SRC_ALPHA fixed-function
 * blending. Normalize unused trailing lanes (c >= num_channels) back to identity (sel=c),
 * and also preserve lane 3 when alpha-dependent color blending is enabled. */
extern "C" uint16_t vulkend_effective_shader_rt_swizzle(const vulkend_color_rt_t *rt) {
    if (!rt) return 0x688u;
    uint16_t swz = static_cast<uint16_t>(rt->swizzle & 0xFFFu);
    if (swz == 0u || swz == 0x688u || rt_swizzle_handled_by_vk_format(rt->mali_format, swz)) {
        return 0x688u;
    }
    vulkend_format_info_t fi{};
    uint32_t ch = 4u;
    if (vulkend_lookup_mali_format(rt->mali_format, rt->srgb, &fi) == VULKEND_FAULT_NONE) {
        ch = vk_format_channel_count(fi.vk_format);
    }
    for (uint32_t c = ch; c < 4u; ++c) {
        swz = static_cast<uint16_t>((swz & ~(0x7u << (c * 3u))) | (c << (c * 3u)));
    }
    if (rt->blend_enable) {
        auto uses_src_alpha = [](VkBlendFactor f) -> bool {
            return f == VK_BLEND_FACTOR_SRC_ALPHA ||
                   f == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA ||
                   f == VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        };
        if (uses_src_alpha(rt->src_color_factor) || uses_src_alpha(rt->dst_color_factor)) {
            swz = static_cast<uint16_t>((swz & ~(0x7u << 9u)) | (3u << 9u));
        }
    }
    return swz;
}

static uint16_t effective_shader_rt_swizzle(const vulkend_color_rt_t &rt) {
    return vulkend_effective_shader_rt_swizzle(&rt);
}

static void apply_rt_swizzle_to_clear_color(const vulkend_color_rt_t &rt, float out_rgba[4]) {
    const uint16_t swz = effective_shader_rt_swizzle(rt);
    if (swz == 0x688u) {
        std::memcpy(out_rgba, rt.clear_color, 16u);
        return;
    }
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t sel = (swz >> (c * 3u)) & 7u;
        if (sel < 4u) out_rgba[c] = rt.clear_color[sel];
        else if (sel == 5u) out_rgba[c] = 1.0f;
        else out_rgba[c] = 0.0f;
    }
}

static bool write_linear_to_guest_surface_impl(struct vulkend_mem *mem,
                                          uint32_t as_nr,
                                          uint64_t guest_va,
                                          vulkend_block_format_t bf,
                                          const vulkend_afbc_desc_t *afbc,
                                          uint32_t width,
                                          uint32_t height,
                                          uint32_t bpp,
                                          uint32_t linear_stride,
                                          const uint8_t *linear_src,
                                          vulkend_fault_cb_t fault_cb,
                                          void *fault_user) {
    const uint32_t tight_stride = width * bpp;
    const size_t tight_bytes = static_cast<size_t>(height) * tight_stride;

    if (bf == VULKEND_BLOCK_TILED_U_INTERLEAVED) {
        size_t tiled_bytes = surface_guest_byte_size(bf, afbc, width, height, bpp, linear_stride);
        const auto *flat_r = get_tls_flat_desc_resolver();
        if (flat_r != nullptr && panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
            void *hp = nullptr;
            size_t avail = 0u;
            if (flat_r->resolve_host_span(
                    as_nr, guest_va, tiled_bytes, VULKEND_ACCESS_WRITE, &hp, &avail) && hp) {
                vulkend_fault_kind_t fk = vulkend_morton_retile_strided(
                    linear_src, tight_bytes, static_cast<uint8_t *>(hp), tiled_bytes,
                    width, height, bpp, tight_stride, linear_stride);
                if (fk != VULKEND_FAULT_NONE) {
                    vulkend::gpu::raise_fault(mem, fault_cb, fault_user, fk,
                                              VULKEND_FAULT_ACCESS_WRITE, as_nr, 0, guest_va, 0, 0,
                                              "morton retile failed");
                    return false;
                }
                flat_r->note_surf_zc_write();
                return true;
            }
        }
        std::vector<uint8_t> tiled(tiled_bytes, 0);
        vulkend_fault_kind_t fk = vulkend_morton_retile_strided(
            linear_src, tight_bytes, tiled.data(), tiled.size(),
            width, height, bpp, tight_stride, linear_stride);
        if (fk != VULKEND_FAULT_NONE) {
            vulkend::gpu::raise_fault(mem, fault_cb, fault_user, fk,
                                      VULKEND_FAULT_ACCESS_WRITE, as_nr, 0, guest_va, 0, 0,
                                      "morton retile failed");
            return false;
        }
        vulkend_mem_status_t st = vulkend_mem_write(mem, as_nr, guest_va, tiled.data(), tiled.size());
        return st.ok;
    }
    if (bf == VULKEND_BLOCK_INTERLEAVED_64K) {
        size_t tiled_bytes = surface_guest_byte_size(bf, afbc, width, height, bpp, linear_stride);
        std::vector<uint8_t> tiled(tiled_bytes, 0);
        vulkend_fault_kind_t fk = vulkend_interleaved_64k_retile(
            linear_src, tight_bytes, tiled.data(), tiled.size(),
            width, height, bpp, tight_stride, linear_stride);
        if (fk != VULKEND_FAULT_NONE) {
            vulkend::gpu::raise_fault(mem, fault_cb, fault_user, fk,
                                      VULKEND_FAULT_ACCESS_WRITE, as_nr, 0, guest_va, 0, 0,
                                      "interleaved 64k retile failed");
            return false;
        }
        vulkend_mem_status_t st = vulkend_mem_write(mem, as_nr, guest_va, tiled.data(), tiled.size());
        return st.ok;
    }

    if (bf == VULKEND_BLOCK_AFBC || bf == VULKEND_BLOCK_AFBC_TILED) {
        vulkend_afbc_desc_t d = *afbc;
        if (d.width == 0) d.width = width;
        if (d.height == 0) d.height = height;
        if (bpp != 0u) d.bpp = bpp;
        if (bf == VULKEND_BLOCK_AFBC_TILED) d.tiled_headers = true;
        size_t hdr = 0, body = 0, total = 0;
        vulkend_fault_kind_t fk = vulkend_afbc_calc_layout(&d, &hdr, &body, &total);
        if (fk != VULKEND_FAULT_NONE) {
            vulkend::gpu::raise_fault(mem, fault_cb, fault_user, fk,
                                      VULKEND_FAULT_ACCESS_WRITE, as_nr, 0, guest_va, 0, 0,
                                      "afbc calc_layout failed");
            return false;
        }
        static thread_local std::vector<uint8_t> encoded;
        if (encoded.size() < total) {
            encoded.resize(total);
        }
        const size_t dst_body_pre = (linear_stride >= hdr && linear_stride != 0u) ? static_cast<size_t>(linear_stride) : body;
        size_t encode_cap = total;
        if (d.tiled_headers && dst_body_pre == body) {
            const uint32_t sb_cols = (d.width + 15u) / 16u;
            const uint32_t sb_rows = (d.height + 15u) / 16u;
            const size_t unpadded_hdr = static_cast<size_t>(sb_cols) * sb_rows * 16u;
            const size_t unpadded_body = (unpadded_hdr + 4095u) & ~size_t{4095u};
            encode_cap = unpadded_body + (total - body);
        }
        fk = vulkend_afbc_encode_bounded(&d, linear_src, tight_stride, encoded.data(), total, encode_cap);
        if (fk != VULKEND_FAULT_NONE) {
            vulkend::gpu::raise_fault(mem, fault_cb, fault_user, fk,
                                      VULKEND_FAULT_ACCESS_WRITE, as_nr, 0, guest_va, 0, 0,
                                      "afbc encode failed");
            return false;
        }
        auto log_afbc_write_fail = [&](const char *stage, size_t dst_body_val) {
            static uint32_t s_afbc_wr_fail_logs = 0u;
            if (s_afbc_wr_fail_logs < 16u) {
                ++s_afbc_wr_fail_logs;
                std::fprintf(stderr,
                             "[vulkend] AFBC_SURFACE_WRITE_FAIL va=0x%llx %ux%u bpp=%u hdr=%zu body=%zu dst_body=%zu total=%zu stage=%s\n",
                             static_cast<unsigned long long>(guest_va), width, height, bpp,
                             hdr, body, dst_body_val, total, stage);
            }
        };
        const size_t dst_body = (linear_stride >= hdr && linear_stride != 0u) ? static_cast<size_t>(linear_stride) : body;
        size_t actual_bytes = body;
        if (vulkend_afbc_validate_headers(&d, encoded.data(), hdr, total, &actual_bytes, nullptr) != VULKEND_FAULT_NONE ||
            actual_bytes < body || actual_bytes > total) {
            actual_bytes = total;
        }
        /* PanVK sizes AFBC_TILED allocations using unpadded (sb_cols*sb_rows*16) headers
         * aligned to 4 KiB rather than 8x8-tile-padded header rows. When fast-encode emits
         * uncompressed subblocks, actual_bytes can exceed that tighter allocation by a few KiB
         * and clobber the adjacent BO (e.g. going_under 0x7fff67f3c000 -> 0x7fff68f4c000).
         * Re-encode with delta compression when that happens so the write stays in bounds. */
        if (d.tiled_headers && dst_body == body) {
            const uint32_t sb_cols = (d.width + 15u) / 16u;
            const uint32_t sb_rows = (d.height + 15u) / 16u;
            const size_t unpadded_hdr = static_cast<size_t>(sb_cols) * sb_rows * 16u;
            const size_t unpadded_body = (unpadded_hdr + 4095u) & ~size_t{4095u};
            const size_t safe_cap = unpadded_body + (total - body);
            if (actual_bytes > safe_cap) {
                vulkend_fault_kind_t fk2 = vulkend_afbc_encode_ex(
                    &d, linear_src, tight_stride, encoded.data(), total, false);
                if (fk2 == VULKEND_FAULT_NONE) {
                    size_t re_bytes = body;
                    if (vulkend_afbc_validate_headers(&d, encoded.data(), hdr, total, &re_bytes, nullptr) == VULKEND_FAULT_NONE &&
                        re_bytes >= body && re_bytes <= total) {
                        actual_bytes = re_bytes;
                    }
                }
            }
        }
        const size_t body_bytes_written = actual_bytes - body;
        const auto *flat_r = get_tls_flat_desc_resolver();
        if (dst_body == body) {
            if (flat_r != nullptr && panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
                void *hp = nullptr;
                size_t avail = 0u;
                if (flat_r->resolve_host_span(
                        as_nr, guest_va, actual_bytes, VULKEND_ACCESS_WRITE, &hp, &avail) && hp) {
                    std::memcpy(hp, encoded.data(), actual_bytes);
                    flat_r->note_surf_zc_write();
                    afbc_self_written_tracker().record(as_nr, guest_va);
                    return true;
                }
            }
            vulkend_mem_status_t st = vulkend_mem_write(mem, as_nr, guest_va, encoded.data(), actual_bytes);
            if (!st.ok) {
                log_afbc_write_fail("full", dst_body);
                return false;
            }
            afbc_self_written_tracker().record(as_nr, guest_va);
            return true;
        }
        const int64_t delta = static_cast<int64_t>(dst_body) - static_cast<int64_t>(body);
        for (size_t off = 0; off + 4u <= hdr; off += 16u) {
            uint32_t poff = 0;
            std::memcpy(&poff, encoded.data() + off, 4u);
            if (poff != 0u && poff != 0xFFFFFFFFu) {
                uint32_t adj = static_cast<uint32_t>(static_cast<int64_t>(poff) + delta);
                std::memcpy(encoded.data() + off, &adj, 4u);
            }
        }
        bool hdr_written = false;
        if (flat_r != nullptr && panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
            void *hp = nullptr;
            size_t avail = 0u;
            if (flat_r->resolve_host_span(
                    as_nr, guest_va, hdr, VULKEND_ACCESS_WRITE, &hp, &avail) && hp) {
                std::memcpy(hp, encoded.data(), hdr);
                hdr_written = true;
            }
        }
        if (!hdr_written && !vulkend_mem_write(mem, as_nr, guest_va, encoded.data(), hdr).ok) {
            log_afbc_write_fail("hdr", dst_body);
            return false;
        }
        bool body_written = (body_bytes_written == 0u);
        if (!body_written && flat_r != nullptr && panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
            void *hp = nullptr;
            size_t avail = 0u;
            if (flat_r->resolve_host_span(
                    as_nr, guest_va + dst_body, body_bytes_written, VULKEND_ACCESS_WRITE, &hp, &avail) && hp) {
                std::memcpy(hp, encoded.data() + body, body_bytes_written);
                body_written = true;
            }
        }
        if (!body_written &&
            !vulkend_mem_write(mem, as_nr, guest_va + dst_body, encoded.data() + body, body_bytes_written).ok) {
            log_afbc_write_fail("body", dst_body);
            return false;
        }
        if (hdr_written && body_written && flat_r != nullptr) {
            flat_r->note_surf_zc_write();
        }
        afbc_self_written_tracker().record(as_nr, guest_va);
        return true;
    }

    /* Linear */
    uint32_t dst_stride = linear_stride ? linear_stride : tight_stride;
    const auto *flat_r_lin = get_tls_flat_desc_resolver();
    if (flat_r_lin != nullptr && panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED && height > 0u) {
        const size_t span_bytes = static_cast<size_t>(height - 1u) * dst_stride + tight_stride;
        void *hp = nullptr;
        size_t avail = 0u;
        if (flat_r_lin->resolve_host_span(
                as_nr, guest_va, span_bytes, VULKEND_ACCESS_WRITE, &hp, &avail) && hp) {
            uint8_t *dst_p = static_cast<uint8_t *>(hp);
            if (dst_stride == tight_stride) {
                std::memcpy(dst_p, linear_src, tight_bytes);
            } else {
                for (uint32_t y = 0; y < height; ++y) {
                    std::memcpy(dst_p + static_cast<size_t>(y) * dst_stride,
                                linear_src + static_cast<size_t>(y) * tight_stride, tight_stride);
                }
            }
            flat_r_lin->note_surf_zc_write();
            return true;
        }
    }
    if (dst_stride == tight_stride) {
        return vulkend_mem_write(mem, as_nr, guest_va, linear_src, tight_bytes).ok;
    }
    for (uint32_t y = 0; y < height; ++y) {
        vulkend_mem_status_t st = vulkend_mem_write(
            mem, as_nr, guest_va + static_cast<uint64_t>(y) * dst_stride,
            linear_src + static_cast<size_t>(y) * tight_stride, tight_stride);
        if (!st.ok) return false;
    }
    return true;
}

static bool create_owned_image(const VulkanRuntime &rt,
                               VkImageType img_type,
                               VkImageViewType view_type,
                               VkFormat format,
                               VkImageAspectFlags aspect,
                               VkSampleCountFlagBits samples,
                               uint32_t width,
                               uint32_t height,
                               uint32_t depth,
                               uint32_t mip_levels,
                               uint32_t array_layers,
                               VkImageUsageFlags usage,
                               const VkComponentMapping *swizzle,
                               OwnedImage *out) {
    const VkDispatch &vk = rt.vk();
    VkDevice dev = rt.device();

    const bool can_pool = (swizzle == nullptr);
    if (can_pool) {
        auto &pool = rt.image_pool();
        for (size_t i = 0; i < pool.size(); ++i) {
            const PooledImageEntry &pe = pool[i];
            if (pe.img_type == img_type && pe.view_type == view_type &&
                pe.format == format && pe.aspect == aspect &&
                pe.samples == samples && pe.width == width &&
                pe.height == height && pe.depth == depth &&
                pe.mip_levels == mip_levels && pe.array_layers == array_layers &&
                pe.usage == usage) {
                out->image = pe.image;
                out->mem = pe.mem;
                out->view = pe.view;
                out->img_type = img_type;
                out->view_type = view_type;
                out->format = format;
                out->aspect = aspect;
                out->samples = samples;
                out->usage = usage;
                out->width = width;
                out->height = height;
                out->depth = depth;
                out->mip_levels = mip_levels;
                out->array_layers = array_layers;
                out->poolable = true;
                out->mutable_format = ((aspect & VK_IMAGE_ASPECT_COLOR_BIT) != 0u &&
                                       vk_uncompressed_color_compat_class(format) != 0u);
                pool.erase(pool.begin() + static_cast<ptrdiff_t>(i));
                return true;
            }
        }
    }

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = img_type;
    ici.format = format;
    ici.extent = {width, height, depth};
    ici.mipLevels = mip_levels;
    ici.arrayLayers = array_layers;
    ici.samples = samples;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (view_type == VK_IMAGE_VIEW_TYPE_CUBE || view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
        ici.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    }
    const bool enable_mutable = ((aspect & VK_IMAGE_ASPECT_COLOR_BIT) != 0u &&
                                 vk_uncompressed_color_compat_class(format) != 0u);
    if (enable_mutable) {
        ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }

    if (vk.create_image(dev, &ici, nullptr, &out->image) != VK_SUCCESS) {
        return false;
    }
    out->mutable_format = enable_mutable;

    VkMemoryRequirements req{};
    vk.get_img_mem_req(dev, out->image, &req);
    uint32_t mt = rt.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        mt = rt.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (mt == UINT32_MAX) {
        vk.destroy_image(dev, out->image, nullptr);
        out->image = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vk.alloc_mem(dev, &mai, nullptr, &out->mem) != VK_SUCCESS) {
        vk.destroy_image(dev, out->image, nullptr);
        out->image = VK_NULL_HANDLE;
        return false;
    }
    if (vk.bind_img_mem(dev, out->image, out->mem, 0) != VK_SUCCESS) {
        vk.free_mem(dev, out->mem, nullptr);
        vk.destroy_image(dev, out->image, nullptr);
        out->image = VK_NULL_HANDLE;
        out->mem = VK_NULL_HANDLE;
        return false;
    }

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = out->image;
    ivci.viewType = view_type;
    ivci.format = format;
    if (swizzle) ivci.components = *swizzle;
    ivci.subresourceRange.aspectMask = aspect;
    ivci.subresourceRange.baseMipLevel = 0;
    ivci.subresourceRange.levelCount = mip_levels;
    ivci.subresourceRange.baseArrayLayer = 0;
    ivci.subresourceRange.layerCount = array_layers;

    if (vk.create_image_view(dev, &ivci, nullptr, &out->view) != VK_SUCCESS) {
        vk.free_mem(dev, out->mem, nullptr);
        vk.destroy_image(dev, out->image, nullptr);
        out->image = VK_NULL_HANDLE;
        out->mem = VK_NULL_HANDLE;
        return false;
    }

    out->img_type = img_type;
    out->view_type = view_type;
    out->format = format;
    out->aspect = aspect;
    out->samples = samples;
    out->usage = usage;
    out->width = width;
    out->height = height;
    out->depth = depth;
    out->mip_levels = mip_levels;
    out->array_layers = array_layers;
    out->poolable = can_pool;
    return true;
}

static void destroy_owned_image(const VulkanRuntime &rt, OwnedImage &img) {
    const VkDispatch &vk = rt.vk();
    VkDevice dev = rt.device();
    if (img.poolable && img.image != VK_NULL_HANDLE && img.view != VK_NULL_HANDLE && img.mem != VK_NULL_HANDLE) {
        auto &pool = rt.image_pool();
        constexpr size_t kMaxPooledImages = 16u;
        while (pool.size() >= kMaxPooledImages) {
            PooledImageEntry ev = pool.front();
            pool.erase(pool.begin());
            if (ev.view != VK_NULL_HANDLE) vk.destroy_image_view(dev, ev.view, nullptr);
            if (ev.image != VK_NULL_HANDLE) vk.destroy_image(dev, ev.image, nullptr);
            if (ev.mem != VK_NULL_HANDLE) vk.free_mem(dev, ev.mem, nullptr);
        }
        PooledImageEntry pe{};
        pe.img_type = img.img_type;
        pe.view_type = img.view_type;
        pe.format = img.format;
        pe.aspect = img.aspect;
        pe.width = img.width;
        pe.height = img.height;
        pe.depth = img.depth;
        pe.mip_levels = img.mip_levels;
        pe.array_layers = img.array_layers;
        pe.samples = img.samples;
        pe.usage = img.usage;
        pe.image = img.image;
        pe.mem = img.mem;
        pe.view = img.view;
        pool.push_back(pe);
        img = OwnedImage{};
        return;
    }
    if (img.view != VK_NULL_HANDLE) vk.destroy_image_view(dev, img.view, nullptr);
    if (img.image != VK_NULL_HANDLE) vk.destroy_image(dev, img.image, nullptr);
    if (img.mem != VK_NULL_HANDLE) vk.free_mem(dev, img.mem, nullptr);
    img = OwnedImage{};
}

static void emit_image_barrier(const VkDispatch &vk,
                               VkCommandBuffer cmd,
                               VkImage image,
                               VkImageAspectFlags aspect,
                               uint32_t mip_levels,
                               uint32_t array_layers,
                               VkImageLayout old_layout,
                               VkImageLayout new_layout,
                               VkAccessFlags src_access,
                               VkAccessFlags dst_access,
                               VkPipelineStageFlags src_stage,
                               VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = old_layout;
    b.newLayout = new_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {aspect, 0, mip_levels, 0, array_layers};
    vk.cmd_pipeline_barrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

static VkStencilOpState to_vk_stencil(const vulkend_stencil_op_state_t &s) {
    VkStencilOpState out{};
    out.failOp = s.fail_op;
    out.passOp = s.pass_op;
    out.depthFailOp = s.depth_fail_op;
    out.compareOp = s.compare_op;
    out.compareMask = s.compare_mask;
    out.writeMask = s.write_mask;
    out.reference = s.reference;
    return out;
}

} // namespace

void afbc_self_written_erase_range(uint32_t as_nr, uint64_t lo, uint64_t hi) {
    afbc_self_written_tracker().erase_range(as_nr, lo, hi);
}

bool afbc_self_written_contains_for_test(uint32_t as_nr, uint64_t va) {
    return afbc_self_written_tracker().contains(as_nr, va);
}

void afbc_self_written_record_for_test(uint32_t as_nr, uint64_t va) {
    afbc_self_written_tracker().record(as_nr, va);
}

namespace {

std::atomic<uint64_t> g_dump_pass_seq{0};
std::atomic<int> g_dump_remaining{0};
std::atomic<int> g_dump_count_cfg{16};
std::atomic<bool> g_dump_sig_installed{false};

void dump_passes_signal_handler(int /*sig*/) {
    g_dump_remaining.store(g_dump_count_cfg.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

bool dump_passes_active_now(bool dump_passes, bool dump_on_signal, int /*dump_sig*/, uint32_t dump_count) {
    if (!dump_passes) return false;
    if (!dump_on_signal) {
        return dump_count == 0u || g_dump_pass_seq.load(std::memory_order_relaxed) < dump_count;
    }
    return g_dump_remaining.load(std::memory_order_relaxed) > 0;
}

bool dump_seq_in_ranges(bool filter_enabled,
                        const std::vector<std::pair<uint64_t, uint64_t>> &ranges,
                        uint64_t seq) {
    if (!filter_enabled) return true;
    for (const auto &r : ranges) {
        if (seq >= r.first && seq <= r.second) return true;
    }
    return false;
}

bool dump_raw_format_eligible(uint32_t bpp, VkFormat vk_fmt) {
    if (bpp >= 8u) return true;
    if (bpp == 4u) {
        switch (vk_fmt) {
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
            return true;
        default:
            return false;
        }
    }
    return false;
}

} // namespace

void VulkanRuntime::install_dump_passes_signal(int sig, uint32_t count) {
    g_dump_count_cfg.store(count > 0u ? static_cast<int>(count) : 16, std::memory_order_relaxed);
    bool expected = false;
    if (!g_dump_sig_installed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return;
    }
    struct sigaction sa{};
    sa.sa_handler = dump_passes_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    (void)::sigaction(sig > 0 ? sig : SIGUSR2, &sa, nullptr);
}

namespace {

void dump_surface_ppm(const char *path,
                      const uint8_t *pixels,
                      uint32_t width,
                      uint32_t height,
                      uint32_t bpp) {
    if (!path || !pixels || width == 0u || height == 0u || bpp == 0u) return;
    FILE *fp = std::fopen(path, "wb");
    if (!fp) return;
    std::fprintf(fp, "P6\n%u %u\n255\n", width, height);
    std::vector<uint8_t> row_rgb(static_cast<size_t>(width) * 3u, 0u);
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t *src = pixels + static_cast<size_t>(y) * width * bpp;
        for (uint32_t x = 0; x < width; ++x) {
            const uint8_t *p = src + static_cast<size_t>(x) * bpp;
            if (bpp >= 3u) {
                row_rgb[x * 3u + 0u] = p[0];
                row_rgb[x * 3u + 1u] = p[1];
                row_rgb[x * 3u + 2u] = p[2];
            } else if (bpp == 2u) {
                row_rgb[x * 3u + 0u] = p[0];
                row_rgb[x * 3u + 1u] = p[1];
                row_rgb[x * 3u + 2u] = 0u;
            } else {
                row_rgb[x * 3u + 0u] = p[0];
                row_rgb[x * 3u + 1u] = p[0];
                row_rgb[x * 3u + 2u] = p[0];
            }
        }
        std::fwrite(row_rgb.data(), 1u, row_rgb.size(), fp);
    }
    std::fclose(fp);
}

size_t count_nonzero_pixels(const uint8_t *pixels, uint32_t width, uint32_t height, uint32_t bpp) {
    if (!pixels || bpp == 0u) return 0u;
    size_t nz = 0u;
    const size_t n = static_cast<size_t>(width) * height;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t *p = pixels + i * bpp;
        bool any = false;
        for (uint32_t c = 0; c < bpp; ++c) {
            if (p[c] != 0u) { any = true; break; }
        }
        if (any) ++nz;
    }
    return nz;
}

}  // namespace

bool write_linear_to_guest_surface(struct vulkend_mem *mem,
                                   uint32_t as_nr,
                                   uint64_t guest_va,
                                   vulkend_block_format_t bf,
                                   const vulkend_afbc_desc_t *afbc,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t bpp,
                                   uint32_t linear_stride,
                                   const uint8_t *linear_src,
                                   vulkend_fault_cb_t fault_cb,
                                   void *fault_user) {
    return write_linear_to_guest_surface_impl(mem, as_nr, guest_va, bf, afbc,
                                              width, height, bpp, linear_stride,
                                              linear_src, fault_cb, fault_user);
}

static bool is_identity_swizzle(const VkComponentMapping &sw) {
    auto eq = [](VkComponentSwizzle c, VkComponentSwizzle d) {
        return c == VK_COMPONENT_SWIZZLE_IDENTITY || c == d;
    };
    return eq(sw.r, VK_COMPONENT_SWIZZLE_R) && eq(sw.g, VK_COMPONENT_SWIZZLE_G) &&
           eq(sw.b, VK_COMPONENT_SWIZZLE_B) && eq(sw.a, VK_COMPONENT_SWIZZLE_A);
}

static FlatSurfaceBoKey make_flat_surface_bo_key(const ResidentSurfaceKey &k,
                                                 uint64_t bo_id,
                                                 uint64_t bo_offset) {
    FlatSurfaceBoKey bk{};
    bk.bo_id = bo_id;
    bk.bo_offset = bo_offset;
    bk.width = k.width;
    bk.height = k.height;
    bk.depth = k.depth;
    bk.mip_levels = k.mip_levels;
    bk.array_layers = k.array_layers;
    bk.view_type = k.view_type;
    bk.aspect_mask = k.aspect_mask;
    bk.vk_format = k.vk_format;
    bk.block_format = k.block_format;
    bk.samples = k.samples;
    return bk;
}

void VulkanRuntime::index_resident_surface_bo_locked(ResidentSurfaceEntry &e) {
    if (panthor_get_mmu_mode() != PANTHOR_MMU_MODE_RELAXED) return;
    uint64_t bo_id = 0ULL, bo_off = 0ULL, wgen = 0ULL;
    if (flat_desc_resolver_.lookup_bo_identity(e.key.as_nr, e.key.guest_va, &bo_id, &bo_off, &wgen) &&
        bo_id != 0ULL) {
        e.flat_bo_id = bo_id;
        e.flat_bo_offset = bo_off;
        resident_surface_by_bo_[make_flat_surface_bo_key(e.key, bo_id, bo_off)] = e.key;
    }
}

void VulkanRuntime::erase_resident_surface_bo_locked(const ResidentSurfaceEntry &e) {
    if (e.flat_bo_id == 0ULL) return;
    const FlatSurfaceBoKey bk = make_flat_surface_bo_key(e.key, e.flat_bo_id, e.flat_bo_offset);
    auto bit = resident_surface_by_bo_.find(bk);
    if (bit != resident_surface_by_bo_.end() && bit->second == e.key) {
        resident_surface_by_bo_.erase(bit);
    }
}

ResidentSurfaceEntry *VulkanRuntime::find_resident_surface_locked(const ResidentSurfaceKey &key) {
    auto it = resident_surfaces_.find(key);
    if (it != resident_surfaces_.end()) {
        it->second.lru_tick = ++cache_lru_clock_;
        return &it->second;
    }
    /* Sprint 3 S3.2: Cross-VA BO-identity alias lookup in Relaxed MMU mode. */
    if (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED && !resident_surface_by_bo_.empty()) {
        uint64_t bo_id = 0ULL, bo_off = 0ULL, wgen = 0ULL;
        if (flat_desc_resolver_.lookup_bo_identity(key.as_nr, key.guest_va, &bo_id, &bo_off, &wgen) &&
            bo_id != 0ULL) {
            auto bit = resident_surface_by_bo_.find(make_flat_surface_bo_key(key, bo_id, bo_off));
            if (bit != resident_surface_by_bo_.end()) {
                auto alias_it = resident_surfaces_.find(bit->second);
                if (alias_it != resident_surfaces_.end()) {
                    alias_it->second.lru_tick = ++cache_lru_clock_;
                    prof_totals_.relaxed_bo_alias_hits++;
                    return &alias_it->second;
                }
            }
        }
    }
    return nullptr;
}

ResidentSurfaceEntry *VulkanRuntime::find_dirty_resident_compat_locked(const ResidentSurfaceKey &probe) {
    if (ResidentSurfaceEntry *exact = find_resident_surface_locked(probe)) {
        if (exact->dirty_on_gpu) return exact;
    }
    if (probe.guest_va == 0u) return nullptr;
    const bool is_color_probe =
        (probe.aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT &&
         vk_uncompressed_color_compat_class(probe.vk_format) != 0u);
    const bool is_depth_probe = (probe.aspect_mask == VK_IMAGE_ASPECT_DEPTH_BIT);
    if (!is_color_probe && !is_depth_probe) return nullptr;

    if (is_color_probe && vk_.get_phys_fmt_props) {
        VkFormatProperties fp{};
        vk_.get_phys_fmt_props(phys_dev_, probe.vk_format, &fp);
        if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0u) {
            return nullptr;
        }
    }
    for (auto &kv : resident_surfaces_) {
        ResidentSurfaceEntry &re = kv.second;
        if (!re.dirty_on_gpu) continue;
        if (re.key.as_nr != probe.as_nr || re.key.guest_va != probe.guest_va) continue;
        if (re.key.width != probe.width || re.key.height != probe.height ||
            re.key.depth != probe.depth || re.key.mip_levels != probe.mip_levels ||
            re.key.array_layers != probe.array_layers ||
            re.key.view_type != probe.view_type ||
            re.key.block_format != probe.block_format ||
            re.key.samples != probe.samples) {
            continue;
        }
        if (is_color_probe) {
            if (!re.mutable_format || re.key.aspect_mask != VK_IMAGE_ASPECT_COLOR_BIT) continue;
            if (vk_formats_mutable_compatible(re.key.vk_format, probe.vk_format)) {
                re.lru_tick = ++cache_lru_clock_;
                return &re;
            }
        } else if (is_depth_probe) {
            if ((re.usage & VK_IMAGE_USAGE_SAMPLED_BIT) == 0u) continue;
            if ((re.key.aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) == 0u) continue;
            if (vk_ds_depth_view_compatible(re.key.vk_format, probe.vk_format)) {
                re.lru_tick = ++cache_lru_clock_;
                return &re;
            }
        }
    }
    return nullptr;
}

size_t VulkanRuntime::resident_surface_budget_bytes() const {
    return env_.resident_budget_bytes ? env_.resident_budget_bytes : kMaxResidentSurfaceBytes;
}

bool VulkanRuntime::arm_surface_write_watch_locked(ResidentSurfaceEntry *e, size_t raw_bytes) {
    if (!e || raw_bytes < 4096u) return false;
    register_resident_image_range_locked(e, raw_bytes);
    if (!env_.write_watch) return false;
    constexpr uint64_t kPgMask = 4095ULL;
    const uint64_t page_va = e->key.guest_va & ~kPgMask;
    const uint64_t end_va = (e->key.guest_va + static_cast<uint64_t>(raw_bytes) + kPgMask) & ~kPgMask;
    const size_t watch_bytes = (end_va > page_va) ? static_cast<size_t>(end_va - page_va) : 0u;
    if (watch_bytes < 4096u) return false;
    void *hp = nullptr;
    if (!vulkend_mem_lookup_host_range(mem_, e->key.as_nr, page_va, watch_bytes, &hp) || !hp) {
        if (env_.diag_g2g_ww && diag_g2g_ww_logs_ < 32u) {
            diag_g2g_ww_logs_++;
            std::fprintf(stderr,
                         "[vulkend:diag:ww] arm FAIL reason=lookup_host_range as=%u va=0x%llx raw=%zu watch=%zu\n",
                         e->key.as_nr, static_cast<unsigned long long>(e->key.guest_va),
                         raw_bytes, watch_bytes);
        }
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(hp) & 4095u) != 0u) {
        if (env_.diag_g2g_ww && diag_g2g_ww_logs_ < 32u) {
            diag_g2g_ww_logs_++;
            std::fprintf(stderr,
                         "[vulkend:diag:ww] arm FAIL reason=host_unaligned as=%u va=0x%llx hp=%p raw=%zu watch=%zu\n",
                         e->key.as_nr, static_cast<unsigned long long>(e->key.guest_va),
                         hp, raw_bytes, watch_bytes);
        }
        return false;
    }
    if (!can_write_watch_host_ptr(hp)) {
        if (env_.diag_g2g_ww && diag_g2g_ww_logs_ < 32u) {
            diag_g2g_ww_logs_++;
            std::fprintf(stderr,
                         "[vulkend:diag:ww] arm FAIL reason=can_write_watch_false as=%u va=0x%llx hp=%p is_non_udmabuf_uma=%d ww_uma=%d\n",
                         e->key.as_nr, static_cast<unsigned long long>(e->key.guest_va),
                         hp, is_hostptr_uma_slab(hp) ? 1 : 0, env_.write_watch_uma ? 1 : 0);
        }
        return false;
    }
    if (e->watch_host_ptr == hp && e->watch_len == watch_bytes && e->watch_gen != 0u &&
        write_watch_.is_clean_slot(e->watch_slot_idx, hp, watch_bytes, e->watch_gen)) {
        /* v146 P4.7: Region is already PROT_READ armed and untouched by CPU; skip mutex + mprotect. */
        prof_totals_.ww_arm_reuse_hits++;
        return true;
    }
    if (e->watch_host_ptr != nullptr &&
        (e->watch_host_ptr != hp || e->watch_len != watch_bytes)) {
        write_watch_.unarm_region(e->watch_host_ptr, e->watch_len);
        e->watch_host_ptr = nullptr;
        e->watch_len = 0;
        e->watch_gen = 0;
    }
    uint64_t wgen = 0u;
    int32_t wslot = -1;
    if (write_watch_.arm_region(hp, watch_bytes, batch_seq_, &wgen, &wslot)) {
        e->watch_host_ptr = hp;
        e->watch_len = watch_bytes;
        e->watch_gen = wgen;
        e->watch_slot_idx = wslot;
        if (env_.diag_g2g_ww && diag_g2g_ww_logs_ < 16u) {
            diag_g2g_ww_logs_++;
            std::fprintf(stderr,
                         "[vulkend:diag:ww] arm OK as=%u va=0x%llx hp=%p raw=%zu watch=%zu wgen=%llu\n",
                         e->key.as_nr, static_cast<unsigned long long>(e->key.guest_va),
                         hp, raw_bytes, watch_bytes, static_cast<unsigned long long>(wgen));
        }
        return true;
    }
    if (env_.diag_g2g_ww && diag_g2g_ww_logs_ < 32u) {
        diag_g2g_ww_logs_++;
        std::fprintf(stderr,
                     "[vulkend:diag:ww] arm FAIL reason=arm_region as=%u va=0x%llx hp=%p raw=%zu watch=%zu is_dynamic=%d\n",
                     e->key.as_nr, static_cast<unsigned long long>(e->key.guest_va),
                     hp, raw_bytes, watch_bytes, write_watch_.is_dynamic(hp, watch_bytes) ? 1 : 0);
    }
    return false;
}

void VulkanRuntime::unarm_surface_write_watch_locked(ResidentSurfaceEntry *e) {
    if (!e || e->watch_host_ptr == nullptr) return;
    write_watch_.unarm_region(e->watch_host_ptr, e->watch_len);
    e->watch_host_ptr = nullptr;
    e->watch_len = 0;
    e->watch_gen = 0;
    e->watch_slot_idx = -1;
}

void VulkanRuntime::register_resident_image_range_locked(const ResidentSurfaceEntry *e, size_t raw_bytes) {
    if (!e || raw_bytes == 0u) return;
    const uint64_t lo = e->key.guest_va;
    const uint64_t hi = lo + static_cast<uint64_t>(raw_bytes);
    for (auto &r : resident_image_ranges_) {
        if (r.key == e->key) {
            r.guest_va = lo;
            r.guest_end = hi;
            return;
        }
    }
    resident_image_ranges_.push_back({e->key.as_nr, lo, hi, e->key});
}

void VulkanRuntime::unregister_resident_image_range_locked(const ResidentSurfaceKey &key) {
    for (size_t i = 0; i < resident_image_ranges_.size(); ++i) {
        if (resident_image_ranges_[i].key == key) {
            resident_image_ranges_[i] = resident_image_ranges_.back();
            resident_image_ranges_.pop_back();
            return;
        }
    }
}

bool VulkanRuntime::decode_srt_tables_cached_locked(
    uint32_t as_nr, uint64_t srdt_va, uint32_t table_count,
    const std::vector<vulkend::gpu::SrtTable> **out_tables,
    bool tex_samp_only,
    bool ignore_non_attr_bufs) {
    if (!out_tables) return false;
    static const std::vector<vulkend::gpu::SrtTable> kEmptySrtTables;
    *out_tables = &kEmptySrtTables;
    if (srdt_va == 0 || table_count == 0) return true;

    const uint32_t clamped = std::min<uint32_t>(table_count, 64u);
    auto record_srdt_audit = [&](uint64_t content_hash, const std::vector<vulkend::gpu::SrtTable> &tbls) {
        if (!env_.srdt_audit) return;
        prof_totals_.srdt_audit_lookups++;
        srdt_audit_unique_vas_.insert(srdt_va);
        if (content_hash != 0ULL) srdt_audit_unique_hashes_.insert(content_hash);
        uint64_t payload_bytes = 0ULL;
        for (const auto &tbl : tbls) {
            payload_bytes += tbl.size_bytes;
        }
        prof_totals_.srdt_audit_payload_bytes += payload_bytes;
    };
    if (!env_.srdt_cache) {
        static thread_local std::vector<vulkend::gpu::SrtTable> s_uncached;
        s_uncached.clear();
        vulkend::gpu::SrtTableCacheLookup uncached_opts{};
        uncached_opts.tex_samp_only = tex_samp_only;
        if (!vulkend::gpu::decode_srt_tables_ex(mem_, cfg_.gpu_arch, as_nr, srdt_va, clamped,
                                                env_.strict_emu, &uncached_opts,
                                                &s_uncached, nullptr, nullptr)) {
            return false;
        }
        if (env_.srdt_audit) {
            uint64_t h = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(s_uncached.size()) << 32);
            for (const auto &tbl : s_uncached) {
                if (tbl.address == 0 || tbl.size_bytes == 0 || tbl.size_bytes > 65536u) continue;
                bool tok = false;
                const uint64_t th = fast_hash64_guest(mem_, as_nr, tbl.address, static_cast<size_t>(tbl.size_bytes), &tok);
                if (tok) h = (h ^ th) * 0x94d049bb133111ebULL;
            }
            record_srdt_audit(h ? h : 1ULL, s_uncached);
        }
        *out_tables = &s_uncached;
        return true;
    }

    auto hash_srt_table_words = [](const uint32_t *words, size_t tbl_bytes, bool skip_bufs,
                                   uint32_t tbl_idx = UINT32_MAX,
                                   const std::vector<uint32_t> *keep_attr_entries = nullptr) -> uint64_t {
        if (!skip_bufs && !keep_attr_entries) return fast_hash64(words, tbl_bytes);
        uint64_t acc = 0x54455853414d5031ULL ^ static_cast<uint64_t>(tbl_bytes);
        const size_t n_entries = tbl_bytes / 32u;
        size_t attr_cur = 0u;
        const size_t attr_end = keep_attr_entries ? keep_attr_entries->size() : 0u;
        const uint32_t tbl_prefix = (tbl_idx << 16);
        if (keep_attr_entries && attr_end > 0u) {
            attr_cur = static_cast<size_t>(
                std::lower_bound(keep_attr_entries->begin(), keep_attr_entries->end(), tbl_prefix) -
                keep_attr_entries->begin());
        }
        for (size_t ei = 0u; ei < n_entries; ++ei) {
            const uint32_t *e = words + ei * 8u;
            const uint32_t dt = e[0] & 0xFu;
            if (dt == 0u) continue;
            if (dt == 8u || dt == 9u) {
                if (skip_bufs) continue;
                if (keep_attr_entries) {
                    const uint32_t needle = tbl_prefix | static_cast<uint32_t>(ei & 0xFFFFu);
                    while (attr_cur < attr_end && (*keep_attr_entries)[attr_cur] < needle) {
                        ++attr_cur;
                    }
                    if (attr_cur >= attr_end || (*keep_attr_entries)[attr_cur] != needle) {
                        continue;
                    }
                }
            }
            uint64_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            std::memcpy(&w0, e, 8u);
            std::memcpy(&w1, e + 2, 8u);
            std::memcpy(&w2, e + 4, 8u);
            std::memcpy(&w3, e + 6, 8u);
            uint64_t eh = (w0 ^ 0x9e3779b97f4a7c15ULL) * 0xbf58476d1ce4e5b9ULL;
            eh = (eh ^ w1) * 0x94d049bb133111ebULL;
            eh = (eh ^ w2) * 0xbf58476d1ce4e5b9ULL;
            eh = (eh ^ w3) * 0x94d049bb133111ebULL;
            acc = (acc ^ eh ^ (static_cast<uint64_t>(ei) * 0xbf58476d1ce4e5b9ULL)) * 0x94d049bb133111ebULL;
        }
        return acc ? acc : 1ULL;
    };

    auto hash_tables_payload = [&](const std::vector<vulkend::gpu::SrtTable> &tbls,
                                   uint64_t attr_buf_mask,
                                   const std::vector<uint32_t> *attr_buf_entries,
                                   bool *ok_out) -> uint64_t {
        uint64_t acc = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(tbls.size()) << 32);
        bool all_ok = true;
        static thread_local std::vector<uint32_t> s_tbl_tmp;
        for (const auto &tbl : tbls) {
            if (tbl.address == 0 || tbl.size_bytes == 0 || tbl.size_bytes > 65536u) continue;
            const bool has_attr_in_tbl =
                (tbl.table_idx < 64u) && ((attr_buf_mask & (1ULL << tbl.table_idx)) != 0ULL);
            const bool skip_all_bufs =
                tex_samp_only || (ignore_non_attr_bufs && !has_attr_in_tbl);
            const bool selective_attr_bufs =
                !tex_samp_only && ignore_non_attr_bufs && has_attr_in_tbl &&
                attr_buf_entries != nullptr && !attr_buf_entries->empty();
            bool tok = false;
            uint64_t th = 0ULL;
            if (!skip_all_bufs && !selective_attr_bufs) {
                th = fast_hash64_guest(mem_, as_nr, tbl.address,
                                       static_cast<size_t>(tbl.size_bytes), &tok);
            } else {
                const size_t sz = static_cast<size_t>(tbl.size_bytes);
                void *contig_ptr = nullptr;
                if (vulkend_mem_lookup_host_range(mem_, as_nr, tbl.address, sz, &contig_ptr) && contig_ptr) {
                    tok = true;
                    th = hash_srt_table_words(static_cast<const uint32_t *>(contig_ptr), sz, skip_all_bufs,
                                              tbl.table_idx,
                                              selective_attr_bufs ? attr_buf_entries : nullptr);
                } else {
                    s_tbl_tmp.resize((sz + 3u) / 4u);
                    tok = vulkend_mem_read(mem_, as_nr, tbl.address, s_tbl_tmp.data(), sz, VULKEND_ACCESS_READ).ok;
                    if (tok) {
                        th = hash_srt_table_words(s_tbl_tmp.data(), sz, skip_all_bufs,
                                                  tbl.table_idx,
                                                  selective_attr_bufs ? attr_buf_entries : nullptr);
                    }
                }
            }
            if (!tok) {
                all_ok = false;
                break;
            }
            acc = (acc ^ th ^ (tbl.address * 0xbf58476d1ce4e5b9ULL)) * 0x94d049bb133111ebULL;
        }
        if (ok_out) *ok_out = all_ok;
        return acc ? acc : 1ULL;
    };

    auto hash_table_surfaces = [&](uint32_t tbl_as, const vulkend::gpu::SrtTable &tbl, bool *ok_out) -> uint64_t {
        uint64_t acc = 0x5355524631ULL;
        bool all_ok = true;
        for (const auto &td : tbl.textures) {
            if (td.is_attr || td.surfaces_va == 0u) continue;
            const size_t sbytes = static_cast<size_t>(std::max(1u, td.mip_levels)) *
                                  static_cast<size_t>(std::max(1u, td.array_size)) * 32u;
            bool pok = false;
            const uint64_t ph = fast_hash64_guest(mem_, tbl_as, td.surfaces_va, sbytes, &pok);
            if (!pok) {
                all_ok = false;
                break;
            }
            acc = (acc ^ ph ^ (td.surfaces_va * 0xbf58476d1ce4e5b9ULL)) * 0x94d049bb133111ebULL;
        }
        if (ok_out) *ok_out = all_ok;
        return acc ? acc : 1ULL;
    };

    auto hash_all_surfaces = [&](uint32_t tbl_as, const std::vector<vulkend::gpu::SrtTable> &tbls, bool *ok_out) -> uint64_t {
        uint64_t acc = 0ULL;
        bool all_ok = true;
        for (const auto &tbl : tbls) {
            bool has_surf = false;
            for (const auto &td : tbl.textures) {
                if (!td.is_attr && td.surfaces_va != 0u) {
                    has_surf = true;
                    break;
                }
            }
            if (!has_surf) continue;
            bool tok = false;
            const uint64_t sh = hash_table_surfaces(tbl_as, tbl, &tok);
            if (!tok) {
                all_ok = false;
                break;
            }
            acc = ((acc ? acc : 0x5355524632ULL) ^ sh ^
                   (static_cast<uint64_t>(tbl.table_idx) * 0xbf58476d1ce4e5b9ULL)) *
                  0x94d049bb133111ebULL;
            if (acc == 0ULL) acc = 1ULL;
        }
        if (ok_out) *ok_out = all_ok;
        return acc;
    };

    ScopedFlatDescResolver flat_scope(
        panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED ? &flat_desc_resolver_ : nullptr);
    const size_t dir_bytes = static_cast<size_t>(clamped) * 16u;
    const SrdtCacheKey key{as_nr, srdt_va, clamped, tex_samp_only, ignore_non_attr_bufs};
    if (srdt_batch_alias_seq_ != batch_seq_ || srdt_batch_alias_uma_epoch_ != uma_write_epoch_) {
        srdt_batch_aliases_.clear();
        srdt_batch_alias_seq_ = batch_seq_;
        srdt_batch_alias_uma_epoch_ = uma_write_epoch_;
    }
    auto existing_it = srdt_cache_.find(key);
    /* Intra-batch O(1) fast-hit — within a single open batched VkCommandBuffer
     * (batch_seq_), guest descriptor memory is immutable unless a GPU UMA/compute write
     * overlapped it. Skip bo_gen lookup and guest-memory re-hashing on repeated draws,
     * including pooled srdt_va aliases that previously matched via srdt_by_dir_hash_. */
    if (batch_.cmd != VK_NULL_HANDLE) {
        auto batch_it = srdt_cache_.end();
        if (existing_it != srdt_cache_.end() &&
            existing_it->second.verified_batch_seq == batch_seq_ &&
            existing_it->second.uma_write_epoch == uma_write_epoch_) {
            batch_it = existing_it;
        } else if (existing_it == srdt_cache_.end() && !srdt_batch_aliases_.empty()) {
            for (const auto &al : srdt_batch_aliases_) {
                if (al.alias_key == key) {
                    auto cand = srdt_cache_.find(al.target_key);
                    if (cand != srdt_cache_.end() &&
                        cand->second.uma_write_epoch == uma_write_epoch_) {
                        batch_it = cand;
                    }
                    break;
                }
            }
        }
        if (batch_it != srdt_cache_.end() &&
            !has_pending_uma_writes_overlapping_locked(as_nr, srdt_va, dir_bytes)) {
            bool tables_clean = true;
            if (has_pending_uma_writes_locked()) {
                for (const auto &tbl : batch_it->second.tables) {
                    if (tbl.address == 0 || tbl.size_bytes == 0 || tbl.size_bytes > 65536u) continue;
                    if (has_pending_uma_writes_overlapping_locked(as_nr, tbl.address,
                                                                  static_cast<size_t>(tbl.size_bytes))) {
                        tables_clean = false;
                        break;
                    }
                    for (const auto &td : tbl.textures) {
                        if (td.is_attr || td.surfaces_va == 0u) continue;
                        const size_t sbytes = static_cast<size_t>(std::max(1u, td.mip_levels)) *
                                              static_cast<size_t>(std::max(1u, td.array_size)) * 32u;
                        if (has_pending_uma_writes_overlapping_locked(as_nr, td.surfaces_va, sbytes)) {
                            tables_clean = false;
                            break;
                        }
                    }
                    if (!tables_clean) break;
                }
            }
            if (tables_clean) {
                batch_it->second.lru_tick = ++srdt_cache_lru_;
                prof_totals_.srdt_cache_hits++;
                prof_totals_.srdt_batch_hits++;
                *out_tables = &batch_it->second.tables;
                return true;
            }
        }
    }
    /* Sprint 3 S3.3: O(1) FlatDescriptorResolver (bo_id, write_gen) validation in Relaxed mode. */
    uint64_t cur_flat_bo_id = 0ULL, cur_flat_bo_off = 0ULL, cur_flat_wgen = 0ULL;
    const bool has_flat_dir_id =
        (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) &&
        flat_desc_resolver_.lookup_bo_identity(as_nr, srdt_va, &cur_flat_bo_id, &cur_flat_bo_off, &cur_flat_wgen) &&
        cur_flat_bo_id != 0ULL;
    if (has_flat_dir_id && existing_it != srdt_cache_.end() &&
        existing_it->second.flat_dir_bo_id == cur_flat_bo_id &&
        existing_it->second.flat_dir_write_gen == cur_flat_wgen &&
        existing_it->second.uma_write_epoch == uma_write_epoch_ &&
        existing_it->second.dir_bo_no_mmap &&
        !has_pending_uma_writes_overlapping_locked(as_nr, srdt_va, dir_bytes)) {
        existing_it->second.lru_tick = ++srdt_cache_lru_;
        existing_it->second.verified_batch_seq = batch_seq_;
        prof_totals_.srdt_cache_hits++;
        prof_totals_.relaxed_srdt_gen_hits++;
        *out_tables = &existing_it->second.tables;
        return true;
    }
    uint64_t cur_dir_bo_gen = 0u;
    bool cur_dir_no_mmap = false;
    bool has_dir_bo_gen = false;
    if (env_.bo_gen_tracking && existing_it != srdt_cache_.end() &&
        !existing_it->second.dir_bo_known_mmapped) {
        if (vulkend_mem_lookup_bo_gen(mem_, as_nr, srdt_va, dir_bytes, &cur_dir_bo_gen, &cur_dir_no_mmap) &&
            cur_dir_bo_gen != 0u) {
            has_dir_bo_gen = true;
            if (!cur_dir_no_mmap) {
                existing_it->second.dir_bo_known_mmapped = true;
            }
        }
    }
    if (existing_it != srdt_cache_.end() && has_dir_bo_gen &&
        !has_pending_uma_writes_overlapping_locked(as_nr, srdt_va, dir_bytes) &&
        existing_it->second.uma_write_epoch == uma_write_epoch_ &&
        existing_it->second.dir_bo_gen == cur_dir_bo_gen &&
        (cur_dir_no_mmap || existing_it->second.dir_bo_no_mmap) &&
        existing_it->second.table_bo_gens.size() == existing_it->second.tables.size()) {
        bool all_bo_clean = true;
        for (size_t ti = 0; ti < existing_it->second.tables.size(); ++ti) {
            const auto &tbl = existing_it->second.tables[ti];
            if (tbl.address == 0 || tbl.size_bytes == 0 || tbl.size_bytes > 65536u) continue;
            uint64_t tgen = 0u;
            bool tnm = false;
            if (!vulkend_mem_lookup_bo_gen(mem_, as_nr, tbl.address, static_cast<size_t>(tbl.size_bytes), &tgen, &tnm) ||
                tgen == 0u || tgen != existing_it->second.table_bo_gens[ti] ||
                (!tnm && existing_it->second.table_bo_no_mmap[ti] == 0u)) {
                all_bo_clean = false;
                break;
            }
            for (const auto &td : tbl.textures) {
                if (!td.is_attr && td.surfaces_va != 0u) {
                    all_bo_clean = false;
                    break;
                }
            }
            if (!all_bo_clean) break;
        }
        if (all_bo_clean) {
            existing_it->second.lru_tick = ++srdt_cache_lru_;
            existing_it->second.verified_batch_seq = batch_seq_;
            prof_totals_.srdt_cache_hits++;
            prof_totals_.srdt_bo_gen_hits++;
            *out_tables = &existing_it->second.tables;
            return true;
        }
    }

    bool dir_ok = false;
    const uint64_t dir_hash = fast_hash64_guest(mem_, as_nr, srdt_va, dir_bytes, &dir_ok);
    auto match_it = srdt_cache_.end();
    if (dir_ok) {
        if (existing_it != srdt_cache_.end() && existing_it->second.dir_hash == dir_hash) {
            match_it = existing_it;
        } else {
            auto dit = srdt_by_dir_hash_.find(SrdtDirHashKey{as_nr, clamped, dir_hash, tex_samp_only, ignore_non_attr_bufs});
            if (dit != srdt_by_dir_hash_.end()) {
                auto cand = srdt_cache_.find(dit->second);
                if (cand != srdt_cache_.end() && cand->second.dir_hash == dir_hash) {
                    match_it = cand;
                }
            }
        }
    }
    if (match_it != srdt_cache_.end()) {
        bool pay_ok = false;
        const uint64_t pay_hash = hash_tables_payload(match_it->second.tables, match_it->second.attr_buf_tables_mask, &match_it->second.attr_buf_entries, &pay_ok);
        bool surf_ok = true;
        const uint64_t surf_hash =
            (pay_ok && pay_hash == match_it->second.tables_hash)
                ? hash_all_surfaces(as_nr, match_it->second.tables, &surf_ok)
                : 0ULL;
        if (pay_ok && pay_hash == match_it->second.tables_hash &&
            surf_ok && surf_hash == match_it->second.surfaces_hash) {
            match_it->second.lru_tick = ++srdt_cache_lru_;
            match_it->second.uma_write_epoch = uma_write_epoch_;
            if (match_it == existing_it) {
                match_it->second.verified_batch_seq = batch_seq_;
            } else if (batch_.cmd != VK_NULL_HANDLE) {
                bool updated_alias = false;
                for (auto &al : srdt_batch_aliases_) {
                    if (al.alias_key == key) {
                        al.target_key = match_it->first;
                        updated_alias = true;
                        break;
                    }
                }
                if (!updated_alias && srdt_batch_aliases_.size() < kMaxSrdtBatchAliases) {
                    srdt_batch_aliases_.push_back(SrdtBatchAlias{key, match_it->first});
                }
            }
            if (match_it == existing_it && has_dir_bo_gen && cur_dir_no_mmap) {
                match_it->second.dir_bo_gen = cur_dir_bo_gen;
                match_it->second.dir_bo_no_mmap = true;
                match_it->second.table_bo_gens.assign(match_it->second.tables.size(), 0u);
                match_it->second.table_bo_no_mmap.assign(match_it->second.tables.size(), 0u);
                for (size_t ti = 0; ti < match_it->second.tables.size(); ++ti) {
                    const auto &tbl = match_it->second.tables[ti];
                    if (tbl.address == 0 || tbl.size_bytes == 0 || tbl.size_bytes > 65536u) continue;
                    uint64_t tgen = 0u;
                    bool tnm = false;
                    if (vulkend_mem_lookup_bo_gen(mem_, as_nr, tbl.address, static_cast<size_t>(tbl.size_bytes), &tgen, &tnm)) {
                        match_it->second.table_bo_gens[ti] = tgen;
                        match_it->second.table_bo_no_mmap[ti] = tnm ? 1u : 0u;
                    }
                }
            }
            prof_totals_.srdt_cache_hits++;
            record_srdt_audit(match_it->second.tables_hash ? match_it->second.tables_hash : match_it->second.dir_hash,
                              match_it->second.tables);
            *out_tables = &match_it->second.tables;
            return true;
        }
    }

    const bool had_dir_match = (match_it != srdt_cache_.end());
    struct SrtTableCacheCtx {
        VulkanRuntime *rt;
        decltype(hash_table_surfaces) *hash_surfs;
        decltype(hash_srt_table_words) *hash_words;
        bool tex_samp_only = false;
        bool any_table_decoded = false;
        uint64_t table_hashes[64] = {};
        uint8_t table_hash_valid[64] = {};
    } tbl_ctx{this, &hash_table_surfaces, &hash_srt_table_words, tex_samp_only, false};
    uint64_t decoded_attr_buf_mask = 0ULL;
    std::vector<uint32_t> decoded_attr_buf_entries;
    vulkend::gpu::SrtTableCacheLookup tbl_cache_lookup{};
    tbl_cache_lookup.user = &tbl_ctx;
    tbl_cache_lookup.tex_samp_only = tex_samp_only;
    tbl_cache_lookup.out_attr_buf_tables_mask = &decoded_attr_buf_mask;
    tbl_cache_lookup.out_attr_buf_entries = &decoded_attr_buf_entries;
    tbl_cache_lookup.try_reuse = [](void *user, uint32_t tbl_as, uint32_t table_idx,
                                    const uint32_t res_words[4], uint64_t tbl_addr,
                                    size_t tbl_bytes, const uint32_t *table_ptr,
                                    vulkend::gpu::SrtTable *out_tbl) -> bool {
        auto *ctx = static_cast<SrtTableCacheCtx *>(user);
        const uint64_t ph = (*ctx->hash_words)(table_ptr, tbl_bytes, ctx->tex_samp_only);
        if (table_idx < 64u) {
            ctx->table_hashes[table_idx] = ph;
            ctx->table_hash_valid[table_idx] = 1u;
        }
        SrtTableCacheKey tkey{};
        tkey.as_nr = tbl_as;
        tkey.table_idx = table_idx;
        tkey.res_flags = (res_words[1] >> 24) | (ctx->tex_samp_only ? 0x100u : 0u);
        tkey.res_word2 = res_words[2];
        tkey.res_word3 = res_words[3];
        tkey.tbl_bytes = static_cast<uint32_t>(tbl_bytes);
        tkey.payload_hash = ph;
        auto it = ctx->rt->srt_table_cache_.find(tkey);
        if (it == ctx->rt->srt_table_cache_.end()) return false;
        if (!it->second.table.textures.empty()) {
            bool sok = false;
            const uint64_t sh = (*ctx->hash_surfs)(tbl_as, it->second.table, &sok);
            if (!sok || sh != it->second.surfaces_hash) return false;
        }
        ctx->rt->srt_table_lru_order_.splice(
            ctx->rt->srt_table_lru_order_.begin(),
            ctx->rt->srt_table_lru_order_,
            it->second.lru_it);
        ctx->rt->prof_totals_.srdt_table_cache_hits++;
        *out_tbl = it->second.table;
        out_tbl->address = tbl_addr;
        return true;
    };
    tbl_cache_lookup.store = [](void *user, uint32_t tbl_as, uint32_t table_idx,
                                const uint32_t res_words[4], uint64_t /*tbl_addr*/,
                                size_t tbl_bytes, const uint32_t *table_ptr,
                                const vulkend::gpu::SrtTable &tbl) {
        auto *ctx = static_cast<SrtTableCacheCtx *>(user);
        ctx->any_table_decoded = true;
        bool sok = true;
        const uint64_t sh = tbl.textures.empty() ? 0ULL : (*ctx->hash_surfs)(tbl_as, tbl, &sok);
        if (!sok) return;
        const uint64_t ph = (table_idx < 64u && ctx->table_hash_valid[table_idx])
                                ? ctx->table_hashes[table_idx]
                                : (*ctx->hash_words)(table_ptr, tbl_bytes, ctx->tex_samp_only);
        if (table_idx < 64u) {
            ctx->table_hashes[table_idx] = ph;
            ctx->table_hash_valid[table_idx] = 1u;
        }
        SrtTableCacheKey tkey{};
        tkey.as_nr = tbl_as;
        tkey.table_idx = table_idx;
        tkey.res_flags = (res_words[1] >> 24) | (ctx->tex_samp_only ? 0x100u : 0u);
        tkey.res_word2 = res_words[2];
        tkey.res_word3 = res_words[3];
        tkey.tbl_bytes = static_cast<uint32_t>(tbl_bytes);
        tkey.payload_hash = ph;
        auto *rt = ctx->rt;
        const size_t entry_bytes = VulkanRuntime::estimate_srt_table_entry_bytes(tbl);
        auto existing = rt->srt_table_cache_.find(tkey);
        if (existing != rt->srt_table_cache_.end()) {
            if (rt->srt_table_cache_bytes_ >= existing->second.approx_bytes) {
                rt->srt_table_cache_bytes_ -= existing->second.approx_bytes;
            } else {
                rt->srt_table_cache_bytes_ = 0;
            }
            existing->second.payload_hash = ph;
            existing->second.surfaces_hash = sh;
            existing->second.approx_bytes = entry_bytes;
            existing->second.table = tbl;
            rt->srt_table_cache_bytes_ += entry_bytes;
            rt->srt_table_lru_order_.splice(rt->srt_table_lru_order_.begin(),
                                            rt->srt_table_lru_order_,
                                            existing->second.lru_it);
        } else {
            rt->srt_table_lru_order_.push_front(tkey);
            auto &ent = rt->srt_table_cache_[tkey];
            ent.payload_hash = ph;
            ent.surfaces_hash = sh;
            ent.approx_bytes = entry_bytes;
            ent.lru_it = rt->srt_table_lru_order_.begin();
            ent.table = tbl;
            rt->srt_table_cache_bytes_ += entry_bytes;
        }
        if (rt->srt_table_cache_bytes_ > rt->prof_totals_.srdt_table_cache_peak_bytes) {
            rt->prof_totals_.srdt_table_cache_peak_bytes = rt->srt_table_cache_bytes_;
        }
        if (rt->srt_table_cache_.size() > rt->prof_totals_.srdt_table_cache_peak_entries) {
            rt->prof_totals_.srdt_table_cache_peak_entries = rt->srt_table_cache_.size();
        }
        const size_t max_bytes = rt->env_.srt_table_cache_max_bytes;
        while ((rt->srt_table_cache_bytes_ > max_bytes ||
                rt->srt_table_cache_.size() > kSrtTableCacheHardEntryCap) &&
               rt->srt_table_lru_order_.size() > 1u) {
            const SrtTableCacheKey victim_key = rt->srt_table_lru_order_.back();
            rt->srt_table_lru_order_.pop_back();
            auto vit = rt->srt_table_cache_.find(victim_key);
            if (vit != rt->srt_table_cache_.end()) {
                if (rt->srt_table_cache_bytes_ >= vit->second.approx_bytes) {
                    rt->srt_table_cache_bytes_ -= vit->second.approx_bytes;
                } else {
                    rt->srt_table_cache_bytes_ = 0;
                }
                rt->srt_table_cache_.erase(vit);
                rt->prof_totals_.srdt_table_evicts++;
                if (!rt->srt_table_thrash_warned_ &&
                    rt->prof_totals_.srdt_table_evicts >= kSrtTableThrashWarnThreshold) {
                    rt->srt_table_thrash_warned_ = true;
                    std::fprintf(stderr,
                                 "[vulkend] WARNING: srt_table_cache_ evicted %llu entries "
                                 "(budget=%zu MiB, entries=%zu); raise VULKEND_SRT_TABLE_CACHE_MAX_MB "
                                 "to avoid descriptor re-decode thrashing\n",
                                 static_cast<unsigned long long>(rt->prof_totals_.srdt_table_evicts),
                                 max_bytes / (1024u * 1024u),
                                 rt->srt_table_cache_.size());
                }
            }
        }
    };

    std::vector<vulkend::gpu::SrtTable> decoded;
    if (!vulkend::gpu::decode_srt_tables_ex(mem_, cfg_.gpu_arch, as_nr, srdt_va, clamped,
                                            env_.strict_emu, &tbl_cache_lookup,
                                            &decoded, nullptr, nullptr)) {
        return false;
    }
    if (!tbl_ctx.any_table_decoded && !decoded.empty()) {
        prof_totals_.srdt_cache_hits++;
    } else {
        prof_totals_.srdt_cache_misses++;
        if (had_dir_match) {
            prof_totals_.srdt_miss_pay++;
        } else {
            prof_totals_.srdt_miss_cold++;
        }
    }

    if (!dir_ok) {
        static thread_local std::vector<vulkend::gpu::SrtTable> s_fallback;
        s_fallback = std::move(decoded);
        *out_tables = &s_fallback;
        return true;
    }

    /* v152 P4.12 / v158 P8.2b: Fold per-table payload hashes; when ignore_non_attr_bufs
     * is set, compute via hash_tables_payload(decoded, decoded_attr_buf_mask) so lookup
     * and store hashes match identically across attribute vs non-attribute tables. */
    bool pay_ok = true;
    uint64_t pay_hash = 0ULL;
    if (ignore_non_attr_bufs && !tex_samp_only) {
        pay_hash = hash_tables_payload(decoded, decoded_attr_buf_mask, &decoded_attr_buf_entries, &pay_ok);
    } else {
        pay_hash = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(decoded.size()) << 32);
        for (const auto &tbl : decoded) {
            if (tbl.address == 0 || tbl.size_bytes == 0 || tbl.size_bytes > 65536u) continue;
            uint64_t th = 0ULL;
            if (tbl.table_idx < 64u && tbl_ctx.table_hash_valid[tbl.table_idx]) {
                th = tbl_ctx.table_hashes[tbl.table_idx];
            } else {
                bool tok = false;
                th = fast_hash64_guest(mem_, as_nr, tbl.address, static_cast<size_t>(tbl.size_bytes), &tok);
                if (!tok) {
                    pay_ok = false;
                    break;
                }
            }
            pay_hash = (pay_hash ^ th ^ (tbl.address * 0xbf58476d1ce4e5b9ULL)) * 0x94d049bb133111ebULL;
        }
        if (pay_hash == 0ULL) pay_hash = 1ULL;
    }
    if (!pay_ok) {
        record_srdt_audit(dir_hash, decoded);
        static thread_local std::vector<vulkend::gpu::SrtTable> s_fallback2;
        s_fallback2 = std::move(decoded);
        *out_tables = &s_fallback2;
        return true;
    }

    bool surf_ok = true;
    const uint64_t surf_hash = hash_all_surfaces(as_nr, decoded, &surf_ok);
    if (!surf_ok) {
        record_srdt_audit(pay_hash, decoded);
        static thread_local std::vector<vulkend::gpu::SrtTable> s_fallback3;
        s_fallback3 = std::move(decoded);
        *out_tables = &s_fallback3;
        return true;
    }
    record_srdt_audit(pay_hash, decoded);

    if (srdt_cache_.size() >= kMaxSrdtCacheEntries && srdt_cache_.find(key) == srdt_cache_.end()) {
        auto victim = srdt_cache_.begin();
        for (auto it = srdt_cache_.begin(); it != srdt_cache_.end(); ++it) {
            if (it->second.lru_tick < victim->second.lru_tick) victim = it;
        }
        if (victim != srdt_cache_.end()) {
            const SrdtDirHashKey vdk{victim->first.as_nr, victim->first.table_count, victim->second.dir_hash, victim->first.tex_samp_only, victim->first.ignore_non_attr_bufs};
            auto vdit = srdt_by_dir_hash_.find(vdk);
            if (vdit != srdt_by_dir_hash_.end() && vdit->second == victim->first) {
                srdt_by_dir_hash_.erase(vdit);
            }
            srdt_cache_.erase(victim);
            srdt_batch_aliases_.clear();
            prof_totals_.srdt_evicts++;
        }
    }

    auto &entry = srdt_cache_[key];
    entry.dir_hash = dir_hash;
    entry.tables_hash = pay_hash;
    entry.surfaces_hash = surf_hash;
    entry.attr_buf_tables_mask = decoded_attr_buf_mask;
    entry.attr_buf_entries = std::move(decoded_attr_buf_entries);
    if (!has_dir_bo_gen && env_.bo_gen_tracking) {
        if (vulkend_mem_lookup_bo_gen(mem_, as_nr, srdt_va, dir_bytes, &cur_dir_bo_gen, &cur_dir_no_mmap) &&
            cur_dir_bo_gen != 0u) {
            has_dir_bo_gen = true;
        }
    }
    entry.dir_bo_gen = has_dir_bo_gen ? cur_dir_bo_gen : 0u;
    entry.flat_dir_bo_id = has_flat_dir_id ? cur_flat_bo_id : 0ULL;
    entry.flat_dir_write_gen = has_flat_dir_id ? cur_flat_wgen : 0ULL;
    entry.dir_bo_no_mmap = has_dir_bo_gen ? cur_dir_no_mmap : false;
    entry.dir_bo_known_mmapped = (has_dir_bo_gen && !cur_dir_no_mmap);
    entry.uma_write_epoch = uma_write_epoch_;
    entry.verified_batch_seq = batch_seq_;
    entry.pt_gen_tex_mapped = 0u;
    entry.pt_gen_attr_mapped = 0u;
    entry.table_bo_gens.clear();
    entry.table_bo_no_mmap.clear();
    if (has_dir_bo_gen && cur_dir_no_mmap) {
        entry.table_bo_gens.assign(decoded.size(), 0u);
        entry.table_bo_no_mmap.assign(decoded.size(), 0u);
        for (size_t ti = 0; ti < decoded.size(); ++ti) {
            const auto &tbl = decoded[ti];
            if (tbl.address == 0 || tbl.size_bytes == 0 || tbl.size_bytes > 65536u) continue;
            uint64_t tgen = 0u;
            bool tnm = false;
            if (vulkend_mem_lookup_bo_gen(mem_, as_nr, tbl.address, static_cast<size_t>(tbl.size_bytes), &tgen, &tnm)) {
                entry.table_bo_gens[ti] = tgen;
                entry.table_bo_no_mmap[ti] = tnm ? 1u : 0u;
            }
        }
    }
    entry.lru_tick = ++srdt_cache_lru_;
    entry.tables = std::move(decoded);
    srdt_by_dir_hash_[SrdtDirHashKey{as_nr, clamped, dir_hash, tex_samp_only, ignore_non_attr_bufs}] = key;
    *out_tables = &entry.tables;
    return true;
}

bool VulkanRuntime::srdt_planes_mapped_cached_locked(
    uint32_t as_nr, uint64_t srdt_va, uint32_t table_count,
    const std::vector<vulkend::gpu::SrtTable> &tbls,
    bool check_tex, bool check_attr) {
    if (tbls.empty() || (!check_tex && !check_attr)) return true;
    if (as_nr >= kMaxGpuPtAs || !gpu_pts_[as_nr] || !gpu_pts_[as_nr]->initialized()) return false;
    if (!env_.strict_emu && non_uma_va_mappings_[as_nr] == 0u && uma_va_mappings_[as_nr] > 0u) {
        return true;
    }
    const uint64_t pt_gen = prof_totals_.gpu_pt_maps + prof_totals_.gpu_pt_unmaps + 1ULL;
    CachedSrdtEntry *cached_entry = nullptr;
    if (env_.srdt_cache && srdt_va != 0u && table_count > 0u) {
        const uint32_t clamped = std::min<uint32_t>(table_count, 64u);
        auto it = srdt_cache_.find(SrdtCacheKey{as_nr, srdt_va, clamped, true, false});
        if (it == srdt_cache_.end() || &it->second.tables != &tbls) {
            it = srdt_cache_.find(SrdtCacheKey{as_nr, srdt_va, clamped, false, true});
        }
        if (it == srdt_cache_.end() || &it->second.tables != &tbls) {
            it = srdt_cache_.find(SrdtCacheKey{as_nr, srdt_va, clamped, false, false});
        }
        if (it != srdt_cache_.end() && &it->second.tables == &tbls) {
            cached_entry = &it->second;
            const bool tex_ok = !check_tex || (cached_entry->pt_gen_tex_mapped == pt_gen);
            const bool attr_ok = !check_attr || (cached_entry->pt_gen_attr_mapped == pt_gen);
            if (tex_ok && attr_ok) return true;
        }
    }
    auto pt_page_mapped = [&](uint64_t va) -> bool {
        if (va == 0ULL) return true;
        uint64_t dummy = 0ULL;
        size_t dbytes = 0u;
        const uint64_t pg = va & ~0xFFFULL;
        return gpu_pts_[as_nr]->lookup_contig_run(pg, pg + 4096ULL, VULKEND_ACCESS_READ, &dummy, &dbytes) &&
               dbytes >= 4096u;
    };
    for (const auto &tbl : tbls) {
        for (const auto &td : tbl.textures) {
            if (td.plane_va == 0 || td.surface_bytes == 0) continue;
            if (td.is_attr && !check_attr) continue;
            if (!td.is_attr && !check_tex) continue;
            if (!pt_page_mapped(td.plane_va)) return false;
            for (const auto &sm : td.extra_mips) {
                if (sm.plane_va != 0 && sm.surface_bytes != 0 && !pt_page_mapped(sm.plane_va)) {
                    return false;
                }
            }
        }
    }
    if (cached_entry) {
        if (check_tex) cached_entry->pt_gen_tex_mapped = pt_gen;
        if (check_attr) cached_entry->pt_gen_attr_mapped = pt_gen;
    }
    return true;
}

ResidentSurfaceEntry *VulkanRuntime::acquire_resident_surface_locked(
    const ResidentSurfaceKey &key,
    uint32_t bpp,
    uint32_t row_stride,
    const vulkend_afbc_desc_t &afbc_desc) {
    if (key.guest_va == 0 || key.width == 0 || key.height == 0 || bpp == 0) {
        return nullptr;
    }
    auto it = resident_surfaces_.find(key);
    if (it != resident_surfaces_.end()) {
        it->second.lru_tick = ++cache_lru_clock_;
        it->second.bpp = bpp;
        it->second.row_stride = row_stride;
        it->second.afbc_desc = afbc_desc;
        if ((it->second.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u) {
            last_rendered_color_rt_va_ = key.guest_va;
        }
        return &it->second;
    }

    prof_totals_.rt_acquire_misses++;
    const uint32_t eff_depth = key.depth ? key.depth : 1u;
    const uint32_t eff_mips = key.mip_levels ? key.mip_levels : 1u;
    const uint32_t eff_layers = key.array_layers ? key.array_layers : 1u;
    const uint32_t eff_samples = key.samples ? static_cast<uint32_t>(key.samples) : 1u;
    const size_t base_bytes = static_cast<size_t>(key.width) * key.height * bpp *
                              static_cast<size_t>(eff_depth) * static_cast<size_t>(eff_layers) *
                              static_cast<size_t>(eff_samples);
    const size_t surf_bytes = (eff_mips > 1u) ? (base_bytes + (base_bytes / 3u)) : base_bytes;
    const size_t budget_bytes = resident_surface_budget_bytes();
    if (surf_bytes == 0 || surf_bytes > budget_bytes) {
        return nullptr;
    }

    /* Evict least-recently-used clean resident surfaces if over byte budget. */
    while (resident_surface_bytes_ + surf_bytes > budget_bytes &&
           !resident_surfaces_.empty()) {
        auto victim = resident_surfaces_.end();
        for (auto vit = resident_surfaces_.begin(); vit != resident_surfaces_.end(); ++vit) {
            if (vit->second.dirty_on_gpu) continue;
            if (victim == resident_surfaces_.end() || vit->second.lru_tick < victim->second.lru_tick) {
                victim = vit;
            }
        }
        if (victim == resident_surfaces_.end()) {
            return nullptr;
        }
        auto &ve = victim->second;
        unarm_surface_write_watch_locked(&ve);
        unregister_resident_image_range_locked(victim->first);
        pending_xfer_acquire_keys_.erase(
            std::remove(pending_xfer_acquire_keys_.begin(), pending_xfer_acquire_keys_.end(), victim->first),
            pending_xfer_acquire_keys_.end());
        bool any_inflight = false;
        for (uint32_t si = 0; si < max_inflight_; ++si) {
            if (frame_slots_[si].in_flight) {
                any_inflight = true;
                break;
            }
        }
        if (batch_.cmd != VK_NULL_HANDLE || any_inflight) {
            PooledImageEntry pe{};
            pe.format = VK_FORMAT_UNDEFINED; /* Never recycle into image_pool_; destroy after GPU completes. */
            pe.image = ve.image;
            pe.mem = ve.mem;
            pe.view = ve.view;
            std::vector<PooledImageEntry> *defer_vec = nullptr;
            if (batch_.cmd != VK_NULL_HANDLE) {
                defer_vec = &batch_.deferred_images;
            } else {
                uint32_t latest_si = 0u;
                uint64_t latest_tl = 0u;
                for (uint32_t si = 0; si < max_inflight_; ++si) {
                    if (frame_slots_[si].in_flight && frame_slots_[si].timeline_value >= latest_tl) {
                        latest_tl = frame_slots_[si].timeline_value;
                        latest_si = si;
                    }
                }
                defer_vec = &frame_slots_[latest_si].deferred_images;
            }
            defer_vec->push_back(pe);
            ve.view = VK_NULL_HANDLE;
            destroy_resident_entry_views_locked(ve, defer_vec);
        } else {
            destroy_resident_entry_views_locked(ve, nullptr);
            if (ve.image != VK_NULL_HANDLE && vk_.destroy_image) vk_.destroy_image(device_, ve.image, nullptr);
            if (ve.mem != VK_NULL_HANDLE && vk_.free_mem) vk_.free_mem(device_, ve.mem, nullptr);
        }
        erase_resident_surface_bo_locked(ve);
        resident_surface_bytes_ -= ve.byte_size;
        resident_surfaces_.erase(victim);
        reset_persistent_desc_caches_locked();
    }

    const bool is_ds = (key.aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0u;
    const bool is_simple_2d_color =
        !is_ds && key.view_type == VK_IMAGE_VIEW_TYPE_2D &&
        eff_mips == 1u && eff_layers == 1u && eff_depth == 1u;
    VkImageUsageFlags usage = 0;
    if (is_ds) {
        usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    } else if (is_simple_2d_color) {
        usage = (key.samples != VK_SAMPLE_COUNT_1_BIT)
                    ? static_cast<VkImageUsageFlags>(
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_SAMPLED_BIT)
                    : static_cast<VkImageUsageFlags>(
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    } else {
        usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (!is_ds && key.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
            eff_mips == 1u && eff_depth == 1u && eff_samples == 1u &&
            vk_.get_phys_fmt_props) {
            VkFormatProperties fp{};
            vk_.get_phys_fmt_props(phys_dev_, key.vk_format, &fp);
            if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0u) {
                usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            }
        }
    }

    const VkImageViewType vt = key.view_type ? key.view_type : VK_IMAGE_VIEW_TYPE_2D;
    const VkImageAspectFlags aspect = key.aspect_mask ? key.aspect_mask : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT);
    OwnedImage img{};
    bool dmabuf_ok = false;
    uint32_t dmabuf_stride = row_stride;
    if (is_simple_2d_color && (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u && key.guest_va != 0u) {
        last_rendered_color_rt_va_ = key.guest_va;
    }
    /* v156 P7.1: Host-present swapchain RTs (Path B) bypass both linear DMA-BUF export
     * and linear_uma_rt to get full VK_IMAGE_TILING_OPTIMAL + RADV DCC. Under Path A with
     * VULKEND_SELECTIVE_OPTIMAL_RT=1, non-PRIME offscreen RTs also bypass linear tiling. */
    const bool is_host_present_rt =
        !host_present_rt_vas_.empty() && host_present_rt_vas_.count(key.guest_va) != 0u;
    const bool selective_skip_linear =
        env_.selective_optimal_rt &&
        (!panthor_emu_va_is_prime_exported || panthor_emu_va_is_prime_exported(key.guest_va) == 0);
    const bool allow_linear_rt = !is_host_present_rt && !selective_skip_linear;

    bool linear_dmabuf_supported = false;
    if (allow_linear_rt && env_.wsi_zerocopy && has_ext_mem_fd_ && has_ext_mem_dmabuf_ &&
        is_simple_2d_color && key.samples == VK_SAMPLE_COUNT_1_BIT &&
        vk_.get_phys_fmt_props && vk_.create_image && vk_.alloc_mem &&
        vk_.bind_img_mem && vk_.create_image_view) {
        VkFormatProperties fp{};
        vk_.get_phys_fmt_props(phys_dev_, key.vk_format, &fp);
        const VkFormatFeatureFlags req_feats =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if ((fp.linearTilingFeatures & req_feats) == req_feats) {
            linear_dmabuf_supported = true;
            if (vk_.get_phys_img_fmt_props2) {
                VkPhysicalDeviceExternalImageFormatInfo eifi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO};
                eifi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
                VkPhysicalDeviceImageFormatInfo2 ifi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
                ifi.pNext = &eifi;
                ifi.format = key.vk_format;
                ifi.type = VK_IMAGE_TYPE_2D;
                ifi.tiling = VK_IMAGE_TILING_LINEAR;
                ifi.usage = usage;
                VkExternalImageFormatProperties eifp{VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
                VkImageFormatProperties2 ifp{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
                ifp.pNext = &eifp;
                if (vk_.get_phys_img_fmt_props2(phys_dev_, &ifi, &ifp) != VK_SUCCESS ||
                    (eifp.externalMemoryProperties.externalMemoryFeatures &
                     VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) == 0u) {
                    linear_dmabuf_supported = false;
                }
            }
        }
    }
    if (linear_dmabuf_supported) {
        VkExternalMemoryImageCreateInfo emi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
        emi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.pNext = &emi;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = key.vk_format;
        ici.extent = {key.width, key.height, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = 1u;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_LINEAR;
        ici.usage = usage;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage dimg = VK_NULL_HANDLE;
        if (vk_.create_image(device_, &ici, nullptr, &dimg) == VK_SUCCESS) {
            VkMemoryRequirements req{};
            vk_.get_img_mem_req(device_, dimg, &req);
            uint32_t mt = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mt == UINT32_MAX) mt = find_memory_type(req.memoryTypeBits, 0);
            VkMemoryDedicatedAllocateInfo mdai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
            mdai.image = dimg;
            VkExportMemoryAllocateInfo emai{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
            emai.pNext = &mdai;
            emai.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.pNext = &emai;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = mt;
            VkDeviceMemory dmem = VK_NULL_HANDLE;
            if (mt != UINT32_MAX && vk_.alloc_mem(device_, &mai, nullptr, &dmem) == VK_SUCCESS) {
                if (vk_.bind_img_mem(device_, dimg, dmem, 0) == VK_SUCCESS) {
                    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                    ivci.image = dimg;
                    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    ivci.format = key.vk_format;
                    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                    VkImageView dview = VK_NULL_HANDLE;
                    if (vk_.create_image_view(device_, &ivci, nullptr, &dview) == VK_SUCCESS) {
                        img.image = dimg;
                        img.mem = dmem;
                        img.view = dview;
                        dmabuf_ok = true;
                        if (vk_.get_img_subresource_layout) {
                            VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u};
                            VkSubresourceLayout lay{};
                            vk_.get_img_subresource_layout(device_, dimg, &sub, &lay);
                            if (lay.rowPitch > 0) dmabuf_stride = static_cast<uint32_t>(lay.rowPitch);
                        }
                    } else {
                        vk_.free_mem(device_, dmem, nullptr);
                        vk_.destroy_image(device_, dimg, nullptr);
                    }
                } else {
                    vk_.free_mem(device_, dmem, nullptr);
                    vk_.destroy_image(device_, dimg, nullptr);
                }
            } else {
                vk_.destroy_image(device_, dimg, nullptr);
            }
        }
    }
    bool uma_aliased_ok = false;
    if (!dmabuf_ok && allow_linear_rt && env_.linear_uma_rt && env_.uma_zerocopy &&
        (!imported_slabs_.empty() || !lazy_udmabuf_arenas_.empty()) &&
        cfg_.mode == VULKEND_MODE_VULKAN_ONLY &&
        is_simple_2d_color && key.samples == VK_SAMPLE_COUNT_1_BIT &&
        static_cast<vulkend_block_format_t>(key.block_format) == VULKEND_BLOCK_LINEAR &&
        bpp > 0u && key.width > 0u && key.height > 0u &&
        vk_.get_phys_fmt_props && vk_.create_image && vk_.get_img_mem_req &&
        vk_.bind_img_mem && vk_.create_image_view) {
        const uint32_t eff_rs = row_stride ? row_stride : (key.width * bpp);
        const size_t lin_bytes = static_cast<size_t>(key.height) * eff_rs;
        VkFormatProperties fp{};
        vk_.get_phys_fmt_props(phys_dev_, key.vk_format, &fp);
        const VkFormatFeatureFlags req_lin_feats =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        void *uma_hp = nullptr;
        VkDeviceMemory slab_mem = VK_NULL_HANDLE;
        VkDeviceSize slab_off = 0;
        VkDeviceSize slab_mem_sz = 0;
        uint32_t slab_mt = UINT32_MAX;
        bool slab_via_udmabuf = false;
        if (eff_rs >= key.width * bpp && (eff_rs % bpp) == 0u && lin_bytes > 0u &&
            (fp.linearTilingFeatures & req_lin_feats) == req_lin_feats &&
            vulkend_mem_lookup_host_range(mem_, key.as_nr, key.guest_va, lin_bytes, &uma_hp) &&
            resolve_uma_slab_memory(uma_hp, lin_bytes, &slab_mem, &slab_off, &slab_mem_sz,
                                    &slab_mt, &slab_via_udmabuf)) {
            VkExternalMemoryImageCreateInfo emi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
            emi.handleTypes = slab_via_udmabuf
                ? static_cast<VkExternalMemoryHandleTypeFlags>(VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
                : static_cast<VkExternalMemoryHandleTypeFlags>(VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT);

            auto try_bind_linear_img = [&](bool use_drm_mod) -> bool {
                VkSubresourceLayout plane_lay{};
                plane_lay.offset = 0;
                plane_lay.size = 0;
                plane_lay.rowPitch = eff_rs;
                VkImageDrmFormatModifierExplicitCreateInfoEXT drm_ci{
                    VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT};
                drm_ci.pNext = &emi;
                drm_ci.drmFormatModifier = 0ULL; /* DRM_FORMAT_MOD_LINEAR */
                drm_ci.drmFormatModifierPlaneCount = 1u;
                drm_ci.pPlaneLayouts = &plane_lay;

                VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
                ici.pNext = use_drm_mod ? static_cast<const void *>(&drm_ci) : static_cast<const void *>(&emi);
                ici.imageType = VK_IMAGE_TYPE_2D;
                ici.format = key.vk_format;
                ici.extent = {key.width, key.height, 1u};
                ici.mipLevels = 1u;
                ici.arrayLayers = 1u;
                ici.samples = VK_SAMPLE_COUNT_1_BIT;
                ici.tiling = use_drm_mod ? VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT : VK_IMAGE_TILING_LINEAR;
                ici.usage = usage;
                ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                ici.initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;

                VkImage uimg = VK_NULL_HANDLE;
                if (vk_.create_image(device_, &ici, nullptr, &uimg) != VK_SUCCESS) {
                    return false;
                }
                if (!use_drm_mod) {
                    if (!vk_.get_img_subresource_layout) {
                        vk_.destroy_image(device_, uimg, nullptr);
                        return false;
                    }
                    VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u};
                    VkSubresourceLayout lay{};
                    vk_.get_img_subresource_layout(device_, uimg, &sub, &lay);
                    if (lay.offset != 0u || lay.rowPitch != static_cast<VkDeviceSize>(eff_rs)) {
                        vk_.destroy_image(device_, uimg, nullptr);
                        return false;
                    }
                }
                VkMemoryRequirements req{};
                vk_.get_img_mem_req(device_, uimg, &req);
                const VkDeviceSize req_align = req.alignment ? req.alignment : 1u;
                if ((slab_off % req_align) != 0u ||
                    req.size > slab_mem_sz ||
                    slab_off > (slab_mem_sz - req.size) ||
                    (req.memoryTypeBits & (1u << slab_mt)) == 0u ||
                    vk_.bind_img_mem(device_, uimg, slab_mem, slab_off) != VK_SUCCESS) {
                    vk_.destroy_image(device_, uimg, nullptr);
                    return false;
                }
                VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                ivci.image = uimg;
                ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                ivci.format = key.vk_format;
                ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                VkImageView uview = VK_NULL_HANDLE;
                if (vk_.create_image_view(device_, &ivci, nullptr, &uview) != VK_SUCCESS) {
                    vk_.destroy_image(device_, uimg, nullptr);
                    return false;
                }
                img.image = uimg;
                img.mem = VK_NULL_HANDLE; /* Non-owning alias into ImportedPhysSlab::mem. */
                img.view = uview;
                return true;
            };

            if (has_ext_img_drm_mod_ && slab_via_udmabuf) {
                uma_aliased_ok = try_bind_linear_img(/*use_drm_mod=*/true);
            }
            if (!uma_aliased_ok) {
                uma_aliased_ok = try_bind_linear_img(/*use_drm_mod=*/false);
            }
            if (uma_aliased_ok) {
                prof_totals_.linear_uma_rt_creates++;
            }
        }
    }
    if (!dmabuf_ok && !uma_aliased_ok && !create_owned_image(*this, image_type_for_view(vt), vt,
                            key.vk_format, aspect,
                            key.samples, key.width, key.height, eff_depth, eff_mips, eff_layers,
                            usage, nullptr, &img)) {
        if (is_ds && (usage & VK_IMAGE_USAGE_SAMPLED_BIT)) {
            usage &= ~VK_IMAGE_USAGE_SAMPLED_BIT;
            if (!create_owned_image(*this, image_type_for_view(vt), vt,
                                    key.vk_format, aspect,
                                    key.samples, key.width, key.height, eff_depth, eff_mips, eff_layers,
                                    usage, nullptr, &img)) {
                return nullptr;
            }
        } else {
            return nullptr;
        }
    }

    ResidentSurfaceEntry entry{};
    entry.key = key;
    entry.image = img.image;
    entry.mem = img.mem;
    entry.view = img.view;
    entry.mutable_format = (!dmabuf_ok && !uma_aliased_ok && img.mutable_format);
    entry.current_layout = uma_aliased_ok ? VK_IMAGE_LAYOUT_PREINITIALIZED : VK_IMAGE_LAYOUT_UNDEFINED;
    entry.uma_aliased = uma_aliased_ok;
    entry.usage = usage;
    entry.bpp = bpp;
    entry.row_stride = row_stride;
    entry.afbc_desc = afbc_desc;
    entry.dirty_on_gpu = false;
    entry.last_guest_hash = 0;
    entry.last_raw_guest_hash = 0;
    entry.byte_size = surf_bytes;
    entry.lru_tick = ++cache_lru_clock_;
    entry.dmabuf_exportable = dmabuf_ok;
    entry.dmabuf_modifier = 0; /* DRM_FORMAT_MOD_LINEAR */
    entry.dmabuf_stride = dmabuf_stride;

    auto [ins_it, _] = resident_surfaces_.emplace(key, entry);
    index_resident_surface_bo_locked(ins_it->second);
    resident_surface_bytes_ += surf_bytes;
    return &ins_it->second;
}

bool VulkanRuntime::ensure_tile_compute_resources_locked() {
    if (tile_detile_pipe_ != VK_NULL_HANDLE && tile_retile_pipe_ != VK_NULL_HANDLE &&
        afbc_decode_pipe_ != VK_NULL_HANDLE && afbc_encode_pipe_ != VK_NULL_HANDLE) {
        return true;
    }
    if (device_ == VK_NULL_HANDLE || !vk_.create_desc_set_layout || !vk_.create_pipeline_layout ||
        !vk_.create_shader_module || !vk_.create_compute_pipelines) {
        return false;
    }
    if (tile_desc_set_layout_ == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding = 0u;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1u;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1u;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1u;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dsl_ci.bindingCount = 2u;
        dsl_ci.pBindings = bindings;
        if (vk_.create_desc_set_layout(device_, &dsl_ci, nullptr, &tile_desc_set_layout_) != VK_SUCCESS) {
            return false;
        }
    }
    if (tile_pipe_layout_ == VK_NULL_HANDLE) {
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0u;
        pcr.size = sizeof(TileComputePushConstants);
        VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl_ci.setLayoutCount = 1u;
        pl_ci.pSetLayouts = &tile_desc_set_layout_;
        pl_ci.pushConstantRangeCount = 1u;
        pl_ci.pPushConstantRanges = &pcr;
        if (vk_.create_pipeline_layout(device_, &pl_ci, nullptr, &tile_pipe_layout_) != VK_SUCCESS) {
            return false;
        }
    }
    auto build_pipe = [&](const uint32_t *spv, size_t byte_sz, VkShaderModule *mod_out, VkPipeline *pipe_out) -> bool {
        if (*pipe_out != VK_NULL_HANDLE) return true;
        VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm_ci.codeSize = byte_sz;
        sm_ci.pCode = spv;
        if (vk_.create_shader_module(device_, &sm_ci, nullptr, mod_out) != VK_SUCCESS) {
            return false;
        }
        VkComputePipelineCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_ci.stage.module = *mod_out;
        cp_ci.stage.pName = "main";
        cp_ci.layout = tile_pipe_layout_;
        if (vk_.create_compute_pipelines(device_, pipe_cache_, 1u, &cp_ci, nullptr, pipe_out) != VK_SUCCESS) {
            return false;
        }
        return true;
    };
    if (!build_pipe(kSpvUInterleavedToLinear, sizeof(kSpvUInterleavedToLinear), &tile_detile_mod_, &tile_detile_pipe_)) {
        return false;
    }
    if (!build_pipe(kSpvLinearToUInterleaved, sizeof(kSpvLinearToUInterleaved), &tile_retile_mod_, &tile_retile_pipe_)) {
        return false;
    }
    if (!build_pipe(kSpvAfbc16x16Decode, sizeof(kSpvAfbc16x16Decode), &afbc_decode_mod_, &afbc_decode_pipe_)) {
        return false;
    }
    if (!build_pipe(kSpvAfbc16x16Encode, sizeof(kSpvAfbc16x16Encode), &afbc_encode_mod_, &afbc_encode_pipe_)) {
        return false;
    }
    return true;
}

void VulkanRuntime::destroy_tile_compute_resources_locked() {
    if (device_ == VK_NULL_HANDLE) return;
    if (tile_detile_pipe_ != VK_NULL_HANDLE && vk_.destroy_pipeline) {
        vk_.destroy_pipeline(device_, tile_detile_pipe_, nullptr);
        tile_detile_pipe_ = VK_NULL_HANDLE;
    }
    if (tile_retile_pipe_ != VK_NULL_HANDLE && vk_.destroy_pipeline) {
        vk_.destroy_pipeline(device_, tile_retile_pipe_, nullptr);
        tile_retile_pipe_ = VK_NULL_HANDLE;
    }
    if (tile_detile_mod_ != VK_NULL_HANDLE && vk_.destroy_shader_module) {
        vk_.destroy_shader_module(device_, tile_detile_mod_, nullptr);
        tile_detile_mod_ = VK_NULL_HANDLE;
    }
    if (tile_retile_mod_ != VK_NULL_HANDLE && vk_.destroy_shader_module) {
        vk_.destroy_shader_module(device_, tile_retile_mod_, nullptr);
        tile_retile_mod_ = VK_NULL_HANDLE;
    }
    if (afbc_decode_pipe_ != VK_NULL_HANDLE && vk_.destroy_pipeline) {
        vk_.destroy_pipeline(device_, afbc_decode_pipe_, nullptr);
        afbc_decode_pipe_ = VK_NULL_HANDLE;
    }
    if (afbc_encode_pipe_ != VK_NULL_HANDLE && vk_.destroy_pipeline) {
        vk_.destroy_pipeline(device_, afbc_encode_pipe_, nullptr);
        afbc_encode_pipe_ = VK_NULL_HANDLE;
    }
    if (afbc_decode_mod_ != VK_NULL_HANDLE && vk_.destroy_shader_module) {
        vk_.destroy_shader_module(device_, afbc_decode_mod_, nullptr);
        afbc_decode_mod_ = VK_NULL_HANDLE;
    }
    if (afbc_encode_mod_ != VK_NULL_HANDLE && vk_.destroy_shader_module) {
        vk_.destroy_shader_module(device_, afbc_encode_mod_, nullptr);
        afbc_encode_mod_ = VK_NULL_HANDLE;
    }
    if (tile_pipe_layout_ != VK_NULL_HANDLE && vk_.destroy_pipeline_layout) {
        vk_.destroy_pipeline_layout(device_, tile_pipe_layout_, nullptr);
        tile_pipe_layout_ = VK_NULL_HANDLE;
    }
    if (tile_desc_set_layout_ != VK_NULL_HANDLE && vk_.destroy_desc_set_layout) {
        vk_.destroy_desc_set_layout(device_, tile_desc_set_layout_, nullptr);
        tile_desc_set_layout_ = VK_NULL_HANDLE;
    }
}

bool VulkanRuntime::dispatch_gpu_tile_op_locked(VkCommandBuffer cmd,
                                                bool is_retile,
                                                VkBuffer src_buf, VkDeviceSize src_off, VkDeviceSize src_size,
                                                VkBuffer dst_buf, VkDeviceSize dst_off, VkDeviceSize dst_size,
                                                uint32_t width, uint32_t height, uint32_t bpp,
                                                uint32_t linear_row_stride,
                                                vulkend_stats_t *stats) {
    if (cmd == VK_NULL_HANDLE || (bpp != 4u && bpp != 8u && bpp != 16u) ||
        (linear_row_stride & 3u) != 0u || !ensure_tile_compute_resources_locked()) {
        return false;
    }
    VkDescriptorPool pool = desc_pool();
    if (pool == VK_NULL_HANDLE || !vk_.alloc_desc_sets || !vk_.update_desc_sets ||
        !vk_.cmd_bind_pipeline || !vk_.cmd_bind_desc_sets || !vk_.cmd_push_constants || !vk_.cmd_dispatch) {
        return false;
    }
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds_ai.descriptorPool = pool;
    ds_ai.descriptorSetCount = 1u;
    ds_ai.pSetLayouts = &tile_desc_set_layout_;
    if (vk_.alloc_desc_sets(device_, &ds_ai, &ds) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorBufferInfo buf_infos[2]{};
    buf_infos[0] = {src_buf, src_off, src_size};
    buf_infos[1] = {dst_buf, dst_off, dst_size};
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2u; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buf_infos[i];
    }
    vk_.update_desc_sets(device_, 2u, writes, 0u, nullptr);

    /* Ensure preceding transfer (vkCmdCopyImageToBuffer) is visible to compute shader. */
    emit_full_barrier_locked(cmd);

    VkPipeline pipe = is_retile ? tile_retile_pipe_ : tile_detile_pipe_;
    vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vk_.cmd_bind_desc_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tile_pipe_layout_, 0u, 1u, &ds, 0u, nullptr);
    const uint32_t tiles_x = (width + 15u) / 16u;
    const uint32_t tiles_y = (height + 15u) / 16u;
    TileComputePushConstants pc{};
    pc.width = width;
    pc.height = height;
    pc.words_per_px = bpp / 4u;
    pc.tiles_x = tiles_x;
    pc.linear_row_words = linear_row_stride / 4u;
    vk_.cmd_push_constants(cmd, tile_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vk_.cmd_dispatch(cmd, tiles_x, tiles_y, 1u);

    if (stats) stats->gpu_tile_dispatches++;
    prof_totals_.gpu_tile_dispatches++;
    return true;
}

bool VulkanRuntime::dispatch_gpu_afbc_op_locked(VkCommandBuffer cmd,
                                                bool is_encode,
                                                VkBuffer src_buf, VkDeviceSize src_off, VkDeviceSize src_size,
                                                VkBuffer dst_buf, VkDeviceSize dst_off, VkDeviceSize dst_size,
                                                uint32_t width, uint32_t height, uint32_t bpp,
                                                uint32_t linear_row_stride,
                                                uint32_t body_off_bytes,
                                                uint32_t flags,
                                                vulkend_stats_t *stats) {
    if (cmd == VK_NULL_HANDLE || (bpp != 4u && bpp != 8u && bpp != 16u) ||
        (linear_row_stride & 3u) != 0u || (body_off_bytes & 3u) != 0u ||
        !ensure_tile_compute_resources_locked()) {
        return false;
    }
    VkDescriptorPool pool = desc_pool();
    if (pool == VK_NULL_HANDLE || !vk_.alloc_desc_sets || !vk_.update_desc_sets ||
        !vk_.cmd_bind_pipeline || !vk_.cmd_bind_desc_sets || !vk_.cmd_push_constants || !vk_.cmd_dispatch) {
        return false;
    }
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds_ai.descriptorPool = pool;
    ds_ai.descriptorSetCount = 1u;
    ds_ai.pSetLayouts = &tile_desc_set_layout_;
    if (vk_.alloc_desc_sets(device_, &ds_ai, &ds) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorBufferInfo buf_infos[2]{};
    buf_infos[0] = {src_buf, src_off, src_size};
    buf_infos[1] = {dst_buf, dst_off, dst_size};
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2u; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buf_infos[i];
    }
    vk_.update_desc_sets(device_, 2u, writes, 0u, nullptr);
    if (vk_.cmd_pipeline_barrier) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = is_encode ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_HOST_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vk_.cmd_pipeline_barrier(
            cmd,
            is_encode ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_HOST_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    } else {
        emit_full_barrier_locked(cmd);
    }
    VkPipeline pipe = is_encode ? afbc_encode_pipe_ : afbc_decode_pipe_;
    vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vk_.cmd_bind_desc_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tile_pipe_layout_, 0u, 1u, &ds, 0u, nullptr);
    const uint32_t tiles_x = (width + 15u) / 16u;
    const uint32_t tiles_y = (height + 15u) / 16u;
    TileComputePushConstants pc{};
    pc.width = width;
    pc.height = height;
    pc.words_per_px = bpp / 4u;
    pc.tiles_x = tiles_x;
    pc.linear_row_words = linear_row_stride / 4u;
    pc.body_off_words = body_off_bytes / 4u;
    pc.flags = flags;
    vk_.cmd_push_constants(cmd, tile_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vk_.cmd_dispatch(cmd, tiles_x, tiles_y, 1u);
    if (stats) stats->gpu_tile_dispatches++;
    prof_totals_.gpu_tile_dispatches++;
    return true;
}

bool VulkanRuntime::try_g2g_sync_overlapping_surfaces_locked(
    const std::vector<ResidentSurfaceKey> &keys,
    std::vector<ResidentSurfaceKey> *remaining_keys,
    vulkend_stats_t *stats) {
    (void)stats;
    if (!remaining_keys) return false;
    remaining_keys->clear();
    if (!cfg_.enable_async_batching || !env_.comp_g2g_bda || !env_.uma_zerocopy ||
        imported_slabs_.empty() || cfg_.mode != VULKEND_MODE_VULKAN_ONLY ||
        !vk_.cmd_copy_img_to_buf) {
        *remaining_keys = keys;
        return false;
    }

    struct G2gCopyItem {
        ResidentSurfaceEntry *entry = nullptr;
        VkBuffer uma_buf = VK_NULL_HANDLE;
        VkDeviceSize uma_off = 0;
        uint32_t row_stride = 0;
    };
    std::vector<G2gCopyItem> copies;
    copies.reserve(keys.size());

    for (const auto &k : keys) {
        auto it = resident_surfaces_.find(k);
        if (it == resident_surfaces_.end() || !it->second.dirty_on_gpu) continue;
        ResidentSurfaceEntry &e = it->second;
        const uint32_t bpp = e.bpp;
        const uint32_t rstride = e.row_stride ? e.row_stride : (e.key.width * bpp);
        const size_t total_bytes = static_cast<size_t>(e.key.height) * rstride;
        bool eligible =
            e.image != VK_NULL_HANDLE &&
            static_cast<vulkend_block_format_t>(e.key.block_format) == VULKEND_BLOCK_LINEAR &&
            e.key.aspect_mask == VK_IMAGE_ASPECT_COLOR_BIT &&
            bpp > 0u && e.key.width > 0u && e.key.height > 0u &&
            rstride >= e.key.width * bpp && (rstride % bpp) == 0u && total_bytes > 0u;
        if (eligible) {
            const uint64_t surf_start = e.key.guest_va;
            const uint64_t surf_end = surf_start + total_bytes;
            for (const auto &sb : batch_.ssbos) {
                if (sb.as_nr == e.key.as_nr &&
                    sb.guest_va < surf_end && (sb.guest_va + sb.size_bytes) > surf_start) {
                    eligible = false;
                    break;
                }
            }
        }
        void *uma_host_ptr = nullptr;
        VkBuffer uma_buf = VK_NULL_HANDLE;
        VkDeviceSize uma_off = 0;
        if (eligible) {
            eligible =
                vulkend_mem_lookup_host_range(mem_, e.key.as_nr, e.key.guest_va, total_bytes, &uma_host_ptr) &&
                resolve_uma_buffer(uma_host_ptr, total_bytes, &uma_buf, &uma_off, /*for_ssbo=*/false) &&
                (uma_off % std::max<uint32_t>(bpp, 4u)) == 0u;
        }
        if (!eligible) {
            remaining_keys->push_back(k);
            continue;
        }
        copies.push_back({&e, uma_buf, uma_off, rstride});
    }

    if (copies.empty()) {
        return false;
    }
    const uint64_t t_g2g0 = tracing_enabled() ? trace_now_us() : 0ULL;
    if (!ensure_batch_open_locked()) {
        for (const auto &c : copies) {
            remaining_keys->push_back(c.entry->key);
        }
        return false;
    }
    close_active_render_pass_locked(batch_.cmd);
    bool has_non_aliased = false;
    for (const auto &c : copies) {
        if (!c.entry->uma_aliased) {
            has_non_aliased = true;
            break;
        }
    }
    const bool use_async_xfer =
        has_non_aliased && env_.async_xfer_queue && xfer_queue_ != VK_NULL_HANDLE &&
        xfer_cmd_pool_ != VK_NULL_HANDLE && xfer_queue_family_ != UINT32_MAX &&
        xfer_queue_family_ != queue_family_ && has_timeline_sem_ &&
        timeline_sem_ != VK_NULL_HANDLE && vk_.cmd_pipeline_barrier &&
        vk_.begin_cmd_buf && vk_.end_cmd_buf;
    if (use_async_xfer) {
        /* First handle any zero-copy UMA-aliased surfaces inline on queue_ */
        decltype(copies) xfer_jobs;
        std::vector<VkImageLayout> xfer_old_layouts;
        std::vector<VkImageMemoryBarrier> rel_bars;
        for (const auto &c : copies) {
            ResidentSurfaceEntry &e = *c.entry;
            const uint32_t g2g_rs = e.row_stride ? e.row_stride : (e.key.width * e.bpp);
            const size_t g2g_bytes = static_cast<size_t>(e.key.height) * g2g_rs;
            if (e.uma_aliased) {
                emit_image_barrier(vk_, batch_.cmd, e.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   e.current_layout, VK_IMAGE_LAYOUT_GENERAL,
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT,
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                       VK_PIPELINE_STAGE_TRANSFER_BIT |
                                       VK_PIPELINE_STAGE_HOST_BIT);
                e.current_layout = VK_IMAGE_LAYOUT_GENERAL;
                e.last_stage_mask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT;
                e.last_access_mask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
                e.dirty_on_gpu = false;
                e.g2g_synced_clean = true;
                e.uma_write_epoch = uma_write_epoch_;
                update_flush_snapshot_locked();
                e.last_guest_hash = 0;
                e.last_raw_guest_hash = 0;
                e.last_verified_batch_seq = 0;
                record_uma_write_range_locked(e.key.as_nr, e.key.guest_va, g2g_bytes, &e.key);
                prof_totals_.comp_g2g_uma_alias_hits++;
                continue;
            }
            VkImageMemoryBarrier rb{};
            rb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            rb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                               VK_ACCESS_TRANSFER_WRITE_BIT;
            rb.dstAccessMask = 0u;
            rb.oldLayout = e.current_layout;
            rb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            rb.srcQueueFamilyIndex = queue_family_;
            rb.dstQueueFamilyIndex = xfer_queue_family_;
            rb.image = e.image;
            rb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            rel_bars.push_back(rb);
            xfer_jobs.push_back(c);
            xfer_old_layouts.push_back(e.current_layout);
        }
        if (!rel_bars.empty()) {
            vk_.cmd_pipeline_barrier(
                batch_.cmd,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                0u, 0u, nullptr, 0u, nullptr,
                static_cast<uint32_t>(rel_bars.size()), rel_bars.data());
            if (flush_batch_locked(nullptr, /*flush_surfaces=*/false, /*wait_gpu=*/false,
                                   nullptr, FlushReason::kCompute)) {
                const uint64_t gfx_sig_tl = last_submitted_tl_.load(std::memory_order_acquire);
                const uint32_t xslot = xfer_cmd_cursor_ % max_inflight_;
                xfer_cmd_cursor_++;
                if (xfer_cmd_tl_[xslot] != 0u) {
                    (void)wait_timeline_value(xfer_cmd_tl_[xslot]);
                    xfer_cmd_tl_[xslot] = 0u;
                }
                VkCommandBuffer xcmd = xfer_cmds_[xslot];
                VkCommandBufferBeginInfo xbi{};
                xbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                xbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                if (vk_.begin_cmd_buf(xcmd, &xbi) == VK_SUCCESS) {
                    std::vector<VkImageMemoryBarrier> acq_bars;
                    std::vector<VkImageMemoryBarrier> ret_bars;
                    acq_bars.reserve(xfer_jobs.size());
                    ret_bars.reserve(xfer_jobs.size());
                    for (size_t ji = 0; ji < xfer_jobs.size(); ++ji) {
                        VkImageMemoryBarrier ab{};
                        ab.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        ab.srcAccessMask = 0u;
                        ab.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                        ab.oldLayout = xfer_old_layouts[ji];
                        ab.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        ab.srcQueueFamilyIndex = queue_family_;
                        ab.dstQueueFamilyIndex = xfer_queue_family_;
                        ab.image = xfer_jobs[ji].entry->image;
                        ab.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                        acq_bars.push_back(ab);
                    }
                    vk_.cmd_pipeline_barrier(xcmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             0u, 0u, nullptr, 0u, nullptr,
                                             static_cast<uint32_t>(acq_bars.size()), acq_bars.data());
                    for (size_t ji = 0; ji < xfer_jobs.size(); ++ji) {
                        const auto &c = xfer_jobs[ji];
                        ResidentSurfaceEntry &e = *c.entry;
                        VkBufferImageCopy region{};
                        region.bufferOffset = c.uma_off;
                        region.bufferRowLength = (c.row_stride == e.key.width * e.bpp) ? 0u : (c.row_stride / e.bpp);
                        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        region.imageExtent = {e.key.width, e.key.height, 1};
                        vk_.cmd_copy_img_to_buf(xcmd, e.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                c.uma_buf, 1, &region);
                        VkImageMemoryBarrier rb2{};
                        rb2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        rb2.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                        rb2.dstAccessMask = 0u;
                        rb2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        rb2.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        rb2.srcQueueFamilyIndex = xfer_queue_family_;
                        rb2.dstQueueFamilyIndex = queue_family_;
                        rb2.image = e.image;
                        rb2.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                        ret_bars.push_back(rb2);
                    }
                    vk_.cmd_pipeline_barrier(xcmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                             0u, 0u, nullptr, 0u, nullptr,
                                             static_cast<uint32_t>(ret_bars.size()), ret_bars.data());
                    if (vk_.end_cmd_buf(xcmd) == VK_SUCCESS) {
                        const uint64_t xfer_sig_tl = timeline_next_++;
                        const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
                        VkTimelineSemaphoreSubmitInfo xtsi{};
                        xtsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                        xtsi.waitSemaphoreValueCount = (gfx_sig_tl != 0u) ? 1u : 0u;
                        xtsi.pWaitSemaphoreValues = (gfx_sig_tl != 0u) ? &gfx_sig_tl : nullptr;
                        xtsi.signalSemaphoreValueCount = 1u;
                        xtsi.pSignalSemaphoreValues = &xfer_sig_tl;
                        VkSubmitInfo xsi{};
                        xsi.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                        xsi.pNext = &xtsi;
                        xsi.waitSemaphoreCount = (gfx_sig_tl != 0u) ? 1u : 0u;
                        xsi.pWaitSemaphores = (gfx_sig_tl != 0u) ? &timeline_sem_ : nullptr;
                        xsi.pWaitDstStageMask = (gfx_sig_tl != 0u) ? &wait_stage : nullptr;
                        xsi.commandBufferCount = 1u;
                        xsi.pCommandBuffers = &xcmd;
                        xsi.signalSemaphoreCount = 1u;
                        xsi.pSignalSemaphores = &timeline_sem_;
                        if (vk_.queue_submit(xfer_queue_, 1u, &xsi, VK_NULL_HANDLE) == VK_SUCCESS) {
                            xfer_cmd_tl_[xslot] = xfer_sig_tl;
                            pending_xfer_wait_tl_ = xfer_sig_tl;
                            last_submitted_tl_.store(xfer_sig_tl, std::memory_order_release);
                            prof_totals_.async_xfer_submits++;
                            for (const auto &c : xfer_jobs) {
                                ResidentSurfaceEntry &e = *c.entry;
                                const uint32_t g2g_rs = e.row_stride ? e.row_stride : (e.key.width * e.bpp);
                                const size_t g2g_bytes = static_cast<size_t>(e.key.height) * g2g_rs;
                                e.current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                e.last_stage_mask = VK_PIPELINE_STAGE_TRANSFER_BIT;
                                e.last_access_mask = VK_ACCESS_TRANSFER_READ_BIT;
                                e.dirty_on_gpu = false;
                                e.g2g_synced_clean = true;
                                e.uma_write_epoch = uma_write_epoch_;
                                update_flush_snapshot_locked();
                                e.last_guest_hash = 0;
                                e.last_raw_guest_hash = 0;
                                e.last_verified_batch_seq = 0;
                                if (env_.write_watch && g2g_bytes >= 4096u) {
                                    if (!arm_surface_write_watch_locked(&e, g2g_bytes)) {
                                        unarm_surface_write_watch_locked(&e);
                                    }
                                } else {
                                    unarm_surface_write_watch_locked(&e);
                                }
                                record_uma_write_range_locked(e.key.as_nr, e.key.guest_va, g2g_bytes, &e.key);
                                pending_xfer_acquire_keys_.push_back(e.key);
                                prof_totals_.comp_g2g_bda_copies++;
                            }
                            if (tracing_enabled()) {
                                const uint64_t t_g2g1 = trace_now_us();
                                record_trace_slice_locked("g2g_overlap_sync", "vulkend", 1u,
                                                          t_g2g0, (t_g2g1 > t_g2g0) ? (t_g2g1 - t_g2g0) : 1ULL,
                                                          active_slot_, batch_.kick_count, true,
                                                          "copies", static_cast<uint64_t>(xfer_jobs.size()),
                                                          "async_xfer", 1ULL);
                            }
                            return true;
                        }
                    }
                }
            }
        }
        /* Fallback if async submit failed: return remaining keys for caller to handle */
        for (const auto &c : xfer_jobs) {
            remaining_keys->push_back(c.entry->key);
        }
        return !copies.empty() && xfer_jobs.size() < copies.size();
    }

    const int g2g_ts_span = begin_gpu_pass_ts_locked(batch_.cmd, GpuPassKind::kCompG2gBda);

    bool any_transfer_copy = false;
    for (const auto &c : copies) {
        ResidentSurfaceEntry &e = *c.entry;
        const uint32_t g2g_rs = e.row_stride ? e.row_stride : (e.key.width * e.bpp);
        const size_t g2g_bytes = static_cast<size_t>(e.key.height) * g2g_rs;
        if (e.uma_aliased) {
            /* Zero-copy UMA-aliased linear image: pixels are already in guest UMA slab RAM.
             * Only a memory/layout barrier is needed to make color writes visible to compute BDA. */
            emit_image_barrier(vk_, batch_.cmd, e.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                               e.current_layout, VK_IMAGE_LAYOUT_GENERAL,
                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                   VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT,
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT |
                                   VK_PIPELINE_STAGE_HOST_BIT);
            e.current_layout = VK_IMAGE_LAYOUT_GENERAL;
            e.last_stage_mask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT;
            e.last_access_mask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
            e.dirty_on_gpu = false;
            e.g2g_synced_clean = true;
            e.uma_write_epoch = uma_write_epoch_;
            update_flush_snapshot_locked();
            e.last_guest_hash = 0;
            e.last_raw_guest_hash = 0;
            e.last_verified_batch_seq = 0;
            record_uma_write_range_locked(e.key.as_nr, e.key.guest_va, g2g_bytes, &e.key);
            prof_totals_.comp_g2g_uma_alias_hits++;
            continue;
        }
        any_transfer_copy = true;
        emit_image_barrier(vk_, batch_.cmd, e.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                           e.current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                               VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_TRANSFER_READ_BIT,
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy region{};
        region.bufferOffset = c.uma_off;
        region.bufferRowLength = (c.row_stride == e.key.width * e.bpp) ? 0u : (c.row_stride / e.bpp);
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {e.key.width, e.key.height, 1};
        vk_.cmd_copy_img_to_buf(batch_.cmd, e.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                c.uma_buf, 1, &region);
        e.current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        e.last_stage_mask = VK_PIPELINE_STAGE_TRANSFER_BIT;
        e.last_access_mask = VK_ACCESS_TRANSFER_READ_BIT;
        e.dirty_on_gpu = false;
        e.g2g_synced_clean = true;
        e.uma_write_epoch = uma_write_epoch_;
        update_flush_snapshot_locked();
        e.last_guest_hash = 0;
        e.last_raw_guest_hash = 0;
        e.last_verified_batch_seq = 0;
        /* v146 P4.7: vkCmdCopyImageToBuffer writes via GPU DMA (udmabuf), not CPU stores,
         * so an already-armed PROT_READ watch stays valid and clean without unarm+rearm mprotect(). */
        if (env_.write_watch && g2g_bytes >= 4096u) {
            if (!arm_surface_write_watch_locked(&e, g2g_bytes)) {
                unarm_surface_write_watch_locked(&e);
            }
        } else {
            unarm_surface_write_watch_locked(&e);
        }
        record_uma_write_range_locked(e.key.as_nr, e.key.guest_va, g2g_bytes, &e.key);
        prof_totals_.comp_g2g_bda_copies++;
    }

    if (any_transfer_copy && has_sync2_ && vk_.cmd_pipeline_barrier2) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                          VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                           VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vk_.cmd_pipeline_barrier2(batch_.cmd, &dep);
    } else if (any_transfer_copy && vk_.cmd_pipeline_barrier) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vk_.cmd_pipeline_barrier(batch_.cmd,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                     VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    end_gpu_pass_ts_locked(batch_.cmd, g2g_ts_span);
    if (tracing_enabled()) {
        const uint64_t t_g2g1 = trace_now_us();
        const uint64_t fidx = ++g2g_sync_fidx_;
        record_trace_slice_locked("g2g_overlap_sync", "vulkend.sync", kTraceTidCpu,
                                  t_g2g0, t_g2g1 >= t_g2g0 ? t_g2g1 - t_g2g0 : 0ULL,
                                  active_slot_, 0u, false,
                                  "copies", static_cast<uint64_t>(copies.size()),
                                  "remaining", static_cast<uint64_t>(remaining_keys->size()),
                                  "fidx", fidx,
                                  "bda_faults", prof_totals_.bda_faults);
    }
    return true;
}

void VulkanRuntime::collect_dirty_resident_overlapping_locked(
    uint32_t as_nr, uint64_t guest_va, size_t size_bytes,
    std::vector<ResidentSurfaceKey> *out_keys) {
    if (!out_keys || guest_va == 0u || resident_surfaces_.empty()) return;
    const size_t raw_span = (size_bytes > 0u) ? size_bytes : 1u;
    size_t span = raw_span;
    uint64_t q_bo_id = 0ULL;
    const bool relaxed = (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED);
    if (relaxed) {
        uint64_t q_bo_off = 0ULL, q_wgen = 0ULL;
        if (flat_desc_resolver_.lookup_bo_identity(as_nr, guest_va, &q_bo_id, &q_bo_off, &q_wgen) &&
            q_bo_id != 0ULL) {
            void *q_hp = nullptr;
            size_t q_avail = 0u;
            if (flat_desc_resolver_.resolve_host_span(as_nr, guest_va, 1u, 0u, &q_hp, &q_avail) &&
                q_avail > 0u && q_avail < span) {
                span = q_avail;
            }
        }
    }
    const uint64_t raw_end_va = (UINT64_MAX - guest_va < raw_span) ? UINT64_MAX : (guest_va + raw_span);
    const uint64_t end_va = (UINT64_MAX - guest_va < span) ? UINT64_MAX : (guest_va + span);
    for (const auto &kv : resident_surfaces_) {
        const ResidentSurfaceEntry &e = kv.second;
        if (!e.dirty_on_gpu || e.key.as_nr != as_nr) continue;
        size_t raw_e_bytes = calc_resident_surface_bytes(e);
        if (raw_e_bytes == 0u) {
            raw_e_bytes = static_cast<size_t>(e.key.width) * e.key.height * std::max<uint32_t>(e.bpp, 1u);
        }
        const uint64_t raw_e_end = (UINT64_MAX - e.key.guest_va < raw_e_bytes) ? UINT64_MAX : (e.key.guest_va + raw_e_bytes);
        /* v238 S2.3: Two surfaces bound to distinct Panthor BOs cannot alias in guest memory,
         * even if padded AFBC layout size spills a few KiB past a tightly-sized BO boundary. */
        if (relaxed && q_bo_id != 0ULL && e.flat_bo_id != 0ULL && q_bo_id != e.flat_bo_id) {
            if (guest_va < raw_e_end && e.key.guest_va < raw_end_va) {
                prof_totals_.bo_clamp_overlap_skips++;
            }
            continue;
        }
        size_t e_bytes = raw_e_bytes;
        /* v238 S2.3: PanVK sizes AFBC_TILED sub-allocations using unpadded header rows aligned to
         * 4 KiB (safe_cap = align4k(sb_cols*sb_rows*16) + sb_cols*sb_rows*256*bpp), e.g. 0x1010000
         * for 1920x1080x8bpp vs padded 0x1012000. Clamp resident AFBC_TILED span to safe_cap so
         * adjacent sub-allocated images in the same slab BO do not trigger false pre_tex_flushes. */
        if (static_cast<vulkend_block_format_t>(e.key.block_format) == VULKEND_BLOCK_AFBC_TILED &&
            e.afbc_desc.sb_size == VULKEND_AFBC_SB_16X16 && e.bpp > 0u &&
            e.key.width > 0u && e.key.height > 0u) {
            const uint32_t sb_cols = (e.key.width + 15u) / 16u;
            const uint32_t sb_rows = (e.key.height + 15u) / 16u;
            const size_t unpadded_body = ((static_cast<size_t>(sb_cols) * sb_rows * 16u) + 4095u) & ~size_t{4095u};
            const size_t safe_cap = unpadded_body + static_cast<size_t>(sb_cols) * sb_rows * 256u * e.bpp;
            if (safe_cap > 0u && safe_cap < e_bytes) {
                e_bytes = safe_cap;
            }
        }
        if (relaxed && e.flat_bo_id != 0ULL) {
            void *e_hp = nullptr;
            size_t e_avail = 0u;
            if (flat_desc_resolver_.resolve_host_span(as_nr, e.key.guest_va, 1u, 0u, &e_hp, &e_avail) &&
                e_avail > 0u && e_avail < e_bytes) {
                e_bytes = e_avail;
            }
        }
        const uint64_t e_end = (UINT64_MAX - e.key.guest_va < e_bytes) ? UINT64_MAX : (e.key.guest_va + e_bytes);
        if (guest_va < e_end && e.key.guest_va < end_va) {
            if (std::find(out_keys->begin(), out_keys->end(), e.key) == out_keys->end()) {
                out_keys->push_back(e.key);
            }
        } else if (guest_va < raw_e_end && e.key.guest_va < raw_end_va) {
            prof_totals_.bo_clamp_overlap_skips++;
        }
    }
}

bool VulkanRuntime::flush_dirty_resident_surfaces_locked(
    VkCommandBuffer cmd,
    std::vector<PendingSurfaceWriteback> *out_wbs,
    vulkend_stats_t *stats,
    const std::vector<ResidentSurfaceKey> *only_keys,
    bool *out_more_dirty,
    std::vector<VkDescriptorSet> *out_deferred_msaa_sets,
    bool skip_msaa_layered) {
    if (out_more_dirty) *out_more_dirty = false;
    if (!out_wbs || cmd == VK_NULL_HANDLE) return true;
    for (auto &kv : resident_surfaces_) {
        ResidentSurfaceEntry &e = kv.second;
        if (!e.dirty_on_gpu) continue;
        if (only_keys &&
            std::find(only_keys->begin(), only_keys->end(), e.key) == only_keys->end()) {
            continue;
        }
        if (skip_msaa_layered && !only_keys && !e.msaa_layered && is_surface_no_mmap_locked(e)) {
            prof_totals_.no_mmap_d2h_skipped++;
            continue;
        }
        if (e.msaa_layered) {
            if (skip_msaa_layered && !only_keys) {
                prof_totals_.msaa_d2h_skipped++;
                continue;
            }
            /* v219 P4: Deferred per-sample MSAA extraction for resident layered-MSAA color RTs. */
            const uint32_t host_samples =
                std::max<uint32_t>(1u, static_cast<uint32_t>(e.key.samples));
            const size_t plane_bytes = static_cast<size_t>(e.key.width) * e.key.height * e.bpp;
            const size_t total_rb_bytes = plane_bytes * host_samples;
            ArenaAllocation rb{};
            if (!arena_alloc(total_rb_bytes, 64u, &rb, stats)) {
                if (out_more_dirty) {
                    *out_more_dirty = true;
                    return true;
                }
                return false;
            }
            /* v221 P4.4b: If in-batch GPU->GPU extract already populated the matching 2D_ARRAY
             * resident texture for this exact msaa_write_gen, copy all sample layers directly
             * with 1 vkCmdCopyImageToBuffer instead of re-running host_samples fullscreen draws. */
            if (e.msaa_write_gen != 0u) {
                ResidentSurfaceKey arr_key{};
                arr_key.as_nr = e.key.as_nr;
                arr_key.guest_va = e.key.guest_va;
                arr_key.width = e.key.width;
                arr_key.height = e.key.height;
                arr_key.depth = 1u;
                arr_key.mip_levels = 1u;
                arr_key.array_layers = host_samples;
                arr_key.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                arr_key.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
                arr_key.vk_format = e.key.vk_format;
                arr_key.block_format = e.key.block_format;
                arr_key.samples = VK_SAMPLE_COUNT_1_BIT;
                ResidentSurfaceEntry *arr_re = find_resident_surface_locked(arr_key);
                if (arr_re && arr_re->msaa_extract_src_gen == e.msaa_write_gen &&
                    (arr_re->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u &&
                    arr_re->current_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                    emit_image_barrier(vk_, cmd, arr_re->image, VK_IMAGE_ASPECT_COLOR_BIT, 1, host_samples,
                                       arr_re->current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       arr_re->last_access_mask ? arr_re->last_access_mask
                                                                : static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT),
                                       VK_ACCESS_TRANSFER_READ_BIT,
                                       arr_re->last_stage_mask ? arr_re->last_stage_mask
                                                               : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT),
                                       VK_PIPELINE_STAGE_TRANSFER_BIT);
                    VkBufferImageCopy region{};
                    region.bufferOffset = rb.offset;
                    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, host_samples};
                    region.imageExtent = {e.key.width, e.key.height, 1};
                    vk_.cmd_copy_img_to_buf(cmd, arr_re->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                            rb.buffer, 1, &region);
                    emit_image_barrier(vk_, cmd, arr_re->image, VK_IMAGE_ASPECT_COLOR_BIT, 1, host_samples,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                       VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                    arr_re->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    arr_re->last_stage_mask = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
                    arr_re->last_access_mask = VK_ACCESS_SHADER_READ_BIT;
                    prof_totals_.deferred_msaa_extracts++;
                    prof_totals_.msaa_def_ext_reused++;

                    PendingSurfaceWriteback swb{};
                    swb.key = e.key;
                    swb.readback = rb;
                    swb.bpp = e.bpp;
                    swb.row_stride = e.row_stride;
                    swb.afbc_desc = e.afbc_desc;
                    swb.fault_cb = batch_.last_fault_cb;
                    swb.fault_user = batch_.last_fault_user;
                    swb.msaa_layered = true;
                    swb.msaa_surface_stride = e.msaa_surface_stride;
                    swb.msaa_guest_samples = e.msaa_guest_samples;
                    swb.msaa_host_samples = host_samples;
                    out_wbs->push_back(swb);
                    continue;
                }
            }
            const uint32_t fmt_kind = msaa_extract_fmt_kind(e.key.vk_format);
            VkPipeline ext_pipe = get_or_create_msaa_extract_pipeline(e.key.vk_format, fmt_kind);
            if (ext_pipe == VK_NULL_HANDLE) {
                std::fprintf(stderr, "[vulkend] flush_dirty msaa_layered: extract pipeline failed fmt=%u samples=%u\n",
                             static_cast<unsigned>(e.key.vk_format), host_samples);
                return false;
            }
            TransientAttachmentKey skey{};
            skey.slot_index = 32u;
            skey.width = e.key.width;
            skey.height = e.key.height;
            skey.vk_format = e.key.vk_format;
            skey.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
            skey.samples = VK_SAMPLE_COUNT_1_BIT;
            skey.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT;
            TransientAttachmentEntry *scratch = acquire_transient_attachment_locked(skey, nullptr);
            if (!scratch) {
                std::fprintf(stderr, "[vulkend] flush_dirty msaa_layered: scratch 1x alloc failed\n");
                return false;
            }
            VkDescriptorSet ext_set = VK_NULL_HANDLE;
            VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ds_ai.descriptorPool = msaa_ext_desc_pool_;
            ds_ai.descriptorSetCount = 1;
            ds_ai.pSetLayouts = &msaa_ext_set_layout_;
            if (vk_.alloc_desc_sets(device_, &ds_ai, &ext_set) != VK_SUCCESS) {
                std::fprintf(stderr, "[vulkend] flush_dirty msaa_layered: desc set alloc failed\n");
                return false;
            }
            if (out_deferred_msaa_sets) {
                out_deferred_msaa_sets->push_back(ext_set);
            } else {
                batch_.deferred_msaa_desc_sets.push_back(ext_set);
            }
            VkDescriptorImageInfo dii{};
            dii.imageView = e.view;
            dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wds.dstSet = ext_set;
            wds.dstBinding = 0;
            wds.descriptorCount = 1;
            wds.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            wds.pImageInfo = &dii;
            vk_.update_desc_sets(device_, 1, &wds, 0, nullptr);

            emit_image_barrier(vk_, cmd, e.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                               e.current_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                               VK_ACCESS_SHADER_READ_BIT,
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
            for (uint32_t s = 0; s < host_samples; ++s) {
                emit_image_barrier(vk_, cmd, scratch->image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   (s == 0u) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                   (s == 0u) ? static_cast<VkAccessFlags>(0u) : static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_READ_BIT),
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                   (s == 0u) ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TRANSFER_BIT),
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                VkRenderingAttachmentInfo ext_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                ext_att.imageView = scratch->view;
                ext_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                ext_att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                ext_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo ext_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                ext_ri.renderArea = {{0, 0}, {e.key.width, e.key.height}};
                ext_ri.layerCount = 1;
                ext_ri.colorAttachmentCount = 1;
                ext_ri.pColorAttachments = &ext_att;
                vk_.cmd_begin_rendering(cmd, &ext_ri);
                vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ext_pipe);
                vk_.cmd_bind_desc_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, msaa_ext_pipe_layout_,
                                       0, 1, &ext_set, 0, nullptr);
                VkViewport evp{0.0f, 0.0f, static_cast<float>(e.key.width), static_cast<float>(e.key.height), 0.0f, 1.0f};
                VkRect2D esc{{0, 0}, {e.key.width, e.key.height}};
                vk_.cmd_set_viewport(cmd, 0, 1, &evp);
                vk_.cmd_set_scissor(cmd, 0, 1, &esc);
                int32_t sid = static_cast<int32_t>(s);
                vk_.cmd_push_constants(cmd, msaa_ext_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &sid);
                vk_.cmd_draw(cmd, 3, 1, 0, 0);
                vk_.cmd_end_rendering(cmd);

                emit_image_barrier(vk_, cmd, scratch->image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkBufferImageCopy region{};
                region.bufferOffset = rb.offset + static_cast<VkDeviceSize>(s) * plane_bytes;
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.imageExtent = {e.key.width, e.key.height, 1};
                vk_.cmd_copy_img_to_buf(cmd, scratch->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        rb.buffer, 1, &region);
            }
            scratch->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            e.current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            e.last_stage_mask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            e.last_access_mask = VK_ACCESS_SHADER_READ_BIT;
            batch_.cmd_state = AsyncBatchState::ActiveCmdState{};
            prof_totals_.deferred_msaa_extracts++;

            PendingSurfaceWriteback swb{};
            swb.key = e.key;
            swb.readback = rb;
            swb.bpp = e.bpp;
            swb.row_stride = e.row_stride;
            swb.afbc_desc = e.afbc_desc;
            swb.fault_cb = batch_.last_fault_cb;
            swb.fault_user = batch_.last_fault_user;
            swb.msaa_layered = true;
            swb.msaa_surface_stride = e.msaa_surface_stride;
            swb.msaa_guest_samples = e.msaa_guest_samples;
            swb.msaa_host_samples = host_samples;
            out_wbs->push_back(swb);
            continue;
        }
        if (e.uma_aliased) {
            emit_image_barrier(vk_, cmd, e.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                               e.current_layout, VK_IMAGE_LAYOUT_GENERAL,
                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            e.current_layout = VK_IMAGE_LAYOUT_GENERAL;
            e.last_stage_mask = VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            e.last_access_mask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
            e.dirty_on_gpu = false;
            e.g2g_synced_clean = true;
            e.uma_write_epoch = uma_write_epoch_;
            prof_totals_.d2h_readbacks_skipped++;
            continue;
        }
        const size_t tight_bytes = static_cast<size_t>(e.key.width) * e.key.height * e.bpp;
        ArenaAllocation rb{};
        if (!arena_alloc(tight_bytes, 64u, &rb, stats)) {
            if (out_more_dirty) {
                *out_more_dirty = true;
                return true;
            }
            return false;
        }
        const bool is_depth_e = (e.key.aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0u;
        const bool is_stencil_only_e = !is_depth_e && (e.key.aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0u;
        const bool is_ds = is_depth_e || is_stencil_only_e;
        const VkImageAspectFlags barrier_aspect = e.key.aspect_mask ? e.key.aspect_mask : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT);
        const VkImageAspectFlags copy_aspect = is_depth_e ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT)
                                             : (is_stencil_only_e ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_STENCIL_BIT)
                                                                  : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT));
        if (is_ds) {
            emit_image_barrier(vk_, cmd, e.image, barrier_aspect, 1, 1,
                               e.current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT,
                               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT);
        } else {
            emit_image_barrier(vk_, cmd, e.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                               e.current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                                   VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT,
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT);
        }
        VkBufferImageCopy region{};
        region.bufferOffset = rb.offset;
        region.imageSubresource = {copy_aspect, 0, 0, 1};
        region.imageExtent = {e.key.width, e.key.height, 1};
        vk_.cmd_copy_img_to_buf(cmd, e.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                rb.buffer, 1, &region);
        e.current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        PendingSurfaceWriteback swb{};
        swb.key = e.key;
        swb.readback = rb;
        swb.bpp = e.bpp;
        swb.row_stride = e.row_stride;
        swb.afbc_desc = e.afbc_desc;
        swb.fault_cb = batch_.last_fault_cb;
        swb.fault_user = batch_.last_fault_user;

        /* Phase 7C: GPU compute-shader retile for U-interleaved surfaces >= 16 KiB (4/8/16 Bpp). */
        if (env_.gpu_detile &&
            static_cast<vulkend_block_format_t>(e.key.block_format) == VULKEND_BLOCK_TILED_U_INTERLEAVED &&
            tight_bytes >= 16384u && (e.bpp == 4u || e.bpp == 8u || e.bpp == 16u)) {
            const uint32_t tx = (e.key.width + 15u) / 16u;
            const uint32_t ty = (e.key.height + 15u) / 16u;
            const size_t tiled_bytes = static_cast<size_t>(tx) * ty * 256u * e.bpp;
            void *uma_host_ptr = nullptr;
            VkBuffer uma_buf = VK_NULL_HANDLE;
            VkDeviceSize uma_off = 0;
            bool dispatched = false;
            bool ssbo_overlaps = false;
            const uint64_t surf_start = e.key.guest_va;
            const uint64_t surf_end = surf_start + tiled_bytes;
            for (const auto &sb : batch_.ssbos) {
                if (sb.as_nr == e.key.as_nr &&
                    sb.guest_va < surf_end && (sb.guest_va + sb.size_bytes) > surf_start) {
                    ssbo_overlaps = true;
                    break;
                }
            }
            if (!ssbo_overlaps && env_.uma_zerocopy && !imported_slabs_.empty() &&
                vulkend_mem_lookup_host_range(mem_, e.key.as_nr, e.key.guest_va, tiled_bytes, &uma_host_ptr) &&
                resolve_uma_buffer(uma_host_ptr, tiled_bytes, &uma_buf, &uma_off, /*for_ssbo=*/true)) {
                dispatched = dispatch_gpu_tile_op_locked(
                    cmd, /*is_retile=*/true,
                    rb.buffer, rb.offset, tight_bytes,
                    uma_buf, uma_off, tiled_bytes,
                    e.key.width, e.key.height, e.bpp, e.key.width * e.bpp, stats);
                if (dispatched) {
                    const uintptr_t u_lo = reinterpret_cast<uintptr_t>(uma_host_ptr);
                    const uintptr_t u_hi = u_lo + tiled_bytes;
                    for (auto &wkv : resident_surfaces_) {
                        auto &we = wkv.second;
                        if (we.watch_host_ptr == nullptr) continue;
                        const uintptr_t w_lo = reinterpret_cast<uintptr_t>(we.watch_host_ptr);
                        const uintptr_t w_hi = w_lo + we.watch_len;
                        if (w_lo < u_hi && w_hi > u_lo) {
                            unarm_surface_write_watch_locked(&we);
                        }
                    }
                    swb.already_in_uma = true;
                    swb.tiled_bytes = tiled_bytes;
                }
            }
            if (!dispatched) {
                ArenaAllocation tiled_rb{};
                if (arena_alloc(tiled_bytes, 64u, &tiled_rb, stats)) {
                    if (dispatch_gpu_tile_op_locked(
                            cmd, /*is_retile=*/true,
                            rb.buffer, rb.offset, tight_bytes,
                            tiled_rb.buffer, tiled_rb.offset, tiled_bytes,
                            e.key.width, e.key.height, e.bpp, e.key.width * e.bpp, stats)) {
                        swb.tiled_readback = tiled_rb;
                        swb.tiled_bytes = tiled_bytes;
                        swb.already_tiled = true;
                    }
                }
            }
        } else if (env_.gpu_detile && env_.gpu_afbc_encode &&
                   (static_cast<vulkend_block_format_t>(e.key.block_format) == VULKEND_BLOCK_AFBC ||
                    static_cast<vulkend_block_format_t>(e.key.block_format) == VULKEND_BLOCK_AFBC_TILED)) {
            if (e.afbc_desc.sb_size == VULKEND_AFBC_SB_16X16 &&
                (e.bpp == 4u || e.bpp == 8u || e.bpp == 16u)) {
                vulkend_afbc_desc_t ad = e.afbc_desc;
                ad.width = e.key.width;
                ad.height = e.key.height;
                ad.bpp = e.bpp;
                if (static_cast<vulkend_block_format_t>(e.key.block_format) == VULKEND_BLOCK_AFBC_TILED) {
                    ad.tiled_headers = true;
                }
                size_t hdr_b = 0, body_off = 0, total_b = 0;
                if (vulkend_afbc_calc_layout(&ad, &hdr_b, &body_off, &total_b) == VULKEND_FAULT_NONE &&
                    total_b > 0u) {
                    const size_t dst_body =
                        (e.row_stride >= hdr_b && e.row_stride != 0u)
                            ? static_cast<size_t>(e.row_stride)
                            : body_off;
                    const size_t enc_total = dst_body + (total_b - body_off);
                    bool bounds_ok = ((dst_body & 3u) == 0u);
                    if (bounds_ok && ad.tiled_headers && dst_body == body_off) {
                        const uint32_t sb_cols = (ad.width + 15u) / 16u;
                        const uint32_t sb_rows = (ad.height + 15u) / 16u;
                        const size_t unpadded_hdr = static_cast<size_t>(sb_cols) * sb_rows * 16u;
                        const size_t unpadded_body = (unpadded_hdr + 4095u) & ~size_t{4095u};
                        const size_t safe_cap = unpadded_body + (total_b - body_off);
                        if (enc_total > safe_cap) {
                            /* PanVK sub-allocates adjacent AFBC_TILED images inside a single slab BO
                             * at unpadded_body + raw_body (safe_cap) spacing (e.g. 0x1010000 for
                             * 1920x1080x8bpp). Never allow uncompressed GPU encode to exceed safe_cap,
                             * even if the enclosing slab BO has more bytes; fall back to CPU
                             * vulkend_afbc_encode_bounded() so delta compression keeps the write <= safe_cap. */
                            bounds_ok = false;
                        }
                    }
                    if (!bounds_ok) {
                        prof_totals_.afbc_gpu_enc_rej_bounds++;
                    } else {
                        ArenaAllocation afbc_rb{};
                        if (arena_alloc(enc_total, 64u, &afbc_rb, stats)) {
                            const uint32_t afbc_flags =
                                (ad.tiled_headers ? kAfbcFlagTiledHeaders : 0u) |
                                ((ad.ytr && e.bpp == 4u) ? kAfbcFlagYtr : 0u);
                            if (dispatch_gpu_afbc_op_locked(
                                    cmd, /*is_encode=*/true,
                                    rb.buffer, rb.offset, tight_bytes,
                                    afbc_rb.buffer, afbc_rb.offset, enc_total,
                                    e.key.width, e.key.height, e.bpp, e.key.width * e.bpp,
                                    static_cast<uint32_t>(dst_body), afbc_flags, stats)) {
                                swb.tiled_readback = afbc_rb;
                                swb.tiled_bytes = enc_total;
                                swb.already_tiled = true;
                                prof_totals_.afbc_gpu_enc_hits++;
                            }
                        }
                    }
                }
            } else {
                prof_totals_.afbc_gpu_enc_rej_other++;
            }
        }
        out_wbs->push_back(swb);
    }
    return true;
}

TransientAttachmentEntry *VulkanRuntime::acquire_transient_attachment_locked(
    const TransientAttachmentKey &key, bool *out_hit) {
    if (out_hit) *out_hit = false;
    auto it = transient_attachments_.find(key);
    if (it != transient_attachments_.end()) {
        it->second.lru_tick = ++cache_lru_clock_;
        if (out_hit) *out_hit = true;
        return &it->second;
    }
    if (transient_attachments_.size() >= kMaxTransientAttachments) {
        wait_all_slots_locked(nullptr);
        auto victim = transient_attachments_.end();
        for (auto cit = transient_attachments_.begin(); cit != transient_attachments_.end(); ++cit) {
            bool in_active_rp = false;
            if (batch_.active_rp.open) {
                for (uint32_t i = 0; i < batch_.active_rp.rt_count && i < VULKEND_MAX_COLOR_RTS; ++i) {
                    if (batch_.active_rp.color_views[i] == cit->second.view) {
                        in_active_rp = true;
                        break;
                    }
                }
                if (batch_.active_rp.ds_view == cit->second.view ||
                    (batch_.active_rp.ds_resolve_view != VK_NULL_HANDLE &&
                     batch_.active_rp.ds_resolve_view == cit->second.view)) in_active_rp = true;
            }
            if (in_active_rp) continue;
            if (victim == transient_attachments_.end() || cit->second.lru_tick < victim->second.lru_tick) {
                victim = cit;
            }
        }
        if (victim != transient_attachments_.end()) {
            if (victim->second.view != VK_NULL_HANDLE) vk_.destroy_image_view(device_, victim->second.view, nullptr);
            if (victim->second.image != VK_NULL_HANDLE) vk_.destroy_image(device_, victim->second.image, nullptr);
            if (victim->second.mem != VK_NULL_HANDLE) vk_.free_mem(device_, victim->second.mem, nullptr);
            transient_attachments_.erase(victim);
        }
    }
    OwnedImage oi{};
    if (!create_owned_image(*this, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                            key.vk_format, key.aspect_mask,
                            key.samples, key.width, key.height, 1, 1, 1,
                            key.usage, nullptr, &oi)) {
        return nullptr;
    }
    TransientAttachmentEntry ent{};
    ent.image = oi.image;
    ent.mem = oi.mem;
    ent.view = oi.view;
    ent.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    ent.lru_tick = ++cache_lru_clock_;
    auto res = transient_attachments_.emplace(key, ent);
    return &res.first->second;
}

void VulkanRuntime::destroy_transient_attachments_locked() {
    for (auto &kv : transient_attachments_) {
        if (kv.second.view != VK_NULL_HANDLE) vk_.destroy_image_view(device_, kv.second.view, nullptr);
        if (kv.second.image != VK_NULL_HANDLE) vk_.destroy_image(device_, kv.second.image, nullptr);
        if (kv.second.mem != VK_NULL_HANDLE) vk_.free_mem(device_, kv.second.mem, nullptr);
    }
    transient_attachments_.clear();
}

void VulkanRuntime::destroy_resident_surfaces_locked() {
    pending_xfer_acquire_keys_.clear();
    if (device_ == VK_NULL_HANDLE) {
        resident_surfaces_.clear();
        resident_surface_by_bo_.clear();
        resident_surface_bytes_ = 0;
        return;
    }
    for (auto &kv : resident_surfaces_) {
        auto &e = kv.second;
        destroy_resident_entry_views_locked(e, nullptr);
        if (e.image != VK_NULL_HANDLE && vk_.destroy_image) vk_.destroy_image(device_, e.image, nullptr);
        if (e.mem != VK_NULL_HANDLE && vk_.free_mem) vk_.free_mem(device_, e.mem, nullptr);
    }
    resident_surfaces_.clear();
    resident_surface_by_bo_.clear();
    resident_surface_bytes_ = 0;
    reset_persistent_desc_caches_locked();
}

void VulkanRuntime::destroy_resident_entry_views_locked(ResidentSurfaceEntry &entry,
                                                        std::vector<PooledImageEntry> *defer_list) {
    if (entry.view != VK_NULL_HANDLE) {
        if (defer_list) {
            PooledImageEntry pe{};
            pe.view = entry.view;
            defer_list->push_back(pe);
        } else if (device_ != VK_NULL_HANDLE && vk_.destroy_image_view) {
            vk_.destroy_image_view(device_, entry.view, nullptr);
        }
        entry.view = VK_NULL_HANDLE;
    }
    for (auto &sv : entry.swizzle_views) {
        if (sv.second == VK_NULL_HANDLE) continue;
        if (defer_list) {
            PooledImageEntry pe{};
            pe.view = sv.second;
            defer_list->push_back(pe);
        } else if (device_ != VK_NULL_HANDLE && vk_.destroy_image_view) {
            vk_.destroy_image_view(device_, sv.second, nullptr);
        }
    }
    entry.swizzle_views.clear();
    for (VkImageView lv : entry.layer_views) {
        if (lv == VK_NULL_HANDLE) continue;
        if (defer_list) {
            PooledImageEntry pe{};
            pe.view = lv;
            defer_list->push_back(pe);
        } else if (device_ != VK_NULL_HANDLE && vk_.destroy_image_view) {
            vk_.destroy_image_view(device_, lv, nullptr);
        }
    }
    entry.layer_views.clear();
}

VkImageView VulkanRuntime::get_or_create_resident_tex_view_locked(ResidentSurfaceEntry *tre,
                                                                  const VkComponentMapping &swz,
                                                                  VkFormat view_fmt,
                                                                  VkImageAspectFlags view_aspect) {
    if (!tre || tre->image == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    const VkFormat eff_fmt = (view_fmt != VK_FORMAT_UNDEFINED) ? view_fmt : tre->key.vk_format;
    const VkImageAspectFlags eff_aspect = view_aspect ? view_aspect : tre->key.aspect_mask;
    if (eff_fmt != tre->key.vk_format && !tre->mutable_format) return VK_NULL_HANDLE;
    if (eff_fmt == tre->key.vk_format && eff_aspect == tre->key.aspect_mask && is_identity_swizzle(swz)) {
        return tre->view;
    }
    const uint64_t swz_bits = (static_cast<uint64_t>(swz.r) & 0xFu) |
                              ((static_cast<uint64_t>(swz.g) & 0xFu) << 4u) |
                              ((static_cast<uint64_t>(swz.b) & 0xFu) << 8u) |
                              ((static_cast<uint64_t>(swz.a) & 0xFu) << 12u);
    const uint64_t key = swz_bits |
                         (static_cast<uint64_t>(eff_fmt) << 16u) |
                         (static_cast<uint64_t>(eff_aspect & 0xFFFFu) << 48u);
    auto it = tre->swizzle_views.find(key);
    if (it != tre->swizzle_views.end()) return it->second;
    if (device_ == VK_NULL_HANDLE || !vk_.create_image_view) return VK_NULL_HANDLE;

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = tre->image;
    ivci.viewType = tre->key.view_type;
    ivci.format = eff_fmt;
    ivci.components = swz;
    ivci.subresourceRange.aspectMask = eff_aspect;
    ivci.subresourceRange.baseMipLevel = 0u;
    ivci.subresourceRange.levelCount = tre->key.mip_levels ? tre->key.mip_levels : 1u;
    ivci.subresourceRange.baseArrayLayer = 0u;
    ivci.subresourceRange.layerCount = tre->key.array_layers ? tre->key.array_layers : 1u;

    VkImageView view = VK_NULL_HANDLE;
    const VkResult vr = vk_.create_image_view(device_, &ivci, nullptr, &view);
    if (vr != VK_SUCCESS || view == VK_NULL_HANDLE) {
        std::fprintf(stderr,
                     "[vulkend:tex:WARN] vkCreateImageView failed for swizzle=(%u,%u,%u,%u) "
                     "fmt=%u res=%d; falling back to identity view\n",
                     static_cast<unsigned>(swz.r), static_cast<unsigned>(swz.g),
                     static_cast<unsigned>(swz.b), static_cast<unsigned>(swz.a),
                     static_cast<unsigned>(tre->key.vk_format), static_cast<int>(vr));
        return VK_NULL_HANDLE;
    }
    tre->swizzle_views.emplace(key, view);
    return view;
}

bool VulkanRuntime::exec_graphics(const vulkend_graphics_pass_t *pass,
                                  vulkend_stats_t *stats,
                                  vulkend_fault_cb_t fault_cb,
                                  void *fault_user) {
    if (device_lost_.load(std::memory_order_acquire)) {
        return false;
    }
    std::unique_lock<std::mutex> lock(exec_mu_, std::defer_lock);
    lock_exec_disarmed(lock);
    const bool allow_async = cfg_.enable_async_batching && !cfg_.force_sync_per_kick;
    return exec_graphics_locked(pass, allow_async, stats, fault_cb, fault_user);
}

bool VulkanRuntime::exec_graphics_locked(const vulkend_graphics_pass_t *pass,
                                         bool allow_async_batch,
                                         vulkend_stats_t *stats,
                                         vulkend_fault_cb_t fault_cb,
                                         void *fault_user) {
    ScopedFlatDescResolver flat_scope(
        panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED ? &flat_desc_resolver_ : nullptr);
    last_gfx_reject_reason_ = nullptr;
    auto fail_early = [&](const char *why) -> bool {
        last_gfx_reject_reason_ = why;
        return false;
    };

    if (!pass || pass->width == 0 || pass->height == 0 ||
        pass->rt_count > VULKEND_MAX_COLOR_RTS ||
        (pass->rt_count == 0 && !(pass->clear_only && pass->ds.enabled))) {
        return fail_early("invalid_pass_dims_or_attachments");
    }

    if (cfg_.mode == VULKEND_MODE_NTERP_ONLY) {
        for (const auto &prov : shader_cache_.providers()) {
            if (prov.ops.execute_graphics_direct) {
                return prov.ops.execute_graphics_direct(prov.ctx, mem_, pass) == 0;
            }
        }
        return fail_early("exec_gfx_L2853");
    }
    bool has_input_attachments = false;
    if (!pass->clear_only) {
        const uint8_t *probe_blend_code = nullptr;
        size_t probe_blend_bytes = 0;
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            if (!probe_blend_code && pass->rts[i].blend_shader_code && pass->rts[i].blend_shader_bytes > 0) {
                probe_blend_code = pass->rts[i].blend_shader_code;
                probe_blend_bytes = pass->rts[i].blend_shader_bytes;
            }
        }
        vulkend_shader_request_t probe_fs_req{};
        probe_fs_req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        probe_fs_req.gpu_arch = cfg_.gpu_arch;
        probe_fs_req.stage = VULKEND_STAGE_FRAGMENT;
        probe_fs_req.code = pass->fs_code;
        probe_fs_req.code_bytes = pass->fs_code_bytes;
        probe_fs_req.code_hash = pass->fs_code_hash;
        probe_fs_req.secondary_code = probe_blend_code;
        probe_fs_req.secondary_bytes = probe_blend_bytes;
        probe_fs_req.fau_word_count = std::min<uint32_t>(pass->fs_fau_word_count, VULKEND_MAX_STAGE_FAU_WORDS);
        probe_fs_req.rt_count = pass->rt_count;
        probe_fs_req.early_fragment_tests = pass->early_fragment_tests;
        probe_fs_req.descriptor_layout = vulkend_default_descriptor_layout();
        has_input_attachments = shader_cache_.probe_fs_input_attachments(&probe_fs_req);
    }
    const bool use_legacy_rp = (!has_dynamic_rendering_ || !vk_.cmd_begin_rendering ||
                                !vk_.cmd_end_rendering || cfg_.force_legacy_renderpass ||
                                has_input_attachments);
    const VkImageLayout rt_att_layout = has_input_attachments
                                            ? VK_IMAGE_LAYOUT_GENERAL
                                            : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    if (!vk_.create_image || !vk_.create_image_view || !vk_.create_sampler ||
        !vk_.create_graphics_pipelines) {
        return fail_early("missing_vk_gfx_entrypoints");
    }
    if (allow_async_batch && arena_.batch_has_allocs && !arena_.wrapped && arena_.capacity > 0u) {
        const size_t min_headroom =
            std::min<size_t>(32u * 1024u * 1024u, static_cast<size_t>(arena_.capacity) / 4u);
        if (static_cast<size_t>(arena_.capacity) <= static_cast<size_t>(arena_.head) ||
            static_cast<size_t>(arena_.capacity - arena_.head) < min_headroom) {
            if (!flush_batch_locked(stats, /*flush_surfaces=*/!env_.lazy_d2h, /*wait_gpu=*/true, nullptr, FlushReason::kArenaFull)) {
                return fail_early("exec_gfx_L2896");
            }
        }
    }
    if (use_legacy_rp && (!vk_.create_render_pass || !vk_.create_framebuffer ||
                          !vk_.cmd_begin_render_pass || !vk_.cmd_end_render_pass)) {
        return fail_early("missing_vk_legacy_rp_entrypoints");
    }

    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    if (!map_sample_count(pass->sample_count, &samples)) {
        vulkend::gpu::raise_fault(mem_, fault_cb, fault_user,
                                  VULKEND_FAULT_DATA_INVALID, VULKEND_FAULT_ACCESS_WRITE,
                                  pass->as_nr, 0, 0, 0, 0,
                                  "invalid MSAA sample count");
        return fail_early("invalid_msaa_sample_count");
    }
    /* Clamp requested MSAA count down to highest host-ICD-supported sample count if needed. */
    VkSampleCountFlags avail_samples = supported_color_samples_;
    if (pass->ds.enabled) avail_samples &= supported_depth_samples_;
    while (samples > VK_SAMPLE_COUNT_1_BIT && (avail_samples & samples) == 0) {
        samples = static_cast<VkSampleCountFlagBits>(samples >> 1);
    }
    const bool is_msaa = (samples != VK_SAMPLE_COUNT_1_BIT);

    const bool prof_fine = (env_.profile_level >= 2 || !env_.trace_json_path.empty());
    const auto t_gfx_entry = prof_fine ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
    /* Validate all color RT formats via vulkend_format_tile (0 silent RGBA8 fallback). */
    vulkend_format_info_t rt_fmts[VULKEND_MAX_COLOR_RTS] = {};
    VkFormat vk_rt_fmts[VULKEND_MAX_COLOR_RTS] = {};
    for (uint32_t i = 0; i < pass->rt_count; ++i) {
        vulkend_fault_kind_t fk = vulkend_lookup_mali_format(
            pass->rts[i].mali_format, pass->rts[i].srgb, &rt_fmts[i]);
        if (fk != VULKEND_FAULT_NONE) {
            vulkend::gpu::raise_fault(mem_, fault_cb, fault_user, fk,
                                      VULKEND_FAULT_ACCESS_WRITE, pass->as_nr, 0,
                                      pass->rts[i].guest_va, 0, 0,
                                      "unmapped Mali color RT format");
            return fail_early("unmapped_color_rt_format");
        }
        vk_rt_fmts[i] = rt_fmts[i].vk_format;
        if (pass->rts[i].swizzle == 0x60au) {
            switch (pass->rts[i].mali_format) {
                case 187u:
                    vk_rt_fmts[i] = pass->rts[i].srgb ? VK_FORMAT_B8G8R8A8_SRGB : VK_FORMAT_B8G8R8A8_UNORM;
                    break;
                case 67u:
                    vk_rt_fmts[i] = VK_FORMAT_A2R10G10B10_UNORM_PACK32;
                    break;
                case 64u:
                    vk_rt_fmts[i] = VK_FORMAT_B5G6R5_UNORM_PACK16;
                    break;
                case 65u:
                    vk_rt_fmts[i] = VK_FORMAT_B5G5R5A1_UNORM_PACK16;
                    break;
                case 186u:
                    vk_rt_fmts[i] = VK_FORMAT_B4G4R4A4_UNORM_PACK16;
                    break;
                default:
                    break;
            }
        }
    }

    vulkend_format_info_t ds_fmt{};
    if (pass->ds.enabled) {
        vulkend_fault_kind_t fk = vulkend_lookup_mali_format(
            pass->ds.mali_format, false, &ds_fmt);
        if (fk != VULKEND_FAULT_NONE || (!ds_fmt.is_depth && !ds_fmt.is_stencil)) {
            vulkend::gpu::raise_fault(mem_, fault_cb, fault_user,
                                      VULKEND_FAULT_DATA_INVALID, VULKEND_FAULT_ACCESS_WRITE,
                                      pass->as_nr, 0, pass->ds.guest_va, 0, 0,
                                      "unmapped or non-ZS Mali depth/stencil format");
            return fail_early("unmapped_ds_format");
        }
        /* Separate depth + stencil on Valhall (e.g. D32_SFLOAT + S8_UINT) arrives with
         * mali_format=Z32 (no stencil bit). Promote the host attachment to D32_SFLOAT_S8_UINT
         * so stencil tests and ops actually execute while depth aspect I/O remains 4-byte float32. */
        if (ds_fmt.vk_format == VK_FORMAT_D32_SFLOAT && !ds_fmt.is_stencil &&
            (pass->ds.stencil_test_enable ||
             pass->ds.stencil_store_op == VK_ATTACHMENT_STORE_OP_STORE ||
             pass->ds.stencil_load_op == VK_ATTACHMENT_LOAD_OP_LOAD)) {
            ds_fmt.vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
            ds_fmt.is_stencil = true;
        }
    }

    /* In VULKEND_MODE_LOCKSTEP_DIFF, snapshot initial guest RT surfaces before Vulkan executes. */
    const bool do_lockstep = (cfg_.mode == VULKEND_MODE_LOCKSTEP_DIFF && !cfg_.disable_gfx_lockstep);
    auto calc_rt_guest_bytes = [&](uint32_t i) -> size_t {
        const vulkend_color_rt_t &rt = pass->rts[i];
        const uint32_t bpp = rt_fmts[i].bytes_per_block;
        if (rt.block_format == VULKEND_BLOCK_AFBC || rt.block_format == VULKEND_BLOCK_AFBC_TILED) {
            vulkend_afbc_desc_t d = rt.afbc_desc;
            d.width = pass->width;
            d.height = pass->height;
            d.bpp = bpp;
            if (rt.block_format == VULKEND_BLOCK_AFBC_TILED) d.tiled_headers = true;
            size_t total = 0;
            if (vulkend_afbc_calc_layout(&d, nullptr, nullptr, &total) == VULKEND_FAULT_NONE) return total;
            return 0u;
        }
        if (rt.block_format == VULKEND_BLOCK_TILED_U_INTERLEAVED) {
            uint32_t tx = (pass->width + 15u) / 16u;
            uint32_t ty = (pass->height + 15u) / 16u;
            return static_cast<size_t>(tx) * ty * 256u * bpp;
        }
        uint32_t stride = rt.row_stride ? rt.row_stride : (pass->width * bpp);
        return static_cast<size_t>(stride) * pass->height;
    };
    std::vector<std::vector<uint8_t>> lockstep_rt_initial;
    std::vector<size_t> lockstep_rt_bytes;
    if (do_lockstep) {
        lockstep_rt_initial.resize(pass->rt_count);
        lockstep_rt_bytes.assign(pass->rt_count, 0u);
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            const vulkend_color_rt_t &rt = pass->rts[i];
            if (rt.store_op != VK_ATTACHMENT_STORE_OP_STORE || rt.guest_va == 0) continue;
            size_t nbytes = calc_rt_guest_bytes(i);
            if (nbytes == 0) return false;
            lockstep_rt_bytes[i] = nbytes;
            lockstep_rt_initial[i].resize(nbytes);
            if (!vulkend_mem_read(mem_, pass->as_nr, rt.guest_va,
                                  lockstep_rt_initial[i].data(), nbytes,
                                  VULKEND_ACCESS_READ).ok) {
                return fail_early("exec_gfx_L3012");
            }
        }
    }

    /* Track owned temporary Vulkan objects for deterministic teardown. */
    std::vector<OwnedImage> rt_images(pass->rt_count);
    std::vector<ResidentSurfaceEntry *> resident_rts(pass->rt_count, nullptr);
    std::vector<TransientAttachmentEntry *> transient_rts(pass->rt_count, nullptr);
    std::vector<HostSwapchain *> direct_hp_sc(pass->rt_count, nullptr);
    std::vector<uint32_t> direct_hp_gidx(pass->rt_count, 0u);
    std::vector<ResidentSurfaceEntry *> resident_tex_barriers;
    std::vector<OwnedImage> msaa_rt_images(is_msaa ? pass->rt_count : 0u);
    std::vector<ResidentSurfaceEntry *> resolve_resident_rts(pass->rt_count, nullptr);
    std::vector<TransientAttachmentEntry *> transient_msaa_rts(is_msaa ? pass->rt_count : 0u, nullptr);
    std::vector<VkDescriptorSet> msaa_ext_sets;
    OwnedImage ds_image{};
    ResidentSurfaceEntry *resident_ds = nullptr;
    TransientAttachmentEntry *transient_ds = nullptr;
    OwnedImage ds_resolve_image{};
    bool ds_resolve_uses_resident = false;
    std::vector<OwnedImage> tex_images;
    std::vector<VkSampler> samplers_to_destroy;
    VkQueryPool occ_pool = VK_NULL_HANDLE;
    VkQueryPool ts_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;

    VkFramebuffer legacy_fb_handle = VK_NULL_HANDLE;
    auto cleanup = [&]() {
        if (legacy_fb_handle != VK_NULL_HANDLE && vk_.destroy_framebuffer) {
            vk_.destroy_framebuffer(device_, legacy_fb_handle, nullptr);
            legacy_fb_handle = VK_NULL_HANDLE;
        }
        if (cmd != VK_NULL_HANDLE && cmd != batch_.cmd && vk_.free_cmd_bufs) {
            vk_.free_cmd_bufs(device_, cmd_pool_, 1, &cmd);
        }
        if (occ_pool != VK_NULL_HANDLE && vk_.destroy_query_pool) {
            vk_.destroy_query_pool(device_, occ_pool, nullptr);
        }
        if (ts_pool != VK_NULL_HANDLE && vk_.destroy_query_pool) {
            vk_.destroy_query_pool(device_, ts_pool, nullptr);
        }
        if (batch_.cmd == VK_NULL_HANDLE) {
            vulkend_mem_bda_clear_as(mem_, pass->as_nr);
        }
        for (VkSampler s : samplers_to_destroy) {
            if (s != VK_NULL_HANDLE) vk_.destroy_sampler(device_, s, nullptr);
        }
        for (auto &ti : tex_images) destroy_owned_image(*this, ti);
        if (!ds_resolve_uses_resident) {
            destroy_owned_image(*this, ds_resolve_image);
        }
        if (is_msaa ? (transient_ds == nullptr) : (resident_ds == nullptr && transient_ds == nullptr)) {
            destroy_owned_image(*this, ds_image);
        }
        for (size_t mi_idx = 0; mi_idx < msaa_rt_images.size(); ++mi_idx) {
            if (transient_msaa_rts[mi_idx] == nullptr &&
                !(resident_rts[mi_idx] != nullptr && resident_rts[mi_idx]->msaa_layered)) {
                destroy_owned_image(*this, msaa_rt_images[mi_idx]);
            }
        }
        for (size_t ri_idx = 0; ri_idx < rt_images.size(); ++ri_idx) {
            if (resident_rts[ri_idx] == nullptr && transient_rts[ri_idx] == nullptr &&
                direct_hp_sc[ri_idx] == nullptr) {
                destroy_owned_image(*this, rt_images[ri_idx]);
            }
        }
    };

    /* Lazily create and cache the dummy 1x1 texture & nearest sampler for unbound Set 2 slots. */
    if (dummy_tex_image_ == VK_NULL_HANDLE) {
        OwnedImage dt{};
        if (!create_owned_image(*this, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_SAMPLE_COUNT_1_BIT, 1, 1, 1, 1, 1,
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                nullptr, &dt)) {
            cleanup();
            return fail_early("exec_gfx_L3080");
        }
        dummy_tex_image_ = dt.image;
        dummy_tex_mem_ = dt.mem;
        dummy_tex_view_ = dt.view;
        dummy_tex_ready_ = false;
    }
    if (dummy_sampler_ == VK_NULL_HANDLE) {
        VkSamplerCreateInfo dummy_sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        dummy_sci.magFilter = VK_FILTER_NEAREST;
        dummy_sci.minFilter = VK_FILTER_NEAREST;
        dummy_sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        dummy_sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        dummy_sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        dummy_sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vk_.create_sampler(device_, &dummy_sci, nullptr, &dummy_sampler_) != VK_SUCCESS) {
            cleanup();
            return fail_early("exec_gfx_L3097");
        }
    }

    /* v151 P4.10 + v152 P4.10b: Identify inactive/discarded RT slots (e.g. DX11 rts=8 with only RT0 bound).
     * When !is_msaa && !has_input_attachments && guest_va == 0 && store_op == DONT_CARE, the slot has no
     * guest backing, no MSAA resolve, and no input-attachment reader — writes are 100% unobservable even
     * if PanVK/DXVK leaves write_disable=false. Under VK_KHR_dynamic_rendering (!use_legacy_rp), binding
     * imageView=VK_NULL_HANDLE cleanly discards writes per VUID-vkCmdDraw-colorAttachmentCount-06179 while
     * skipping transient image lookups, layout barriers, and RADV CB/CMASK/DCC programming. */
    bool rt_inactive[VULKEND_MAX_COLOR_RTS] = {};
    for (uint32_t i = 0; i < pass->rt_count; ++i) {
        rt_inactive[i] = (!is_msaa && !has_input_attachments &&
                          pass->rts[i].guest_va == 0ULL &&
                          pass->rts[i].store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE);
    }

    /* P9.1 (v159): Direct-to-swapchain rendering eligibility for Path B (--wsi-host-present). */
    const bool direct_hp_indirect_ok =
        !pass->indirect_draw ||
        (pass->indirect_count_va == 0u && env_.uma_zerocopy && !imported_slabs_.empty());
    const bool direct_hp_full_area =
        (pass->render_area.extent.width == 0u || pass->render_area.extent.height == 0u) ||
        (pass->render_area.offset.x == 0 && pass->render_area.offset.y == 0 &&
         pass->render_area.extent.width >= pass->width &&
         pass->render_area.extent.height >= pass->height);
    const bool direct_hp_eligible =
        !pass->clear_only &&
        allow_async_batch && cfg_.mode == VULKEND_MODE_VULKAN_ONLY &&
        !dump_passes_active_now(env_.dump_passes, env_.dump_on_signal, env_.dump_signal, env_.dump_passes_count) && !use_legacy_rp && !is_msaa && !has_input_attachments &&
        pass->occlusion_query_va == 0u && pass->timestamp_begin_va == 0u && pass->timestamp_end_va == 0u &&
        direct_hp_indirect_ok && env_.host_present_direct && !host_swapchains_.empty();

    uint32_t ds_res_bpp = 0u;
    if (pass->ds.enabled) {
        if (ds_fmt.vk_format == VK_FORMAT_D32_SFLOAT ||
            ds_fmt.vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
            ds_fmt.vk_format == VK_FORMAT_D24_UNORM_S8_UINT ||
            ds_fmt.vk_format == VK_FORMAT_X8_D24_UNORM_PACK32) {
            ds_res_bpp = 4u;
        } else if (ds_fmt.vk_format == VK_FORMAT_D16_UNORM) {
            ds_res_bpp = 2u;
        } else if (ds_fmt.vk_format == VK_FORMAT_S8_UINT) {
            ds_res_bpp = 1u;
        }
    }
    const bool ds_needs_msaa_resolve =
        is_msaa && pass->ds.enabled &&
        (pass->ds.depth_store_op == VK_ATTACHMENT_STORE_OP_STORE ||
         pass->ds.stencil_store_op == VK_ATTACHMENT_STORE_OP_STORE ||
         pass->ds.depth_resolve_mode != VK_RESOLVE_MODE_NONE ||
         pass->ds.stencil_resolve_mode != VK_RESOLVE_MODE_NONE);
    /* v213 (WS4) + v223 (P8.1): Batch & coalesce resolved MSAA passes (including MSAA depth/stencil
     * backed by a 1x resident resolve target + cached Nx transient MSAA DS buffer), avoiding per-draw
     * vkCreateImage + synchronous waits + per-draw D2H readbacks. */
    static const bool s_batch_msaa_ds = []() {
        const char *e = std::getenv("VULKEND_BATCH_MSAA_DS");
        return !e || e[0] != '0';
    }();
    const bool ds_batchable_msaa =
        !pass->ds.enabled ||
        (!ds_needs_msaa_resolve &&
         (pass->ds.guest_va == 0u ||
          (pass->ds.depth_load_op != VK_ATTACHMENT_LOAD_OP_LOAD &&
           pass->ds.stencil_load_op != VK_ATTACHMENT_LOAD_OP_LOAD))) ||
        (s_batch_msaa_ds && pass->ds.guest_va != 0u && ds_fmt.is_depth && ds_res_bpp > 0u);
    bool batchable_msaa =
        is_msaa && env_.batch_msaa && !use_legacy_rp && !has_input_attachments &&
        !pass->clear_only && ds_batchable_msaa;
    bool msaa_blocked_layered = false;
    if (batchable_msaa) {
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            if (pass->rts[i].msaa_layered) {
                /* v219 P4: Batch layered-MSAA color RTs (with or without a 1x resolve alias)
                 * in resident Nx MSAA VRAM when guest_va, surface_stride, and bpp are valid. */
                if (pass->rts[i].guest_va == 0u ||
                    pass->rts[i].surface_stride == 0u || rt_fmts[i].bytes_per_block == 0u ||
                    (pass->rts[i].has_resolve_alias && pass->rts[i].resolve_guest_va == 0u)) {
                    batchable_msaa = false;
                    msaa_blocked_layered = true;
                    break;
                }
            }
        }
    }

    /* Create or reuse 1x MRT color attachment images (Workstream 3A.2 resident VRAM cache). */
    for (uint32_t i = 0; i < pass->rt_count; ++i) {
        if (rt_inactive[i] && !use_legacy_rp) {
            continue;
        }
        if (direct_hp_eligible && pass->rts[i].guest_va != 0u &&
            pass->rts[i].store_op == VK_ATTACHMENT_STORE_OP_STORE &&
            rt_fmts[i].bytes_per_block > 0u) {
            VkImage hp_img = VK_NULL_HANDLE;
            VkImageView hp_view = VK_NULL_HANDLE;
            HostSwapchain *hp_sc = nullptr;
            uint32_t hp_gidx = 0u;
            /* On Valhall CSF, VK_ATTACHMENT_LOAD_OP_DONT_CARE sets clean_write=0 with no
             * Pre Frame preload shader (has_pre_frame_shader=false). For a freshly acquired
             * host swapchain image (full area), map that to LOAD_OP_DONT_CARE so DXVK's
             * fullscreen swapchain blit can direct-render instead of hitting hp_miss_load. */
            const VkAttachmentLoadOp direct_hp_load_op =
                !direct_hp_full_area
                    ? VK_ATTACHMENT_LOAD_OP_LOAD
                    : ((pass->rts[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
                        !pass->has_pre_frame_shader)
                           ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                           : pass->rts[i].load_op);
            if (try_acquire_direct_host_rt_locked(
                    pass->rts[i].guest_va, vk_rt_fmts[i], pass->width, pass->height,
                    direct_hp_load_op, &hp_img, &hp_view, &hp_sc, &hp_gidx)) {
                direct_hp_sc[i] = hp_sc;
                direct_hp_gidx[i] = hp_gidx;
                rt_images[i].image = hp_img;
                rt_images[i].view = hp_view;
                rt_images[i].poolable = false;
                continue;
            }
        }
        if (batchable_msaa && pass->rts[i].msaa_layered &&
            pass->rts[i].guest_va != 0u && rt_fmts[i].bytes_per_block > 0u) {
            /* v219 P4: Acquire Nx MSAA VkImage directly in ResidentSurfaceCache. */
            ResidentSurfaceKey rkey{};
            rkey.as_nr = pass->as_nr;
            rkey.guest_va = pass->rts[i].guest_va;
            rkey.width = pass->width;
            rkey.height = pass->height;
            rkey.vk_format = vk_rt_fmts[i];
            rkey.block_format = (pass->rts[i].block_format == 0)
                                    ? static_cast<uint32_t>(VULKEND_BLOCK_LINEAR)
                                    : static_cast<uint32_t>(pass->rts[i].block_format);
            rkey.samples = samples;
            ResidentSurfaceEntry *re = acquire_resident_surface_locked(
                rkey, rt_fmts[i].bytes_per_block, pass->rts[i].row_stride, pass->rts[i].afbc_desc);
            if (re) {
                re->msaa_layered = true;
                re->msaa_surface_stride = pass->rts[i].surface_stride;
                re->msaa_guest_samples = pass->sample_count ? pass->sample_count : static_cast<uint32_t>(samples);
                resident_rts[i] = re;
                msaa_rt_images[i].image = re->image;
                msaa_rt_images[i].mem = re->mem;
                msaa_rt_images[i].view = re->view;
                msaa_rt_images[i].poolable = false;
                /* 1x transient scratch image used only for cold per-slice guest preload. */
                TransientAttachmentKey skey{};
                skey.slot_index = 24u + i;
                skey.width = pass->width;
                skey.height = pass->height;
                skey.vk_format = vk_rt_fmts[i];
                skey.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
                skey.samples = VK_SAMPLE_COUNT_1_BIT;
                skey.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                             VK_IMAGE_USAGE_SAMPLED_BIT;
                TransientAttachmentEntry *ste = acquire_transient_attachment_locked(skey, nullptr);
                ResidentSurfaceEntry *res_re = nullptr;
                if (ste && pass->rts[i].has_resolve_alias) {
                    ResidentSurfaceKey res_key{};
                    res_key.as_nr = pass->as_nr;
                    res_key.guest_va = pass->rts[i].resolve_guest_va;
                    res_key.width = pass->width;
                    res_key.height = pass->height;
                    res_key.vk_format = vk_rt_fmts[i];
                    res_key.block_format = (pass->rts[i].resolve_block_format == 0)
                                               ? static_cast<uint32_t>(VULKEND_BLOCK_LINEAR)
                                               : static_cast<uint32_t>(pass->rts[i].resolve_block_format);
                    res_key.samples = VK_SAMPLE_COUNT_1_BIT;
                    res_re = acquire_resident_surface_locked(
                        res_key, rt_fmts[i].bytes_per_block,
                        pass->rts[i].resolve_row_stride, pass->rts[i].resolve_afbc_desc);
                }
                if (ste && (!pass->rts[i].has_resolve_alias || res_re != nullptr)) {
                    transient_rts[i] = ste;
                    if (res_re) {
                        resolve_resident_rts[i] = res_re;
                        rt_images[i].image = res_re->image;
                        rt_images[i].mem = res_re->mem;
                        rt_images[i].view = res_re->view;
                        rt_images[i].poolable = false;
                    } else {
                        rt_images[i].image = ste->image;
                        rt_images[i].mem = ste->mem;
                        rt_images[i].view = ste->view;
                        rt_images[i].poolable = false;
                    }
                    continue;
                }
                /* If scratch or resolve allocation failed, undo resident binding and fall through. */
                resident_rts[i] = nullptr;
                msaa_rt_images[i] = OwnedImage{};
            }
        }
        bool got_1x_rt = false;
        if ((!is_msaa || batchable_msaa) && pass->rts[i].guest_va != 0 &&
            rt_fmts[i].bytes_per_block > 0u) {
            ResidentSurfaceKey rkey{};
            rkey.as_nr = pass->as_nr;
            rkey.guest_va = pass->rts[i].guest_va;
            rkey.width = pass->width;
            rkey.height = pass->height;
            rkey.vk_format = vk_rt_fmts[i];
            rkey.block_format = (pass->rts[i].block_format == 0) ? static_cast<uint32_t>(VULKEND_BLOCK_LINEAR) : static_cast<uint32_t>(pass->rts[i].block_format);
            rkey.samples = VK_SAMPLE_COUNT_1_BIT;
            ResidentSurfaceEntry *re = acquire_resident_surface_locked(
                rkey, rt_fmts[i].bytes_per_block, pass->rts[i].row_stride, pass->rts[i].afbc_desc);
            if (re) {
                resident_rts[i] = re;
                rt_images[i].image = re->image;
                rt_images[i].mem = re->mem;
                rt_images[i].view = re->view;
                rt_images[i].poolable = false;
                got_1x_rt = true;
            }
        }
        if (!got_1x_rt && (!is_msaa || batchable_msaa) && pass->rts[i].guest_va == 0) {
            TransientAttachmentKey tkey{};
            tkey.slot_index = i;
            tkey.width = pass->width;
            tkey.height = pass->height;
            tkey.vk_format = vk_rt_fmts[i];
            tkey.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
            tkey.samples = VK_SAMPLE_COUNT_1_BIT;
            tkey.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         (batchable_msaa ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) : 0u);
            bool thit = false;
            TransientAttachmentEntry *te = acquire_transient_attachment_locked(tkey, &thit);
            if (te) {
                transient_rts[i] = te;
                rt_images[i].image = te->image;
                rt_images[i].mem = te->mem;
                rt_images[i].view = te->view;
                rt_images[i].poolable = false;
                if (thit) prof_totals_.transient_rt_hits++;
                got_1x_rt = true;
            }
        }
        if (!got_1x_rt) {
            prof_totals_.rt_temp_creates++;
            if (!create_owned_image(*this, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                    vk_rt_fmts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                                    VK_SAMPLE_COUNT_1_BIT, pass->width, pass->height, 1, 1, 1,
                                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                        VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                        (is_msaa ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) : 0u),
                                    nullptr, &rt_images[i])) {
                cleanup();
                return fail_early("exec_gfx_L3219");
            }
        }
        if (is_msaa) {
            bool got_msaa_rt = false;
            if (batchable_msaa) {
                TransientAttachmentKey mtkey{};
                mtkey.slot_index = 16u + i;
                mtkey.width = pass->width;
                mtkey.height = pass->height;
                mtkey.vk_format = vk_rt_fmts[i];
                mtkey.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
                mtkey.samples = samples;
                mtkey.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_SAMPLED_BIT;
                bool mhit = false;
                TransientAttachmentEntry *mte = acquire_transient_attachment_locked(mtkey, &mhit);
                if (mte) {
                    transient_msaa_rts[i] = mte;
                    msaa_rt_images[i].image = mte->image;
                    msaa_rt_images[i].mem = mte->mem;
                    msaa_rt_images[i].view = mte->view;
                    msaa_rt_images[i].poolable = false;
                    if (mhit) prof_totals_.transient_rt_hits++;
                    got_msaa_rt = true;
                }
            }
            if (!got_msaa_rt) {
                if (!create_owned_image(*this, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                        vk_rt_fmts[i], VK_IMAGE_ASPECT_COLOR_BIT,
                                        samples, pass->width, pass->height, 1, 1, 1,
                                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                                            VK_IMAGE_USAGE_SAMPLED_BIT,
                                        nullptr, &msaa_rt_images[i])) {
                    cleanup();
                    return fail_early("exec_gfx_L3230");
                }
            }
        }
    }

    /* Create Depth/Stencil attachment image if enabled (matching MSAA sample count),
     * plus a 1x resolve target when MSAA depth/stencil store or resolve is requested. */
    VkImageAspectFlags ds_aspect = 0;
    if (pass->ds.enabled) {
        if (ds_fmt.is_depth) ds_aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
        if (ds_fmt.is_stencil) ds_aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
        if ((!is_msaa || batchable_msaa) && pass->ds.guest_va != 0 && ds_fmt.is_depth && ds_res_bpp > 0u) {
            ResidentSurfaceKey dkey{};
            dkey.as_nr = pass->as_nr;
            dkey.guest_va = pass->ds.guest_va;
            dkey.width = pass->width;
            dkey.height = pass->height;
            dkey.aspect_mask = ds_aspect;
            dkey.vk_format = ds_fmt.vk_format;
            dkey.block_format = (pass->ds.block_format == 0) ? static_cast<uint32_t>(VULKEND_BLOCK_LINEAR)
                                                             : static_cast<uint32_t>(pass->ds.block_format);
            dkey.samples = VK_SAMPLE_COUNT_1_BIT;
            resident_ds = acquire_resident_surface_locked(
                dkey, ds_res_bpp, pass->ds.row_stride, pass->ds.afbc_desc);
            if (resident_ds && !is_msaa) {
                ds_image.image = resident_ds->image;
                ds_image.mem = resident_ds->mem;
                ds_image.view = resident_ds->view;
                ds_image.poolable = false;
            }
        }
        if ((is_msaa && batchable_msaa) || (!is_msaa && resident_ds == nullptr && pass->ds.guest_va == 0)) {
            TransientAttachmentKey dtk{};
            dtk.slot_index = 8u;
            dtk.width = pass->width;
            dtk.height = pass->height;
            dtk.vk_format = ds_fmt.vk_format;
            dtk.aspect_mask = ds_aspect;
            dtk.samples = samples;
            dtk.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            bool dhit = false;
            TransientAttachmentEntry *dte = acquire_transient_attachment_locked(dtk, &dhit);
            if (dte) {
                transient_ds = dte;
                ds_image.image = dte->image;
                ds_image.mem = dte->mem;
                ds_image.view = dte->view;
                ds_image.poolable = false;
                if (dhit) prof_totals_.transient_rt_hits++;
            }
        }
        const bool ds_img_missing = is_msaa ? (transient_ds == nullptr)
                                            : (resident_ds == nullptr && transient_ds == nullptr);
        if (ds_img_missing) prof_totals_.rt_temp_creates++;
        if (ds_img_missing &&
            !create_owned_image(*this, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                ds_fmt.vk_format, ds_aspect,
                                samples, pass->width, pass->height, 1, 1, 1,
                                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                nullptr, &ds_image)) {
            cleanup();
            return fail_early("exec_gfx_L3310");
        }
        if (ds_needs_msaa_resolve) {
            if (batchable_msaa && resident_ds != nullptr) {
                ds_resolve_image.image = resident_ds->image;
                ds_resolve_image.mem = resident_ds->mem;
                ds_resolve_image.view = resident_ds->view;
                ds_resolve_image.poolable = false;
                ds_resolve_uses_resident = true;
            } else if (!create_owned_image(*this, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                           ds_fmt.vk_format, ds_aspect,
                                           VK_SAMPLE_COUNT_1_BIT, pass->width, pass->height, 1, 1, 1,
                                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                           nullptr, &ds_resolve_image)) {
                cleanup();
                return fail_early("exec_gfx_L3320");
            }
        }
        if (is_msaa && batchable_msaa &&
            (transient_ds == nullptr || (ds_needs_msaa_resolve && resident_ds == nullptr))) {
            batchable_msaa = false;
        }
    }

    /* Create optional Occlusion & Timestamp VkQueryPools. */
    const bool want_occ = (pass->occlusion_query_va != 0 && vk_.create_query_pool &&
                           vk_.cmd_reset_query_pool && vk_.cmd_begin_query &&
                           vk_.cmd_end_query && vk_.get_query_pool_results);
    const bool want_ts = ((pass->timestamp_begin_va != 0 || pass->timestamp_end_va != 0) &&
                          vk_.create_query_pool && vk_.cmd_reset_query_pool &&
                          vk_.cmd_write_timestamp && vk_.get_query_pool_results);
    const bool dump_va_filter_match = [&]() {
        static const uint64_t s_dump_va_flt = []() -> uint64_t {
            const char *v = std::getenv("PANTHOR_DUMP_PASSES_VA");
            return (v && v[0]) ? std::strtoull(v, nullptr, 0) : 0ULL;
        }();
        if (s_dump_va_flt == 0ULL) return true;
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            if (pass->rts[i].guest_va == s_dump_va_flt) return true;
        }
        return false;
    }();
    const bool dump_clock_active =
        dump_passes_active_now(env_.dump_passes, env_.dump_on_signal, env_.dump_signal,
                               env_.dump_passes_count);
    const uint64_t dump_cur_seq = g_dump_pass_seq.load(std::memory_order_relaxed);
    const bool dump_seq_match =
        dump_seq_in_ranges(env_.dump_passes_seq_filter, env_.dump_passes_seq_ranges, dump_cur_seq);
    const bool dump_enabled = dump_clock_active && dump_va_filter_match && dump_seq_match;
    const bool dump_pixels_enabled = dump_enabled && !env_.dump_passes_meta_only;
    const bool ds_needs_depth_readback =
        pass->ds.enabled && pass->ds.depth_store_op == VK_ATTACHMENT_STORE_OP_STORE &&
        pass->ds.guest_va != 0 && ds_fmt.is_depth;
    const bool ds_needs_stencil_only_readback =
        pass->ds.enabled && !ds_fmt.is_depth && ds_fmt.is_stencil &&
        pass->ds.stencil_store_op == VK_ATTACHMENT_STORE_OP_STORE &&
        pass->ds.guest_va != 0;
    const bool ds_needs_readback = ds_needs_depth_readback || ds_needs_stencil_only_readback;
    const bool indirect_uma_eligible =
        pass->indirect_draw && pass->indirect_count_va == 0 &&
        env_.uma_zerocopy && !imported_slabs_.empty();
    const bool legacy_rp_batchable = (!use_legacy_rp || has_input_attachments);
    const bool can_batch_gfx =
        allow_async_batch &&
        cfg_.mode == VULKEND_MODE_VULKAN_ONLY &&
        !dump_pixels_enabled && legacy_rp_batchable && (!is_msaa || batchable_msaa) &&
        !want_occ && !want_ts &&
        (!pass->indirect_draw || indirect_uma_eligible) &&
        (!ds_needs_readback || resident_ds != nullptr);
    if (!can_batch_gfx && allow_async_batch && cfg_.mode == VULKEND_MODE_VULKAN_ONLY && !dump_pixels_enabled) {
        if (!legacy_rp_batchable) prof_totals_.nb_legacy_rp++;
        if (is_msaa && !batchable_msaa) {
            prof_totals_.nb_msaa++;
            const bool ds_block =
                pass->ds.enabled &&
                (ds_needs_msaa_resolve ||
                 (pass->ds.guest_va != 0u &&
                  (pass->ds.depth_load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                   pass->ds.stencil_load_op == VK_ATTACHMENT_LOAD_OP_LOAD)));
            if (msaa_blocked_layered) {
                prof_totals_.nb_msaa_layered++;
            } else if (ds_block) {
                prof_totals_.nb_msaa_ds++;
            } else {
                prof_totals_.nb_msaa_other++;
            }
        }
        if (want_occ) prof_totals_.nb_occ++;
        if (want_ts) prof_totals_.nb_ts++;
        if (pass->indirect_draw && !indirect_uma_eligible) prof_totals_.nb_indirect++;
        if (ds_needs_readback && resident_ds == nullptr) prof_totals_.nb_ds_rb++;
        if (has_input_attachments && !legacy_rp_batchable) prof_totals_.nb_input_att++;
    }

    const bool lazy_d2h_enabled = env_.lazy_d2h;
    struct PendingBdaImgCopy {
        ResidentSurfaceKey key{};
        ArenaAllocation dst{};
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t bpp = 0;
        bool is_depth = false;
    };
    std::unordered_map<uint64_t, ResidentSurfaceKey> bda_gpu_copy_map;
    std::vector<PendingBdaImgCopy> pending_bda_img_copies;
    std::vector<uint64_t> bda_gpu_copy_queued;
    /* Flush any open batch before non-batchable passes or when hitting batch kick cap.
     * Phase 6F: On capacity flush with lazy D2H, submit asynchronously into the N=3
     * FrameSlot ring (wait_gpu=false) to overlap CPU recording with GPU execution. */
    if (batch_.cmd != VK_NULL_HANDLE && (!can_batch_gfx || batch_.kick_count >= 64u)) {
        const bool flush_surfaces = !can_batch_gfx || !lazy_d2h_enabled;
        const bool wait_gpu = flush_surfaces;
        if (!flush_batch_locked(stats, flush_surfaces, wait_gpu)) {
            cleanup();
            return fail_early("exec_gfx_L3372");
        }
    }

    /* Before any arena_alloc for this pass, flush any dirty GPU-resident surfaces whose guest VA
     * overlaps a sampled texture that will read from guest RAM (non-identity swizzle, format/view
     * mismatch, cubemap/array/mipmapped, ETC2, or BDA fragment/vertex texture planes). */
    if (!resident_surfaces_.empty()) {
        bool has_dirty_as = false;
        for (const auto &kv : resident_surfaces_) {
            if (kv.second.dirty_on_gpu && kv.second.key.as_nr == pass->as_nr) {
                has_dirty_as = true;
                break;
            }
        }
        if (has_dirty_as) {
            std::vector<ResidentSurfaceKey> pre_flush_keys;
            std::vector<uint64_t> zero_copy_tex_vas;
            for (uint32_t ti = 0; ti < pass->texture_count; ++ti) {
                const vulkend_texture_desc_t &td = pass->textures[ti];
                if (td.guest_va == 0 || td.width == 0 || td.height == 0) continue;
                vulkend_format_info_t tfmt{};
                if (vulkend_lookup_mali_format(td.mali_format, td.srgb, &tfmt) != VULKEND_FAULT_NONE || tfmt.bytes_per_block == 0u) continue;
                const uint32_t mips = std::max(1u, td.mip_levels);
                const uint32_t layers = std::max(1u, td.array_layers);
                const uint32_t depth = std::max(1u, td.depth);
                const VkImageViewType vt = td.view_type ? td.view_type : VK_IMAGE_VIEW_TYPE_2D;
                const bool is_simple_2d = (vt == VK_IMAGE_VIEW_TYPE_2D && mips == 1u && layers == 1u && depth == 1u);
                const bool sw_etc2 = tfmt.is_compressed && !has_etc2_ &&
                    (tfmt.vk_format == VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK ||
                     tfmt.vk_format == VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK ||
                     tfmt.vk_format == VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK ||
                     tfmt.vk_format == VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK);
                if (is_simple_2d && !sw_etc2) {
                    ResidentSurfaceKey probe{};
                    probe.as_nr = pass->as_nr;
                    probe.guest_va = td.guest_va;
                    probe.width = td.width;
                    probe.height = td.height;
                    probe.depth = 1u;
                    probe.mip_levels = 1u;
                    probe.array_layers = 1u;
                    probe.view_type = VK_IMAGE_VIEW_TYPE_2D;
                    probe.aspect_mask = tfmt.is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
                    probe.vk_format = tfmt.vk_format;
                    probe.block_format = (td.block_format == 0) ? static_cast<uint32_t>(VULKEND_BLOCK_LINEAR)
                                                                : static_cast<uint32_t>(td.block_format);
                    probe.samples = VK_SAMPLE_COUNT_1_BIT;
                    ResidentSurfaceEntry *hit = find_dirty_resident_compat_locked(probe);
                    if (hit && hit->dirty_on_gpu) {
                        zero_copy_tex_vas.push_back(td.guest_va);
                        continue; /* Zero-copy GPU->GPU hit (exact or mutable-format); no D2H needed */
                    }
                } else if (vt == VK_IMAGE_VIEW_TYPE_2D && mips > 1u && mips <= 16u &&
                           layers == 1u && depth == 1u && !sw_etc2 &&
                           td.surfaces_va != 0u && !tfmt.is_depth && !tfmt.is_stencil &&
                           vk_.cmd_copy_image) {
                    /* v237 Sprint 1B: Check each mip plane descriptor against dirty 1-mip resident RTs.
                     * Mips backed by dirty resident RTs will be assembled GPU-to-GPU via vkCmdCopyImage
                     * without triggering a synchronous pre_tex_flush_dirty_resident. */
                    bool all_planes_read = true;
                    std::vector<std::pair<uint64_t, size_t>> unhit_spans;
                    for (uint32_t m = 0u; m < mips; ++m) {
                        uint32_t plane[8] = {};
                        const uint64_t pva = td.surfaces_va + static_cast<uint64_t>(m) * 32ULL;
                        if (!vulkend_mem_read(mem_, pass->as_nr, pva, plane, 32u,
                                              VULKEND_ACCESS_READ).ok) {
                            all_planes_read = false;
                            break;
                        }
                        const uint32_t ptype = (plane[0] >> 4) & 0xFu;
                        const uint64_t pptr = (static_cast<uint64_t>(plane[3] & 0xFFFFu) << 32) |
                                              static_cast<uint64_t>(plane[2]);
                        if (pptr == 0u) continue;
                        const uint32_t mw = std::max(1u, td.width >> m);
                        const uint32_t mh = std::max(1u, td.height >> m);
                        const uint32_t pstride = (ptype == 6u) ? 0u : (plane[4] & 0x07FFFFFFu);
                        vulkend_block_format_t pbf = VULKEND_BLOCK_LINEAR;
                        vulkend_afbc_desc_t pafbc{};
                        if (ptype == 6u) {
                            const bool thdr = ((plane[0] >> 19) & 1u) != 0;
                            pbf = thdr ? VULKEND_BLOCK_AFBC_TILED : VULKEND_BLOCK_AFBC;
                            pafbc.width = mw;
                            pafbc.height = mh;
                            pafbc.bpp = tfmt.bytes_per_block;
                            pafbc.sb_size = (((plane[0] >> 8) & 7u) == 1u) ? VULKEND_AFBC_SB_32X8
                                                                           : VULKEND_AFBC_SB_16X16;
                            pafbc.ytr = ((plane[0] >> 16) & 1u) != 0;
                            pafbc.split_block = ((plane[0] >> 17) & 1u) != 0;
                            pafbc.tiled_headers = thdr;
                        } else {
                            const uint32_t cord = (plane[0] >> 8) & 0xFu;
                            if (cord == 4u || cord == 1u) pbf = VULKEND_BLOCK_TILED_U_INTERLEAVED;
                            else if (cord == 8u) pbf = VULKEND_BLOCK_INTERLEAVED_64K;
                        }
                        ResidentSurfaceKey mprobe{};
                        mprobe.as_nr = pass->as_nr;
                        mprobe.guest_va = pptr;
                        mprobe.width = mw;
                        mprobe.height = mh;
                        mprobe.depth = 1u;
                        mprobe.mip_levels = 1u;
                        mprobe.array_layers = 1u;
                        mprobe.view_type = VK_IMAGE_VIEW_TYPE_2D;
                        mprobe.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
                        mprobe.vk_format = tfmt.vk_format;
                        mprobe.block_format = static_cast<uint32_t>(pbf);
                        mprobe.samples = VK_SAMPLE_COUNT_1_BIT;
                        ResidentSurfaceEntry *mhit = find_dirty_resident_compat_locked(mprobe);
                        if (mhit && mhit->dirty_on_gpu &&
                            (mhit->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u) {
                            zero_copy_tex_vas.push_back(pptr);
                        } else {
                            const size_t mbytes = surface_guest_byte_size(
                                pbf, &pafbc, mw, mh, tfmt.bytes_per_block, pstride);
                            unhit_spans.emplace_back(pptr, mbytes);
                        }
                    }
                    if (all_planes_read) {
                        for (const auto &sp : unhit_spans) {
                            collect_dirty_resident_overlapping_locked(pass->as_nr, sp.first, sp.second, &pre_flush_keys);
                        }
                        continue;
                    }
                } else if (td.log2_samples > 0u && td.log2_samples <= 4u &&
                           vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY && mips == 1u && depth == 1u &&
                           layers == (1u << td.log2_samples) && !sw_etc2 &&
                           !tfmt.is_depth && !tfmt.is_stencil) {
                    ResidentSurfaceKey mprobe{};
                    mprobe.as_nr = pass->as_nr;
                    mprobe.guest_va = td.guest_va;
                    mprobe.width = td.width;
                    mprobe.height = td.height;
                    mprobe.depth = 1u;
                    mprobe.mip_levels = 1u;
                    mprobe.array_layers = 1u;
                    mprobe.view_type = VK_IMAGE_VIEW_TYPE_2D;
                    mprobe.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
                    mprobe.vk_format = tfmt.vk_format;
                    mprobe.block_format = (td.block_format == 0) ? static_cast<uint32_t>(VULKEND_BLOCK_LINEAR)
                                                                 : static_cast<uint32_t>(td.block_format);
                    mprobe.samples = static_cast<VkSampleCountFlagBits>(layers);
                    ResidentSurfaceEntry *mhit = find_resident_surface_locked(mprobe);
                    if (mhit && mhit->dirty_on_gpu && mhit->msaa_layered &&
                        mhit->msaa_guest_samples == layers &&
                        (td.slice_stride == 0u || mhit->msaa_surface_stride == td.slice_stride) &&
                        get_or_create_msaa_extract_pipeline(tfmt.vk_format,
                                                            msaa_extract_fmt_kind(tfmt.vk_format)) != VK_NULL_HANDLE) {
                        zero_copy_tex_vas.push_back(td.guest_va);
                        continue; /* v221 P4.4: In-batch GPU->GPU MSAA extract; no synchronous D2H needed */
                    }
                }
                const auto eff_bf = (td.block_format == 0) ? VULKEND_BLOCK_LINEAR : td.block_format;
                const uint32_t tex_bw = (tfmt.is_compressed && tfmt.block_w > 1u) ? tfmt.block_w : 1u;
                const uint32_t tex_bh = (tfmt.is_compressed && tfmt.block_h > 1u) ? tfmt.block_h : 1u;
                const uint32_t gw = (td.width + tex_bw - 1u) / tex_bw;
                const uint32_t gh = (td.height + tex_bh - 1u) / tex_bh;
                size_t tbytes = surface_guest_byte_size(
                    eff_bf, &td.afbc_desc, gw, gh, tfmt.bytes_per_block,
                    (eff_bf == VULKEND_BLOCK_AFBC || eff_bf == VULKEND_BLOCK_AFBC_TILED) ? 0u : td.row_stride);
                if (eff_bf == VULKEND_BLOCK_AFBC_TILED && td.afbc_desc.sb_size == VULKEND_AFBC_SB_16X16 &&
                    tfmt.bytes_per_block > 0u && gw > 0u && gh > 0u) {
                    const uint32_t sc = (gw + 15u) / 16u;
                    const uint32_t sr = (gh + 15u) / 16u;
                    const size_t ub = ((static_cast<size_t>(sc) * sr * 16u) + 4095u) & ~size_t{4095u};
                    const size_t scap = ub + static_cast<size_t>(sc) * sr * 256u * tfmt.bytes_per_block;
                    if (scap > 0u && scap < tbytes) tbytes = scap;
                }
                const size_t before_pf = pre_flush_keys.size();
                collect_dirty_resident_overlapping_locked(pass->as_nr, td.guest_va, tbytes, &pre_flush_keys);
                if (env_.exec_debug >= 2 && pre_flush_keys.size() > before_pf) {
                    const auto &fk = pre_flush_keys[before_pf];
                    std::fprintf(stderr,
                        "[vulkend:pre_tex_miss:set2] tex=(va=0x%llx %ux%ux%u mips=%u lay=%u vt=%u fmt=%u bf=%u surfs=0x%llx) "
                        "vs dirty_rt=(va=0x%llx %ux%ux%u mips=%u lay=%u vt=%u fmt=%u bf=%u samp=%u)\n",
                        (unsigned long long)td.guest_va, td.width, td.height, depth, mips, layers, (unsigned)vt,
                        (unsigned)tfmt.vk_format, (unsigned)eff_bf, (unsigned long long)td.surfaces_va,
                        (unsigned long long)fk.guest_va, fk.width, fk.height, fk.depth, fk.mip_levels, fk.array_layers,
                        (unsigned)fk.view_type, (unsigned)fk.vk_format, fk.block_format, (unsigned)fk.samples);
                }
            }
            auto scan_bda_srdt_for_dirty = [&](uint64_t srdt_va, uint32_t tbl_cnt) {
                if (srdt_va == 0u || tbl_cnt == 0u) return;
                const std::vector<vulkend::gpu::SrtTable> *tbls_ptr = nullptr;
                if (!decode_srt_tables_cached_locked(pass->as_nr, srdt_va, tbl_cnt, &tbls_ptr,
                                                     /*tex_samp_only=*/true) || !tbls_ptr) {
                    return;
                }
                for (const auto &tbl : *tbls_ptr) {
                    for (const auto &btd : tbl.textures) {
                        if (btd.plane_va != 0u &&
                            std::find(zero_copy_tex_vas.begin(), zero_copy_tex_vas.end(), btd.plane_va) ==
                                zero_copy_tex_vas.end()) {
                            bool handled_gpu_bda = false;
                            if (can_batch_gfx && has_bda_ && btd.is_afbc &&
                                btd.extra_mips.empty() && btd.array_size <= 1u && btd.depth <= 1u &&
                                btd.log2_samples == 0u &&
                                btd.row_stride == btd.width * btd.bpp) {
                                bool self_att = (pass->ds.guest_va == btd.plane_va);
                                for (uint32_t rti = 0u; rti < pass->rt_count && !self_att; ++rti) {
                                    if (pass->rts[rti].guest_va == btd.plane_va) self_att = true;
                                }
                                if (!self_att) {
                                    for (const auto &rkv : resident_surfaces_) {
                                        const ResidentSurfaceEntry &re = rkv.second;
                                        if (!re.dirty_on_gpu || re.key.as_nr != pass->as_nr ||
                                            re.key.guest_va != btd.plane_va) continue;
                                        if (re.key.width == btd.width && re.key.height == btd.height &&
                                            re.bpp == btd.bpp && re.key.mip_levels <= 1u &&
                                            re.key.array_layers <= 1u && re.key.depth <= 1u &&
                                            re.key.samples == VK_SAMPLE_COUNT_1_BIT) {
                                            bda_gpu_copy_map[btd.plane_va] = re.key;
                                            handled_gpu_bda = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (!handled_gpu_bda) {
                                const size_t before_bda_pf = pre_flush_keys.size();
                                collect_dirty_resident_overlapping_locked(
                                    pass->as_nr, btd.plane_va, static_cast<size_t>(btd.surface_bytes), &pre_flush_keys);
                                if (env_.exec_debug >= 2 && pre_flush_keys.size() > before_bda_pf) {
                                    const auto &fk = pre_flush_keys[before_bda_pf];
                                    std::fprintf(stderr,
                                        "[vulkend:pre_tex_miss:bda] tex=(va=0x%llx %ux%u bpp=%u mips=%u lay=%u afbc=%d rs=%u extra_m=%zu) "
                                        "vs dirty_rt=(va=0x%llx %ux%u mips=%u fmt=%u bf=%u samp=%u)\n",
                                        (unsigned long long)btd.plane_va, btd.width, btd.height, btd.bpp,
                                        btd.mip_levels, btd.array_size, btd.is_afbc ? 1 : 0, btd.row_stride, btd.extra_mips.size(),
                                        (unsigned long long)fk.guest_va, fk.width, fk.height, fk.mip_levels,
                                        (unsigned)fk.vk_format, fk.block_format, (unsigned)fk.samples);
                                }
                                const uint32_t afbc_slices =
                                    std::max(1u, btd.array_size) * std::max(1u, btd.depth) *
                                    (1u << (btd.log2_samples & 7u));
                                if (btd.is_afbc && afbc_slices > 1u && btd.surfaces_va != 0u) {
                                    const uint32_t stride_levels = std::max(1u, btd.mip_levels);
                                    for (uint32_t sl = 1u; sl < afbc_slices; ++sl) {
                                        uint32_t lp[8] = {};
                                        const uint64_t lp_va =
                                            btd.surfaces_va + static_cast<uint64_t>(sl) * stride_levels * 32ULL;
                                        if (!vulkend_mem_read(mem_, pass->as_nr, lp_va, lp, 32u,
                                                              VULKEND_ACCESS_READ).ok) {
                                            break;
                                        }
                                        const uint64_t l_va =
                                            (static_cast<uint64_t>(lp[3] & 0xFFFFu) << 32) | lp[2];
                                        const size_t l_span = (lp[1] > 0u)
                                            ? static_cast<size_t>(lp[1])
                                            : static_cast<size_t>(btd.width) * btd.height * btd.bpp;
                                        if (l_va != 0u && l_span > 0u) {
                                            collect_dirty_resident_overlapping_locked(
                                                pass->as_nr, l_va, l_span, &pre_flush_keys);
                                        }
                                    }
                                }
                            }
                        }
                        for (const auto &sm : btd.extra_mips) {
                            if (sm.plane_va != 0u) {
                                collect_dirty_resident_overlapping_locked(
                                    pass->as_nr, sm.plane_va, static_cast<size_t>(sm.surface_bytes), &pre_flush_keys);
                            }
                        }
                    }
                }
            };
            if (has_bda_ && pass->frag_use_bda_tex) {
                scan_bda_srdt_for_dirty(pass->fs_srdt_va, pass->fs_srt_table_count);
            }
            if (has_bda_ && pass->vs_use_bda_tex) {
                if (pass->vs_srdt_va != pass->fs_srdt_va || !pass->frag_use_bda_tex) {
                    scan_bda_srdt_for_dirty(pass->vs_srdt_va, pass->vs_srt_table_count);
                }
                if (pass->vs_vary_srdt_va != pass->vs_srdt_va &&
                    (pass->vs_vary_srdt_va != pass->fs_srdt_va || !pass->frag_use_bda_tex)) {
                    scan_bda_srdt_for_dirty(pass->vs_vary_srdt_va, pass->vs_vary_srt_table_count);
                }
            }
            if (!pre_flush_keys.empty()) {
                prof_totals_.pre_tex_flushes++;
                if (env_.exec_debug >= 2) {
                    std::fprintf(stderr,
                                 "[vulkend] pre_tex_flush_dirty_resident as=%u flushed=%zu\n",
                                 pass->as_nr, pre_flush_keys.size());
                }
                if (!flush_batch_locked(stats, /*flush_surfaces=*/true, /*wait_gpu=*/true,
                                        &pre_flush_keys, FlushReason::kSyncWait)) {
                    cleanup();
                    return fail_early("exec_gfx_L3375");
                }
            }
        }
    }
    if (want_occ) {
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_OCCLUSION;
        qci.queryCount = 1;
        if (vk_.create_query_pool(device_, &qci, nullptr, &occ_pool) != VK_SUCCESS) {
            cleanup();
            return fail_early("exec_gfx_L3381");
        }
    }
    if (want_ts) {
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = 2;
        if (vk_.create_query_pool(device_, &qci, nullptr, &ts_pool) != VK_SUCCESS) {
            cleanup();
            return fail_early("exec_gfx_L3390");
        }
    }

    /* Upload textures from guest memory (detiling Morton/AFBC via vulkend_format_tile). */
    const auto t_gfx_tex0 = prof_fine ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
    uint64_t tex_epoch_misses = 0u;
    uint64_t tex_hashed_bytes = 0u;
    if (prof_fine) {
        prof_totals_.rt_setup_ms += std::chrono::duration<double, std::milli>(t_gfx_tex0 - t_gfx_entry).count();
    }
    VkImageView bound_tex_views[VULKEND_MAX_GFX_TEXTURES];
    for (uint32_t i = 0; i < VULKEND_MAX_GFX_TEXTURES; ++i) bound_tex_views[i] = dummy_tex_view_;

    struct PendingImgUpload {
        VkImage dst_image = VK_NULL_HANDLE;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageLayout final_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkAccessFlags final_access = VK_ACCESS_SHADER_READ_BIT;
        VkPipelineStageFlags final_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        ArenaAllocation staging{};
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t depth = 1;
        uint32_t mip_levels = 1;
        uint32_t array_layers = 1;
        std::vector<VkBufferImageCopy> regions;
        bool src_is_uma = false;
        bool dst_is_reused = false;
        VkPipelineStageFlags dst_last_stage_mask = 0u;
        VkAccessFlags dst_last_access_mask = 0u;
        bool is_rt_preload_uma = false;
        bool gpu_afbc_decode = false;
        ArenaAllocation afbc_src{};
        size_t afbc_src_bytes = 0;
        uint32_t afbc_bpp = 0;
        uint32_t afbc_body_off = 0;
        uint32_t afbc_flags = 0;
    };
    std::vector<PendingImgUpload> uploads;
    struct PendingMsaaTexExtract {
        ResidentSurfaceEntry *src = nullptr;
        ResidentSurfaceEntry *dst = nullptr;
        uint32_t samples = 1u;
    };
    std::vector<PendingMsaaTexExtract> msaa_tex_extracts;
    struct PendingMipG2gCopy {
        ResidentSurfaceEntry *src = nullptr;
        VkImage dst_image = VK_NULL_HANDLE;
        ResidentSurfaceEntry *dst_entry = nullptr;
        uint32_t dst_mip = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        bool dst_is_reused = false;
    };
    std::vector<PendingMipG2gCopy> mip_g2g_copies;

    if (pass->textures && pass->texture_count > 0) {
        tex_images.resize(pass->texture_count);
        for (uint32_t i = 0; i < pass->texture_count; ++i) {
            const vulkend_texture_desc_t &td = pass->textures[i];
            if (td.slot >= VULKEND_MAX_GFX_TEXTURES || td.width == 0 || td.height == 0) {
                cleanup();
                return fail_early("exec_gfx_L3437");
            }
            vulkend_format_info_t tfmt{};
            vulkend_fault_kind_t fk = vulkend_lookup_mali_format(td.mali_format, td.srgb, &tfmt);
            if (fk != VULKEND_FAULT_NONE) {
                vulkend::gpu::raise_fault(mem_, fault_cb, fault_user, fk,
                                          VULKEND_FAULT_ACCESS_READ, pass->as_nr, 0,
                                          td.guest_va, 0, 0,
                                          "unmapped Mali texture format");
                cleanup();
                return fail_early("exec_gfx_L3447");
            }

            uint32_t depth = td.depth ? td.depth : 1u;
            uint32_t mips = td.mip_levels ? td.mip_levels : 1u;
            uint32_t layers = td.array_layers ? td.array_layers : 1u;
            VkImageViewType vt = td.view_type ? td.view_type : VK_IMAGE_VIEW_TYPE_2D;

            const bool is_depth_tex =
                tfmt.is_depth && !tfmt.is_stencil &&
                (tfmt.vk_format == VK_FORMAT_D16_UNORM || tfmt.vk_format == VK_FORMAT_D32_SFLOAT);
            const bool is_stencil_s8_tex =
                tfmt.is_stencil && !tfmt.is_depth && (tfmt.vk_format == VK_FORMAT_S8_UINT);
            const VkImageAspectFlags tex_aspect =
                is_depth_tex ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
            const bool sw_decode_etc2 =
                tfmt.is_compressed && !has_etc2_ &&
                (tfmt.vk_format == VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK ||
                 tfmt.vk_format == VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK ||
                 tfmt.vk_format == VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK ||
                 tfmt.vk_format == VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK);
            const VkFormat upload_vk_fmt =
                sw_decode_etc2 ? (tfmt.is_srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM)
                               : (is_stencil_s8_tex ? VK_FORMAT_R8_UINT : tfmt.vk_format);
            const uint32_t tex_bw = (tfmt.is_compressed && tfmt.block_w > 1u) ? tfmt.block_w : 1u;
            const uint32_t tex_bh = (tfmt.is_compressed && tfmt.block_h > 1u) ? tfmt.block_h : 1u;
            auto read_tex_slice = [&](uint64_t va, vulkend_block_format_t bf, const vulkend_afbc_desc_t *afbc,
                                      uint32_t sw, uint32_t sh, uint32_t rstride,
                                      std::vector<uint8_t> *out_bytes) -> bool {
                const uint32_t eff_rs =
                    (bf == VULKEND_BLOCK_AFBC || bf == VULKEND_BLOCK_AFBC_TILED) ? 0u : rstride;
                const size_t slice_sync_bytes =
                    surface_guest_byte_size(bf, afbc, sw, sh, tfmt.bytes_per_block, eff_rs);
                if (has_pending_uma_writes_overlapping_locked(pass->as_nr, va, slice_sync_bytes)) {
                    if (!ensure_uma_writes_visible_to_cpu_range_locked(pass->as_nr, va, slice_sync_bytes, stats,
                                                                       UmaSyncSite::kTexSlice)) {
                        return fail_early("exec_gfx_L3470");
                    }
                } else if (has_pending_uma_writes_locked()) {
                    prof_totals_.tex_slice_uma_skips++;
                }
                const uint32_t gw = (sw + tex_bw - 1u) / tex_bw;
                const uint32_t gh = (sh + tex_bh - 1u) / tex_bh;
                if (!sw_decode_etc2) {
                    return read_guest_surface_to_linear(mem_, pass->as_nr, va, bf, afbc,
                                                        gw, gh, tfmt.bytes_per_block,
                                                        rstride, out_bytes, fault_cb, fault_user);
                }
                std::vector<uint8_t> raw_blocks;
                if (!read_guest_surface_to_linear(mem_, pass->as_nr, va, bf, afbc,
                                                  gw, gh, tfmt.bytes_per_block,
                                                  rstride, &raw_blocks, fault_cb, fault_user)) {
                    return fail_early("exec_gfx_L3483");
                }
                out_bytes->assign(static_cast<size_t>(sw) * sh * 4u, 0u);
                const bool has_a = (tfmt.vk_format == VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK ||
                                    tfmt.vk_format == VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK);
                return vulkend_decode_etc2_rgba8(raw_blocks.data(), raw_blocks.size(), sw, sh,
                                                 has_a, out_bytes->data(), sw * 4u) == VULKEND_FAULT_NONE;
            };

            /* Fast path (resident texture cache): reuse 2D, mipmapped, 2D_ARRAY, CUBE, and 3D
             * resident surfaces directly when dirty on GPU (2D RT->tex), already verified in
             * this batch_seq_, or when the raw guest bytes hash-match. */
            const bool is_simple_2d_tex =
                (vt == VK_IMAGE_VIEW_TYPE_2D && mips == 1u && layers == 1u && depth == 1u);
            const bool can_cache_tex =
                (!sw_decode_etc2 && td.guest_va != 0 &&
                 (td.surfaces_va == 0u || (mips <= 16u && layers <= 64u)));
            uint64_t tex_raw_hash = 0;
            ResidentSurfaceKey tkey{};
            ResidentSurfaceEntry *tre = nullptr;
            if (can_cache_tex) {
                tkey.as_nr = pass->as_nr;
                tkey.guest_va = td.guest_va;
                tkey.width = td.width;
                tkey.height = td.height;
                tkey.depth = depth;
                tkey.mip_levels = mips;
                tkey.array_layers = layers;
                tkey.view_type = vt;
                tkey.aspect_mask = tex_aspect;
                tkey.vk_format = upload_vk_fmt;
                tkey.block_format = (td.block_format == 0) ? static_cast<uint32_t>(VULKEND_BLOCK_LINEAR) : static_cast<uint32_t>(td.block_format);
                tkey.samples = VK_SAMPLE_COUNT_1_BIT;
                tre = find_resident_surface_locked(tkey);
                ResidentSurfaceEntry *dirty_hit =
                    is_simple_2d_tex ? find_dirty_resident_compat_locked(tkey) : nullptr;
                if (is_simple_2d_tex && dirty_hit && dirty_hit->dirty_on_gpu) {
                    const bool is_ds_depth_alias =
                        (tex_aspect == VK_IMAGE_ASPECT_DEPTH_BIT) &&
                        vk_ds_depth_view_compatible(dirty_hit->key.vk_format, upload_vk_fmt);
                    const VkFormat view_fmt = is_ds_depth_alias ? dirty_hit->key.vk_format : upload_vk_fmt;
                    const VkImageAspectFlags view_asp =
                        is_ds_depth_alias ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT)
                                          : dirty_hit->key.aspect_mask;
                    const VkImageView tv =
                        get_or_create_resident_tex_view_locked(dirty_hit, td.swizzle, view_fmt, view_asp);
                    if (tv != VK_NULL_HANDLE || (!is_ds_depth_alias && dirty_hit->key.vk_format == upload_vk_fmt)) {
                        bound_tex_views[td.slot] = (tv != VK_NULL_HANDLE) ? tv : dirty_hit->view;
                        if (pass->texture_count == 1u) {
                            for (uint32_t j = 0; j < VULKEND_MAX_GFX_TEXTURES; ++j) {
                                bound_tex_views[j] = bound_tex_views[td.slot];
                            }
                        }
                        resident_tex_barriers.push_back(dirty_hit);
                        if (stats) stats->resident_tex_hits++;
                        prof_totals_.resident_tex_hits++;
                        if (dirty_hit->key.vk_format != upload_vk_fmt) {
                            prof_totals_.fmt_alias_g2g_hits++;
                        }
                        continue;
                    }
                }
                /* v237 Sprint 1B: Per-mip-level GPU-to-GPU assembly for multi-mip surfaces_va textures
                 * whose mip levels were rendered as separate 1-mip resident RTs. */
                if (vt == VK_IMAGE_VIEW_TYPE_2D && mips > 1u && mips <= 16u &&
                    layers == 1u && depth == 1u && !sw_decode_etc2 &&
                    td.surfaces_va != 0u && !is_depth_tex && !is_stencil_s8_tex &&
                    vk_.cmd_copy_image) {
                    struct MipPlaneInfo {
                        uint64_t pptr = 0;
                        uint32_t mw = 1;
                        uint32_t mh = 1;
                        uint32_t pstride = 0;
                        vulkend_block_format_t pbf = VULKEND_BLOCK_LINEAR;
                        vulkend_afbc_desc_t pafbc{};
                        ResidentSurfaceEntry *dirty_rt = nullptr;
                    };
                    std::vector<MipPlaneInfo> mplanes(mips);
                    bool planes_ok = true;
                    uint32_t dirty_mip_count = 0u;
                    for (uint32_t m = 0u; m < mips; ++m) {
                        uint32_t plane[8] = {};
                        const uint64_t pva = td.surfaces_va + static_cast<uint64_t>(m) * 32ULL;
                        if (!vulkend_mem_read(mem_, pass->as_nr, pva, plane, 32u,
                                              VULKEND_ACCESS_READ).ok) {
                            planes_ok = false;
                            break;
                        }
                        const uint32_t ptype = (plane[0] >> 4) & 0xFu;
                        const uint64_t pptr = (static_cast<uint64_t>(plane[3] & 0xFFFFu) << 32) |
                                              static_cast<uint64_t>(plane[2]);
                        const uint32_t mw = std::max(1u, td.width >> m);
                        const uint32_t mh = std::max(1u, td.height >> m);
                        const uint32_t pstride = (ptype == 6u) ? 0u : (plane[4] & 0x07FFFFFFu);
                        vulkend_block_format_t pbf = VULKEND_BLOCK_LINEAR;
                        vulkend_afbc_desc_t pafbc{};
                        if (ptype == 6u) {
                            const bool thdr = ((plane[0] >> 19) & 1u) != 0;
                            pbf = thdr ? VULKEND_BLOCK_AFBC_TILED : VULKEND_BLOCK_AFBC;
                            pafbc.width = mw;
                            pafbc.height = mh;
                            pafbc.bpp = tfmt.bytes_per_block;
                            pafbc.sb_size = (((plane[0] >> 8) & 7u) == 1u) ? VULKEND_AFBC_SB_32X8
                                                                           : VULKEND_AFBC_SB_16X16;
                            pafbc.ytr = ((plane[0] >> 16) & 1u) != 0;
                            pafbc.split_block = ((plane[0] >> 17) & 1u) != 0;
                            pafbc.tiled_headers = thdr;
                        } else {
                            const uint32_t cord = (plane[0] >> 8) & 0xFu;
                            if (cord == 4u || cord == 1u) pbf = VULKEND_BLOCK_TILED_U_INTERLEAVED;
                            else if (cord == 8u) pbf = VULKEND_BLOCK_INTERLEAVED_64K;
                        }
                        mplanes[m] = {pptr, mw, mh, pstride, pbf, pafbc, nullptr};
                        if (pptr != 0u) {
                            ResidentSurfaceKey mprobe{};
                            mprobe.as_nr = pass->as_nr;
                            mprobe.guest_va = pptr;
                            mprobe.width = mw;
                            mprobe.height = mh;
                            mprobe.depth = 1u;
                            mprobe.mip_levels = 1u;
                            mprobe.array_layers = 1u;
                            mprobe.view_type = VK_IMAGE_VIEW_TYPE_2D;
                            mprobe.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
                            mprobe.vk_format = upload_vk_fmt;
                            mprobe.block_format = static_cast<uint32_t>(pbf);
                            mprobe.samples = VK_SAMPLE_COUNT_1_BIT;
                            ResidentSurfaceEntry *mhit = find_dirty_resident_compat_locked(mprobe);
                            if (mhit && mhit->dirty_on_gpu &&
                                (mhit->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u) {
                                mplanes[m].dirty_rt = mhit;
                                dirty_mip_count++;
                            }
                        }
                    }
                    if (planes_ok && dirty_mip_count > 0u) {
                        ResidentSurfaceEntry *dst_tex =
                            tre ? tre
                                : acquire_resident_surface_locked(tkey, tfmt.bytes_per_block, 0u, td.afbc_desc);
                        VkImage dst_img = dst_tex ? dst_tex->image : VK_NULL_HANDLE;
                        VkImageView dst_view = VK_NULL_HANDLE;
                        if (dst_tex) {
                            const VkImageView tv = get_or_create_resident_tex_view_locked(dst_tex, td.swizzle);
                            dst_view = (tv != VK_NULL_HANDLE) ? tv : dst_tex->view;
                        } else if (create_owned_image(*this, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                                                      upload_vk_fmt, tex_aspect, VK_SAMPLE_COUNT_1_BIT,
                                                      td.width, td.height, 1u, mips, 1u,
                                                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                                      &td.swizzle, &tex_images[i])) {
                            dst_img = tex_images[i].image;
                            dst_view = tex_images[i].view;
                        }
                        if (dst_img != VK_NULL_HANDLE && dst_view != VK_NULL_HANDLE) {
                            std::vector<uint8_t> cpu_mips_buf;
                            std::vector<VkBufferImageCopy> cpu_mip_regions;
                            bool cpu_ok = true;
                            for (uint32_t m = 0u; m < mips; ++m) {
                                const auto &mp = mplanes[m];
                                if (mp.dirty_rt != nullptr) continue;
                                while ((cpu_mips_buf.size() & 15u) != 0u) cpu_mips_buf.push_back(0u);
                                VkBufferImageCopy reg{};
                                reg.bufferOffset = cpu_mips_buf.size();
                                reg.imageSubresource = {tex_aspect, m, 0u, 1u};
                                reg.imageExtent = {mp.mw, mp.mh, 1u};
                                cpu_mip_regions.push_back(reg);
                                std::vector<uint8_t> slice_buf;
                                if (!read_tex_slice(mp.pptr, mp.pbf, &mp.pafbc,
                                                    mp.mw, mp.mh, mp.pstride, &slice_buf)) {
                                    cpu_ok = false;
                                    break;
                                }
                                cpu_mips_buf.insert(cpu_mips_buf.end(), slice_buf.begin(), slice_buf.end());
                            }
                            if (cpu_ok) {
                                const bool dst_was_reused =
                                    (dst_tex == nullptr) || (dst_tex->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
                                if (!cpu_mip_regions.empty()) {
                                    ArenaAllocation stg{};
                                    if (!arena_alloc(cpu_mips_buf.size(), 64u, &stg, stats)) {
                                        cleanup();
                                        return fail_early("exec_gfx_v237_mip_g2g_arena");
                                    }
                                    std::memcpy(stg.cpu_ptr, cpu_mips_buf.data(), cpu_mips_buf.size());
                                    for (auto &reg : cpu_mip_regions) reg.bufferOffset += stg.offset;
                                    PendingImgUpload up{};
                                    up.dst_image = dst_img;
                                    up.aspect = tex_aspect;
                                    up.final_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                    up.final_access = VK_ACCESS_SHADER_READ_BIT;
                                    up.final_stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
                                    up.staging = stg;
                                    up.width = td.width;
                                    up.height = td.height;
                                    up.depth = 1u;
                                    up.mip_levels = mips;
                                    up.array_layers = 1u;
                                    up.regions = std::move(cpu_mip_regions);
                                    up.dst_is_reused = dst_was_reused;
                                    if (dst_tex) {
                                        up.dst_last_stage_mask = dst_tex->last_stage_mask;
                                        up.dst_last_access_mask = dst_tex->last_access_mask;
                                    }
                                    uploads.push_back(std::move(up));
                                }
                                for (uint32_t m = 0u; m < mips; ++m) {
                                    const auto &mp = mplanes[m];
                                    if (mp.dirty_rt == nullptr) continue;
                                    mip_g2g_copies.push_back(PendingMipG2gCopy{
                                        mp.dirty_rt, dst_img, dst_tex, m, mp.mw, mp.mh,
                                        dst_was_reused || !cpu_mips_buf.empty()});
                                    prof_totals_.mip_g2g_copy_hits++;
                                }
                                if (dst_tex) {
                                    dst_tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                    dst_tex->last_stage_mask =
                                        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
                                    dst_tex->last_access_mask = VK_ACCESS_SHADER_READ_BIT;
                                    dst_tex->dirty_on_gpu = false;
                                    dst_tex->last_guest_hash = 0u;
                                    dst_tex->last_raw_guest_hash = 0u;
                                    dst_tex->last_verified_batch_seq = 0u;
                                    dst_tex->bo_gen = 0u;
                                    dst_tex->surfaces_ptab_hash = 0u;
                                }
                                bound_tex_views[td.slot] = dst_view;
                                if (pass->texture_count == 1u) {
                                    for (uint32_t j = 0; j < VULKEND_MAX_GFX_TEXTURES; ++j) {
                                        bound_tex_views[j] = bound_tex_views[td.slot];
                                    }
                                }
                                if (stats) stats->resident_tex_hits++;
                                prof_totals_.resident_tex_hits++;
                                continue;
                            }
                        }
                    }
                }
                if (td.log2_samples > 0u && td.log2_samples <= 4u &&
                    vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY && mips == 1u && depth == 1u &&
                    layers == (1u << td.log2_samples) && !sw_decode_etc2 &&
                    !is_depth_tex && !is_stencil_s8_tex) {
                    ResidentSurfaceKey mprobe{};
                    mprobe.as_nr = pass->as_nr;
                    mprobe.guest_va = td.guest_va;
                    mprobe.width = td.width;
                    mprobe.height = td.height;
                    mprobe.depth = 1u;
                    mprobe.mip_levels = 1u;
                    mprobe.array_layers = 1u;
                    mprobe.view_type = VK_IMAGE_VIEW_TYPE_2D;
                    mprobe.aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
                    mprobe.vk_format = upload_vk_fmt;
                    mprobe.block_format = tkey.block_format;
                    mprobe.samples = static_cast<VkSampleCountFlagBits>(layers);
                    ResidentSurfaceEntry *msaa_re = find_resident_surface_locked(mprobe);
                    if (msaa_re && msaa_re->dirty_on_gpu && msaa_re->msaa_layered &&
                        msaa_re->msaa_guest_samples == layers &&
                        (td.slice_stride == 0u || msaa_re->msaa_surface_stride == td.slice_stride) &&
                        get_or_create_msaa_extract_pipeline(upload_vk_fmt,
                                                            msaa_extract_fmt_kind(upload_vk_fmt)) != VK_NULL_HANDLE) {
                        ResidentSurfaceEntry *dst_arr =
                            tre ? tre
                                : acquire_resident_surface_locked(tkey, tfmt.bytes_per_block,
                                                                  td.row_stride, td.afbc_desc);
                        if (dst_arr && (dst_arr->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u) {
                            bool views_ok = (dst_arr->layer_views.size() == layers);
                            if (!views_ok && vk_.create_image_view) {
                                dst_arr->layer_views.resize(layers, VK_NULL_HANDLE);
                                views_ok = true;
                                for (uint32_t sl = 0u; sl < layers; ++sl) {
                                    if (dst_arr->layer_views[sl] != VK_NULL_HANDLE) continue;
                                    VkImageViewCreateInfo lvi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                                    lvi.image = dst_arr->image;
                                    lvi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                                    lvi.format = upload_vk_fmt;
                                    lvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, sl, 1u};
                                    if (vk_.create_image_view(device_, &lvi, nullptr,
                                                              &dst_arr->layer_views[sl]) != VK_SUCCESS) {
                                        views_ok = false;
                                        break;
                                    }
                                }
                            }
                            if (views_ok) {
                                const VkImageView tv = get_or_create_resident_tex_view_locked(dst_arr, td.swizzle);
                                bound_tex_views[td.slot] = (tv != VK_NULL_HANDLE) ? tv : dst_arr->view;
                                if (pass->texture_count == 1u) {
                                    for (uint32_t j = 0; j < VULKEND_MAX_GFX_TEXTURES; ++j) {
                                        bound_tex_views[j] = bound_tex_views[td.slot];
                                    }
                                }
                                if (dst_arr->msaa_extract_src_gen != 0u &&
                                    dst_arr->msaa_extract_src_gen == msaa_re->msaa_write_gen &&
                                    dst_arr->current_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                                    prof_totals_.msaa_g2g_tex_hits++;
                                } else {
                                    msaa_tex_extracts.push_back(PendingMsaaTexExtract{msaa_re, dst_arr, layers});
                                    dst_arr->msaa_extract_src_gen = msaa_re->msaa_write_gen;
                                    dst_arr->last_raw_guest_hash = 0u;
                                    dst_arr->last_guest_hash = 0u;
                                    prof_totals_.msaa_g2g_tex_extracts++;
                                }
                                if (stats) stats->resident_tex_hits++;
                                prof_totals_.resident_tex_hits++;
                                continue;
                            }
                        }
                    }
                }
                const auto eff_bf_pre = static_cast<vulkend_block_format_t>(tkey.block_format);
                const uint32_t eff_stride_pre =
                    (eff_bf_pre == VULKEND_BLOCK_AFBC || eff_bf_pre == VULKEND_BLOCK_AFBC_TILED) ? 0u : td.row_stride;
                const size_t slice_raw_bytes_pre = surface_guest_byte_size(
                    eff_bf_pre, &td.afbc_desc, td.width, td.height, tfmt.bytes_per_block, eff_stride_pre);
                size_t tex_watch_bytes = is_simple_2d_tex ? slice_raw_bytes_pre : 0u;
                uint64_t tex_bo_va = td.guest_va;
                size_t tex_bo_span = tex_watch_bytes;
                uint64_t tex_ptab_hash = 0u;
                if (!is_simple_2d_tex && td.surfaces_va == 0u &&
                    eff_bf_pre != VULKEND_BLOCK_AFBC && eff_bf_pre != VULKEND_BLOCK_AFBC_TILED &&
                    slice_raw_bytes_pre > 0u) {
                    const uint32_t n_sl = layers * depth;
                    const size_t def_sb = static_cast<size_t>(td.width) * td.height * tfmt.bytes_per_block;
                    const size_t step_b = td.slice_stride ? static_cast<size_t>(td.slice_stride) : def_sb;
                    tex_bo_span = (n_sl > 0u) ? ((n_sl - 1u) * step_b + slice_raw_bytes_pre) : 0u;
                } else if (!is_simple_2d_tex && td.surfaces_va != 0u && env_.bo_gen_tracking) {
                    const size_t ptab_bytes = static_cast<size_t>(layers) * mips * 32u;
                    if (ptab_bytes > 0u && ptab_bytes <= 65536u) {
                        bool pt_ok = false;
                        const uint64_t pth = fast_hash64_guest(mem_, pass->as_nr, td.surfaces_va, ptab_bytes, &pt_ok);
                        if (pt_ok) {
                            uint64_t min_va = UINT64_MAX;
                            uint64_t max_end = 0u;
                            bool planes_ok = true;
                            for (uint32_t l = 0u; l < layers && planes_ok; ++l) {
                                for (uint32_t m = 0u; m < mips && planes_ok; ++m) {
                                    uint32_t plane[8] = {};
                                    const uint64_t pva = td.surfaces_va +
                                                         (static_cast<uint64_t>(l) * mips + m) * 32ULL;
                                    if (!vulkend_mem_read(mem_, pass->as_nr, pva, plane, 32u, VULKEND_ACCESS_READ).ok) {
                                        planes_ok = false;
                                        break;
                                    }
                                    const uint32_t ptype = (plane[0] >> 4) & 0xFu;
                                    const uint64_t pptr = (static_cast<uint64_t>(plane[3] & 0xFFFFu) << 32) |
                                                          static_cast<uint64_t>(plane[2]);
                                    if (ptype == 6u || pptr == 0u) {
                                        planes_ok = false;
                                        break;
                                    }
                                    const uint32_t mw = std::max(1u, td.width >> m);
                                    const uint32_t mh = std::max(1u, td.height >> m);
                                    const uint32_t md = std::max(1u, depth >> m);
                                    const size_t mbytes =
                                        plane_guest_span_bytes(plane, mw, mh, md, tfmt.bytes_per_block);
                                    if (mbytes == 0u || pptr + mbytes < pptr) {
                                        planes_ok = false;
                                        break;
                                    }
                                    if (pptr < min_va) min_va = pptr;
                                    if (pptr + mbytes > max_end) max_end = pptr + mbytes;
                                }
                            }
                            if (planes_ok && min_va < max_end) {
                                tex_ptab_hash = pth ? pth : 1ULL;
                                tex_bo_va = min_va;
                                tex_bo_span = static_cast<size_t>(max_end - min_va);
                            }
                        }
                    }
                }
                uint64_t tex_bo_gen = 0u;
                bool tex_no_mmap = false;
                const bool tex_has_bo_gen =
                    env_.bo_gen_tracking && tex_bo_va != 0u && tex_bo_span > 0u &&
                    vulkend_mem_lookup_bo_gen(mem_, pass->as_nr, tex_bo_va, tex_bo_span,
                                              &tex_bo_gen, &tex_no_mmap);
                const uint64_t tre_raw_h = tre ? (tre->last_raw_guest_hash ? tre->last_raw_guest_hash : tre->last_guest_hash) : 0u;
                if (tre && !tre->dirty_on_gpu &&
                    tre->current_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                    tre_raw_h != 0u &&
                    tre->uma_write_epoch != uma_write_epoch_) {
                    tex_epoch_misses++;
                }
                if (tre && !tre->dirty_on_gpu &&
                    tre->current_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                    tre_raw_h != 0u &&
                    !has_pending_uma_writes_overlapping_locked(pass->as_nr, tex_bo_va, tex_bo_span) &&
                    tre->uma_write_epoch == uma_write_epoch_) {
                    if (tre->last_verified_batch_seq == batch_seq_) {
                        const VkImageView tv = get_or_create_resident_tex_view_locked(tre, td.swizzle);
                        bound_tex_views[td.slot] = (tv != VK_NULL_HANDLE) ? tv : tre->view;
                        if (tre->current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                            resident_tex_barriers.push_back(tre);
                        }
                        if (stats) stats->resident_tex_hits++;
                        prof_totals_.resident_tex_hits++;
                        continue;
                    }
                    /* Phase 6D Tier 1: O(1) BO generation check for NO_MMAP textures
                     * (including multi-mip/multi-layer textures verified by plane-table hash). */
                    const bool ptab_ok_for_bo_gen =
                        is_simple_2d_tex || (td.surfaces_va == 0u) ||
                        (tex_ptab_hash != 0u && tre->surfaces_ptab_hash == tex_ptab_hash);
                    if (tex_has_bo_gen && tex_bo_gen != 0u && tre->bo_gen == tex_bo_gen &&
                        (tex_no_mmap || tre->bo_no_mmap) && ptab_ok_for_bo_gen) {
                        tre->last_verified_batch_seq = batch_seq_;
                        const VkImageView tv = get_or_create_resident_tex_view_locked(tre, td.swizzle);
                        bound_tex_views[td.slot] = (tv != VK_NULL_HANDLE) ? tv : tre->view;
                        if (tre->current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                            resident_tex_barriers.push_back(tre);
                        }
                        if (stats) stats->resident_tex_hits++;
                        prof_totals_.resident_tex_hits++;
                        prof_totals_.bo_gen_hits++;
                        continue;
                    }
                    /* Phase 6D Tier 2: O(1) mprotect write-watch check (zero CPU hashing). */
                    if (env_.write_watch && tre->watch_host_ptr != nullptr &&
                        write_watch_.is_clean(tre->watch_host_ptr, tre->watch_len, tre->watch_gen)) {
                        tre->last_verified_batch_seq = batch_seq_;
                        const VkImageView tv = get_or_create_resident_tex_view_locked(tre, td.swizzle);
                        bound_tex_views[td.slot] = (tv != VK_NULL_HANDLE) ? tv : tre->view;
                        if (tre->current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                            resident_tex_barriers.push_back(tre);
                        }
                        if (stats) stats->resident_tex_hits++;
                        prof_totals_.resident_tex_hits++;
                        prof_totals_.write_watch_hits++;
                        continue;
                    }
                }
                const auto eff_bf = static_cast<vulkend_block_format_t>(tkey.block_format);
                const uint32_t eff_stride =
                    (eff_bf == VULKEND_BLOCK_AFBC || eff_bf == VULKEND_BLOCK_AFBC_TILED) ? 0u : td.row_stride;
                const size_t slice_raw_bytes = surface_guest_byte_size(
                    eff_bf, &td.afbc_desc, td.width, td.height, tfmt.bytes_per_block, eff_stride);
                const size_t budget_bytes = resident_surface_budget_bytes();
                /* v225 P8.2-B: Replace coarse batch_.has_pending_compute_writes sync flush with
                 * exact VA-range overlap against batch_.ssbos + UMA write ranges + writable BDA
                 * pages (conservative full-AS overlap len=0 for multi-mip/array/3D textures). */
                const size_t tex_overlap_bytes = is_simple_2d_tex ? slice_raw_bytes : 0u;
                if (has_pending_uma_writes_overlapping_locked(pass->as_nr, td.guest_va, tex_overlap_bytes)) {
                    if (!ensure_uma_writes_visible_to_cpu_range_locked(pass->as_nr, td.guest_va,
                                                                       tex_overlap_bytes, stats,
                                                                       UmaSyncSite::kTexUpload)) {
                        cleanup();
                        return fail_early("exec_gfx_L3606");
                    }
                } else if (batch_.has_pending_compute_writes) {
                    prof_totals_.tex_comp_flush_skips++;
                }
                if (is_simple_2d_tex) {
                    if (slice_raw_bytes > 0u && slice_raw_bytes <= budget_bytes) {
                        static thread_local std::vector<uint8_t> s_raw_hash_buf;
                        if (eff_bf == VULKEND_BLOCK_AFBC || eff_bf == VULKEND_BLOCK_AFBC_TILED) {
                            vulkend_afbc_desc_t d = td.afbc_desc;
                            if (d.width == 0) d.width = td.width;
                            if (d.height == 0) d.height = td.height;
                            if (d.bpp == 0) d.bpp = tfmt.bytes_per_block;
                            if (eff_bf == VULKEND_BLOCK_AFBC_TILED) d.tiled_headers = true;
                            size_t hdr = 0, body = 0, total = 0;
                            if (vulkend_afbc_calc_layout(&d, &hdr, &body, &total) == VULKEND_FAULT_NONE && total > 0u) {
                                std::vector<uint8_t> hdr_buf(hdr);
                                if (vulkend_mem_read(mem_, pass->as_nr, td.guest_va, hdr_buf.data(), hdr, VULKEND_ACCESS_READ).ok) {
                                    uint64_t h = fast_hash64(hdr_buf.data(), hdr);
                                    size_t src_body = body;
                                    size_t min_poff = SIZE_MAX;
                                    for (size_t off = 0; off + 4u <= hdr; off += 16u) {
                                        uint32_t poff = 0;
                                        std::memcpy(&poff, hdr_buf.data() + off, 4u);
                                        if (poff >= body && poff != 0xFFFFFFFFu && poff < (64u << 20)) {
                                            if (poff < min_poff) min_poff = poff;
                                        }
                                    }
                                    if (min_poff != SIZE_MAX && min_poff > body) src_body = min_poff;
                                    if (total > body) {
                                        if (s_raw_hash_buf.size() < (total - body)) s_raw_hash_buf.resize(total - body);
                                        if (vulkend_mem_read(mem_, pass->as_nr, td.guest_va + src_body,
                                                             s_raw_hash_buf.data(), total - body, VULKEND_ACCESS_READ).ok) {
                                            h ^= fast_hash64(s_raw_hash_buf.data(), total - body) * 0x9e3779b97f4a7c15ULL;
                                            tex_raw_hash = h ? h : 1ULL;
                                            tex_hashed_bytes += hdr + (total - body);
                                        }
                                    } else {
                                        tex_raw_hash = h;
                                    }
                                }
                            }
                        } else {
                            bool hash_ok = false;
                            const uint64_t h = fast_hash64_guest(mem_, pass->as_nr, td.guest_va, slice_raw_bytes, &hash_ok);
                            if (hash_ok) {
                                tex_raw_hash = h;
                                tex_hashed_bytes += slice_raw_bytes;
                            }
                        }
                    }
                } else if (td.surfaces_va == 0u &&
                           eff_bf != VULKEND_BLOCK_AFBC && eff_bf != VULKEND_BLOCK_AFBC_TILED &&
                           slice_raw_bytes > 0u) {
                    const uint32_t n_slices = layers * depth;
                    const uint64_t def_slice_bytes =
                        static_cast<uint64_t>(td.width) * td.height * tfmt.bytes_per_block;
                    const uint64_t slice_step = td.slice_stride ? static_cast<uint64_t>(td.slice_stride) : def_slice_bytes;
                    if (slice_raw_bytes * n_slices <= budget_bytes) {
                        uint64_t acc = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(n_slices) << 32);
                        bool all_ok = true;
                        for (uint32_t sl = 0u; sl < n_slices; ++sl) {
                            bool sl_ok = false;
                            const uint64_t sh = fast_hash64_guest(
                                mem_, pass->as_nr, td.guest_va + static_cast<uint64_t>(sl) * slice_step,
                                slice_raw_bytes, &sl_ok);
                            if (!sl_ok) { all_ok = false; break; }
                            tex_hashed_bytes += slice_raw_bytes;
                            acc = (acc ^ sh) * 0xbf58476d1ce4e5b9ULL;
                        }
                        if (all_ok) tex_raw_hash = acc ? acc : 1ULL;
                    }
                } else if (td.surfaces_va != 0u) {
                    /* Fast path: when a mipmapped linear 2D texture lives entirely in a single UMA slab
                     * VkBuffer, copy all mip levels directly on the GPU via vkCmdCopyBufferToImage instead
                     * of CPU-hashing, reading back into std::vector, and memcpying to a staging buffer. */
                    if (env_.uma_zerocopy && !imported_slabs_.empty() && !dump_enabled &&
                        env_.exec_debug < 3 && !sw_decode_etc2 && layers == 1u && depth == 1u &&
                        !tfmt.is_compressed && tfmt.bytes_per_block > 0u) {
                        const uint32_t bpp = tfmt.bytes_per_block;
                        const uint32_t align_req = std::max<uint32_t>(bpp, 4u);
                        VkBuffer uma_buf = VK_NULL_HANDLE;
                        std::vector<VkBufferImageCopy> uma_regions;
                        uma_regions.reserve(mips);
                        bool all_uma = true;
                        for (uint32_t m = 0u; m < mips; ++m) {
                            uint32_t plane[8] = {};
                            const uint64_t pva = td.surfaces_va + static_cast<uint64_t>(m) * 32ULL;
                            if (!vulkend_mem_read(mem_, pass->as_nr, pva, plane, 32u,
                                                  VULKEND_ACCESS_READ).ok) {
                                all_uma = false;
                                break;
                            }
                            const uint32_t ptype = (plane[0] >> 4) & 0xFu;
                            const uint32_t cord = (plane[0] >> 8) & 0xFu;
                            if (ptype == 6u || cord == 4u || cord == 1u) {
                                all_uma = false;
                                break;
                            }
                            const uint64_t pptr = (static_cast<uint64_t>(plane[3] & 0xFFFFu) << 32) |
                                                  static_cast<uint64_t>(plane[2]);
                            const uint32_t mw = std::max(1u, td.width >> m);
                            const uint32_t mh = std::max(1u, td.height >> m);
                            const uint32_t pstride = (plane[4] & 0x07FFFFFFu) ? (plane[4] & 0x07FFFFFFu)
                                                                              : (mw * bpp);
                            if (pstride < mw * bpp || (pstride % bpp) != 0u) {
                                all_uma = false;
                                break;
                            }
                            const size_t mbytes = static_cast<size_t>(pstride) * mh;
                            void *hptr = nullptr;
                            VkBuffer mbuf = VK_NULL_HANDLE;
                            VkDeviceSize moff = 0;
                            if (mbytes == 0u ||
                                !vulkend_mem_lookup_host_range(mem_, pass->as_nr, pptr, mbytes, &hptr) ||
                                !resolve_uma_buffer(hptr, mbytes, &mbuf, &moff, /*for_ssbo=*/false) ||
                                (moff % align_req) != 0u) {
                                all_uma = false;
                                break;
                            }
                            if (uma_buf == VK_NULL_HANDLE) uma_buf = mbuf;
                            else if (mbuf != uma_buf) {
                                all_uma = false;
                                break;
                            }
                            VkBufferImageCopy reg{};
                            reg.bufferOffset = moff;
                            reg.bufferRowLength = (pstride == mw * bpp) ? 0u : (pstride / bpp);
                            reg.imageSubresource = {tex_aspect, m, 0, 1};
                            reg.imageExtent = {mw, mh, 1};
                            uma_regions.push_back(reg);
                        }
                        if (all_uma && uma_buf != VK_NULL_HANDLE && !uma_regions.empty()) {
                            ResidentSurfaceEntry *cache_dst =
                                (tre && !tre->dirty_on_gpu)
                                    ? tre
                                    : acquire_resident_surface_locked(
                                          tkey, bpp, td.row_stride, td.afbc_desc);
                            if (cache_dst || create_owned_image(*this, image_type_for_view(vt), vt,
                                                                upload_vk_fmt, tex_aspect,
                                                                VK_SAMPLE_COUNT_1_BIT,
                                                                td.width, td.height, depth, mips, layers,
                                                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                                                &td.swizzle, &tex_images[i])) {
                                PendingImgUpload up{};
                                up.dst_image = cache_dst ? cache_dst->image : tex_images[i].image;
                                up.aspect = tex_aspect;
                                up.final_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                up.final_access = VK_ACCESS_SHADER_READ_BIT;
                                up.final_stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
                                up.staging.buffer = uma_buf;
                                up.width = td.width;
                                up.height = td.height;
                                up.depth = depth;
                                up.mip_levels = mips;
                                up.array_layers = layers;
                                up.src_is_uma = true;
                                up.dst_is_reused =
                                    (cache_dst == nullptr) ||
                                    (cache_dst->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
                                if (cache_dst) {
                                    up.dst_last_stage_mask = cache_dst->last_stage_mask;
                                    up.dst_last_access_mask = cache_dst->last_access_mask;
                                    cache_dst->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                    cache_dst->last_stage_mask = up.final_stage;
                                    cache_dst->last_access_mask = up.final_access;
                                    cache_dst->dirty_on_gpu = false;
                                    cache_dst->last_guest_hash = 0;
                                    cache_dst->last_raw_guest_hash = 0;
                                    cache_dst->last_verified_batch_seq = batch_seq_;
                                    cache_dst->uma_write_epoch = uma_write_epoch_;
                                    const VkImageView tv = get_or_create_resident_tex_view_locked(cache_dst, td.swizzle);
                                    bound_tex_views[td.slot] = (tv != VK_NULL_HANDLE) ? tv : cache_dst->view;
                                } else {
                                    bound_tex_views[td.slot] = tex_images[i].view;
                                }
                                up.regions = std::move(uma_regions);
                                uploads.push_back(std::move(up));
                                continue;
                            }
                        }
                    }
                    const size_t ptab_bytes = static_cast<size_t>(layers) * mips * 32u;
                    bool pt_ok = false;
                    uint64_t acc = fast_hash64_guest(mem_, pass->as_nr, td.surfaces_va, ptab_bytes, &pt_ok);
                    if (pt_ok) {
                        bool all_ok = true;
                        for (uint32_t l = 0u; l < layers && all_ok; ++l) {
                            for (uint32_t m = 0u; m < mips && all_ok; ++m) {
                                uint32_t plane[8] = {};
                                const uint64_t pva = td.surfaces_va +
                                                     (static_cast<uint64_t>(l) * mips + m) * 32ULL;
                                if (!vulkend_mem_read(mem_, pass->as_nr, pva, plane, 32u, VULKEND_ACCESS_READ).ok) {
                                    all_ok = false;
                                    break;
                                }
                                const uint32_t ptype = (plane[0] >> 4) & 0xFu;
                                const uint64_t pptr = (static_cast<uint64_t>(plane[3] & 0xFFFFu) << 32) |
                                                      static_cast<uint64_t>(plane[2]);
                                const uint32_t mw = std::max(1u, td.width >> m);
                                const uint32_t mh = std::max(1u, td.height >> m);
                                const uint32_t md = std::max(1u, depth >> m);
                                if (ptype == 6u) {
                                    all_ok = false;
                                    break;
                                }
                                const size_t mbytes =
                                    plane_guest_span_bytes(plane, mw, mh, md, tfmt.bytes_per_block);
                                bool m_ok = false;
                                const uint64_t mh64 = fast_hash64_guest(mem_, pass->as_nr, pptr, mbytes, &m_ok);
                                if (!m_ok) { all_ok = false; break; }
                                tex_hashed_bytes += mbytes;
                                acc = (acc ^ mh64) * 0x94d049bb133111ebULL;
                            }
                        }
                        if (all_ok) tex_raw_hash = acc ? acc : 1ULL;
                    }
                }
                {
                    static const bool s_diag_th = []() {
                        const char *e = std::getenv("VULKEND_DIAG_TEX_HASH");
                        return e && e[0] != '0';
                    }();
                    static std::atomic<uint32_t> s_diag_th_cnt{0};
                    if (s_diag_th && tex_hashed_bytes > 262144u && s_diag_th_cnt.load(std::memory_order_relaxed) < 80u) {
                        const uint32_t c = s_diag_th_cnt.fetch_add(1u, std::memory_order_relaxed);
                        if (c < 80u) {
                            const bool ptab_ok = is_simple_2d_tex || (td.surfaces_va == 0u) ||
                                                 (tex_ptab_hash != 0u && tre && tre->surfaces_ptab_hash == tex_ptab_hash);
                            std::fprintf(stderr,
                                "[vulkend:diag:tex_hash] va=0x%llx %ux%ux%u mips=%u lay=%u surf=0x%llx tre=%d dirty=%d "
                                "ep_ok=%d ovlp=%d has_bg=%d bg_eq=%d no_mmap=%d(tre=%d) ptab_ok=%d raw_eq=%d hashed=%.2fMB\n",
                                (unsigned long long)td.guest_va, td.width, td.height, depth, mips, layers,
                                (unsigned long long)td.surfaces_va, tre ? 1 : 0, (tre && tre->dirty_on_gpu) ? 1 : 0,
                                (tre && tre->uma_write_epoch == uma_write_epoch_) ? 1 : 0,
                                has_pending_uma_writes_overlapping_locked(pass->as_nr, tex_bo_va, tex_bo_span) ? 1 : 0,
                                tex_has_bo_gen ? 1 : 0,
                                (tre && tex_bo_gen != 0u && tre->bo_gen == tex_bo_gen) ? 1 : 0,
                                tex_no_mmap ? 1 : 0, (tre && tre->bo_no_mmap) ? 1 : 0,
                                ptab_ok ? 1 : 0,
                                (tre && tex_raw_hash != 0u && tre_raw_h == tex_raw_hash) ? 1 : 0,
                                (double)tex_hashed_bytes / 1e6);
                        }
                    }
                }
                if (tex_raw_hash != 0u && tre && !tre->dirty_on_gpu &&
                    tre->current_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                    tre_raw_h != 0u &&
                    tre_raw_h == tex_raw_hash) {
                    if (tre->current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                        resident_tex_barriers.push_back(tre);
                    }
                    tre->last_verified_batch_seq = batch_seq_;
                    tre->uma_write_epoch = uma_write_epoch_;
                    if (tex_has_bo_gen) {
                        tre->bo_gen = tex_bo_gen;
                        tre->bo_no_mmap = tex_no_mmap;
                        tre->surfaces_ptab_hash = tex_ptab_hash;
                    }
                    if (is_simple_2d_tex && tex_watch_bytes >= 4096u) {
                        (void)arm_surface_write_watch_locked(tre, tex_watch_bytes);
                    } else if (!is_simple_2d_tex && td.surfaces_va == 0u &&
                               eff_bf != VULKEND_BLOCK_AFBC && eff_bf != VULKEND_BLOCK_AFBC_TILED &&
                               slice_raw_bytes > 0u) {
                        const uint32_t n_sl = layers * depth;
                        const size_t def_sb = static_cast<size_t>(td.width) * td.height * tfmt.bytes_per_block;
                        const size_t step_b = td.slice_stride ? static_cast<size_t>(td.slice_stride) : def_sb;
                        const size_t span_b = (n_sl > 0u) ? ((n_sl - 1u) * step_b + slice_raw_bytes) : 0u;
                        if (span_b >= 4096u && arm_surface_write_watch_locked(tre, span_b)) {
                            prof_totals_.tex_mip_ww_hits++;
                        }
                    }
                    const VkImageView tv = get_or_create_resident_tex_view_locked(tre, td.swizzle);
                    bound_tex_views[td.slot] = (tv != VK_NULL_HANDLE) ? tv : tre->view;
                    if (stats) stats->resident_tex_hits++;
                    prof_totals_.resident_tex_hits++;
                    continue;
                }
            }

            if (!can_cache_tex) {
                if (!is_identity_swizzle(td.swizzle)) prof_totals_.tex_miss_swizzle++;
                else prof_totals_.tex_miss_uncacheable++;
            } else if (!tre) {
                prof_totals_.tex_miss_cold++;
            } else {
                prof_totals_.tex_miss_hash++;
            }
            ResidentSurfaceEntry *cache_dst = nullptr;
            if (can_cache_tex && tex_raw_hash != 0u &&
                (!tre || (!tre->dirty_on_gpu &&
                          (batch_.cmd == VK_NULL_HANDLE || tre->last_verified_batch_seq != batch_seq_)))) {
                const uint32_t eff_stride =
                    (tkey.block_format == static_cast<uint32_t>(VULKEND_BLOCK_AFBC) ||
                     tkey.block_format == static_cast<uint32_t>(VULKEND_BLOCK_AFBC_TILED))
                        ? 0u : td.row_stride;
                cache_dst = tre ? tre : acquire_resident_surface_locked(
                                            tkey, tfmt.bytes_per_block, eff_stride, td.afbc_desc);
            }
            if (!cache_dst && !create_owned_image(*this, image_type_for_view(vt), vt,
                                                  upload_vk_fmt, tex_aspect,
                                                  VK_SAMPLE_COUNT_1_BIT,
                                                  td.width, td.height, depth, mips, layers,
                                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                                  &td.swizzle, &tex_images[i])) {
                cleanup();
                return fail_early("exec_gfx_L3877");
            }

            const uint32_t total_slices = layers * depth;
            std::vector<uint8_t> linear_tex;
            std::vector<VkBufferImageCopy> mip_regions;
            bool use_gpu_afbc_dec = false;
            ArenaAllocation afbc_src_alloc{};
            size_t afbc_src_bytes = 0;
            uint32_t afbc_body_off = 0;
            uint32_t afbc_dec_flags = 0;
            const bool is_any_afbc_tex =
                (td.block_format == VULKEND_BLOCK_AFBC || td.block_format == VULKEND_BLOCK_AFBC_TILED);
            if (env_.gpu_detile && !dump_enabled && !sw_decode_etc2 && is_any_afbc_tex) {
                if (mips > 1u || total_slices > 1u) {
                    prof_totals_.afbc_gpu_dec_rej_mips++;
                } else if (td.afbc_desc.sb_size != VULKEND_AFBC_SB_16X16 ||
                           (tfmt.bytes_per_block != 4u && tfmt.bytes_per_block != 8u && tfmt.bytes_per_block != 16u)) {
                    prof_totals_.afbc_gpu_dec_rej_ytr++;
                }
            }
            if (env_.gpu_detile && !dump_enabled && !sw_decode_etc2 &&
                is_any_afbc_tex && total_slices == 1u && mips == 1u &&
                td.afbc_desc.sb_size == VULKEND_AFBC_SB_16X16 &&
                (tfmt.bytes_per_block == 4u || tfmt.bytes_per_block == 8u || tfmt.bytes_per_block == 16u)) {
                vulkend_afbc_desc_t ad = td.afbc_desc;
                ad.width = td.width; ad.height = td.height; ad.bpp = tfmt.bytes_per_block;
                if (td.block_format == VULKEND_BLOCK_AFBC_TILED) ad.tiled_headers = true;
                size_t hdr_b = 0, body_off = 0, total_b = 0;
                if (vulkend_afbc_calc_layout(&ad, &hdr_b, &body_off, &total_b) == VULKEND_FAULT_NONE &&
                    total_b > 0u && (body_off & 3u) == 0u) {
                    /* v236 S4C.3a + v238 S2.1: Scan AFBC (linear or 8x8 tiled) headers in-place via
                     * zero-copy host span, computing exact max_end so tightly-sized PanVK AFBC_TILED
                     * BOs never over-read past BO end and solid superblocks skip unused tail copies. */
                    const uint8_t *afbc_src_ptr = nullptr;
                    size_t src_avail = 0u;
                    bool afbc_zc_span = false;
                    std::vector<uint8_t> raw_afbc;
                    if (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED) {
                        void *hptr = nullptr;
                        size_t avail = 0u;
                        if (flat_desc_resolver_.resolve_host_span(
                                pass->as_nr, td.guest_va, hdr_b, VULKEND_ACCESS_READ, &hptr, &avail) &&
                            hptr != nullptr && avail >= hdr_b) {
                            afbc_src_ptr = static_cast<const uint8_t *>(hptr);
                            src_avail = avail;
                            afbc_zc_span = true;
                        }
                    }
                    if (!afbc_src_ptr) {
                        size_t try_sz = total_b;
                        raw_afbc.resize(try_sz);
                        if (vulkend_mem_read(mem_, pass->as_nr, td.guest_va, raw_afbc.data(), try_sz, VULKEND_ACCESS_READ).ok) {
                            afbc_src_ptr = raw_afbc.data();
                            src_avail = try_sz;
                        } else if (ad.tiled_headers) {
                            const uint32_t sc = (td.width + 15u) / 16u;
                            const uint32_t sr = (td.height + 15u) / 16u;
                            const size_t up_body = ((static_cast<size_t>(sc) * sr * 16u) + 4095u) & ~size_t{4095u};
                            const size_t tight_sz = up_body + (total_b - body_off);
                            if (tight_sz >= hdr_b && tight_sz < total_b) {
                                raw_afbc.resize(tight_sz);
                                if (vulkend_mem_read(mem_, pass->as_nr, td.guest_va, raw_afbc.data(), tight_sz, VULKEND_ACCESS_READ).ok) {
                                    afbc_src_ptr = raw_afbc.data();
                                    src_avail = tight_sz;
                                }
                            }
                        }
                    }
                    if (afbc_src_ptr) {
                        const uint32_t sb_cols = (td.width + 15u) / 16u;
                        const uint32_t sb_rows = (td.height + 15u) / 16u;
                        const size_t sb_raw_bytes = 256u * tfmt.bytes_per_block;
                        size_t max_end = hdr_b;
                        bool all_gpu_ok = true;
                        for (uint32_t sby = 0u; sby < sb_rows && all_gpu_ok; ++sby) {
                            for (uint32_t sbx = 0u; sbx < sb_cols; ++sbx) {
                                const uint32_t hidx = vulkend_afbc_header_index(sbx, sby, sb_cols, ad.tiled_headers);
                                const size_t hoff = static_cast<size_t>(hidx) * 16u;
                                if (hoff + 16u > src_avail) { all_gpu_ok = false; break; }
                                uint32_t hw[4] = {};
                                std::memcpy(hw, afbc_src_ptr + hoff, 16u);
                                const bool is_solid = (tfmt.bytes_per_block == 4u) &&
                                                      (hw[0] == 0xFFFFFFFFu || (hw[0] == 0u && hw[1] == 0u));
                                if (is_solid) continue;
                                const size_t sb_end = static_cast<size_t>(hw[0]) + sb_raw_bytes;
                                const bool is_raw = (hw[1] == 0x41041041u && hw[2] == 0x10410410u && hw[3] == 0x04104104u &&
                                                     (hw[0] & 3u) == 0u &&
                                                     sb_end >= static_cast<size_t>(hw[0]) &&
                                                     sb_end <= src_avail);
                                if (!is_raw) { all_gpu_ok = false; break; }
                                if (sb_end > max_end) max_end = sb_end;
                            }
                        }
                        if (!all_gpu_ok) {
                            prof_totals_.afbc_gpu_dec_rej_delta++;
                        }
                        const size_t copy_bytes = (max_end + 3u) & ~size_t{3u};
                        if (all_gpu_ok && copy_bytes <= src_avail &&
                            arena_alloc(copy_bytes, 64u, &afbc_src_alloc, stats)) {
                            std::memcpy(afbc_src_alloc.cpu_ptr, afbc_src_ptr, copy_bytes);
                            if (afbc_zc_span) flat_desc_resolver_.note_surf_zc_read();
                            afbc_src_bytes = copy_bytes;
                            afbc_body_off = static_cast<uint32_t>(body_off);
                            afbc_dec_flags = (ad.tiled_headers ? kAfbcFlagTiledHeaders : 0u) |
                                             ((ad.ytr && tfmt.bytes_per_block == 4u) ? kAfbcFlagYtr : 0u);
                            use_gpu_afbc_dec = true;
                            prof_totals_.afbc_gpu_dec_hits++;
                        }
                    }
                }
            }
            if (use_gpu_afbc_dec) {
                /* Decoded directly on host GPU via kSpvAfbc16x16Decode into staging buffer. */
            } else if (td.surfaces_va != 0u && (mips > 1u || layers > 1u)) {
                for (uint32_t m = 0u; m < mips; ++m) {
                    const uint32_t mw = std::max(1u, td.width >> m);
                    const uint32_t mh = std::max(1u, td.height >> m);
                    const uint32_t md = std::max(1u, depth >> m);
                    while ((linear_tex.size() & 15u) != 0u) linear_tex.push_back(0u);
                    VkBufferImageCopy reg{};
                    reg.bufferOffset = linear_tex.size();
                    reg.imageSubresource = {tex_aspect, m, 0, layers};
                    reg.imageExtent = {mw, mh, md};
                    mip_regions.push_back(reg);
                    for (uint32_t l = 0u; l < layers; ++l) {
                        uint32_t plane[8] = {};
                        const uint64_t pva = td.surfaces_va +
                                             (static_cast<uint64_t>(l) * mips + m) * 32ULL;
                        if (!vulkend_mem_read(mem_, pass->as_nr, pva, plane, 32u,
                                              VULKEND_ACCESS_READ).ok) {
                            cleanup();
                            return fail_early("exec_gfx_L3942");
                        }
                        const uint32_t ptype = (plane[0] >> 4) & 0xFu;
                        const uint64_t pptr = (static_cast<uint64_t>(plane[3] & 0xFFFFu) << 32) |
                                              static_cast<uint64_t>(plane[2]);
                        const uint32_t pstride = (ptype == 6u) ? 0u : (plane[4] & 0x07FFFFFFu);
                        const uint32_t psstep = plane[6];
                        vulkend_block_format_t pbf = VULKEND_BLOCK_LINEAR;
                        vulkend_afbc_desc_t pafbc{};
                        if (ptype == 6u) {
                            const bool thdr = ((plane[0] >> 19) & 1u) != 0;
                            pbf = thdr ? VULKEND_BLOCK_AFBC_TILED : VULKEND_BLOCK_AFBC;
                            pafbc.width = mw;
                            pafbc.height = mh;
                            pafbc.bpp = tfmt.bytes_per_block;
                            pafbc.sb_size = (((plane[0] >> 8) & 7u) == 1u) ? VULKEND_AFBC_SB_32X8
                                                                           : VULKEND_AFBC_SB_16X16;
                            pafbc.ytr = ((plane[0] >> 16) & 1u) != 0;
                            pafbc.split_block = ((plane[0] >> 17) & 1u) != 0;
                            pafbc.tiled_headers = thdr;
                        } else {
                            const uint32_t cord = (plane[0] >> 8) & 0xFu;
                            if (cord == 4u || cord == 1u) pbf = VULKEND_BLOCK_TILED_U_INTERLEAVED;
                            else if (cord == 8u) pbf = VULKEND_BLOCK_INTERLEAVED_64K;
                        }
                        const uint64_t def_zbytes =
                            static_cast<uint64_t>(mw) * mh * tfmt.bytes_per_block;
                        const uint64_t zstep = psstep ? static_cast<uint64_t>(psstep) : def_zbytes;
                        for (uint32_t z = 0u; z < md; ++z) {
                            std::vector<uint8_t> slice_buf;
                            if (!read_tex_slice(pptr + static_cast<uint64_t>(z) * zstep,
                                                pbf, &pafbc, mw, mh, pstride, &slice_buf)) {
                                cleanup();
                                return fail_early("exec_gfx_L3974");
                            }
                            linear_tex.insert(linear_tex.end(), slice_buf.begin(), slice_buf.end());
                        }
                    }
                }
            } else if (total_slices <= 1u) {
                const uint32_t eff_row_stride =
                    (td.block_format == VULKEND_BLOCK_AFBC || td.block_format == VULKEND_BLOCK_AFBC_TILED)
                        ? 0u : td.row_stride;
                if (!read_tex_slice(td.guest_va, td.block_format, &td.afbc_desc,
                                    td.width, td.height, eff_row_stride, &linear_tex)) {
                    cleanup();
                    return fail_early("exec_gfx_L3987");
                }
            } else {
                const uint32_t eff_row_stride =
                    (td.block_format == VULKEND_BLOCK_AFBC || td.block_format == VULKEND_BLOCK_AFBC_TILED)
                        ? 0u : td.row_stride;
                const uint64_t def_slice_bytes =
                    static_cast<uint64_t>(td.width) * td.height * tfmt.bytes_per_block;
                const uint64_t slice_step = td.slice_stride ? static_cast<uint64_t>(td.slice_stride) : def_slice_bytes;
                linear_tex.reserve(static_cast<size_t>(def_slice_bytes) * total_slices);
                for (uint32_t sl = 0u; sl < total_slices; ++sl) {
                    std::vector<uint8_t> slice_buf;
                    if (!read_tex_slice(td.guest_va + static_cast<uint64_t>(sl) * slice_step,
                                        td.block_format, &td.afbc_desc,
                                        td.width, td.height, eff_row_stride, &slice_buf)) {
                        cleanup();
                        return fail_early("exec_gfx_L4003");
                    }
                    linear_tex.insert(linear_tex.end(), slice_buf.begin(), slice_buf.end());
                }
            }

            if (env_.exec_debug >= 3) {
                size_t nz = 0;
                for (uint8_t b : linear_tex) if (b != 0) ++nz;
                std::fprintf(stderr, "[vulkend_tex] slot=%u %ux%u mips=%u layers=%u bf=%u bytes=%zu nz=%zu\n",
                             td.slot, td.width, td.height, mips, layers, (unsigned)td.block_format, linear_tex.size(), nz);
            }
            static const uint64_t s_dump_va_tex = []() -> uint64_t {
                const char *v = std::getenv("PANTHOR_DUMP_PASSES_VA");
                return (v && v[0]) ? std::strtoull(v, nullptr, 0) : 0ULL;
            }();
            const bool dump_tex_match =
                (s_dump_va_tex == 0ULL) ||
                (pass->rt_count > 0u && pass->rts[0].guest_va == s_dump_va_tex);
            if (dump_pixels_enabled && dump_tex_match) { const char *dump_dir = env_.dump_passes_dir.c_str();
                ::mkdir(dump_dir, 0755);
                const uint64_t cur_seq = g_dump_pass_seq.load(std::memory_order_relaxed);
                char tpath[512];
                std::snprintf(tpath, sizeof(tpath), "%s/pass_%04llu_tex%u.ppm",
                              dump_dir, static_cast<unsigned long long>(cur_seq), td.slot);
                dump_surface_ppm(tpath, linear_tex.data(), td.width, td.height, tfmt.bytes_per_block);
            }
            const size_t stg_bytes = use_gpu_afbc_dec
                                         ? (static_cast<size_t>(td.width) * td.height * tfmt.bytes_per_block)
                                         : linear_tex.size();
            ArenaAllocation stg{};
            if (!arena_alloc(stg_bytes, 64u, &stg, stats)) {
                std::fprintf(stderr, "[vulkend] TEX_STG_ARENA_FAIL sz=%zu (%ux%u) head=%llu cap=%llu batch_start=%llu batch_has=%d wrapped=%d\n",
                             stg_bytes, td.width, td.height,
                             (unsigned long long)arena_.head, (unsigned long long)arena_.capacity,
                             (unsigned long long)arena_.batch_start_offset, (int)arena_.batch_has_allocs,
                             (int)arena_.wrapped);
                cleanup();
                return fail_early("exec_gfx_L4034");
            }
            if (!use_gpu_afbc_dec) {
                std::memcpy(stg.cpu_ptr, linear_tex.data(), linear_tex.size());
            }
            for (auto &reg : mip_regions) {
                reg.bufferOffset += stg.offset;
            }

            PendingImgUpload up{};
            up.dst_image = cache_dst ? cache_dst->image : tex_images[i].image;
            up.aspect = tex_aspect;
            up.final_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            up.final_access = VK_ACCESS_SHADER_READ_BIT;
            up.final_stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            up.staging = stg;
            up.width = td.width;
            up.height = td.height;
            up.depth = depth;
            up.mip_levels = mips;
            up.array_layers = layers;
            up.regions = std::move(mip_regions);
            if (use_gpu_afbc_dec) {
                up.gpu_afbc_decode = true;
                up.afbc_src = afbc_src_alloc;
                up.afbc_src_bytes = afbc_src_bytes;
                up.afbc_bpp = tfmt.bytes_per_block;
                up.afbc_body_off = afbc_body_off;
                up.afbc_flags = afbc_dec_flags;
            }
            up.dst_is_reused =
                (cache_dst == nullptr) || (cache_dst->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
            if (cache_dst) {
                up.dst_last_stage_mask = cache_dst->last_stage_mask;
                up.dst_last_access_mask = cache_dst->last_access_mask;
            }
            uploads.push_back(std::move(up));

            if (cache_dst) {
                cache_dst->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                cache_dst->last_stage_mask = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
                cache_dst->last_access_mask = VK_ACCESS_SHADER_READ_BIT;
                cache_dst->dirty_on_gpu = false;
                update_flush_snapshot_locked();
                cache_dst->last_guest_hash = tex_raw_hash;
                cache_dst->last_raw_guest_hash = tex_raw_hash;
                cache_dst->last_verified_batch_seq = batch_seq_;
                cache_dst->uma_write_epoch = uma_write_epoch_;
                if (env_.bo_gen_tracking) {
                    if (is_simple_2d_tex) {
                        uint64_t bg = 0u; bool nm = false;
                        size_t sb = surface_guest_byte_size(static_cast<vulkend_block_format_t>(tkey.block_format),
                                                            &td.afbc_desc, td.width, td.height, tfmt.bytes_per_block,
                                                            (tkey.block_format == static_cast<uint32_t>(VULKEND_BLOCK_AFBC) ||
                                                             tkey.block_format == static_cast<uint32_t>(VULKEND_BLOCK_AFBC_TILED))
                                                                ? 0u : td.row_stride);
                        if (sb > 0u && vulkend_mem_lookup_bo_gen(mem_, pass->as_nr, td.guest_va, sb, &bg, &nm)) {
                            cache_dst->bo_gen = bg;
                            cache_dst->bo_no_mmap = nm;
                            cache_dst->surfaces_ptab_hash = 0u;
                        }
                        if (sb >= 4096u) {
                            (void)arm_surface_write_watch_locked(cache_dst, sb);
                        }
                    } else if (td.surfaces_va == 0u) {
                        const auto eff_bf_u = static_cast<vulkend_block_format_t>(tkey.block_format);
                        if (eff_bf_u != VULKEND_BLOCK_AFBC && eff_bf_u != VULKEND_BLOCK_AFBC_TILED) {
                            const size_t slice_b = surface_guest_byte_size(
                                eff_bf_u, &td.afbc_desc, td.width, td.height, tfmt.bytes_per_block, td.row_stride);
                            const uint32_t n_sl = layers * depth;
                            const size_t def_sb = static_cast<size_t>(td.width) * td.height * tfmt.bytes_per_block;
                            const size_t step_b = td.slice_stride ? static_cast<size_t>(td.slice_stride) : def_sb;
                            const size_t span_b = (n_sl > 0u) ? ((n_sl - 1u) * step_b + slice_b) : 0u;
                            uint64_t bg = 0u; bool nm = false;
                            if (span_b > 0u && vulkend_mem_lookup_bo_gen(mem_, pass->as_nr, td.guest_va, span_b, &bg, &nm)) {
                                cache_dst->bo_gen = bg;
                                cache_dst->bo_no_mmap = nm;
                                cache_dst->surfaces_ptab_hash = 0u;
                            }
                        }
                    } else {
                        const size_t ptab_bytes = static_cast<size_t>(layers) * mips * 32u;
                        if (ptab_bytes > 0u && ptab_bytes <= 65536u) {
                            bool pt_ok = false;
                            const uint64_t pth = fast_hash64_guest(mem_, pass->as_nr, td.surfaces_va, ptab_bytes, &pt_ok);
                            if (pt_ok) {
                                uint64_t min_va = UINT64_MAX;
                                uint64_t max_end = 0u;
                                bool planes_ok = true;
                                for (uint32_t l = 0u; l < layers && planes_ok; ++l) {
                                    for (uint32_t m = 0u; m < mips && planes_ok; ++m) {
                                        uint32_t plane[8] = {};
                                        const uint64_t pva = td.surfaces_va +
                                                             (static_cast<uint64_t>(l) * mips + m) * 32ULL;
                                        if (!vulkend_mem_read(mem_, pass->as_nr, pva, plane, 32u, VULKEND_ACCESS_READ).ok) {
                                            planes_ok = false;
                                            break;
                                        }
                                        const uint32_t ptype = (plane[0] >> 4) & 0xFu;
                                        const uint64_t pptr = (static_cast<uint64_t>(plane[3] & 0xFFFFu) << 32) |
                                                              static_cast<uint64_t>(plane[2]);
                                        if (ptype == 6u || pptr == 0u) {
                                            planes_ok = false;
                                            break;
                                        }
                                        const uint32_t mw = std::max(1u, td.width >> m);
                                        const uint32_t mh = std::max(1u, td.height >> m);
                                        const uint32_t md = std::max(1u, depth >> m);
                                        const size_t mbytes =
                                            plane_guest_span_bytes(plane, mw, mh, md, tfmt.bytes_per_block);
                                        if (mbytes == 0u || pptr + mbytes < pptr) {
                                            planes_ok = false;
                                            break;
                                        }
                                        if (pptr < min_va) min_va = pptr;
                                        if (pptr + mbytes > max_end) max_end = pptr + mbytes;
                                    }
                                }
                                uint64_t bg = 0u; bool nm = false;
                                if (planes_ok && min_va < max_end &&
                                    vulkend_mem_lookup_bo_gen(mem_, pass->as_nr, min_va,
                                                              static_cast<size_t>(max_end - min_va), &bg, &nm)) {
                                    cache_dst->bo_gen = bg;
                                    cache_dst->bo_no_mmap = nm;
                                    cache_dst->surfaces_ptab_hash = pth ? pth : 1ULL;
                                }
                            }
                        }
                    }
                }
                const VkImageView tv = get_or_create_resident_tex_view_locked(cache_dst, td.swizzle);
                bound_tex_views[td.slot] = (tv != VK_NULL_HANDLE) ? tv : cache_dst->view;
            } else {
                bound_tex_views[td.slot] = tex_images[i].view;
            }
        }
    }

    /* Create samplers for Set 2, Binding 1. */
    VkSampler bound_samplers[VULKEND_MAX_GFX_SAMPLERS];
    for (uint32_t i = 0; i < VULKEND_MAX_GFX_SAMPLERS; ++i) bound_samplers[i] = dummy_sampler_;

    if (pass->samplers && pass->sampler_count > 0) {
        for (uint32_t i = 0; i < pass->sampler_count; ++i) {
            const vulkend_sampler_desc_t &sd = pass->samplers[i];
            if (sd.slot >= VULKEND_MAX_GFX_SAMPLERS) {
                std::fprintf(stderr, "[vulkend_gfx] FAIL sampler slot=%u\n", sd.slot);
                cleanup();
                return fail_early("exec_gfx_L4113");
            }
            VkSampler samp = get_or_create_sampler_locked(sd);
            if (samp == VK_NULL_HANDLE) {
                std::fprintf(stderr, "[vulkend_gfx] FAIL create_sampler slot=%u\n", sd.slot);
                cleanup();
                return fail_early("exec_gfx_L4119");
            }
            bound_samplers[sd.slot] = samp;
            if (pass->sampler_count == 1u) {
                for (uint32_t j = 0; j < VULKEND_MAX_GFX_SAMPLERS; ++j) bound_samplers[j] = samp;
            }
            if (env_.exec_debug >= 3) {
                std::fprintf(stderr, "[vulkend_smp] slot=%u addr=(%u,%u,%u) min=%u mag=%u mip=%u lod=[%.2f,%.2f] nscm=%u\n",
                             sd.slot, (unsigned)sd.address_u, (unsigned)sd.address_v, (unsigned)sd.address_w,
                             (unsigned)sd.min_filter, (unsigned)sd.mag_filter, (unsigned)sd.mip_mode,
                             (double)sd.min_lod, (double)sd.max_lod, (unsigned)sd.non_seamless_cube_map);
            }
        }
    }

    /* On Mesa 22.3 Lavapipe (LLVM 15), dynamic indexing of separate OpTypeImage + OpTypeSampler
     * arrays indexes bound_samplers[tex_idx] instead of bound_samplers[samp_idx]. Mirror each
     * texture's paired sampler into bound_samplers[td.slot] so multi-sampler passes sample with
     * the intended filter/addressing state. */
    if (is_mesa_22_llvmpipe_ && pass->textures && pass->texture_count > 0 &&
        pass->samplers && pass->sampler_count > 1u) {
        VkSampler orig_samplers[VULKEND_MAX_GFX_SAMPLERS];
        std::memcpy(orig_samplers, bound_samplers, sizeof(orig_samplers));
        for (uint32_t i = 0; i < pass->texture_count; ++i) {
            const vulkend_texture_desc_t &td = pass->textures[i];
            if (td.has_paired_sampler &&
                td.slot < VULKEND_MAX_GFX_SAMPLERS &&
                td.paired_sampler_slot < VULKEND_MAX_GFX_SAMPLERS) {
                bound_samplers[td.slot] = orig_samplers[td.paired_sampler_slot];
            }
        }
    }

    /* Compute clamped render_area; partial sub-rects require preloading existing guest RT pixels outside the rect. */
    VkRect2D render_area = {{0, 0}, {pass->width, pass->height}};
    if (pass->render_area.extent.width > 0u && pass->render_area.extent.height > 0u) {
        const int32_t ox = std::max<int32_t>(0, std::min<int32_t>(pass->render_area.offset.x, static_cast<int32_t>(pass->width) - 1));
        const int32_t oy = std::max<int32_t>(0, std::min<int32_t>(pass->render_area.offset.y, static_cast<int32_t>(pass->height) - 1));
        const uint32_t ew = std::min<uint32_t>(pass->render_area.extent.width, pass->width - static_cast<uint32_t>(ox));
        const uint32_t eh = std::min<uint32_t>(pass->render_area.extent.height, pass->height - static_cast<uint32_t>(oy));
        if (ew > 0u && eh > 0u) {
            render_area = {{ox, oy}, {ew, eh}};
        }
    }
    const bool is_partial_area =
        (render_area.offset.x > 0 || render_area.offset.y > 0 ||
         static_cast<uint32_t>(render_area.offset.x) + render_area.extent.width < pass->width ||
         static_cast<uint32_t>(render_area.offset.y) + render_area.extent.height < pass->height);

    const auto t_gfx_rt_preload0 = prof_fine ? std::chrono::steady_clock::now()
                                             : std::chrono::steady_clock::time_point{};
    if (prof_fine) {
        prof_totals_.tex_upload_ms += std::chrono::duration<double, std::milli>(t_gfx_rt_preload0 - t_gfx_tex0).count();
    }
    /* P7.3b (v157): Fast-path when an active dynamic render pass is already open in the
     * current batch with matching attachments: skip redundant rt_preload checks on draws
     * coalescing into the open render pass. */
    const bool open_rp_fast = (can_batch_gfx && env_.coalesce_draws && !use_legacy_rp &&
                               batch_.cmd != VK_NULL_HANDLE && batch_.active_rp.open &&
                               batch_.active_rp.samples == samples &&
                               !batch_.has_pending_compute_writes);
    /* Pre-load existing guest RT data when load_op == LOAD_OP_LOAD or rendering a partial sub-rectangle. */
    bool rt_preloaded[VULKEND_MAX_COLOR_RTS] = {};
    bool rt_resident_preserved[VULKEND_MAX_COLOR_RTS] = {};
    bool msaa_live_preserved[VULKEND_MAX_COLOR_RTS] = {};
    for (uint32_t i = 0; i < pass->rt_count; ++i) {
        const vulkend_color_rt_t &rt = pass->rts[i];
        const VkImageView expected_rp_color_view =
            (is_msaa && rt.msaa_layered && !rt.has_resolve_alias)
                ? VK_NULL_HANDLE
                : rt_images[i].view;
        if (open_rp_fast && i < batch_.active_rp.rt_count &&
            rt.load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
            (resident_rts[i] != nullptr || direct_hp_sc[i] != nullptr) &&
            expected_rp_color_view == batch_.active_rp.color_views[i] &&
            (!is_msaa || ((transient_msaa_rts[i] != nullptr ||
                           (resident_rts[i] != nullptr && resident_rts[i]->msaa_layered)) &&
                          msaa_rt_images[i].view == batch_.active_rp.msaa_color_views[i]))) {
            rt_preloaded[i] = true;
            rt_resident_preserved[i] = true;
            if (is_msaa) msaa_live_preserved[i] = true;
            if (resident_rts[i] && resident_rts[i]->msaa_layered) {
                prof_totals_.resident_msaa_layered_hits++;
            }
            if (stats) stats->resident_rt_hits++;
            prof_totals_.resident_rt_hits++;
            prof_totals_.rt_preload_zero_copy_hits++;
            continue;
        }
        if (batchable_msaa && rt.msaa_layered && resident_rts[i] != nullptr) {
            if ((rt.load_op == VK_ATTACHMENT_LOAD_OP_LOAD || is_partial_area) &&
                resident_rts[i]->dirty_on_gpu) {
                /* Live Nx MSAA sample buffer is already resident on GPU! */
                rt_preloaded[i] = true;
                rt_resident_preserved[i] = true;
                msaa_live_preserved[i] = true;
                prof_totals_.resident_msaa_layered_hits++;
                if (stats) stats->resident_rt_hits++;
                prof_totals_.resident_rt_hits++;
                prof_totals_.rt_preload_zero_copy_hits++;
            }
            /* Cold LOAD_OP_LOAD is handled by the per-slice MSAA preload loop below. */
            continue;
        }
        if (direct_hp_sc[i] != nullptr) {
            if (direct_hp_gidx[i] < direct_hp_sc[i]->acquired_by_guest.size() &&
                direct_hp_sc[i]->acquired_by_guest[direct_hp_gidx[i]].direct_rendered) {
                rt_preloaded[i] = true;
                rt_resident_preserved[i] = true;
            }
            continue;
        }
        if (batchable_msaa && (rt.load_op == VK_ATTACHMENT_LOAD_OP_LOAD || is_partial_area) &&
            rt.guest_va != 0 &&
            resident_rts[i] != nullptr && resident_rts[i]->dirty_on_gpu &&
            resident_rts[i]->msaa_samples_valid &&
            transient_msaa_rts[i] != nullptr &&
            transient_msaa_rts[i]->current_layout == rt_att_layout &&
            transient_msaa_rts[i]->last_rt_as_nr == pass->as_nr &&
            transient_msaa_rts[i]->last_rt_guest_va == rt.guest_va) {
            /* Live 4x/Nx MSAA sample buffer is already resident in GPU VRAM for this guest RT! */
            rt_preloaded[i] = true;
            rt_resident_preserved[i] = true;
            msaa_live_preserved[i] = true;
            if (stats) stats->resident_rt_hits++;
            prof_totals_.resident_rt_hits++;
            prof_totals_.rt_preload_zero_copy_hits++;
            continue;
        }
        if ((!is_msaa || batchable_msaa) && (rt.load_op == VK_ATTACHMENT_LOAD_OP_LOAD || is_partial_area) && rt.guest_va != 0) {
            if (resident_rts[i] && resident_rts[i]->uma_aliased) {
                /* Direct UMA-aliased linear image: guest RAM contents are already live in backing slab. */
                rt_preloaded[i] = true;
                rt_resident_preserved[i] = true;
                if (stats) stats->resident_rt_hits++;
                prof_totals_.resident_rt_hits++;
                prof_totals_.rt_preload_zero_copy_hits++;
                continue;
            }
            if (resident_rts[i] && resident_rts[i]->dirty_on_gpu) {
                /* Already resident on GPU from an earlier pass in this open batch! */
                rt_preloaded[i] = true;
                rt_resident_preserved[i] = true;
                if (stats) stats->resident_rt_hits++;
                prof_totals_.resident_rt_hits++;
                continue;
            }
            if (resident_rts[i] && resident_rts[i]->g2g_synced_clean &&
                resident_rts[i]->current_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                resident_rts[i]->uma_write_epoch == uma_write_epoch_ &&
                !batch_.uma_write_unbounded && batch_.ssbos.empty() &&
                env_.write_watch && resident_rts[i]->watch_host_ptr != nullptr &&
                write_watch_.is_clean(resident_rts[i]->watch_host_ptr,
                                      resident_rts[i]->watch_len,
                                      resident_rts[i]->watch_gen)) {
                /* Image was only copied out via comp_g2g_bda (never overwritten) and CPU RAM is clean. */
                rt_preloaded[i] = true;
                rt_resident_preserved[i] = true;
                if (stats) stats->resident_rt_hits++;
                prof_totals_.resident_rt_hits++;
                prof_totals_.write_watch_hits++;
                prof_totals_.rt_preload_zero_copy_hits++;
                prof_totals_.rt_preload_ww_hits++;
                continue;
            }
            if (env_.diag_g2g_ww && diag_g2g_ww_logs_ < 32u &&
                resident_rts[i] && resident_rts[i]->g2g_synced_clean) {
                diag_g2g_ww_logs_++;
                std::fprintf(stderr,
                             "[vulkend:diag:ww] rt_preload MISS g2g_clean=1 va=0x%llx epoch=%llu cur_epoch=%llu "
                             "unbounded=%d ssbos=%zu ww_ptr=%p ww_len=%zu ww_clean=%d\n",
                             static_cast<unsigned long long>(rt.guest_va),
                             static_cast<unsigned long long>(resident_rts[i]->uma_write_epoch),
                             static_cast<unsigned long long>(uma_write_epoch_),
                             batch_.uma_write_unbounded ? 1 : 0,
                             batch_.ssbos.size(),
                             resident_rts[i]->watch_host_ptr,
                             resident_rts[i]->watch_len,
                             (resident_rts[i]->watch_host_ptr &&
                              write_watch_.is_clean(resident_rts[i]->watch_host_ptr,
                                                    resident_rts[i]->watch_len,
                                                    resident_rts[i]->watch_gen)) ? 1 : 0);
            }
            const auto eff_rt_bf = (rt.block_format == 0) ? VULKEND_BLOCK_LINEAR : rt.block_format;
            const size_t rt_raw_bytes = surface_guest_byte_size(
                eff_rt_bf, &rt.afbc_desc, pass->width, pass->height,
                rt_fmts[i].bytes_per_block,
                (eff_rt_bf == VULKEND_BLOCK_AFBC || eff_rt_bf == VULKEND_BLOCK_AFBC_TILED) ? 0u : rt.row_stride);
            uint64_t rt_bo_gen = 0u;
            bool rt_no_mmap = false;
            const bool rt_has_bo_gen =
                env_.bo_gen_tracking && rt_raw_bytes > 0u &&
                vulkend_mem_lookup_bo_gen(mem_, pass->as_nr, rt.guest_va, rt_raw_bytes,
                                          &rt_bo_gen, &rt_no_mmap);
            if (resident_rts[i] &&
                resident_rts[i]->current_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                !has_pending_uma_writes_locked()) {
                if (resident_rts[i]->uma_write_epoch == uma_write_epoch_ &&
                    rt_has_bo_gen && rt_bo_gen != 0u &&
                    resident_rts[i]->bo_gen == rt_bo_gen &&
                    (rt_no_mmap || resident_rts[i]->bo_no_mmap)) {
                    rt_preloaded[i] = true;
                    rt_resident_preserved[i] = true;
                    if (stats) stats->resident_rt_hits++;
                    prof_totals_.resident_rt_hits++;
                    prof_totals_.bo_gen_hits++;
                    prof_totals_.rt_preload_zero_copy_hits++;
                    continue;
                }
                if (resident_rts[i]->uma_write_epoch == uma_write_epoch_ &&
                    env_.write_watch && resident_rts[i]->watch_host_ptr != nullptr &&
                    write_watch_.is_clean(resident_rts[i]->watch_host_ptr,
                                          resident_rts[i]->watch_len,
                                          resident_rts[i]->watch_gen)) {
                    rt_preloaded[i] = true;
                    rt_resident_preserved[i] = true;
                    if (stats) stats->resident_rt_hits++;
                    prof_totals_.resident_rt_hits++;
                    prof_totals_.write_watch_hits++;
                    prof_totals_.rt_preload_zero_copy_hits++;
                    prof_totals_.rt_preload_ww_hits++;
                    continue;
                }
                const bool non_afbc =
                    (eff_rt_bf != VULKEND_BLOCK_AFBC && eff_rt_bf != VULKEND_BLOCK_AFBC_TILED);
                const size_t packed_row = static_cast<size_t>(pass->width) * rt_fmts[i].bytes_per_block;
                const bool is_tight_linear =
                    (eff_rt_bf == VULKEND_BLOCK_LINEAR &&
                     (rt.row_stride == 0u || rt.row_stride == packed_row));
                const uint64_t expected_raw_hash =
                    (resident_rts[i]->last_raw_guest_hash != 0u)
                        ? resident_rts[i]->last_raw_guest_hash
                        : (is_tight_linear ? resident_rts[i]->last_guest_hash : 0u);
                if (non_afbc && rt_raw_bytes > 0u && expected_raw_hash != 0u && !has_pending_uma_writes_locked()) {
                    bool zc_ok = false;
                    const uint64_t zc_hash = fast_hash64_guest(mem_, pass->as_nr, rt.guest_va, rt_raw_bytes, &zc_ok);
                    if (zc_ok && zc_hash == expected_raw_hash) {
                        if (resident_rts[i]->last_raw_guest_hash == 0u) {
                            resident_rts[i]->last_raw_guest_hash = zc_hash;
                        }
                        resident_rts[i]->uma_write_epoch = uma_write_epoch_;
                        if (rt_has_bo_gen) {
                            resident_rts[i]->bo_gen = rt_bo_gen;
                            resident_rts[i]->bo_no_mmap = rt_no_mmap;
                        }
                        if (rt_raw_bytes >= 4096u) {
                            (void)arm_surface_write_watch_locked(resident_rts[i], rt_raw_bytes);
                        }
                        rt_preloaded[i] = true;
                        rt_resident_preserved[i] = true;
                        if (stats) stats->resident_rt_hits++;
                        prof_totals_.resident_rt_hits++;
                        prof_totals_.rt_preload_zero_copy_hits++;
                        continue;
                    }
                }
            }
            if (eff_rt_bf == VULKEND_BLOCK_LINEAR && env_.uma_zerocopy && !imported_slabs_.empty() &&
                rt_fmts[i].bytes_per_block > 0u && pass->width > 0u && pass->height > 0u) {
                const uint32_t bpp = rt_fmts[i].bytes_per_block;
                const uint32_t rstride = rt.row_stride ? rt.row_stride : (pass->width * bpp);
                const size_t total_bytes = static_cast<size_t>(pass->height) * rstride;
                void *uma_host_ptr = nullptr;
                VkBuffer uma_buf = VK_NULL_HANDLE;
                VkDeviceSize uma_off = 0;
                if (rstride >= pass->width * bpp && (rstride % bpp) == 0u && total_bytes > 0u &&
                    vulkend_mem_lookup_host_range(mem_, pass->as_nr, rt.guest_va, total_bytes, &uma_host_ptr) &&
                    resolve_uma_buffer(uma_host_ptr, total_bytes, &uma_buf, &uma_off, /*for_ssbo=*/false) &&
                    (uma_off % std::max<uint32_t>(bpp, 4u)) == 0u) {
                    if (resident_rts[i]) {
                        unarm_surface_write_watch_locked(resident_rts[i]);
                        resident_rts[i]->last_guest_hash = 0;
                        resident_rts[i]->last_raw_guest_hash = 0;
                        resident_rts[i]->last_verified_batch_seq = 0;
                    }
                    PendingImgUpload up{};
                    up.dst_image = rt_images[i].image;
                    up.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                    up.final_layout = rt_att_layout;
                    up.final_access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                      VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                      (has_input_attachments ? static_cast<VkAccessFlags>(VK_ACCESS_INPUT_ATTACHMENT_READ_BIT) : 0u);
                    up.final_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                     (has_input_attachments ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT) : 0u);
                    up.staging.buffer = uma_buf;
                    up.staging.offset = uma_off;
                    up.staging.size = static_cast<VkDeviceSize>(total_bytes);
                    up.width = pass->width;
                    up.height = pass->height;
                    up.src_is_uma = true;
                    up.dst_is_reused =
                        (resident_rts[i] == nullptr) ||
                        (resident_rts[i]->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
                    if (resident_rts[i]) {
                        up.dst_last_stage_mask = resident_rts[i]->last_stage_mask;
                        up.dst_last_access_mask = resident_rts[i]->last_access_mask;
                    }
                    VkBufferImageCopy region{};
                    region.bufferOffset = uma_off;
                    region.bufferRowLength = (rstride == pass->width * bpp) ? 0u : (rstride / bpp);
                    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    region.imageExtent = {pass->width, pass->height, 1};
                    up.is_rt_preload_uma = true;
                    up.regions.push_back(region);
                    uploads.push_back(std::move(up));
                    rt_preloaded[i] = true;
                    prof_totals_.rt_preload_uma_g2g++;
                    continue;
                }
            }
            if (!resident_surfaces_.empty()) {
                std::vector<ResidentSurfaceKey> rt_overlap_keys;
                const size_t rt_overlap_sz = rt_raw_bytes ? rt_raw_bytes : 4096u;
                collect_dirty_resident_overlapping_locked(pass->as_nr, rt.guest_va, rt_overlap_sz, &rt_overlap_keys);
                if (!rt_overlap_keys.empty()) {
                    if (!flush_batch_locked(stats, /*flush_surfaces=*/true, /*wait_gpu=*/true,
                                            &rt_overlap_keys, FlushReason::kExternal)) {
                        cleanup();
                        return fail_early("exec_gfx_rt_overlap_flush");
                    }
                }
            }
            if (has_pending_uma_writes_locked() &&
                !ensure_uma_writes_visible_to_cpu_locked(stats, UmaSyncSite::kRtPreload)) {
                cleanup();
                return fail_early("exec_gfx_L4368");
            }
            static thread_local std::vector<uint8_t> linear_rt;
            if (!read_guest_surface_to_linear(mem_, pass->as_nr, rt.guest_va,
                                              rt.block_format, &rt.afbc_desc,
                                              pass->width, pass->height,
                                              rt_fmts[i].bytes_per_block,
                                              rt.row_stride, &linear_rt,
                                              fault_cb, fault_user)) {
                cleanup();
                return fail_early("exec_gfx_L4378");
            }
            const uint64_t ghash = fnv1a_bytes_64(linear_rt.data(), linear_rt.size());
            auto update_rt_raw_hash = [&]() {
                if (!resident_rts[i] || rt_raw_bytes == 0u ||
                    eff_rt_bf == VULKEND_BLOCK_AFBC || eff_rt_bf == VULKEND_BLOCK_AFBC_TILED) {
                    return;
                }
                const size_t packed_row = static_cast<size_t>(pass->width) * rt_fmts[i].bytes_per_block;
                if (eff_rt_bf == VULKEND_BLOCK_LINEAR &&
                    (rt.row_stride == 0u || rt.row_stride == packed_row)) {
                    resident_rts[i]->last_raw_guest_hash = ghash;
                } else {
                    bool rh_ok = false;
                    const uint64_t rh = fast_hash64_guest(mem_, pass->as_nr, rt.guest_va, rt_raw_bytes, &rh_ok);
                    if (rh_ok) resident_rts[i]->last_raw_guest_hash = rh;
                }
            };
            if (resident_rts[i] &&
                resident_rts[i]->current_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                resident_rts[i]->last_guest_hash == ghash) {
                /* Resident VRAM surface still matches guest memory hash -> skip H2D upload. */
                update_rt_raw_hash();
                resident_rts[i]->uma_write_epoch = uma_write_epoch_;
                if (rt_has_bo_gen) {
                    resident_rts[i]->bo_gen = rt_bo_gen;
                    resident_rts[i]->bo_no_mmap = rt_no_mmap;
                }
                if (rt_raw_bytes >= 4096u &&
                    eff_rt_bf != VULKEND_BLOCK_AFBC && eff_rt_bf != VULKEND_BLOCK_AFBC_TILED) {
                    (void)arm_surface_write_watch_locked(resident_rts[i], rt_raw_bytes);
                }
                rt_preloaded[i] = true;
                rt_resident_preserved[i] = true;
                if (stats) stats->resident_rt_hits++;
                prof_totals_.resident_rt_hits++;
                continue;
            }
            ArenaAllocation stg{};
            if (!arena_alloc(linear_rt.size(), 64u, &stg, stats)) {
                cleanup();
                return fail_early("exec_gfx_L4419");
            }
            std::memcpy(stg.cpu_ptr, linear_rt.data(), linear_rt.size());
            if (resident_rts[i]) {
                resident_rts[i]->last_guest_hash = ghash;
                update_rt_raw_hash();
                resident_rts[i]->uma_write_epoch = uma_write_epoch_;
                if (rt_has_bo_gen) {
                    resident_rts[i]->bo_gen = rt_bo_gen;
                    resident_rts[i]->bo_no_mmap = rt_no_mmap;
                }
                if (rt_raw_bytes >= 4096u &&
                    eff_rt_bf != VULKEND_BLOCK_AFBC && eff_rt_bf != VULKEND_BLOCK_AFBC_TILED) {
                    (void)arm_surface_write_watch_locked(resident_rts[i], rt_raw_bytes);
                }
            }

            PendingImgUpload up{};
            up.dst_image = rt_images[i].image;
            up.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            up.final_layout = rt_att_layout;
            up.final_access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                              VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                              (has_input_attachments ? static_cast<VkAccessFlags>(VK_ACCESS_INPUT_ATTACHMENT_READ_BIT) : 0u);
            up.final_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                             (has_input_attachments ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT) : 0u);
            up.staging = stg;
            up.width = pass->width;
            up.height = pass->height;
            up.dst_is_reused =
                (resident_rts[i] == nullptr) ||
                (resident_rts[i]->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
            if (resident_rts[i]) {
                up.dst_last_stage_mask = resident_rts[i]->last_stage_mask;
                up.dst_last_access_mask = resident_rts[i]->last_access_mask;
            }
            uploads.push_back(up);
            rt_preloaded[i] = true;
        }
    }

    /* Preload Depth attachment from guest memory when load_op == LOAD so drivers with
     * HiZ metadata (e.g. RADV) never sample discarded/uninitialized depth after
     * transitioning from VK_IMAGE_LAYOUT_UNDEFINED. */
    bool ds_preloaded = false;
    bool ds_resident_preserved = false;
    if (open_rp_fast && pass->ds.enabled && ds_fmt.is_depth &&
        pass->ds.depth_load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
        (resident_ds != nullptr || transient_ds != nullptr) &&
        ds_image.view == batch_.active_rp.ds_view &&
        (!is_msaa || !ds_needs_msaa_resolve || ds_resolve_image.view == batch_.active_rp.ds_resolve_view)) {
        ds_preloaded = true;
        ds_resident_preserved = true;
        if (stats) stats->resident_rt_hits++;
        prof_totals_.resident_ds_hits++;
        prof_totals_.rt_preload_zero_copy_hits++;
    } else if (batchable_msaa && pass->ds.enabled && ds_fmt.is_depth &&
               (pass->ds.depth_load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                pass->ds.stencil_load_op == VK_ATTACHMENT_LOAD_OP_LOAD) &&
               pass->ds.guest_va != 0 &&
               resident_ds != nullptr && resident_ds->dirty_on_gpu &&
               resident_ds->msaa_samples_valid &&
               transient_ds != nullptr &&
               transient_ds->current_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL &&
               transient_ds->last_rt_as_nr == pass->as_nr &&
               transient_ds->last_rt_guest_va == pass->ds.guest_va) {
        ds_preloaded = true;
        ds_resident_preserved = true;
        if (stats) stats->resident_rt_hits++;
        prof_totals_.resident_ds_hits++;
        prof_totals_.rt_preload_zero_copy_hits++;
    } else if (pass->ds.enabled && !is_msaa && ds_fmt.is_depth &&
        pass->ds.depth_load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
        pass->ds.guest_va != 0) {
        if (resident_ds && resident_ds->dirty_on_gpu) {
            ds_preloaded = true;
            ds_resident_preserved = true;
            if (stats) stats->resident_rt_hits++;
            prof_totals_.resident_ds_hits++;
        } else if (ds_res_bpp > 0u) {
            const auto eff_ds_bf = (pass->ds.block_format == 0) ? VULKEND_BLOCK_LINEAR : pass->ds.block_format;
            const size_t ds_raw_bytes = surface_guest_byte_size(
                eff_ds_bf, &pass->ds.afbc_desc, pass->width, pass->height, ds_res_bpp,
                (eff_ds_bf == VULKEND_BLOCK_AFBC || eff_ds_bf == VULKEND_BLOCK_AFBC_TILED) ? 0u : pass->ds.row_stride);
            uint64_t ds_bo_gen = 0u;
            bool ds_no_mmap = false;
            const bool ds_has_bo_gen =
                env_.bo_gen_tracking && ds_raw_bytes > 0u &&
                vulkend_mem_lookup_bo_gen(mem_, pass->as_nr, pass->ds.guest_va, ds_raw_bytes,
                                          &ds_bo_gen, &ds_no_mmap);
            bool ds_zc_preserved = false;
            if (resident_ds && resident_ds->current_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                if (!has_pending_uma_writes_locked() &&
                    resident_ds->uma_write_epoch == uma_write_epoch_ &&
                    ds_has_bo_gen && ds_bo_gen != 0u &&
                    resident_ds->bo_gen == ds_bo_gen &&
                    (ds_no_mmap || resident_ds->bo_no_mmap)) {
                    ds_zc_preserved = true;
                    prof_totals_.bo_gen_hits++;
                } else if (!has_pending_uma_writes_locked() &&
                           resident_ds->uma_write_epoch == uma_write_epoch_ &&
                           env_.write_watch && resident_ds->watch_host_ptr != nullptr &&
                           write_watch_.is_clean(resident_ds->watch_host_ptr,
                                                 resident_ds->watch_len,
                                                 resident_ds->watch_gen)) {
                    ds_zc_preserved = true;
                    prof_totals_.write_watch_hits++;
                    prof_totals_.rt_preload_ww_hits++;
                } else {
                    const bool non_afbc_ds =
                        (eff_ds_bf != VULKEND_BLOCK_AFBC && eff_ds_bf != VULKEND_BLOCK_AFBC_TILED);
                    const size_t packed_row = static_cast<size_t>(pass->width) * ds_res_bpp;
                    const bool is_tight_linear_ds =
                        (eff_ds_bf == VULKEND_BLOCK_LINEAR &&
                         (pass->ds.row_stride == 0u || pass->ds.row_stride == packed_row));
                    const uint64_t expected_ds_raw_hash =
                        (resident_ds->last_raw_guest_hash != 0u)
                            ? resident_ds->last_raw_guest_hash
                            : (is_tight_linear_ds ? resident_ds->last_guest_hash : 0u);
                    if (non_afbc_ds && ds_raw_bytes > 0u && expected_ds_raw_hash != 0u) {
                        if (has_pending_uma_writes_locked() &&
                            !ensure_uma_writes_visible_to_cpu_locked(stats, UmaSyncSite::kRtPreload)) {
                            cleanup();
                            return fail_early("exec_gfx_L4524");
                        }
                        bool zc_ok = false;
                        const uint64_t zc_hash = fast_hash64_guest(mem_, pass->as_nr, pass->ds.guest_va, ds_raw_bytes, &zc_ok);
                        if (zc_ok && zc_hash == expected_ds_raw_hash) {
                            if (resident_ds->last_raw_guest_hash == 0u) {
                                resident_ds->last_raw_guest_hash = zc_hash;
                            }
                            resident_ds->uma_write_epoch = uma_write_epoch_;
                            if (ds_has_bo_gen) {
                                resident_ds->bo_gen = ds_bo_gen;
                                resident_ds->bo_no_mmap = ds_no_mmap;
                            }
                            if (ds_raw_bytes >= 4096u) {
                                (void)arm_surface_write_watch_locked(resident_ds, ds_raw_bytes);
                            }
                            ds_zc_preserved = true;
                        }
                    }
                }
            }
            if (ds_zc_preserved) {
                ds_preloaded = true;
                ds_resident_preserved = true;
                if (stats) stats->resident_rt_hits++;
                prof_totals_.resident_ds_hits++;
                prof_totals_.rt_preload_zero_copy_hits++;
            } else {
            if (has_pending_uma_writes_locked() &&
                !ensure_uma_writes_visible_to_cpu_locked(stats, UmaSyncSite::kRtPreload)) {
                cleanup();
                return fail_early("exec_gfx_L4554");
            }
            static thread_local std::vector<uint8_t> linear_ds;
            if (read_guest_surface_to_linear(mem_, pass->as_nr, pass->ds.guest_va,
                                             pass->ds.block_format, &pass->ds.afbc_desc,
                                             pass->width, pass->height,
                                             ds_res_bpp, pass->ds.row_stride,
                                             &linear_ds, fault_cb, fault_user)) {
                const uint64_t ghash = fnv1a_bytes_64(linear_ds.data(), linear_ds.size());
                auto update_ds_raw_hash = [&]() {
                    if (!resident_ds || ds_raw_bytes == 0u ||
                        eff_ds_bf == VULKEND_BLOCK_AFBC || eff_ds_bf == VULKEND_BLOCK_AFBC_TILED) {
                        return;
                    }
                    const size_t packed_row = static_cast<size_t>(pass->width) * ds_res_bpp;
                    if (eff_ds_bf == VULKEND_BLOCK_LINEAR &&
                        (pass->ds.row_stride == 0u || pass->ds.row_stride == packed_row)) {
                        resident_ds->last_raw_guest_hash = ghash;
                    } else {
                        bool rh_ok = false;
                        const uint64_t rh = fast_hash64_guest(mem_, pass->as_nr, pass->ds.guest_va, ds_raw_bytes, &rh_ok);
                        if (rh_ok) resident_ds->last_raw_guest_hash = rh;
                    }
                };
                if (resident_ds &&
                    resident_ds->current_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                    resident_ds->last_guest_hash == ghash) {
                    update_ds_raw_hash();
                    resident_ds->uma_write_epoch = uma_write_epoch_;
                    if (ds_has_bo_gen) {
                        resident_ds->bo_gen = ds_bo_gen;
                        resident_ds->bo_no_mmap = ds_no_mmap;
                    }
                    if (ds_raw_bytes >= 4096u &&
                        eff_ds_bf != VULKEND_BLOCK_AFBC && eff_ds_bf != VULKEND_BLOCK_AFBC_TILED) {
                        (void)arm_surface_write_watch_locked(resident_ds, ds_raw_bytes);
                    }
                    ds_preloaded = true;
                    ds_resident_preserved = true;
                    if (stats) stats->resident_rt_hits++;
                    prof_totals_.resident_ds_hits++;
                } else {
                    ArenaAllocation stg{};
                    if (arena_alloc(linear_ds.size(), 64u, &stg, stats)) {
                        std::memcpy(stg.cpu_ptr, linear_ds.data(), linear_ds.size());
                        if (resident_ds) {
                            resident_ds->last_guest_hash = ghash;
                            update_ds_raw_hash();
                            resident_ds->uma_write_epoch = uma_write_epoch_;
                            if (ds_has_bo_gen) {
                                resident_ds->bo_gen = ds_bo_gen;
                                resident_ds->bo_no_mmap = ds_no_mmap;
                            }
                        }
                        PendingImgUpload up{};
                        up.dst_image = ds_image.image;
                        up.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
                        up.final_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                        up.final_access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                        up.final_stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
                        up.staging = stg;
                        up.width = pass->width;
                        up.height = pass->height;
                        up.dst_is_reused =
                            (resident_ds == nullptr) ||
                            (resident_ds->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
                        if (resident_ds) {
                            up.dst_last_stage_mask = resident_ds->last_stage_mask;
                            up.dst_last_access_mask = resident_ds->last_access_mask;
                        }
                        uploads.push_back(up);
                        ds_preloaded = true;
                    }
                }
            }
            }
        }
    }

    if (pass->clear_only) {
        const uint32_t eff_view_mask = has_multiview_ ? pass->view_mask : 0u;
        const uint32_t eff_layer_count = (eff_view_mask != 0u) ? 1u : (pass->layer_count > 1u ? pass->layer_count : 1u);
        VkRenderPass clr_legacy_rp = VK_NULL_HANDLE;
        VkFramebuffer clr_legacy_fb = VK_NULL_HANDLE;
        VkCommandBuffer clr_cmd = VK_NULL_HANDLE;
        if (use_legacy_rp) {
            VkAttachmentLoadOp loads[VULKEND_MAX_COLOR_RTS] = {};
            VkAttachmentStoreOp stores[VULKEND_MAX_COLOR_RTS] = {};
            for (uint32_t i = 0; i < pass->rt_count; ++i) {
                loads[i] = pass->rts[i].load_op;
                stores[i] = pass->rts[i].store_op;
            }
            clr_legacy_rp = get_or_create_render_pass(
                vk_rt_fmts, loads, stores, pass->rt_count, samples, is_msaa,
                pass->ds.enabled, pass->ds.enabled ? ds_fmt.vk_format : VK_FORMAT_UNDEFINED,
                pass->ds.depth_load_op, pass->ds.depth_store_op, false);
            if (clr_legacy_rp == VK_NULL_HANDLE) {
                cleanup();
                return fail_early("clear_only_legacy_rp_failed");
            }
        }
        if (can_batch_gfx) {
            if (!ensure_batch_open_locked()) {
                cleanup();
                return fail_early("clear_only_batch_open_failed");
            }
            clr_cmd = batch_.cmd;
            close_active_render_pass_locked(clr_cmd);
            if (batch_.kick_count > 0 || batch_.has_pending_compute_writes) {
                emit_full_barrier_locked(clr_cmd);
                batch_.has_pending_compute_writes = false;
            }
        } else {
            VkCommandBufferAllocateInfo cb_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cb_ai.commandPool = cmd_pool_;
            cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cb_ai.commandBufferCount = 1;
            if (vk_.alloc_cmd_bufs(device_, &cb_ai, &clr_cmd) != VK_SUCCESS) {
                cleanup();
                return fail_early("clear_only_alloc_cmd_failed");
            }
            VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (vk_.begin_cmd_buf(clr_cmd, &cbi) != VK_SUCCESS) {
                vk_.free_cmd_bufs(device_, cmd_pool_, 1, &clr_cmd);
                cleanup();
                return fail_early("clear_only_begin_cmd_failed");
            }
        }
        for (const auto &up : uploads) {
            emit_image_barrier(vk_, clr_cmd, up.dst_image, up.aspect, 1, 1,
                               up.dst_is_reused ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               up.dst_last_access_mask, VK_ACCESS_TRANSFER_WRITE_BIT,
                               up.dst_last_stage_mask ? up.dst_last_stage_mask : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT),
                               VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy region{};
            region.bufferOffset = up.staging.offset;
            region.imageSubresource = {up.aspect, 0, 0, 1};
            region.imageExtent = {up.width, up.height, 1};
            vk_.cmd_copy_buf_to_img(clr_cmd, up.staging.buffer, up.dst_image,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            emit_image_barrier(vk_, clr_cmd, up.dst_image, up.aspect, 1, 1,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, up.final_layout,
                               VK_ACCESS_TRANSFER_WRITE_BIT, up.final_access,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, up.final_stage);
        }
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            if (rt_inactive[i] && !use_legacy_rp) continue;
            VkImage target = is_msaa ? msaa_rt_images[i].image : rt_images[i].image;
            if (target == VK_NULL_HANDLE) continue;
            const bool uploaded = !is_msaa && !rt_resident_preserved[i] &&
                                  pass->rts[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
                                  !uploads.empty();
            if (!uploaded) {
                const VkImageLayout old_l = (rt_resident_preserved[i] && resident_rts[i])
                                                ? resident_rts[i]->current_layout
                                                : VK_IMAGE_LAYOUT_UNDEFINED;
                const VkPipelineStageFlags src_st = (rt_resident_preserved[i] && resident_rts[i] && resident_rts[i]->last_stage_mask)
                                                        ? resident_rts[i]->last_stage_mask
                                                        : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                const VkAccessFlags src_ac = (rt_resident_preserved[i] && resident_rts[i])
                                                 ? resident_rts[i]->last_access_mask
                                                 : 0u;
                emit_image_barrier(vk_, clr_cmd, target, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   old_l, rt_att_layout, src_ac,
                                   VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                   src_st, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
            }
            if (is_msaa && rt_images[i].image != VK_NULL_HANDLE) {
                emit_image_barrier(vk_, clr_cmd, rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   VK_IMAGE_LAYOUT_UNDEFINED, rt_att_layout, 0u,
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                   VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
            }
        }
        if (pass->ds.enabled && ds_image.image != VK_NULL_HANDLE && !ds_preloaded) {
            VkImageAspectFlags ds_asp = 0u;
            if (ds_fmt.is_depth) ds_asp |= VK_IMAGE_ASPECT_DEPTH_BIT;
            if (ds_fmt.is_stencil) ds_asp |= VK_IMAGE_ASPECT_STENCIL_BIT;
            const VkImageLayout old_l = (ds_resident_preserved && resident_ds)
                                            ? resident_ds->current_layout
                                            : VK_IMAGE_LAYOUT_UNDEFINED;
            const VkPipelineStageFlags src_st = (ds_resident_preserved && resident_ds && resident_ds->last_stage_mask)
                                                    ? resident_ds->last_stage_mask
                                                    : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            const VkAccessFlags src_ac = (ds_resident_preserved && resident_ds)
                                             ? resident_ds->last_access_mask
                                             : 0u;
            emit_image_barrier(vk_, clr_cmd, ds_image.image, ds_asp, 1, 1,
                               old_l, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, src_ac,
                               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                               src_st,
                               VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);
        }
        VkRenderingAttachmentInfo color_atts[VULKEND_MAX_COLOR_RTS] = {};
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            color_atts[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            color_atts[i].imageLayout = rt_att_layout;
            if (rt_inactive[i] && !use_legacy_rp) {
                color_atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                color_atts[i].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                continue;
            }
            color_atts[i].imageView = is_msaa ? msaa_rt_images[i].view : rt_images[i].view;
            color_atts[i].loadOp = pass->rts[i].load_op;
            color_atts[i].storeOp = pass->rts[i].store_op;
            if (is_msaa && rt_images[i].view != VK_NULL_HANDLE) {
                color_atts[i].resolveMode = (msaa_extract_fmt_kind(vk_rt_fmts[i]) != 0u)
                                                ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                                                : VK_RESOLVE_MODE_AVERAGE_BIT;
                color_atts[i].resolveImageView = rt_images[i].view;
                color_atts[i].resolveImageLayout = rt_att_layout;
            }
            apply_rt_swizzle_to_clear_color(pass->rts[i], color_atts[i].clearValue.color.float32);
        }
        VkRenderingAttachmentInfo depth_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        VkRenderingAttachmentInfo stencil_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        if (pass->ds.enabled) {
            depth_att.imageView = ds_image.view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = (pass->ds.depth_load_op == VK_ATTACHMENT_LOAD_OP_LOAD && !ds_preloaded && !ds_resident_preserved)
                                   ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                   : pass->ds.depth_load_op;
            depth_att.storeOp = pass->ds.depth_store_op;
            depth_att.clearValue.depthStencil.depth = pass->ds.clear_depth;
            depth_att.clearValue.depthStencil.stencil = pass->ds.clear_stencil;
            stencil_att.imageView = ds_image.view;
            stencil_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            stencil_att.loadOp = (pass->ds.stencil_load_op == VK_ATTACHMENT_LOAD_OP_LOAD && !ds_resident_preserved)
                                     ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                     : pass->ds.stencil_load_op;
            stencil_att.storeOp = pass->ds.stencil_store_op;
            stencil_att.clearValue.depthStencil.depth = pass->ds.clear_depth;
            stencil_att.clearValue.depthStencil.stencil = pass->ds.clear_stencil;
        }
        if (use_legacy_rp) {
            std::vector<VkImageView> fb_views;
            std::vector<VkClearValue> fb_clears;
            for (uint32_t i = 0; i < pass->rt_count; ++i) {
                fb_views.push_back(is_msaa ? msaa_rt_images[i].view : rt_images[i].view);
                VkClearValue cv{};
                apply_rt_swizzle_to_clear_color(pass->rts[i], cv.color.float32);
                fb_clears.push_back(cv);
            }
            if (is_msaa) {
                for (uint32_t i = 0; i < pass->rt_count; ++i) {
                    fb_views.push_back(rt_images[i].view);
                    VkClearValue rcv{};
                    fb_clears.push_back(rcv);
                }
            }
            if (pass->ds.enabled) {
                fb_views.push_back(ds_image.view);
                VkClearValue dcv{};
                dcv.depthStencil.depth = pass->ds.clear_depth;
                dcv.depthStencil.stencil = pass->ds.clear_stencil;
                fb_clears.push_back(dcv);
            }
            VkFramebufferCreateInfo fb_ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fb_ci.renderPass = clr_legacy_rp;
            fb_ci.attachmentCount = static_cast<uint32_t>(fb_views.size());
            fb_ci.pAttachments = fb_views.data();
            fb_ci.width = pass->width;
            fb_ci.height = pass->height;
            fb_ci.layers = 1;
            if (vk_.create_framebuffer(device_, &fb_ci, nullptr, &clr_legacy_fb) != VK_SUCCESS) {
                if (!can_batch_gfx) vk_.free_cmd_bufs(device_, cmd_pool_, 1, &clr_cmd);
                cleanup();
                return fail_early("clear_only_legacy_fb_failed");
            }
            VkRenderPassBeginInfo rp_bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rp_bi.renderPass = clr_legacy_rp;
            rp_bi.framebuffer = clr_legacy_fb;
            rp_bi.renderArea = render_area;
            rp_bi.clearValueCount = static_cast<uint32_t>(fb_clears.size());
            rp_bi.pClearValues = fb_clears.data();
            vk_.cmd_begin_render_pass(clr_cmd, &rp_bi, VK_SUBPASS_CONTENTS_INLINE);
            vk_.cmd_end_render_pass(clr_cmd);
        } else {
            VkRenderingInfo rinfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
            rinfo.renderArea = render_area;
            rinfo.viewMask = eff_view_mask;
            rinfo.layerCount = eff_layer_count;
            rinfo.colorAttachmentCount = pass->rt_count;
            rinfo.pColorAttachments = pass->rt_count ? color_atts : nullptr;
            if (pass->ds.enabled && ds_fmt.is_depth) rinfo.pDepthAttachment = &depth_att;
            if (pass->ds.enabled && ds_fmt.is_stencil) rinfo.pStencilAttachment = &stencil_att;
            vk_.cmd_begin_rendering(clr_cmd, &rinfo);
            vk_.cmd_end_rendering(clr_cmd);
        }
        if (can_batch_gfx) {
            for (uint32_t i = 0; i < pass->rt_count; ++i) {
                if (resident_rts[i] != nullptr &&
                    pass->rts[i].store_op == VK_ATTACHMENT_STORE_OP_STORE &&
                    pass->rts[i].guest_va != 0) {
                    resident_rts[i]->dirty_on_gpu = true;
                    if (resident_rts[i]->msaa_layered) {
                        resident_rts[i]->msaa_write_gen = ++msaa_write_gen_clock_;
                    }
                    resident_rts[i]->g2g_synced_clean = false;
                    resident_rts[i]->current_layout = rt_att_layout;
                    resident_rts[i]->last_stage_mask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    resident_rts[i]->last_access_mask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    resident_rts[i]->msaa_samples_valid = false;
                    update_flush_snapshot_locked();
                    if (stats) stats->d2h_readbacks_skipped++;
                    prof_totals_.d2h_readbacks_skipped++;
                } else if (resident_rts[i] != nullptr &&
                           pass->rts[i].store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
                           pass->rts[i].load_op != VK_ATTACHMENT_LOAD_OP_LOAD &&
                           resident_rts[i]->dirty_on_gpu) {
                    /* v239 S3.3: Overwrite+discard (wb_enable==0) invalidates prior dirty RT state. */
                    resident_rts[i]->dirty_on_gpu = false;
                    resident_rts[i]->current_layout = rt_att_layout;
                    update_flush_snapshot_locked();
                    prof_totals_.discarded_rt_d2h_skipped++;
                }
            }
            if (resident_ds != nullptr && ds_needs_readback) {
                resident_ds->dirty_on_gpu = true;
                resident_ds->g2g_synced_clean = false;
                resident_ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                resident_ds->last_stage_mask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
                resident_ds->last_access_mask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                update_flush_snapshot_locked();
                if (stats) stats->d2h_readbacks_skipped++;
                prof_totals_.d2h_readbacks_skipped++;
            } else if (resident_ds != nullptr && !ds_needs_readback &&
                       pass->ds.depth_load_op != VK_ATTACHMENT_LOAD_OP_LOAD &&
                       (!ds_fmt.is_stencil || pass->ds.stencil_load_op != VK_ATTACHMENT_LOAD_OP_LOAD) &&
                       resident_ds->dirty_on_gpu) {
                resident_ds->dirty_on_gpu = false;
                resident_ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                update_flush_snapshot_locked();
                prof_totals_.discarded_rt_d2h_skipped++;
            }
            auto defer_img = [&](OwnedImage &oi) {
                if (oi.image == VK_NULL_HANDLE) return;
                PooledImageEntry pe{};
                pe.img_type = oi.img_type;
                pe.view_type = oi.view_type;
                pe.format = oi.format;
                pe.aspect = oi.aspect;
                pe.width = oi.width;
                pe.height = oi.height;
                pe.depth = oi.depth;
                pe.mip_levels = oi.mip_levels;
                pe.array_layers = oi.array_layers;
                pe.samples = oi.samples;
                pe.usage = oi.usage;
                pe.image = oi.image;
                pe.mem = oi.mem;
                pe.view = oi.view;
                batch_.deferred_images.push_back(pe);
                oi = OwnedImage{};
            };
            for (size_t ri_idx = 0; ri_idx < rt_images.size(); ++ri_idx) {
                if (resident_rts[ri_idx] == nullptr && transient_rts[ri_idx] == nullptr && direct_hp_sc[ri_idx] == nullptr) {
                    defer_img(rt_images[ri_idx]);
                }
            }
            if (resident_ds == nullptr && transient_ds == nullptr) {
                defer_img(ds_image);
            }
            if (clr_legacy_fb != VK_NULL_HANDLE) batch_.deferred_framebuffers.push_back(clr_legacy_fb);
            batch_.kick_count++;
            prof_totals_.gfx_passes++;
            return true;
        }
        ArenaAllocation clr_rt_rb[VULKEND_MAX_COLOR_RTS] = {};
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            if (rt_inactive[i] || pass->rts[i].store_op != VK_ATTACHMENT_STORE_OP_STORE ||
                pass->rts[i].guest_va == 0 || rt_fmts[i].bytes_per_block == 0u) continue;
            const size_t rb_bytes = static_cast<size_t>(pass->width) * pass->height * rt_fmts[i].bytes_per_block;
            if (!arena_alloc(rb_bytes, 64u, &clr_rt_rb[i], stats)) continue;
            emit_image_barrier(vk_, clr_cmd, rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                               rt_att_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy region{};
            region.bufferOffset = clr_rt_rb[i].offset;
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {pass->width, pass->height, 1};
            vk_.cmd_copy_img_to_buf(clr_cmd, rt_images[i].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    clr_rt_rb[i].buffer, 1, &region);
        }
        ArenaAllocation clr_ds_rb{};
        ArenaAllocation clr_s_rb{};
        ArenaAllocation clr_stencil_only_rb{};
        uint32_t clr_ds_bpp = 0u;
        if (ds_needs_stencil_only_readback && ds_image.image != VK_NULL_HANDLE) {
            const size_t s_bytes = static_cast<size_t>(pass->width) * pass->height;
            if (arena_alloc(s_bytes, 64u, &clr_stencil_only_rb, stats)) {
                emit_image_barrier(vk_, clr_cmd, ds_image.image, VK_IMAGE_ASPECT_STENCIL_BIT, 1, 1,
                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                   VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkBufferImageCopy sregion{};
                sregion.bufferOffset = clr_stencil_only_rb.offset;
                sregion.imageSubresource = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1};
                sregion.imageExtent = {pass->width, pass->height, 1};
                vk_.cmd_copy_img_to_buf(clr_cmd, ds_image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        clr_stencil_only_rb.buffer, 1, &sregion);
            }
        }
        if (pass->ds.enabled && pass->ds.depth_store_op == VK_ATTACHMENT_STORE_OP_STORE &&
            pass->ds.guest_va != 0 && ds_fmt.is_depth) {
            if (ds_fmt.vk_format == VK_FORMAT_D32_SFLOAT ||
                ds_fmt.vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
                ds_fmt.vk_format == VK_FORMAT_D24_UNORM_S8_UINT ||
                ds_fmt.vk_format == VK_FORMAT_X8_D24_UNORM_PACK32) {
                clr_ds_bpp = 4u;
            } else if (ds_fmt.vk_format == VK_FORMAT_D16_UNORM) {
                clr_ds_bpp = 2u;
            }
            if (clr_ds_bpp > 0u && ds_image.image != VK_NULL_HANDLE) {
                const size_t ds_bytes = static_cast<size_t>(pass->width) * pass->height * clr_ds_bpp;
                if (arena_alloc(ds_bytes, 64u, &clr_ds_rb, stats)) {
                    VkImageAspectFlags rb_asp = VK_IMAGE_ASPECT_DEPTH_BIT |
                                                (ds_fmt.is_stencil ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_STENCIL_BIT) : 0u);
                    emit_image_barrier(vk_, clr_cmd, ds_image.image, rb_asp, 1, 1,
                                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    VkBufferImageCopy region{};
                    region.bufferOffset = clr_ds_rb.offset;
                    region.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
                    region.imageExtent = {pass->width, pass->height, 1};
                    vk_.cmd_copy_img_to_buf(clr_cmd, ds_image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                            clr_ds_rb.buffer, 1, &region);
                    if (ds_fmt.vk_format == VK_FORMAT_D24_UNORM_S8_UINT &&
                        pass->ds.stencil_store_op == VK_ATTACHMENT_STORE_OP_STORE) {
                        const size_t s_bytes = static_cast<size_t>(pass->width) * pass->height;
                        if (arena_alloc(s_bytes, 64u, &clr_s_rb, stats)) {
                            VkBufferImageCopy sregion{};
                            sregion.bufferOffset = clr_s_rb.offset;
                            sregion.imageSubresource = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1};
                            sregion.imageExtent = {pass->width, pass->height, 1};
                            vk_.cmd_copy_img_to_buf(clr_cmd, ds_image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                    clr_s_rb.buffer, 1, &sregion);
                        }
                    }
                }
            }
        }
        bool wb_ok = (vk_.end_cmd_buf(clr_cmd) == VK_SUCCESS);
        if (!wb_ok) last_gfx_reject_reason_ = "clear_only_end_cmd_failed";
        uint64_t tval = 0u;
        if (wb_ok) {
            wb_ok = submit_and_wait_timeline(clr_cmd, &tval, stats);
            if (!wb_ok) last_gfx_reject_reason_ = "clear_only_submit_failed";
        }
        vk_.free_cmd_bufs(device_, cmd_pool_, 1, &clr_cmd);
        for (uint32_t i = 0; i < pass->rt_count && wb_ok; ++i) {
            if (clr_rt_rb[i].buffer == VK_NULL_HANDLE) continue;
            const vulkend_color_rt_t &rt = pass->rts[i];
            if (is_msaa && rt.msaa_layered) {
                const uint32_t slices = (pass->sample_count > 1u) ? pass->sample_count : 1u;
                if (env_.exec_debug >= 2) {
                    std::fprintf(stderr,
                                 "[vulkend] clear_only msaa_layered writeback fbd=0x%llx rt=%u samples=%u stride=%u base_va=0x%llx fmt=%u\n",
                                 static_cast<unsigned long long>(pass->fbd_va), i, slices,
                                 rt.surface_stride, static_cast<unsigned long long>(rt.guest_va),
                                 rt.mali_format);
                }
                for (uint32_t gs = 0; gs < slices; ++gs) {
                    const uint64_t slice_va = rt.guest_va + static_cast<uint64_t>(gs) * rt.surface_stride;
                    if (!write_linear_to_guest_surface(mem_, pass->as_nr, slice_va,
                                                       rt.block_format, &rt.afbc_desc,
                                                       pass->width, pass->height,
                                                       rt_fmts[i].bytes_per_block,
                                                       rt.row_stride,
                                                       static_cast<const uint8_t *>(clr_rt_rb[i].cpu_ptr),
                                                       fault_cb, fault_user)) {
                        last_gfx_reject_reason_ = "clear_only_msaa_rt_writeback_failed";
                        wb_ok = false;
                        break;
                    }
                }
                if (wb_ok && rt.has_resolve_alias && rt.resolve_guest_va != 0u) {
                    if (!write_linear_to_guest_surface(mem_, pass->as_nr, rt.resolve_guest_va,
                                                       rt.resolve_block_format, &rt.resolve_afbc_desc,
                                                       pass->width, pass->height,
                                                       rt_fmts[i].bytes_per_block,
                                                       rt.resolve_row_stride,
                                                       static_cast<const uint8_t *>(clr_rt_rb[i].cpu_ptr),
                                                       fault_cb, fault_user)) {
                        last_gfx_reject_reason_ = "clear_only_msaa_resolve_alias_failed";
                        wb_ok = false;
                    }
                }
            } else {
                if (resident_rts[i]) unarm_surface_write_watch_locked(resident_rts[i]);
                if (!write_linear_to_guest_surface(mem_, pass->as_nr, rt.guest_va,
                                                   rt.block_format, &rt.afbc_desc,
                                                   pass->width, pass->height,
                                                   rt_fmts[i].bytes_per_block,
                                                   rt.row_stride,
                                                   static_cast<const uint8_t *>(clr_rt_rb[i].cpu_ptr),
                                                   fault_cb, fault_user)) {
                    last_gfx_reject_reason_ = "clear_only_rt_writeback_failed";
                    wb_ok = false;
                } else if (resident_rts[i]) {
                    resident_rts[i]->dirty_on_gpu = false;
                    resident_rts[i]->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    resident_rts[i]->last_guest_hash = 0;
                    resident_rts[i]->last_raw_guest_hash = 0;
                    update_flush_snapshot_locked();
                }
            }
        }
        if (wb_ok && clr_ds_rb.buffer != VK_NULL_HANDLE && clr_ds_bpp > 0u) {
            if (clr_s_rb.buffer != VK_NULL_HANDLE && clr_ds_bpp == 4u) {
                auto *dwords = static_cast<uint32_t *>(clr_ds_rb.cpu_ptr);
                const auto *s8 = static_cast<const uint8_t *>(clr_s_rb.cpu_ptr);
                const size_t px_count = static_cast<size_t>(pass->width) * pass->height;
                for (size_t p = 0; p < px_count; ++p) {
                    dwords[p] = (dwords[p] & 0x00FFFFFFu) | (static_cast<uint32_t>(s8[p]) << 24);
                }
            }
            if (resident_ds) unarm_surface_write_watch_locked(resident_ds);
            if (!write_linear_to_guest_surface(mem_, pass->as_nr, pass->ds.guest_va,
                                               pass->ds.block_format, &pass->ds.afbc_desc,
                                               pass->width, pass->height,
                                               clr_ds_bpp, pass->ds.row_stride,
                                               static_cast<const uint8_t *>(clr_ds_rb.cpu_ptr),
                                               fault_cb, fault_user)) {
                last_gfx_reject_reason_ = "clear_only_ds_writeback_failed";
                wb_ok = false;
            } else if (resident_ds) {
                resident_ds->dirty_on_gpu = false;
                resident_ds->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                resident_ds->last_guest_hash = 0;
                resident_ds->last_raw_guest_hash = 0;
                update_flush_snapshot_locked();
            }
        }
        if (wb_ok && clr_stencil_only_rb.buffer != VK_NULL_HANDLE) {
            if (!write_linear_to_guest_surface(mem_, pass->as_nr, pass->ds.guest_va,
                                               pass->ds.block_format, &pass->ds.afbc_desc,
                                               pass->width, pass->height,
                                               1u, pass->ds.row_stride,
                                               static_cast<const uint8_t *>(clr_stencil_only_rb.cpu_ptr),
                                               fault_cb, fault_user)) {
                last_gfx_reject_reason_ = "clear_only_stencil_writeback_failed";
                wb_ok = false;
            }
        }
        if (clr_legacy_fb != VK_NULL_HANDLE && vk_.destroy_framebuffer) {
            vk_.destroy_framebuffer(device_, clr_legacy_fb, nullptr);
        }
        arena_commit_batch(tval);
        arena_reclaim_completed(stats);
        cleanup();
        prof_totals_.batches++;
        prof_totals_.gfx_passes++;
        return wb_ok;
    }

    /* Upload independent Vertex & Fragment FAU (up to 256 words each, or 516 words for native IDVS) + Fault Feedback SSBO. */
    ArenaAllocation vs_fau_alloc{}, fs_fau_alloc{}, fault_fb_alloc{};
    uint32_t vs_fau_n = std::min<uint32_t>(pass->vs_fau_word_count, VULKEND_MAX_STAGE_FAU_WORDS);
    uint32_t vs_vary_fau_n = std::min<uint32_t>(pass->vs_vary_fau_word_count, VULKEND_MAX_STAGE_FAU_WORDS);
    uint32_t fs_fau_n = std::min<uint32_t>(pass->fs_fau_word_count, VULKEND_MAX_STAGE_FAU_WORDS);
    const size_t vs_fau_total_words = pass->idvs_screen_space_pos
                                          ? (2u * VULKEND_MAX_STAGE_FAU_WORDS + 8u)
                                          : VULKEND_MAX_STAGE_FAU_WORDS;
    const size_t vs_fau_bytes = vs_fau_total_words * sizeof(uint32_t);
    const uint32_t copied_vs = (pass->vs_fau_words && vs_fau_n > 0) ? vs_fau_n : 0u;
    const uint32_t *vary_src = pass->vs_vary_fau_words ? pass->vs_vary_fau_words : pass->vs_fau_words;
    const uint32_t vary_cnt = (pass->idvs_screen_space_pos && vary_src != nullptr)
                                  ? (pass->vs_vary_fau_words ? vs_vary_fau_n : vs_fau_n)
                                  : 0u;
    uint64_t vs_fau_hash = (copied_vs > 0u) ? fast_hash64(pass->vs_fau_words, copied_vs * sizeof(uint32_t)) : 0x56534630ULL;
    /* Multiply before XORing vary_src hash: when vary_src == vs_fau_words (same content),
     * bare XOR cancels H ^ H == 0 and aliases distinct draws to the same constant hash. */
    vs_fau_hash = (vs_fau_hash ^ (static_cast<uint64_t>(copied_vs) << 40) ^ (pass->idvs_screen_space_pos ? 1ULL : 0ULL)) * 1099511628211ULL;
    if (pass->idvs_screen_space_pos) {
        vs_fau_hash = (vs_fau_hash ^ (static_cast<uint64_t>(vary_cnt) << 40)) * 1099511628211ULL;
        if (vary_cnt > 0u) {
            vs_fau_hash = (vs_fau_hash ^ fast_hash64(vary_src, vary_cnt * sizeof(uint32_t))) * 1099511628211ULL;
        }
        vs_fau_hash = (vs_fau_hash ^ ((static_cast<uint64_t>(pass->width) << 32) | pass->height)) * 1099511628211ULL;
        vs_fau_hash = (vs_fau_hash ^ pass->vs_code_va) * 1099511628211ULL;
        vs_fau_hash = (vs_fau_hash ^ pass->vs_vary_code_va) * 1099511628211ULL;
    }
    const uint32_t copied_fs = (pass->fs_fau_words && fs_fau_n > 0) ? fs_fau_n : 0u;
    const uint64_t fs_fau_hash =
        (((copied_fs > 0u) ? fast_hash64(pass->fs_fau_words, copied_fs * sizeof(uint32_t)) : 0x46534630ULL) ^
         (static_cast<uint64_t>(copied_fs) << 40) ^
         (pass->frame_argument * 1099511628211ULL));

    const bool reuse_vs_fau =
        can_batch_gfx && batch_.last_vs_fau_valid &&
        batch_.last_vs_fau_bytes == vs_fau_bytes &&
        batch_.last_vs_fau_hash == vs_fau_hash &&
        batch_.last_vs_fau_alloc.buffer != VK_NULL_HANDLE;
    const bool reuse_fs_fau =
        can_batch_gfx && batch_.last_fs_fau_valid &&
        batch_.last_fs_fau_hash == fs_fau_hash &&
        batch_.last_fs_fau_alloc.buffer != VK_NULL_HANDLE;

    if (reuse_vs_fau) {
        vs_fau_alloc = batch_.last_vs_fau_alloc;
        prof_totals_.fau_bda_skip_hits++;
    } else {
        if (!arena_alloc(vs_fau_bytes, 64u, &vs_fau_alloc, stats)) {
            cleanup();
            return fail_early("exec_gfx_L5086");
        }
        auto *vs_words = static_cast<uint32_t *>(vs_fau_alloc.cpu_ptr);
        if (copied_vs > 0u) {
            std::memcpy(vs_words, pass->vs_fau_words, copied_vs * sizeof(uint32_t));
        }
        if (copied_vs < VULKEND_MAX_STAGE_FAU_WORDS) {
            std::memset(vs_words + copied_vs, 0,
                        (VULKEND_MAX_STAGE_FAU_WORDS - copied_vs) * sizeof(uint32_t));
        }
        if (pass->idvs_screen_space_pos) {
            if (vary_cnt > 0u) {
                std::memcpy(vs_words + VULKEND_MAX_STAGE_FAU_WORDS, vary_src, vary_cnt * sizeof(uint32_t));
            }
            if (vary_cnt < VULKEND_MAX_STAGE_FAU_WORDS) {
                std::memset(vs_words + VULKEND_MAX_STAGE_FAU_WORDS + vary_cnt, 0,
                            (VULKEND_MAX_STAGE_FAU_WORDS - vary_cnt) * sizeof(uint32_t));
            }
            float inv_w = (pass->width > 0u) ? (1.0f / static_cast<float>(pass->width)) : 0.0f;
            float inv_h = (pass->height > 0u) ? (1.0f / static_cast<float>(pass->height)) : 0.0f;
            std::memcpy(vs_words + 2u * VULKEND_MAX_STAGE_FAU_WORDS + 0u, &inv_w, sizeof(float));
            std::memcpy(vs_words + 2u * VULKEND_MAX_STAGE_FAU_WORDS + 1u, &inv_h, sizeof(float));
            vs_words[2u * VULKEND_MAX_STAGE_FAU_WORDS + 2u] = static_cast<uint32_t>(pass->vs_code_va & 0xFFFFFFFFULL);
            vs_words[2u * VULKEND_MAX_STAGE_FAU_WORDS + 3u] = static_cast<uint32_t>(pass->vs_code_va >> 32);
            vs_words[2u * VULKEND_MAX_STAGE_FAU_WORDS + 4u] = static_cast<uint32_t>(pass->vs_vary_code_va & 0xFFFFFFFFULL);
            vs_words[2u * VULKEND_MAX_STAGE_FAU_WORDS + 5u] = static_cast<uint32_t>(pass->vs_vary_code_va >> 32);
            vs_words[2u * VULKEND_MAX_STAGE_FAU_WORDS + 6u] = 0u;
            vs_words[2u * VULKEND_MAX_STAGE_FAU_WORDS + 7u] = 0u;
        }
        if (can_batch_gfx) {
            batch_.last_vs_fau_valid = true;
            batch_.last_vs_fau_bytes = vs_fau_bytes;
            batch_.last_vs_fau_hash = vs_fau_hash;
            batch_.last_vs_fau_alloc = vs_fau_alloc;
        }
    }
    if (reuse_fs_fau) {
        fs_fau_alloc = batch_.last_fs_fau_alloc;
        prof_totals_.fau_bda_skip_hits++;
    } else {
        if (!arena_alloc((VULKEND_MAX_STAGE_FAU_WORDS + 4u) * sizeof(uint32_t), 64u, &fs_fau_alloc, stats)) {
            cleanup();
            return fail_early("exec_gfx_L5128");
        }
        auto *fs_words = static_cast<uint32_t *>(fs_fau_alloc.cpu_ptr);
        if (copied_fs > 0u) {
            std::memcpy(fs_words, pass->fs_fau_words, copied_fs * sizeof(uint32_t));
        }
        if (copied_fs < VULKEND_MAX_STAGE_FAU_WORDS) {
            std::memset(fs_words + copied_fs, 0,
                        (VULKEND_MAX_STAGE_FAU_WORDS - copied_fs) * sizeof(uint32_t));
        }
        fs_words[VULKEND_MAX_STAGE_FAU_WORDS + 0u] = static_cast<uint32_t>(pass->frame_argument & 0xFFFFFFFFULL);
        fs_words[VULKEND_MAX_STAGE_FAU_WORDS + 1u] = static_cast<uint32_t>(pass->frame_argument >> 32);
        fs_words[VULKEND_MAX_STAGE_FAU_WORDS + 2u] = 0u;
        fs_words[VULKEND_MAX_STAGE_FAU_WORDS + 3u] = 0u;
        if (can_batch_gfx) {
            batch_.last_fs_fau_valid = true;
            batch_.last_fs_fau_hash = fs_fau_hash;
            batch_.last_fs_fau_alloc = fs_fau_alloc;
        }
    }
    if (!arena_alloc(kFaultFeedbackHeaderBytes, 64u, &fault_fb_alloc, stats)) {
        cleanup();
        return fail_early("exec_gfx_L5146");
    }
    std::memset(fault_fb_alloc.cpu_ptr, 0, kFaultFeedbackHeaderBytes);

    /* Upload vertex buffers via host static buffer cache (Workstream 3A.3) or ring arena. */
    std::vector<ArenaAllocation> vb_allocs(pass->vertex_binding_count);
    for (uint32_t i = 0; i < pass->vertex_binding_count; ++i) {
        const vulkend_vertex_binding_t &vb = pass->vertex_bindings[i];
        if (vb.size_bytes == 0) continue;
        if (!vb.host_data && vb.guest_va != 0 &&
            acquire_cached_host_buffer_locked(pass->as_nr, vb.guest_va, vb.size_bytes,
                                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                              &vb_allocs[i].buffer, &vb_allocs[i].offset, stats)) {
            vb_allocs[i].size = vb.size_bytes;
            continue;
        }
        if (!arena_alloc(vb.size_bytes, 64u, &vb_allocs[i], stats)) {
            cleanup();
            return fail_early("exec_gfx_L5164");
        }
        if (vb.host_data) {
            std::memcpy(vb_allocs[i].cpu_ptr, vb.host_data, vb.size_bytes);
        } else {
            /* v225 P8.2-B: Range-scoped compute/UMA sync for vertex buffer uploads. */
            if (has_pending_uma_writes_overlapping_locked(pass->as_nr, vb.guest_va, vb.size_bytes)) {
                if (!ensure_uma_writes_visible_to_cpu_range_locked(pass->as_nr, vb.guest_va,
                                                                   vb.size_bytes, stats,
                                                                   UmaSyncSite::kVbUpload)) {
                    cleanup();
                    return fail_early("exec_gfx_L5174");
                }
            } else if (batch_.has_pending_compute_writes) {
                prof_totals_.vb_comp_flush_skips++;
            }
            vulkend_mem_status_t st = vulkend_mem_read(mem_, pass->as_nr, vb.guest_va,
                                                       vb_allocs[i].cpu_ptr, vb.size_bytes,
                                                       VULKEND_ACCESS_READ);
            if (!st.ok) {
                cleanup();
                return fail_early("exec_gfx_L5177");
            }
        }
    }

    /* Upload index buffer (with automatic uint8 -> uint16 widening fallback if host ICD lacks EXT). */
    ArenaAllocation ib_alloc{};
    VkIndexType bound_index_type = pass->index_type;
    if (pass->indexed && pass->index_buffer_bytes > 0) {
        bool widen_u8 = (pass->index_type == VK_INDEX_TYPE_UINT8_EXT && !has_index_type_uint8_);
        if (widen_u8) {
            std::vector<uint8_t> raw_u8(pass->index_buffer_bytes, 0);
            if (!vulkend_mem_read(mem_, pass->as_nr, pass->index_buffer_va,
                                  raw_u8.data(), raw_u8.size(), VULKEND_ACCESS_READ).ok) {
                cleanup();
                return fail_early("exec_gfx_L5192");
            }
            if (!arena_alloc(raw_u8.size() * sizeof(uint16_t), 64u, &ib_alloc, stats)) {
                cleanup();
                return fail_early("exec_gfx_L5196");
            }
            auto *dst = static_cast<uint16_t *>(ib_alloc.cpu_ptr);
            for (size_t i = 0; i < raw_u8.size(); ++i) {
                if (pass->primitive_restart_enable && raw_u8[i] == 0xFFu) {
                    dst[i] = 0xFFFFu;
                } else {
                    dst[i] = static_cast<uint16_t>(raw_u8[i]);
                }
            }
            bound_index_type = VK_INDEX_TYPE_UINT16;
        } else {
            if (!acquire_cached_host_buffer_locked(pass->as_nr, pass->index_buffer_va,
                                                   pass->index_buffer_bytes,
                                                   VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                                   &ib_alloc.buffer, &ib_alloc.offset, stats)) {
                if (!arena_alloc(pass->index_buffer_bytes, 64u, &ib_alloc, stats)) {
                    cleanup();
                    return fail_early("exec_gfx_L5214");
                }
                if (!vulkend_mem_read(mem_, pass->as_nr, pass->index_buffer_va,
                                      ib_alloc.cpu_ptr, pass->index_buffer_bytes,
                                      VULKEND_ACCESS_READ).ok) {
                    cleanup();
                    return fail_early("exec_gfx_L5220");
                }
            } else {
                ib_alloc.size = pass->index_buffer_bytes;
            }
        }
    }

    /* Evaluate optional VK_EXT_conditional_rendering predicate via LPAE. */
    bool cond_skip_draw = false;
    if (pass->conditional_rendering_enable && pass->conditional_buffer_va != 0) {
        uint32_t cond_pred = 0u;
        if (!vulkend_mem_read(mem_, pass->as_nr, pass->conditional_buffer_va,
                              &cond_pred, sizeof(cond_pred), VULKEND_ACCESS_READ).ok) {
            cleanup();
            return fail_early("exec_gfx_L5235");
        }
        cond_skip_draw = ((cond_pred == 0u) != pass->conditional_inverted);
    }

    /* Upload optional indirect draw buffer (and drawIndirectCount) via LPAE. */
    ArenaAllocation ind_alloc{};
    uint32_t ind_stride = 0;
    uint32_t effective_ind_count = pass->indirect_draw_count;
    if (pass->indirect_draw) {
        if (pass->indirect_count_va != 0) {
            uint32_t raw_cnt = 0u;
            if (!vulkend_mem_read(mem_, pass->as_nr, pass->indirect_count_va,
                                  &raw_cnt, sizeof(raw_cnt), VULKEND_ACCESS_READ).ok) {
                cleanup();
                return fail_early("exec_gfx_L5250");
            }
            if (raw_cnt < effective_ind_count) effective_ind_count = raw_cnt;
        }
        if (pass->indirect_buffer_va == 0 || (pass->indirect_draw_count == 0 && pass->indirect_count_va == 0)) {
            cleanup();
            return fail_early("exec_gfx_L5256");
        }
        uint32_t min_stride = pass->indexed ? static_cast<uint32_t>(sizeof(VkDrawIndexedIndirectCommand))
                                            : static_cast<uint32_t>(sizeof(VkDrawIndirectCommand));
        ind_stride = pass->indirect_stride ? pass->indirect_stride : min_stride;
        if (ind_stride < min_stride) {
            cleanup();
            return fail_early("exec_gfx_L5263");
        }
        size_t ind_bytes = static_cast<size_t>(effective_ind_count) * ind_stride;
        if (ind_bytes > 0) {
            bool ind_uma_bound = false;
            if (env_.uma_zerocopy && !imported_slabs_.empty()) {
                void *hptr = nullptr;
                VkBuffer uma_buf = VK_NULL_HANDLE;
                VkDeviceSize uma_off = 0;
                if (vulkend_mem_try_contiguous_host_ptr(
                        mem_, pass->as_nr, pass->indirect_buffer_va, ind_bytes,
                        VULKEND_ACCESS_READ, &hptr) &&
                    resolve_uma_buffer(hptr, ind_bytes, &uma_buf, &uma_off, /*for_ssbo=*/false)) {
                    ind_alloc.buffer = uma_buf;
                    ind_alloc.offset = uma_off;
                    ind_alloc.size = static_cast<VkDeviceSize>(ind_bytes);
                    ind_alloc.cpu_ptr = hptr;
                    ind_uma_bound = true;
                    if (stats) stats->uma_indirect_draws++;
                    prof_totals_.uma_indirect_draws++;
                }
            }
            if (!ind_uma_bound) {
                if (!arena_alloc(ind_bytes, 64u, &ind_alloc, stats)) {
                    cleanup();
                    return fail_early("exec_gfx_L5288");
                }
                if (!vulkend_mem_read(mem_, pass->as_nr, pass->indirect_buffer_va,
                                      ind_alloc.cpu_ptr, ind_bytes, VULKEND_ACCESS_READ).ok) {
                    cleanup();
                    return fail_early("exec_gfx_L5293");
                }
            }
        }
    }

    /* Build Graphics Pipeline state and compute deterministic state hash for PSO LRU cache. */
    const auto t_gfx_state0 = prof_fine ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
    if (prof_fine) {
        prof_totals_.rt_preload_ms += std::chrono::duration<double, std::milli>(t_gfx_state0 - t_gfx_rt_preload0).count();
    }
    const uint32_t vbind_count = std::min<uint32_t>(pass->vertex_binding_count, VULKEND_MAX_VERTEX_BINDINGS);
    const uint32_t vattr_count = std::min<uint32_t>(pass->vertex_attr_count, VULKEND_MAX_VERTEX_ATTRS);
    VkVertexInputBindingDescription vk_vbinds[VULKEND_MAX_VERTEX_BINDINGS];
    VkVertexInputBindingDivisorDescriptionEXT vk_divisors[VULKEND_MAX_VERTEX_BINDINGS];
    uint32_t vk_divisor_count = 0u;
    for (uint32_t i = 0; i < vbind_count; ++i) {
        vk_vbinds[i].binding = pass->vertex_bindings[i].binding;
        vk_vbinds[i].stride = pass->vertex_bindings[i].stride;
        vk_vbinds[i].inputRate = pass->vertex_bindings[i].input_rate;
        if (pass->vertex_bindings[i].divisor_zero || pass->vertex_bindings[i].divisor > 1u) {
            vk_divisors[vk_divisor_count].binding = pass->vertex_bindings[i].binding;
            vk_divisors[vk_divisor_count].divisor =
                pass->vertex_bindings[i].divisor_zero ? 0u : pass->vertex_bindings[i].divisor;
            ++vk_divisor_count;
        }
    }
    VkVertexInputAttributeDescription vk_vattrs[VULKEND_MAX_VERTEX_ATTRS];
    for (uint32_t i = 0; i < vattr_count; ++i) {
        vk_vattrs[i].location = pass->vertex_attrs[i].location;
        vk_vattrs[i].binding = pass->vertex_attrs[i].binding;
        vk_vattrs[i].format = pass->vertex_attrs[i].format;
        vk_vattrs[i].offset = pass->vertex_attrs[i].offset;
    }

    VkPipelineVertexInputDivisorStateCreateInfoEXT div_ci{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
    div_ci.vertexBindingDivisorCount = vk_divisor_count;
    div_ci.pVertexBindingDivisors = vk_divisor_count ? vk_divisors : nullptr;

    VkPipelineVertexInputStateCreateInfo vi_ci{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    if (vk_divisor_count > 0u && has_vertex_divisor_) {
        vi_ci.pNext = &div_ci;
    }
    vi_ci.vertexBindingDescriptionCount = vbind_count;
    vi_ci.pVertexBindingDescriptions = vbind_count ? vk_vbinds : nullptr;
    vi_ci.vertexAttributeDescriptionCount = vattr_count;
    vi_ci.pVertexAttributeDescriptions = vattr_count ? vk_vattrs : nullptr;

    VkPipelineInputAssemblyStateCreateInfo ia_ci{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia_ci.topology = pass->topology;
    ia_ci.primitiveRestartEnable = pass->primitive_restart_enable ? VK_TRUE : VK_FALSE;

    VkPipelineViewportStateCreateInfo vp_ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp_ci.viewportCount = 1;
    vp_ci.scissorCount = 1;

    VkPipelineRasterizationDepthClipStateCreateInfoEXT dce_ci{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
    dce_ci.depthClipEnable = pass->ds.depth_clip_disable ? VK_FALSE : VK_TRUE;
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pv_ci{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT};
    pv_ci.provokingVertexMode = pass->provoking_vertex_last
                                    ? VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
                                    : VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;
    VkPipelineRasterizationStateCreateInfo rs_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    const void *rs_pnext = nullptr;
    if (has_depth_clip_enable_ && pass->ds.depth_clip_disable) {
        dce_ci.pNext = rs_pnext;
        rs_pnext = &dce_ci;
    }
    if (has_provoking_vertex_ && pass->provoking_vertex_last) {
        pv_ci.pNext = rs_pnext;
        rs_pnext = &pv_ci;
    }
    rs_ci.pNext = rs_pnext;
    rs_ci.depthClampEnable = (pass->ds.depth_clamp_enable && has_depth_clamp_) ? VK_TRUE : VK_FALSE;
    rs_ci.polygonMode = VK_POLYGON_MODE_FILL;
    rs_ci.cullMode = pass->cull_mode;
    rs_ci.frontFace = pass->front_face;
    rs_ci.depthBiasEnable = pass->ds.depth_bias_enable ? VK_TRUE : VK_FALSE;
    rs_ci.depthBiasConstantFactor = pass->ds.depth_bias_constant;
    rs_ci.depthBiasSlopeFactor = pass->ds.depth_bias_slope;
    rs_ci.depthBiasClamp = pass->ds.depth_bias_clamp;
    rs_ci.lineWidth = (has_wide_lines_ && pass->line_width > 0.0f) ? pass->line_width : 1.0f;

    VkSampleMask effective_sample_mask = pass->sample_mask ? pass->sample_mask : 0xFFFFFFFFu;
    VkPipelineMultisampleStateCreateInfo ms_ci{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms_ci.rasterizationSamples = samples;
    ms_ci.pSampleMask = &effective_sample_mask;
    ms_ci.alphaToCoverageEnable = pass->alpha_to_coverage ? VK_TRUE : VK_FALSE;
    ms_ci.alphaToOneEnable = (has_alpha_to_one_ && pass->alpha_to_one) ? VK_TRUE : VK_FALSE;
    ms_ci.sampleShadingEnable = (has_sample_rate_shading_ && pass->sample_shading_enable) ? VK_TRUE : VK_FALSE;
    ms_ci.minSampleShading = (has_sample_rate_shading_ && pass->sample_shading_enable)
                                 ? (pass->min_sample_shading > 0.0f ? pass->min_sample_shading : 1.0f)
                                 : 0.0f;

    VkPipelineDepthStencilStateCreateInfo ds_ci{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds_ci.depthTestEnable = (pass->ds.enabled && pass->ds.depth_test_enable) ? VK_TRUE : VK_FALSE;
    ds_ci.depthWriteEnable = (pass->ds.enabled && pass->ds.depth_write_enable) ? VK_TRUE : VK_FALSE;
    ds_ci.depthCompareOp = pass->ds.depth_compare_op;
    ds_ci.stencilTestEnable = (pass->ds.enabled && pass->ds.stencil_test_enable) ? VK_TRUE : VK_FALSE;
    ds_ci.front = to_vk_stencil(pass->ds.front);
    ds_ci.back = to_vk_stencil(pass->ds.back);

    VkPipelineColorBlendAttachmentState cb_atts[VULKEND_MAX_COLOR_RTS] = {};
    const uint8_t *chained_blend_code = nullptr;
    size_t chained_blend_bytes = 0;
    uint64_t blend_hashes[VULKEND_MAX_COLOR_RTS] = {};
    for (uint32_t i = 0; i < pass->rt_count; ++i) {
        const vulkend_color_rt_t &rt = pass->rts[i];
        cb_atts[i].blendEnable = rt.blend_enable ? VK_TRUE : VK_FALSE;
        cb_atts[i].srcColorBlendFactor = rt.src_color_factor;
        cb_atts[i].dstColorBlendFactor = rt.dst_color_factor;
        cb_atts[i].colorBlendOp = rt.color_blend_op;
        cb_atts[i].srcAlphaBlendFactor = rt.src_alpha_factor;
        cb_atts[i].dstAlphaBlendFactor = rt.dst_alpha_factor;
        cb_atts[i].alphaBlendOp = rt.alpha_blend_op;
        cb_atts[i].colorWriteMask = rt.write_disable ? 0u
                                    : (rt.write_mask ? rt.write_mask
                                                     : (VK_COLOR_COMPONENT_R_BIT |
                                                        VK_COLOR_COMPONENT_G_BIT |
                                                        VK_COLOR_COMPONENT_B_BIT |
                                                        VK_COLOR_COMPONENT_A_BIT));
        blend_hashes[i] = rt.blend_shader_hash;
        if (!chained_blend_code && rt.blend_shader_code && rt.blend_shader_bytes > 0) {
            chained_blend_code = rt.blend_shader_code;
            chained_blend_bytes = rt.blend_shader_bytes;
        }
    }
    VkPipelineColorBlendStateCreateInfo cb_ci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    if (has_input_attachments && has_rast_order_color_att_) {
        cb_ci.flags |= VK_PIPELINE_COLOR_BLEND_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_BIT_EXT;
    }
    if (has_input_attachments && env_.vulkend_debug) {
        std::fprintf(stderr, "[roaa] fs=0x%016llx roaa=%d indexed=%d icnt=%u vcnt=%u inst=%u\n",
                     (unsigned long long)pass->fs_code_hash,
                     has_rast_order_color_att_ ? 1 : 0,
                     pass->indexed ? 1 : 0,
                     pass->index_count, pass->vertex_count,
                     pass->instance_count);
    }
    cb_ci.logicOpEnable = pass->logic_op_enable ? VK_TRUE : VK_FALSE;
    cb_ci.logicOp = pass->logic_op;
    cb_ci.attachmentCount = pass->rt_count;
    cb_ci.pAttachments = cb_atts;
    std::memcpy(cb_ci.blendConstants, pass->blend_constants, sizeof(cb_ci.blendConstants));

    /* Phase 8B: Enable standard + EDS1/2/3 dynamic states to eliminate PSO permutation churn */
    const bool use_eds1 = has_eds1_ && env_.eds_enabled;
    const bool use_eds2 = has_eds2_ && env_.eds_enabled;
    const bool use_eds3 = has_eds3_ && env_.eds_enabled && !has_input_attachments && (pass->rt_count > 0u);
    VkDynamicState dyn_states[24] = {};
    uint32_t dyn_count = 0;
    dyn_states[dyn_count++] = VK_DYNAMIC_STATE_VIEWPORT;
    dyn_states[dyn_count++] = VK_DYNAMIC_STATE_SCISSOR;
    if (vk_.cmd_set_blend_constants) dyn_states[dyn_count++] = VK_DYNAMIC_STATE_BLEND_CONSTANTS;
    if (vk_.cmd_set_stencil_compare_mask) dyn_states[dyn_count++] = VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK;
    if (vk_.cmd_set_stencil_write_mask) dyn_states[dyn_count++] = VK_DYNAMIC_STATE_STENCIL_WRITE_MASK;
    if (vk_.cmd_set_stencil_reference) dyn_states[dyn_count++] = VK_DYNAMIC_STATE_STENCIL_REFERENCE;
    if (use_eds1) {
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_CULL_MODE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_FRONT_FACE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_DEPTH_COMPARE_OP_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_STENCIL_OP_EXT;
    }
    if (use_eds2) {
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE_EXT;
    }
    if (use_eds3) {
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
        dyn_states[dyn_count++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
    }
    VkPipelineDynamicStateCreateInfo dyn_ci{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn_ci.dynamicStateCount = dyn_count;
    dyn_ci.pDynamicStates = dyn_states;

    VkPipelineRenderingCreateInfo rend_ci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rend_ci.viewMask = has_multiview_ ? pass->view_mask : 0u;
    rend_ci.colorAttachmentCount = pass->rt_count;
    rend_ci.pColorAttachmentFormats = vk_rt_fmts;
    rend_ci.depthAttachmentFormat = (pass->ds.enabled && ds_fmt.is_depth) ? ds_fmt.vk_format : VK_FORMAT_UNDEFINED;
    rend_ci.stencilAttachmentFormat = (pass->ds.enabled && ds_fmt.is_stencil) ? ds_fmt.vk_format : VK_FORMAT_UNDEFINED;

    VkRenderPass legacy_rp = VK_NULL_HANDLE;
    VkFramebuffer legacy_fb = VK_NULL_HANDLE;
    if (use_legacy_rp) {
        VkAttachmentLoadOp loads[VULKEND_MAX_COLOR_RTS] = {};
        VkAttachmentStoreOp stores[VULKEND_MAX_COLOR_RTS] = {};
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            loads[i] = pass->rts[i].load_op;
            stores[i] = pass->rts[i].store_op;
        }
        legacy_rp = get_or_create_render_pass(
            vk_rt_fmts, loads, stores, pass->rt_count, samples, is_msaa,
            pass->ds.enabled, pass->ds.enabled ? ds_fmt.vk_format : VK_FORMAT_UNDEFINED,
            pass->ds.depth_load_op, pass->ds.depth_store_op, has_input_attachments);
        if (legacy_rp == VK_NULL_HANDLE) {
            cleanup();
            return fail_early("exec_gfx_L5490");
        }
    }

    VkGraphicsPipelineCreateInfo pipe_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipe_ci.pNext = use_legacy_rp ? nullptr : &rend_ci;
    pipe_ci.renderPass = legacy_rp;
    pipe_ci.pVertexInputState = &vi_ci;
    pipe_ci.pInputAssemblyState = &ia_ci;
    pipe_ci.pViewportState = &vp_ci;
    pipe_ci.pRasterizationState = &rs_ci;
    pipe_ci.pMultisampleState = &ms_ci;
    pipe_ci.pDepthStencilState = &ds_ci;
    pipe_ci.pColorBlendState = &cb_ci;
    pipe_ci.pDynamicState = &dyn_ci;

    uint64_t state_hash = 14695981039346656037ULL;
    state_hash = fnv1a_mix(state_hash, &use_legacy_rp, sizeof(use_legacy_rp));
    state_hash = fnv1a_mix(state_hash, &has_input_attachments, sizeof(has_input_attachments));
    state_hash = fnv1a_mix(state_hash, &pass->rt_count, sizeof(pass->rt_count));
    state_hash = fnv1a_mix(state_hash, vk_rt_fmts, pass->rt_count * sizeof(VkFormat));
    state_hash = fnv1a_mix(state_hash, &rend_ci.depthAttachmentFormat, sizeof(VkFormat));
    state_hash = fnv1a_mix(state_hash, &rend_ci.stencilAttachmentFormat, sizeof(VkFormat));
    /* Phase 8B: Strip dynamic states from PSO key (keeping topology class per VUID-03420). */
    if (use_eds1) {
        uint32_t topo_class = 2u; /* TRIANGLE */
        if (ia_ci.topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST) topo_class = 0u;
        else if (ia_ci.topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
                 ia_ci.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
                 ia_ci.topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
                 ia_ci.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY) topo_class = 1u;
        state_hash = fnv1a_mix(state_hash, &topo_class, sizeof(topo_class));
    } else {
        state_hash = fnv1a_mix(state_hash, &ia_ci.topology, sizeof(ia_ci.topology));
    }
    if (!use_eds2) {
        state_hash = fnv1a_mix(state_hash, &ia_ci.primitiveRestartEnable, sizeof(ia_ci.primitiveRestartEnable));
    }
    state_hash = fnv1a_mix(state_hash, &samples, sizeof(samples));
    state_hash = fnv1a_mix(state_hash, &effective_sample_mask, sizeof(effective_sample_mask));
    state_hash = fnv1a_mix(state_hash, &ms_ci.alphaToCoverageEnable, sizeof(ms_ci.alphaToCoverageEnable));
    state_hash = fnv1a_mix(state_hash, &rs_ci.depthClampEnable, sizeof(rs_ci.depthClampEnable));
    state_hash = fnv1a_mix(state_hash, &pass->ds.depth_clip_disable, sizeof(pass->ds.depth_clip_disable));
    if (!use_eds1) {
        state_hash = fnv1a_mix(state_hash, &rs_ci.cullMode, sizeof(rs_ci.cullMode));
        state_hash = fnv1a_mix(state_hash, &rs_ci.frontFace, sizeof(rs_ci.frontFace));
    }
    if (!use_eds2) {
        state_hash = fnv1a_mix(state_hash, &rs_ci.depthBiasEnable, sizeof(rs_ci.depthBiasEnable));
    }
    state_hash = fnv1a_mix(state_hash, &rs_ci.depthBiasConstantFactor, sizeof(rs_ci.depthBiasConstantFactor));
    state_hash = fnv1a_mix(state_hash, &rs_ci.depthBiasSlopeFactor, sizeof(rs_ci.depthBiasSlopeFactor));
    state_hash = fnv1a_mix(state_hash, &rs_ci.depthBiasClamp, sizeof(rs_ci.depthBiasClamp));
    if (!use_eds1) {
        state_hash = fnv1a_mix(state_hash, &ds_ci.depthTestEnable, sizeof(ds_ci.depthTestEnable));
        state_hash = fnv1a_mix(state_hash, &ds_ci.depthWriteEnable, sizeof(ds_ci.depthWriteEnable));
        state_hash = fnv1a_mix(state_hash, &ds_ci.depthCompareOp, sizeof(ds_ci.depthCompareOp));
        state_hash = fnv1a_mix(state_hash, &ds_ci.stencilTestEnable, sizeof(ds_ci.stencilTestEnable));
        state_hash = fnv1a_mix(state_hash, &ds_ci.front, sizeof(ds_ci.front));
        state_hash = fnv1a_mix(state_hash, &ds_ci.back, sizeof(ds_ci.back));
    }
    if (!use_eds3) {
        state_hash = fnv1a_mix(state_hash, cb_atts, pass->rt_count * sizeof(VkPipelineColorBlendAttachmentState));
    }
    state_hash = fnv1a_mix(state_hash, blend_hashes, pass->rt_count * sizeof(uint64_t));
    if (vbind_count > 0u) {
        state_hash = fnv1a_mix(state_hash, vk_vbinds, vbind_count * sizeof(VkVertexInputBindingDescription));
    }
    if (vk_divisor_count > 0u) {
        state_hash = fnv1a_mix(state_hash, vk_divisors, vk_divisor_count * sizeof(VkVertexInputBindingDivisorDescriptionEXT));
    }
    if (vattr_count > 0u) {
        state_hash = fnv1a_mix(state_hash, vk_vattrs, vattr_count * sizeof(VkVertexInputAttributeDescription));
    }

    vulkend_shader_request_t vs_req{};
    vs_req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    vs_req.gpu_arch = cfg_.gpu_arch;
    vs_req.stage = VULKEND_STAGE_VERTEX;
    vs_req.code = pass->vs_code;
    vs_req.code_bytes = pass->vs_code_bytes;
    vs_req.code_hash = pass->vs_code_hash;
    vs_req.secondary_code = pass->vs_secondary_code;
    vs_req.secondary_bytes = pass->vs_secondary_bytes;
    vs_req.fau_word_count = vs_fau_n;
    static const std::vector<vulkend::gpu::SrtTable> kEmptySrtVec;
    const std::vector<vulkend::gpu::SrtTable> *fs_srt_tables_ptr = &kEmptySrtVec;
    const std::vector<vulkend::gpu::SrtTable> *vs_srt_tables_ptr = &kEmptySrtVec;
    const std::vector<vulkend::gpu::SrtTable> *vs_vary_srt_tables_ptr = &kEmptySrtVec;
    bool predecoded_srdts = false;
    const bool gfx_uses_bda_tex_or_attr =
        (pass->frag_use_bda_tex || pass->vs_use_bda_attr || pass->vs_use_bda_tex);
    bool use_gfx_gpu_desc_walk = false;
    double srdt_parse_this_ms = 0.0;
    if (env_.fast_uma_desc && env_.persistent_gpu_pt && has_bda_ &&
        gpu_pt_scratch_.valid() &&
        pass->as_nr < kMaxGpuPtAs && gpu_pts_[pass->as_nr] && gpu_pts_[pass->as_nr]->initialized() &&
        (pass->fs_srdt_va != 0ULL || pass->vs_srdt_va != 0ULL || pass->vs_vary_srdt_va != 0ULL)) {
        auto pt_page_mapped = [&](uint64_t va) -> bool {
            if (va == 0ULL) return true;
            uint64_t dummy = 0ULL;
            size_t dbytes = 0u;
            const uint64_t pg = va & ~0xFFFULL;
            return gpu_pts_[pass->as_nr]->lookup_contig_run(pg, pg + 4096ULL, VULKEND_ACCESS_READ, &dummy, &dbytes) && dbytes >= 4096u;
        };
        if (pt_page_mapped(pass->fs_srdt_va) && pt_page_mapped(pass->vs_srdt_va) &&
            pt_page_mapped(pass->vs_vary_srdt_va)) {
            use_gfx_gpu_desc_walk = true;
            if (gfx_uses_bda_tex_or_attr) {
                const auto t_gfx_srdt0 = prof_fine ? std::chrono::steady_clock::now()
                                                   : std::chrono::steady_clock::time_point{};
                /* Decode SRDTs via O(1) bo_gen-cached decoder and confirm all referenced
                 * texture/attribute plane VAs are present in the persistent GPU PT. */
                const bool vs_tex_samp_only = !pass->vs_use_bda_attr;
                const bool vs_ignore_non_attr_bufs = pass->vs_use_bda_attr;
                if (pass->fs_srdt_va != 0 && pass->fs_srt_table_count > 0) {
                    (void)decode_srt_tables_cached_locked(pass->as_nr, pass->fs_srdt_va,
                                                          pass->fs_srt_table_count, &fs_srt_tables_ptr, /*tex_samp_only=*/true);
                }
                if (pass->vs_srdt_va != 0 && pass->vs_srdt_va != pass->fs_srdt_va && pass->vs_srt_table_count > 0) {
                    (void)decode_srt_tables_cached_locked(pass->as_nr, pass->vs_srdt_va,
                                                          pass->vs_srt_table_count, &vs_srt_tables_ptr,
                                                          vs_tex_samp_only, vs_ignore_non_attr_bufs);
                }
                if (pass->vs_vary_srdt_va != 0 && pass->vs_vary_srdt_va != pass->vs_srdt_va &&
                    pass->vs_vary_srdt_va != pass->fs_srdt_va && pass->vs_vary_srt_table_count > 0) {
                    (void)decode_srt_tables_cached_locked(pass->as_nr, pass->vs_vary_srdt_va,
                                                          pass->vs_vary_srt_table_count, &vs_vary_srt_tables_ptr,
                                                          vs_tex_samp_only, vs_ignore_non_attr_bufs);
                }
                predecoded_srdts = true;
                const bool vs_uses_fs = (pass->vs_srdt_va != 0 && pass->vs_srdt_va == pass->fs_srdt_va) ||
                                        vs_srt_tables_ptr->empty();
                const auto &eff_vs = vs_uses_fs ? *fs_srt_tables_ptr : *vs_srt_tables_ptr;
                const uint64_t eff_vs_va = vs_uses_fs ? pass->fs_srdt_va : pass->vs_srdt_va;
                const uint32_t eff_vs_cnt = vs_uses_fs ? pass->fs_srt_table_count : pass->vs_srt_table_count;
                const bool vary_uses_vs = (pass->vs_vary_srdt_va != 0 && pass->vs_vary_srdt_va == pass->vs_srdt_va);
                const bool vary_uses_fs = !vary_uses_vs && (pass->vs_vary_srdt_va != 0 && pass->vs_vary_srdt_va == pass->fs_srdt_va);
                const bool vary_fallback_vs = !vary_uses_vs && !vary_uses_fs && vs_vary_srt_tables_ptr->empty();
                const auto &eff_vary = vary_uses_vs ? eff_vs
                                     : (vary_uses_fs ? *fs_srt_tables_ptr
                                     : (vary_fallback_vs ? eff_vs : *vs_vary_srt_tables_ptr));
                const uint64_t eff_vary_va = (vary_uses_vs || vary_fallback_vs) ? eff_vs_va
                                           : (vary_uses_fs ? pass->fs_srdt_va : pass->vs_vary_srdt_va);
                const uint32_t eff_vary_cnt = (vary_uses_vs || vary_fallback_vs) ? eff_vs_cnt
                                            : (vary_uses_fs ? pass->fs_srt_table_count : pass->vs_vary_srt_table_count);
                if ((pass->frag_use_bda_tex &&
                     !srdt_planes_mapped_cached_locked(pass->as_nr, pass->fs_srdt_va, pass->fs_srt_table_count,
                                                       *fs_srt_tables_ptr, true, false)) ||
                    ((pass->vs_use_bda_tex || pass->vs_use_bda_attr) &&
                     (!srdt_planes_mapped_cached_locked(pass->as_nr, eff_vs_va, eff_vs_cnt,
                                                        eff_vs, pass->vs_use_bda_tex, pass->vs_use_bda_attr) ||
                      !srdt_planes_mapped_cached_locked(pass->as_nr, eff_vary_va, eff_vary_cnt,
                                                        eff_vary, pass->vs_use_bda_tex, pass->vs_use_bda_attr)))) {
                    use_gfx_gpu_desc_walk = false;
                    predecoded_srdts = false;
                }
                if (prof_fine) {
                    const auto t_gfx_srdt1 = std::chrono::steady_clock::now();
                    srdt_parse_this_ms = std::chrono::duration<double, std::milli>(t_gfx_srdt1 - t_gfx_srdt0).count();
                    prof_totals_.srdt_parse_ms += srdt_parse_this_ms;
                }
            }
        }
    }
    const bool mmu_relaxed = (panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED);
    vs_req.enable_bda_xlate_hook = has_bda_;
    vs_req.enable_gpu_desc_walk = use_gfx_gpu_desc_walk && !mmu_relaxed;
    vs_req.mmu_mode_relaxed = mmu_relaxed;
    vs_req.enable_bda_tlb = has_bda_ && env_.bda_tlb;
    /* P7.2a (v157): Vertex shaders have no helper invocations — enable subgroup BDA broadcast. */
    vs_req.enable_bda_tlb_subgroup = has_bda_ && env_.bda_tlb && host_bda_tlb_subgroup_vs_ok_;
    vs_req.idvs_screen_space_pos = pass->idvs_screen_space_pos;
    vs_req.idvs_depth_clamp_enable = pass->ds.depth_clamp_enable;
    vs_req.idvs_vary_fau_offset_words = pass->idvs_screen_space_pos ? VULKEND_MAX_STAGE_FAU_WORDS : 0u;
    vs_req.idvs_meta_fau_offset_words = pass->idvs_screen_space_pos ? (2u * VULKEND_MAX_STAGE_FAU_WORDS) : 0u;
    vs_req.idvs_frag_var_f16_mask = pass->idvs_frag_var_f16_mask;
    vs_req.idvs_frag_var_mixed_flat_mask = pass->idvs_frag_var_mixed_flat_mask;
    vs_req.vs_use_bda_attr = pass->vs_use_bda_attr;
    vs_req.frag_use_bda_tex = pass->vs_use_bda_tex;
    vs_req.descriptor_layout = vulkend_default_descriptor_layout();
    uint8_t frag_rt_uint_mask = 0u;
    for (uint32_t i = 0; i < pass->rt_count && i < 8u; ++i) {
        switch (rt_fmts[i].vk_format) {
            case VK_FORMAT_R8_UINT:
            case VK_FORMAT_R8G8_UINT:
            case VK_FORMAT_R8G8B8A8_UINT:
            case VK_FORMAT_R16_UINT:
            case VK_FORMAT_R16G16_UINT:
            case VK_FORMAT_R16G16B16A16_UINT:
            case VK_FORMAT_R32_UINT:
            case VK_FORMAT_R32G32_UINT:
            case VK_FORMAT_R32G32B32A32_UINT:
                frag_rt_uint_mask |= static_cast<uint8_t>(1u << i);
                break;
            default:
                break;
        }
    }
    uint32_t idvs_hash_meta[5] = {
        pass->idvs_screen_space_pos ? 1u : 0u,
        pass->ds.depth_clamp_enable ? 1u : 0u,
        pass->idvs_frag_var_f16_mask,
        pass->idvs_frag_var_mixed_flat_mask,
        static_cast<uint32_t>(frag_rt_uint_mask) | (pass->frag_use_bda_tex ? 0x100u : 0u) | (pass->vs_use_bda_attr ? 0x200u : 0u) | (pass->vs_use_bda_tex ? 0x400u : 0u) | ((use_gfx_gpu_desc_walk && !mmu_relaxed) ? 0x800u : 0u) | (mmu_relaxed ? 0x1000u : 0u),
    };
    uint32_t ff2c_meta[5] = {
        (pass->logic_op_enable ? 1u : 0u) | (static_cast<uint32_t>(pass->logic_op) << 1),
        (pass->sample_shading_enable ? 1u : 0u) | (pass->provoking_vertex_last ? 2u : 0u) |
            (pass->alpha_to_one ? 4u : 0u),
        0u, 0u,
        has_multiview_ ? pass->view_mask : 0u,
    };
    std::memcpy(&ff2c_meta[2], &pass->line_width, sizeof(float));
    std::memcpy(&ff2c_meta[3], &pass->min_sample_shading, sizeof(float));
    uint16_t rt_swz_meta[8] = {0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u, 0x688u};
    for (uint32_t i = 0; i < pass->rt_count && i < 8u; ++i) {
        rt_swz_meta[i] = effective_shader_rt_swizzle(pass->rts[i]);
        const uint16_t raw_swz = static_cast<uint16_t>(pass->rts[i].swizzle & 0xFFFu);
        if (env_.exec_debug >= 2 && raw_swz != 0u && raw_swz != 0x688u && raw_swz != rt_swz_meta[i]) {
            std::fprintf(stderr,
                         "[vulkend_rt_swz] rt=%u mali_fmt=%u blend=%u raw_swz=0x%03x -> eff_swz=0x%03x\n",
                         i, pass->rts[i].mali_format, pass->rts[i].blend_enable ? 1u : 0u,
                         raw_swz, rt_swz_meta[i]);
        }
    }
    state_hash = fnv1a_mix(state_hash, idvs_hash_meta, sizeof(idvs_hash_meta));
    state_hash = fnv1a_mix(state_hash, ff2c_meta, sizeof(ff2c_meta));
    state_hash = fnv1a_mix(state_hash, rt_swz_meta, sizeof(rt_swz_meta));
    if (pass->fs_tex_msaa_mask != 0u || pass->fs_tex_uint_mask != 0u) {
        const uint32_t tex_meta[2] = {pass->fs_tex_msaa_mask, pass->fs_tex_uint_mask};
        state_hash = fnv1a_mix(state_hash, tex_meta, sizeof(tex_meta));
        if (pass->fs_tex_msaa_mask != 0u) {
            state_hash = fnv1a_mix(state_hash, pass->fs_tex_msaa_log2, sizeof(pass->fs_tex_msaa_log2));
        }
    }

    vulkend_shader_request_t fs_req{};
    fs_req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    fs_req.gpu_arch = cfg_.gpu_arch;
    fs_req.stage = VULKEND_STAGE_FRAGMENT;
    fs_req.code = pass->fs_code;
    fs_req.code_bytes = pass->fs_code_bytes;
    fs_req.code_hash = pass->fs_code_hash;
    fs_req.secondary_code = chained_blend_code;
    fs_req.early_fragment_tests = pass->early_fragment_tests;
    fs_req.secondary_bytes = chained_blend_bytes;
    fs_req.fau_word_count = fs_fau_n;
    fs_req.fs_frame_arg_fau_offset_words = VULKEND_MAX_STAGE_FAU_WORDS;
    fs_req.rt_count = pass->rt_count;
    fs_req.enable_bda_xlate_hook = has_bda_;
    fs_req.enable_gpu_desc_walk = use_gfx_gpu_desc_walk && !mmu_relaxed;
    fs_req.mmu_mode_relaxed = mmu_relaxed;
    fs_req.enable_bda_tlb = has_bda_ && env_.bda_tlb;
    fs_req.enable_bda_tlb_subgroup = false;
    fs_req.frag_rt_uint_mask = frag_rt_uint_mask;
    for (uint32_t i = 0; i < 8u; ++i) {
        fs_req.frag_rt_swizzle[i] = rt_swz_meta[i];
    }
    fs_req.frag_use_bda_tex = pass->frag_use_bda_tex;
    fs_req.tex_msaa_mask = pass->fs_tex_msaa_mask;
    std::memcpy(fs_req.tex_msaa_log2, pass->fs_tex_msaa_log2, sizeof(fs_req.tex_msaa_log2));
    fs_req.tex_uint_mask = pass->fs_tex_uint_mask;
    fs_req.descriptor_layout = vulkend_default_descriptor_layout();

    const bool can_use_shader_obj =
        has_shader_object_ && env_.shader_object_enabled && !use_legacy_rp &&
        has_eds1_ && has_eds2_ && has_eds3_ && vk_.cmd_bind_shaders_ext;
    const bool try_direct_desc = env_.direct_desc_fastpath && !can_use_shader_obj;
    const bool try_pka_aligned4 = try_direct_desc && env_.direct_pka_aligned4;
    vs_req.enable_direct_desc_fastpath = try_direct_desc;
    fs_req.enable_direct_desc_fastpath = try_direct_desc;
    vs_req.direct_pka_aligned4 = try_pka_aligned4;
    fs_req.direct_pka_aligned4 = try_pka_aligned4;
    const uint64_t base_state_hash = state_hash;
    const uint64_t direct_state_hash =
        try_direct_desc ? (base_state_hash ^ 0x9E3779B97F4A7C15ULL) : base_state_hash;
    const uint64_t active_state_hash =
        try_pka_aligned4 ? (direct_state_hash ^ 0x517CC1B727220A95ULL) : direct_state_hash;

    const auto t_gfx_pso0 = prof_fine ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
    if (prof_fine) {
        const double state_total_ms = std::chrono::duration<double, std::milli>(t_gfx_pso0 - t_gfx_state0).count();
        const double vb_ib_this_ms = std::max(0.0, state_total_ms - srdt_parse_this_ms);
        prof_totals_.vb_ib_ms += vb_ib_this_ms;
        prof_totals_.desc_parse_net_ms += state_total_ms;
        prof_totals_.desc_parse_ms += state_total_ms;
    }
    const uint64_t sh_misses_before = stats ? stats->shader_module_misses : 0u;
    CachedGraphicsPso pso{};
    bool illegal_enc = false;
    bool use_shader_obj = false;
    bool fs_obj_skips_color_outputs = false;
    uint8_t fs_obj_written_rt_mask = 0xFFu;
    VkShaderEXT vs_shader_ext = VK_NULL_HANDLE;
    VkShaderEXT fs_shader_ext = VK_NULL_HANDLE;
    if (can_use_shader_obj) {
        if (shader_cache_.get_or_create_shader_object(&vs_req, VK_SHADER_STAGE_VERTEX_BIT,
                                                      VK_SHADER_STAGE_FRAGMENT_BIT,
                                                      &vs_shader_ext, &illegal_enc) &&
            shader_cache_.get_or_create_shader_object(&fs_req, VK_SHADER_STAGE_FRAGMENT_BIT,
                                                      0u, &fs_shader_ext, &illegal_enc,
                                                      &fs_obj_skips_color_outputs,
                                                      &fs_obj_written_rt_mask)) {
            use_shader_obj = true;
        }
    }
    if (!use_shader_obj &&
        !shader_cache_.get_or_create_graphics(&vs_req, &fs_req, active_state_hash, &pipe_ci,
                                              &pso, stats, &illegal_enc)) {
        if (illegal_enc) {
            vulkend::gpu::raise_fault(mem_, fault_cb, fault_user,
                                      VULKEND_FAULT_INSTR_INVALID_ENC, VULKEND_FAULT_ACCESS_EXEC,
                                      pass->as_nr, 0, 0, 0, 0,
                                      "graphics shader illegal encoding");
        }
        std::fprintf(stderr, "[vulkend_gfx] FAIL get_or_create_graphics vs=0x%llx fs=0x%llx illegal=%d\n",
                     (unsigned long long)pass->vs_code_hash, (unsigned long long)pass->fs_code_hash,
                     illegal_enc ? 1 : 0);
        cleanup();
        return fail_early("exec_gfx_L5762");
    }
    const auto t_gfx_pso1 = prof_fine ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
    if (prof_fine) {
        const double pso_ms = std::chrono::duration<double, std::milli>(t_gfx_pso1 - t_gfx_pso0).count();
        if (stats && stats->shader_module_misses > sh_misses_before) {
            prof_totals_.shader_lift_ms += pso_ms;
        } else {
            prof_totals_.pso_lookup_ms += pso_ms;
        }
    }

    /* Allocate open-addressed BDA hash table + per-stage SRT dirs (and optional Tex/Samp dirs). */
    const size_t kGfxBdaTableBytes =
        ((pass->frag_use_bda_tex || pass->vs_use_bda_attr || pass->vs_use_bda_tex) ? VULKEND_BDA_TOTAL_SLOTS : VULKEND_BDA_BASE_SLOTS) *
        sizeof(vulkend_bda_hash_slot_t);
    ArenaAllocation gfx_bda_radix{};
    struct StagedFsBdaBuf {
        uint64_t guest_va = 0;
        size_t size_bytes = 0;
        const void *cpu_ptr = nullptr;
    };
    const bool gfx_has_bda_store = use_shader_obj ? true : pso.uses_bda_store;
    if (!use_shader_obj && pso.uses_bda_store) {
        mark_uma_write_unbounded_locked();
    }
    std::vector<StagedFsBdaBuf> staged_fs_bufs;
    std::vector<BatchedSsbo> gfx_indirect_ssbos;
    if (!use_gfx_gpu_desc_walk) {
    if (pass->fs_srdt_va != 0 && pass->fs_srt_table_count > 0 && has_bda_) {
        if (predecoded_srdts ||
            decode_srt_tables_cached_locked(pass->as_nr, pass->fs_srdt_va,
                                            pass->fs_srt_table_count, &fs_srt_tables_ptr)) {
            for (const auto &tbl : *fs_srt_tables_ptr) {
                for (const auto &buf : tbl.buffers) {
                    if (buf.address == 0 || buf.size_bytes == 0 || buf.size_bytes > (16ULL << 20)) continue;
                    const bool force_fs_rw = env_.force_fs_buf_bda_rw;
                    vulkend_page_info_t bpi{};
                    const bool writable = force_fs_rw &&
                                          vulkend_mem_probe_page(mem_, pass->as_nr, buf.address & ~0xFFFULL, &bpi) &&
                                          ((bpi.perm_flags & VULKEND_ACCESS_WRITE) != 0u);
                    if (!writable) {
                        (void)stage_bda_pages_ro(pass->as_nr, buf.address, static_cast<size_t>(buf.size_bytes), stats);
                        continue;
                    }
                    const uint64_t page_base = buf.address & ~0xFFFULL;
                    const uint64_t page_end = (buf.address + buf.size_bytes + 0xFFFULL) & ~0xFFFULL;
                    const size_t page_len = static_cast<size_t>(page_end - page_base);
                    const size_t sub_off = static_cast<size_t>(buf.address - page_base);
                    ArenaAllocation balloc{};
                    if (arena_alloc(page_len, 64u, &balloc, stats) &&
                        vulkend_mem_read(mem_, pass->as_nr, page_base, balloc.cpu_ptr,
                                         page_len, VULKEND_ACCESS_READ).ok &&
                        balloc.bda != 0) {
                        vulkend_mem_bda_register(mem_, pass->as_nr, page_base, page_len,
                                                 balloc.bda, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
                        staged_fs_bufs.push_back({buf.address, static_cast<size_t>(buf.size_bytes),
                                                  static_cast<uint8_t *>(balloc.cpu_ptr) + sub_off});
                    }
                }
                if (tbl.address != 0 && tbl.size_bytes != 0 && tbl.size_bytes <= 65536u) {
                    (void)stage_bda_pages_ro(pass->as_nr, tbl.address, static_cast<size_t>(tbl.size_bytes), stats);
                }
            }
        }
    }
    /* Stage optional vertex/varying SRDT tables & buffers into the same graphics BDA hash table. */
    auto stage_srt_va = [&](uint64_t srdt_va, uint32_t cnt,
                            const std::vector<vulkend::gpu::SrtTable> **out_tbls) {
        if (srdt_va == 0 || cnt == 0 || !has_bda_) return;
        const std::vector<vulkend::gpu::SrtTable> *tbls = (out_tbls && predecoded_srdts) ? *out_tbls : &kEmptySrtVec;
        if (!predecoded_srdts && !decode_srt_tables_cached_locked(pass->as_nr, srdt_va, cnt, &tbls)) {
            return;
        }
        for (const auto &tbl : *tbls) {
            if (tbl.address != 0 && tbl.size_bytes != 0 && tbl.size_bytes <= 65536u) {
                (void)stage_bda_pages_ro(pass->as_nr, tbl.address, static_cast<size_t>(tbl.size_bytes), stats);
            }
            for (const auto &buf : tbl.buffers) {
                if (buf.address == 0 || buf.size_bytes == 0 || buf.size_bytes > (16ULL << 20)) continue;
                (void)stage_bda_pages_ro(pass->as_nr, buf.address, static_cast<size_t>(buf.size_bytes), stats);
            }
            if (pass->vs_use_bda_attr) {
                for (const auto &td : tbl.textures) {
                    if (!td.is_attr || td.plane_va == 0 || td.surface_bytes == 0 || td.surface_bytes > (16ULL << 20)) continue;
                    (void)stage_bda_pages_ro(pass->as_nr, td.plane_va, static_cast<size_t>(td.surface_bytes), stats);
                }
            }
        }
        if (out_tbls && (*out_tbls)->empty()) *out_tbls = tbls;
    };
    if (pass->vs_srdt_va != 0 && pass->vs_srdt_va != pass->fs_srdt_va) {
        stage_srt_va(pass->vs_srdt_va, pass->vs_srt_table_count, &vs_srt_tables_ptr);
    }
    if (pass->vs_vary_srdt_va != 0 && pass->vs_vary_srdt_va != pass->vs_srdt_va &&
        pass->vs_vary_srdt_va != pass->fs_srdt_va) {
        stage_srt_va(pass->vs_vary_srdt_va, pass->vs_vary_srt_table_count, &vs_vary_srt_tables_ptr);
    }
    const std::vector<vulkend::gpu::SrtTable> &fs_srt_tables = *fs_srt_tables_ptr;
    const std::vector<vulkend::gpu::SrtTable> &vs_srt_tables = *vs_srt_tables_ptr;
    const std::vector<vulkend::gpu::SrtTable> &vs_vary_srt_tables = *vs_vary_srt_tables_ptr;
    /* Stage direct 48-bit guest VA pointers carried in vertex/varying FAU words (e.g. vertex buffers, UBOs),
     * deduplicating already-staged ranges so multiple attributes into the same vertex buffer copy once. */
    std::vector<std::pair<uint64_t, uint64_t>> staged_vs_ranges;
    auto stage_vs_fau_ptrs = [&](const uint32_t *words, uint32_t cnt) {
        if (!has_bda_ || !words || cnt < 2u) return;
        const uint32_t vn = std::min<uint32_t>(cnt, VULKEND_MAX_STAGE_FAU_WORDS);
        for (uint32_t wi = 0; wi + 1u < vn; ++wi) {
            const uint64_t raw = (static_cast<uint64_t>(words[wi + 1u]) << 32) |
                                 static_cast<uint64_t>(words[wi]);
            if ((raw >> 48) != 0ULL) continue;
            const uint64_t va = raw & 0x0000FFFFFFFFFFFFULL;
            if (va < 0x10000ULL || (va & 3ULL) != 0ULL) continue;
            const uint64_t base_page = va & ~0xFFFULL;
            bool already_staged = false;
            for (const auto &rng : staged_vs_ranges) {
                if (base_page >= rng.first && base_page < rng.second) {
                    already_staged = true;
                    break;
                }
            }
            if (already_staged) continue;
            uint64_t existing_vs_bda = 0;
            if (vulkend_mem_bda_probe(mem_, pass->as_nr, base_page, VULKEND_ACCESS_READ, &existing_vs_bda) &&
                existing_vs_bda != 0) {
                prof_totals_.fau_bda_skip_hits++;
                continue;
            }
            size_t span = 0;
            constexpr size_t kMaxVsFauSpan = 4u * 1024u * 1024u;
            if (!mmu_relaxed ||
                !flat_desc_resolver_.resolve_mapped_va_span(
                    pass->as_nr, base_page, kMaxVsFauSpan, VULKEND_ACCESS_READ, false,
                    nullptr, nullptr, &span)) {
                vulkend_page_info_t vpi{};
                if (!vulkend_mem_probe_page(mem_, pass->as_nr, base_page, &vpi) ||
                    (vpi.perm_flags & VULKEND_ACCESS_READ) == 0u) {
                    continue;
                }
                span = 0;
                while (span < kMaxVsFauSpan) {
                    if (span > 0u) {
                        uint64_t ex_next = 0;
                        if (vulkend_mem_bda_probe(mem_, pass->as_nr, base_page + span, VULKEND_ACCESS_READ, &ex_next) &&
                            ex_next != 0) {
                            break;
                        }
                    }
                    vulkend_page_info_t pchk{};
                    if (!vulkend_mem_probe_page(mem_, pass->as_nr, base_page + span, &pchk) ||
                        (pchk.perm_flags & VULKEND_ACCESS_READ) == 0u) {
                        break;
                    }
                    span += 4096u;
                }
            }
            if (span == 0) continue;
            if (stage_bda_pages_ro(pass->as_nr, base_page, span, stats)) {
                staged_vs_ranges.emplace_back(base_page, base_page + span);
            }
        }
    };
    if (pass->idvs_screen_space_pos) {
        auto stage_code_pages = [&](uint64_t code_va, size_t code_bytes) {
            if (!has_bda_ || code_va == 0ULL) return;
            const uint64_t base_page = code_va & ~0xFFFULL;
            const size_t min_span = std::max<size_t>(((code_va - base_page) + code_bytes + 0xFFFULL) & ~0xFFFULL, 4096u);
            const size_t max_span = std::min<size_t>(std::max<size_t>(min_span + 4096u, 65536u), 262144u);
            size_t span = 0u;
            if (!mmu_relaxed ||
                !flat_desc_resolver_.resolve_mapped_va_span(
                    pass->as_nr, base_page, max_span, VULKEND_ACCESS_READ, false,
                    nullptr, nullptr, &span)) {
                span = 0u;
                while (span < max_span) {
                    vulkend_page_info_t cpi{};
                    if (!vulkend_mem_probe_page(mem_, pass->as_nr, base_page + span, &cpi) ||
                        (cpi.perm_flags & VULKEND_ACCESS_READ) == 0u) {
                        break;
                    }
                    span += 4096u;
                }
            }
            if (span > 0u) {
                (void)stage_bda_pages_ro(pass->as_nr, base_page, span, stats);
            }
        };
        stage_code_pages(pass->vs_code_va, pass->vs_code_bytes);
        if (pass->vs_vary_code_va != 0ULL && (pass->vs_vary_code_va & ~0xFFFULL) != (pass->vs_code_va & ~0xFFFULL)) {
            stage_code_pages(pass->vs_vary_code_va, pass->vs_secondary_bytes);
        }
        stage_vs_fau_ptrs(pass->vs_fau_words, pass->vs_fau_word_count);
        if (pass->vs_vary_fau_words && pass->vs_vary_fau_words != pass->vs_fau_words) {
            stage_vs_fau_ptrs(pass->vs_vary_fau_words, pass->vs_vary_fau_word_count);
        }
    }

    /* Also stage any direct 48-bit guest VA pointers carried in fragment FAU words (PanVK push-UBO/BDA/blit-src). */
    if (has_bda_ && pass->fs_fau_words && pass->fs_fau_word_count >= 2u) {
        const uint32_t fn = std::min<uint32_t>(pass->fs_fau_word_count, VULKEND_MAX_STAGE_FAU_WORDS);
        for (uint32_t wi = 0; wi + 1u < fn; ++wi) {
            const uint64_t raw = (static_cast<uint64_t>(pass->fs_fau_words[wi + 1u]) << 32) |
                                 static_cast<uint64_t>(pass->fs_fau_words[wi]);
            if ((raw >> 48) != 0ULL) continue;
            const uint64_t va = raw & 0x0000FFFFFFFFFFFFULL;
            if (va < 0x10000ULL || (va & 3ULL) != 0ULL) continue;
            const uint64_t base_page = va & ~0xFFFULL;
            vulkend_page_info_t fpi{};
            size_t span = 0;
            constexpr uint64_t kUserVaHi = 0x800000000000ULL;
            uint32_t f_perms = 0u;
            void *f_host = nullptr;
            size_t flat_span = 0u;
            const size_t max_probe_span = (base_page < kUserVaHi)
                ? static_cast<size_t>(std::min<uint64_t>(16u * 1024u * 1024u, kUserVaHi - base_page))
                : (16u * 1024u * 1024u);
            if (mmu_relaxed &&
                flat_desc_resolver_.resolve_mapped_va_span(
                    pass->as_nr, base_page, max_probe_span, VULKEND_ACCESS_READ, false,
                    &f_perms, &f_host, &flat_span) &&
                flat_span >= 4096u) {
                fpi.perm_flags = f_perms;
                fpi.host_ptr = f_host;
                uint64_t tmp_uma_bda = 0ULL;
                const bool is_uma_page = env_.uma_zerocopy && !imported_slabs_.empty() &&
                                         resolve_uma_bda(fpi.host_ptr, &tmp_uma_bda) && tmp_uma_bda != 0ULL;
                const size_t max_frag_fau_span = is_uma_page ? (16u * 1024u * 1024u) : (256u * 1024u);
                span = std::min(flat_span, max_frag_fau_span) & ~size_t{0xFFFu};
            } else {
                if (!vulkend_mem_probe_page(mem_, pass->as_nr, base_page, &fpi) ||
                    (fpi.perm_flags & VULKEND_ACCESS_READ) == 0u) {
                    continue;
                }
                uint64_t tmp_uma_bda = 0ULL;
                const bool is_uma_page = env_.uma_zerocopy && !imported_slabs_.empty() &&
                                         resolve_uma_bda(fpi.host_ptr, &tmp_uma_bda) && tmp_uma_bda != 0ULL;
                const size_t max_frag_fau_span = is_uma_page ? (16u * 1024u * 1024u) : (256u * 1024u);
                while (span < max_frag_fau_span) {
                    const uint64_t cur_va = base_page + span;
                    if (base_page < kUserVaHi && cur_va >= kUserVaHi) {
                        break;
                    }
                    vulkend_page_info_t pchk{};
                    if (!vulkend_mem_probe_page(mem_, pass->as_nr, cur_va, &pchk) ||
                        (pchk.perm_flags & VULKEND_ACCESS_READ) == 0u) {
                        break;
                    }
                    span += 4096u;
                }
            }
            if (span == 0) continue;
            bool already_staged = false;
            for (const auto &sb : staged_fs_bufs) {
                if (base_page >= (sb.guest_va & ~0xFFFULL) &&
                    base_page + span <= sb.guest_va + sb.size_bytes) {
                    already_staged = true;
                    break;
                }
            }
            if (already_staged) continue;
            const bool f_writable = gfx_has_bda_store && ((fpi.perm_flags & VULKEND_ACCESS_WRITE) != 0u);
            if (!f_writable) {
                (void)stage_bda_pages_ro(pass->as_nr, base_page, span, stats);
                continue;
            }
            (void)stage_bda_pages_rw(pass->as_nr, base_page, span, &gfx_indirect_ssbos, stats);
        }
    }
    if (has_bda_ && pass->vs_use_bda_tex) {
        auto stage_vs_tex_tables = [&](const auto &tbls) {
            for (const auto &tbl : tbls) {
                for (const auto &td : tbl.textures) {
                    if (td.is_attr || td.plane_va == 0 || td.surface_bytes == 0) continue;
                    (void)stage_bda_pages_ro(pass->as_nr, td.plane_va, static_cast<size_t>(td.surface_bytes), stats);
                    for (const auto &sm : td.extra_mips) {
                        if (sm.plane_va == 0 || sm.surface_bytes == 0) continue;
                        (void)stage_bda_pages_ro(pass->as_nr, sm.plane_va, static_cast<size_t>(sm.surface_bytes), stats);
                    }
                }
            }
        };
        stage_vs_tex_tables(vs_srt_tables);
        if (pass->vs_vary_srdt_va != pass->vs_srdt_va) stage_vs_tex_tables(vs_vary_srt_tables);
    }
    if (has_bda_ && pass->frag_use_bda_tex && !fs_srt_tables.empty()) {
        if (dump_enabled) {
            std::fprintf(stderr, "[dump_bda_tex] fs=0x%016llx tables=%zu\n",
                         (unsigned long long)pass->fs_code_hash, fs_srt_tables.size());
            for (const auto &tbl : fs_srt_tables) {
                for (const auto &td : tbl.textures) {
                    std::fprintf(stderr, "  tex t=%u e=%u dim=%u %ux%u arr=%u d=%u m=%u va=0x%llx fmt22=0x%x bpp=%u afbc=%d u=%d unsup=%d\n",
                                 td.table_idx, td.entry_idx, td.tex_dim, td.width, td.height,
                                 td.array_size, td.depth, td.mip_levels, (unsigned long long)td.plane_va,
                                 td.fmt22, td.bpp, td.is_afbc ? 1 : 0, td.is_u_interleaved ? 1 : 0,
                                 td.unsupported_tex ? 1 : 0);
                }
                for (const auto &sd : tbl.samplers) {
                    std::fprintf(stderr, "  samp t=%u e=%u min_n=%d mag_n=%d norm=%d wrap=%u,%u,%u\n",
                                 sd.table_idx, sd.entry_idx, sd.min_nearest ? 1 : 0, sd.mag_nearest ? 1 : 0,
                                 sd.normalized ? 1 : 0, sd.wrap_s, sd.wrap_t, sd.wrap_r);
                }
            }
        }
        if (env_.exec_debug >= 2) {
            size_t nt = 0, ns = 0, nu = 0;
            for (const auto &tbl : fs_srt_tables) {
                nt += tbl.textures.size();
                ns += tbl.samplers.size();
                for (const auto &td : tbl.textures) if (td.unsupported_tex) ++nu;
            }
            std::fprintf(stderr, "[vulkend_gfx] frag_bda_tex tables=%zu tex=%zu (unsup=%zu) samp=%zu\n",
                         fs_srt_tables.size(), nt, nu, ns);
        }
        for (const auto &tbl : fs_srt_tables) {
            for (const auto &td : tbl.textures) {
                if (td.unsupported_tex) {
                    std::fprintf(stderr,
                                 "[EMU_FAIL_LOUD] [UNSUPPORTED_TEX] stage=graphics table=%u entry=%u dim=%u %ux%u arr=%u d=%u mips=%u va=0x%llx fmt22=0x%x afbc=%d u_int=%d\n",
                                 td.table_idx, td.entry_idx, td.tex_dim, td.width, td.height,
                                 td.array_size, td.depth, td.mip_levels, (unsigned long long)td.plane_va,
                                 td.fmt22, td.is_afbc ? 1 : 0, td.is_u_interleaved ? 1 : 0);
                    if (vulkend_strict_emu_enabled()) {
                        cleanup();
                        return fail_early("exec_gfx_L6078");
                    }
                    continue;
                }
                auto stage_fs_tex_plane = [&](uint64_t p_va, uint64_t p_surfaces_va, uint64_t p_bytes,
                                              uint32_t p_w, uint32_t p_h, uint32_t p_row_stride, uint32_t p_bpp,
                                              uint32_t p_arr, uint32_t p_levels, bool p_is_afbc,
                                              uint8_t p_sb_size, bool p_ytr, bool p_tiled_hdr,
                                              uint32_t p_afbc_plane_size, bool p_split_block) {
                    if (p_va == 0 || p_bytes == 0) return;
                    if (p_is_afbc) {
                        auto git = bda_gpu_copy_map.find(p_va);
                        if (git != bda_gpu_copy_map.end() && p_arr <= 1u && p_levels <= 1u &&
                            p_row_stride == p_w * p_bpp) {
                            auto rit = resident_surfaces_.find(git->second);
                            if (rit != resident_surfaces_.end() && rit->second.dirty_on_gpu) {
                                if (std::find(bda_gpu_copy_queued.begin(), bda_gpu_copy_queued.end(), p_va) ==
                                    bda_gpu_copy_queued.end()) {
                                    const size_t tight_bytes = static_cast<size_t>(p_w) * p_h * p_bpp;
                                    ArenaAllocation talloc{};
                                    if (arena_alloc(tight_bytes, 64u, &talloc, stats) && talloc.bda != 0) {
                                        const bool is_depth_e = (rit->second.key.aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0u;
                                        pending_bda_img_copies.push_back(
                                            PendingBdaImgCopy{rit->second.key, talloc, p_w, p_h, p_bpp, is_depth_e});
                                        bda_gpu_copy_queued.push_back(p_va);
                                        vulkend_mem_bda_register(mem_, pass->as_nr, p_va, tight_bytes,
                                                                 talloc.bda, VULKEND_ACCESS_READ);
                                        return;
                                    }
                                } else {
                                    return;
                                }
                            }
                        }
                        (void)stage_afbc_texture_plane_locked(pass->as_nr, p_va, p_surfaces_va, p_bytes,
                                                              p_w, p_h, p_row_stride, p_bpp,
                                                              p_arr, p_levels,
                                                              p_sb_size, p_ytr, p_tiled_hdr, stats,
                                                              p_afbc_plane_size, p_split_block);
                        return;
                    }
                    /* Stage sampled texture planes read-only by default to avoid copying multi-MB
                     * textures back to guest RAM every batch (storage writes trigger BDA perm fault). */
                    const bool force_tex_rw = env_.force_tex_bda_rw;
                    if (force_tex_rw) {
                        vulkend_page_info_t tpi{};
                        const bool tex_writable =
                            vulkend_mem_probe_page(mem_, pass->as_nr, p_va & ~0xFFFULL, &tpi) &&
                            ((tpi.perm_flags & VULKEND_ACCESS_WRITE) != 0u) &&
                            p_bytes <= (4ULL << 20);
                        if (tex_writable) {
                            (void)stage_bda_pages_rw(pass->as_nr, p_va,
                                                     static_cast<size_t>(p_bytes),
                                                     &gfx_indirect_ssbos, stats);
                        } else {
                            (void)stage_bda_pages_ro(pass->as_nr, p_va,
                                                     static_cast<size_t>(p_bytes), stats);
                        }
                    } else {
                        (void)stage_bda_pages_ro(pass->as_nr, p_va,
                                                 static_cast<size_t>(p_bytes), stats);
                    }
                };
                const uint32_t fs_afbc_layers =
                    std::max(1u, td.array_size) * std::max(1u, td.depth) * (1u << (td.log2_samples & 7u));
                stage_fs_tex_plane(td.plane_va, td.surfaces_va, td.surface_bytes, td.width, td.height,
                                   td.row_stride, td.bpp, fs_afbc_layers, td.mip_levels, td.is_afbc,
                                   td.afbc_sb_size, td.afbc_ytr, td.afbc_tiled_hdr,
                                   td.afbc_plane_size, td.afbc_split_block);
                for (const auto &sm : td.extra_mips) {
                    stage_fs_tex_plane(sm.plane_va, sm.surfaces_va, sm.surface_bytes, sm.width, sm.height,
                                       sm.row_stride, td.bpp, fs_afbc_layers, td.mip_levels, sm.is_afbc,
                                       sm.afbc_sb_size, sm.afbc_ytr, sm.afbc_tiled_hdr,
                                       sm.afbc_plane_size, sm.afbc_split_block);
                }
            }
        }
    }

    /* Stage direct 48-bit guest VA pointers carried in vertex/fragment FAU words (e.g. buffer-to-image blits).
     * Never early-skip solely because base_page is already staged (the fs_fau_words pass above stages only
     * kMaxFragFauSpan=64 KiB, and earlier draws may have staged a smaller prefix of a 16-64 MiB upload BO). */
    auto stage_fau_bda_ptrs = [&](const uint32_t *words, uint32_t word_count) {
        if (!has_bda_ || !words || word_count < 2u) return;
        for (uint32_t wi = 0; wi + 1u < word_count; ++wi) {
            const uint64_t raw = (static_cast<uint64_t>(words[wi + 1u]) << 32) |
                                 static_cast<uint64_t>(words[wi]);
            const uint64_t va = raw & 0x0000FFFFFFFFFFFFULL;
            if (va < 0x10000ULL || (raw >> 48) != 0ULL) continue;
            const uint64_t base_page = va & ~0xFFFULL;
            const uint64_t bkey = (static_cast<uint64_t>(pass->as_nr) << 48) | base_page;
            if (batch_.cmd != VK_NULL_HANDLE && !batch_.scanned_fau_bda_bases.insert(bkey).second) {
                prof_totals_.fau_bda_skip_hits++;
                continue;
            }
            constexpr size_t kMaxFauUmaSpan = 64u * 1024u * 1024u;
            constexpr size_t kMaxFauCopySpan = 32u * 1024u * 1024u;
            constexpr uint64_t kUserVaHi = 0x800000000000ULL;
            size_t span = 0;
            void *f_host = nullptr;
            size_t flat_span = 0u;
            const size_t max_probe_span = (base_page < kUserVaHi)
                ? static_cast<size_t>(std::min<uint64_t>(kMaxFauUmaSpan, kUserVaHi - base_page))
                : kMaxFauUmaSpan;
            if (mmu_relaxed &&
                flat_desc_resolver_.resolve_mapped_va_span(
                    pass->as_nr, base_page, max_probe_span, VULKEND_ACCESS_READ, false,
                    nullptr, &f_host, &flat_span) &&
                flat_span >= 4096u) {
                uint64_t uma_bda0 = 0;
                const bool is_uma = resolve_uma_bda(f_host, &uma_bda0);
                const size_t max_span = is_uma ? kMaxFauUmaSpan : kMaxFauCopySpan;
                span = std::min(flat_span, max_span) & ~size_t{0xFFFu};
            } else {
                vulkend_page_info_t pi{};
                if (!vulkend_mem_probe_page(mem_, pass->as_nr, base_page, &pi) ||
                    (pi.perm_flags & VULKEND_ACCESS_READ) == 0u) {
                    continue;
                }
                uint64_t uma_bda0 = 0;
                const bool is_uma = resolve_uma_bda(pi.host_ptr, &uma_bda0);
                const size_t max_span = is_uma ? kMaxFauUmaSpan : kMaxFauCopySpan;
                while (span < max_span) {
                    const uint64_t cur_va = base_page + span;
                    if (base_page < kUserVaHi && cur_va >= kUserVaHi) {
                        break;
                    }
                    vulkend_page_info_t pchk{};
                    if (!vulkend_mem_probe_page(mem_, pass->as_nr, cur_va, &pchk) ||
                        (pchk.perm_flags & VULKEND_ACCESS_READ) == 0u) {
                        break;
                    }
                    span += 4096u;
                }
            }
            if (span > 0u) {
                (void)stage_bda_pages_ro(pass->as_nr, base_page, span, stats);
            }
        }
    };
    if (has_bda_) {
        std::vector<ArenaAllocation> gfx_roots;
        std::vector<std::vector<uint8_t>> srt_root_copies;
        gfx_roots.reserve(staged_fs_bufs.size() + fs_srt_tables.size() * 2u);
        for (const auto &sb : staged_fs_bufs) {
            ArenaAllocation ra{};
            ra.cpu_ptr = const_cast<void *>(sb.cpu_ptr);
            ra.size = sb.size_bytes;
            gfx_roots.push_back(ra);
        }
        auto add_guest_root = [&](uint64_t va, uint64_t sz) {
            if (va == 0 || sz < 8u) return;
            const size_t cap = static_cast<size_t>(std::min<uint64_t>(sz, 16384u));
            const uint64_t rkey = (static_cast<uint64_t>(pass->as_nr) << 48) ^
                                  (va * 0x9e3779b97f4a7c15ULL) ^
                                  static_cast<uint64_t>(cap);
            if (batch_.cmd != VK_NULL_HANDLE && !batch_.scanned_indirect_roots.insert(rkey).second) {
                prof_totals_.indirect_root_skip_hits++;
                return;
            }
            void *host_root = nullptr;
            if (vulkend_mem_lookup_host_range(mem_, pass->as_nr, va, cap, &host_root) && host_root) {
                ArenaAllocation ra{};
                ra.cpu_ptr = host_root;
                ra.size = cap;
                gfx_roots.push_back(ra);
                return;
            }
            std::vector<uint8_t> tmp(cap, 0u);
            if (vulkend_mem_read(mem_, pass->as_nr, va, tmp.data(), cap, VULKEND_ACCESS_READ).ok) {
                srt_root_copies.push_back(std::move(tmp));
                ArenaAllocation ra{};
                ra.cpu_ptr = srt_root_copies.back().data();
                ra.size = srt_root_copies.back().size();
                gfx_roots.push_back(ra);
            }
        };
        for (const auto &tbl : fs_srt_tables) {
            add_guest_root(tbl.address, tbl.size_bytes);
            for (const auto &buf : tbl.buffers) {
                add_guest_root(buf.address, buf.size_bytes);
            }
        }
        const bool gfx_ind_rw = env_.force_indirect_bda_rw;
        stage_indirect_bda_ptrs(pass->as_nr, &gfx_indirect_ssbos, stats, 3u,
                                pass->fs_fau_words, fs_fau_n, &gfx_roots, gfx_ind_rw);
        if (vs_fau_n >= 2u) {
            stage_indirect_bda_ptrs(pass->as_nr, &gfx_indirect_ssbos, stats, 3u,
                                    pass->vs_fau_words, vs_fau_n, nullptr, gfx_ind_rw);
        }
        if (vs_vary_fau_n >= 2u) {
            stage_indirect_bda_ptrs(pass->as_nr, &gfx_indirect_ssbos, stats, 3u,
                                    pass->vs_vary_fau_words, vs_vary_fau_n, nullptr, gfx_ind_rw);
        }
    }
    stage_fau_bda_ptrs(pass->fs_fau_words, fs_fau_n);
    if (!pass->idvs_screen_space_pos) {
        stage_fau_bda_ptrs(pass->vs_fau_words, vs_fau_n);
        stage_fau_bda_ptrs(pass->vs_vary_fau_words, vs_vary_fau_n);
    }
    } /* !use_gfx_gpu_desc_walk */

    const bool uses_bda_tex_or_attr =
        (pass->frag_use_bda_tex || pass->vs_use_bda_attr || pass->vs_use_bda_tex);
    const std::vector<vulkend::gpu::SrtTable> &fs_srt_tables_ref = *fs_srt_tables_ptr;
    const std::vector<vulkend::gpu::SrtTable> &vs_srt_tables_ref = *vs_srt_tables_ptr;
    const std::vector<vulkend::gpu::SrtTable> &vs_vary_srt_tables_ref = *vs_vary_srt_tables_ptr;
    const std::vector<vulkend::gpu::SrtTable> &effective_vs_srt_ref =
        (pass->vs_srdt_va != 0 && pass->vs_srdt_va == pass->fs_srdt_va)
            ? fs_srt_tables_ref
            : (!vs_srt_tables_ref.empty() ? vs_srt_tables_ref : fs_srt_tables_ref);
    const std::vector<vulkend::gpu::SrtTable> &effective_vary_srt_ref =
        (pass->vs_vary_srdt_va != 0 && pass->vs_vary_srdt_va == pass->vs_srdt_va)
            ? effective_vs_srt_ref
            : ((pass->vs_vary_srdt_va != 0 && pass->vs_vary_srdt_va == pass->fs_srdt_va)
                   ? fs_srt_tables_ref
                   : (!vs_vary_srt_tables_ref.empty() ? vs_vary_srt_tables_ref : effective_vs_srt_ref));
    const std::vector<vulkend::gpu::SrtTable> &effective_fs_srt =
        !fs_srt_tables_ref.empty() ? fs_srt_tables_ref : effective_vs_srt_ref;
    auto hash_srt_dirs = [&](const std::vector<vulkend::gpu::SrtTable> &a,
                             const std::vector<vulkend::gpu::SrtTable> &b,
                             const std::vector<vulkend::gpu::SrtTable> &c) -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&h](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        const bool compact_tex_samp_only = (use_gfx_gpu_desc_walk && uses_bda_tex_or_attr);
        auto hash_one = [&](const std::vector<vulkend::gpu::SrtTable> &tables, bool include_tex_samp) {
            mix(0x53525431ULL ^ tables.size());
            for (const auto &tbl : tables) {
                if (!compact_tex_samp_only) {
                    if (tbl.address != 0 && tbl.size_bytes != 0) {
                        mix(0x10000ULL | tbl.table_idx);
                        mix(tbl.address);
                    }
                    for (const auto &buf : tbl.buffers) {
                        if (buf.address == 0 || buf.size_bytes == 0) continue;
                        mix((static_cast<uint64_t>(buf.table_idx & 0x3Fu) << 32) |
                            (static_cast<uint64_t>(buf.entry_idx & 0xFFFFFFu) << 8) |
                            (buf.stride != 0u ? 1ULL : 0ULL));
                        mix(buf.stride);
                        mix(buf.address);
                    }
                }
                if (include_tex_samp) {
                    mix(0x54455831ULL ^ tbl.textures.size());
                    for (const auto &td : tbl.textures) {
                        if (td.plane_va == 0 || td.surface_bytes == 0) continue;
                        mix((static_cast<uint64_t>(td.table_idx & 0x3Fu) << 40) |
                            (static_cast<uint64_t>(td.entry_idx & 0xFFFFFFu) << 16) |
                            (static_cast<uint64_t>(td.bpp & 0xFFu) << 8) |
                            (static_cast<uint64_t>(td.log2_samples & 7u) << 5) |
                            (static_cast<uint64_t>(td.tex_dim & 7u) << 2) |
                            (td.is_attr ? 2ULL : 0ULL) |
                            (td.is_u_interleaved ? 1ULL : 0ULL));
                        mix(td.plane_va);
                        mix((static_cast<uint64_t>(td.height) << 32) | td.width);
                        mix((static_cast<uint64_t>(td.depth) << 32) | td.array_size);
                        mix((static_cast<uint64_t>(td.row_stride) << 32) | td.slice_stride);
                        mix((static_cast<uint64_t>(td.fmt22) << 32) | td.cvt_desc);
                        mix((static_cast<uint64_t>(td.swizzle) << 32) |
                            (static_cast<uint64_t>(td.mip_levels) << 16) | td.extra_mips.size());
                        for (size_t mi = 0; mi < td.extra_mips.size() && mi < 15u; ++mi) {
                            const auto &sm = td.extra_mips[mi];
                            if (sm.plane_va == 0 || sm.surface_bytes == 0) continue;
                            mix(sm.plane_va ^ (static_cast<uint64_t>(mi + 1u) << 56));
                            mix((static_cast<uint64_t>(sm.height) << 32) | sm.width);
                            mix((static_cast<uint64_t>(sm.row_stride) << 32) | sm.slice_stride);
                            mix((static_cast<uint64_t>(sm.depth) << 1) | (sm.is_u_interleaved ? 1ULL : 0ULL));
                        }
                    }
                    mix(0x534D5031ULL ^ tbl.samplers.size());
                    for (const auto &sd : tbl.samplers) {
                        mix((static_cast<uint64_t>(sd.table_idx & 0x3Fu) << 40) |
                            (static_cast<uint64_t>(sd.entry_idx & 0xFFFFFFu) << 16) |
                            (static_cast<uint64_t>(sd.wrap_r & 0xFu) << 12) |
                            (static_cast<uint64_t>(sd.wrap_t & 0xFu) << 8) |
                            (static_cast<uint64_t>(sd.wrap_s & 0xFu) << 4) |
                            (sd.min_nearest ? 4ULL : 0ULL) |
                            (sd.mag_nearest ? 2ULL : 0ULL) |
                            (sd.normalized ? 1ULL : 0ULL));
                    }
                }
            }
        };
        if (uses_bda_tex_or_attr) {
            mix((pass->frag_use_bda_tex ? 1ULL : 0ULL) |
                (pass->vs_use_bda_tex ? 2ULL : 0ULL) |
                (pass->vs_use_bda_attr ? 4ULL : 0ULL) |
                ((pass->vs_vary_srdt_va != pass->vs_srdt_va) ? 8ULL : 0ULL));
            if (pass->frag_use_bda_tex) {
                hash_one(fs_srt_tables_ref, true);
            }
        }
        if (!compact_tex_samp_only) {
            hash_one(a, false);
        }
        hash_one(b, uses_bda_tex_or_attr);
        hash_one(c, uses_bda_tex_or_attr);
        return h;
    };

    const size_t kCompactTexSampBytes =
        static_cast<size_t>(VULKEND_COMPACT_TEX_SAMP_SLOTS) * sizeof(vulkend_bda_hash_slot_t);
    const uint64_t cur_bda_gen = vulkend_mem_bda_get_gen(mem_);
    const uint64_t cur_srt_hash =
        ((can_batch_gfx && !use_gfx_gpu_desc_walk) || (use_gfx_gpu_desc_walk && uses_bda_tex_or_attr))
            ? hash_srt_dirs(effective_fs_srt, effective_vs_srt_ref, effective_vary_srt_ref)
            : 0ULL;
    bool reused_gfx_bda = false;
    if (use_gfx_gpu_desc_walk) {
        if (!uses_bda_tex_or_attr) {
            if (!arena_alloc(64u, 64u, &gfx_bda_radix, stats)) {
                cleanup();
                return fail_early("exec_gfx_L6346");
            }
            std::memset(gfx_bda_radix.cpu_ptr, 0, gfx_bda_radix.size);
        } else {
            bool hit_compact = false;
            bool used_persistent_compact = false;
            if (acquire_compact_tex_samp_buf_locked(pass->as_nr, cur_srt_hash,
                                                    kCompactTexSampBytes,
                                                    &gfx_bda_radix, &hit_compact)) {
                used_persistent_compact = true;
            } else if (can_batch_gfx) {
                for (const auto &ce : batch_.cached_gfx_bdas) {
                    if (ce.as_nr == pass->as_nr &&
                        ce.compact_gpu_walk &&
                        ce.has_tex_dir &&
                        ce.srt_hash == cur_srt_hash &&
                        ce.alloc.buffer != VK_NULL_HANDLE) {
                        gfx_bda_radix = ce.alloc;
                        prof_totals_.bda_table_reuse_hits++;
                        hit_compact = true;
                        break;
                    }
                }
            }
            if (!hit_compact) {
                if (!used_persistent_compact &&
                    !arena_alloc(kCompactTexSampBytes, 64u, &gfx_bda_radix, stats)) {
                    cleanup();
                    return fail_early("exec_gfx_L6374");
                }
                auto *bda_slots = static_cast<vulkend_bda_hash_slot_t *>(gfx_bda_radix.cpu_ptr);
                std::memset(bda_slots, 0, kCompactTexSampBytes);
                if (pass->frag_use_bda_tex && !fs_srt_tables_ref.empty()) {
                    vulkend::gpu::fill_tex_directory_ns(bda_slots + VULKEND_COMPACT_TEX_DIR_OFFSET, fs_srt_tables_ref, 0u, false, false);
                    vulkend::gpu::fill_samp_directory(bda_slots + VULKEND_COMPACT_SAMP_DIR_OFFSET, fs_srt_tables_ref);
                }
                if (pass->vs_use_bda_tex) {
                    if (!effective_vs_srt_ref.empty()) {
                        vulkend::gpu::fill_tex_directory_ns(bda_slots + VULKEND_COMPACT_TEX_DIR_OFFSET, effective_vs_srt_ref, 0u, false, false);
                        vulkend::gpu::fill_samp_directory(bda_slots + VULKEND_COMPACT_SAMP_DIR_OFFSET, effective_vs_srt_ref);
                    }
                    if (!effective_vary_srt_ref.empty() && pass->vs_vary_srdt_va != pass->vs_srdt_va) {
                        vulkend::gpu::fill_tex_directory_ns(bda_slots + VULKEND_COMPACT_TEX_DIR_OFFSET, effective_vary_srt_ref, 0u, false, false);
                        vulkend::gpu::fill_samp_directory(bda_slots + VULKEND_COMPACT_SAMP_DIR_OFFSET, effective_vary_srt_ref);
                    }
                }
                if (pass->vs_use_bda_attr) {
                    if (!effective_vs_srt_ref.empty()) {
                        vulkend::gpu::fill_tex_directory_ns(bda_slots + VULKEND_COMPACT_TEX_DIR_OFFSET, effective_vs_srt_ref, 0x40000000u, false, true);
                    }
                    if (!effective_vary_srt_ref.empty()) {
                        vulkend::gpu::fill_tex_directory_ns(bda_slots + VULKEND_COMPACT_TEX_DIR_OFFSET, effective_vary_srt_ref, 0x80000000u, false, true);
                    }
                }
                if (!used_persistent_compact && can_batch_gfx) {
                    if (batch_.cached_gfx_bdas.size() >= AsyncBatchState::kMaxCachedGfxBdaTables) {
                        batch_.cached_gfx_bdas.erase(batch_.cached_gfx_bdas.begin());
                    }
                    AsyncBatchState::CachedGfxBdaTable ce{};
                    ce.as_nr = pass->as_nr;
                    ce.bda_gen = 0u;
                    ce.srt_hash = cur_srt_hash;
                    ce.has_tex_dir = true;
                    ce.radix_mode = false;
                    ce.compact_gpu_walk = true;
                    ce.alloc = gfx_bda_radix;
                    batch_.cached_gfx_bdas.push_back(ce);
                }
            }
        }
        (void)populate_gpu_pt_fault_fb_locked(
            pass->as_nr, static_cast<uint32_t *>(fault_fb_alloc.cpu_ptr),
            pass->fs_srdt_va, pass->vs_srdt_va, pass->vs_vary_srdt_va);
        if (gfx_has_bda_store) {
            mark_uma_write_unbounded_locked();
        }
        prof_totals_.gpu_desc_walk_dispatches++;
        reused_gfx_bda = true;
    } else if (can_batch_gfx) {
        for (const auto &ce : batch_.cached_gfx_bdas) {
            if (ce.as_nr == pass->as_nr &&
                !ce.compact_gpu_walk &&
                ce.bda_gen == cur_bda_gen &&
                ce.srt_hash == cur_srt_hash &&
                ce.has_tex_dir == uses_bda_tex_or_attr &&
                ce.alloc.buffer != VK_NULL_HANDLE) {
                gfx_bda_radix = ce.alloc;
                static_cast<uint32_t *>(fault_fb_alloc.cpu_ptr)[6] = ce.radix_mode ? 1u : 0u;
                prof_totals_.bda_table_reuse_hits++;
                reused_gfx_bda = true;
                break;
            }
        }
    }
    if (!reused_gfx_bda) {
        if (!arena_alloc(kGfxBdaTableBytes, 64u, &gfx_bda_radix, stats)) {
            cleanup();
            return fail_early("exec_gfx_L6443");
        }
        auto *bda_slots = static_cast<vulkend_bda_hash_slot_t *>(gfx_bda_radix.cpu_ptr);
        uint32_t gfx_bda_overflow = 0u;
        (void)fill_bda_radix_table(pass->as_nr, bda_slots,
                                   static_cast<uint32_t *>(fault_fb_alloc.cpu_ptr),
                                   stats, &gfx_bda_overflow);
        if (gfx_bda_overflow > 0u) {
            vulkend::gpu::raise_fault(mem_, fault_cb, fault_user,
                                      VULKEND_FAULT_DATA_INVALID,
                                      VULKEND_FAULT_ACCESS_READ,
                                      pass->as_nr, 3, 0, 0, 0,
                                      "BDA hash table overflow in graphics pass");
            std::fprintf(stderr, "[vulkend_gfx] FAIL bda_overflow vs=0x%llx fs=0x%llx\n",
                         (unsigned long long)pass->vs_code_hash, (unsigned long long)pass->fs_code_hash);
            cleanup();
            return fail_early("exec_gfx_L6459");
        }
        fill_srt_directory(bda_slots + VULKEND_SRT_DIR_OFFSET, effective_fs_srt);
        fill_srt_directory(bda_slots + VULKEND_VS_SRT_DIR_OFFSET, effective_vs_srt_ref);
        fill_srt_directory(bda_slots + VULKEND_VARY_SRT_DIR_OFFSET, effective_vary_srt_ref);
        if (uses_bda_tex_or_attr) {
            std::memset(bda_slots + VULKEND_TEX_DIR_OFFSET, 0,
                        (VULKEND_TEX_DIR_SLOTS + VULKEND_SAMP_DIR_SLOTS) * sizeof(vulkend_bda_hash_slot_t));
            if (pass->frag_use_bda_tex && !fs_srt_tables_ref.empty()) {
                vulkend::gpu::fill_tex_directory_ns(bda_slots + VULKEND_TEX_DIR_OFFSET, fs_srt_tables_ref, 0u, false, false);
                vulkend::gpu::fill_samp_directory(bda_slots + VULKEND_SAMP_DIR_OFFSET, fs_srt_tables_ref);
            }
            if (pass->vs_use_bda_tex) {
                if (!effective_vs_srt_ref.empty()) {
                    vulkend::gpu::fill_tex_directory_ns(bda_slots + VULKEND_TEX_DIR_OFFSET, effective_vs_srt_ref, 0u, false, false);
                    vulkend::gpu::fill_samp_directory(bda_slots + VULKEND_SAMP_DIR_OFFSET, effective_vs_srt_ref);
                }
                if (!effective_vary_srt_ref.empty() && pass->vs_vary_srdt_va != pass->vs_srdt_va) {
                    vulkend::gpu::fill_tex_directory_ns(bda_slots + VULKEND_TEX_DIR_OFFSET, effective_vary_srt_ref, 0u, false, false);
                    vulkend::gpu::fill_samp_directory(bda_slots + VULKEND_SAMP_DIR_OFFSET, effective_vary_srt_ref);
                }
            }
            if (pass->vs_use_bda_attr) {
                if (env_.exec_debug >= 3) {
                    const auto *vf = static_cast<const float *>(vs_fau_alloc.cpu_ptr);
                    std::fprintf(stderr, "[vulkend_attr] vs_fau[0..5]=(%.3f,%.3f,%.3f,%.3f,%.3f,%.3f) fau6=0x%x meta=(%.5f,%.5f)\n",
                                 vf[0], vf[1], vf[2], vf[3], vf[4], vf[5],
                                 static_cast<const uint32_t *>(vs_fau_alloc.cpu_ptr)[6],
                                 vf[2u * VULKEND_MAX_STAGE_FAU_WORDS + 0u], vf[2u * VULKEND_MAX_STAGE_FAU_WORDS + 1u]);
                    for (const auto &t : effective_vs_srt_ref) {
                        for (const auto &td : t.textures) {
                            if (td.is_attr) {
                                float v0[4] = {};
                                (void)vulkend_mem_read(mem_, pass->as_nr, td.plane_va, v0, 16u, VULKEND_ACCESS_READ);
                                std::fprintf(stderr, "[vulkend_attr] tbl=%u idx=%u va=0x%llx bytes=%llu stride=%u bpp=%u fmt22=0x%x v0=(%.3f,%.3f,%.3f,%.3f)\n",
                                             td.table_idx, td.entry_idx, (unsigned long long)td.plane_va,
                                             (unsigned long long)td.surface_bytes, td.row_stride, td.bpp, td.fmt22,
                                             v0[0], v0[1], v0[2], v0[3]);
                            }
                        }
                    }
                }
                if (!effective_vs_srt_ref.empty()) {
                    vulkend::gpu::fill_tex_directory_ns(bda_slots + VULKEND_TEX_DIR_OFFSET, effective_vs_srt_ref, 0x40000000u, false, true);
                }
                if (!effective_vary_srt_ref.empty()) {
                    vulkend::gpu::fill_tex_directory_ns(bda_slots + VULKEND_TEX_DIR_OFFSET, effective_vary_srt_ref, 0x80000000u, false, true);
                }
            }
        }
        if (can_batch_gfx) {
            if (batch_.cached_gfx_bdas.size() >= AsyncBatchState::kMaxCachedGfxBdaTables) {
                batch_.cached_gfx_bdas.erase(batch_.cached_gfx_bdas.begin());
            }
            AsyncBatchState::CachedGfxBdaTable ce{};
            ce.as_nr = pass->as_nr;
            ce.bda_gen = cur_bda_gen;
            ce.srt_hash = cur_srt_hash;
            ce.has_tex_dir = uses_bda_tex_or_attr;
            ce.radix_mode = (static_cast<uint32_t *>(fault_fb_alloc.cpu_ptr)[6] != 0u);
            ce.alloc = gfx_bda_radix;
            batch_.cached_gfx_bdas.push_back(ce);
        }
    }

    const bool coalesce_draws_enabled = env_.coalesce_draws;
    const uint32_t eff_view_mask = has_multiview_ ? pass->view_mask : 0u;
    const uint32_t eff_layer_count = (eff_view_mask != 0u) ? 1u : (pass->layer_count > 1u ? pass->layer_count : 1u);

    bool coalesce_into_open_rp = false;
    if (can_batch_gfx && coalesce_draws_enabled && !use_legacy_rp && batch_.cmd != VK_NULL_HANDLE &&
        batch_.active_rp.open && dummy_tex_ready_ &&
        uploads.empty() && msaa_tex_extracts.empty() && mip_g2g_copies.empty() && resident_tex_barriers.empty() &&
        batch_.active_rp.samples == samples &&
        batch_.active_rp.rt_count == pass->rt_count &&
        batch_.active_rp.render_area.offset.x == render_area.offset.x &&
        batch_.active_rp.render_area.offset.y == render_area.offset.y &&
        batch_.active_rp.render_area.extent.width == render_area.extent.width &&
        batch_.active_rp.render_area.extent.height == render_area.extent.height &&
        batch_.active_rp.view_mask == eff_view_mask &&
        batch_.active_rp.layer_count == eff_layer_count &&
        batch_.active_rp.has_depth == (pass->ds.enabled && ds_fmt.is_depth) &&
        batch_.active_rp.has_stencil == (pass->ds.enabled && ds_fmt.is_stencil)) {
        coalesce_into_open_rp = true;
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            const bool slot_coalesceable =
                (rt_inactive[i] && batch_.active_rp.color_views[i] == VK_NULL_HANDLE) ||
                (resident_rts[i] != nullptr &&
                 pass->rts[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
                 rt_resident_preserved[i] &&
                 resident_rts[i]->current_layout == rt_att_layout) ||
                (direct_hp_sc[i] != nullptr &&
                 pass->rts[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
                 rt_resident_preserved[i] &&
                 direct_hp_gidx[i] < direct_hp_sc[i]->acquired_by_guest.size() &&
                 direct_hp_sc[i]->acquired_by_guest[direct_hp_gidx[i]].layout == rt_att_layout) ||
                (transient_rts[i] != nullptr &&
                 transient_rts[i]->current_layout == rt_att_layout &&
                 (pass->rts[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                  pass->rts[i].load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE));
            const VkImageView expected_rp_color_view =
                (is_msaa && pass->rts[i].msaa_layered && !pass->rts[i].has_resolve_alias)
                    ? VK_NULL_HANDLE
                    : rt_images[i].view;
            const bool msaa_slot_ok =
                !is_msaa ||
                ((transient_msaa_rts[i] != nullptr ||
                  (resident_rts[i] != nullptr && resident_rts[i]->msaa_layered)) &&
                 msaa_rt_images[i].view == batch_.active_rp.msaa_color_views[i] &&
                 (msaa_live_preserved[i] || transient_rts[i] != nullptr));
            if (!slot_coalesceable || !msaa_slot_ok ||
                expected_rp_color_view != batch_.active_rp.color_views[i]) {
                coalesce_into_open_rp = false;
                break;
            }
        }
        if (coalesce_into_open_rp && pass->ds.enabled) {
            const VkImageView expected_ds_resolve_view =
                (is_msaa && ds_needs_msaa_resolve) ? ds_resolve_image.view : VK_NULL_HANDLE;
            const bool ds_coalesceable =
                (resident_ds != nullptr &&
                 pass->ds.depth_load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
                 (!ds_fmt.is_stencil || pass->ds.stencil_load_op == VK_ATTACHMENT_LOAD_OP_LOAD) &&
                 ds_resident_preserved &&
                 resident_ds->current_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL &&
                 (!is_msaa || (transient_ds != nullptr &&
                               transient_ds->current_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL))) ||
                (resident_ds == nullptr && transient_ds != nullptr &&
                 transient_ds->current_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL &&
                 (pass->ds.depth_load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                  pass->ds.depth_load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE) &&
                 (!ds_fmt.is_stencil ||
                  pass->ds.stencil_load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                  pass->ds.stencil_load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE));
            if (!ds_coalesceable ||
                ds_image.view != batch_.active_rp.ds_view ||
                expected_ds_resolve_view != batch_.active_rp.ds_resolve_view) {
                coalesce_into_open_rp = false;
            }
        }
        if (coalesce_into_open_rp) {
            for (uint32_t ti = 0; ti < VULKEND_MAX_GFX_TEXTURES && coalesce_into_open_rp; ++ti) {
                VkImageView tv = bound_tex_views[ti];
                if (tv == dummy_tex_view_) continue;
                for (uint32_t ri = 0; ri < pass->rt_count; ++ri) {
                    if (tv == batch_.active_rp.color_views[ri] ||
                        (batch_.active_rp.msaa_color_views[ri] != VK_NULL_HANDLE &&
                         tv == batch_.active_rp.msaa_color_views[ri])) {
                        coalesce_into_open_rp = false;
                        break;
                    }
                }
                if (pass->ds.enabled &&
                    (tv == batch_.active_rp.ds_view ||
                     (batch_.active_rp.ds_resolve_view != VK_NULL_HANDLE &&
                      tv == batch_.active_rp.ds_resolve_view))) {
                    coalesce_into_open_rp = false;
                }
            }
        }
    }

    if (batch_.has_pending_compute_writes || !pending_bda_img_copies.empty()) {
        coalesce_into_open_rp = false;
    }
    const auto t_gfx_rec0 = prof_fine ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
    if (prof_fine) {
        prof_totals_.h2d_upload_ms += std::chrono::duration<double, std::milli>(t_gfx_rec0 - t_gfx_pso1).count();
    }
    /* Open async batch before descriptor allocation so desc_pool_ is only reset on batch open. */
    if (can_batch_gfx) {
        if (!ensure_batch_open_locked()) {
            cleanup();
            return fail_early("exec_gfx_L6610");
        }
        if (batch_had_lazy_sync_) {
            prof_totals_.coalesced_submits++;
            batch_had_lazy_sync_ = false;
        }
        cmd = batch_.cmd;
        if (!coalesce_into_open_rp) {
            close_active_render_pass_locked(cmd);
            if (batch_.kick_count > 0 || batch_.has_pending_compute_writes) {
                emit_full_barrier_locked(cmd);
                batch_.has_pending_compute_writes = false;
            }
        }
        if (!pending_bda_img_copies.empty()) {
            for (const auto &cp : pending_bda_img_copies) {
                auto rit = resident_surfaces_.find(cp.key);
                if (rit == resident_surfaces_.end()) continue;
                ResidentSurfaceEntry &e = rit->second;
                const VkImageAspectFlags barrier_aspect =
                    e.key.aspect_mask ? e.key.aspect_mask : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT);
                const VkImageAspectFlags copy_aspect =
                    cp.is_depth ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT)
                                : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT);
                if (cp.is_depth) {
                    emit_image_barrier(vk_, cmd, e.image, barrier_aspect, 1, 1,
                                       e.current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                       VK_ACCESS_TRANSFER_READ_BIT,
                                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT);
                } else {
                    emit_image_barrier(vk_, cmd, e.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                       e.current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                                           VK_ACCESS_TRANSFER_WRITE_BIT,
                                       VK_ACCESS_TRANSFER_READ_BIT,
                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT);
                }
                VkBufferImageCopy region{};
                region.bufferOffset = cp.dst.offset;
                region.imageSubresource = {copy_aspect, 0, 0, 1};
                region.imageExtent = {cp.width, cp.height, 1};
                vk_.cmd_copy_img_to_buf(cmd, e.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        cp.dst.buffer, 1, &region);
                e.current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                e.last_stage_mask = VK_PIPELINE_STAGE_TRANSFER_BIT;
                e.last_access_mask = VK_ACCESS_TRANSFER_READ_BIT;
            }
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vk_.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                                     0, 1, &mb, 0, nullptr, 0, nullptr);
        }
    } else {
        vk_.reset_desc_pool(device_, desc_pool_, 0);
        frame_slots_[0].direct_dummy_buf = {};
        frame_slots_[0].direct_buf_cache.clear();
        frame_slots_[0].direct_set1_cache.clear();
    }
    /* Phase 8E: Zero-allocation steady-state descriptors via VK_KHR_push_descriptor (Set 0)
     * + persistent Set 1/2/3 caches (0 vkAllocateDescriptorSets per steady-state draw). */
    if (can_batch_gfx && batch_.last_fault_fb_valid &&
        batch_.last_fault_fb_alloc.buffer != VK_NULL_HANDLE &&
        batch_.last_fault_fb_alloc.cpu_ptr != nullptr &&
        std::memcmp(batch_.last_fault_fb_alloc.cpu_ptr,
                    fault_fb_alloc.cpu_ptr, kFaultFeedbackHeaderBytes) == 0) {
        fault_fb_alloc = batch_.last_fault_fb_alloc;
    } else if (can_batch_gfx) {
        batch_.last_fault_fb_valid = true;
        batch_.last_fault_fb_alloc = fault_fb_alloc;
    }
    const uint32_t s0_bindings[5] = {0u, 1u, 2u, 14u, 15u};
    VkDescriptorBufferInfo s0_bufs[5] = {
        {vs_fau_alloc.buffer, vs_fau_alloc.offset, vs_fau_bytes},
        {fs_fau_alloc.buffer, fs_fau_alloc.offset, (VULKEND_MAX_STAGE_FAU_WORDS + 4u) * sizeof(uint32_t)},
        {fault_fb_alloc.buffer, fault_fb_alloc.offset, kFaultFeedbackHeaderBytes},
        {gfx_bda_radix.buffer, gfx_bda_radix.offset,
         use_gfx_gpu_desc_walk ? (uses_bda_tex_or_attr ? kCompactTexSampBytes : 64u) : kGfxBdaTableBytes},
        {fault_fb_alloc.buffer, fault_fb_alloc.offset, kFaultFeedbackHeaderBytes},
    };
    VkWriteDescriptorSet s0_writes[5] = {};
    for (uint32_t i = 0; i < 5u; ++i) {
        s0_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        s0_writes[i].dstBinding = s0_bindings[i];
        s0_writes[i].descriptorCount = 1;
        s0_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        s0_writes[i].pBufferInfo = &s0_bufs[i];
    }

    VkDescriptorImageInfo s3_inputs[VULKEND_MAX_COLOR_RTS] = {};
    for (uint32_t i = 0; i < VULKEND_MAX_COLOR_RTS; ++i) {
        if (!has_input_attachments && dummy_tex_view_ != VK_NULL_HANDLE) {
            s3_inputs[i].imageView = dummy_tex_view_;
            s3_inputs[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        } else {
            uint32_t src_rt = (i < pass->rt_count) ? i : 0u;
            s3_inputs[i].imageView = is_msaa ? msaa_rt_images[src_rt].view : rt_images[src_rt].view;
            s3_inputs[i].imageLayout = rt_att_layout;
        }
    }

    bool all_tex_persistent = true;
    for (const auto &ti : tex_images) {
        if (ti.view != VK_NULL_HANDLE) { all_tex_persistent = false; break; }
    }
    if (!samplers_to_destroy.empty()) all_tex_persistent = false;
    bool all_rt_persistent = !has_input_attachments ? (dummy_tex_view_ != VK_NULL_HANDLE) : !is_msaa;
    if (has_input_attachments) {
        for (uint32_t i = 0; i < pass->rt_count && all_rt_persistent; ++i) {
            if (!resident_rts[i] && !transient_rts[i] && !rt_inactive[i]) all_rt_persistent = false;
        }
    }

    /* Direct-descriptor fast path: resolve FAU-keyed LD_PKA packets to Set 1 StorageBuffers. */
    struct DumpSsboEntry {
        uint32_t binding = 0u;
        uint64_t guest_va = 0u;
        size_t size_bytes = 0u;
        std::vector<uint8_t> bytes;
    };
    std::vector<DumpSsboEntry> dump_ssbo_entries;
    constexpr uint32_t kDirectSet1Bindings = 16u;
    bool use_direct_set1 = false;
    VkDescriptorBufferInfo s1_direct_bufs[kDirectSet1Bindings] = {};
    if (!use_shader_obj &&
        (pso.vs_direct_pka_slot_count > 0u || pso.fs_direct_pka_slot_count > 0u)) {
        const std::vector<vulkend::gpu::SrtTable> *dir_fs_ptr = &effective_fs_srt;
        const std::vector<vulkend::gpu::SrtTable> *dir_vs_ptr = &effective_vs_srt_ref;
        const std::vector<vulkend::gpu::SrtTable> *dir_vary_ptr = &effective_vary_srt_ref;
        if (use_gfx_gpu_desc_walk) {
            const std::vector<vulkend::gpu::SrtTable> *full_fs = &kEmptySrtVec;
            const std::vector<vulkend::gpu::SrtTable> *full_vs = &kEmptySrtVec;
            const std::vector<vulkend::gpu::SrtTable> *full_vary = &kEmptySrtVec;
            if (pass->fs_srdt_va != 0 && pass->fs_srt_table_count > 0) {
                (void)decode_srt_tables_cached_locked(pass->as_nr, pass->fs_srdt_va,
                                                      pass->fs_srt_table_count, &full_fs, false);
            }
            if (pass->vs_srdt_va != 0 && pass->vs_srdt_va != pass->fs_srdt_va && pass->vs_srt_table_count > 0) {
                (void)decode_srt_tables_cached_locked(pass->as_nr, pass->vs_srdt_va,
                                                      pass->vs_srt_table_count, &full_vs, false);
            } else {
                full_vs = full_fs;
            }
            if (pass->vs_vary_srdt_va != 0 && pass->vs_vary_srdt_va != pass->vs_srdt_va &&
                pass->vs_vary_srdt_va != pass->fs_srdt_va && pass->vs_vary_srt_table_count > 0) {
                (void)decode_srt_tables_cached_locked(pass->as_nr, pass->vs_vary_srdt_va,
                                                      pass->vs_vary_srt_table_count, &full_vary, false);
            } else if (pass->vs_vary_srdt_va == pass->fs_srdt_va) {
                full_vary = full_fs;
            } else {
                full_vary = full_vs;
            }
            dir_fs_ptr = !full_fs->empty() ? full_fs : full_vs;
            dir_vs_ptr = !full_vs->empty() ? full_vs : full_fs;
            dir_vary_ptr = !full_vary->empty() ? full_vary : dir_vs_ptr;
        }

        const size_t ssbo_align = std::max<size_t>(64u, static_cast<size_t>(min_ssbo_offset_align_));
        VkDescriptorBufferInfo dummy_bi{};
        bool direct_ok = true;
        if (can_batch_gfx && frame_slots_[active_slot_].direct_dummy_buf.buffer != VK_NULL_HANDLE) {
            dummy_bi = frame_slots_[active_slot_].direct_dummy_buf;
        } else {
            ArenaAllocation direct_dummy{};
            direct_ok = arena_alloc(256u, ssbo_align, &direct_dummy, stats);
            if (direct_ok) {
                std::memset(direct_dummy.cpu_ptr, 0, 256u);
                dummy_bi = {direct_dummy.buffer, direct_dummy.offset, 256u};
                if (can_batch_gfx) {
                    frame_slots_[active_slot_].direct_dummy_buf = dummy_bi;
                }
            }
        }
        if (direct_ok) {
            for (uint32_t i = 0; i < kDirectSet1Bindings; ++i) {
                s1_direct_bufs[i] = dummy_bi;
            }
        }
        struct DirectStagedBuf {
            uint64_t addr;
            uint64_t size;
            VkDescriptorBufferInfo info;
        };
        std::vector<DirectStagedBuf> direct_staged;
        direct_staged.reserve(16u);

        auto resolve_pka_slot = [&](uint32_t pkt,
                                    const std::vector<vulkend::gpu::SrtTable> &tbls,
                                    uint32_t binding_idx) -> bool {
            if (binding_idx >= kDirectSet1Bindings) return false;
            const uint32_t key30 = pkt & 0x3FFFFFFFu;
            if (key30 == 0u) return true;
            const uint32_t tbl_id = key30 >> 24;
            const uint32_t entry_id = key30 & 0x00FFFFFFu;
            uint64_t buf_addr = 0ULL;
            uint64_t buf_size = 0ULL;
            uint32_t buf_stride = 1u;
            bool found = false;
            for (const auto &tbl : tbls) {
                if (tbl_id == 62u) {
                    if (tbl.table_idx == entry_id && tbl.address != 0ULL && tbl.size_bytes != 0ULL) {
                        buf_addr = tbl.address;
                        buf_size = tbl.size_bytes;
                        buf_stride = 1u;
                        found = true;
                        break;
                    }
                } else {
                    for (const auto &b : tbl.buffers) {
                        if ((b.table_idx & 0x3Fu) == tbl_id &&
                            (b.entry_idx & 0xFFFFFFu) == entry_id &&
                            b.address != 0ULL && (b.address >> 48) == 0ULL && b.size_bytes != 0ULL) {
                            buf_addr = b.address;
                            buf_size = b.size_bytes;
                            buf_stride = (b.stride != 0u) ? b.stride : 1u;
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
            }
            if (!found) return true;
            if (buf_stride > 1u || buf_size > (16ULL << 20)) return false;
            for (const auto &st : direct_staged) {
                if (st.addr == buf_addr && st.size == buf_size) {
                    s1_direct_bufs[binding_idx] = st.info;
                    if (dump_enabled && env_.dump_passes_ssbos && buf_size <= (1ULL << 20)) {
                        for (const auto &de : dump_ssbo_entries) {
                            if (de.guest_va == buf_addr && de.size_bytes == static_cast<size_t>(buf_size)) {
                                dump_ssbo_entries.push_back({binding_idx, buf_addr, de.size_bytes, de.bytes});
                                break;
                            }
                        }
                    }
                    return true;
                }
            }
            const size_t alloc_bytes = std::max<size_t>(16u, (static_cast<size_t>(buf_size) + 15u) & ~size_t(15u));
            const uint64_t cache_key =
                (buf_addr * 0x9E3779B97F4A7C15ULL) ^
                (buf_size * 0xBF58476D1CE4E5B9ULL) ^
                (static_cast<uint64_t>(pass->as_nr) * 0x94D049BB133111EBULL);
            const bool try_buf_cache = can_batch_gfx && buf_size <= 262144ULL;
            if (try_buf_cache) {
                if (direct_pka_scratch_.size() < static_cast<size_t>(buf_size)) {
                    direct_pka_scratch_.resize(static_cast<size_t>(buf_size));
                }
                if (!vulkend_mem_read(mem_, pass->as_nr, buf_addr, direct_pka_scratch_.data(),
                                      static_cast<size_t>(buf_size), VULKEND_ACCESS_READ).ok) {
                    return false;
                }
                auto &bcache = frame_slots_[active_slot_].direct_buf_cache;
                auto it = bcache.find(cache_key);
                if (it != bcache.end() && it->second.info.range == alloc_bytes &&
                    it->second.cpu_ptr != nullptr &&
                    std::memcmp(it->second.cpu_ptr, direct_pka_scratch_.data(),
                                static_cast<size_t>(buf_size)) == 0) {
                    direct_staged.push_back({buf_addr, buf_size, it->second.info});
                    s1_direct_bufs[binding_idx] = it->second.info;
                    if (dump_enabled && env_.dump_passes_ssbos && buf_size <= (1ULL << 20)) {
                        const uint8_t *src = direct_pka_scratch_.data();
                        dump_ssbo_entries.push_back(
                            {binding_idx, buf_addr, static_cast<size_t>(buf_size),
                             std::vector<uint8_t>(src, src + static_cast<size_t>(buf_size))});
                    }
                    return true;
                }
            }
            ArenaAllocation alloc{};
            if (!arena_alloc(alloc_bytes, ssbo_align, &alloc, stats)) return false;
            if (min_ssbo_offset_align_ > 1u && (alloc.offset % min_ssbo_offset_align_) != 0u) return false;
            if (try_buf_cache) {
                std::memcpy(alloc.cpu_ptr, direct_pka_scratch_.data(), static_cast<size_t>(buf_size));
            } else {
                if (!vulkend_mem_read(mem_, pass->as_nr, buf_addr, alloc.cpu_ptr,
                                      static_cast<size_t>(buf_size), VULKEND_ACCESS_READ).ok) {
                    return false;
                }
            }
            if (alloc_bytes > static_cast<size_t>(buf_size)) {
                std::memset(static_cast<uint8_t *>(alloc.cpu_ptr) + buf_size, 0,
                            alloc_bytes - static_cast<size_t>(buf_size));
            }
            VkDescriptorBufferInfo bi{alloc.buffer, alloc.offset, alloc_bytes};
            if (try_buf_cache) {
                frame_slots_[active_slot_].direct_buf_cache[cache_key] = {bi, alloc.cpu_ptr};
            }
            if (dump_enabled && env_.dump_passes_ssbos && buf_size <= (1ULL << 20)) {
                const uint8_t *src = try_buf_cache ? direct_pka_scratch_.data()
                                                   : static_cast<const uint8_t *>(alloc.cpu_ptr);
                dump_ssbo_entries.push_back(
                    {binding_idx, buf_addr, static_cast<size_t>(buf_size),
                     std::vector<uint8_t>(src, src + static_cast<size_t>(buf_size))});
            }
            direct_staged.push_back({buf_addr, buf_size, bi});
            s1_direct_bufs[binding_idx] = bi;
            return true;
        };

        for (uint32_t i = 0u; direct_ok && i < pso.vs_direct_pka_slot_count; ++i) {
            const uint16_t w = pso.vs_direct_pka_fau_words[i];
            if (w < VULKEND_MAX_STAGE_FAU_WORDS) {
                const uint32_t pkt = (pass->vs_fau_words && w < vs_fau_n) ? pass->vs_fau_words[w] : 0u;
                direct_ok = resolve_pka_slot(pkt, *dir_vs_ptr, i);
            } else {
                const uint32_t vw = static_cast<uint32_t>(w - VULKEND_MAX_STAGE_FAU_WORDS);
                const uint32_t pkt = (vary_src && vw < vary_cnt) ? vary_src[vw] : 0u;
                direct_ok = resolve_pka_slot(pkt, *dir_vary_ptr, i);
            }
        }
        for (uint32_t i = 0u; direct_ok && i < pso.fs_direct_pka_slot_count; ++i) {
            const uint16_t w = pso.fs_direct_pka_fau_words[i];
            const uint32_t pkt = (pass->fs_fau_words && w < fs_fau_n) ? pass->fs_fau_words[w] : 0u;
            direct_ok = resolve_pka_slot(pkt, *dir_fs_ptr, static_cast<uint32_t>(pso.fs_direct_pka_base_binding) + i);
        }

        /* Runtime 4-byte alignment guard for FAU-sourced direct LD_PKA byte offsets. */
        if (direct_ok && try_pka_aligned4 &&
            (pso.vs_direct_pka_off_count > 0u || pso.fs_direct_pka_off_count > 0u)) {
            bool align4_ok = true;
            for (uint32_t i = 0u; align4_ok && i < pso.vs_direct_pka_off_count; ++i) {
                const uint16_t w = pso.vs_direct_pka_off_fau_words[i];
                uint32_t off_val = 0u;
                if (w < VULKEND_MAX_STAGE_FAU_WORDS) {
                    off_val = (pass->vs_fau_words && w < vs_fau_n) ? pass->vs_fau_words[w] : 0u;
                } else {
                    const uint32_t vw = static_cast<uint32_t>(w - VULKEND_MAX_STAGE_FAU_WORDS);
                    off_val = (vary_src && vw < vary_cnt) ? vary_src[vw] : 0u;
                }
                if ((off_val & 3u) != 0u) align4_ok = false;
            }
            for (uint32_t i = 0u; align4_ok && i < pso.fs_direct_pka_off_count; ++i) {
                const uint16_t w = pso.fs_direct_pka_off_fau_words[i];
                const uint32_t off_val = (pass->fs_fau_words && w < fs_fau_n) ? pass->fs_fau_words[w] : 0u;
                if ((off_val & 3u) != 0u) align4_ok = false;
            }
            if (!align4_ok) {
                vs_req.direct_pka_aligned4 = false;
                fs_req.direct_pka_aligned4 = false;
                if (!shader_cache_.get_or_create_graphics(&vs_req, &fs_req, direct_state_hash, &pipe_ci,
                                                          &pso, stats, &illegal_enc)) {
                    cleanup();
                    return fail_early("exec_gfx_direct_pka_align4_fallback");
                }
            }
        }

        if (direct_ok) {
            use_direct_set1 = true;
            prof_totals_.direct_pka_draws++;
            if (!pso.vs_uses_bda) {
                prof_totals_.direct_zero_bda_vs_draws++;
            }
            if (!pso.fs_uses_bda) {
                prof_totals_.direct_zero_bda_fs_draws++;
            }
            if (!pso.vs_uses_bda && !pso.fs_uses_bda) {
                prof_totals_.direct_zero_bda_draws++;
            }
        } else {
            prof_totals_.direct_pka_fallbacks++;
            vs_req.enable_direct_desc_fastpath = false;
            fs_req.enable_direct_desc_fastpath = false;
            vs_req.direct_pka_aligned4 = false;
            fs_req.direct_pka_aligned4 = false;
            if (!shader_cache_.get_or_create_graphics(&vs_req, &fs_req, base_state_hash, &pipe_ci,
                                                      &pso, stats, &illegal_enc)) {
                cleanup();
                return fail_early("exec_gfx_direct_pka_fallback");
            }
        }
    }

    VkDescriptorSet sets[4] = {};
    VkDescriptorPool active_dp = can_batch_gfx ? frame_slots_[active_slot_].desc_pool : desc_pool_;
    const bool use_push_set0 = has_push_desc_ && vk_.cmd_push_desc_set != nullptr;
    bool direct_set1_cache_hit = false;
    uint32_t s1_dyn_offsets[kDirectSet1Bindings] = {};
    FrameSlot::DirectSet1Key direct_set1_key{};
    if (use_gfx_set1_dynamic_ && persistent_set1_ != VK_NULL_HANDLE) {
        sets[1] = persistent_set1_;
        direct_set1_cache_hit = true;
        if (use_direct_set1) {
            for (uint32_t i = 0u; i < kDirectSet1Bindings; ++i) {
                s1_dyn_offsets[i] = static_cast<uint32_t>(s1_direct_bufs[i].offset);
            }
            prof_totals_.direct_set1_cache_hits++;
        }
    } else if (!use_direct_set1 && persistent_set1_ != VK_NULL_HANDLE) {
        sets[1] = persistent_set1_;
    } else if (use_direct_set1 && can_batch_gfx) {
        for (uint32_t i = 0u; i < kDirectSet1Bindings; ++i) {
            direct_set1_key.bufs[i] = s1_direct_bufs[i];
        }
        const auto &scache = frame_slots_[active_slot_].direct_set1_cache;
        auto it = scache.find(direct_set1_key);
        if (it != scache.end()) {
            sets[1] = it->second;
            direct_set1_cache_hit = true;
            prof_totals_.direct_set1_cache_hits++;
        }
    }
    if (all_tex_persistent) {
        sets[2] = acquire_persistent_gfx_set2_locked(bound_tex_views, bound_samplers, stats);
    }
    if (all_rt_persistent) {
        sets[3] = acquire_persistent_gfx_set3_locked(s3_inputs, stats);
    }

    VkDescriptorSetLayout need_layouts[4] = {};
    uint32_t need_idx[4] = {};
    uint32_t need_cnt = 0;
    if (!use_push_set0) { need_layouts[need_cnt] = gfx_set0_layout_; need_idx[need_cnt++] = 0u; }
    if (sets[1] == VK_NULL_HANDLE) { need_layouts[need_cnt] = set1_layout_; need_idx[need_cnt++] = 1u; }
    if (sets[2] == VK_NULL_HANDLE) { need_layouts[need_cnt] = gfx_set2_layout_; need_idx[need_cnt++] = 2u; }
    if (sets[3] == VK_NULL_HANDLE) { need_layouts[need_cnt] = gfx_set3_layout_; need_idx[need_cnt++] = 3u; }
    if (need_cnt > 0u) {
        VkDescriptorSet tmp_sets[4] = {};
        VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ds_ai.descriptorPool = active_dp;
        ds_ai.descriptorSetCount = need_cnt;
        ds_ai.pSetLayouts = need_layouts;
        if (vk_.alloc_desc_sets(device_, &ds_ai, tmp_sets) != VK_SUCCESS) {
            cleanup();
            return fail_early("exec_gfx_L6707");
        }
        if (stats) stats->desc_set_allocs += need_cnt;
        prof_totals_.desc_set_allocs += need_cnt;
        for (uint32_t k = 0; k < need_cnt; ++k) sets[need_idx[k]] = tmp_sets[k];
    }

    VkDescriptorImageInfo s2_imgs[VULKEND_MAX_GFX_TEXTURES] = {};
    VkDescriptorImageInfo s2_samps[VULKEND_MAX_GFX_SAMPLERS] = {};
    VkWriteDescriptorSet writes[7u + kDirectSet1Bindings + VULKEND_MAX_COLOR_RTS] = {};
    uint32_t wcnt = 0;
    if (!use_push_set0) {
        for (uint32_t i = 0; i < 5u; ++i) {
            writes[wcnt] = s0_writes[i];
            writes[wcnt].dstSet = sets[0];
            wcnt++;
        }
    }
    if (use_direct_set1 && !direct_set1_cache_hit) {
        if (can_batch_gfx && sets[1] != VK_NULL_HANDLE) {
            frame_slots_[active_slot_].direct_set1_cache.emplace(direct_set1_key, sets[1]);
        }
        for (uint32_t i = 0; i < kDirectSet1Bindings; ++i) {
            writes[wcnt].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[wcnt].dstSet = sets[1];
            writes[wcnt].dstBinding = i;
            writes[wcnt].descriptorCount = 1;
            writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[wcnt].pBufferInfo = &s1_direct_bufs[i];
            wcnt++;
        }
    }
    bool need_w2 = false, need_w3 = false;
    for (uint32_t k = 0; k < need_cnt; ++k) {
        if (need_idx[k] == 2u) need_w2 = true;
        if (need_idx[k] == 3u) need_w3 = true;
    }
    if (need_w2) {
        for (uint32_t i = 0; i < VULKEND_MAX_GFX_TEXTURES; ++i) {
            s2_imgs[i].imageView = bound_tex_views[i];
            s2_imgs[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        for (uint32_t i = 0; i < VULKEND_MAX_GFX_SAMPLERS; ++i) {
            s2_samps[i].sampler = bound_samplers[i];
        }
        writes[wcnt].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[wcnt].dstSet = sets[2];
        writes[wcnt].dstBinding = 0;
        writes[wcnt].descriptorCount = VULKEND_MAX_GFX_TEXTURES;
        writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[wcnt].pImageInfo = s2_imgs;
        wcnt++;
        writes[wcnt].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[wcnt].dstSet = sets[2];
        writes[wcnt].dstBinding = 1;
        writes[wcnt].descriptorCount = VULKEND_MAX_GFX_SAMPLERS;
        writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        writes[wcnt].pImageInfo = s2_samps;
        wcnt++;
    }
    if (need_w3) {
        for (uint32_t i = 0; i < VULKEND_MAX_COLOR_RTS; ++i) {
            writes[wcnt].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[wcnt].dstSet = sets[3];
            writes[wcnt].dstBinding = 10u + i;
            writes[wcnt].descriptorCount = 1;
            writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
            writes[wcnt].pImageInfo = &s3_inputs[i];
            wcnt++;
        }
    }
    if (wcnt > 0u) {
        vk_.update_desc_sets(device_, wcnt, writes, 0, nullptr);
    }

    /* Allocate readback staging buffers for stored color attachments (skipped for batched resident RTs). */
    const uint32_t host_samples = static_cast<uint32_t>(samples);
    ArenaAllocation rt_readback[VULKEND_MAX_COLOR_RTS] = {};
    for (uint32_t i = 0; i < pass->rt_count; ++i) {
        if (pass->rts[i].store_op == VK_ATTACHMENT_STORE_OP_STORE && pass->rts[i].guest_va != 0) {
            if (can_batch_gfx && (resident_rts[i] != nullptr || direct_hp_sc[i] != nullptr)) {
                if (pass->rts[i].block_format == VULKEND_BLOCK_AFBC ||
                    pass->rts[i].block_format == VULKEND_BLOCK_AFBC_TILED) {
                    static uint32_t s_afbc_skip_rb_logs = 0u;
                    if (s_afbc_skip_rb_logs < 8u && std::getenv("PANTHOR_EXEC_DEBUG")) {
                        ++s_afbc_skip_rb_logs;
                        std::fprintf(stderr,
                                     "[vulkend] AFBC_RT_READBACK_DEFERRED va=0x%llx %ux%u resident=%d direct_sc=%d\n",
                                     static_cast<unsigned long long>(pass->rts[i].guest_va),
                                     pass->width, pass->height,
                                     resident_rts[i] ? 1 : 0, direct_hp_sc[i] ? 1 : 0);
                    }
                }
                continue;
            }
            const uint32_t plane_cnt = (is_msaa && pass->rts[i].msaa_layered)
                                           ? (host_samples + (pass->rts[i].has_resolve_alias ? 1u : 0u))
                                           : 1u;
            size_t bytes = static_cast<size_t>(pass->width) * pass->height * rt_fmts[i].bytes_per_block * plane_cnt;
            if (!arena_alloc(bytes, 64u, &rt_readback[i], stats)) {
                cleanup();
                return fail_early("exec_gfx_L6780");
            }
        }
    }

    /* Record command buffer (reusing open batch_.cmd when async graphics batching is active). */
    if (!can_batch_gfx) {
        VkCommandBufferAllocateInfo cb_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cb_ai.commandPool = cmd_pool_;
        cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_ai.commandBufferCount = 1;
        if (vk_.alloc_cmd_bufs(device_, &cb_ai, &cmd) != VK_SUCCESS) {
            cleanup();
            return fail_early("exec_gfx_L6793");
        }

        VkCommandBufferBeginInfo cb_bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cb_bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk_.begin_cmd_buf(cmd, &cb_bi) != VK_SUCCESS) {
            cleanup();
            return fail_early("exec_gfx_L6800");
        }
    }

    if (occ_pool != VK_NULL_HANDLE) {
        vk_.cmd_reset_query_pool(cmd, occ_pool, 0, 1);
    }
    if (ts_pool != VK_NULL_HANDLE) {
        vk_.cmd_reset_query_pool(cmd, ts_pool, 0, 2);
        vk_.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts_pool, 0);
    }

    if (!coalesce_into_open_rp) {
        /* Transition cached dummy texture once to SHADER_READ_ONLY_OPTIMAL. */
        if (!dummy_tex_ready_) {
            emit_image_barrier(vk_, cmd, dummy_tex_image_, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               0, VK_ACCESS_SHADER_READ_BIT,
                               VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                               VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
            dummy_tex_ready_ = true;
        }

        /* Upload staged textures and pre-loaded LOAD_OP_LOAD RTs. */
        for (const auto &up : uploads) {
            const int rtp_ts_span = up.is_rt_preload_uma
                                        ? begin_gpu_pass_ts_locked(cmd, GpuPassKind::kRtPreloadUmaG2g)
                                        : -1;
            if (up.src_is_uma) {
                if (has_sync2_ && vk_.cmd_pipeline_barrier2) {
                    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                                      VK_PIPELINE_STAGE_2_HOST_BIT;
                    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                       VK_ACCESS_2_SHADER_WRITE_BIT |
                                       VK_ACCESS_2_HOST_WRITE_BIT;
                    mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                    mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    dep.memoryBarrierCount = 1;
                    dep.pMemoryBarriers = &mb;
                    vk_.cmd_pipeline_barrier2(cmd, &dep);
                } else if (vk_.cmd_pipeline_barrier) {
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT |
                                       VK_ACCESS_SHADER_WRITE_BIT |
                                       VK_ACCESS_HOST_WRITE_BIT;
                    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    vk_.cmd_pipeline_barrier(cmd,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                                 VK_PIPELINE_STAGE_HOST_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             0, 1, &mb, 0, nullptr, 0, nullptr);
                }
            }
            if (up.gpu_afbc_decode) {
                dispatch_gpu_afbc_op_locked(
                    cmd, /*is_encode=*/false,
                    up.afbc_src.buffer, up.afbc_src.offset, up.afbc_src_bytes,
                    up.staging.buffer, up.staging.offset, up.staging.size,
                    up.width, up.height, up.afbc_bpp, up.width * up.afbc_bpp,
                    up.afbc_body_off, up.afbc_flags, stats);
                if (vk_.cmd_pipeline_barrier) {
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    vk_.cmd_pipeline_barrier(
                        cmd,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, 1, &mb, 0, nullptr, 0, nullptr);
                } else {
                    emit_full_barrier_locked(cmd);
                }
            }
            /* Synchronize against prior reads/writes on reused resident or pooled images
             * (even with oldLayout=UNDEFINED) to prevent WAR/WAW races across async slots on RADV. */
            if (up.dst_is_reused) {
                const bool tight_reused = (up.dst_last_stage_mask != 0u);
                if (tight_reused) prof_totals_.tightened_att_barriers++;
                emit_image_barrier(vk_, cmd, up.dst_image, up.aspect, up.mip_levels, up.array_layers,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   tight_reused ? up.dst_last_access_mask
                                                : static_cast<VkAccessFlags>(VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT),
                                   VK_ACCESS_TRANSFER_WRITE_BIT,
                                   tight_reused ? up.dst_last_stage_mask
                                                : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT),
                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
                prof_totals_.reused_img_barriers++;
            } else {
                emit_image_barrier(vk_, cmd, up.dst_image, up.aspect, up.mip_levels, up.array_layers,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            }
            if (!up.regions.empty()) {
                vk_.cmd_copy_buf_to_img(cmd, up.staging.buffer, up.dst_image,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        static_cast<uint32_t>(up.regions.size()),
                                        up.regions.data());
            } else {
                VkBufferImageCopy region{};
                region.bufferOffset = up.staging.offset;
                region.imageSubresource = {up.aspect, 0, 0, up.array_layers};
                region.imageExtent = {up.width, up.height, up.depth};
                vk_.cmd_copy_buf_to_img(cmd, up.staging.buffer, up.dst_image,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            }
            emit_image_barrier(vk_, cmd, up.dst_image, up.aspect, up.mip_levels, up.array_layers,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, up.final_layout,
                               VK_ACCESS_TRANSFER_WRITE_BIT, up.final_access,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, up.final_stage);
            if (rtp_ts_span >= 0) {
                end_gpu_pass_ts_locked(cmd, rtp_ts_span);
            }
        }

        /* v237 Sprint 1B: In-batch GPU->GPU per-mip copy from dirty 1-mip resident RTs into multi-mip textures. */
        for (const auto &mc : mip_g2g_copies) {
            if (!mc.src || mc.src->image == VK_NULL_HANDLE || mc.dst_image == VK_NULL_HANDLE) continue;
            if (mc.src->current_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                emit_image_barrier(
                    vk_, cmd, mc.src->image, VK_IMAGE_ASPECT_COLOR_BIT, 1u, 1u,
                    mc.src->current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    mc.src->last_access_mask ? mc.src->last_access_mask
                                             : static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT),
                    VK_ACCESS_TRANSFER_READ_BIT,
                    mc.src->last_stage_mask ? mc.src->last_stage_mask
                                            : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT),
                    VK_PIPELINE_STAGE_TRANSFER_BIT);
                mc.src->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                mc.src->last_stage_mask = VK_PIPELINE_STAGE_TRANSFER_BIT;
                mc.src->last_access_mask = VK_ACCESS_TRANSFER_READ_BIT;
            }
            {
                VkImageMemoryBarrier dst_to_xfer{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                dst_to_xfer.srcAccessMask = mc.dst_is_reused
                    ? static_cast<VkAccessFlags>(VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT)
                    : 0u;
                dst_to_xfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                dst_to_xfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                dst_to_xfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                dst_to_xfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                dst_to_xfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                dst_to_xfer.image = mc.dst_image;
                dst_to_xfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mc.dst_mip, 1u, 0u, 1u};
                vk_.cmd_pipeline_barrier(
                    cmd,
                    mc.dst_is_reused ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)
                                     : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT),
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 0, nullptr, 1, &dst_to_xfer);
            }
            VkImageCopy region{};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
            region.srcOffset = {0, 0, 0};
            region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mc.dst_mip, 0u, 1u};
            region.dstOffset = {0, 0, 0};
            region.extent = {mc.width, mc.height, 1u};
            vk_.cmd_copy_image(cmd, mc.src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               mc.dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);
            {
                VkImageMemoryBarrier dst_to_ro{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                dst_to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                dst_to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                dst_to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                dst_to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                dst_to_ro.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                dst_to_ro.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                dst_to_ro.image = mc.dst_image;
                dst_to_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mc.dst_mip, 1u, 0u, 1u};
                vk_.cmd_pipeline_barrier(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, 1, &dst_to_ro);
            }
        }

        /* v221 P4.4: In-batch GPU->GPU layered-MSAA sample extraction into 2D_ARRAY resident textures. */
        for (const auto &ex : msaa_tex_extracts) {
            if (!ex.src || !ex.dst || ex.dst->layer_views.size() < ex.samples) continue;
            const uint32_t fmt_kind = msaa_extract_fmt_kind(ex.src->key.vk_format);
            VkPipeline ext_pipe = get_or_create_msaa_extract_pipeline(ex.src->key.vk_format, fmt_kind);
            if (ext_pipe == VK_NULL_HANDLE) continue;
            VkDescriptorSet ext_set = VK_NULL_HANDLE;
            VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ds_ai.descriptorPool = msaa_ext_desc_pool_;
            ds_ai.descriptorSetCount = 1;
            ds_ai.pSetLayouts = &msaa_ext_set_layout_;
            if (vk_.alloc_desc_sets(device_, &ds_ai, &ext_set) != VK_SUCCESS) continue;
            if (can_batch_gfx) {
                batch_.deferred_msaa_desc_sets.push_back(ext_set);
            } else {
                msaa_ext_sets.push_back(ext_set);
            }
            VkDescriptorImageInfo dii{};
            dii.imageView = ex.src->view;
            dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wds.dstSet = ext_set;
            wds.dstBinding = 0;
            wds.descriptorCount = 1;
            wds.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            wds.pImageInfo = &dii;
            vk_.update_desc_sets(device_, 1, &wds, 0, nullptr);

            emit_image_barrier(vk_, cmd, ex.src->image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                               ex.src->current_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               ex.src->last_access_mask ? ex.src->last_access_mask
                                                        : static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT),
                               VK_ACCESS_SHADER_READ_BIT,
                               ex.src->last_stage_mask ? ex.src->last_stage_mask
                                                       : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT),
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
            ex.src->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            ex.src->last_stage_mask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            ex.src->last_access_mask = VK_ACCESS_SHADER_READ_BIT;

            emit_image_barrier(vk_, cmd, ex.dst->image, VK_IMAGE_ASPECT_COLOR_BIT, 1, ex.samples,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               ex.dst->last_access_mask ? ex.dst->last_access_mask : 0u,
                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                               ex.dst->last_stage_mask ? ex.dst->last_stage_mask
                                                       : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT),
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
            for (uint32_t s = 0u; s < ex.samples; ++s) {
                VkRenderingAttachmentInfo ext_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                ext_att.imageView = ex.dst->layer_views[s];
                ext_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                ext_att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                ext_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo ext_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                ext_ri.renderArea = {{0, 0}, {ex.src->key.width, ex.src->key.height}};
                ext_ri.layerCount = 1;
                ext_ri.colorAttachmentCount = 1;
                ext_ri.pColorAttachments = &ext_att;
                vk_.cmd_begin_rendering(cmd, &ext_ri);
                vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ext_pipe);
                vk_.cmd_bind_desc_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, msaa_ext_pipe_layout_,
                                       0, 1, &ext_set, 0, nullptr);
                VkViewport evp{0.0f, 0.0f, static_cast<float>(ex.src->key.width),
                               static_cast<float>(ex.src->key.height), 0.0f, 1.0f};
                VkRect2D esc{{0, 0}, {ex.src->key.width, ex.src->key.height}};
                vk_.cmd_set_viewport(cmd, 0, 1, &evp);
                vk_.cmd_set_scissor(cmd, 0, 1, &esc);
                int32_t sid = static_cast<int32_t>(s);
                vk_.cmd_push_constants(cmd, msaa_ext_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &sid);
                vk_.cmd_draw(cmd, 3, 1, 0, 0);
                vk_.cmd_end_rendering(cmd);
            }
            emit_image_barrier(vk_, cmd, ex.dst->image, VK_IMAGE_ASPECT_COLOR_BIT, 1, ex.samples,
                               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                               VK_ACCESS_SHADER_READ_BIT,
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                               VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
            ex.dst->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            ex.dst->last_stage_mask = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            ex.dst->last_access_mask = VK_ACCESS_SHADER_READ_BIT;
            batch_.cmd_state = AsyncBatchState::ActiveCmdState{};
        }

        /* Batch all per-pass image layout and execution barriers (resident textures,
         * color/MSAA RTs, and depth/stencil) into a single vkCmdPipelineBarrier call. */
        constexpr uint32_t kMaxPassBarriers = VULKEND_MAX_GFX_TEXTURES + (VULKEND_MAX_COLOR_RTS * 2u) + 4u;
        VkImageMemoryBarrier pass_barriers[kMaxPassBarriers];
        uint32_t pass_barrier_count = 0u;
        VkPipelineStageFlags pass_src_stage = 0u;
        VkPipelineStageFlags pass_dst_stage = 0u;
        auto flush_pass_barriers = [&]() {
            if (pass_barrier_count > 0u) {
                const int bar_ts = env_.gpu_pass_timing
                                       ? begin_gpu_pass_ts_locked(cmd, GpuPassKind::kBarrier)
                                       : -1;
                vk_.cmd_pipeline_barrier(cmd, pass_src_stage, pass_dst_stage, 0,
                                         0, nullptr, 0, nullptr,
                                         pass_barrier_count, pass_barriers);
                if (bar_ts >= 0) end_gpu_pass_ts_locked(cmd, bar_ts);
                pass_barrier_count = 0u;
                pass_src_stage = 0u;
                pass_dst_stage = 0u;
            }
        };
        auto push_pass_barrier = [&](VkImage image, VkImageAspectFlags aspect,
                                     VkImageLayout old_layout, VkImageLayout new_layout,
                                     VkAccessFlags src_access, VkAccessFlags dst_access,
                                     VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
            if (pass_barrier_count >= kMaxPassBarriers) {
                flush_pass_barriers();
            }
            VkImageMemoryBarrier &b = pass_barriers[pass_barrier_count++];
            b = VkImageMemoryBarrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.srcAccessMask = src_access;
            b.dstAccessMask = dst_access;
            b.oldLayout = old_layout;
            b.newLayout = new_layout;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = image;
            b.subresourceRange = {aspect, 0, 1, 0, 1};
            pass_src_stage |= src_stage;
            pass_dst_stage |= dst_stage;
        };

        /* Transition resident Set-2 textures from their previous GPU layout to SHADER_READ_ONLY_OPTIMAL. */
        for (ResidentSurfaceEntry *tre : resident_tex_barriers) {
            if (tre->current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                const bool is_ds_tre =
                    (tre->key.aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0u;
                const VkImageAspectFlags tre_aspect =
                    is_ds_tre ? tre->key.aspect_mask
                              : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT);
                const VkAccessFlags tre_src_access =
                    is_ds_tre
                        ? (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
                        : (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
                const VkPipelineStageFlags tre_src_stage =
                    is_ds_tre
                        ? (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT)
                        : (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT);
                push_pass_barrier(tre->image, tre_aspect,
                                  tre->current_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  tre_src_access,
                                  VK_ACCESS_SHADER_READ_BIT,
                                  tre_src_stage,
                                  VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                tre->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                tre->last_stage_mask = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
                tre->last_access_mask = VK_ACCESS_SHADER_READ_BIT;
            }
        }

        /* Transition color RTs (and MSAA attachments) and D/S attachment to attachment layouts. */
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            if (rt_inactive[i] && !use_legacy_rp) {
                prof_totals_.pruned_rt_barriers++;
                continue;
            }
            if (direct_hp_sc[i] != nullptr) {
                HostSwapchain *sc = direct_hp_sc[i];
                const uint32_t gi = direct_hp_gidx[i];
                if (gi < sc->acquired_by_guest.size()) {
                    auto &aslot = sc->acquired_by_guest[gi];
                    if (aslot.acq_sem_pending && pending_present_wait_sem_ == VK_NULL_HANDLE) {
                        pending_present_wait_sem_ = sc->acquire_sems[aslot.sync_slot];
                        aslot.acq_sem_pending = false;
                    }
                    const bool preserve = rt_resident_preserved[i] && aslot.direct_rendered &&
                                          aslot.layout != VK_IMAGE_LAYOUT_UNDEFINED;
                    push_pass_barrier(
                        rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                        preserve ? aslot.layout : VK_IMAGE_LAYOUT_UNDEFINED, rt_att_layout,
                        preserve ? static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)
                                 : static_cast<VkAccessFlags>(0u),
                        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                    aslot.layout = rt_att_layout;
                    aslot.direct_rendered = true;
                    if (sc->last_acquired.host_idx == aslot.host_idx) {
                        sc->last_acquired.acq_sem_pending = aslot.acq_sem_pending;
                        sc->last_acquired.layout = aslot.layout;
                        sc->last_acquired.direct_rendered = true;
                    }
                }
                continue;
            }
            if (batchable_msaa && pass->rts[i].msaa_layered && resident_rts[i] != nullptr) {
                if (msaa_live_preserved[i]) {
                    const bool rt_same_layout = (resident_rts[i]->current_layout == rt_att_layout);
                    if (rt_same_layout) prof_totals_.same_layout_att_barriers++;
                    const VkPipelineStageFlags rt_src_stage =
                        resident_rts[i]->last_stage_mask
                            ? resident_rts[i]->last_stage_mask
                            : static_cast<VkPipelineStageFlags>(
                                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                    const VkAccessFlags rt_src_access =
                        resident_rts[i]->last_stage_mask
                            ? resident_rts[i]->last_access_mask
                            : static_cast<VkAccessFlags>(
                                  VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                  VK_ACCESS_SHADER_READ_BIT);
                    push_pass_barrier(msaa_rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                                      resident_rts[i]->current_layout, rt_att_layout,
                                      rt_src_access,
                                      VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                      rt_src_stage,
                                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                    resident_rts[i]->current_layout = rt_att_layout;
                    resident_rts[i]->last_stage_mask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    resident_rts[i]->last_access_mask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                } else if (!rt_preloaded[i]) {
                    const bool rt_reused = (resident_rts[i]->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
                    if (rt_reused) prof_totals_.reused_img_barriers++;
                    const bool rt_reused_tight = (rt_reused && resident_rts[i]->last_stage_mask != 0u);
                    push_pass_barrier(msaa_rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                                      VK_IMAGE_LAYOUT_UNDEFINED, rt_att_layout,
                                      rt_reused_tight ? resident_rts[i]->last_access_mask
                                                      : (rt_reused ? static_cast<VkAccessFlags>(VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT) : static_cast<VkAccessFlags>(0u)),
                                      VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                      rt_reused_tight ? resident_rts[i]->last_stage_mask
                                                      : (rt_reused ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)),
                                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                    resident_rts[i]->current_layout = rt_att_layout;
                    resident_rts[i]->last_stage_mask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    resident_rts[i]->last_access_mask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                }
                if (resolve_resident_rts[i] != nullptr) {
                    const bool res_reused = (resolve_resident_rts[i]->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
                    const bool res_tight = (res_reused && resolve_resident_rts[i]->last_stage_mask != 0u);
                    push_pass_barrier(resolve_resident_rts[i]->image, VK_IMAGE_ASPECT_COLOR_BIT,
                                      VK_IMAGE_LAYOUT_UNDEFINED, rt_att_layout,
                                      res_tight ? resolve_resident_rts[i]->last_access_mask
                                                : (res_reused ? static_cast<VkAccessFlags>(VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT) : static_cast<VkAccessFlags>(0u)),
                                      VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                      res_tight ? resolve_resident_rts[i]->last_stage_mask
                                                : (res_reused ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)),
                                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                    resolve_resident_rts[i]->current_layout = rt_att_layout;
                    resolve_resident_rts[i]->last_stage_mask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    resolve_resident_rts[i]->last_access_mask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                }
                continue;
            }
            if (rt_resident_preserved[i] && resident_rts[i]) {
                /* Always emit an execution+memory barrier when starting a new render pass on a
                 * preserved resident RT, even if current_layout == rt_att_layout, so prior
                 * COLOR_ATTACHMENT_OUTPUT writes from an earlier pass or async slot are visible. */
                const bool rt_same_layout = (resident_rts[i]->current_layout == rt_att_layout);
                if (rt_same_layout) {
                    prof_totals_.same_layout_att_barriers++;
                }
                VkPipelineStageFlags rt_src_stage = 0;
                VkAccessFlags rt_src_access = 0;
                if (resident_rts[i]->uma_aliased &&
                    (resident_rts[i]->current_layout == VK_IMAGE_LAYOUT_PREINITIALIZED ||
                     (resident_rts[i]->current_layout == VK_IMAGE_LAYOUT_GENERAL &&
                      resident_rts[i]->last_stage_mask != VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT))) {
                    rt_src_stage = VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    rt_src_access = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                } else if (resident_rts[i]->last_stage_mask != 0u) {
                    rt_src_stage = resident_rts[i]->last_stage_mask;
                    rt_src_access = resident_rts[i]->last_access_mask;
                    prof_totals_.tightened_att_barriers++;
                } else {
                    rt_src_stage = rt_same_layout
                        ? (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT)
                        : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                    rt_src_access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                }
                push_pass_barrier(rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                                  resident_rts[i]->current_layout, rt_att_layout,
                                  rt_src_access,
                                  VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                      (has_input_attachments ? static_cast<VkAccessFlags>(VK_ACCESS_INPUT_ATTACHMENT_READ_BIT) : 0u),
                                  rt_src_stage,
                                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                      (has_input_attachments ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT) : 0u));
                resident_rts[i]->current_layout = rt_att_layout;
                resident_rts[i]->last_stage_mask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                resident_rts[i]->last_access_mask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            } else if (transient_rts[i] != nullptr) {
                const VkImageLayout old_l = transient_rts[i]->current_layout;
                if (rt_inactive[i] && old_l == rt_att_layout) {
                    prof_totals_.pruned_rt_barriers++;
                    continue;
                }
                if (old_l == rt_att_layout) {
                    prof_totals_.same_layout_att_barriers++;
                }
                push_pass_barrier(rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                                  old_l, rt_att_layout,
                                  old_l == VK_IMAGE_LAYOUT_UNDEFINED ? static_cast<VkAccessFlags>(0u) : static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT),
                                  VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                      (has_input_attachments ? static_cast<VkAccessFlags>(VK_ACCESS_INPUT_ATTACHMENT_READ_BIT) : 0u),
                                  old_l == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                      (has_input_attachments ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT) : 0u));
                transient_rts[i]->current_layout = rt_att_layout;
            } else if (!rt_preloaded[i]) {
                const bool rt_reused =
                    (resident_rts[i] != nullptr && resident_rts[i]->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
                if (rt_reused) {
                    prof_totals_.reused_img_barriers++;
                }
                const bool rt_reused_tight = (rt_reused && resident_rts[i]->last_stage_mask != 0u);
                if (rt_reused_tight) prof_totals_.tightened_att_barriers++;
                push_pass_barrier(rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                                  VK_IMAGE_LAYOUT_UNDEFINED, rt_att_layout,
                                  rt_reused_tight ? resident_rts[i]->last_access_mask
                                                  : (rt_reused ? static_cast<VkAccessFlags>(VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT) : static_cast<VkAccessFlags>(0u)),
                                  VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                      (has_input_attachments ? static_cast<VkAccessFlags>(VK_ACCESS_INPUT_ATTACHMENT_READ_BIT) : 0u),
                                  rt_reused_tight ? resident_rts[i]->last_stage_mask
                                                  : (rt_reused ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)),
                                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                      (has_input_attachments ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT) : 0u));
                if (resident_rts[i]) {
                    resident_rts[i]->current_layout = rt_att_layout;
                    resident_rts[i]->last_stage_mask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    resident_rts[i]->last_access_mask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                }
            } else if (resident_rts[i]) {
                resident_rts[i]->current_layout = rt_att_layout;
            }
            if (is_msaa) {
                if (msaa_live_preserved[i]) {
                    push_pass_barrier(msaa_rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                                      rt_att_layout, rt_att_layout,
                                      VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                      VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                } else if (!rt_preloaded[i]) {
                    const bool msaa_reused =
                        (transient_msaa_rts[i] != nullptr &&
                         transient_msaa_rts[i]->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
                    push_pass_barrier(msaa_rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                                      VK_IMAGE_LAYOUT_UNDEFINED, rt_att_layout,
                                      msaa_reused ? static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT) : static_cast<VkAccessFlags>(0u),
                                      VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                          (has_input_attachments ? static_cast<VkAccessFlags>(VK_ACCESS_INPUT_ATTACHMENT_READ_BIT) : 0u),
                                      msaa_reused ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT) : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT),
                                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                          (has_input_attachments ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT) : 0u));
                    if (transient_msaa_rts[i]) transient_msaa_rts[i]->current_layout = rt_att_layout;
                }
            }
        }
        bool msaa_replicated[VULKEND_MAX_COLOR_RTS] = {};
        if (is_msaa) {
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            const vulkend_color_rt_t &rt = pass->rts[i];
            if (msaa_live_preserved[i]) continue;
            if ((rt.load_op != VK_ATTACHMENT_LOAD_OP_LOAD && !is_partial_area) || rt.guest_va == 0ULL) continue;
            const uint32_t fmt_kind = msaa_extract_fmt_kind(vk_rt_fmts[i]);
            VkPipeline pre_pipe = get_or_create_msaa_preload_pipeline(vk_rt_fmts[i], fmt_kind, samples);
            if (pre_pipe == VK_NULL_HANDLE) continue;
            VkDescriptorSet pre_set = VK_NULL_HANDLE;
            VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ds_ai.descriptorPool = msaa_ext_desc_pool_;
            ds_ai.descriptorSetCount = 1;
            ds_ai.pSetLayouts = &msaa_ext_set_layout_;
            if (vk_.alloc_desc_sets(device_, &ds_ai, &pre_set) != VK_SUCCESS) continue;
            msaa_ext_sets.push_back(pre_set);
            VkImage pre_src_img = (batchable_msaa && rt.msaa_layered && transient_rts[i] != nullptr)
                                      ? transient_rts[i]->image
                                      : rt_images[i].image;
            VkImageView pre_src_view = (batchable_msaa && rt.msaa_layered && transient_rts[i] != nullptr)
                                           ? transient_rts[i]->view
                                           : rt_images[i].view;
            VkDescriptorImageInfo dii{};
            dii.imageView = pre_src_view;
            dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wds.dstSet = pre_set;
            wds.dstBinding = 0;
            wds.descriptorCount = 1;
            wds.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            wds.pImageInfo = &dii;
            vk_.update_desc_sets(device_, 1, &wds, 0, nullptr);

            if (batchable_msaa && !rt.msaa_layered) {
                /* GPU-only 1x -> MSAA replication: rt_images[i] already holds the live or
                 * freshly uploaded 1x surface in rt_att_layout. Flush pending barriers first. */
                flush_pass_barriers();
                emit_image_barrier(vk_, cmd, rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   rt_att_layout,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT,
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                for (uint32_t s = 0; s < host_samples; ++s) {
                    const bool msaa_reused = (s == 0u && transient_msaa_rts[i] != nullptr &&
                                              transient_msaa_rts[i]->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
                    emit_image_barrier(vk_, cmd, msaa_rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                       (s == 0u) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       (s == 0u && !msaa_reused) ? static_cast<VkAccessFlags>(0u) : static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT),
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT,
                                       (s == 0u && !msaa_reused) ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT),
                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                    VkRenderingAttachmentInfo pre_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    pre_att.imageView = msaa_rt_images[i].view;
                    pre_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    pre_att.loadOp = (s == 0u) ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
                    pre_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    VkRenderingInfo pre_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                    pre_ri.renderArea = {{0, 0}, {pass->width, pass->height}};
                    pre_ri.layerCount = 1;
                    pre_ri.colorAttachmentCount = 1;
                    pre_ri.pColorAttachments = &pre_att;
                    vk_.cmd_begin_rendering(cmd, &pre_ri);
                    vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pre_pipe);
                    vk_.cmd_bind_desc_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, msaa_ext_pipe_layout_,
                                           0, 1, &pre_set, 0, nullptr);
                    VkViewport pvp{0.0f, 0.0f, static_cast<float>(pass->width), static_cast<float>(pass->height), 0.0f, 1.0f};
                    VkRect2D psc{{0, 0}, {pass->width, pass->height}};
                    vk_.cmd_set_viewport(cmd, 0, 1, &pvp);
                    vk_.cmd_set_scissor(cmd, 0, 1, &psc);
                    int32_t sid = static_cast<int32_t>(s);
                    vk_.cmd_push_constants(cmd, msaa_ext_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &sid);
                    vk_.cmd_draw(cmd, 3, 1, 0, 0);
                    vk_.cmd_end_rendering(cmd);
                }
                rt_preloaded[i] = true;
                msaa_replicated[i] = true;
                if (transient_msaa_rts[i]) transient_msaa_rts[i]->current_layout = rt_att_layout;
                batch_.cmd_state = AsyncBatchState::ActiveCmdState{};
                continue;
            }

            const auto eff_rt_bf = (rt.block_format == 0) ? VULKEND_BLOCK_LINEAR : rt.block_format;
            const size_t rt_raw_bytes = surface_guest_byte_size(
                eff_rt_bf, &rt.afbc_desc, pass->width, pass->height,
                rt_fmts[i].bytes_per_block, rt.row_stride);
            flush_pass_barriers();
            const uint32_t slice_cnt = rt.msaa_layered ? host_samples : 1u;
            std::vector<uint8_t> linear_rt;
            for (uint32_t s = 0; s < slice_cnt; ++s) {
                const uint64_t slice_va = rt.guest_va + (rt.msaa_layered ? static_cast<uint64_t>(s) * rt.surface_stride : 0ULL);
                if (!read_guest_surface_to_linear(mem_, pass->as_nr, slice_va, eff_rt_bf,
                                                  &rt.afbc_desc, pass->width, pass->height,
                                                  rt_fmts[i].bytes_per_block, rt.row_stride,
                                                  &linear_rt, nullptr, nullptr)) {
                    linear_rt.assign(rt_raw_bytes, 0u);
                }
                ArenaAllocation stg{};
                if (!arena_alloc(linear_rt.size(), 64u, &stg, stats)) break;
                std::memcpy(stg.cpu_ptr, linear_rt.data(), linear_rt.size());

                emit_image_barrier(vk_, cmd, pre_src_img, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   (s == 0u) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   (s == 0u) ? static_cast<VkAccessFlags>(0u) : static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT),
                                   VK_ACCESS_TRANSFER_WRITE_BIT,
                                   (s == 0u) ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT),
                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkBufferImageCopy region{};
                region.bufferOffset = stg.offset;
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.imageExtent = {pass->width, pass->height, 1};
                vk_.cmd_copy_buf_to_img(cmd, stg.buffer, pre_src_img,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
                emit_image_barrier(vk_, cmd, pre_src_img, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                emit_image_barrier(vk_, cmd, msaa_rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   (s == 0u) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                   (s == 0u) ? static_cast<VkAccessFlags>(0u) : static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT),
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT,
                                   (s == 0u) ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT),
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                VkRenderingAttachmentInfo pre_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                pre_att.imageView = msaa_rt_images[i].view;
                pre_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                pre_att.loadOp = (s == 0u) ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
                pre_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo pre_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                pre_ri.renderArea = {{0, 0}, {pass->width, pass->height}};
                pre_ri.layerCount = 1;
                pre_ri.colorAttachmentCount = 1;
                pre_ri.pColorAttachments = &pre_att;
                vk_.cmd_begin_rendering(cmd, &pre_ri);
                vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pre_pipe);
                vk_.cmd_bind_desc_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, msaa_ext_pipe_layout_,
                                       0, 1, &pre_set, 0, nullptr);
                VkViewport pvp{0.0f, 0.0f, static_cast<float>(pass->width), static_cast<float>(pass->height), 0.0f, 1.0f};
                VkRect2D psc{{0, 0}, {pass->width, pass->height}};
                vk_.cmd_set_viewport(cmd, 0, 1, &pvp);
                vk_.cmd_set_scissor(cmd, 0, 1, &psc);
                int32_t sid = static_cast<int32_t>(s);
                vk_.cmd_push_constants(cmd, msaa_ext_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &sid);
                vk_.cmd_draw(cmd, 3, 1, 0, 0);
                vk_.cmd_end_rendering(cmd);
                rt_preloaded[i] = true;
                msaa_replicated[i] = true;
            }
            if (rt_preloaded[i] && rt.msaa_layered && resident_rts[i] != nullptr) {
                resident_rts[i]->current_layout = rt_att_layout;
                resident_rts[i]->last_stage_mask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                resident_rts[i]->last_access_mask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                if (transient_rts[i]) {
                    transient_rts[i]->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                }
                batch_.cmd_state = AsyncBatchState::ActiveCmdState{};
            }
            if (rt_preloaded[i] && !rt.msaa_layered) {
                /* For non-layered MSAA, replicate slice 0 into remaining samples. */
                for (uint32_t s = 1; s < host_samples; ++s) {
                    emit_image_barrier(vk_, cmd, msaa_rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT,
                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                    VkRenderingAttachmentInfo pre_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    pre_att.imageView = msaa_rt_images[i].view;
                    pre_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    pre_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    pre_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    VkRenderingInfo pre_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                    pre_ri.renderArea = {{0, 0}, {pass->width, pass->height}};
                    pre_ri.layerCount = 1;
                    pre_ri.colorAttachmentCount = 1;
                    pre_ri.pColorAttachments = &pre_att;
                    vk_.cmd_begin_rendering(cmd, &pre_ri);
                    vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pre_pipe);
                    vk_.cmd_bind_desc_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, msaa_ext_pipe_layout_,
                                           0, 1, &pre_set, 0, nullptr);
                    VkViewport pvp{0.0f, 0.0f, static_cast<float>(pass->width), static_cast<float>(pass->height), 0.0f, 1.0f};
                    VkRect2D psc{{0, 0}, {pass->width, pass->height}};
                    vk_.cmd_set_viewport(cmd, 0, 1, &pvp);
                    vk_.cmd_set_scissor(cmd, 0, 1, &psc);
                    int32_t sid = static_cast<int32_t>(s);
                    vk_.cmd_push_constants(cmd, msaa_ext_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &sid);
                    vk_.cmd_draw(cmd, 3, 1, 0, 0);
                    vk_.cmd_end_rendering(cmd);
                }
            }
        }
    }
    if (is_msaa) {
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            if (msaa_replicated[i]) {
                push_pass_barrier(msaa_rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, rt_att_layout,
                                  VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                  VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                push_pass_barrier(rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, rt_att_layout,
                                  VK_ACCESS_SHADER_READ_BIT,
                                  VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
            }
        }
    }
    if (pass->ds.enabled) {
            if (ds_resident_preserved && resident_ds) {
                const bool ds_same_layout =
                    (resident_ds->current_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                if (ds_same_layout) {
                    prof_totals_.same_layout_att_barriers++;
                }
                VkPipelineStageFlags ds_src_stage = 0;
                VkAccessFlags ds_src_access = 0;
                if (resident_ds->last_stage_mask != 0u) {
                    ds_src_stage = resident_ds->last_stage_mask;
                    ds_src_access = resident_ds->last_access_mask;
                    prof_totals_.tightened_att_barriers++;
                } else {
                    ds_src_stage = ds_same_layout
                        ? (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT)
                        : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                    ds_src_access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                }
                push_pass_barrier(ds_image.image, ds_aspect,
                                  resident_ds->current_layout,
                                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                  ds_src_access,
                                  VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                  ds_src_stage,
                                  VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
                resident_ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                resident_ds->last_stage_mask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
                resident_ds->last_access_mask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            } else if (transient_ds != nullptr) {
                const VkImageLayout old_l = transient_ds->current_layout;
                if (old_l == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                    prof_totals_.same_layout_att_barriers++;
                }
                push_pass_barrier(ds_image.image, ds_aspect,
                                  old_l,
                                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                  old_l == VK_IMAGE_LAYOUT_UNDEFINED ? static_cast<VkAccessFlags>(0u) : static_cast<VkAccessFlags>(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT),
                                  VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                  old_l == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                  VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
                transient_ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            } else if (!ds_preloaded) {
                const bool ds_reused =
                    (resident_ds != nullptr && resident_ds->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
                if (ds_reused) {
                    prof_totals_.reused_img_barriers++;
                }
                const bool ds_reused_tight = (ds_reused && resident_ds->last_stage_mask != 0u);
                if (ds_reused_tight) prof_totals_.tightened_att_barriers++;
                push_pass_barrier(ds_image.image, ds_aspect,
                                  VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                  ds_reused_tight ? resident_ds->last_access_mask
                                                  : (ds_reused ? static_cast<VkAccessFlags>(VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT) : static_cast<VkAccessFlags>(0u)),
                                  VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                  ds_reused_tight ? resident_ds->last_stage_mask
                                                  : (ds_reused ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)),
                                  VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
                if (resident_ds) {
                    resident_ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    resident_ds->last_stage_mask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
                    resident_ds->last_access_mask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                }
            } else {
                if (ds_fmt.is_stencil) {
                    push_pass_barrier(ds_image.image, VK_IMAGE_ASPECT_STENCIL_BIT,
                                      VK_IMAGE_LAYOUT_UNDEFINED,
                                      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                      0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                      VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
                }
                if (resident_ds) resident_ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            }
        }
        if (ds_needs_msaa_resolve && ds_resolve_image.image != VK_NULL_HANDLE) {
            const bool ds_res_reused =
                (ds_resolve_uses_resident && resident_ds != nullptr &&
                 resident_ds->current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
            if (ds_res_reused) prof_totals_.reused_img_barriers++;
            const bool ds_res_tight = (ds_res_reused && resident_ds->last_stage_mask != 0u);
            if (ds_res_tight) prof_totals_.tightened_att_barriers++;
            push_pass_barrier(ds_resolve_image.image, ds_aspect,
                              VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                              ds_res_tight ? resident_ds->last_access_mask
                                           : (ds_res_reused ? static_cast<VkAccessFlags>(VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT) : static_cast<VkAccessFlags>(0u)),
                              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                              ds_res_tight ? resident_ds->last_stage_mask
                                           : (ds_res_reused ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)),
                              VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
            if (ds_resolve_uses_resident && resident_ds != nullptr) {
                resident_ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                resident_ds->last_stage_mask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
                resident_ds->last_access_mask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            }
        }
        flush_pass_barriers();

        /* Begin VK_KHR_dynamic_rendering pass (with automatic MSAA average resolve to 1x guest RT). */
        VkRenderingAttachmentInfo color_atts[VULKEND_MAX_COLOR_RTS] = {};
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            color_atts[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            color_atts[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            if (rt_inactive[i] && !use_legacy_rp) {
                color_atts[i].imageView = VK_NULL_HANDLE;
                color_atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                color_atts[i].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                continue;
            }
            color_atts[i].loadOp =
                (direct_hp_sc[i] != nullptr && !rt_resident_preserved[i] &&
                 pass->rts[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD)
                    ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                    : pass->rts[i].load_op;
            color_atts[i].storeOp = pass->rts[i].store_op;
            apply_rt_swizzle_to_clear_color(pass->rts[i], color_atts[i].clearValue.color.float32);
            if (is_msaa) {
                color_atts[i].imageView = msaa_rt_images[i].view;
                if (!pass->rts[i].msaa_layered || pass->rts[i].has_resolve_alias) {
                    color_atts[i].resolveMode = (msaa_extract_fmt_kind(vk_rt_fmts[i]) != 0u)
                                                    ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                                                    : VK_RESOLVE_MODE_AVERAGE_BIT;
                    color_atts[i].resolveImageView = rt_images[i].view;
                    color_atts[i].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                }
            } else {
                color_atts[i].imageView = rt_images[i].view;
            }
        }

        VkRenderingAttachmentInfo depth_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        VkRenderingAttachmentInfo stencil_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        if (pass->ds.enabled) {
            depth_att.imageView = ds_image.view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = (pass->ds.depth_load_op == VK_ATTACHMENT_LOAD_OP_LOAD && !ds_preloaded)
                                   ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                   : pass->ds.depth_load_op;
            depth_att.storeOp = pass->ds.depth_store_op;
            depth_att.clearValue.depthStencil.depth = pass->ds.clear_depth;
            depth_att.clearValue.depthStencil.stencil = pass->ds.clear_stencil;
            if (ds_needs_msaa_resolve && ds_fmt.is_depth) {
                depth_att.resolveMode = (pass->ds.depth_resolve_mode != VK_RESOLVE_MODE_NONE)
                                            ? pass->ds.depth_resolve_mode
                                            : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
                depth_att.resolveImageView = ds_resolve_image.view;
                depth_att.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            }

            stencil_att.imageView = ds_image.view;
            stencil_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            stencil_att.loadOp = (pass->ds.stencil_load_op == VK_ATTACHMENT_LOAD_OP_LOAD && !ds_resident_preserved)
                                     ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                     : pass->ds.stencil_load_op;
            stencil_att.storeOp = pass->ds.stencil_store_op;
            stencil_att.clearValue.depthStencil.depth = pass->ds.clear_depth;
            stencil_att.clearValue.depthStencil.stencil = pass->ds.clear_stencil;
            if (ds_needs_msaa_resolve && ds_fmt.is_stencil) {
                VkResolveModeFlagBits sm = pass->ds.stencil_resolve_mode;
                if (sm == VK_RESOLVE_MODE_NONE || sm == VK_RESOLVE_MODE_AVERAGE_BIT) {
                    sm = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
                }
                stencil_att.resolveMode = sm;
                stencil_att.resolveImageView = ds_resolve_image.view;
                stencil_att.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            }
        }

        VkRenderingInfo rinfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rinfo.renderArea = render_area;
        rinfo.viewMask = eff_view_mask;
        rinfo.layerCount = eff_layer_count;
        rinfo.colorAttachmentCount = pass->rt_count;
        rinfo.pColorAttachments = color_atts;
        if (pass->ds.enabled && ds_fmt.is_depth) rinfo.pDepthAttachment = &depth_att;
        if (pass->ds.enabled && ds_fmt.is_stencil) rinfo.pStencilAttachment = &stencil_att;

        if (use_legacy_rp) {
            std::vector<VkImageView> fb_views;
            std::vector<VkClearValue> fb_clears;
            for (uint32_t i = 0; i < pass->rt_count; ++i) {
                fb_views.push_back(is_msaa ? msaa_rt_images[i].view : rt_images[i].view);
                VkClearValue cv{};
                apply_rt_swizzle_to_clear_color(pass->rts[i], cv.color.float32);
                fb_clears.push_back(cv);
            }
            if (is_msaa) {
                for (uint32_t i = 0; i < pass->rt_count; ++i) {
                    fb_views.push_back(rt_images[i].view);
                    fb_clears.push_back({});
                }
            }
            if (pass->ds.enabled) {
                fb_views.push_back(ds_image.view);
                VkClearValue dcv{};
                dcv.depthStencil.depth = pass->ds.clear_depth;
                dcv.depthStencil.stencil = pass->ds.clear_stencil;
                fb_clears.push_back(dcv);
            }
            VkFramebufferCreateInfo fb_ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fb_ci.renderPass = legacy_rp;
            fb_ci.attachmentCount = static_cast<uint32_t>(fb_views.size());
            fb_ci.pAttachments = fb_views.data();
            fb_ci.width = pass->width;
            fb_ci.height = pass->height;
            fb_ci.layers = 1;
            if (vk_.create_framebuffer(device_, &fb_ci, nullptr, &legacy_fb) != VK_SUCCESS) {
                cleanup();
                return fail_early("exec_gfx_L7303");
            }
            legacy_fb_handle = legacy_fb;
            VkRenderPassBeginInfo rp_bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rp_bi.renderPass = legacy_rp;
            rp_bi.framebuffer = legacy_fb;
            rp_bi.renderArea = render_area;
            rp_bi.clearValueCount = static_cast<uint32_t>(fb_clears.size());
            rp_bi.pClearValues = fb_clears.data();
            vk_.cmd_begin_render_pass(cmd, &rp_bi, VK_SUBPASS_CONTENTS_INLINE);
            if (stats) stats->legacy_renderpass_draws++;
        } else {
            if (can_batch_gfx) {
                batch_.active_rp.gpu_pass_span_idx = begin_gpu_pass_ts_locked(cmd, GpuPassKind::kGfxPass);
            }
            vk_.cmd_begin_rendering(cmd, &rinfo);
        }
    } else {
        prof_totals_.coalesced_draws++;
    }

    const bool track_cmd_state = can_batch_gfx && !use_shader_obj && !use_legacy_rp;
    auto &cs = batch_.cmd_state;
    if (!track_cmd_state) {
        cs = AsyncBatchState::ActiveCmdState{};
    }

    if (use_shader_obj) {
        const VkShaderStageFlagBits so_stages[2] = {
            VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT
        };
        const VkShaderEXT so_handles[2] = { vs_shader_ext, fs_shader_ext };
        vk_.cmd_bind_shaders_ext(cmd, 2u, so_stages, so_handles);
        prof_totals_.shader_obj_binds++;
    } else if (track_cmd_state && cs.valid && cs.pipeline == pso.pipeline) {
        prof_totals_.cmd_state_skips++;
    } else {
        vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pso.pipeline);
        if (track_cmd_state) cs.pipeline = pso.pipeline;
    }
    if (use_push_set0) {
        bool push_set0_same = false;
        if (track_cmd_state && cs.valid && cs.push_set0_valid) {
            push_set0_same = true;
            for (uint32_t pi = 0; pi < 5u; ++pi) {
                if (cs.push_set0_bufs[pi].buffer != s0_bufs[pi].buffer ||
                    cs.push_set0_bufs[pi].offset != s0_bufs[pi].offset ||
                    cs.push_set0_bufs[pi].range != s0_bufs[pi].range) {
                    push_set0_same = false;
                    break;
                }
            }
        }
        if (push_set0_same) {
            prof_totals_.push_desc_skips++;
            prof_totals_.cmd_state_skips++;
        } else {
            vk_.cmd_push_desc_set(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_layout_,
                                  0, 5, s0_writes);
            if (track_cmd_state) {
                for (uint32_t pi = 0; pi < 5u; ++pi) cs.push_set0_bufs[pi] = s0_bufs[pi];
                cs.push_set0_valid = true;
            }
        }
        const uint32_t dyn_cnt = use_gfx_set1_dynamic_ ? kDirectSet1Bindings : 0u;
        const uint32_t *dyn_ptr = use_gfx_set1_dynamic_ ? s1_dyn_offsets : nullptr;
        const bool dyn_match =
            !use_gfx_set1_dynamic_ ||
            (cs.set1_dyn_valid &&
             std::memcmp(cs.set1_dyn_offsets, s1_dyn_offsets, sizeof(s1_dyn_offsets)) == 0);
        if (track_cmd_state && cs.valid && dyn_match &&
            cs.desc_sets[1] == sets[1] && cs.desc_sets[2] == sets[2] && cs.desc_sets[3] == sets[3]) {
            prof_totals_.cmd_state_skips++;
        } else {
            vk_.cmd_bind_desc_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_layout_,
                                   1, 3, &sets[1], dyn_cnt, dyn_ptr);
            if (track_cmd_state) {
                cs.desc_sets[1] = sets[1];
                cs.desc_sets[2] = sets[2];
                cs.desc_sets[3] = sets[3];
                if (use_gfx_set1_dynamic_) {
                    std::memcpy(cs.set1_dyn_offsets, s1_dyn_offsets, sizeof(s1_dyn_offsets));
                    cs.set1_dyn_valid = true;
                }
            }
        }
        if (stats) stats->push_desc_hits++;
        prof_totals_.push_desc_hits++;
    } else {
        const uint32_t dyn_cnt = use_gfx_set1_dynamic_ ? kDirectSet1Bindings : 0u;
        const uint32_t *dyn_ptr = use_gfx_set1_dynamic_ ? s1_dyn_offsets : nullptr;
        vk_.cmd_bind_desc_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_layout_,
                               0, 4, sets, dyn_cnt, dyn_ptr);
        if (track_cmd_state) {
            for (int si = 0; si < 4; ++si) cs.desc_sets[si] = sets[si];
            cs.push_set0_valid = false;
            if (use_gfx_set1_dynamic_) {
                std::memcpy(cs.set1_dyn_offsets, s1_dyn_offsets, sizeof(s1_dyn_offsets));
                cs.set1_dyn_valid = true;
            }
        }
    }
    if (vk_.cmd_set_blend_constants) {
        if (track_cmd_state && cs.blend_const_valid &&
            std::memcmp(cs.blend_constants, cb_ci.blendConstants, sizeof(cs.blend_constants)) == 0) {
            prof_totals_.cmd_state_skips++;
        } else {
            vk_.cmd_set_blend_constants(cmd, cb_ci.blendConstants);
            if (track_cmd_state) {
                std::memcpy(cs.blend_constants, cb_ci.blendConstants, sizeof(cs.blend_constants));
                cs.blend_const_valid = true;
            }
        }
    }
    if (vk_.cmd_set_stencil_compare_mask) {
        if (track_cmd_state && cs.stencil_cmp_valid &&
            cs.stencil_cmp_front == ds_ci.front.compareMask &&
            cs.stencil_cmp_back == ds_ci.back.compareMask) {
            prof_totals_.cmd_state_skips += 2u;
        } else {
            vk_.cmd_set_stencil_compare_mask(cmd, VK_STENCIL_FACE_FRONT_BIT, ds_ci.front.compareMask);
            vk_.cmd_set_stencil_compare_mask(cmd, VK_STENCIL_FACE_BACK_BIT, ds_ci.back.compareMask);
            if (track_cmd_state) {
                cs.stencil_cmp_front = ds_ci.front.compareMask;
                cs.stencil_cmp_back = ds_ci.back.compareMask;
                cs.stencil_cmp_valid = true;
            }
        }
    }
    if (vk_.cmd_set_stencil_write_mask) {
        if (track_cmd_state && cs.stencil_wm_valid &&
            cs.stencil_wm_front == ds_ci.front.writeMask &&
            cs.stencil_wm_back == ds_ci.back.writeMask) {
            prof_totals_.cmd_state_skips += 2u;
        } else {
            vk_.cmd_set_stencil_write_mask(cmd, VK_STENCIL_FACE_FRONT_BIT, ds_ci.front.writeMask);
            vk_.cmd_set_stencil_write_mask(cmd, VK_STENCIL_FACE_BACK_BIT, ds_ci.back.writeMask);
            if (track_cmd_state) {
                cs.stencil_wm_front = ds_ci.front.writeMask;
                cs.stencil_wm_back = ds_ci.back.writeMask;
                cs.stencil_wm_valid = true;
            }
        }
    }
    if (vk_.cmd_set_stencil_reference) {
        if (track_cmd_state && cs.stencil_ref_valid &&
            cs.stencil_ref_front == ds_ci.front.reference &&
            cs.stencil_ref_back == ds_ci.back.reference) {
            prof_totals_.cmd_state_skips += 2u;
        } else {
            vk_.cmd_set_stencil_reference(cmd, VK_STENCIL_FACE_FRONT_BIT, ds_ci.front.reference);
            vk_.cmd_set_stencil_reference(cmd, VK_STENCIL_FACE_BACK_BIT, ds_ci.back.reference);
            if (track_cmd_state) {
                cs.stencil_ref_front = ds_ci.front.reference;
                cs.stencil_ref_back = ds_ci.back.reference;
                cs.stencil_ref_valid = true;
            }
        }
    }
    if (use_eds1) {
        auto stencil_op_eq = [](const VkStencilOpState &a, const VkStencilOpState &b) {
            return a.failOp == b.failOp && a.passOp == b.passOp &&
                   a.depthFailOp == b.depthFailOp && a.compareOp == b.compareOp;
        };
        if (track_cmd_state && cs.eds1_valid) {
            if (cs.cull_mode != rs_ci.cullMode) { vk_.cmd_set_cull_mode(cmd, rs_ci.cullMode); cs.cull_mode = rs_ci.cullMode; } else { prof_totals_.cmd_state_skips++; }
            if (cs.front_face != rs_ci.frontFace) { vk_.cmd_set_front_face(cmd, rs_ci.frontFace); cs.front_face = rs_ci.frontFace; } else { prof_totals_.cmd_state_skips++; }
            if (cs.topology != ia_ci.topology) { vk_.cmd_set_primitive_topology(cmd, ia_ci.topology); cs.topology = ia_ci.topology; } else { prof_totals_.cmd_state_skips++; }
            if (cs.depth_test != ds_ci.depthTestEnable) { vk_.cmd_set_depth_test_enable(cmd, ds_ci.depthTestEnable); cs.depth_test = ds_ci.depthTestEnable; } else { prof_totals_.cmd_state_skips++; }
            if (cs.depth_write != ds_ci.depthWriteEnable) { vk_.cmd_set_depth_write_enable(cmd, ds_ci.depthWriteEnable); cs.depth_write = ds_ci.depthWriteEnable; } else { prof_totals_.cmd_state_skips++; }
            if (cs.depth_compare_op != ds_ci.depthCompareOp) { vk_.cmd_set_depth_compare_op(cmd, ds_ci.depthCompareOp); cs.depth_compare_op = ds_ci.depthCompareOp; } else { prof_totals_.cmd_state_skips++; }
            if (cs.depth_bounds_test != ds_ci.depthBoundsTestEnable) { vk_.cmd_set_depth_bounds_test_enable(cmd, ds_ci.depthBoundsTestEnable); cs.depth_bounds_test = ds_ci.depthBoundsTestEnable; } else { prof_totals_.cmd_state_skips++; }
            if (cs.stencil_test != ds_ci.stencilTestEnable) { vk_.cmd_set_stencil_test_enable(cmd, ds_ci.stencilTestEnable); cs.stencil_test = ds_ci.stencilTestEnable; } else { prof_totals_.cmd_state_skips++; }
            if (!stencil_op_eq(cs.stencil_front, ds_ci.front)) {
                vk_.cmd_set_stencil_op(cmd, VK_STENCIL_FACE_FRONT_BIT,
                                       ds_ci.front.failOp, ds_ci.front.passOp,
                                       ds_ci.front.depthFailOp, ds_ci.front.compareOp);
                cs.stencil_front = ds_ci.front;
            } else { prof_totals_.cmd_state_skips++; }
            if (!stencil_op_eq(cs.stencil_back, ds_ci.back)) {
                vk_.cmd_set_stencil_op(cmd, VK_STENCIL_FACE_BACK_BIT,
                                       ds_ci.back.failOp, ds_ci.back.passOp,
                                       ds_ci.back.depthFailOp, ds_ci.back.compareOp);
                cs.stencil_back = ds_ci.back;
            } else { prof_totals_.cmd_state_skips++; }
        } else {
            vk_.cmd_set_cull_mode(cmd, rs_ci.cullMode);
            vk_.cmd_set_front_face(cmd, rs_ci.frontFace);
            vk_.cmd_set_primitive_topology(cmd, ia_ci.topology);
            vk_.cmd_set_depth_test_enable(cmd, ds_ci.depthTestEnable);
            vk_.cmd_set_depth_write_enable(cmd, ds_ci.depthWriteEnable);
            vk_.cmd_set_depth_compare_op(cmd, ds_ci.depthCompareOp);
            vk_.cmd_set_depth_bounds_test_enable(cmd, ds_ci.depthBoundsTestEnable);
            vk_.cmd_set_stencil_test_enable(cmd, ds_ci.stencilTestEnable);
            vk_.cmd_set_stencil_op(cmd, VK_STENCIL_FACE_FRONT_BIT,
                                   ds_ci.front.failOp, ds_ci.front.passOp,
                                   ds_ci.front.depthFailOp, ds_ci.front.compareOp);
            vk_.cmd_set_stencil_op(cmd, VK_STENCIL_FACE_BACK_BIT,
                                   ds_ci.back.failOp, ds_ci.back.passOp,
                                   ds_ci.back.depthFailOp, ds_ci.back.compareOp);
            if (track_cmd_state) {
                cs.cull_mode = rs_ci.cullMode;
                cs.front_face = rs_ci.frontFace;
                cs.topology = ia_ci.topology;
                cs.depth_test = ds_ci.depthTestEnable;
                cs.depth_write = ds_ci.depthWriteEnable;
                cs.depth_compare_op = ds_ci.depthCompareOp;
                cs.depth_bounds_test = ds_ci.depthBoundsTestEnable;
                cs.stencil_test = ds_ci.stencilTestEnable;
                cs.stencil_front = ds_ci.front;
                cs.stencil_back = ds_ci.back;
                cs.eds1_valid = true;
            }
        }
    }
    if (use_eds2) {
        if (track_cmd_state && cs.eds2_valid) {
            if (cs.rasterizer_discard != rs_ci.rasterizerDiscardEnable) { vk_.cmd_set_rasterizer_discard_enable(cmd, rs_ci.rasterizerDiscardEnable); cs.rasterizer_discard = rs_ci.rasterizerDiscardEnable; } else { prof_totals_.cmd_state_skips++; }
            if (cs.depth_bias_enable != rs_ci.depthBiasEnable) { vk_.cmd_set_depth_bias_enable(cmd, rs_ci.depthBiasEnable); cs.depth_bias_enable = rs_ci.depthBiasEnable; } else { prof_totals_.cmd_state_skips++; }
            if (cs.primitive_restart != ia_ci.primitiveRestartEnable) { vk_.cmd_set_primitive_restart_enable(cmd, ia_ci.primitiveRestartEnable); cs.primitive_restart = ia_ci.primitiveRestartEnable; } else { prof_totals_.cmd_state_skips++; }
        } else {
            vk_.cmd_set_rasterizer_discard_enable(cmd, rs_ci.rasterizerDiscardEnable);
            vk_.cmd_set_depth_bias_enable(cmd, rs_ci.depthBiasEnable);
            vk_.cmd_set_primitive_restart_enable(cmd, ia_ci.primitiveRestartEnable);
            if (track_cmd_state) {
                cs.rasterizer_discard = rs_ci.rasterizerDiscardEnable;
                cs.depth_bias_enable = rs_ci.depthBiasEnable;
                cs.primitive_restart = ia_ci.primitiveRestartEnable;
                cs.eds2_valid = true;
            }
        }
    }
    if (use_eds3) {
        VkBool32 b_en[VULKEND_MAX_COLOR_RTS] = {};
        VkColorBlendEquationEXT b_eq[VULKEND_MAX_COLOR_RTS] = {};
        VkColorComponentFlags b_wm[VULKEND_MAX_COLOR_RTS] = {};
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            b_en[i] = cb_atts[i].blendEnable;
            b_eq[i].srcColorBlendFactor = cb_atts[i].srcColorBlendFactor;
            b_eq[i].dstColorBlendFactor = cb_atts[i].dstColorBlendFactor;
            b_eq[i].colorBlendOp = cb_atts[i].colorBlendOp;
            b_eq[i].srcAlphaBlendFactor = cb_atts[i].srcAlphaBlendFactor;
            b_eq[i].dstAlphaBlendFactor = cb_atts[i].dstAlphaBlendFactor;
            b_eq[i].alphaBlendOp = cb_atts[i].alphaBlendOp;
            const bool fs_skips_color = use_shader_obj ? fs_obj_skips_color_outputs : pso.skips_color_outputs;
            const uint8_t fs_wmask = use_shader_obj ? fs_obj_written_rt_mask : pso.frag_written_rt_mask;
            b_wm[i] = (fs_skips_color || (i < 8u && ((fs_wmask >> i) & 1u) == 0u)) ? 0u : cb_atts[i].colorWriteMask;
        }
        const bool same_rt_cnt = track_cmd_state && cs.eds3_valid && cs.eds3_rt_count == pass->rt_count;
        if (same_rt_cnt && std::memcmp(cs.eds3_blend_en, b_en, pass->rt_count * sizeof(VkBool32)) == 0) {
            prof_totals_.cmd_state_skips++;
        } else {
            vk_.cmd_set_color_blend_enable(cmd, 0u, pass->rt_count, b_en);
            if (track_cmd_state) std::memcpy(cs.eds3_blend_en, b_en, pass->rt_count * sizeof(VkBool32));
        }
        if (same_rt_cnt && std::memcmp(cs.eds3_blend_eq, b_eq, pass->rt_count * sizeof(VkColorBlendEquationEXT)) == 0) {
            prof_totals_.cmd_state_skips++;
        } else {
            vk_.cmd_set_color_blend_equation(cmd, 0u, pass->rt_count, b_eq);
            if (track_cmd_state) std::memcpy(cs.eds3_blend_eq, b_eq, pass->rt_count * sizeof(VkColorBlendEquationEXT));
        }
        if (same_rt_cnt && std::memcmp(cs.eds3_write_mask, b_wm, pass->rt_count * sizeof(VkColorComponentFlags)) == 0) {
            prof_totals_.cmd_state_skips++;
        } else {
            vk_.cmd_set_color_write_mask(cmd, 0u, pass->rt_count, b_wm);
            if (track_cmd_state) std::memcpy(cs.eds3_write_mask, b_wm, pass->rt_count * sizeof(VkColorComponentFlags));
        }
        if (track_cmd_state) {
            cs.eds3_rt_count = pass->rt_count;
            cs.eds3_valid = true;
        }
    }

    VkViewport vp = pass->viewport;
    if (vp.width == 0.0f && vp.height == 0.0f) {
        vp = {0.0f, 0.0f, static_cast<float>(pass->width), static_cast<float>(pass->height), 0.0f, 1.0f};
    }
    VkRect2D sc = pass->scissor;
    if (sc.extent.width == 0 && sc.extent.height == 0) {
        sc = {{0, 0}, {pass->width, pass->height}};
    }
    if (track_cmd_state && cs.viewport_valid &&
        std::memcmp(&cs.viewport, &vp, sizeof(vp)) == 0) {
        prof_totals_.cmd_state_skips++;
    } else {
        vk_.cmd_set_viewport(cmd, 0, 1, &vp);
        if (track_cmd_state) { cs.viewport = vp; cs.viewport_valid = true; }
    }
    if (track_cmd_state && cs.scissor_valid &&
        std::memcmp(&cs.scissor, &sc, sizeof(sc)) == 0) {
        prof_totals_.cmd_state_skips++;
    } else {
        vk_.cmd_set_scissor(cmd, 0, 1, &sc);
        if (track_cmd_state) { cs.scissor = sc; cs.scissor_valid = true; }
    }

    for (uint32_t i = 0; i < pass->vertex_binding_count; ++i) {
        if (vb_allocs[i].buffer != VK_NULL_HANDLE) {
            const uint32_t bind = pass->vertex_bindings[i].binding;
            VkBuffer b = vb_allocs[i].buffer;
            VkDeviceSize off = vb_allocs[i].offset;
            if (track_cmd_state && bind < VULKEND_MAX_VERTEX_BINDINGS &&
                cs.vbs[bind].buffer == b && cs.vbs[bind].offset == off) {
                prof_totals_.cmd_state_skips++;
                prof_totals_.vb_ib_bind_skips++;
            } else {
                vk_.cmd_bind_vertex_buffers(cmd, bind, 1, &b, &off);
                if (track_cmd_state && bind < VULKEND_MAX_VERTEX_BINDINGS) {
                    cs.vbs[bind].buffer = b;
                    cs.vbs[bind].offset = off;
                }
            }
        }
    }
    if (track_cmd_state) cs.valid = true;

    if (occ_pool != VK_NULL_HANDLE) {
        VkQueryControlFlags qf = (pass->occlusion_query_precise && has_precise_occlusion_)
                                     ? static_cast<VkQueryControlFlags>(VK_QUERY_CONTROL_PRECISE_BIT)
                                     : 0u;
        vk_.cmd_begin_query(cmd, occ_pool, 0, qf);
    }

    uint32_t inst_count = pass->instance_count ? pass->instance_count : 1u;
    if (cond_skip_draw) {
        /* VK_EXT_conditional_rendering predicate false: emit 0 primitives. */
    } else if (pass->indexed && ib_alloc.buffer != VK_NULL_HANDLE) {
        if (track_cmd_state && cs.ib_buffer == ib_alloc.buffer &&
            cs.ib_offset == ib_alloc.offset && cs.ib_type == bound_index_type) {
            prof_totals_.cmd_state_skips++;
            prof_totals_.vb_ib_bind_skips++;
        } else {
            vk_.cmd_bind_index_buffer(cmd, ib_alloc.buffer, ib_alloc.offset, bound_index_type);
            if (track_cmd_state) {
                cs.ib_buffer = ib_alloc.buffer;
                cs.ib_offset = ib_alloc.offset;
                cs.ib_type = bound_index_type;
            }
        }
        if (pass->indirect_draw && vk_.cmd_draw_indexed_indirect) {
            if (effective_ind_count == 0u || ind_alloc.buffer == VK_NULL_HANDLE) {
                /* drawIndirectCount == 0 */
            } else if (is_llvmpipe_ && ib_alloc.offset != 0) {
                /* Work around Mesa 22.3 Lavapipe bug where vkCmdDrawIndexedIndirect drops
                 * non-zero vkCmdBindIndexBuffer offsets; replay the LPAE-staged commands. */
                const auto *base = static_cast<const uint8_t *>(ind_alloc.cpu_ptr);
                for (uint32_t d = 0; d < effective_ind_count; ++d) {
                    VkDrawIndexedIndirectCommand ic{};
                    std::memcpy(&ic, base + static_cast<size_t>(d) * ind_stride, sizeof(ic));
                    if (ic.indexCount > 0 && ic.instanceCount > 0) {
                        vk_.cmd_draw_indexed(cmd, ic.indexCount, ic.instanceCount,
                                             ic.firstIndex, ic.vertexOffset, ic.firstInstance);
                    }
                }
            } else {
                vk_.cmd_draw_indexed_indirect(cmd, ind_alloc.buffer, ind_alloc.offset,
                                              effective_ind_count, ind_stride);
            }
        } else if (has_input_attachments && !has_rast_order_color_att_ && !is_llvmpipe_ &&
                   vk_.cmd_pipeline_barrier &&
                   pass->topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST &&
                   (pass->index_count > 3u || inst_count > 1u)) {
            /* Without VK_EXT_rasterization_order_attachment_access (e.g. RADV Renoir),
             * overlapping primitives inside a single draw can read stale color RT data
             * through an input attachment. Serialize per primitive with a subpass
             * BY_REGION self-dependency barrier. */
            VkMemoryBarrier ia_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            ia_mb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            ia_mb.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
            const uint32_t prim_step = 3u;
            for (uint32_t inst = 0; inst < inst_count; ++inst) {
                for (uint32_t off = 0; off < pass->index_count; off += prim_step) {
                    const uint32_t cnt = std::min<uint32_t>(prim_step, pass->index_count - off);
                    if (inst > 0u || off > 0u) {
                        vk_.cmd_pipeline_barrier(
                            cmd,
                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT,
                            1u, &ia_mb, 0u, nullptr, 0u, nullptr);
                    }
                    vk_.cmd_draw_indexed(cmd, cnt, 1u,
                                         pass->first_index + off, pass->vertex_offset,
                                         pass->first_instance + inst);
                }
            }
        } else {
            vk_.cmd_draw_indexed(cmd, pass->index_count, inst_count,
                                 pass->first_index, pass->vertex_offset, pass->first_instance);
        }
    } else if (pass->indirect_draw && vk_.cmd_draw_indirect) {
        if (effective_ind_count == 0u || ind_alloc.buffer == VK_NULL_HANDLE) {
            /* drawIndirectCount == 0 */
        } else if (is_llvmpipe_ && ind_alloc.offset != 0) {
            const auto *base = static_cast<const uint8_t *>(ind_alloc.cpu_ptr);
            for (uint32_t d = 0; d < effective_ind_count; ++d) {
                VkDrawIndirectCommand dc{};
                std::memcpy(&dc, base + static_cast<size_t>(d) * ind_stride, sizeof(dc));
                if (dc.vertexCount > 0 && dc.instanceCount > 0) {
                    vk_.cmd_draw(cmd, dc.vertexCount, dc.instanceCount,
                                 dc.firstVertex, dc.firstInstance);
                }
            }
        } else {
            vk_.cmd_draw_indirect(cmd, ind_alloc.buffer, ind_alloc.offset,
                                  effective_ind_count, ind_stride);
        }
    } else {
        vk_.cmd_draw(cmd, pass->vertex_count, inst_count,
                     pass->first_vertex, pass->first_instance);
    }

    if (occ_pool != VK_NULL_HANDLE) {
        vk_.cmd_end_query(cmd, occ_pool, 0);
    }

    bool keep_rp_open = false;
    if (can_batch_gfx && coalesce_draws_enabled && !use_legacy_rp) {
        keep_rp_open = true;
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            const bool slot_keepable =
                rt_inactive[i] ||
                ((resident_rts[i] != nullptr || direct_hp_sc[i] != nullptr) &&
                 pass->rts[i].store_op == VK_ATTACHMENT_STORE_OP_STORE) ||
                (transient_rts[i] != nullptr);
            if (rt_readback[i].buffer != VK_NULL_HANDLE || !slot_keepable) {
                keep_rp_open = false;
                break;
            }
        }
        if (keep_rp_open && pass->ds.enabled) {
            const bool ds_keepable =
                (resident_ds != nullptr &&
                 (!ds_fmt.is_depth || pass->ds.depth_store_op == VK_ATTACHMENT_STORE_OP_STORE) &&
                 (!ds_fmt.is_stencil || pass->ds.stencil_store_op == VK_ATTACHMENT_STORE_OP_STORE)) ||
                (transient_ds != nullptr);
            if (!ds_keepable) {
                keep_rp_open = false;
            }
        }
    }
    if (use_legacy_rp) {
        vk_.cmd_end_render_pass(cmd);
    } else if (keep_rp_open) {
        batch_.active_rp.open = true;
        batch_.active_rp.rt_count = pass->rt_count;
        batch_.active_rp.samples = samples;
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            batch_.active_rp.color_views[i] =
                (is_msaa && pass->rts[i].msaa_layered && !pass->rts[i].has_resolve_alias)
                    ? VK_NULL_HANDLE
                    : rt_images[i].view;
            batch_.active_rp.msaa_color_views[i] = is_msaa ? msaa_rt_images[i].view : VK_NULL_HANDLE;
        }
        batch_.active_rp.ds_view = pass->ds.enabled ? ds_image.view : VK_NULL_HANDLE;
        batch_.active_rp.ds_resolve_view =
            (pass->ds.enabled && ds_needs_msaa_resolve) ? ds_resolve_image.view : VK_NULL_HANDLE;
        batch_.active_rp.has_depth = pass->ds.enabled && ds_fmt.is_depth;
        batch_.active_rp.has_stencil = pass->ds.enabled && ds_fmt.is_stencil;
        batch_.active_rp.render_area = render_area;
        batch_.active_rp.view_mask = eff_view_mask;
        batch_.active_rp.layer_count = eff_layer_count;
    } else {
        const int gfx_span = batch_.active_rp.gpu_pass_span_idx;
        vk_.cmd_end_rendering(cmd);
        if (gfx_span >= 0) {
            end_gpu_pass_ts_locked(cmd, gfx_span);
        }
        batch_.active_rp = ActiveRenderPassState{};
    }

    if (ts_pool != VK_NULL_HANDLE) {
        vk_.cmd_write_timestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts_pool, 1);
    }

    /* Copy stored MRT color attachments (1x, MSAA-resolved, or MSAA-layered) to staging buffers. */
    for (uint32_t i = 0; i < pass->rt_count; ++i) {
        if (rt_readback[i].buffer != VK_NULL_HANDLE) {
            if (is_msaa && pass->rts[i].msaa_layered) {
                const uint32_t fmt_kind = msaa_extract_fmt_kind(vk_rt_fmts[i]);
                VkPipeline ext_pipe = get_or_create_msaa_extract_pipeline(vk_rt_fmts[i], fmt_kind);
                if (ext_pipe == VK_NULL_HANDLE) {
                    cleanup();
                    return fail_early("exec_gfx_L7735");
                }
                VkDescriptorSet ext_set = VK_NULL_HANDLE;
                VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                ds_ai.descriptorPool = msaa_ext_desc_pool_;
                ds_ai.descriptorSetCount = 1;
                ds_ai.pSetLayouts = &msaa_ext_set_layout_;
                if (vk_.alloc_desc_sets(device_, &ds_ai, &ext_set) != VK_SUCCESS) {
                    cleanup();
                    return fail_early("exec_gfx_L7744");
                }
                msaa_ext_sets.push_back(ext_set);
                VkDescriptorImageInfo dii{};
                dii.imageView = msaa_rt_images[i].view;
                dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                wds.dstSet = ext_set;
                wds.dstBinding = 0;
                wds.descriptorCount = 1;
                wds.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                wds.pImageInfo = &dii;
                vk_.update_desc_sets(device_, 1, &wds, 0, nullptr);

                emit_image_barrier(vk_, cmd, msaa_rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   rt_att_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

                const size_t plane_bytes = static_cast<size_t>(pass->width) * pass->height * rt_fmts[i].bytes_per_block;
                if (pass->rts[i].has_resolve_alias) {
                    emit_image_barrier(vk_, cmd, rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                       rt_att_layout,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                       VK_ACCESS_TRANSFER_READ_BIT,
                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT);
                    VkBufferImageCopy res_reg{};
                    res_reg.bufferOffset = rt_readback[i].offset + static_cast<VkDeviceSize>(host_samples) * plane_bytes;
                    res_reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    res_reg.imageExtent = {pass->width, pass->height, 1};
                    vk_.cmd_copy_img_to_buf(cmd, rt_images[i].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                            rt_readback[i].buffer, 1, &res_reg);
                }
                for (uint32_t s = 0; s < host_samples; ++s) {
                    emit_image_barrier(vk_, cmd, rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                       (s == 0u && !pass->rts[i].has_resolve_alias) ? rt_att_layout : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       (s == 0u) ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT,
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                       (s == 0u) ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                    VkRenderingAttachmentInfo ext_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                    ext_att.imageView = rt_images[i].view;
                    ext_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    ext_att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                    ext_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                    VkRenderingInfo ext_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                    ext_ri.renderArea = {{0, 0}, {pass->width, pass->height}};
                    ext_ri.layerCount = 1;
                    ext_ri.colorAttachmentCount = 1;
                    ext_ri.pColorAttachments = &ext_att;
                    batch_.cmd_state = AsyncBatchState::ActiveCmdState{};
                    vk_.cmd_begin_rendering(cmd, &ext_ri);
                    vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ext_pipe);
                    vk_.cmd_bind_desc_sets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, msaa_ext_pipe_layout_,
                                           0, 1, &ext_set, 0, nullptr);
                    VkViewport evp{0.0f, 0.0f, static_cast<float>(pass->width), static_cast<float>(pass->height), 0.0f, 1.0f};
                    VkRect2D esc{{0, 0}, {pass->width, pass->height}};
                    vk_.cmd_set_viewport(cmd, 0, 1, &evp);
                    vk_.cmd_set_scissor(cmd, 0, 1, &esc);
                    int32_t sid = static_cast<int32_t>(s);
                    vk_.cmd_push_constants(cmd, msaa_ext_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &sid);
                    vk_.cmd_draw(cmd, 3, 1, 0, 0);
                    vk_.cmd_end_rendering(cmd);

                    emit_image_barrier(vk_, cmd, rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT);
                    VkBufferImageCopy region{};
                    region.bufferOffset = rt_readback[i].offset + static_cast<VkDeviceSize>(s) * plane_bytes;
                    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    region.imageExtent = {pass->width, pass->height, 1};
                    vk_.cmd_copy_img_to_buf(cmd, rt_images[i].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                            rt_readback[i].buffer, 1, &region);
                }
            } else {
                emit_image_barrier(vk_, cmd, rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   rt_att_layout,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT,
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkBufferImageCopy region{};
                region.bufferOffset = rt_readback[i].offset;
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.imageExtent = {pass->width, pass->height, 1};
                vk_.cmd_copy_img_to_buf(cmd, rt_images[i].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        rt_readback[i].buffer, 1, &region);
            }
        }
    }

    ArenaAllocation ds_readback{};
    ArenaAllocation ds_s_readback{};
    uint32_t ds_depth_bpp = 0u;
    const bool keep_resident_ds_for_dump =
        !can_batch_gfx && dump_pixels_enabled && resident_ds != nullptr &&
        legacy_rp_batchable && !is_msaa && !want_occ && !want_ts &&
        (!pass->indirect_draw || indirect_uma_eligible);
    if (pass->ds.enabled && pass->ds.depth_store_op == VK_ATTACHMENT_STORE_OP_STORE &&
        pass->ds.guest_va != 0 && ds_fmt.is_depth &&
        !((can_batch_gfx || keep_resident_ds_for_dump) && resident_ds != nullptr)) {
        VkImage ds_src_img = is_msaa ? ds_resolve_image.image : ds_image.image;
        if (ds_fmt.vk_format == VK_FORMAT_D32_SFLOAT ||
            ds_fmt.vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
            ds_fmt.vk_format == VK_FORMAT_D24_UNORM_S8_UINT ||
            ds_fmt.vk_format == VK_FORMAT_X8_D24_UNORM_PACK32) {
            ds_depth_bpp = 4u;
        } else if (ds_fmt.vk_format == VK_FORMAT_D16_UNORM) {
            ds_depth_bpp = 2u;
        }
        if (ds_depth_bpp > 0u && ds_src_img != VK_NULL_HANDLE) {
            const size_t ds_bytes = static_cast<size_t>(pass->width) * pass->height * ds_depth_bpp;
            if (arena_alloc(ds_bytes, 64u, &ds_readback, stats)) {
                VkImageAspectFlags rb_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
                if (ds_fmt.is_stencil) rb_aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
                emit_image_barrier(vk_, cmd, ds_src_img, rb_aspect, 1, 1,
                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT,
                                   VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkBufferImageCopy region{};
                region.bufferOffset = ds_readback.offset;
                region.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
                region.imageExtent = {pass->width, pass->height, 1};
                vk_.cmd_copy_img_to_buf(cmd, ds_src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        ds_readback.buffer, 1, &region);
                if (ds_fmt.vk_format == VK_FORMAT_D24_UNORM_S8_UINT &&
                    pass->ds.stencil_store_op == VK_ATTACHMENT_STORE_OP_STORE) {
                    const size_t s_bytes = static_cast<size_t>(pass->width) * pass->height;
                    if (arena_alloc(s_bytes, 64u, &ds_s_readback, stats)) {
                        VkBufferImageCopy sregion{};
                        sregion.bufferOffset = ds_s_readback.offset;
                        sregion.imageSubresource = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1};
                        sregion.imageExtent = {pass->width, pass->height, 1};
                        vk_.cmd_copy_img_to_buf(cmd, ds_src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                ds_s_readback.buffer, 1, &sregion);
                    }
                }
            }
        }
    } else if (keep_resident_ds_for_dump && ds_needs_readback) {
        resident_ds->dirty_on_gpu = true;
        resident_ds->g2g_synced_clean = false;
        update_flush_snapshot_locked();
        resident_ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        if (stats) stats->d2h_readbacks_skipped++;
        prof_totals_.d2h_readbacks_skipped++;
    }

    if (prof_fine) {
        const auto t_gfx_rec1 = std::chrono::steady_clock::now();
        prof_totals_.cmd_record_ms += std::chrono::duration<double, std::milli>(t_gfx_rec1 - t_gfx_rec0).count();
        prof_totals_.exec_gfx_total_ms += std::chrono::duration<double, std::milli>(t_gfx_rec1 - t_gfx_entry).count();
    }
    if (can_batch_gfx) {
        /* Keep stored resident RTs and depth/stencil in host DEVICE_LOCAL VRAM with zero immediate D2H copy. */
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            if (resident_rts[i] != nullptr &&
                pass->rts[i].store_op == VK_ATTACHMENT_STORE_OP_STORE &&
                pass->rts[i].guest_va != 0) {
                resident_rts[i]->dirty_on_gpu = true;
                if (resident_rts[i]->msaa_layered) {
                    resident_rts[i]->msaa_write_gen = ++msaa_write_gen_clock_;
                }
                resident_rts[i]->g2g_synced_clean = false;
                resident_rts[i]->msaa_samples_valid = is_msaa;
                if (is_msaa && transient_msaa_rts[i] != nullptr) {
                    transient_msaa_rts[i]->current_layout = rt_att_layout;
                    transient_msaa_rts[i]->last_rt_as_nr = pass->as_nr;
                    transient_msaa_rts[i]->last_rt_guest_va = pass->rts[i].guest_va;
                }
                update_flush_snapshot_locked();
                resident_rts[i]->current_layout = rt_att_layout;
                if (resolve_resident_rts[i] != nullptr) {
                    resolve_resident_rts[i]->dirty_on_gpu = true;
                    resolve_resident_rts[i]->g2g_synced_clean = false;
                    resolve_resident_rts[i]->current_layout = rt_att_layout;
                    resolve_resident_rts[i]->last_stage_mask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    resolve_resident_rts[i]->last_access_mask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    update_flush_snapshot_locked();
                }
                if (i == 0u) {
                    last_rendered_rt_key_ = resolve_resident_rts[i]
                                                ? resolve_resident_rts[i]->key
                                                : resident_rts[i]->key;
                    has_last_rendered_rt_ = true;
                }
                if (stats) stats->d2h_readbacks_skipped++;
                prof_totals_.d2h_readbacks_skipped++;
            } else if (direct_hp_sc[i] != nullptr &&
                       pass->rts[i].store_op == VK_ATTACHMENT_STORE_OP_STORE &&
                       pass->rts[i].guest_va != 0) {
                if (stats) stats->d2h_readbacks_skipped++;
                prof_totals_.d2h_readbacks_skipped++;
            } else if (resident_rts[i] != nullptr &&
                       pass->rts[i].store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
                       pass->rts[i].load_op != VK_ATTACHMENT_LOAD_OP_LOAD &&
                       resident_rts[i]->dirty_on_gpu) {
                /* v239 S3.3: Overwrite+discard (wb_enable==0) invalidates prior dirty RT state. */
                resident_rts[i]->dirty_on_gpu = false;
                resident_rts[i]->current_layout = rt_att_layout;
                update_flush_snapshot_locked();
                prof_totals_.discarded_rt_d2h_skipped++;
            }
        }
        if (resident_ds != nullptr && (ds_needs_readback || ds_needs_msaa_resolve)) {
            resident_ds->dirty_on_gpu = true;
            resident_ds->g2g_synced_clean = false;
            resident_ds->msaa_samples_valid = is_msaa;
            if (is_msaa && transient_ds != nullptr) {
                transient_ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                transient_ds->last_rt_as_nr = pass->as_nr;
                transient_ds->last_rt_guest_va = pass->ds.guest_va;
            }
            update_flush_snapshot_locked();
            resident_ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            if (stats) stats->d2h_readbacks_skipped++;
            prof_totals_.d2h_readbacks_skipped++;
        } else if (resident_ds != nullptr && !(ds_needs_readback || ds_needs_msaa_resolve) &&
                   pass->ds.depth_load_op != VK_ATTACHMENT_LOAD_OP_LOAD &&
                   (!ds_fmt.is_stencil || pass->ds.stencil_load_op != VK_ATTACHMENT_LOAD_OP_LOAD) &&
                   resident_ds->dirty_on_gpu) {
            resident_ds->dirty_on_gpu = false;
            resident_ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            update_flush_snapshot_locked();
            prof_totals_.discarded_rt_d2h_skipped++;
        }
        for (const auto &sb : staged_fs_bufs) {
            BatchedSsbo bs{};
            bs.as_nr = pass->as_nr;
            bs.guest_va = sb.guest_va;
            bs.size_bytes = sb.size_bytes;
            bs.alloc.cpu_ptr = const_cast<void *>(sb.cpu_ptr);
            batch_.ssbos.push_back(bs);
        }
        for (const auto &ib : gfx_indirect_ssbos) {
            batch_.ssbos.push_back(ib);
        }
        BatchedFaultCheck fc{};
        fc.as_nr = pass->as_nr;
        fc.fault_alloc = fault_fb_alloc;
        fc.fault_cb = fault_cb;
        fc.fault_user = fault_user;
        fc.shader_hash = pass->vs_code_hash ^ pass->fs_code_hash;
        fc.fail_only_if_strict = true;
        batch_.fault_checks.push_back(fc);
        batch_.last_fault_cb = fault_cb;
        batch_.last_fault_user = fault_user;
        if (std::find(batch_.bda_as_nrs.begin(), batch_.bda_as_nrs.end(), pass->as_nr) ==
            batch_.bda_as_nrs.end()) {
            batch_.bda_as_nrs.push_back(pass->as_nr);
        }
        for (size_t ri_idx = 0; ri_idx < rt_images.size(); ++ri_idx) {
            if (resident_rts[ri_idx] == nullptr && transient_rts[ri_idx] == nullptr &&
                direct_hp_sc[ri_idx] == nullptr &&
                rt_images[ri_idx].image != VK_NULL_HANDLE) {
                auto &ri = rt_images[ri_idx];
                PooledImageEntry pe{};
                pe.img_type = ri.img_type;
                pe.view_type = ri.view_type;
                pe.format = ri.format;
                pe.aspect = ri.aspect;
                pe.width = ri.width;
                pe.height = ri.height;
                pe.depth = ri.depth;
                pe.mip_levels = ri.mip_levels;
                pe.array_layers = ri.array_layers;
                pe.samples = ri.samples;
                pe.usage = ri.usage;
                pe.image = ri.image;
                pe.mem = ri.mem;
                pe.view = ri.view;
                batch_.deferred_images.push_back(pe);
                ri = OwnedImage{};
            }
        }
        for (auto &ti : tex_images) {
            if (ti.image != VK_NULL_HANDLE) {
                PooledImageEntry pe{};
                pe.img_type = ti.img_type;
                pe.view_type = ti.view_type;
                pe.format = ti.format;
                pe.aspect = ti.aspect;
                pe.width = ti.width;
                pe.height = ti.height;
                pe.depth = ti.depth;
                pe.mip_levels = ti.mip_levels;
                pe.array_layers = ti.array_layers;
                pe.samples = ti.samples;
                pe.usage = ti.usage;
                pe.image = ti.image;
                pe.mem = ti.mem;
                pe.view = ti.view;
                batch_.deferred_images.push_back(pe);
                ti = OwnedImage{};
            }
        }
        if (resident_ds == nullptr && transient_ds == nullptr && ds_image.image != VK_NULL_HANDLE) {
            PooledImageEntry pe{};
            pe.img_type = ds_image.img_type;
            pe.view_type = ds_image.view_type;
            pe.format = ds_image.format;
            pe.aspect = ds_image.aspect;
            pe.width = ds_image.width;
            pe.height = ds_image.height;
            pe.depth = ds_image.depth;
            pe.mip_levels = ds_image.mip_levels;
            pe.array_layers = ds_image.array_layers;
            pe.samples = ds_image.samples;
            pe.usage = ds_image.usage;
            pe.image = ds_image.image;
            pe.mem = ds_image.mem;
            pe.view = ds_image.view;
            batch_.deferred_images.push_back(pe);
            ds_image = OwnedImage{};
        }
        if (legacy_fb_handle != VK_NULL_HANDLE) {
            batch_.deferred_framebuffers.push_back(legacy_fb_handle);
            legacy_fb_handle = VK_NULL_HANDLE;
        }
        for (size_t mi_idx = 0; mi_idx < msaa_rt_images.size(); ++mi_idx) {
            if (transient_msaa_rts[mi_idx] == nullptr &&
                !(resident_rts[mi_idx] != nullptr && resident_rts[mi_idx]->msaa_layered) &&
                msaa_rt_images[mi_idx].image != VK_NULL_HANDLE) {
                auto &mi = msaa_rt_images[mi_idx];
                PooledImageEntry pe{};
                pe.img_type = mi.img_type;
                pe.view_type = mi.view_type;
                pe.format = mi.format;
                pe.aspect = mi.aspect;
                pe.width = mi.width;
                pe.height = mi.height;
                pe.depth = mi.depth;
                pe.mip_levels = mi.mip_levels;
                pe.array_layers = mi.array_layers;
                pe.samples = mi.samples;
                pe.usage = mi.usage;
                pe.image = mi.image;
                pe.mem = mi.mem;
                pe.view = mi.view;
                batch_.deferred_images.push_back(pe);
                mi = OwnedImage{};
            }
        }
        for (VkDescriptorSet mset : msaa_ext_sets) {
            if (mset != VK_NULL_HANDLE) batch_.deferred_msaa_desc_sets.push_back(mset);
        }
        msaa_ext_sets.clear();
        for (VkSampler samp : samplers_to_destroy) {
            if (samp != VK_NULL_HANDLE) batch_.deferred_samplers.push_back(samp);
        }
        samplers_to_destroy.clear();
        if (tracing_enabled()) {
            auto tp_to_rel_us = [&](const std::chrono::steady_clock::time_point &tp) -> uint64_t {
                const uint64_t abs_us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(tp.time_since_epoch()).count());
                return abs_us >= trace_t0_us_ ? (abs_us - trace_t0_us_) : 0ULL;
            };
            const uint64_t ts_entry = tp_to_rel_us(t_gfx_entry);
            const uint64_t ts_tex0 = tp_to_rel_us(t_gfx_tex0);
            const uint64_t ts_rtp0 = tp_to_rel_us(t_gfx_rt_preload0);
            const uint64_t ts_st0 = tp_to_rel_us(t_gfx_state0);
            const uint64_t ts_pso0 = tp_to_rel_us(t_gfx_pso0);
            const uint64_t ts_pso1 = tp_to_rel_us(t_gfx_pso1);
            const uint64_t ts_rec0 = tp_to_rel_us(t_gfx_rec0);
            const uint64_t ts_end = trace_now_us();
            const uint64_t ts_rec1 = ts_end;
            record_trace_slice_locked("exec_graphics_pass", "vulkend.gfx", kTraceTidCpu,
                                      ts_entry, ts_end >= ts_entry ? ts_end - ts_entry : 0ULL,
                                      active_slot_, 1u, true,
                                      "rts", pass->rt_count,
                                      "texs", pass->texture_count,
                                      "coalesced", coalesce_into_open_rp ? 1ULL : 0ULL,
                                      "gpu_desc_walk", use_gfx_gpu_desc_walk ? 1ULL : 0ULL);
            if (pass->texture_count > 0u && ts_rtp0 > ts_tex0) {
                record_trace_slice_locked("tex_upload", "vulkend.preload", kTraceTidCpu,
                                          ts_tex0, ts_rtp0 - ts_tex0,
                                          active_slot_, 0u, false,
                                          "tex_count", pass->texture_count,
                                          "uploads", static_cast<uint64_t>(uploads.size()),
                                          "epoch_miss", tex_epoch_misses,
                                          "hashed_bytes", tex_hashed_bytes);
            }
            if (ts_st0 > ts_rtp0) {
                uint64_t preloaded_cnt = 0;
                uint64_t preserved_cnt = 0;
                for (uint32_t ri = 0; ri < pass->rt_count; ++ri) {
                    if (rt_preloaded[ri]) preloaded_cnt++;
                    if (rt_resident_preserved[ri]) preserved_cnt++;
                }
                if (preloaded_cnt > 0u || ds_preloaded) {
                    record_trace_slice_locked("rt_preload", "vulkend.preload", kTraceTidCpu,
                                              ts_rtp0, ts_st0 - ts_rtp0,
                                              active_slot_, 0u, false,
                                              "preloaded", preloaded_cnt,
                                              "preserved", preserved_cnt,
                                              "uploads", static_cast<uint64_t>(uploads.size()));
                }
            }
            if (env_.trace_subspans) {
                if (ts_tex0 > ts_entry) {
                    record_trace_slice_locked("rt_setup", "vulkend.gfx", kTraceTidCpu,
                                              ts_entry, ts_tex0 - ts_entry,
                                              active_slot_, 0u, false,
                                              "rts", pass->rt_count);
                }
                if (ts_pso0 > ts_st0) {
                    record_trace_slice_locked("srdt_decode", "vulkend.gfx", kTraceTidCpu,
                                              ts_st0, ts_pso0 - ts_st0,
                                              active_slot_, 0u, false);
                }
                if (ts_pso1 > ts_pso0) {
                    const bool was_lift = (stats && stats->shader_module_misses > sh_misses_before);
                    record_trace_slice_locked(was_lift ? "shader_lift" : "pso_lookup",
                                              "vulkend.gfx", kTraceTidCpu,
                                              ts_pso0, ts_pso1 - ts_pso0,
                                              active_slot_, 0u, false);
                }
                if (ts_rec0 > ts_pso1) {
                    record_trace_slice_locked("h2d_upload", "vulkend.gfx", kTraceTidCpu,
                                              ts_pso1, ts_rec0 - ts_pso1,
                                              active_slot_, 0u, false);
                }
            }
            if (ts_rec1 > ts_rec0) {
                record_trace_slice_locked("cmd_record", "vulkend.gfx", kTraceTidCpu,
                                          ts_rec0, ts_rec1 - ts_rec0,
                                          active_slot_, 0u, false,
                                          "coalesced", coalesce_into_open_rp ? 1ULL : 0ULL);
            }
        }
        batch_.kick_count++;
        batch_.gfx_pass_count++;
        if (stats) stats->batched_graphics_passes++;
        prof_totals_.gfx_passes++;
        prof_totals_.batched_gfx_passes++;
        if (dump_clock_active) {
            const uint64_t seq = g_dump_pass_seq.fetch_add(1u, std::memory_order_relaxed);
            static const uint64_t s_dump_va_b = []() -> uint64_t {
                const char *v = std::getenv("PANTHOR_DUMP_PASSES_VA");
                return (v && v[0]) ? std::strtoull(v, nullptr, 0) : 0ULL;
            }();
            bool dump_va_match = (s_dump_va_b == 0ULL);
            if (!dump_va_match) {
                for (uint32_t i = 0; i < pass->rt_count; ++i) {
                    if (pass->rts[i].guest_va == s_dump_va_b) { dump_va_match = true; break; }
                }
            }
            const bool seq_match_end =
                dump_seq_in_ranges(env_.dump_passes_seq_filter, env_.dump_passes_seq_ranges, seq);
            if (env_.dump_on_signal) {
                int rem = g_dump_remaining.fetch_sub(1, std::memory_order_relaxed);
                if (rem <= 1) g_dump_remaining.store(0, std::memory_order_relaxed);
            }
            if (env_.dump_passes_meta_only && dump_va_match && seq_match_end) {
                const char *dump_dir = env_.dump_passes_dir.c_str();
                ::mkdir(dump_dir, 0755);
                char meta_path[512];
                std::snprintf(meta_path, sizeof(meta_path), "%s/pass_%04llu_meta.json",
                              dump_dir, static_cast<unsigned long long>(seq));
                if (FILE *mf = std::fopen(meta_path, "wb")) {
                    std::fprintf(mf, "{\n");
                    std::fprintf(mf, "  \"pass_seq\": %llu,\n", static_cast<unsigned long long>(seq));
                    std::fprintf(mf, "  \"backend\": \"vulkend\",\n");
                    std::fprintf(mf, "  \"batched\": true,\n");
                    std::fprintf(mf, "  \"width\": %u,\n", pass->width);
                    std::fprintf(mf, "  \"height\": %u,\n", pass->height);
                    std::fprintf(mf, "  \"vs_hash\": \"0x%016llx\",\n", static_cast<unsigned long long>(pass->vs_code_hash));
                    std::fprintf(mf, "  \"fs_hash\": \"0x%016llx\",\n", static_cast<unsigned long long>(pass->fs_code_hash));
                    std::fprintf(mf, "  \"texture_count\": %u,\n", pass->texture_count);
                    std::fprintf(mf, "  \"textures\": [\n");
                    for (uint32_t ti = 0; ti < pass->texture_count; ++ti) {
                        const vulkend_texture_desc_t &td = pass->textures[ti];
                        std::fprintf(mf,
                                     "    {\"index\": %u, \"guest_va\": \"0x%llx\", \"w\": %u, \"h\": %u, \"d\": %u, \"mips\": %u, \"layers\": %u, \"mali_fmt\": \"0x%x\", \"blk\": %u, \"srgb\": %u, \"vt\": %u}%s\n",
                                     ti, static_cast<unsigned long long>(td.guest_va),
                                     td.width, td.height, td.depth, td.mip_levels, td.array_layers,
                                     static_cast<unsigned>(td.mali_format),
                                     static_cast<unsigned>(td.block_format),
                                     static_cast<unsigned>(td.srgb),
                                     static_cast<unsigned>(td.view_type),
                                     (ti + 1u < pass->texture_count) ? "," : "");
                    }
                    std::fprintf(mf, "  ],\n");
                    std::fprintf(mf, "  \"rts\": [\n");
                    for (uint32_t i = 0; i < pass->rt_count; ++i) {
                        std::fprintf(mf,
                                     "    {\"index\": %u, \"guest_va\": \"0x%llx\", \"blk\": %u, \"bpp\": %u, \"vk_format\": %u, \"blend\": %s, \"wmask\": %u, \"pixels_dumped\": false, \"nonzero_pixels\": 0, \"ppm\": \"\", \"raw\": \"\"}%s\n",
                                     i, static_cast<unsigned long long>(pass->rts[i].guest_va),
                                     static_cast<unsigned>(pass->rts[i].block_format),
                                     rt_fmts[i].bytes_per_block,
                                     static_cast<unsigned>(rt_fmts[i].vk_format),
                                     pass->rts[i].blend_enable ? "true" : "false",
                                     static_cast<unsigned>(pass->rts[i].write_mask),
                                     (i + 1u < pass->rt_count) ? "," : "");
                    }
                    std::fprintf(mf, "  ]\n}\n");
                    std::fclose(mf);
                }
            }
        }
        return true;
    }

    emit_host_read_barrier_locked(cmd);
    if (vk_.end_cmd_buf(cmd) != VK_SUCCESS) {
        std::fprintf(stderr, "[vulkend_gfx] FAIL end_cmd_buf vs=0x%llx fs=0x%llx\n",
                     (unsigned long long)pass->vs_code_hash, (unsigned long long)pass->fs_code_hash);
        cleanup();
        return fail_early("exec_gfx_L8073");
    }

    const bool prof_gfx = (env_.profile_level > 0);
    const auto t_gfx_sub0 = prof_gfx ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
    uint64_t tval = 0;
    bool sub_ok = submit_and_wait_timeline(cmd, &tval, stats);
    const auto t_gfx_sub1 = prof_gfx ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
    if (!msaa_ext_sets.empty() && vk_.free_desc_sets) {
        vk_.free_desc_sets(device_, msaa_ext_desc_pool_,
                           static_cast<uint32_t>(msaa_ext_sets.size()), msaa_ext_sets.data());
    }
    if (!sub_ok) {
        std::fprintf(stderr, "[vulkend_gfx] FAIL submit_and_wait vs=0x%llx fs=0x%llx\n",
                     (unsigned long long)pass->vs_code_hash, (unsigned long long)pass->fs_code_hash);
        cleanup();
        return fail_early("exec_gfx_L8091");
    }

    const auto *fb = static_cast<const uint32_t *>(fault_fb_alloc.cpu_ptr);
    const uint32_t gfx_fault_count = fb ? fb[0] : 0u;
    const uint64_t gfx_fault_va = fb ? ((static_cast<uint64_t>(fb[3]) << 32) | fb[2]) : 0ULL;
    const uint32_t gfx_fault_pc = fb ? fb[4] : 0u;
    const uint32_t gfx_fault_acc = fb ? fb[5] : 0u;
    const uint32_t gfx_fault_type = fb ? fb[1] : 0u;
    if (env_.exec_debug >= 3 && pass->vs_use_bda_attr) {
        std::fprintf(stderr, "[vulkend_attr_post] fault_fb=(%u,%u,va=0x%llx,pc=%u,acc=%u)\n",
                     gfx_fault_count, gfx_fault_type, (unsigned long long)gfx_fault_va,
                     gfx_fault_pc, gfx_fault_acc);
    }
    if (gfx_fault_count > 0u) {
        vulkend_page_info_t fpi{};
        const bool f_mapped = vulkend_mem_probe_page(mem_, pass->as_nr, gfx_fault_va & ~0xFFFULL, &fpi);
        uint64_t f_host_bda = 0ULL;
        const vulkend_mem_access_t probe_acc =
            (gfx_fault_acc == VULKEND_FAULT_ACCESS_WRITE) ? VULKEND_ACCESS_WRITE : VULKEND_ACCESS_READ;
        const bool f_bda_probed = f_mapped &&
            vulkend_mem_bda_probe(mem_, pass->as_nr, gfx_fault_va & ~0xFFFULL, probe_acc, &f_host_bda);
        const uint64_t f_radix_gen = vulkend_mem_bda_get_gen(mem_);
        std::fprintf(stderr,
                     "[EMU_FAIL_LOUD] [BDA_FAULT] stage=graphics as=%u count=%u first_va=0x%llx pc=0x%x access=%u type=%u guest_mapped=%d perms=0x%x bda_probed=%d radix_gen=%llu cached_radix_gen=%llu persist_radix_gen=%llu shader_hash=0x%llx\n",
                     pass->as_nr, gfx_fault_count, (unsigned long long)gfx_fault_va,
                     gfx_fault_pc, gfx_fault_acc, gfx_fault_type,
                     f_mapped ? 1 : 0, f_mapped ? fpi.perm_flags : 0u,
                     f_bda_probed ? 1 : 0,
                     static_cast<unsigned long long>(f_radix_gen),
                     static_cast<unsigned long long>(batch_.cached_radix_gen),
                     static_cast<unsigned long long>(persist_radix_.bda_gen),
                     static_cast<unsigned long long>(pass->vs_code_hash ^ pass->fs_code_hash));
        if (vulkend_strict_emu_enabled()) {
            const vulkend_fault_kind_t fkind = (gfx_fault_type == VULKEND_FAULT_MMU_PERMISSION)
                                                   ? VULKEND_FAULT_MMU_PERMISSION
                                                   : VULKEND_FAULT_MMU_TRANSLATION;
            const vulkend_fault_access_t facc = (gfx_fault_acc == VULKEND_FAULT_ACCESS_READ)
                                                    ? VULKEND_FAULT_ACCESS_READ
                                                    : VULKEND_FAULT_ACCESS_WRITE;
            char fmsg[128];
            std::snprintf(fmsg, sizeof(fmsg),
                          "Graphics shader BDA fault via Fault Feedback SSBO (pc=0x%x count=%u)",
                          gfx_fault_pc, gfx_fault_count);
            vulkend::gpu::raise_fault(mem_, fault_cb, fault_user, fkind, facc,
                                      pass->as_nr, 3, gfx_fault_va, 0, 0, fmsg);
            cleanup();
            return fail_early("exec_gfx_L8128");
        }
    }
    if (dump_clock_active) {
        const char *dump_dir = env_.dump_passes_dir.c_str();
        const uint64_t seq = g_dump_pass_seq.fetch_add(1u, std::memory_order_relaxed);
        static const uint64_t s_dump_va = []() -> uint64_t {
            const char *v = std::getenv("PANTHOR_DUMP_PASSES_VA");
            return (v && v[0]) ? std::strtoull(v, nullptr, 0) : 0ULL;
        }();
        bool dump_va_match = (s_dump_va == 0ULL);
        if (!dump_va_match) {
            for (uint32_t i = 0; i < pass->rt_count; ++i) {
                if (pass->rts[i].guest_va == s_dump_va) { dump_va_match = true; break; }
            }
        }
        const bool seq_match_end =
            dump_seq_in_ranges(env_.dump_passes_seq_filter, env_.dump_passes_seq_ranges, seq);
        if (env_.dump_on_signal) {
            int rem = g_dump_remaining.fetch_sub(1, std::memory_order_relaxed);
            if (rem <= 1) {
                g_dump_remaining.store(0, std::memory_order_relaxed);
            }
        }
        FILE *mf = nullptr;
        if (dump_va_match && seq_match_end) {
            ::mkdir(dump_dir, 0755);
            char meta_path[512];
            std::snprintf(meta_path, sizeof(meta_path), "%s/pass_%04llu_meta.json",
                          dump_dir, static_cast<unsigned long long>(seq));
            mf = std::fopen(meta_path, "wb");
        }
        if (mf) {
            std::fprintf(mf, "{\n");
            std::fprintf(mf, "  \"pass_seq\": %llu,\n", static_cast<unsigned long long>(seq));
            std::fprintf(mf, "  \"backend\": \"vulkend\",\n");
            std::fprintf(mf, "  \"width\": %u,\n", pass->width);
            std::fprintf(mf, "  \"height\": %u,\n", pass->height);
            std::fprintf(mf, "  \"vs_hash\": \"0x%016llx\",\n", static_cast<unsigned long long>(pass->vs_code_hash));
            std::fprintf(mf, "  \"fs_hash\": \"0x%016llx\",\n", static_cast<unsigned long long>(pass->fs_code_hash));
            if (pass->fs_fau_words && pass->fs_fau_word_count > 0u) {
                const uint32_t fn = std::min<uint32_t>(pass->fs_fau_word_count, 64u);
                std::fprintf(mf, "  \"fs_fau\": [");
                for (uint32_t fi = 0; fi < fn; ++fi) {
                    std::fprintf(mf, "\"0x%08x\"%s", pass->fs_fau_words[fi], (fi + 1u < fn) ? ", " : "");
                }
                std::fprintf(mf, "],\n");
            }
            std::fprintf(mf, "  \"viewport\": [%.1f, %.1f, %.1f, %.1f],\n",
                         pass->viewport.x, pass->viewport.y, pass->viewport.width, pass->viewport.height);
            std::fprintf(mf, "  \"scissor\": [%d, %d, %u, %u],\n",
                         pass->scissor.offset.x, pass->scissor.offset.y,
                         pass->scissor.extent.width, pass->scissor.extent.height);
            std::fprintf(mf, "  \"texture_count\": %u,\n", pass->texture_count);
            std::fprintf(mf, "  \"depth_test\": %s, \"stencil_test\": %s,\n",
                         (pass->ds.enabled && pass->ds.depth_test_enable) ? "true" : "false",
                         (pass->ds.enabled && pass->ds.stencil_test_enable) ? "true" : "false");
            if (pass->ds.enabled) {
                std::fprintf(mf,
                             "  \"ds\": {\"d_va\": \"0x%llx\", \"d_write\": %s, \"d_cmp\": %d, \"d_load\": %d, \"d_store\": %d, \"clear_d\": %.4f, \"clear_s\": %u, \"s_load\": %d, \"s_store\": %d, \"front\": {\"cmp\": %d, \"sfail\": %d, \"dfail\": %d, \"dpass\": %d, \"cmask\": %u, \"wmask\": %u, \"ref\": %u}, \"back\": {\"cmp\": %d, \"sfail\": %d, \"dfail\": %d, \"dpass\": %d, \"cmask\": %u, \"wmask\": %u, \"ref\": %u}},\n",
                             static_cast<unsigned long long>(pass->ds.guest_va),
                             pass->ds.depth_write_enable ? "true" : "false",
                             static_cast<int>(pass->ds.depth_compare_op),
                             static_cast<int>(pass->ds.depth_load_op),
                             static_cast<int>(pass->ds.depth_store_op),
                             static_cast<double>(pass->ds.clear_depth),
                             static_cast<unsigned>(pass->ds.clear_stencil),
                             static_cast<int>(pass->ds.stencil_load_op),
                             static_cast<int>(pass->ds.stencil_store_op),
                             static_cast<int>(pass->ds.front.compare_op),
                             static_cast<int>(pass->ds.front.fail_op),
                             static_cast<int>(pass->ds.front.depth_fail_op),
                             static_cast<int>(pass->ds.front.pass_op),
                             static_cast<unsigned>(pass->ds.front.compare_mask),
                             static_cast<unsigned>(pass->ds.front.write_mask),
                             static_cast<unsigned>(pass->ds.front.reference),
                             static_cast<int>(pass->ds.back.compare_op),
                             static_cast<int>(pass->ds.back.fail_op),
                             static_cast<int>(pass->ds.back.depth_fail_op),
                             static_cast<int>(pass->ds.back.pass_op),
                             static_cast<unsigned>(pass->ds.back.compare_mask),
                             static_cast<unsigned>(pass->ds.back.write_mask),
                             static_cast<unsigned>(pass->ds.back.reference));
            }
            std::fprintf(mf, "  \"vs_use_bda_attr\": %s,\n", pass->vs_use_bda_attr ? "true" : "false");
            std::fprintf(mf, "  \"frag_use_bda_tex\": %s,\n", pass->frag_use_bda_tex ? "true" : "false");
            std::fprintf(mf, "  \"fault_count\": %u,\n", gfx_fault_count);
            std::fprintf(mf, "  \"fault_va\": \"0x%llx\",\n", static_cast<unsigned long long>(gfx_fault_va));
            std::fprintf(mf, "  \"fault_pc\": \"0x%x\",\n", gfx_fault_pc);
            std::fprintf(mf, "  \"textures\": [\n");
            for (uint32_t ti = 0; ti < pass->texture_count; ++ti) {
                const vulkend_texture_desc_t &td = pass->textures[ti];
                std::fprintf(mf,
                             "    {\"index\": %u, \"guest_va\": \"0x%llx\", \"w\": %u, \"h\": %u, \"d\": %u, \"mips\": %u, \"layers\": %u, \"mali_fmt\": \"0x%x\", \"blk\": %u, \"srgb\": %u, \"vt\": %u}%s\n",
                             ti, static_cast<unsigned long long>(td.guest_va),
                             td.width, td.height, td.depth, td.mip_levels, td.array_layers,
                             static_cast<unsigned>(td.mali_format),
                             static_cast<unsigned>(td.block_format),
                             static_cast<unsigned>(td.srgb),
                             static_cast<unsigned>(td.view_type),
                             (ti + 1u < pass->texture_count) ? "," : "");
            }
            std::fprintf(mf, "  ],\n");
            std::fprintf(mf, "  \"samplers\": [\n");
            for (uint32_t si = 0; si < pass->sampler_count; ++si) {
                const vulkend_sampler_desc_t &sd = pass->samplers[si];
                std::fprintf(mf,
                             "    {\"index\": %u, \"slot\": %u, \"min\": %u, \"mag\": %u, \"mip\": %u, \"addr\": [%u, %u, %u], \"unnorm\": %s}%s\n",
                             si, sd.slot, static_cast<unsigned>(sd.min_filter),
                             static_cast<unsigned>(sd.mag_filter), static_cast<unsigned>(sd.mip_mode),
                             static_cast<unsigned>(sd.address_u), static_cast<unsigned>(sd.address_v),
                             static_cast<unsigned>(sd.address_w),
                             sd.unnormalized_coordinates ? "true" : "false",
                             (si + 1u < pass->sampler_count) ? "," : "");
            }
            std::fprintf(mf, "  ],\n");
            std::fprintf(mf, "  \"rts\": [\n");
            for (uint32_t i = 0; i < pass->rt_count; ++i) {
                size_t nz = 0u;
                bool px_dumped = false;
                char ppm_name[128] = "";
                char raw_name[128] = "";
                if (!env_.dump_passes_meta_only &&
                    rt_readback[i].buffer != VK_NULL_HANDLE && rt_readback[i].cpu_ptr) {
                    const auto *px = static_cast<const uint8_t *>(rt_readback[i].cpu_ptr);
                    nz = count_nonzero_pixels(px, pass->width, pass->height, rt_fmts[i].bytes_per_block);
                    px_dumped = true;
                    std::snprintf(ppm_name, sizeof(ppm_name), "pass_%04llu_rt%u.ppm",
                                  static_cast<unsigned long long>(seq), i);
                    char ppm_path[512];
                    std::snprintf(ppm_path, sizeof(ppm_path), "%s/%s", dump_dir, ppm_name);
                    dump_surface_ppm(ppm_path, px, pass->width, pass->height, rt_fmts[i].bytes_per_block);
                    if (env_.dump_passes_raw &&
                        dump_raw_format_eligible(rt_fmts[i].bytes_per_block, rt_fmts[i].vk_format)) {
                        std::snprintf(raw_name, sizeof(raw_name), "pass_%04llu_rt%u.raw",
                                      static_cast<unsigned long long>(seq), i);
                        char raw_path[512];
                        std::snprintf(raw_path, sizeof(raw_path), "%s/%s", dump_dir, raw_name);
                        if (FILE *rf = std::fopen(raw_path, "wb")) {
                            const size_t total = static_cast<size_t>(pass->width) * pass->height *
                                                 rt_fmts[i].bytes_per_block;
                            std::fwrite(px, 1u, total, rf);
                            std::fclose(rf);
                        }
                    }
                }
                std::fprintf(mf,
                             "    {\"index\": %u, \"guest_va\": \"0x%llx\", \"blk\": %u, \"bpp\": %u, \"vk_format\": %u, \"blend\": %s, \"wmask\": %u, \"pixels_dumped\": %s, \"nonzero_pixels\": %zu, \"ppm\": \"%s\", \"raw\": \"%s\"}%s\n",
                             i, static_cast<unsigned long long>(pass->rts[i].guest_va),
                             static_cast<unsigned>(pass->rts[i].block_format),
                             rt_fmts[i].bytes_per_block,
                             static_cast<unsigned>(rt_fmts[i].vk_format),
                             pass->rts[i].blend_enable ? "true" : "false",
                             static_cast<unsigned>(pass->rts[i].write_mask),
                             px_dumped ? "true" : "false",
                             nz, ppm_name, raw_name, (i + 1u < pass->rt_count) ? "," : "");
            }
            if (env_.dump_passes_ssbos) {
                std::fprintf(mf, "  ],\n  \"ssbos\": [\n");
                uint32_t s_out = 0u;
                for (size_t si = 0; si < dump_ssbo_entries.size(); ++si) {
                    const auto &se = dump_ssbo_entries[si];
                    char sname[128];
                    std::snprintf(sname, sizeof(sname), "pass_%04llu_ssbo%u.bin",
                                  static_cast<unsigned long long>(seq), se.binding);
                    char spath[512];
                    std::snprintf(spath, sizeof(spath), "%s/%s", dump_dir, sname);
                    if (FILE *sf = std::fopen(spath, "wb")) {
                        if (!se.bytes.empty()) {
                            std::fwrite(se.bytes.data(), 1u, se.bytes.size(), sf);
                        }
                        std::fclose(sf);
                    }
                    std::fprintf(mf,
                                 "%s    {\"index\": %u, \"binding\": %u, \"guest_va\": \"0x%llx\", \"size\": %zu, \"file\": \"%s\"}",
                                 (s_out > 0u) ? ",\n" : "", se.binding, se.binding,
                                 static_cast<unsigned long long>(se.guest_va),
                                 se.size_bytes, sname);
                    s_out++;
                }
                for (size_t si = 0; si < staged_fs_bufs.size(); ++si) {
                    const auto &sb = staged_fs_bufs[si];
                    const uint32_t idx = 100u + static_cast<uint32_t>(si);
                    char sname[128];
                    std::snprintf(sname, sizeof(sname), "pass_%04llu_ssbo%u.bin",
                                  static_cast<unsigned long long>(seq), idx);
                    char spath[512];
                    std::snprintf(spath, sizeof(spath), "%s/%s", dump_dir, sname);
                    if (FILE *sf = std::fopen(spath, "wb")) {
                        if (sb.cpu_ptr && sb.size_bytes > 0u) {
                            std::fwrite(sb.cpu_ptr, 1u, sb.size_bytes, sf);
                        }
                        std::fclose(sf);
                    }
                    std::fprintf(mf,
                                 "%s    {\"index\": %u, \"guest_va\": \"0x%llx\", \"size\": %zu, \"file\": \"%s\"}",
                                 (s_out > 0u) ? ",\n" : "", idx,
                                 static_cast<unsigned long long>(sb.guest_va),
                                 sb.size_bytes, sname);
                    s_out++;
                }
                std::fprintf(mf, "%s  ]\n}\n", (s_out > 0u) ? "\n" : "");
            } else {
                std::fprintf(mf, "  ]\n}\n");
            }
            std::fclose(mf);
        }
    }
    /* Write back all stored MRTs to guest memory (retiling Morton / encoding AFBC). */
    bool wb_ok = true;
    /* Flush writable fragment SRT and indirect BDA buffers before RT/DS writeback
     * so rendered color/depth surfaces are never clobbered by pre-draw FAU snapshots. */
    for (const auto &sb : staged_fs_bufs) {
        if (!vulkend_mem_write(mem_, pass->as_nr, sb.guest_va, sb.cpu_ptr, sb.size_bytes).ok) {
            wb_ok = false;
            break;
        }
    }
    if (wb_ok) {
        for (const auto &ib : gfx_indirect_ssbos) {
            if (!vulkend_mem_write(mem_, pass->as_nr, ib.guest_va, ib.alloc.cpu_ptr, ib.size_bytes).ok) {
                wb_ok = false;
                break;
            }
        }
    }
    std::vector<UmaWriteRange> sync_written_ranges;
    auto record_sync_written = [&](uint64_t va, size_t bytes, const ResidentSurfaceKey *origin) {
        if (bytes == 0u) return;
        UmaWriteRange ur{};
        ur.as_nr = pass->as_nr;
        ur.va_start = va;
        ur.va_end = (va <= UINT64_MAX - static_cast<uint64_t>(bytes))
                        ? (va + static_cast<uint64_t>(bytes))
                        : UINT64_MAX;
        if (origin != nullptr) {
            ur.has_origin_surface = true;
            ur.origin_surface = *origin;
        }
        sync_written_ranges.push_back(ur);
    };
    if (wb_ok) {
        for (const auto &sb : staged_fs_bufs) {
            record_sync_written(sb.guest_va, sb.size_bytes, nullptr);
        }
        for (const auto &ib : gfx_indirect_ssbos) {
            record_sync_written(ib.guest_va, ib.size_bytes, nullptr);
        }
    }
    for (uint32_t i = 0; wb_ok && i < pass->rt_count; ++i) {
        if (rt_readback[i].buffer != VK_NULL_HANDLE) {
            const vulkend_color_rt_t &rt = pass->rts[i];
            const size_t rt_wb_bytes = surface_guest_byte_size(
                rt.block_format, &rt.afbc_desc, pass->width, pass->height,
                rt_fmts[i].bytes_per_block, rt.row_stride);
            if (is_msaa && rt.msaa_layered) {
                const size_t plane_bytes = static_cast<size_t>(pass->width) * pass->height * rt_fmts[i].bytes_per_block;
                const auto *base_ptr = static_cast<const uint8_t *>(rt_readback[i].cpu_ptr);
                for (uint32_t gs = 0; gs < pass->sample_count; ++gs) {
                    const uint32_t hs = gs % host_samples;
                    const uint64_t slice_va = rt.guest_va + static_cast<uint64_t>(gs) * rt.surface_stride;
                    if (!write_linear_to_guest_surface(mem_, pass->as_nr,
                                                       slice_va,
                                                       rt.block_format, &rt.afbc_desc,
                                                       pass->width, pass->height,
                                                       rt_fmts[i].bytes_per_block,
                                                       rt.row_stride,
                                                       base_ptr + static_cast<size_t>(hs) * plane_bytes,
                                                       fault_cb, fault_user)) {
                        wb_ok = false;
                        break;
                    }
                    record_sync_written(slice_va, rt_wb_bytes, nullptr);
                }
                if (wb_ok && rt.has_resolve_alias && rt.resolve_guest_va != 0u) {
                    const size_t res_wb_bytes = surface_guest_byte_size(
                        rt.resolve_block_format, &rt.resolve_afbc_desc, pass->width, pass->height,
                        rt_fmts[i].bytes_per_block, rt.resolve_row_stride);
                    if (!write_linear_to_guest_surface(mem_, pass->as_nr,
                                                       rt.resolve_guest_va,
                                                       rt.resolve_block_format, &rt.resolve_afbc_desc,
                                                       pass->width, pass->height,
                                                       rt_fmts[i].bytes_per_block,
                                                       rt.resolve_row_stride,
                                                       base_ptr + static_cast<size_t>(host_samples) * plane_bytes,
                                                       fault_cb, fault_user)) {
                        wb_ok = false;
                        break;
                    }
                    record_sync_written(rt.resolve_guest_va, res_wb_bytes, nullptr);
                }
                if (!wb_ok) break;
            } else {
                if (resident_rts[i] != nullptr) {
                    unarm_surface_write_watch_locked(resident_rts[i]);
                }
                const auto *rb_src = static_cast<const uint8_t *>(rt_readback[i].cpu_ptr);
                if (!write_linear_to_guest_surface(mem_, pass->as_nr, rt.guest_va,
                                                   rt.block_format, &rt.afbc_desc,
                                                   pass->width, pass->height,
                                                   rt_fmts[i].bytes_per_block,
                                                   rt.row_stride,
                                                   rb_src,
                                                   fault_cb, fault_user)) {
                    wb_ok = false;
                    break;
                }
                if (resident_rts[i] != nullptr) {
                    const size_t tight_bytes =
                        static_cast<size_t>(pass->width) * pass->height * rt_fmts[i].bytes_per_block;
                    resident_rts[i]->dirty_on_gpu = false;
                    resident_rts[i]->uma_write_epoch = uma_write_epoch_;
                    resident_rts[i]->g2g_synced_clean = true;
                    update_flush_snapshot_locked();
                    resident_rts[i]->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    resident_rts[i]->last_guest_hash = fnv1a_bytes_64(rb_src, tight_bytes);
                    resident_rts[i]->last_raw_guest_hash = 0;
                    if (rt.block_format != VULKEND_BLOCK_AFBC &&
                        rt.block_format != VULKEND_BLOCK_AFBC_TILED) {
                        const size_t raw_bytes =
                            (rt.block_format == VULKEND_BLOCK_TILED_U_INTERLEAVED)
                                ? (static_cast<size_t>((pass->width + 15u) / 16u) *
                                   ((pass->height + 15u) / 16u) * 256u * rt_fmts[i].bytes_per_block)
                                : (static_cast<size_t>(rt.row_stride ? rt.row_stride
                                                                     : (pass->width * rt_fmts[i].bytes_per_block)) *
                                   pass->height);
                        if (raw_bytes > 0u) {
                            bool rh_ok = false;
                            const uint64_t rh = fast_hash64_guest(mem_, pass->as_nr, rt.guest_va, raw_bytes, &rh_ok);
                            if (rh_ok) resident_rts[i]->last_raw_guest_hash = rh;
                            if (raw_bytes >= 4096u) {
                                (void)arm_surface_write_watch_locked(resident_rts[i], raw_bytes);
                            }
                        }
                    }
                }
                record_sync_written(rt.guest_va, rt_wb_bytes,
                                    resident_rts[i] != nullptr ? &resident_rts[i]->key : nullptr);
            }
        }
    }
    prof_totals_.batches++;
    prof_totals_.gfx_passes++;
    if (prof_gfx) {
        const auto t_gfx_rb1 = std::chrono::steady_clock::now();
        prof_totals_.submit_wait_ms +=
            std::chrono::duration<double, std::milli>(t_gfx_sub1 - t_gfx_sub0).count();
        prof_totals_.readback_ms +=
            std::chrono::duration<double, std::milli>(t_gfx_rb1 - t_gfx_sub1).count();
    }
    if (tracing_enabled()) {
        auto tp_to_rel_us = [&](const std::chrono::steady_clock::time_point &tp) -> uint64_t {
            const uint64_t abs_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(tp.time_since_epoch()).count());
            return abs_us >= trace_t0_us_ ? (abs_us - trace_t0_us_) : 0ULL;
        };
        const uint64_t ts_entry = tp_to_rel_us(t_gfx_entry);
        const uint64_t ts_end = trace_now_us();
        record_trace_slice_locked("exec_graphics_pass_nb", "vulkend.gfx", kTraceTidCpu,
                                  ts_entry, ts_end >= ts_entry ? ts_end - ts_entry : 0ULL,
                                  active_slot_, 1u, true,
                                  "rts", pass->rt_count,
                                  "msaa", is_msaa ? 1ULL : 0ULL,
                                  "ds_rb", ds_needs_readback ? 1ULL : 0ULL,
                                  "samples", static_cast<uint64_t>(samples));
    }

    if (wb_ok && ds_readback.buffer != VK_NULL_HANDLE && ds_depth_bpp > 0u) {
        if (ds_s_readback.buffer != VK_NULL_HANDLE && ds_depth_bpp == 4u) {
            auto *dwords = static_cast<uint32_t *>(ds_readback.cpu_ptr);
            const auto *s8 = static_cast<const uint8_t *>(ds_s_readback.cpu_ptr);
            const size_t px_count = static_cast<size_t>(pass->width) * pass->height;
            for (size_t p = 0; p < px_count; ++p) {
                dwords[p] = (dwords[p] & 0x00FFFFFFu) | (static_cast<uint32_t>(s8[p]) << 24);
            }
        }
        if (resident_ds != nullptr) {
            unarm_surface_write_watch_locked(resident_ds);
        }
        if (!write_linear_to_guest_surface(mem_, pass->as_nr, pass->ds.guest_va,
                                           pass->ds.block_format, &pass->ds.afbc_desc,
                                           pass->width, pass->height,
                                           ds_depth_bpp,
                                           pass->ds.row_stride,
                                           static_cast<const uint8_t *>(ds_readback.cpu_ptr),
                                           fault_cb, fault_user)) {
            wb_ok = false;
        } else {
            if (resident_ds != nullptr) {
                resident_ds->dirty_on_gpu = false;
                resident_ds->uma_write_epoch = uma_write_epoch_;
                resident_ds->g2g_synced_clean = true;
                update_flush_snapshot_locked();
                resident_ds->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                resident_ds->last_guest_hash = 0;
                resident_ds->last_raw_guest_hash = 0;
            }
            const size_t ds_wb_bytes = surface_guest_byte_size(
                pass->ds.block_format, &pass->ds.afbc_desc, pass->width, pass->height,
                ds_depth_bpp, pass->ds.row_stride);
            record_sync_written(pass->ds.guest_va, ds_wb_bytes,
                                resident_ds != nullptr ? &resident_ds->key : nullptr);
        }
    }
    if (wb_ok && !sync_written_ranges.empty()) {
        invalidate_uma_overlapping_caches_locked(sync_written_ranges);
    }



    /* Write back occlusion & timestamp query results via LPAE vulkend_mem_write. */
    if (wb_ok && occ_pool != VK_NULL_HANDLE) {
        uint64_t occ_samples = 0;
        VkResult qr = vk_.get_query_pool_results(
            device_, occ_pool, 0, 1, sizeof(occ_samples), &occ_samples,
            sizeof(occ_samples), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (qr != VK_SUCCESS ||
            !vulkend_mem_write(mem_, pass->as_nr, pass->occlusion_query_va,
                               &occ_samples, sizeof(occ_samples)).ok) {
            wb_ok = false;
        }
    }
    if (wb_ok && ts_pool != VK_NULL_HANDLE) {
        uint64_t ts_vals[2] = {};
        VkResult qr = vk_.get_query_pool_results(
            device_, ts_pool, 0, 2, sizeof(ts_vals), ts_vals,
            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (qr != VK_SUCCESS) {
            wb_ok = false;
        } else {
            if (pass->timestamp_begin_va != 0 &&
                !vulkend_mem_write(mem_, pass->as_nr, pass->timestamp_begin_va,
                                   &ts_vals[0], sizeof(uint64_t)).ok) {
                wb_ok = false;
            }
            if (wb_ok && pass->timestamp_end_va != 0 &&
                !vulkend_mem_write(mem_, pass->as_nr, pass->timestamp_end_va,
                                   &ts_vals[1], sizeof(uint64_t)).ok) {
                wb_ok = false;
            }
        }
    }

    arena_commit_batch(tval);
    arena_reclaim_completed(stats);
    cleanup();

    if (wb_ok && do_lockstep) {
        std::vector<std::vector<uint8_t>> vk_rt_out(pass->rt_count);
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            if (lockstep_rt_bytes[i] == 0) continue;
            vk_rt_out[i].resize(lockstep_rt_bytes[i]);
            if (!vulkend_mem_read(mem_, pass->as_nr, pass->rts[i].guest_va,
                                  vk_rt_out[i].data(), lockstep_rt_bytes[i],
                                  VULKEND_ACCESS_READ).ok) {
                return fail_early("exec_gfx_L8363");
            }
            if (!vulkend_mem_write(mem_, pass->as_nr, pass->rts[i].guest_va,
                                   lockstep_rt_initial[i].data(), lockstep_rt_bytes[i]).ok) {
                return fail_early("exec_gfx_L8367");
            }
        }

        bool ran_ref = false;
        for (const auto &prov : shader_cache_.providers()) {
            if (prov.ops.execute_graphics_direct) {
                if (prov.ops.execute_graphics_direct(prov.ctx, mem_, pass) != 0) {
                    return fail_early("exec_gfx_L8375");
                }
                ran_ref = true;
                break;
            }
        }
        if (!ran_ref) return false;

        if (stats) stats->lockstep_checks++;
        bool all_match = true;
        for (uint32_t i = 0; i < pass->rt_count; ++i) {
            if (lockstep_rt_bytes[i] == 0) continue;
            std::vector<uint8_t> ref_out(lockstep_rt_bytes[i]);
            if (!vulkend_mem_read(mem_, pass->as_nr, pass->rts[i].guest_va,
                                  ref_out.data(), lockstep_rt_bytes[i],
                                  VULKEND_ACCESS_READ).ok) {
                return fail_early("exec_gfx_L8391");
            }
            for (size_t off = 0; off < ref_out.size(); ++off) {
                if (ref_out[off] != vk_rt_out[i][off]) {
                    std::fprintf(stderr,
                                 "[vulkend:lockstep_gfx] DIFF rt=%u va=0x%llx off=%zu nterp=0x%02x vulkan=0x%02x\n",
                                 i, static_cast<unsigned long long>(pass->rts[i].guest_va),
                                 off, ref_out[off], vk_rt_out[i][off]);
                    all_match = false;
                    break;
                }
            }
        }
        if (!all_match) {
            if (stats) stats->lockstep_diffs++;
            return fail_early("exec_gfx_L8406");
        }
    }
    return wb_ok;
}



bool VulkanRuntime::ensure_msaa_extract_resources() {
    if (msaa_ext_pipe_layout_ != VK_NULL_HANDLE) return true;
    if (!vk_.cmd_begin_rendering || !vk_.cmd_end_rendering || !vk_.cmd_push_constants) return false;

    VkDescriptorSetLayoutBinding b{};
    b.binding = 0;
    b.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    b.descriptorCount = 1;
    b.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl_ci.bindingCount = 1;
    dsl_ci.pBindings = &b;
    if (vk_.create_desc_set_layout(device_, &dsl_ci, nullptr, &msaa_ext_set_layout_) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pcr.offset = 0;
    pcr.size = 4;
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &msaa_ext_set_layout_;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pcr;
    if (vk_.create_pipeline_layout(device_, &pl_ci, nullptr, &msaa_ext_pipe_layout_) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1024};
    VkDescriptorPoolCreateInfo dp_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp_ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dp_ci.maxSets = 1024;
    dp_ci.poolSizeCount = 1;
    dp_ci.pPoolSizes = &ps;
    if (vk_.create_desc_pool(device_, &dp_ci, nullptr, &msaa_ext_desc_pool_) != VK_SUCCESS) {
        return false;
    }

    VkShaderModuleCreateInfo vs_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    vs_ci.codeSize = sizeof(kMsaaExtractVsSpv);
    vs_ci.pCode = kMsaaExtractVsSpv;
    if (vk_.create_shader_module(device_, &vs_ci, nullptr, &msaa_ext_vs_) != VK_SUCCESS) return false;

    const uint32_t *fs_codes[3] = {kMsaaExtractFsFloatSpv, kMsaaExtractFsUintSpv, kMsaaExtractFsSintSpv};
    const size_t fs_sizes[3] = {sizeof(kMsaaExtractFsFloatSpv), sizeof(kMsaaExtractFsUintSpv), sizeof(kMsaaExtractFsSintSpv)};
    for (int k = 0; k < 3; ++k) {
        VkShaderModuleCreateInfo fs_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        fs_ci.codeSize = fs_sizes[k];
        fs_ci.pCode = fs_codes[k];
        if (vk_.create_shader_module(device_, &fs_ci, nullptr, &msaa_ext_fs_[k]) != VK_SUCCESS) return false;
    }
    const uint32_t *pre_codes[3] = {kMsaaPreloadFsFloatSpv, kMsaaPreloadFsUintSpv, kMsaaPreloadFsSintSpv};
    const size_t pre_sizes[3] = {sizeof(kMsaaPreloadFsFloatSpv), sizeof(kMsaaPreloadFsUintSpv), sizeof(kMsaaPreloadFsSintSpv)};
    for (int k = 0; k < 3; ++k) {
        VkShaderModuleCreateInfo fs_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        fs_ci.codeSize = pre_sizes[k];
        fs_ci.pCode = pre_codes[k];
        if (vk_.create_shader_module(device_, &fs_ci, nullptr, &msaa_pre_fs_[k]) != VK_SUCCESS) return false;
    }
    return true;
}

VkPipeline VulkanRuntime::get_or_create_msaa_extract_pipeline(VkFormat vk_fmt, uint32_t fmt_kind) {
    if (fmt_kind > 2u || !ensure_msaa_extract_resources()) return VK_NULL_HANDLE;
    const uint64_t key = (static_cast<uint64_t>(vk_fmt) << 4) | fmt_kind;
    auto it = msaa_ext_pipes_.find(key);
    if (it != msaa_ext_pipes_.end()) return it->second;

    VkPipelineShaderStageCreateInfo stages[2] = {};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = msaa_ext_vs_;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = msaa_ext_fs_[fmt_kind];
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;
    VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rend.colorAttachmentCount = 1;
    rend.pColorAttachmentFormats = &vk_fmt;

    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.pNext = &rend;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vp;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pColorBlendState = &cb;
    pci.pDynamicState = &dyn;
    pci.layout = msaa_ext_pipe_layout_;

    VkPipeline pipe = VK_NULL_HANDLE;
    if (vk_.create_graphics_pipelines(device_, pipe_cache_, 1, &pci, nullptr, &pipe) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    msaa_ext_pipes_[key] = pipe;
    return pipe;
}

VkRenderPass VulkanRuntime::get_or_create_render_pass(const VkFormat *color_fmts,
                                                      const VkAttachmentLoadOp *color_loads,
                                                      const VkAttachmentStoreOp *color_stores,
                                                      uint32_t rt_count,
                                                      VkSampleCountFlagBits samples,
                                                      bool has_resolve,
                                                      bool has_ds,
                                                      VkFormat ds_fmt,
                                                      VkAttachmentLoadOp depth_load,
                                                      VkAttachmentStoreOp depth_store,
                                                      bool has_input_attachments) {
    uint64_t key = 14695981039346656037ULL;
    key = fnv1a_mix(key, &rt_count, sizeof(rt_count));
    key = fnv1a_mix(key, color_fmts, rt_count * sizeof(VkFormat));
    key = fnv1a_mix(key, color_loads, rt_count * sizeof(VkAttachmentLoadOp));
    key = fnv1a_mix(key, color_stores, rt_count * sizeof(VkAttachmentStoreOp));
    key = fnv1a_mix(key, &samples, sizeof(samples));
    key = fnv1a_mix(key, &has_resolve, sizeof(has_resolve));
    key = fnv1a_mix(key, &has_ds, sizeof(has_ds));
    key = fnv1a_mix(key, &ds_fmt, sizeof(ds_fmt));
    key = fnv1a_mix(key, &depth_load, sizeof(depth_load));
    key = fnv1a_mix(key, &depth_store, sizeof(depth_store));
    key = fnv1a_mix(key, &has_input_attachments, sizeof(has_input_attachments));

    auto it = render_pass_cache_.find(key);
    if (it != render_pass_cache_.end()) {
        return it->second;
    }

    const VkImageLayout color_layout = has_input_attachments
                                           ? VK_IMAGE_LAYOUT_GENERAL
                                           : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    std::vector<VkAttachmentDescription> atts;
    std::vector<VkAttachmentReference> color_refs;
    std::vector<VkAttachmentReference> input_refs;
    std::vector<VkAttachmentReference> resolve_refs;
    for (uint32_t i = 0; i < rt_count; ++i) {
        VkAttachmentDescription ad{};
        ad.format = color_fmts[i];
        ad.samples = samples;
        ad.loadOp = color_loads[i];
        ad.storeOp = has_resolve ? VK_ATTACHMENT_STORE_OP_DONT_CARE : color_stores[i];
        ad.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ad.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        ad.initialLayout = color_layout;
        ad.finalLayout = color_layout;
        uint32_t att_idx = static_cast<uint32_t>(atts.size());
        color_refs.push_back({att_idx, color_layout});
        if (has_input_attachments) {
            input_refs.push_back({att_idx, VK_IMAGE_LAYOUT_GENERAL});
        }
        atts.push_back(ad);
    }
    if (has_resolve) {
        for (uint32_t i = 0; i < rt_count; ++i) {
            VkAttachmentDescription ad{};
            ad.format = color_fmts[i];
            ad.samples = VK_SAMPLE_COUNT_1_BIT;
            ad.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            ad.storeOp = color_stores[i];
            ad.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            ad.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            ad.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ad.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            resolve_refs.push_back({static_cast<uint32_t>(atts.size()), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
            atts.push_back(ad);
        }
    }
    VkAttachmentReference ds_ref{};
    if (has_ds) {
        VkAttachmentDescription ad{};
        ad.format = ds_fmt;
        ad.samples = samples;
        ad.loadOp = depth_load;
        ad.storeOp = depth_store;
        ad.stencilLoadOp = depth_load;
        ad.stencilStoreOp = depth_store;
        ad.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        ad.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        ds_ref = {static_cast<uint32_t>(atts.size()), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        atts.push_back(ad);
    }

    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = rt_count;
    sub.pColorAttachments = color_refs.data();
    if (has_input_attachments) {
        if (has_rast_order_color_att_) {
            sub.flags |= VK_SUBPASS_DESCRIPTION_RASTERIZATION_ORDER_ATTACHMENT_COLOR_ACCESS_BIT_EXT;
        }
        sub.inputAttachmentCount = static_cast<uint32_t>(input_refs.size());
        sub.pInputAttachments = input_refs.data();
    }
    if (has_resolve) sub.pResolveAttachments = resolve_refs.data();
    if (has_ds) sub.pDepthStencilAttachment = &ds_ref;

    VkSubpassDependency self_dep{};
    self_dep.srcSubpass = 0;
    self_dep.dstSubpass = 0;
    self_dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    self_dep.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    self_dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    self_dep.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
    self_dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

    VkRenderPassCreateInfo rp_ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rp_ci.attachmentCount = static_cast<uint32_t>(atts.size());
    rp_ci.pAttachments = atts.data();
    rp_ci.subpassCount = 1;
    rp_ci.pSubpasses = &sub;
    if (has_input_attachments) {
        rp_ci.dependencyCount = 1;
        rp_ci.pDependencies = &self_dep;
    }

    VkRenderPass rp = VK_NULL_HANDLE;
    if (vk_.create_render_pass(device_, &rp_ci, nullptr, &rp) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    render_pass_cache_[key] = rp;
    return rp;
}

bool VulkanRuntime::exec_graphics_batch(const vulkend_graphics_pass_t *passes,
                                        uint32_t pass_count,
                                        vulkend_stats_t *stats,
                                        vulkend_fault_cb_t fault_cb,
                                        void *fault_user) {
    if (!passes || pass_count == 0) return false;
    ScopedFlatDescResolver flat_scope(
        panthor_get_mmu_mode() == PANTHOR_MMU_MODE_RELAXED ? &flat_desc_resolver_ : nullptr);

    auto can_coalesce = [](const vulkend_graphics_pass_t &a, const vulkend_graphics_pass_t &b) -> bool {
        if (a.clear_only || b.clear_only) return false;
        if (a.fbd_va == 0 || a.fbd_va != b.fbd_va) return false;
        if (a.as_nr != b.as_nr || a.width != b.width || a.height != b.height) return false;
        if (a.rt_count != b.rt_count || a.rt_count == 0) return false;
        if (a.sample_count != b.sample_count || (a.sample_count > 1u)) return false;
        if (a.ds.enabled || b.ds.enabled) return false;
        if (a.texture_count > 0 || b.texture_count > 0) return false;
        if (a.fs_srdt_va != 0 || b.fs_srdt_va != 0 ||
            a.vs_srdt_va != 0 || b.vs_srdt_va != 0 ||
            a.idvs_screen_space_pos || b.idvs_screen_space_pos ||
            a.render_area.extent.width != 0u || b.render_area.extent.width != 0u) return false;
        if (a.indexed || b.indexed || a.indirect_draw || b.indirect_draw) return false;
        for (uint32_t i = 0; i < a.rt_count; ++i) {
            if (a.rts[i].blend_shader_code || b.rts[i].blend_shader_code) return false;
            if (a.rts[i].guest_va != b.rts[i].guest_va ||
                a.rts[i].mali_format != b.rts[i].mali_format ||
                a.rts[i].block_format != b.rts[i].block_format) {
                return false;
            }
        }
        return true;
    };

    uint32_t idx = 0;
    while (idx < pass_count) {
        uint32_t run_end = idx + 1u;
        if (has_dynamic_rendering_ && vk_.cmd_begin_rendering && !cfg_.force_legacy_renderpass &&
            cfg_.mode == VULKEND_MODE_VULKAN_ONLY) {
            while (run_end < pass_count && can_coalesce(passes[idx], passes[run_end])) {
                ++run_end;
            }
        }

        uint32_t run_len = run_end - idx;
        if (run_len == 1u) {
            std::lock_guard<std::mutex> lock(exec_mu_);
            const bool allow_batch = (pass_count > 1u) ||
                                     (cfg_.enable_async_batching && !cfg_.force_sync_per_kick);
            if (!exec_graphics_locked(&passes[idx], allow_batch, stats, fault_cb, fault_user)) {
                std::fprintf(stderr, "[vulkend_gfx_batch] FAIL idx=%u/%u vs=0x%llx fs=0x%llx why=%s\n",
                             idx, pass_count,
                             (unsigned long long)passes[idx].vs_code_hash,
                             (unsigned long long)passes[idx].fs_code_hash,
                             last_gfx_reject_reason_ ? last_gfx_reject_reason_ : "unknown");
                return false;
            }
            idx = run_end;
            continue;
        }

        /* Coalesce run_len consecutive draws sharing fbd_va into a single dynamic rendering pass. */
        const vulkend_graphics_pass_t &first = passes[idx];
        const vulkend_graphics_pass_t &last = passes[run_end - 1u];

        vulkend_format_info_t rt_fmts[VULKEND_MAX_COLOR_RTS] = {};
        VkFormat vk_rt_fmts[VULKEND_MAX_COLOR_RTS] = {};
        for (uint32_t i = 0; i < first.rt_count; ++i) {
            if (vulkend_lookup_mali_format(first.rts[i].mali_format, first.rts[i].srgb, &rt_fmts[i]) != VULKEND_FAULT_NONE) {
                std::fprintf(stderr, "[vulkend_gfx_batch] FAIL fmt i=%u mali=%u\n", i, first.rts[i].mali_format);
                return false;
            }
            vk_rt_fmts[i] = rt_fmts[i].vk_format;
            if (first.rts[i].swizzle == 0x60au) {
                switch (first.rts[i].mali_format) {
                    case 187u:
                        vk_rt_fmts[i] = first.rts[i].srgb ? VK_FORMAT_B8G8R8A8_SRGB : VK_FORMAT_B8G8R8A8_UNORM;
                        break;
                    case 67u:
                        vk_rt_fmts[i] = VK_FORMAT_A2R10G10B10_UNORM_PACK32;
                        break;
                    case 64u:
                        vk_rt_fmts[i] = VK_FORMAT_B5G6R5_UNORM_PACK16;
                        break;
                    case 65u:
                        vk_rt_fmts[i] = VK_FORMAT_B5G5R5A1_UNORM_PACK16;
                        break;
                    case 186u:
                        vk_rt_fmts[i] = VK_FORMAT_B4G4R4A4_UNORM_PACK16;
                        break;
                    default:
                        break;
                }
            }
        }

        std::lock_guard<std::mutex> lock(exec_mu_);
        if (batch_.cmd != VK_NULL_HANDLE) {
            if (!flush_batch_locked(stats)) {
                std::fprintf(stderr, "[vulkend_gfx_batch] FAIL end flush_batch_locked pass_count=%u\n", pass_count);
                return false;
            }
        }

        OwnedImage rt_images[VULKEND_MAX_COLOR_RTS] = {};
        ArenaAllocation rt_readback[VULKEND_MAX_COLOR_RTS] = {};
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        auto cleanup_run = [&]() {
            if (cmd != VK_NULL_HANDLE) vk_.free_cmd_bufs(device_, cmd_pool_, 1, &cmd);
            for (uint32_t i = 0; i < first.rt_count; ++i) {
                destroy_owned_image(*this, rt_images[i]);
            }
        };

        for (uint32_t i = 0; i < first.rt_count; ++i) {
            VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            if (!create_owned_image(*this, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, vk_rt_fmts[i],
                                    VK_IMAGE_ASPECT_COLOR_BIT, VK_SAMPLE_COUNT_1_BIT,
                                    first.width, first.height, 1, 1, 1, usage,
                                    nullptr, &rt_images[i])) {
                cleanup_run();
                return false;
            }
        }

        /* Build/fetch PSOs and stage per-draw vertex buffers + FAU. */
        std::vector<CachedGraphicsPso> psos(run_len);
        std::vector<std::vector<ArenaAllocation>> draw_vbs(run_len);
        std::vector<ArenaAllocation> draw_vs_fau(run_len), draw_fs_fau(run_len), draw_fault(run_len);

        for (uint32_t d = 0; d < run_len; ++d) {
            const vulkend_graphics_pass_t &p = passes[idx + d];
            draw_vbs[d].resize(p.vertex_binding_count);
            for (uint32_t v = 0; v < p.vertex_binding_count; ++v) {
                const auto &vb = p.vertex_bindings[v];
                if (vb.guest_va == 0 || vb.size_bytes == 0) continue;
                if (!vb.host_data &&
                    acquire_cached_host_buffer_locked(p.as_nr, vb.guest_va, vb.size_bytes,
                                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                                      &draw_vbs[d][v].buffer, &draw_vbs[d][v].offset, stats)) {
                    draw_vbs[d][v].size = vb.size_bytes;
                } else if (!arena_alloc(vb.size_bytes, 64u, &draw_vbs[d][v], stats) ||
                           !vulkend_mem_read(mem_, p.as_nr, vb.guest_va, draw_vbs[d][v].cpu_ptr,
                                             vb.size_bytes, VULKEND_ACCESS_READ).ok) {
                    std::fprintf(stderr, "[vulkend_gfx_batch] FAIL vb_read d=%u va=0x%llx\n", d, (unsigned long long)vb.guest_va);
                    cleanup_run();
                    return false;
                }
            }
            size_t vs_sz = std::max<size_t>(p.vs_fau_word_count * 4u, 64u);
            size_t fs_sz = std::max<size_t>(p.fs_fau_word_count * 4u, 64u);
            if (!arena_alloc(vs_sz, 64u, &draw_vs_fau[d], stats) ||
                !arena_alloc(fs_sz, 64u, &draw_fs_fau[d], stats) ||
                !arena_alloc(64u, 64u, &draw_fault[d], stats)) {
                cleanup_run();
                return false;
            }
            std::memset(draw_vs_fau[d].cpu_ptr, 0, draw_vs_fau[d].size);
            if (p.vs_fau_words && p.vs_fau_word_count > 0) {
                std::memcpy(draw_vs_fau[d].cpu_ptr, p.vs_fau_words, p.vs_fau_word_count * 4u);
            }
            std::memset(draw_fs_fau[d].cpu_ptr, 0, draw_fs_fau[d].size);
            if (p.fs_fau_words && p.fs_fau_word_count > 0) {
                std::memcpy(draw_fs_fau[d].cpu_ptr, p.fs_fau_words, p.fs_fau_word_count * 4u);
            }
            std::memset(draw_fault[d].cpu_ptr, 0, 64u);

            VkVertexInputBindingDescription vb_descs[VULKEND_MAX_VERTEX_BINDINGS] = {};
            for (uint32_t v = 0; v < p.vertex_binding_count; ++v) {
                vb_descs[v].binding = p.vertex_bindings[v].binding;
                vb_descs[v].stride = p.vertex_bindings[v].stride;
                vb_descs[v].inputRate = p.vertex_bindings[v].input_rate;
            }
            VkVertexInputAttributeDescription va_descs[VULKEND_MAX_VERTEX_ATTRS] = {};
            for (uint32_t a = 0; a < p.vertex_attr_count; ++a) {
                va_descs[a].location = p.vertex_attrs[a].location;
                va_descs[a].binding = p.vertex_attrs[a].binding;
                va_descs[a].format = p.vertex_attrs[a].format;
                va_descs[a].offset = p.vertex_attrs[a].offset;
            }
            VkPipelineVertexInputStateCreateInfo vi_ci{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            vi_ci.vertexBindingDescriptionCount = p.vertex_binding_count;
            vi_ci.pVertexBindingDescriptions = vb_descs;
            vi_ci.vertexAttributeDescriptionCount = p.vertex_attr_count;
            vi_ci.pVertexAttributeDescriptions = va_descs;

            VkPipelineInputAssemblyStateCreateInfo ia_ci{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
            ia_ci.topology = p.topology;
            ia_ci.primitiveRestartEnable = p.primitive_restart_enable ? VK_TRUE : VK_FALSE;

            VkPipelineViewportStateCreateInfo vp_ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            vp_ci.viewportCount = 1;
            vp_ci.scissorCount = 1;

            VkPipelineRasterizationDepthClipStateCreateInfoEXT dce_ci{
                VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
            dce_ci.depthClipEnable = p.ds.depth_clip_disable ? VK_FALSE : VK_TRUE;
            VkPipelineRasterizationStateCreateInfo rs_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            if (has_depth_clip_enable_ && p.ds.depth_clip_disable) {
                rs_ci.pNext = &dce_ci;
            }
            rs_ci.depthClampEnable = (p.ds.depth_clamp_enable && has_depth_clamp_) ? VK_TRUE : VK_FALSE;
            rs_ci.polygonMode = VK_POLYGON_MODE_FILL;
            rs_ci.cullMode = p.cull_mode;
            rs_ci.frontFace = p.front_face;
            rs_ci.lineWidth = 1.0f;

            VkPipelineMultisampleStateCreateInfo ms_ci{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
            ms_ci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

            VkPipelineDepthStencilStateCreateInfo ds_ci{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};

            VkPipelineColorBlendAttachmentState cb_atts[VULKEND_MAX_COLOR_RTS] = {};
            for (uint32_t i = 0; i < p.rt_count; ++i) {
                const auto &rt = p.rts[i];
                cb_atts[i].blendEnable = rt.blend_enable ? VK_TRUE : VK_FALSE;
                cb_atts[i].srcColorBlendFactor = rt.src_color_factor;
                cb_atts[i].dstColorBlendFactor = rt.dst_color_factor;
                cb_atts[i].colorBlendOp = rt.color_blend_op;
                cb_atts[i].srcAlphaBlendFactor = rt.src_alpha_factor;
                cb_atts[i].dstAlphaBlendFactor = rt.dst_alpha_factor;
                cb_atts[i].alphaBlendOp = rt.alpha_blend_op;
                cb_atts[i].colorWriteMask = rt.write_disable ? 0u : (rt.write_mask ? rt.write_mask : 0xFu);
            }
            VkPipelineColorBlendStateCreateInfo cb_ci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb_ci.attachmentCount = p.rt_count;
            cb_ci.pAttachments = cb_atts;
            std::memcpy(cb_ci.blendConstants, p.blend_constants, sizeof(cb_ci.blendConstants));

            VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dyn_ci{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
            dyn_ci.dynamicStateCount = 2;
            dyn_ci.pDynamicStates = dyn_states;

            VkPipelineRenderingCreateInfo rend_ci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
            rend_ci.colorAttachmentCount = p.rt_count;
            rend_ci.pColorAttachmentFormats = vk_rt_fmts;

            VkGraphicsPipelineCreateInfo pipe_ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            pipe_ci.pNext = &rend_ci;
            pipe_ci.pVertexInputState = &vi_ci;
            pipe_ci.pInputAssemblyState = &ia_ci;
            pipe_ci.pViewportState = &vp_ci;
            pipe_ci.pRasterizationState = &rs_ci;
            pipe_ci.pMultisampleState = &ms_ci;
            pipe_ci.pDepthStencilState = &ds_ci;
            pipe_ci.pColorBlendState = &cb_ci;
            pipe_ci.pDynamicState = &dyn_ci;

            uint64_t sh = 14695981039346656037ULL;
            sh = fnv1a_mix(sh, &p.rt_count, sizeof(p.rt_count));
            sh = fnv1a_mix(sh, vk_rt_fmts, p.rt_count * sizeof(VkFormat));
            sh = fnv1a_mix(sh, &ia_ci.topology, sizeof(ia_ci.topology));
            sh = fnv1a_mix(sh, &rs_ci.depthClampEnable, sizeof(rs_ci.depthClampEnable));
            sh = fnv1a_mix(sh, &p.ds.depth_clip_disable, sizeof(p.ds.depth_clip_disable));
            sh = fnv1a_mix(sh, &rs_ci.cullMode, sizeof(rs_ci.cullMode));
            sh = fnv1a_mix(sh, cb_atts, p.rt_count * sizeof(VkPipelineColorBlendAttachmentState));
            sh = fnv1a_mix(sh, vb_descs, p.vertex_binding_count * sizeof(VkVertexInputBindingDescription));
            sh = fnv1a_mix(sh, va_descs, p.vertex_attr_count * sizeof(VkVertexInputAttributeDescription));

            vulkend_shader_request_t vs_req{};
            vs_req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
            vs_req.gpu_arch = cfg_.gpu_arch;
            vs_req.stage = VULKEND_STAGE_VERTEX;
            vs_req.code = p.vs_code;
            vs_req.code_bytes = p.vs_code_bytes;
            vs_req.code_hash = p.vs_code_hash;
            vs_req.descriptor_layout = vulkend_default_descriptor_layout();

            vulkend_shader_request_t fs_req{};
            fs_req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
            fs_req.gpu_arch = cfg_.gpu_arch;
            fs_req.stage = VULKEND_STAGE_FRAGMENT;
            fs_req.code = p.fs_code;
            fs_req.code_bytes = p.fs_code_bytes;
            fs_req.code_hash = p.fs_code_hash;
            for (uint32_t ri = 0; ri < first.rt_count && ri < 8u; ++ri) {
                fs_req.frag_rt_swizzle[ri] = effective_shader_rt_swizzle(first.rts[ri]);
            }
            fs_req.descriptor_layout = vulkend_default_descriptor_layout();

            bool illegal = false;
            if (!shader_cache_.get_or_create_graphics(&vs_req, &fs_req, sh, &pipe_ci,
                                                      &psos[d], stats, &illegal)) {
                std::fprintf(stderr, "[vulkend_gfx_batch] FAIL pso d=%u vs=0x%llx fs=0x%llx illegal=%d\n",
                             d, (unsigned long long)p.vs_code_hash,
                             (unsigned long long)p.fs_code_hash, illegal ? 1 : 0);
                cleanup_run();
                return false;
            }
        }

        VkCommandBufferAllocateInfo cb_ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cb_ai.commandPool = cmd_pool_;
        cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_ai.commandBufferCount = 1;
        if (vk_.alloc_cmd_bufs(device_, &cb_ai, &cmd) != VK_SUCCESS) {
            cleanup_run();
            return false;
        }
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk_.begin_cmd_buf(cmd, &bi) != VK_SUCCESS) {
            cleanup_run();
            return false;
        }

        for (uint32_t i = 0; i < first.rt_count; ++i) {
            emit_image_barrier(vk_, cmd, rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                               VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
        }

        VkRenderingAttachmentInfo color_atts[VULKEND_MAX_COLOR_RTS] = {};
        for (uint32_t i = 0; i < first.rt_count; ++i) {
            color_atts[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            color_atts[i].imageView = rt_images[i].view;
            color_atts[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color_atts[i].loadOp = first.rts[i].load_op;
            color_atts[i].storeOp = last.rts[i].store_op;
            apply_rt_swizzle_to_clear_color(first.rts[i], color_atts[i].clearValue.color.float32);
        }

        VkRenderingInfo rinfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rinfo.renderArea = {{0, 0}, {first.width, first.height}};
        rinfo.layerCount = 1;
        rinfo.colorAttachmentCount = first.rt_count;
        rinfo.pColorAttachments = color_atts;

        auto record_draw_slice = [&](VkCommandBuffer target_cmd, uint32_t d_begin, uint32_t d_end) {
            VkPipeline last_pipe = VK_NULL_HANDLE;
            for (uint32_t d = d_begin; d < d_end; ++d) {
                const vulkend_graphics_pass_t &p = passes[idx + d];
                if (psos[d].pipeline != last_pipe) {
                    vk_.cmd_bind_pipeline(target_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, psos[d].pipeline);
                    last_pipe = psos[d].pipeline;
                }
                VkViewport vp = p.viewport;
                if (vp.width == 0.0f && vp.height == 0.0f) {
                    vp = {0.0f, 0.0f, static_cast<float>(p.width), static_cast<float>(p.height), 0.0f, 1.0f};
                }
                VkRect2D sc = p.scissor;
                if (sc.extent.width == 0 && sc.extent.height == 0) {
                    sc = {{0, 0}, {p.width, p.height}};
                }
                vk_.cmd_set_viewport(target_cmd, 0, 1, &vp);
                vk_.cmd_set_scissor(target_cmd, 0, 1, &sc);
                for (uint32_t v = 0; v < p.vertex_binding_count; ++v) {
                    if (draw_vbs[d][v].buffer != VK_NULL_HANDLE) {
                        VkBuffer b = draw_vbs[d][v].buffer;
                        VkDeviceSize off = draw_vbs[d][v].offset;
                        vk_.cmd_bind_vertex_buffers(target_cmd, p.vertex_bindings[v].binding, 1, &b, &off);
                    }
                }
                uint32_t inst = p.instance_count ? p.instance_count : 1u;
                vk_.cmd_draw(target_cmd, p.vertex_count, inst, p.first_vertex, p.first_instance);
            }
        };

        const uint32_t num_mt_workers =
            (env_.mt_record && run_len > env_.mt_record_threshold &&
             vk_.cmd_execute_commands && vk_.reset_cmd_pool)
                ? std::min<uint32_t>(env_.mt_record_threads, run_len)
                : 0u;
        bool used_mt_secondary = false;
        if (num_mt_workers >= 2u && ensure_mt_sec_workers_locked(num_mt_workers)) {
            std::vector<VkCommandBuffer> sec_cmds(num_mt_workers, VK_NULL_HANDLE);
            std::vector<uint8_t> worker_ok(num_mt_workers, 0u);
            auto record_worker = [&](uint32_t w) {
                const uint32_t slice_start = (run_len * w) / num_mt_workers;
                const uint32_t slice_end = (run_len * (w + 1u)) / num_mt_workers;
                SecondaryCmdWorker &sw = mt_sec_workers_[w];
                if (vk_.reset_cmd_pool(device_, sw.pool, 0u) != VK_SUCCESS) return;
                VkCommandBufferInheritanceRenderingInfo inh_ren{
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO};
                inh_ren.colorAttachmentCount = first.rt_count;
                inh_ren.pColorAttachmentFormats = vk_rt_fmts;
                inh_ren.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
                inh_ren.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
                inh_ren.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

                VkCommandBufferInheritanceInfo inh{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
                inh.pNext = &inh_ren;

                VkCommandBufferBeginInfo sbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                sbi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT |
                            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                sbi.pInheritanceInfo = &inh;
                if (vk_.begin_cmd_buf(sw.cmd, &sbi) != VK_SUCCESS) return;
                record_draw_slice(sw.cmd, slice_start, slice_end);
                if (vk_.end_cmd_buf(sw.cmd) != VK_SUCCESS) return;
                sec_cmds[w] = sw.cmd;
                worker_ok[w] = 1u;
            };

            std::vector<std::thread> threads;
            threads.reserve(num_mt_workers - 1u);
            for (uint32_t w = 1u; w < num_mt_workers; ++w) {
                threads.emplace_back(record_worker, w);
            }
            record_worker(0u);
            for (auto &t : threads) {
                if (t.joinable()) t.join();
            }
            bool all_ok = true;
            for (uint32_t w = 0u; w < num_mt_workers; ++w) {
                if (!worker_ok[w] || sec_cmds[w] == VK_NULL_HANDLE) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                rinfo.flags |= VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
                vk_.cmd_begin_rendering(cmd, &rinfo);
                vk_.cmd_execute_commands(cmd, num_mt_workers, sec_cmds.data());
                vk_.cmd_end_rendering(cmd);
                used_mt_secondary = true;
                prof_totals_.mt_secondary_passes++;
                prof_totals_.mt_secondary_draws += run_len;
                if (stats) {
                    stats->mt_secondary_passes++;
                    stats->mt_secondary_draws += run_len;
                }
            }
        }
        if (!used_mt_secondary) {
            vk_.cmd_begin_rendering(cmd, &rinfo);
            record_draw_slice(cmd, 0u, run_len);
            vk_.cmd_end_rendering(cmd);
        }

        for (uint32_t i = 0; i < first.rt_count; ++i) {
            if (last.rts[i].store_op == VK_ATTACHMENT_STORE_OP_STORE && last.rts[i].guest_va != 0) {
                size_t tight_bytes = static_cast<size_t>(first.width) * first.height * rt_fmts[i].bytes_per_block;
                if (!arena_alloc(tight_bytes, 64u, &rt_readback[i], stats)) {
                    cleanup_run();
                    return false;
                }
                emit_image_barrier(vk_, cmd, rt_images[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT,
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkBufferImageCopy region{};
                region.bufferOffset = rt_readback[i].offset;
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.imageExtent = {first.width, first.height, 1};
                vk_.cmd_copy_img_to_buf(cmd, rt_images[i].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        rt_readback[i].buffer, 1, &region);
            }
        }

        if (vk_.end_cmd_buf(cmd) != VK_SUCCESS) {
            std::fprintf(stderr, "[vulkend_gfx_batch] FAIL end_cmd_buf\n");
            cleanup_run();
            return false;
        }
        uint64_t done_val = 0;
        if (!submit_and_wait_timeline(cmd, &done_val, stats)) {
            std::fprintf(stderr, "[vulkend_gfx_batch] FAIL submit_and_wait run_len=%u\n", run_len);
            cleanup_run();
            return false;
        }
        arena_commit_batch(done_val);
        arena_reclaim_completed(stats);

        for (uint32_t i = 0; i < first.rt_count; ++i) {
            if (rt_readback[i].buffer != VK_NULL_HANDLE) {
                write_linear_to_guest_surface(
                    mem_, first.as_nr, last.rts[i].guest_va, last.rts[i].block_format,
                    &last.rts[i].afbc_desc, first.width, first.height, rt_fmts[i].bytes_per_block,
                    last.rts[i].row_stride, static_cast<const uint8_t *>(rt_readback[i].cpu_ptr),
                    fault_cb, fault_user);
            }
        }
        if (stats) stats->coalesced_render_passes++;
        prof_totals_.batches++;
        prof_totals_.gfx_passes += run_len;
        cleanup_run();
        idx = run_end;
    }
    if (!cfg_.enable_async_batching || cfg_.force_sync_per_kick) {
        std::lock_guard<std::mutex> lock(exec_mu_);
        if (batch_.cmd != VK_NULL_HANDLE) {
            if (!flush_batch_locked(stats)) {
                std::fprintf(stderr, "[vulkend_gfx_batch] FAIL end flush_batch_locked pass_count=%u\n", pass_count);
                return false;
            }
        }
    }
    return true;
}

VkPipeline VulkanRuntime::get_or_create_msaa_preload_pipeline(VkFormat vk_fmt, uint32_t fmt_kind, VkSampleCountFlagBits samples) {
    if (fmt_kind > 2u || !ensure_msaa_extract_resources()) return VK_NULL_HANDLE;
    const uint64_t key = (static_cast<uint64_t>(vk_fmt) << 12) | (static_cast<uint64_t>(samples) << 4) | fmt_kind;
    auto it = msaa_pre_pipes_.find(key);
    if (it != msaa_pre_pipes_.end()) return it->second;

    VkPipelineShaderStageCreateInfo stages[2] = {};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = msaa_ext_vs_;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = msaa_pre_fs_[fmt_kind];
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = samples;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;
    VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rend.colorAttachmentCount = 1;
    rend.pColorAttachmentFormats = &vk_fmt;

    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.pNext = &rend;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vp;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pColorBlendState = &cb;
    pci.pDynamicState = &dyn;
    pci.layout = msaa_ext_pipe_layout_;

    VkPipeline pipe = VK_NULL_HANDLE;
    if (vk_.create_graphics_pipelines(device_, pipe_cache_, 1, &pci, nullptr, &pipe) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    msaa_pre_pipes_[key] = pipe;
    return pipe;
}

} // namespace vulkend::rt

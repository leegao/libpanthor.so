#include "vulkend/vulkend.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend_runtime_internal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);\
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

static void test_mali_format_table() {
    size_t n = vulkend_supported_format_count();
    CHECK(n >= 100u);

    vulkend_format_info_t info{};
    CHECK(vulkend_lookup_mali_format(187, false, &info) == VULKEND_FAULT_NONE);
    CHECK(info.vk_format == VK_FORMAT_R8G8B8A8_UNORM && info.bytes_per_block == 4);

    CHECK(vulkend_lookup_mali_format(187, true, &info) == VULKEND_FAULT_NONE);
    CHECK(info.vk_format == VK_FORMAT_R8G8B8A8_SRGB && info.is_srgb);

    CHECK(vulkend_lookup_mali_format(76, false, &info) == VULKEND_FAULT_NONE);
    CHECK(info.vk_format == VK_FORMAT_D32_SFLOAT && info.is_depth && !info.is_stencil);

    CHECK(vulkend_lookup_mali_format(78, false, &info) == VULKEND_FAULT_NONE);
    CHECK(info.vk_format == VK_FORMAT_D24_UNORM_S8_UINT && info.is_depth && info.is_stencil);

    CHECK(vulkend_lookup_mali_format(22, true, &info) == VULKEND_FAULT_NONE);
    CHECK(info.vk_format == VK_FORMAT_ASTC_4x4_SRGB_BLOCK && info.is_compressed);

    CHECK(vulkend_lookup_mali_format(191, false, &info) == VULKEND_FAULT_NONE);
    CHECK(info.vk_format == VK_FORMAT_R32G32B32A32_SFLOAT && info.bytes_per_block == 16);

    // Zero silent RGBA8 fallback: unknown/reserved codes must trap with VULKEND_FAULT_DATA_INVALID
    CHECK(vulkend_lookup_mali_format(0, false, &info) == VULKEND_FAULT_DATA_INVALID);
    CHECK(vulkend_lookup_mali_format(999, false, &info) == VULKEND_FAULT_DATA_INVALID);
    CHECK(vulkend_lookup_mali_format(167, true, &info) == VULKEND_FAULT_DATA_INVALID);

    std::printf("  [OK] Mali format table: %zu distinct hardware codes + sRGB + 0 silent fallback\n", n);
}

static void test_morton_all_bpps_and_non_pot() {
    bool seen[256] = {};
    for (uint32_t y = 0; y < 16; ++y) {
        for (uint32_t x = 0; x < 16; ++x) {
            uint32_t idx = vulkend_morton_16x16_index(x, y);
            CHECK(idx < 256 && !seen[idx]);
            seen[idx] = true;
        }
    }

    const uint32_t bpps[] = {1, 2, 4, 8, 16};
    const uint32_t dims[][2] = {{16, 16}, {37, 29}, {19, 17}, {64, 33}};
    for (uint32_t bpp : bpps) {
        for (const auto &d : dims) {
            uint32_t w = d[0], h = d[1];
            uint32_t stride = w * bpp + 13u; // Non-aligned padded linear row stride
            uint32_t tx = (w + 15u) / 16u, ty = (h + 15u) / 16u;
            std::vector<uint8_t> linear_in(static_cast<size_t>(h) * stride, 0xA5);
            std::vector<uint8_t> tiled(static_cast<size_t>(tx) * ty * 256u * bpp, 0x00);
            std::vector<uint8_t> linear_out(static_cast<size_t>(h) * stride, 0xA5);

            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    for (uint32_t b = 0; b < bpp; ++b) {
                        linear_in[y * stride + x * bpp + b] =
                            static_cast<uint8_t>((x * 7u + y * 13u + b * 31u + 1u) & 0xFFu);
                    }
                }
            }
            CHECK(vulkend_morton_retile(linear_in.data(), linear_in.size(),
                                        tiled.data(), tiled.size(), w, h, bpp, stride) == VULKEND_FAULT_NONE);
            CHECK(vulkend_morton_detile(tiled.data(), tiled.size(),
                                        linear_out.data(), linear_out.size(), w, h, bpp, stride) == VULKEND_FAULT_NONE);
            CHECK(linear_in == linear_out);
        }
    }

    uint8_t buf[64] = {};
    CHECK(vulkend_morton_detile(buf, sizeof(buf), buf, sizeof(buf), 16, 16, 3, 48) == VULKEND_FAULT_DATA_INVALID);
    CHECK(vulkend_morton_detile(buf, 16, buf, sizeof(buf), 16, 16, 4, 64) == VULKEND_FAULT_DATA_INVALID);
    std::printf("  [OK] Morton 16x16 U-interleaved round-trips across 1/2/4/8/16 Bpp & non-PoT strides\n");
}

static void test_afbc_and_afrc() {
    const vulkend_afbc_desc_t configs[] = {
        {32, 32, 4, VULKEND_AFBC_SB_16X16, false, false, false},
        {32, 32, 4, VULKEND_AFBC_SB_16X16, true,  false, false},
        {32, 32, 4, VULKEND_AFBC_SB_16X16, true,  false, true},
        {64, 16, 4, VULKEND_AFBC_SB_32X8,  true,  false, false},
        {37, 29, 4, VULKEND_AFBC_SB_16X16, true,  false, true},
        {1,  1,  4, VULKEND_AFBC_SB_16X16, false, false, true},
    };
    for (const auto &cfg : configs) {
        uint32_t stride = cfg.width * cfg.bpp;
        std::vector<uint8_t> src(static_cast<size_t>(cfg.height) * stride, 0);
        for (uint32_t y = 0; y < cfg.height; ++y) {
            for (uint32_t x = 0; x < cfg.width; ++x) {
                uint8_t *p = &src[y * stride + x * 4u];
                if (x < 16 && y < 16) {
                    p[0] = 0x10; p[1] = 0x80; p[2] = 0xC0; p[3] = 0xFF;
                } else {
                    p[0] = static_cast<uint8_t>((x * 5u) & 0xFFu);
                    p[1] = static_cast<uint8_t>((y * 7u) & 0xFFu);
                    p[2] = static_cast<uint8_t>((x ^ y) & 0xFFu);
                    p[3] = 0xFE;
                }
            }
        }
        size_t hdr_b = 0, body_off = 0, total_b = 0;
        CHECK(vulkend_afbc_calc_layout(&cfg, &hdr_b, &body_off, &total_b) == VULKEND_FAULT_NONE);
        std::vector<uint8_t> afbc(total_b, 0);
        std::vector<uint8_t> dst(src.size(), 0);
        CHECK(vulkend_afbc_encode(&cfg, src.data(), stride, afbc.data(), afbc.size()) == VULKEND_FAULT_NONE);
        CHECK(vulkend_afbc_decode(&cfg, afbc.data(), afbc.size(), dst.data(), stride) == VULKEND_FAULT_NONE);
        CHECK(src == dst);

        // Corrupt delta-compressed AFBC subblock (sz_code=4 too small for 4-channel header+base=6B) -> must trap
        {
            std::vector<uint8_t> bad_delta = afbc;
            uint32_t valid_off = static_cast<uint32_t>(body_off);
            std::memcpy(bad_delta.data(), &valid_off, 4);
            bad_delta[4] = static_cast<uint8_t>((bad_delta[4] & 0xC0u) | 4u);
            CHECK(vulkend_afbc_decode(&cfg, bad_delta.data(), bad_delta.size(), dst.data(), stride) == VULKEND_FAULT_DATA_INVALID);
        }

        // Corrupt header test -> must trap with VULKEND_FAULT_DATA_INVALID
        uint32_t bad_off = static_cast<uint32_t>(afbc.size() + 4096u);
        std::memcpy(afbc.data(), &bad_off, 4);
        afbc[4] = 1;
        CHECK(vulkend_afbc_decode(&cfg, afbc.data(), afbc.size(), dst.data(), stride) == VULKEND_FAULT_DATA_INVALID);
    }

    // AFBC v1.2+ spec solid-color header (payload_off==0, hdr[4..7]==0, color in hdr[8..11], raw even when ytr=true)
    for (bool ytr_flag : {false, true}) {
        vulkend_afbc_desc_t scfg{16, 16, 4, VULKEND_AFBC_SB_16X16, ytr_flag, false, false};
        size_t hdr_b = 0, body_off = 0, total_b = 0;
        CHECK(vulkend_afbc_calc_layout(&scfg, &hdr_b, &body_off, &total_b) == VULKEND_FAULT_NONE);
        std::vector<uint8_t> spec_afbc(body_off, 0u);
        spec_afbc[8] = 0x12; spec_afbc[9] = 0x34; spec_afbc[10] = 0x56; spec_afbc[11] = 0xFF;
        std::vector<uint8_t> out(16u * 16u * 4u, 0u);
        CHECK(vulkend_afbc_decode(&scfg, spec_afbc.data(), spec_afbc.size(), out.data(), 16u * 4u) == VULKEND_FAULT_NONE);
        for (size_t i = 0; i < 256u; ++i) {
            CHECK(out[i * 4u + 0] == 0x12 && out[i * 4u + 1] == 0x34 &&
                  out[i * 4u + 2] == 0x56 && out[i * 4u + 3] == 0xFF);
        }
    }

    vulkend_afrc_desc_t afrc_desc{32, 32, 3 /*R8G8B8A8_SCAN*/, VULKEND_AFRC_BS_32};
    uint32_t cu_b = 0, tx = 0, ty = 0;
    size_t req = 0;
    CHECK(vulkend_afrc_calc_layout(&afrc_desc, &cu_b, &tx, &ty, &req) == VULKEND_FAULT_NONE);
    CHECK(cu_b == 32 && tx == 8 && ty == 8 && req == 2048);
    std::vector<uint8_t> afrc_buf(req, 0);
    afrc_buf[0] = 0xAA; afrc_buf[1] = 0xBB; afrc_buf[2] = 0xCC; afrc_buf[3] = 0xDD;
    std::vector<uint8_t> afrc_out(32 * 32 * 4, 0);
    // Phase 0 fail-loud: AFRC decode must reject with VULKEND_FAULT_DATA_INVALID instead of DC broadcast.
    CHECK(vulkend_afrc_decode(&afrc_desc, afrc_buf.data(), afrc_buf.size(), afrc_out.data(), 32 * 4) == VULKEND_FAULT_DATA_INVALID);
    CHECK(vulkend_afrc_decode(&afrc_desc, afrc_buf.data(), 16, afrc_out.data(), 32 * 4) == VULKEND_FAULT_DATA_INVALID);

    // Delta-compressed AFBC round-trip across 16/32/64/128 bpp (2/4/8/16 Bpp) + split_block + YTR
    for (uint32_t bpp : {2u, 4u, 8u, 16u}) {
        vulkend_afbc_desc_t dcfg{32, 16, bpp, VULKEND_AFBC_SB_16X16, (bpp == 4u), true, true};
        size_t hdr_b = 0, body_off = 0, total_b = 0;
        CHECK(vulkend_afbc_calc_layout(&dcfg, &hdr_b, &body_off, &total_b) == VULKEND_FAULT_NONE);
        uint32_t stride = dcfg.width * bpp;
        std::vector<uint8_t> src(static_cast<size_t>(dcfg.height) * stride, 0u);
        for (uint32_t y = 0; y < dcfg.height; ++y) {
            for (uint32_t x = 0; x < dcfg.width; ++x) {
                uint8_t *p = &src[y * stride + x * bpp];
                for (uint32_t c = 0; c < bpp; ++c) {
                    // Vary low channels with small delta range [0..3] so even 128-bit (16 Bpp) subblocks fit in <=63B
                    uint32_t d = (c < 4u) ? ((x & 3u) ^ (y & 3u)) : 0u;
                    p[c] = static_cast<uint8_t>(100u + c * 7u + d);
                }
            }
        }
        std::vector<uint8_t> enc(total_b, 0u);
        std::vector<uint8_t> dec(src.size(), 0u);
        CHECK(vulkend_afbc_encode(&dcfg, src.data(), stride, enc.data(), enc.size()) == VULKEND_FAULT_NONE);
        // Verify at least one subblock used delta compression (sz_code >= 2)
        uint32_t sz0 = 0u, off0 = 0u, bytes0 = 0u;
        CHECK(vulkend_afbc_subblock_info(enc.data(), 0u, bpp, &sz0, &off0, &bytes0) == VULKEND_FAULT_NONE);
        CHECK(sz0 >= 2u && sz0 <= 63u);
        CHECK(vulkend_afbc_decode(&dcfg, enc.data(), enc.size(), dec.data(), stride) == VULKEND_FAULT_NONE);
        CHECK(src == dec);
    }

    std::printf("  [OK] AFBC v1.0-v1.3 (solid/uncomp/delta-compressed 16-128bpp/YTR/split/tiled/corrupt-trap) & AFRC fail-loud verified\n");
}

static void test_lavapipe_image_roundtrip() {
    vulkend_config_t cfg{};
    vulkend::rt::VulkanRuntime rt;
    if (!rt.init(&cfg, nullptr)) {
        std::printf("  [SKIP] Lavapipe unavailable in environment\n");
        return;
    }

    const auto &vk = rt.vk();
    VkDevice dev = rt.device();
    auto pCreateImage = reinterpret_cast<PFN_vkCreateImage>(vk.get_dev_proc(dev, "vkCreateImage"));
    auto pDestroyImage = reinterpret_cast<PFN_vkDestroyImage>(vk.get_dev_proc(dev, "vkDestroyImage"));
    auto pGetImgMemReq = reinterpret_cast<PFN_vkGetImageMemoryRequirements>(vk.get_dev_proc(dev, "vkGetImageMemoryRequirements"));
    auto pBindImgMem = reinterpret_cast<PFN_vkBindImageMemory>(vk.get_dev_proc(dev, "vkBindImageMemory"));
    auto pCopyBufToImg = reinterpret_cast<PFN_vkCmdCopyBufferToImage>(vk.get_dev_proc(dev, "vkCmdCopyBufferToImage"));
    auto pCopyImgToBuf = reinterpret_cast<PFN_vkCmdCopyImageToBuffer>(vk.get_dev_proc(dev, "vkCmdCopyImageToBuffer"));
    auto pFreeCmdBufs = reinterpret_cast<PFN_vkFreeCommandBuffers>(vk.get_dev_proc(dev, "vkFreeCommandBuffers"));
    CHECK(pCreateImage && pDestroyImage && pGetImgMemReq && pBindImgMem && pCopyBufToImg && pCopyImgToBuf);

    const uint32_t W = 32, H = 32, BPP = 4;
    const size_t img_bytes = W * H * BPP;
    std::vector<uint8_t> linear_ref(img_bytes);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            size_t o = (y * W + x) * 4u;
            linear_ref[o + 0] = static_cast<uint8_t>(x * 8u);
            linear_ref[o + 1] = static_cast<uint8_t>(y * 8u);
            linear_ref[o + 2] = static_cast<uint8_t>((x + y) * 4u);
            linear_ref[o + 3] = 0xFFu;
        }
    }
    std::vector<uint8_t> mali_tiled(img_bytes, 0);
    CHECK(vulkend_morton_retile(linear_ref.data(), img_bytes, mali_tiled.data(), img_bytes, W, H, BPP, W * BPP) == VULKEND_FAULT_NONE);
    std::vector<uint8_t> upload_linear(img_bytes, 0);
    CHECK(vulkend_morton_detile(mali_tiled.data(), img_bytes, upload_linear.data(), img_bytes, W, H, BPP, W * BPP) == VULKEND_FAULT_NONE);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = img_bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer src_buf = VK_NULL_HANDLE, dst_buf = VK_NULL_HANDLE;
    CHECK(vk.create_buffer(dev, &bci, nullptr, &src_buf) == VK_SUCCESS);
    CHECK(vk.create_buffer(dev, &bci, nullptr, &dst_buf) == VK_SUCCESS);

    VkMemoryRequirements breq{};
    vk.get_buf_mem_req(dev, src_buf, &breq);
    uint32_t mem_idx = rt.find_memory_type(
        breq.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    CHECK(mem_idx != UINT32_MAX);

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = breq.size;
    mai.memoryTypeIndex = mem_idx;
    VkDeviceMemory src_mem = VK_NULL_HANDLE, dst_mem = VK_NULL_HANDLE;
    CHECK(vk.alloc_mem(dev, &mai, nullptr, &src_mem) == VK_SUCCESS);
    CHECK(vk.alloc_mem(dev, &mai, nullptr, &dst_mem) == VK_SUCCESS);
    CHECK(vk.bind_buf_mem(dev, src_buf, src_mem, 0) == VK_SUCCESS);
    CHECK(vk.bind_buf_mem(dev, dst_buf, dst_mem, 0) == VK_SUCCESS);

    void *mapped = nullptr;
    CHECK(vk.map_mem(dev, src_mem, 0, img_bytes, 0, &mapped) == VK_SUCCESS);
    std::memcpy(mapped, upload_linear.data(), img_bytes);
    vk.unmap_mem(dev, src_mem);

    vulkend_format_info_t fmt{};
    CHECK(vulkend_lookup_mali_format(187 /*RGBA8_UNORM*/, false, &fmt) == VULKEND_FAULT_NONE);
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt.vk_format;
    ici.extent = {W, H, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage img = VK_NULL_HANDLE;
    CHECK(pCreateImage(dev, &ici, nullptr, &img) == VK_SUCCESS);

    VkMemoryRequirements ireq{};
    pGetImgMemReq(dev, img, &ireq);
    uint32_t imem_idx = rt.find_memory_type(ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (imem_idx == UINT32_MAX) imem_idx = mem_idx;
    VkMemoryAllocateInfo imai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    imai.allocationSize = ireq.size;
    imai.memoryTypeIndex = imem_idx;
    VkDeviceMemory img_mem = VK_NULL_HANDLE;
    CHECK(vk.alloc_mem(dev, &imai, nullptr, &img_mem) == VK_SUCCESS);
    CHECK(pBindImgMem(dev, img, img_mem, 0) == VK_SUCCESS);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = rt.cmd_pool();
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    CHECK(vk.alloc_cmd_bufs(dev, &cbai, &cmd) == VK_SUCCESS);

    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CHECK(vk.begin_cmd_buf(cmd, &cbi) == VK_SUCCESS);

    VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b1.image = img;
    b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vk.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 0, nullptr, 0, nullptr, 1, &b1);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {W, H, 1};
    pCopyBufToImg(cmd, src_buf, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    VkImageMemoryBarrier b2 = b1;
    b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b2.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b2.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vk.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 0, nullptr, 0, nullptr, 1, &b2);

    pCopyImgToBuf(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_buf, 1, &region);
    CHECK(vk.end_cmd_buf(cmd) == VK_SUCCESS);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    CHECK(vk.queue_submit(rt.queue(), 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
    CHECK(vk.queue_wait_idle(rt.queue()) == VK_SUCCESS);

    std::vector<uint8_t> readback_linear(img_bytes, 0);
    CHECK(vk.map_mem(dev, dst_mem, 0, img_bytes, 0, &mapped) == VK_SUCCESS);
    std::memcpy(readback_linear.data(), mapped, img_bytes);
    vk.unmap_mem(dev, dst_mem);

    std::vector<uint8_t> readback_tiled(img_bytes, 0);
    CHECK(vulkend_morton_retile(readback_linear.data(), img_bytes, readback_tiled.data(), img_bytes, W, H, BPP, W * BPP) == VULKEND_FAULT_NONE);
    CHECK(readback_tiled == mali_tiled);

    if (pFreeCmdBufs) pFreeCmdBufs(dev, rt.cmd_pool(), 1, &cmd);
    pDestroyImage(dev, img, nullptr);
    vk.free_mem(dev, img_mem, nullptr);
    vk.destroy_buffer(dev, src_buf, nullptr);
    vk.destroy_buffer(dev, dst_buf, nullptr);
    vk.free_mem(dev, src_mem, nullptr);
    vk.free_mem(dev, dst_mem, nullptr);
    rt.destroy();
    std::printf("  [OK] Live Lavapipe vkCmdCopyImageToBuffer <-> Mali Morton round-trip bit-exact\n");
}

static void test_ddk_vkcube_rt_capture() {
    const char *path = std::getenv("VULKEND_VKCUBE_RT_PATH");
    if (!path || !path[0]) {
        path = "/working_dir/c_1f0585a02792a494/artifacts/valhall2vulkan_ref/tests/data/vkcube_frame1/rt_color_after.bin";
    }
    FILE *f = std::fopen(path, "rb");
    if (!f) {
        std::printf("  [SKIP] vkcube_frame1/rt_color_after.bin not present\n");
        return;
    }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    CHECK(sz >= 512 * 352 * 4);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    CHECK(std::fread(buf.data(), 1, buf.size(), f) == buf.size());
    std::fclose(f);

    const uint32_t W = 512, H = 352, BPP = 4;
    const size_t bytes = W * H * BPP;
    std::vector<uint8_t> linear(bytes), retiled(bytes);
    CHECK(vulkend_morton_detile(buf.data(), bytes, linear.data(), bytes, W, H, BPP, W * BPP) == VULKEND_FAULT_NONE);
    CHECK(vulkend_morton_retile(linear.data(), bytes, retiled.data(), bytes, W, H, BPP, W * BPP) == VULKEND_FAULT_NONE);
    CHECK(std::memcmp(buf.data(), retiled.data(), bytes) == 0);
    std::printf("  [OK] DDK r54p3 vkcube_frame1/rt_color_after.bin (%ld B) Morton round-trip bit-exact\n", sz);
}


static void test_etc2_and_ycbcr_decoders() {
    // 1. ETC2 RGB8 Differential mode: solid (R=16->132, G=8->66, B=24->198) with modifier table 0 (+2)
    {
        uint8_t blk[8] = {
            static_cast<uint8_t>((16u << 3) | 0u), // r0=16, dr=0
            static_cast<uint8_t>((8u << 3)  | 0u), // g0=8, dg=0
            static_cast<uint8_t>((24u << 3) | 0u), // b0=24, db=0
            0x02u,                                 // tbl0=0, tbl1=0, diff=1, flip=0
            0x00u, 0x00u, 0x00u, 0x00u             // all pixel indices = 0 (+2 modifier)
        };
        uint8_t rgba[4 * 4 * 4] = {};
        CHECK(vulkend_decode_etc2_rgba8(blk, sizeof(blk), 4, 4, false, rgba, 16) == VULKEND_FAULT_NONE);
        for (uint32_t i = 0; i < 16u; ++i) {
            CHECK(rgba[i * 4u + 0u] == 134u);
            CHECK(rgba[i * 4u + 1u] == 68u);
            CHECK(rgba[i * 4u + 2u] == 200u);
            CHECK(rgba[i * 4u + 3u] == 255u);
        }
    }

    // 2. ETC2 RGBA8 (EAC alpha + ETC2 RGB8): base_alpha=200, mult=0 -> all alpha=200
    {
        uint8_t blk[16] = {
            200u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, // EAC alpha = 200
            static_cast<uint8_t>((31u << 3) | 0u), 0x00u, 0x00u, 0x02u, // R=255, G=0, B=0
            0x00u, 0x00u, 0x00u, 0x00u
        };
        uint8_t rgba[4 * 4 * 4] = {};
        CHECK(vulkend_decode_etc2_rgba8(blk, sizeof(blk), 4, 4, true, rgba, 16) == VULKEND_FAULT_NONE);
        for (uint32_t i = 0; i < 16u; ++i) {
            CHECK(rgba[i * 4u + 0u] == 255u && rgba[i * 4u + 1u] == 2u &&
                  rgba[i * 4u + 2u] == 2u && rgba[i * 4u + 3u] == 200u);
        }
        // Truncated buffer must fail loud
        CHECK(vulkend_decode_etc2_rgba8(blk, 8, 4, 4, true, rgba, 16) == VULKEND_FAULT_DATA_INVALID);
    }

    // 3. YCbCr NV12 and I420 neutral gray (Y=128, U=128, V=128) full-range -> RGB=(128,128,128,255)
    {
        uint8_t y_plane[4 * 4];
        std::memset(y_plane, 128, sizeof(y_plane));
        uint8_t uv_nv12[2 * 4] = {128, 128, 128, 128, 128, 128, 128, 128};
        uint8_t u_i420[4] = {128, 128, 128, 128};
        uint8_t v_i420[4] = {128, 128, 128, 128};
        uint8_t out_nv12[4 * 4 * 4] = {};
        uint8_t out_i420[4 * 4 * 4] = {};
        CHECK(vulkend_ycbcr_to_rgba8(VULKEND_YCBCR_NV12, 4, 4, y_plane, 4, uv_nv12, 4, nullptr, 0,
                                     true, true, out_nv12, 16) == VULKEND_FAULT_NONE);
        CHECK(vulkend_ycbcr_to_rgba8(VULKEND_YCBCR_I420, 4, 4, y_plane, 4, u_i420, 2, v_i420, 2,
                                     false, true, out_i420, 16) == VULKEND_FAULT_NONE);
        for (uint32_t i = 0; i < 16u; ++i) {
            CHECK(out_nv12[i * 4u + 0u] == 128u && out_nv12[i * 4u + 1u] == 128u &&
                  out_nv12[i * 4u + 2u] == 128u && out_nv12[i * 4u + 3u] == 255u);
            CHECK(out_i420[i * 4u + 0u] == 128u && out_i420[i * 4u + 1u] == 128u &&
                  out_i420[i * 4u + 2u] == 128u && out_i420[i * 4u + 3u] == 255u);
        }
    }

    std::printf("  [OK] ETC2 RGB8/RGBA8+EAC & YCbCr (NV12/I420 BT.601/BT.709) decoders verified\n");
}


static void test_afbc_bpp8_solid_and_zero_hdr() {
    for (int tiled = 0; tiled <= 1; ++tiled) {
        vulkend_afbc_desc_t cfg{};
        cfg.width = 32;
        cfg.height = 16;
        cfg.bpp = 8;
        cfg.sb_size = VULKEND_AFBC_SB_16X16;
        cfg.ytr = false;
        cfg.split_block = false;
        cfg.tiled_headers = (tiled != 0);

        size_t hdr_b = 0, body_off = 0, total_b = 0;
        CHECK(vulkend_afbc_calc_layout(&cfg, &hdr_b, &body_off, &total_b) == VULKEND_FAULT_NONE);

        const uint8_t px8[8] = {0x00, 0x3C, 0x00, 0x38, 0x00, 0x34, 0x00, 0x3C};
        std::vector<uint8_t> src(32u * 16u * 8u, 0);
        for (size_t i = 0; i < 32u * 16u; ++i) {
            std::memcpy(src.data() + i * 8u, px8, 8u);
        }
        std::vector<uint8_t> enc(total_b, 0);
        CHECK(vulkend_afbc_encode(&cfg, src.data(), 32u * 8u, enc.data(), enc.size()) == VULKEND_FAULT_NONE);

        // Verify spec-compliant AFBC v1.2 solid header (payload_off=0, hdr[4..7]=0, raw color in hdr[8..15])
        uint32_t payload_off = 0xDEADBEEFu;
        uint32_t sub_sizes = 0xDEADBEEFu;
        std::memcpy(&payload_off, enc.data(), 4u);
        std::memcpy(&sub_sizes, enc.data() + 4u, 4u);
        CHECK(payload_off == 0u);
        CHECK(sub_sizes == 0u);
        CHECK(std::memcmp(enc.data() + 8u, px8, 8u) == 0);

        std::vector<uint8_t> dec(src.size(), 0);
        CHECK(vulkend_afbc_decode(&cfg, enc.data(), enc.size(), dec.data(), 32u * 8u) == VULKEND_FAULT_NONE);
        CHECK(dec == src);

        // Also verify AFBC v1.2+ zeroed solid header (payload_off==0, hdr[4..7]==0, color in hdr[8..15])
        std::vector<uint8_t> zero_hdr(total_b, 0);
        for (uint32_t sbx = 0; sbx < 2u; ++sbx) {
            uint32_t hidx = vulkend_afbc_header_index(sbx, 0u, 2u, cfg.tiled_headers);
            std::memcpy(zero_hdr.data() + static_cast<size_t>(hidx) * 16u + 8u, px8, 8u);
        }
        std::fill(dec.begin(), dec.end(), 0xAA);
        CHECK(vulkend_afbc_decode(&cfg, zero_hdr.data(), zero_hdr.size(), dec.data(), 32u * 8u) == VULKEND_FAULT_NONE);
        CHECK(dec == src);
    }
    std::printf("  [OK] AFBC bpp=8 (RGBA16F) solid-color & zeroed-header round-trip verified\n");
}


static void test_interleaved_64k_all_bpps() {
    const uint32_t bpps[] = {1u, 2u, 4u, 8u, 16u};
    for (uint32_t bpp : bpps) {
        uint32_t tw = 0u, th = 0u;
        CHECK(vulkend_interleaved_64k_tile_dims(bpp, &tw, &th));
        CHECK(tw * th * bpp == 65536u);
        // Verify low 16x16 sub-block matches 16x16 U-interleaved Morton index bit-for-bit
        for (uint32_t y = 0u; y < 16u; ++y) {
            for (uint32_t x = 0u; x < 16u; ++x) {
                CHECK(vulkend_interleaved_64k_pixel_index(x, y, bpp) == vulkend_morton_16x16_index(x, y));
            }
        }
        // Non-PoT round-trip spanning >1 tile in both axes
        const uint32_t w = tw + 17u;
        const uint32_t h = th + 13u;
        const uint32_t lin_stride = w * bpp + 16u;
        std::vector<uint8_t> src(static_cast<size_t>(h) * lin_stride, 0u);
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                for (uint32_t c = 0u; c < bpp; ++c) {
                    src[static_cast<size_t>(y) * lin_stride + static_cast<size_t>(x) * bpp + c] =
                        static_cast<uint8_t>((x * 7u + y * 13u + c * 31u + bpp) & 0xFFu);
                }
            }
        }
        const uint32_t tiles_x = (w + tw - 1u) / tw;
        const uint32_t tiles_y = (h + th - 1u) / th;
        const uint32_t tiled_stride = tiles_x * 65536u;
        std::vector<uint8_t> tiled(static_cast<size_t>(tiles_y) * tiled_stride, 0u);
        CHECK(vulkend_interleaved_64k_retile(src.data(), src.size(), tiled.data(), tiled.size(),
                                             w, h, bpp, lin_stride, tiled_stride) == VULKEND_FAULT_NONE);
        std::vector<uint8_t> dec(src.size(), 0u);
        CHECK(vulkend_interleaved_64k_detile(tiled.data(), tiled.size(), dec.data(), dec.size(),
                                             w, h, bpp, tiled_stride, lin_stride) == VULKEND_FAULT_NONE);
        for (uint32_t y = 0u; y < h; ++y) {
            CHECK(std::memcmp(src.data() + static_cast<size_t>(y) * lin_stride,
                              dec.data() + static_cast<size_t>(y) * lin_stride,
                              static_cast<size_t>(w) * bpp) == 0);
        }
    }
    std::printf("  [OK] Interleaved 64k (clump_ord=8) round-trips across 1/2/4/8/16 Bpp & non-PoT verified\n");
}

static void test_effective_shader_rt_swizzle() {
    /* B10G11R11_UFLOAT_PACK32 (fmt=89, 3-ch) swz=0xa88 (R,G,B,1) + SRC_ALPHA blend -> 0x688 identity. */
    {
        vulkend_color_rt_t rt{};
        rt.mali_format = 89u;
        rt.swizzle = 0xa88u;
        rt.blend_enable = true;
        rt.src_color_factor = VK_BLEND_FACTOR_SRC_ALPHA;
        rt.dst_color_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        CHECK(vulkend_effective_shader_rt_swizzle(&rt) == 0x688u);
    }
    /* B10G11R11 (fmt=89, 3-ch) swz=0x888 (R,G,B,0) without blend -> trailing lane 3 normalized to 0x688. */
    {
        vulkend_color_rt_t rt{};
        rt.mali_format = 89u;
        rt.swizzle = 0x888u;
        rt.blend_enable = false;
        CHECK(vulkend_effective_shader_rt_swizzle(&rt) == 0x688u);
    }
    /* RGBA16F (fmt=223, 4-ch) swz=0xb08 (R,G,0,1) without blend -> preserved as 0xb08. */
    {
        vulkend_color_rt_t rt{};
        rt.mali_format = 223u;
        rt.swizzle = 0xb08u;
        rt.blend_enable = false;
        CHECK(vulkend_effective_shader_rt_swizzle(&rt) == 0xb08u);
    }
    /* RGBA16F (fmt=223, 4-ch) swz=0xb08 (R,G,0,1) with SRC_ALPHA blend -> lane 3 preserved (0x708). */
    {
        vulkend_color_rt_t rt{};
        rt.mali_format = 223u;
        rt.swizzle = 0xb08u;
        rt.blend_enable = true;
        rt.src_color_factor = VK_BLEND_FACTOR_SRC_ALPHA;
        rt.dst_color_factor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        CHECK(vulkend_effective_shader_rt_swizzle(&rt) == 0x708u);
    }
    /* RG8_UNORM (fmt=171, 2-ch) swz=0x908 (R,G,0,1) -> trailing lanes 2 & 3 normalized to 0x688. */
    {
        vulkend_color_rt_t rt{};
        rt.mali_format = 171u;
        rt.swizzle = 0x908u;
        rt.blend_enable = false;
        CHECK(vulkend_effective_shader_rt_swizzle(&rt) == 0x688u);
    }
    std::printf("  [OK] v194 effective_shader_rt_swizzle narrow-format & alpha-blend normalization verified\n");
}


static size_t afbc_measure_payload_end(const vulkend_afbc_desc_t &cfg,
                                       const uint8_t *enc,
                                       size_t hdr_b,
                                       size_t body_off) {
    const uint32_t sb_x = (cfg.width + 15u) / 16u;
    const uint32_t sb_y = (cfg.height + 15u) / 16u;
    const uint32_t num_sbs = sb_x * sb_y;
    const size_t raw_sub = 16u * static_cast<size_t>(cfg.bpp);
    size_t max_end = body_off;
    for (uint32_t i = 0u; i < num_sbs; ++i) {
        const uint8_t *h = enc + static_cast<size_t>(i) * 16u;
        if (static_cast<size_t>(i) * 16u + 16u > hdr_b) break;
        uint32_t off = 0u;
        std::memcpy(&off, h, 4u);
        uint32_t sum = 0u;
        for (uint32_t sub = 0u; sub < 16u; ++sub) {
            const uint32_t bit = 32u + sub * 6u;
            const uint32_t bi = bit / 8u;
            const uint32_t sh = bit % 8u;
            const uint32_t w = static_cast<uint32_t>(h[bi]) |
                               (static_cast<uint32_t>(h[bi + 1u]) << 8u);
            const uint32_t sz = (w >> sh) & 0x3Fu;
            sum += (sz == 1u) ? static_cast<uint32_t>(raw_sub) : sz;
        }
        if (sum > 0u && static_cast<size_t>(off) + sum > max_end) {
            max_end = static_cast<size_t>(off) + sum;
        }
    }
    return max_end;
}

static void test_v207_afbc_encode_bounded() {
    for (int tiled = 0; tiled <= 1; ++tiled) {
        vulkend_afbc_desc_t cfg{};
        cfg.width = 128;
        cfg.height = 128;
        cfg.bpp = 4;
        cfg.sb_size = VULKEND_AFBC_SB_16X16;
        cfg.ytr = true;
        cfg.split_block = false;
        cfg.tiled_headers = (tiled != 0);

        size_t hdr_b = 0, body_off = 0, total_b = 0;
        CHECK(vulkend_afbc_calc_layout(&cfg, &hdr_b, &body_off, &total_b) == VULKEND_FAULT_NONE);

        std::vector<uint8_t> src(128u * 128u * 4u, 0);
        for (uint32_t y = 0; y < 128u; ++y) {
            for (uint32_t x = 0; x < 128u; ++x) {
                size_t off = (static_cast<size_t>(y) * 128u + x) * 4u;
                if (x < 32u && y < 32u) {
                    src[off + 0] = 42u;
                    src[off + 1] = 128u;
                    src[off + 2] = 210u;
                    src[off + 3] = 255u;
                } else {
                    src[off + 0] = static_cast<uint8_t>((x * 2u + (y & 3u)) & 0xFFu);
                    src[off + 1] = static_cast<uint8_t>((y * 2u + (x & 3u)) & 0xFFu);
                    src[off + 2] = static_cast<uint8_t>(((x + y) & 0xFEu));
                    src[off + 3] = 255u;
                }
            }
        }

        // Case A: PanVK-style tight cap (body_off + 90% of raw payload).
        const size_t raw_payload = 128u * 128u * 4u;
        const size_t safe_cap = body_off + (raw_payload * 9u) / 10u;
        std::vector<uint8_t> enc(total_b, 0);
        CHECK(vulkend_afbc_encode_bounded(&cfg, src.data(), 128u * 4u,
                                          enc.data(), enc.size(), safe_cap) == VULKEND_FAULT_NONE);
        const size_t actual_bytes = afbc_measure_payload_end(cfg, enc.data(), hdr_b, body_off);
        CHECK(actual_bytes > 0u && actual_bytes <= safe_cap);

        std::vector<uint8_t> dec(src.size(), 0);
        CHECK(vulkend_afbc_decode(&cfg, enc.data(), enc.size(), dec.data(), 128u * 4u) == VULKEND_FAULT_NONE);
        CHECK(dec == src);

        // Case B: Generous cap (total_b) — fast raw path after solid SBs, still bit-exact.
        std::fill(enc.begin(), enc.end(), 0);
        CHECK(vulkend_afbc_encode_bounded(&cfg, src.data(), 128u * 4u,
                                          enc.data(), enc.size(), total_b) == VULKEND_FAULT_NONE);
        const size_t actual_bytes_b = afbc_measure_payload_end(cfg, enc.data(), hdr_b, body_off);
        CHECK(actual_bytes_b > 0u && actual_bytes_b <= total_b);
        std::fill(dec.begin(), dec.end(), 0);
        CHECK(vulkend_afbc_decode(&cfg, enc.data(), enc.size(), dec.data(), 128u * 4u) == VULKEND_FAULT_NONE);
        CHECK(dec == src);
    }
    std::printf("  [OK] v207 vulkend_afbc_encode_bounded cap adherence & bit-exact decode verified\n");
}

static void test_v235_afbc_pool_and_fast_paths() {
    // Exercise persistent AfbcThreadPool across repeated parallel dispatches,
    // both bounded_fast (>= 512x512) and full delta-compressed (>= 256x256),
    // including non-16-aligned edge superblocks and YTR on/off.
    struct Case {
        uint32_t w;
        uint32_t h;
        uint32_t bpp;
        bool ytr;
        bool tiled_headers;
        bool bounded;
    };
    const Case cases[] = {
        {512u, 512u, 4u, false, false, true},
        {512u, 512u, 4u, true,  true,  true},
        {520u, 520u, 4u, false, true,  true},
        {512u, 512u, 4u, true,  false, false},
        {520u, 520u, 8u, false, false, true},
        {256u, 256u, 4u, false, false, false},
    };
    for (const auto &c : cases) {
        vulkend_afbc_desc_t cfg{};
        cfg.width = c.w;
        cfg.height = c.h;
        cfg.bpp = c.bpp;
        cfg.sb_size = VULKEND_AFBC_SB_16X16;
        cfg.ytr = c.ytr;
        cfg.tiled_headers = c.tiled_headers;
        size_t hdr_b = 0, body_off = 0, total_b = 0;
        CHECK(vulkend_afbc_calc_layout(&cfg, &hdr_b, &body_off, &total_b) == VULKEND_FAULT_NONE);

        const uint32_t stride = c.w * c.bpp;
        std::vector<uint8_t> src(static_cast<size_t>(c.h) * stride, 0u);
        for (uint32_t y = 0; y < c.h; ++y) {
            for (uint32_t x = 0; x < c.w; ++x) {
                uint8_t *px = src.data() + static_cast<size_t>(y) * stride + static_cast<size_t>(x) * c.bpp;
                if ((y / 16u) % 4u == 0u && (x / 16u) % 4u == 0u) {
                    // Solid superblock
                    for (uint32_t b = 0; b < c.bpp; ++b) px[b] = static_cast<uint8_t>(0x30u + b * 17u);
                } else if ((y / 16u) % 2u == 0u) {
                    // Smooth gradient (compresses via delta subblocks)
                    for (uint32_t b = 0; b < c.bpp; ++b) px[b] = static_cast<uint8_t>(((x + y) & 0x1Fu) + b * 31u);
                } else {
                    // High-entropy (raw uncompressed subblocks)
                    uint32_t h = (x * 2654435761u) ^ (y * 2246822519u);
                    for (uint32_t b = 0; b < c.bpp; ++b) px[b] = static_cast<uint8_t>((h >> ((b & 3u) * 8u)) ^ (b * 53u));
                }
            }
        }
        std::vector<uint8_t> enc(total_b, 0u);
        std::vector<uint8_t> dec(src.size(), 0u);
        // Repeat twice to verify persistent pool reuse across back-to-back calls.
        for (int iter = 0; iter < 2; ++iter) {
            std::fill(enc.begin(), enc.end(), 0u);
            if (c.bounded) {
                CHECK(vulkend_afbc_encode_bounded(&cfg, src.data(), stride,
                                                  enc.data(), enc.size(), total_b) == VULKEND_FAULT_NONE);
            } else {
                CHECK(vulkend_afbc_encode_ex(&cfg, src.data(), stride,
                                             enc.data(), enc.size(), false) == VULKEND_FAULT_NONE);
            }
            std::fill(dec.begin(), dec.end(), 0u);
            CHECK(vulkend_afbc_decode(&cfg, enc.data(), enc.size(), dec.data(), stride) == VULKEND_FAULT_NONE);
            CHECK(dec == src);
        }
    }
    // Verify bpp==4 fast subblock decoder still rejects truncated & invalid bit_count (>8) inputs.
    {
        uint8_t out_4x4[64] = {};
        const uint8_t short_buf[4] = {0, 0, 0, 0};
        CHECK(vulkend_afbc_decode_subblock(4u, short_buf, sizeof(short_buf), 4u, false, out_4x4) ==
              VULKEND_FAULT_DATA_INVALID);
        const uint8_t bad_bc[8] = {0x90u, 0x00u, 0, 0, 0, 0, 0, 0}; // bc1 = 9 > 8
        CHECK(vulkend_afbc_decode_subblock(8u, bad_bc, sizeof(bad_bc), 4u, false, out_4x4) ==
              VULKEND_FAULT_DATA_INVALID);
    }
    std::printf("  [OK] v235 AfbcThreadPool parallel bounded_fast/delta + fast subblock decode verified\n");
}
int main() {
    test_mali_format_table();
    test_effective_shader_rt_swizzle();
    test_morton_all_bpps_and_non_pot();
    test_interleaved_64k_all_bpps();
    test_afbc_and_afrc();
    test_afbc_bpp8_solid_and_zero_hdr();
    test_v207_afbc_encode_bounded();
    test_v235_afbc_pool_and_fast_paths();
    test_etc2_and_ycbcr_decoders();
    test_lavapipe_image_roundtrip();
    test_ddk_vkcube_rt_capture();
    std::printf("[PASS] test_vulkend_format_tile\n");
    return 0;
}

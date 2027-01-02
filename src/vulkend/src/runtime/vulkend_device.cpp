#include "vulkend_runtime_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct vulkend_device {
    vulkend_config_t cfg = {};
    struct vulkend_mem *mem = nullptr;
    vulkend::rt::VulkanRuntime runtime;
    vulkend_stats_t stats = {};
};

static void on_fault_trampoline(const vulkend_fault_info_t *fault, void *user_data) {
    auto *dev = static_cast<struct vulkend_device *>(user_data);
    if (!dev) return;
    dev->stats.faults_raised++;
    if (dev->cfg.on_fault) {
        dev->cfg.on_fault(fault, dev->cfg.on_fault_user);
    }
}


namespace {

uint32_t morton_interleave_16x16(uint32_t lx, uint32_t ly) {
    /* Mali 16x16 U-interleaved (Morton) offset within a 16x16 tile:
     * u_order(x, y) interleaves bits of (x ^ y) and y. */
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

uint32_t color_format_bpp(uint32_t color_fmt, uint32_t internal_fmt = 0u) {
    if (internal_fmt >= 16u && internal_fmt <= 20u) {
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
        case 0u: case 16u: return 1u;  /* RAW8, R8 */
        case 1u: case 17u: case 20u: case 21u: case 28u: case 29u: return 2u; /* RAW16, R8G8, R4G4B4A4, R5G6B5, R5G5B5A1, A1B5G5R5 */
        case 2u: case 18u: return 3u;  /* RAW24, R8G8B8 */
        case 3u: case 19u: case 22u: case 24u: case 25u: return 4u; /* RAW32, R8G8B8A8, R10G10B10A2, A2B10G10R10 */
        case 4u: return 6u;            /* RAW48 */
        case 5u: return 8u;            /* RAW64 */
        case 6u: return 12u;           /* RAW96 */
        case 7u: return 16u;           /* RAW128 */
        default: return 4u;
    }
}

void pack_rt_clear_pixel(uint32_t internal_fmt, uint32_t wb_fmt, uint32_t swizzle,
                         const uint32_t clr[4], uint8_t out_px[16], uint32_t *out_bpp) {
    uint32_t bpp = color_format_bpp(wb_fmt, internal_fmt);
    *out_bpp = bpp;
    std::memset(out_px, 0, 16u);
    /* Raw internal formats (RAW8..RAW128 = 32..36 or Raw Value = 0) store bit-exact clear data in clr[0..3]. */
    if (internal_fmt == 0u || internal_fmt >= 32u || wb_fmt <= 7u) {
        std::memcpy(out_px, clr, bpp <= 16u ? bpp : 16u);
        return;
    }
    /* Float internal format RG11F_B10F (20): clr[0] stores packed B10G11R11_UFLOAT_PACK32. */
    if (internal_fmt == 20u && wb_fmt == 20u) {
        uint32_t packed = clr[0];
        if (swizzle != 0u && swizzle != 0x688u) {
            /* Normalize all 3 channels to 11-bit ufloat (5e6m) before swizzling, then repack B as 10-bit (5e5m). */
            const uint32_t ch11[4] = {
                packed & 0x7FFu,
                (packed >> 11) & 0x7FFu,
                ((packed >> 22) & 0x3FFu) << 1,
                0x3C0u, /* 1.0 in 11-bit ufloat */
            };
            uint32_t sw11[3] = {ch11[0], ch11[1], ch11[2]};
            for (int i = 0; i < 3; ++i) {
                const uint32_t s = (swizzle >> (i * 3)) & 7u;
                if (s < 4u) sw11[i] = ch11[s];
                else if (s == 4u) sw11[i] = 0u;
                else if (s == 5u) sw11[i] = 0x3C0u;
            }
            packed = (sw11[0] & 0x7FFu) |
                     ((sw11[1] & 0x7FFu) << 11) |
                     (((sw11[2] >> 1) & 0x3FFu) << 22);
        }
        std::memcpy(out_px, &packed, 4u);
        return;
    }
    /* Float internal formats R16F..RGBA16F (16..19): 4x packed f16 in clr[0..1]. */
    if (internal_fmt >= 16u && internal_fmt <= 19u && wb_fmt >= 16u && wb_fmt <= 19u) {
        const uint16_t ch16[4] = {
            static_cast<uint16_t>(clr[0] & 0xFFFFu),
            static_cast<uint16_t>((clr[0] >> 16) & 0xFFFFu),
            static_cast<uint16_t>(clr[1] & 0xFFFFu),
            static_cast<uint16_t>((clr[1] >> 16) & 0xFFFFu),
        };
        uint16_t sw16[4] = {ch16[0], ch16[1], ch16[2], ch16[3]};
        if (swizzle != 0u) {
            for (int i = 0; i < 4; ++i) {
                const uint32_t s = (swizzle >> (i * 3)) & 7u;
                if (s < 4u) sw16[i] = ch16[s];
                else if (s == 4u) sw16[i] = 0x0000u;
                else if (s == 5u) sw16[i] = 0x3C00u; /* 1.0 in IEEE 754 fp16 */
            }
        }
        const uint32_t lanes = bpp / 2u;
        for (uint32_t i = 0; i < lanes && i < 4u; ++i) {
            std::memcpy(out_px + i * 2u, &sw16[i], 2u);
        }
        return;
    }
    /* Decode normalized RGBA8 channels from Internal Format (default R8G8B8A8 = 1). */
    uint32_t c0 = clr[0];
    uint8_t ch[4] = {
        static_cast<uint8_t>(c0 & 0xFFu),
        static_cast<uint8_t>((c0 >> 8) & 0xFFu),
        static_cast<uint8_t>((c0 >> 16) & 0xFFu),
        static_cast<uint8_t>((c0 >> 24) & 0xFFu),
    };
    /* Mali 32-bit internal tile buffer clear word layout (Panfrost/PanVK pan_pack_color):
     *   R5G6B5A0 (5): R in [9:5], G in [19:14], B in [29:25]
     *   R5G5B5A1 (6): R in [9:5], G in [19:15], B in [29:25], A in [31]
     *   R4G4B4A4 (4): R in [7:4], G in [15:12], B in [23:20], A in [31:28] */
    if (internal_fmt == 5u) { /* R5G6B5A0 */
        ch[0] = static_cast<uint8_t>((((c0 >> 5) & 0x1Fu) * 255u + 15u) / 31u);
        ch[1] = static_cast<uint8_t>((((c0 >> 14) & 0x3Fu) * 255u + 31u) / 63u);
        ch[2] = static_cast<uint8_t>((((c0 >> 25) & 0x1Fu) * 255u + 15u) / 31u);
        ch[3] = 255u;
    } else if (internal_fmt == 6u) { /* R5G5B5A1 */
        ch[0] = static_cast<uint8_t>((((c0 >> 5) & 0x1Fu) * 255u + 15u) / 31u);
        ch[1] = static_cast<uint8_t>((((c0 >> 15) & 0x1Fu) * 255u + 15u) / 31u);
        ch[2] = static_cast<uint8_t>((((c0 >> 25) & 0x1Fu) * 255u + 15u) / 31u);
        ch[3] = ((c0 >> 31) & 1u) ? 255u : 0u;
    } else if (internal_fmt == 4u) { /* R4G4B4A4 */
        ch[0] = static_cast<uint8_t>(((c0 >> 4) & 0xFu) * 17u);
        ch[1] = static_cast<uint8_t>(((c0 >> 12) & 0xFu) * 17u);
        ch[2] = static_cast<uint8_t>(((c0 >> 20) & 0xFu) * 17u);
        ch[3] = static_cast<uint8_t>(((c0 >> 28) & 0xFu) * 17u);
    }

    /* Apply 12-bit component swizzle (3 bits per output lane: 0=R,1=G,2=B,3=A,4=0,5=1). */
    uint8_t sw[4] = { ch[0], ch[1], ch[2], ch[3] };
    if (swizzle != 0u) {
        for (int i = 0; i < 4; ++i) {
            uint32_t s = (swizzle >> (i * 3)) & 7u;
            if (s < 4u) sw[i] = ch[s];
            else if (s == 4u) sw[i] = 0u;
            else if (s == 5u) sw[i] = 255u;
        }
    }

    switch (wb_fmt) {
        case 16u: /* R8 */
            out_px[0] = sw[0];
            break;
        case 17u: /* R8G8 */
            out_px[0] = sw[0]; out_px[1] = sw[1];
            break;
        case 18u: /* R8G8B8 */
            out_px[0] = sw[0]; out_px[1] = sw[1]; out_px[2] = sw[2];
            break;
        case 19u: /* R8G8B8A8 */
            out_px[0] = sw[0]; out_px[1] = sw[1]; out_px[2] = sw[2]; out_px[3] = sw[3];
            break;
        case 20u: { /* R4G4B4A4 */
            uint16_t v = static_cast<uint16_t>(((sw[0] >> 4) & 0xFu) |
                                               (((sw[1] >> 4) & 0xFu) << 4) |
                                               (((sw[2] >> 4) & 0xFu) << 8) |
                                               (((sw[3] >> 4) & 0xFu) << 12));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        case 21u: { /* R5G6B5 */
            uint16_t v = static_cast<uint16_t>(((sw[0] >> 3) & 0x1Fu) |
                                               (((sw[1] >> 2) & 0x3Fu) << 5) |
                                               (((sw[2] >> 3) & 0x1Fu) << 11));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        case 28u: { /* R5G5B5A1 */
            uint16_t v = static_cast<uint16_t>(((sw[0] >> 3) & 0x1Fu) |
                                               (((sw[1] >> 3) & 0x1Fu) << 5) |
                                               (((sw[2] >> 3) & 0x1Fu) << 10) |
                                               ((sw[3] >= 128u ? 1u : 0u) << 15));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        case 29u: { /* A1B5G5R5 */
            uint16_t v = static_cast<uint16_t>((sw[3] >= 128u ? 1u : 0u) |
                                               (((sw[2] >> 3) & 0x1Fu) << 1) |
                                               (((sw[1] >> 3) & 0x1Fu) << 6) |
                                               (((sw[0] >> 3) & 0x1Fu) << 11));
            std::memcpy(out_px, &v, 2u);
            break;
        }
        default:
            std::memcpy(out_px, clr, bpp <= 16u ? bpp : 16u);
            break;
    }
}

bool exec_csf_fragment_clear(struct vulkend_mem *mem, uint32_t as_nr, uint64_t fbd_va) {
    uint64_t base_va = fbd_va & ~0x3FULL;
    if (!mem || base_va == 0) return false;
    uint32_t fbp[16] = {};
    if (!vulkend_mem_read(mem, as_nr, base_va, fbp, sizeof(fbp), VULKEND_ACCESS_READ).ok) {
        return false;
    }
    uint32_t width = (fbp[8] & 0xFFFFu) + 1u;
    uint32_t height = ((fbp[8] >> 16) & 0xFFFFu) + 1u;
    uint32_t min_x = fbp[9] & 0xFFFFu;
    uint32_t min_y = (fbp[9] >> 16) & 0xFFFFu;
    uint32_t max_x = fbp[10] & 0xFFFFu;
    uint32_t max_y = (fbp[10] >> 16) & 0xFFFFu;
    if (max_x >= width) max_x = width - 1u;
    if (max_y >= height) max_y = height - 1u;
    if (min_x > max_x || min_y > max_y || width > 8192u || height > 8192u) return false;

    uint32_t sample_count = 1u << (fbp[11] & 7u);
    if (sample_count > 16u) sample_count = 1u;
    uint32_t rt_count = ((fbp[11] >> 19) & 0xFu) + 1u;
    if (rt_count > 8u) rt_count = 8u;
    bool has_zs_ext = ((fbp[12] >> 21) & 1u) != 0;
    uint64_t rt_base_va = base_va + 128ULL + (has_zs_ext ? 64ULL : 0ULL);

    bool any_written = false;
    for (uint32_t rt = 0; rt < rt_count; ++rt) {
        uint32_t rtd[16] = {};
        if (!vulkend_mem_read(mem, as_nr, rt_base_va + rt * 64ULL, rtd, sizeof(rtd), VULKEND_ACCESS_READ).ok) {
            continue;
        }
        bool write_en = (rtd[1] & 1u) != 0;
        bool clean_write = ((rtd[1] >> 31) & 1u) != 0;
        uint32_t blk_fmt = (rtd[1] >> 8) & 0xFu;
        if (!write_en || !clean_write || (blk_fmt != 1u && blk_fmt != 2u)) {
            continue;
        }
        uint64_t base_dst_va = (static_cast<uint64_t>(rtd[9]) << 32) | rtd[8];
        uint32_t row_stride = rtd[10];
        if (base_dst_va == 0) continue;

        uint32_t int_fmt = (rtd[0] >> 26) & 0x3Fu;
        uint32_t wb_fmt = (rtd[1] >> 3) & 0x1Fu;
        uint32_t wb_msaa = (rtd[1] >> 12) & 3u;
        uint32_t swizzle = (rtd[1] >> 16) & 0xFFFu;
        uint32_t surface_stride = rtd[11];
        uint32_t num_slices = (sample_count > 1u && wb_msaa == 3u && surface_stride != 0u)
                                  ? sample_count
                                  : 1u;
        uint32_t clr[4] = { rtd[12], rtd[13], rtd[14], rtd[15] };
        uint8_t px[16] = {};
        uint32_t bpp = 4u;
        pack_rt_clear_pixel(int_fmt, wb_fmt, swizzle, clr, px, &bpp);
        static int rtd_dbg = -1;
        if (rtd_dbg < 0) {
            const char *e = std::getenv("PANTHOR_EXEC_DEBUG");
            rtd_dbg = e ? std::atoi(e) : 0;
        }
        if (rtd_dbg >= 3) {
            std::fprintf(stderr, "[rtd_clear] fbd=0x%llx rt=%u wh=(%u,%u) box=(%u..%u,%u..%u) int=%u wb=%u blk=%u swz=0x%x clr=(0x%x,0x%x) px=%02x%02x bpp=%u dst=0x%llx stride=%u slices=%u sstride=%u\n",
                         (unsigned long long)base_va, rt, width, height, min_x, max_x, min_y, max_y,
                         int_fmt, wb_fmt, blk_fmt, swizzle, clr[0], clr[1], px[0], px[1], bpp,
                         (unsigned long long)base_dst_va, row_stride, num_slices, surface_stride);
        }
        if (row_stride == 0) row_stride = width * bpp;

        for (uint32_t slice = 0; slice < num_slices; ++slice) {
            uint64_t dst_va = base_dst_va + static_cast<uint64_t>(slice) * surface_stride;
            if (blk_fmt == 2u) { /* Linear */
                uint8_t row_buf[1024];
                for (uint32_t y = min_y; y <= max_y; ++y) {
                    uint32_t x = min_x;
                    while (x <= max_x) {
                        uint32_t chunk_px = std::min<uint32_t>(max_x - x + 1u, static_cast<uint32_t>(sizeof(row_buf)) / bpp);
                        for (uint32_t i = 0; i < chunk_px; ++i) {
                            std::memcpy(row_buf + i * bpp, px, bpp);
                        }
                        uint64_t va = dst_va + static_cast<uint64_t>(y) * row_stride + static_cast<uint64_t>(x) * bpp;
                        vulkend_mem_write(mem, as_nr, va, row_buf, chunk_px * bpp);
                        x += chunk_px;
                    }
                }
                any_written = true;
            } else if (blk_fmt == 1u) { /* 16x16 Tiled U-Interleaved */
                uint32_t tile_bytes = 256u * bpp;
                uint8_t tile_buf[256u * 16u];
                for (uint32_t i = 0; i < 256u; ++i) {
                    std::memcpy(tile_buf + i * bpp, px, bpp);
                }
                uint32_t tx0 = min_x >> 4, tx1 = max_x >> 4;
                uint32_t ty0 = min_y >> 4, ty1 = max_y >> 4;
                for (uint32_t ty = ty0; ty <= ty1; ++ty) {
                    for (uint32_t tx = tx0; tx <= tx1; ++tx) {
                        uint64_t tile_va = dst_va + static_cast<uint64_t>(ty) * row_stride +
                                           static_cast<uint64_t>(tx) * tile_bytes;
                        uint32_t x0 = tx << 4, y0 = ty << 4;
                        if (x0 >= min_x && (x0 + 15u) <= max_x && y0 >= min_y && (y0 + 15u) <= max_y) {
                            vulkend_mem_write(mem, as_nr, tile_va, tile_buf, tile_bytes);
                        } else {
                            uint32_t ly0 = (y0 < min_y) ? (min_y - y0) : 0u;
                            uint32_t ly1 = (y0 + 15u > max_y) ? (max_y - y0) : 15u;
                            uint32_t lx0 = (x0 < min_x) ? (min_x - x0) : 0u;
                            uint32_t lx1 = (x0 + 15u > max_x) ? (max_x - x0) : 15u;
                            for (uint32_t ly = ly0; ly <= ly1; ++ly) {
                                for (uint32_t lx = lx0; lx <= lx1; ++lx) {
                                    uint64_t va = tile_va + static_cast<uint64_t>(morton_interleave_16x16(lx, ly)) * bpp;
                                    vulkend_mem_write(mem, as_nr, va, px, bpp);
                                }
                            }
                        }
                    }
                }
                any_written = true;
            }
        }
    }
    return any_written;
}

} // namespace

extern "C" {

uint32_t vulkend_color_format_bpp(uint32_t color_fmt, uint32_t internal_fmt) {
    return color_format_bpp(color_fmt, internal_fmt);
}

void vulkend_pack_rt_clear_pixel(uint32_t internal_fmt, uint32_t wb_fmt, uint32_t swizzle,
                                 const uint32_t clr[4], uint8_t out_px[16], uint32_t *out_bpp) {
    pack_rt_clear_pixel(internal_fmt, wb_fmt, swizzle, clr, out_px, out_bpp);
}

uint64_t vulkend_trace_now_us(const struct vulkend_device *dev) {
    if (!dev) return 0ULL;
    return dev->runtime.external_trace_now_us();
}

void vulkend_record_external_trace_slice(struct vulkend_device *dev,
                                         const char *name,
                                         const char *cat,
                                         uint32_t tid,
                                         uint64_t ts_us,
                                         uint64_t dur_us,
                                         const char *k0,
                                         uint64_t v0,
                                         const char *k1,
                                         uint64_t v1) {
    if (!dev) return;
    dev->runtime.record_external_trace_slice(name, cat, tid, ts_us, dur_us, k0, v0, k1, v1);
}

uint64_t vulkend_hash_code(const void *data, size_t len) {
    if (!data || len == 0u) return 14695981039346656037ULL;
    return vulkend::rt::fnv1a_bytes_64(data, len);
}

struct vulkend_device *vulkend_device_create(const vulkend_config_t *cfg) {
    if (!cfg) return nullptr;
    auto *dev = new vulkend_device();
    dev->cfg = *cfg;
    dev->mem = vulkend_mem_create(&cfg->mem_ops, cfg->mem_ctx);
    if (!dev->mem) {
        delete dev;
        return nullptr;
    }
    vulkend_mem_set_fault_cb(dev->mem, on_fault_trampoline, dev);

    if (!dev->runtime.init(cfg, dev->mem)) {
        vulkend_mem_destroy(dev->mem);
        delete dev;
        return nullptr;
    }
    return dev;
}

void vulkend_device_destroy(struct vulkend_device *dev) {
    if (!dev) return;
    dev->runtime.destroy();
    vulkend_mem_destroy(dev->mem);
    delete dev;
}

int vulkend_register_shader_provider(struct vulkend_device *dev,
                                     const vulkend_shader_provider_ops_t *ops,
                                     void *ctx,
                                     int priority) {
    if (!dev || !ops) return -1;
    dev->runtime.shader_cache().add_provider(ops, ctx, priority);
    return 0;
}

int vulkend_prelift_shader_async(struct vulkend_device *dev,
                                 const vulkend_shader_request_t *req) {
    if (!dev || !req) return -1;
    vulkend_shader_request_t eff = *req;
    if (eff.enable_bda_xlate_hook) {
        if (!eff.enable_bda_tlb && dev->runtime.bda_tlb_enabled()) {
            eff.enable_bda_tlb = true;
        }
        if (eff.stage == VULKEND_STAGE_COMPUTE &&
            !eff.enable_bda_tlb_subgroup && dev->runtime.bda_tlb_subgroup_enabled()) {
            eff.enable_bda_tlb_subgroup = true;
        }
    }
    if (eff.stage == VULKEND_STAGE_FRAGMENT && eff.fs_frame_arg_fau_offset_words == 0u) {
        eff.fs_frame_arg_fau_offset_words = VULKEND_MAX_STAGE_FAU_WORDS;
    }
    return dev->runtime.shader_cache().prelift_async(&eff) ? 0 : -1;
}

int vulkend_register_spirv_override(struct vulkend_device *dev,
                                    uint64_t code_hash,
                                    const uint32_t *spirv_words,
                                    size_t spirv_word_count) {
    if (!dev || !spirv_words || spirv_word_count == 0) return -1;
    dev->runtime.shader_cache().add_spirv_override(code_hash, spirv_words, spirv_word_count);
    return 0;
}

int vulkend_exec_cs_compute(struct vulkend_device *dev,
                            uint32_t as_nr,
                            uint8_t opcode,
                            const uint32_t *regs,
                            uint32_t reg_count) {
    if (!dev || !regs) return -1;
    vulkend::gpu::DecodedComputeJob job{};
    if (!vulkend::gpu::decode_compute_job(dev->mem, dev->cfg.gpu_arch, as_nr, opcode,
                                           regs, reg_count, &job,
                                           on_fault_trampoline, dev)) {
        const char *e = std::getenv("PANTHOR_EXEC_DEBUG");
        if (e && std::atoi(e) > 0) {
            std::fprintf(stderr, "[vulkend] COMPUTE_REJECT why=decode_compute_job spd=0x%llx tsd=0x%llx fau=0x%llx srt=0x%llx\n",
                         (unsigned long long)(((uint64_t)regs[41] << 32) | regs[40]),
                         (unsigned long long)(((uint64_t)regs[43] << 32) | regs[42]),
                         (unsigned long long)(((uint64_t)regs[45] << 32) | regs[44]),
                         (unsigned long long)(((uint64_t)regs[47] << 32) | regs[46]));
        }
        return -1;
    }
    if (job.is_indirect) {
        dev->stats.compute_indirect_dispatches++;
    } else {
        dev->stats.compute_dispatches++;
    }
    bool ok = dev->runtime.exec_compute(job, &dev->stats, on_fault_trampoline, dev);
    if (!ok) {
        const char *e = std::getenv("PANTHOR_EXEC_DEBUG");
        if (e && std::atoi(e) > 0) {
            const char *sub = dev->runtime.last_compute_reject_reason();
            std::fprintf(stderr, "[vulkend] COMPUTE_REJECT why=exec_compute sub=%s shader=0x%llx insns=%zu spd=0x%llx tsd=0x%llx\n",
                         sub ? sub : "unknown",
                         (unsigned long long)job.spd.binary_va, job.spd.code.size() / 8u,
                         (unsigned long long)(((uint64_t)regs[41] << 32) | regs[40]), (unsigned long long)(((uint64_t)regs[43] << 32) | regs[42]));
        }
    }
    return ok ? 0 : -1;
}

int vulkend_exec_graphics(struct vulkend_device *dev,
                          const vulkend_graphics_pass_t *pass) {
    if (!dev || !pass) return -1;
    bool ok = dev->runtime.exec_graphics(pass, &dev->stats, on_fault_trampoline, dev);
    if (ok) {
        dev->stats.graphics_draws++;
    }
    return ok ? 0 : -1;
}

int vulkend_exec_graphics_batch(struct vulkend_device *dev,
                                const vulkend_graphics_pass_t *passes,
                                uint32_t pass_count) {
    if (!dev || !passes || pass_count == 0) return -1;
    bool ok = dev->runtime.exec_graphics_batch(passes, pass_count, &dev->stats,
                                               on_fault_trampoline, dev);
    if (ok) {
        dev->stats.graphics_draws += pass_count;
    }
    return ok ? 0 : -1;
}

const char *vulkend_last_gfx_reject_reason(const struct vulkend_device *dev) {
    return dev ? dev->runtime.last_gfx_reject_reason() : "null_device";
}

bool vulkend_exec_csf_fragment_pass(struct vulkend_mem *mem, uint32_t as_nr, uint64_t fbd_va) {
    return exec_csf_fragment_clear(mem, as_nr, fbd_va);
}

int vulkend_on_csf_gpu_run(struct vulkend_device *dev,
                           uint32_t as_nr,
                           uint8_t opcode,
                           const uint32_t *regs,
                           uint32_t reg_count) {
    if (!dev || !regs || reg_count < 48u) return -1;
    if (opcode == 0x04u || opcode == 0x2Cu) {
        return vulkend_exec_cs_compute(dev, as_nr, opcode, regs, reg_count);
    }
    if (opcode == 0x07u) { /* RUN_FRAGMENT */
        uint64_t fbd_va = (static_cast<uint64_t>(regs[41]) << 32) | regs[40];
        if (exec_csf_fragment_clear(dev->mem, as_nr, fbd_va)) {
            dev->stats.graphics_draws++;
            return 0;
        }
        return -1;
    }
    if (opcode == 0x0Au) { /* RUN_IDVS2 (v12+) */
        vulkend::gpu::DecodedIdvs2Job job{};
        if (!vulkend::gpu::decode_idvs2_job(dev->mem, dev->cfg.gpu_arch, as_nr,
                                            regs, reg_count, &job,
                                            on_fault_trampoline, dev)) {
            return -1;
        }
        return 0;
    }
    if (opcode == 0x0Bu) { /* RUN_FRAGMENT2 (v14+) */
        vulkend::gpu::DecodedFragment2Job job{};
        if (!vulkend::gpu::decode_fragment2_job(dev->mem, dev->cfg.gpu_arch, as_nr,
                                                regs, reg_count, &job,
                                                on_fault_trampoline, dev)) {
            return -1;
        }
        if (exec_csf_fragment_clear(dev->mem, as_nr, job.fbd_va)) {
            dev->stats.graphics_draws++;
        }
        return 0;
    }
    if (opcode == 0x05u || opcode == 0x06u || opcode == 0x08u) {
        /* RUN_TILING / RUN_IDVS / RUN_FULLSCREEN acknowledged by vulkend */
        return 0;
    }
    return -1;
}

int vulkend_on_sync_wait(struct vulkend_device *dev, uint32_t as_nr,
                         uint64_t sync_va, uint64_t ref_val,
                         uint32_t cond, bool is_64bit) {
    if (!dev || sync_va == 0) return -1;
    dev->runtime.flush_pending(&dev->stats);
    uint64_t cur = 0;
    size_t sz = is_64bit ? 8u : 4u;
    if (!vulkend_mem_read(dev->mem, as_nr, sync_va, &cur, sz, VULKEND_ACCESS_READ).ok) {
        return -1;
    }
    bool ok = false;
    switch (cond & 3u) {
        case 0u: ok = (cur <= ref_val); break; /* LE */
        case 1u: ok = (cur > ref_val);  break; /* GT */
        case 2u: ok = (cur >= ref_val); break; /* GE */
        case 3u: ok = (cur == ref_val); break; /* EQ */
        default: ok = (cur >= ref_val); break;
    }
    return ok ? 0 : 1;
}

int vulkend_on_flush_cache2(struct vulkend_device *dev, uint32_t flush_flags) {
    if (!dev) return -1;
    return dev->runtime.flush_cache2(flush_flags, &dev->stats);
}

int vulkend_on_sync_signal(struct vulkend_device *dev, uint32_t as_nr,
                           uint64_t sync_va, uint64_t value, bool is_64bit) {
    if (!dev) return -1;
    return dev->runtime.sync_signal(as_nr, sync_va, value, is_64bit, false, &dev->stats);
}

int vulkend_on_sync_add(struct vulkend_device *dev, uint32_t as_nr,
                        uint64_t sync_va, uint64_t delta, bool is_64bit) {
    if (!dev) return -1;
    return dev->runtime.sync_signal(as_nr, sync_va, delta, is_64bit, true, &dev->stats);
}

int vulkend_flush_pending_ex(struct vulkend_device *dev, vulkend_flush_mode_t mode) {
    if (!dev) return -1;
    return dev->runtime.flush_pending_ex(mode, &dev->stats);
}

int vulkend_flush_pending(struct vulkend_device *dev) {
    if (!dev) return -1;
    return dev->runtime.flush_pending(&dev->stats);
}

int vulkend_flush_va_range(struct vulkend_device *dev, uint32_t as_nr,
                           uint64_t guest_va, size_t size_bytes) {
    if (!dev) return -1;
    return dev->runtime.flush_va_range_up_to_tl(as_nr, guest_va, size_bytes, 0u, &dev->stats);
}

int vulkend_flush_va_range_up_to_tl(struct vulkend_device *dev, uint32_t as_nr,
                                    uint64_t guest_va, size_t size_bytes,
                                    uint64_t max_tl_cap) {
    if (!dev) return -1;
    return dev->runtime.flush_va_range_up_to_tl(as_nr, guest_va, size_bytes, max_tl_cap, &dev->stats);
}

int vulkend_try_flush_va_range_lockfree(struct vulkend_device *dev, uint32_t as_nr,
                                        uint64_t guest_va, size_t size_bytes,
                                        uint64_t max_tl_cap) {
    if (!dev) return 1;
    return dev->runtime.try_flush_va_range_lockfree(as_nr, guest_va, size_bytes, max_tl_cap) ? 0 : 1;
}

void vulkend_invalidate_guest_ranges(struct vulkend_device *dev,
                                     uint32_t as_nr,
                                     const vulkend_guest_range_t *ranges,
                                     size_t count) {
    if (!dev) return;
    dev->runtime.invalidate_guest_ranges(as_nr, ranges, count);
}

int vulkend_export_surface_dmabuf(struct vulkend_device *dev,
                                  uint32_t as_nr,
                                  uint64_t guest_va,
                                  int *out_fd,
                                  uint64_t *out_modifier,
                                  uint32_t *out_stride) {
    if (!dev || !out_fd) return -1;
    return dev->runtime.export_surface_dmabuf(as_nr, guest_va, out_fd, out_modifier, out_stride);
}

int vulkend_export_surface_dmabuf_sync(struct vulkend_device *dev,
                                       uint32_t as_nr,
                                       uint64_t guest_va,
                                       int *out_dmabuf_fd,
                                       int *out_sync_fd,
                                       uint64_t *out_modifier,
                                       uint32_t *out_stride) {
    if (!dev || !out_dmabuf_fd) return -1;
    return dev->runtime.export_surface_dmabuf_sync(as_nr, guest_va, out_dmabuf_fd, out_sync_fd,
                                                   out_modifier, out_stride);
}

int vulkend_register_phys_slab(struct vulkend_device *dev,
                               void *host_base,
                               size_t size_bytes,
                               uint64_t phys_base) {
    if (!dev || !host_base || size_bytes == 0) return -1;
    return dev->runtime.register_phys_slab(host_base, size_bytes, phys_base, -1);
}

int vulkend_register_phys_slab_fd(struct vulkend_device *dev,
                                  void *host_base,
                                  size_t size_bytes,
                                  uint64_t phys_base,
                                  int memfd) {
    if (!dev || !host_base || size_bytes == 0) return -1;
    return dev->runtime.register_phys_slab(host_base, size_bytes, phys_base, memfd);
}

int vulkend_notify_va_map(struct vulkend_device *dev,
                          uint32_t as_nr,
                          uint64_t guest_va,
                          void *host_ptr,
                          size_t size_bytes,
                          uint32_t perm_flags) {
    if (!dev) return -1;
    return dev->runtime.notify_va_map(as_nr, guest_va, host_ptr, size_bytes, perm_flags);
}

int vulkend_notify_va_unmap(struct vulkend_device *dev,
                            uint32_t as_nr,
                            uint64_t guest_va,
                            size_t size_bytes) {
    if (!dev) return -1;
    return dev->runtime.notify_va_unmap(as_nr, guest_va, size_bytes);
}

int vulkend_flat_bo_alloc(struct vulkend_device *dev,
                          size_t size_bytes,
                          vulkend_flat_bo_info_t *out_bo) {
    if (!dev || !out_bo || size_bytes == 0u) return -1;
    return dev->runtime.flat_bo_alloc(size_bytes, out_bo);
}

int vulkend_flat_bo_retire(struct vulkend_device *dev, uint64_t bo_id) {
    if (!dev || bo_id == 0ULL) return -1;
    return dev->runtime.flat_bo_retire(bo_id);
}

int vulkend_poll_reclaim_retired(struct vulkend_device *dev, size_t *out_reclaimed) {
    if (!dev) return -1;
    return dev->runtime.poll_reclaim_retired(out_reclaimed);
}

int vulkend_set_retired_bo_watermark(struct vulkend_device *dev, size_t max_bytes) {
    if (!dev) return -1;
    return dev->runtime.set_retired_bo_watermark(max_bytes);
}

int vulkend_get_relaxed_mmu_stats(const struct vulkend_device *dev,
                                  vulkend_relaxed_mmu_stats_t *out_stats) {
    if (!dev || !out_stats) return -1;
    return dev->runtime.get_relaxed_mmu_stats(out_stats);
}

int vulkend_get_gpu_pt_info(const struct vulkend_device *dev,
                            uint32_t as_nr,
                            vulkend_gpu_pt_info_t *out_info) {
    if (!dev || !out_info) return -1;
    return dev->runtime.get_gpu_pt_info(as_nr, out_info);
}

uint64_t vulkend_translate_gpu_pt(const struct vulkend_device *dev,
                                  uint32_t as_nr,
                                  uint64_t guest_va,
                                  uint32_t required_perm,
                                  int *out_faulted) {
    if (!dev) {
        if (out_faulted) *out_faulted = 1;
        return 0ULL;
    }
    return dev->runtime.translate_gpu_pt(as_nr, guest_va, required_perm, out_faulted);
}

uint64_t vulkend_get_timeline_value(const struct vulkend_device *dev) {
    if (!dev) return 0u;
    return dev->runtime.get_timeline_value();
}

uint64_t vulkend_get_submitted_timeline_value(const struct vulkend_device *dev) {
    if (!dev) return 0u;
    return dev->runtime.get_submitted_timeline_value();
}

int vulkend_wait_timeline_value(struct vulkend_device *dev, uint64_t value, uint64_t timeout_ns) {
    if (!dev) return -1;
    return dev->runtime.wait_timeline_value(value, timeout_ns);
}

int vulkend_submit_async_timeline_fence(struct vulkend_device *dev, uint64_t *out_value) {
    if (!dev || !out_value) return -1;
    return dev->runtime.submit_async_timeline_fence(out_value);
}

uint64_t vulkend_reserve_pending_timeline(struct vulkend_device *dev) {
    if (!dev) return 0u;
    return dev->runtime.reserve_pending_timeline();
}

uint64_t vulkend_host_present_create(struct vulkend_device *dev,
                                     const vulkend_host_surface_desc_t *desc,
                                     uint32_t *out_image_count) {
    if (!dev || !desc) return 0u;
    return dev->runtime.host_present_create(desc, out_image_count);
}

int vulkend_host_present_register_image(struct vulkend_device *dev,
                                        uint64_t swapchain_handle,
                                        uint32_t img_idx,
                                        uint64_t guest_va,
                                        uint32_t width,
                                        uint32_t height,
                                        uint32_t vk_format) {
    if (!dev) return -1;
    return dev->runtime.host_present_register_image(swapchain_handle, img_idx, guest_va,
                                                    width, height, vk_format);
}

int vulkend_host_present_acquire(struct vulkend_device *dev,
                                 uint64_t swapchain_handle,
                                 uint64_t timeout_ns,
                                 uint32_t *out_host_idx) {
    if (!dev) return -1;
    return dev->runtime.host_present_acquire(swapchain_handle, timeout_ns, out_host_idx);
}

void vulkend_host_present_arm(struct vulkend_device *dev,
                              uint64_t swapchain_handle,
                              uint32_t guest_img_idx) {
    if (!dev) return;
    dev->runtime.host_present_arm(swapchain_handle, guest_img_idx);
}

int vulkend_host_present_submit(struct vulkend_device *dev,
                                uint64_t swapchain_handle,
                                uint32_t guest_img_idx) {
    if (!dev) return -1;
    return dev->runtime.host_present_submit(swapchain_handle, guest_img_idx);
}

void vulkend_host_present_destroy(struct vulkend_device *dev,
                                  uint64_t swapchain_handle) {
    if (!dev) return;
    dev->runtime.host_present_destroy(swapchain_handle);
}

void vulkend_record_external_trace_counter(struct vulkend_device *dev,
                                           const char *name,
                                           const char *key,
                                           uint64_t val) {
    if (!dev || !name || !key) return;
    dev->runtime.record_external_trace_counter(name, key, val);
}

void vulkend_set_external_mmu_stats(struct vulkend_device *dev,
                                    uint64_t tlb_hits,
                                    uint64_t tlb_misses,
                                    uint64_t lpae_walks) {
    if (!dev) return;
    dev->runtime.set_external_mmu_stats(tlb_hits, tlb_misses, lpae_walks);
}

void vulkend_record_frame_rusage_counters(struct vulkend_device *dev) {
    if (!dev) return;
    dev->runtime.record_frame_rusage_counters();
}

void vulkend_get_prof_breakdown(const struct vulkend_device *dev,
                                vulkend_prof_breakdown_t *out) {
    if (!dev || !out) return;
    dev->runtime.get_prof_breakdown(out);
}

void vulkend_get_stats(const struct vulkend_device *dev, vulkend_stats_t *out_stats) {
    if (!dev || !out_stats) return;
    *out_stats = dev->stats;
    out_stats->spirv_opt_passes = dev->runtime.shader_cache().spirv_opt_passes();
    out_stats->spirv_opt_words_before = dev->runtime.shader_cache().spirv_opt_words_before();
    out_stats->spirv_opt_words_after = dev->runtime.shader_cache().spirv_opt_words_after();
}

struct vulkend_mem *vulkend_device_mem(struct vulkend_device *dev) {
    return dev ? dev->mem : nullptr;
}

} // extern "C"

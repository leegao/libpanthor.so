#include "vulkend/vulkend_desc_audit.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend_csf_v10_v14_gen.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

void set_finding(vulkend_desc_audit_finding_t *out,
                 const char *desc_name,
                 const char *field_name,
                 uint32_t word_index,
                 uint32_t bit_start,
                 uint32_t bit_size,
                 uint64_t value) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    std::snprintf(out->desc_name, sizeof(out->desc_name), "%s", desc_name);
    std::snprintf(out->field_name, sizeof(out->field_name), "%s", field_name);
    out->word_index = word_index;
    out->bit_start = bit_start;
    out->bit_size = bit_size;
    out->value = value;
}

}  // namespace

extern "C" {

bool vulkend_strict_emu_enabled(void) {
    const char *env = std::getenv("PANTHOR_STRICT_EMU");
    return env != nullptr && env[0] == '1';
}

void vulkend_desc_audit_log(const vulkend_desc_audit_finding_t *finding,
                            const char *stage_tag) {
    if (!finding) return;
    const uint32_t bit_end = finding->bit_start + (finding->bit_size > 0u ? (finding->bit_size - 1u) : 0u);
    std::fprintf(stderr,
                 "[EMU_FAIL_LOUD] [UNHANDLED_DESC_BIT] stage=%s desc=%s field=%s word=%u bits=%u..%u val=0x%llx\n",
                 stage_tag ? stage_tag : "unknown",
                 finding->desc_name,
                 finding->field_name,
                 finding->word_index,
                 finding->bit_start,
                 bit_end,
                 static_cast<unsigned long long>(finding->value));
}

bool vulkend_audit_fbd_words(const uint32_t *words,
                             uint32_t word_count,
                             vulkend_desc_audit_finding_t *out_finding) {
    if (!words || word_count < 12u) return false;
    // specs/csf/v10.xml :: Framebuffer Parameters
    const uint32_t internal_layer_index = (words[0] >> 24) & 0xFFu;
    if (internal_layer_index != 0u) {
        set_finding(out_finding, "Framebuffer", "internal_layer_index", 0u, 24u, 8u, internal_layer_index);
        return true;
    }
    // Note: sample_locations (words 4..5) is always populated by PanVK/DDK with standard sample LUT VA.
    return false;
}

bool vulkend_audit_rt_words(const uint32_t *words,
                            uint32_t word_count,
                            vulkend_desc_audit_finding_t *out_finding) {
    if (!words || word_count < 2u) return false;
    // specs/csf/v10.xml :: RGB Render Target
    const bool yuv_enable = ((words[0] >> 24) & 1u) != 0u;
    if (yuv_enable) {
        set_finding(out_finding, "RenderTarget", "yuv_enable", 0u, 24u, 1u, 1u);
        return true;
    }
    const bool write_enable = (words[1] & 1u) != 0u;
    if (write_enable) {
        const uint32_t blk = (words[1] >> 8) & 0xFu;
        // Supported writeback block formats: 0 (No Write), 1 (U-Interleaved), 2 (Linear),
        // 8 (Interleaved 64k), 12 (AFBC), 13 (AFBC Tiled). Reject AFRC / unknown formats.
        const bool supported_blk =
            (blk == 0u || blk == 1u || blk == 2u || blk == 8u || blk == 12u || blk == 13u);
        if (!supported_blk) {
            set_finding(out_finding, "RenderTarget", "writeback_block_format", 1u, 8u, 4u, blk);
            return true;
        }
    }
    return false;
}

bool vulkend_audit_zsd_words(const uint32_t *words,
                             uint32_t word_count,
                             vulkend_desc_audit_finding_t *out_finding) {
    if (!words || word_count < 8u) return false;
    // specs/csf/v10.xml :: Depth/stencil (depth_bias_enable/units/factor/clamp are wired).
    const bool stencil_from_shader = ((words[0] >> 30) & 1u) != 0u;
    if (stencil_from_shader) {
        set_finding(out_finding, "DepthStencil", "stencil_from_shader", 0u, 30u, 1u, 1u);
        return true;
    }
    return false;
}

bool vulkend_audit_bd_words(const uint32_t *words,
                            uint32_t word_count,
                            vulkend_desc_audit_finding_t *out_finding) {
    if (!words || word_count < 4u) return false;
    // specs/csf/v10.xml :: Blend
    const bool alpha_to_one = ((words[0] >> 8) & 1u) != 0u;
    if (alpha_to_one) {
        set_finding(out_finding, "Blend", "alpha_to_one", 0u, 8u, 1u, 1u);
        return true;
    }
    return false;
}

bool vulkend_audit_dcd_flags0(uint32_t flags0,
                              vulkend_desc_audit_finding_t *out_finding) {
    // specs/csf/v10.xml :: DCD Flags 0
    if (((flags0 >> 11) & 1u) != 0u) {
        set_finding(out_finding, "DCD", "evaluate_per_sample", 0u, 11u, 1u, 1u);
        return true;
    }
    if (((flags0 >> 21) & 1u) != 0u) {
        set_finding(out_finding, "DCD", "alpha_to_coverage_invert", 0u, 21u, 1u, 1u);
        return true;
    }
    if (((flags0 >> 22) & 1u) != 0u) {
        set_finding(out_finding, "DCD", "alpha_to_coverage", 0u, 22u, 1u, 1u);
        return true;
    }
    return false;
}

bool vulkend_audit_sampler_words(const uint32_t *words,
                                 uint32_t word_count,
                                 vulkend_desc_audit_finding_t *out_finding) {
    if (!words || word_count < 8u) return false;
    const auto s = vulkend::csf::v10::Sampler::unpack(words, word_count);
    if (s.reduction_mode != 0u) {
        set_finding(out_finding, "Sampler", "reduction_mode", 0u, 4u, 2u, s.reduction_mode);
        return true;
    }
    if (s.compare_function != 0u) {
        set_finding(out_finding, "Sampler", "compare_function", 1u, 13u, 3u, s.compare_function);
        return true;
    }
    if (s.lod_bias != 0u) {
        set_finding(out_finding, "Sampler", "lod_bias", 2u, 0u, 16u, s.lod_bias);
        return true;
    }
    // specs/csf/v10.xml: Maximum anisotropy has modifier minus(1), so raw 0 == 1x (disabled).
    if (s.maximum_anisotropy > 0u) {
        set_finding(out_finding, "Sampler", "maximum_anisotropy", 2u, 16u, 5u, s.maximum_anisotropy + 1u);
        return true;
    }
    const bool uses_border =
        (s.wrap_mode_s == 11u || s.wrap_mode_s == 15u ||
         s.wrap_mode_t == 11u || s.wrap_mode_t == 15u ||
         s.wrap_mode_r == 11u || s.wrap_mode_r == 15u);
    if (uses_border && (s.border_color_r != 0u || s.border_color_g != 0u ||
                        s.border_color_b != 0u || s.border_color_a != 0u)) {
        set_finding(out_finding, "Sampler", "border_color", 4u, 0u, 32u, s.border_color_r);
        return true;
    }
    return false;
}

bool vulkend_audit_texture_words(const uint32_t *words,
                                 uint32_t word_count,
                                 vulkend_desc_audit_finding_t *out_finding) {
    if (!words || word_count < 8u) return false;
    const auto t = vulkend::csf::v10::Texture::unpack(words, word_count);
    if (t.sample_count > 0u) {
        set_finding(out_finding, "Texture", "sample_count", 3u, 13u, 3u, t.sample_count);
        return true;
    }
    // Check for unsupported/compressed/YCbCr Mali pixel format codes (bits 12..19 of 22-bit format).
    const uint32_t mali_fmt = (t.format >> 12) & 0xFFu;
    const bool is_raw_clump = (mali_fmt <= 4u) || (mali_fmt == 8u) || (mali_fmt == 9u) || (mali_fmt == 10u);
    if (!is_raw_clump && mali_fmt != 0u) {
        vulkend_format_info_t fi{};
        if (vulkend_lookup_mali_format(static_cast<uint16_t>(mali_fmt), false, &fi) != VULKEND_FAULT_NONE) {
            set_finding(out_finding, "Texture", "unsupported_pixel_format", 0u, 22u, 8u, mali_fmt);
            return true;
        }
    }
    return false;
}

}  // extern "C"

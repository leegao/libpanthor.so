#include "vulkend/vulkend_desc_audit.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_mem.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

static void test_strict_env_toggle() {
    unsetenv("PANTHOR_STRICT_EMU");
    CHECK(!vulkend_strict_emu_enabled());
    setenv("PANTHOR_STRICT_EMU", "0", 1);
    CHECK(!vulkend_strict_emu_enabled());
    setenv("PANTHOR_STRICT_EMU", "1", 1);
    CHECK(vulkend_strict_emu_enabled());
    unsetenv("PANTHOR_STRICT_EMU");
}

static void test_fbd_audit() {
    uint32_t fbd[16] = {};
    vulkend_desc_audit_finding_t f{};
    CHECK(!vulkend_audit_fbd_words(fbd, 16u, &f));

    // Internal layer index (word 0 bits 24..31)
    fbd[0] = (2u << 24);
    CHECK(!vulkend_audit_fbd_words(fbd, 16u, &f));

    // Standard sample_locations LUT VA (words 4..5) is always set by PanVK/DDK and must not false-positive
    fbd[0] = 0u;
    fbd[4] = 0x1000u;
    CHECK(!vulkend_audit_fbd_words(fbd, 16u, &f));
}

static void test_rt_audit() {
    uint32_t rt[16] = {};
    vulkend_desc_audit_finding_t f{};
    // Linear writeback (write_enable=1, blk=2)
    rt[1] = 1u | (2u << 8);
    CHECK(!vulkend_audit_rt_words(rt, 16u, &f));

    // AFBC tiled writeback (write_enable=1, blk=13)
    rt[1] = 1u | (13u << 8);
    CHECK(!vulkend_audit_rt_words(rt, 16u, &f));

    // AFRC / unsupported block format (write_enable=1, blk=6)
    rt[1] = 1u | (6u << 8);
    CHECK(vulkend_audit_rt_words(rt, 16u, &f));
    CHECK(std::strcmp(f.field_name, "writeback_block_format") == 0);
    CHECK(f.value == 6u);

    // YUV enable (word 0 bit 24)
    rt[1] = 0u;
    rt[0] = (1u << 24);
    CHECK(vulkend_audit_rt_words(rt, 16u, &f));
    CHECK(std::strcmp(f.field_name, "yuv_enable") == 0);
}

static void test_zsd_bd_dcd_audit() {
    uint32_t zsd[8] = {};
    vulkend_desc_audit_finding_t f{};
    CHECK(!vulkend_audit_zsd_words(zsd, 8u, &f));
    zsd[4] = (1u << 28);  // depth_bias_enable (wired -> allowed)
    CHECK(!vulkend_audit_zsd_words(zsd, 8u, &f));
    zsd[0] = (1u << 30);  // stencil_from_shader (unhandled)
    CHECK(vulkend_audit_zsd_words(zsd, 8u, &f));
    CHECK(std::strcmp(f.field_name, "stencil_from_shader") == 0);

    uint32_t bd[4] = {};
    CHECK(!vulkend_audit_bd_words(bd, 4u, &f));
    bd[0] = (1u << 8);
    CHECK(vulkend_audit_bd_words(bd, 4u, &f));
    CHECK(std::strcmp(f.field_name, "alpha_to_one") == 0);

    CHECK(!vulkend_audit_dcd_flags0(0u, &f));
    CHECK(vulkend_audit_dcd_flags0(1u << 11, &f));
    CHECK(std::strcmp(f.field_name, "evaluate_per_sample") == 0);
    CHECK(vulkend_audit_dcd_flags0(1u << 22, &f));
    CHECK(std::strcmp(f.field_name, "alpha_to_coverage") == 0);
}

static void test_sampler_and_texture_audit() {
    uint32_t samp[8] = {};
    samp[0] = 1u | (9u << 8) | (9u << 12) | (9u << 16); // Sampler, Clamp to Edge
    vulkend_desc_audit_finding_t f{};
    CHECK(!vulkend_audit_sampler_words(samp, 8u, &f));

    // Wired sampler fields (Min/Max reduction, compare_function, lod_bias, anisotropy, border_color) are accepted.
    samp[0] |= (2u << 4);
    CHECK(!vulkend_audit_sampler_words(samp, 8u, &f));
    samp[0] &= ~(3u << 4);

    samp[1] = (1u << 13);
    CHECK(!vulkend_audit_sampler_words(samp, 8u, &f));
    samp[1] = 0u;

    samp[2] = 0x0100u | (3u << 16);
    CHECK(!vulkend_audit_sampler_words(samp, 8u, &f));
    samp[2] = 0u;

    samp[0] = 1u | (11u << 16);
    samp[4] = 0x3F800000u;
    CHECK(!vulkend_audit_sampler_words(samp, 8u, &f));
    samp[0] = 1u | (9u << 8) | (9u << 12) | (9u << 16);
    samp[4] = 0u;

    // Reserved reduction_mode == 1 and unhandled srgb_override still trigger audit findings.
    samp[0] |= (1u << 4);
    CHECK(vulkend_audit_sampler_words(samp, 8u, &f));
    CHECK(std::strcmp(f.field_name, "reduction_mode") == 0);
    samp[0] &= ~(3u << 4);

    samp[0] |= (1u << 22);
    CHECK(vulkend_audit_sampler_words(samp, 8u, &f));
    CHECK(std::strcmp(f.field_name, "srgb_override") == 0);

    // Texture MSAA sample_count: 1x..16x (0..4) supported; >4 (32x+) rejected
    uint32_t tex[8] = {};
    tex[0] = 2u | (2u << 4); // Texture 2D
    CHECK(!vulkend_audit_texture_words(tex, 8u, &f));
    tex[3] = (2u << 13); // 4x MSAA (wired)
    CHECK(!vulkend_audit_texture_words(tex, 8u, &f));
    tex[3] = (3u << 13); // 8x MSAA (wired)
    CHECK(!vulkend_audit_texture_words(tex, 8u, &f));
    tex[3] = (5u << 13); // 32x MSAA (unsupported)
    CHECK(vulkend_audit_texture_words(tex, 8u, &f));
    CHECK(std::strcmp(f.field_name, "sample_count") == 0);
}

static void test_bda_hash_overflow_fail_loud() {
    vulkend_mem_ops_t ops{};
    struct vulkend_mem *mem = vulkend_mem_create(&ops, nullptr);
    CHECK(mem != nullptr);
    // Insert 9 distinct pages into an 8-slot hash table -> must report overflowed == 1.
    for (uint32_t i = 0u; i < 9u; ++i) {
        CHECK(vulkend_mem_bda_register(mem, 0u, 0x100000ULL + i * 0x1000ULL, 0x1000u,
                                       0x80000000ULL + i * 0x1000ULL,
                                       VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
    }
    vulkend_bda_hash_slot_t slots[8] = {};
    uint32_t overflowed = 0u;
    const uint32_t inserted = vulkend_mem_bda_fill_hash_table_ex(mem, 0u, slots, 8u, &overflowed);
    CHECK(inserted == 8u);
    CHECK(overflowed == 1u);
    vulkend_mem_destroy(mem);
}

int main() {
    test_strict_env_toggle();
    test_fbd_audit();
    test_rt_audit();
    test_zsd_bd_dcd_audit();
    test_sampler_and_texture_audit();
    test_bda_hash_overflow_fail_loud();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_vulkend_desc_audit: %d failures\n", g_failures);
        return 1;
    }
    std::printf("test_vulkend_desc_audit: ALL PASS\n");
    return 0;
}

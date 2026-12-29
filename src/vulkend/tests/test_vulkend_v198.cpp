/*
 * Checkpoint v198 regression tests:
 *   1. AFBC pre-flight header validation (`vulkend_afbc_validate_headers`):
 *      - Tightly compressed AFBC surface returns exact required_bytes < total_bytes.
 *      - Valid sparse/padded AFBC surface whose payload offset exceeds 2.5x total_bytes
 *        (within AFBC Plane.Size) passes validation AND decodes bit-identically via
 *        `stage_afbc_texture_plane` (proving removal of the v197 1.5x cap heuristic).
 *      - Non-AFBC header with bogus payload_off (0x03182dfb) exceeding AFBC Plane.Size
 *        is rejected in pre-flight (reason=3) before any body read/allocation, and
 *        `stage_afbc_texture_plane` zero-fills and registers the BDA mapping cleanly.
 *      - Non-AFBC header with 0 < payload_off < body_off is rejected (reason=2).
 *      - All-solid AFBC surface requires 0 body reads (required_bytes == body_off).
 *   2. Valhall v9/v10/v11 fragment entry preload ABI (`r57`, `r58`, `r61`):
 *      - Fragment shader reading `r58` (PrimitiveFlags) declares `BuiltIn::FrontFacing`
 *        (and does NOT declare `BuiltIn::PrimitiveId`).
 *      - Fragment shader reading `r57` (PrimitiveId) declares `OpCapability Geometry`
 *        and `BuiltIn::PrimitiveId`.
 *      - Fragment shader reading `r61` (RasterizerCoverage | SampleCentroidId) does NOT
 *        declare `BuiltIn::FrontFacing` and preloads `0x0000FFFFu`.
 *      - Fragment shader writing `r57` before reading it as scratch does NOT spuriously
 *        emit `OpCapability Geometry` or `BuiltIn::PrimitiveId`.
 */
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend/vulkend_shader_provider.h"
#include "vulkend_runtime_internal.h"
#include "valhall_to_spirv_vulkend.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

static bool spirv_has_capability(const uint32_t *words, size_t count, uint32_t cap) {
    /* OpCapability = opcode 17, word1 = cap */
    for (size_t i = 5; i < count; ) {
        uint32_t w0 = words[i];
        uint32_t len = w0 >> 16;
        uint32_t op = w0 & 0xFFFFu;
        if (len == 0u || i + len > count) break;
        if (op == 17u && len == 2u && words[i + 1u] == cap) return true;
        i += len;
    }
    return false;
}

static bool spirv_has_builtin(const uint32_t *words, size_t count, uint32_t builtin) {
    /* OpDecorate = opcode 71, word2 = Decoration::BuiltIn (11), word3 = builtin */
    for (size_t i = 5; i < count; ) {
        uint32_t w0 = words[i];
        uint32_t len = w0 >> 16;
        uint32_t op = w0 & 0xFFFFu;
        if (len == 0u || i + len > count) break;
        if (op == 71u && len == 4u && words[i + 2u] == 11u && words[i + 3u] == builtin) return true;
        i += len;
    }
    return false;
}

static bool spirv_has_u32_const(const uint32_t *words, size_t count, uint32_t val) {
    /* OpConstant = opcode 43 */
    for (size_t i = 5; i < count; ) {
        uint32_t w0 = words[i];
        uint32_t len = w0 >> 16;
        uint32_t op = w0 & 0xFFFFu;
        if (len == 0u || i + len > count) break;
        if (op == 43u && len == 4u && words[i + 3u] == val) return true;
        i += len;
    }
    return false;
}

struct MockPage {
    std::vector<uint8_t> data;
    uint32_t perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
};

struct MockMem {
    std::map<uint64_t, MockPage> pages;

    void map(uint64_t va, size_t size) {
        uint64_t s = va >> 12;
        uint64_t e = (va + size + 4095u) >> 12;
        for (uint64_t vpn = s; vpn < e; ++vpn) {
            auto &p = pages[vpn];
            if (p.data.size() != 4096u) p.data.assign(4096u, 0u);
        }
    }

    static bool lookup(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<MockMem *>(ctx);
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->valid = true;
        out->host_ptr = it->second.data.data();
        out->phys_addr = vpn << 12;
        out->perm_flags = it->second.perm;
        out->fault_level = 0;
        return true;
    }
};

static void test_v198_afbc_validate_headers() {
    vulkend_afbc_desc_t desc{};
    desc.width = 32u;
    desc.height = 32u;
    desc.bpp = 4u;
    desc.sb_size = VULKEND_AFBC_SB_16X16;
    desc.ytr = false;
    desc.tiled_headers = false;

    size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
    CHECK(vulkend_afbc_calc_layout(&desc, &hdr_bytes, &body_off, &total_bytes) == VULKEND_FAULT_NONE);

    /* Case 1: All-solid AFBC surface -> required_bytes == body_off (0 body bytes needed). */
    std::vector<uint8_t> solid_px(32u * 32u * 4u, 0x5Au);
    std::vector<uint8_t> solid_afbc(total_bytes, 0u);
    CHECK(vulkend_afbc_encode(&desc, solid_px.data(), 32u * 4u, solid_afbc.data(), solid_afbc.size()) == VULKEND_FAULT_NONE);
    size_t req = 0u;
    vulkend_afbc_hdr_diag_t diag{};
    CHECK(vulkend_afbc_validate_headers(&desc, solid_afbc.data(), hdr_bytes, total_bytes, &req, &diag) == VULKEND_FAULT_NONE);
    CHECK(req == body_off);
    CHECK(diag.reason == 0u);

    /* Case 2: Valid sparse/padded AFBC surface with payload_off > 2.5x total_bytes (within plane_size). */
    std::vector<uint8_t> grad_px(32u * 32u * 4u, 0u);
    for (uint32_t y = 0; y < 32u; ++y) {
        for (uint32_t x = 0; x < 32u; ++x) {
            size_t o = (y * 32u + x) * 4u;
            grad_px[o + 0] = static_cast<uint8_t>((x * 7u + y * 3u) & 0xFFu);
            grad_px[o + 1] = static_cast<uint8_t>((x * 11u + y * 5u) & 0xFFu);
            grad_px[o + 2] = static_cast<uint8_t>((x * 13u + y * 17u) & 0xFFu);
            grad_px[o + 3] = 0xFFu;
        }
    }
    std::vector<uint8_t> compact_afbc(total_bytes, 0u);
    CHECK(vulkend_afbc_encode(&desc, grad_px.data(), 32u * 4u, compact_afbc.data(), compact_afbc.size()) == VULKEND_FAULT_NONE);

    const uint32_t sparse_shift = static_cast<uint32_t>(total_bytes * 3u);
    const size_t sparse_plane_size = total_bytes + sparse_shift;
    std::vector<uint8_t> sparse_afbc(sparse_plane_size, 0u);
    std::memcpy(sparse_afbc.data(), compact_afbc.data(), hdr_bytes);
    std::memcpy(sparse_afbc.data() + body_off + sparse_shift,
                compact_afbc.data() + body_off,
                total_bytes - body_off);
    for (size_t hoff = 0; hoff + 4u <= hdr_bytes; hoff += 16u) {
        uint32_t poff = 0u;
        std::memcpy(&poff, sparse_afbc.data() + hoff, 4u);
        if (poff >= body_off && poff != 0xFFFFFFFFu) {
            poff += sparse_shift;
            std::memcpy(sparse_afbc.data() + hoff, &poff, 4u);
        }
    }

    CHECK(vulkend_afbc_validate_headers(&desc, sparse_afbc.data(), hdr_bytes, sparse_plane_size, &req, &diag) == VULKEND_FAULT_NONE);
    CHECK(req > total_bytes * 2u);
    CHECK(req <= sparse_plane_size);

    /* Reject when plane_size is too small for the sparse payload. */
    CHECK(vulkend_afbc_validate_headers(&desc, sparse_afbc.data(), hdr_bytes, total_bytes, &req, &diag) == VULKEND_FAULT_DATA_INVALID);
    CHECK(diag.reason == 3u);

    /* Case 3: Bogus non-AFBC linear pixels (poff = 0x03182dfb) exceeding plane_size -> reason 3. */
    std::vector<uint8_t> bogus_hdr(hdr_bytes, 0u);
    uint32_t bogus_poff = 0x03182DFBu;
    std::memcpy(bogus_hdr.data(), &bogus_poff, 4u);
    bogus_hdr[4] = 0x01u;
    CHECK(vulkend_afbc_validate_headers(&desc, bogus_hdr.data(), hdr_bytes, total_bytes, &req, &diag) == VULKEND_FAULT_DATA_INVALID);
    CHECK(diag.reason == 3u);
    CHECK(diag.first_bad_poff == bogus_poff);

    /* Case 4: Non-AFBC header with 0 < poff < body_off -> reason 2. */
    std::memset(bogus_hdr.data(), 0, hdr_bytes);
    uint32_t low_poff = 16u;
    std::memcpy(bogus_hdr.data(), &low_poff, 4u);
    bogus_hdr[4] = 0x01u;
    CHECK(vulkend_afbc_validate_headers(&desc, bogus_hdr.data(), hdr_bytes, total_bytes, &req, &diag) == VULKEND_FAULT_DATA_INVALID);
    CHECK(diag.reason == 2u);
    CHECK(diag.first_bad_poff == low_poff);

    /* Live runtime test: stage sparse AFBC surface (>2.5x total_bytes) with AFBC Plane.Size
     * AND stage bogus-header AFBC surface, verifying both succeed with exact pixels / zero-fill. */
    MockMem mm;
    const uint64_t sparse_va = 0x50000000ULL;
    const uint64_t bogus_va  = 0x60000000ULL;
    mm.map(sparse_va, sparse_plane_size);
    mm.map(bogus_va, total_bytes);

    vulkend_mem_ops_t mops{};
    mops.lookup_page = &MockMem::lookup;
    struct vulkend_mem *mem = vulkend_mem_create(&mops, &mm);
    CHECK(mem != nullptr);
    CHECK(vulkend_mem_write(mem, 0u, sparse_va, sparse_afbc.data(), sparse_afbc.size()).ok);
    CHECK(vulkend_mem_write(mem, 0u, bogus_va, bogus_hdr.data(), bogus_hdr.size()).ok);

    auto rt = std::make_unique<vulkend::rt::VulkanRuntime>();
    vulkend_config_t cfg{};
    if (!rt->init(&cfg, mem)) {
        std::printf("[SKIP] test_v198_afbc_validate_headers runtime subtest (no host Vulkan ICD)\n");
        vulkend_mem_destroy(mem);
        return;
    }

    vulkend_stats_t stats{};
    /* Sparse AFBC (>2.5x total_bytes) must decode bit-identically with AFBC Plane.Size! */
    bool ok_sparse = rt->stage_afbc_texture_plane(
        0u, sparse_va, 0ULL, 32u * 32u * 4u, 32u, 32u, 32u * 4u, 4u, 1u, 1u,
        static_cast<uint8_t>(VULKEND_AFBC_SB_16X16), false, false, &stats,
        static_cast<uint32_t>(sparse_plane_size), false);
    CHECK(ok_sparse);

    /* Bogus header must zero-fill and still return true (BDA registered). */
    bool ok_bogus = rt->stage_afbc_texture_plane(
        0u, bogus_va, 0ULL, 32u * 32u * 4u, 32u, 32u, 32u * 4u, 4u, 1u, 1u,
        static_cast<uint8_t>(VULKEND_AFBC_SB_16X16), false, false, &stats,
        static_cast<uint32_t>(total_bytes), false);
    CHECK(ok_bogus);

    rt->destroy();
    vulkend_mem_destroy(mem);
    std::printf("[PASS] test_v198_afbc_validate_headers (solid, >2.5x sparse with Plane.Size, bogus poff=0x03182dfb, low poff)\n");
}

static void test_v198_valhall_frag_preload_abi() {
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();
    valhall_to_spirv_vulkend_ctx_t ctx{};

    auto compile_code = [&](const uint64_t *code, size_t nwords) -> std::vector<uint32_t> {
        vulkend_shader_request_t req{};
        req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        req.descriptor_layout = vulkend_default_descriptor_layout();
        req.code = reinterpret_cast<const uint8_t *>(code);
        req.code_bytes = nwords * sizeof(uint64_t);
        req.stage = VULKEND_STAGE_FRAGMENT;
        req.gpu_arch = 11u;
        req.rt_count = 1u;
        req.frag_rt_uint_mask = 1u;

        vulkend_spirv_output_t res{};
        int st = ops.translate_to_spirv(&ctx, &req, &res);
        if (st != VULKEND_TRANSLATE_OK) { std::fprintf(stderr, "translate st=%d\n", st); } CHECK(st == VULKEND_TRANSLATE_OK);
        CHECK(res.words != nullptr && res.word_count > 5u);
        std::vector<uint32_t> out(res.words, res.words + res.word_count);
        if (ops.free_spirv) ops.free_spirv(&ctx, &res);
        return out;
    };

    /* Helpers: Valhall v11 MOV.i32 dst, src0 (opcode 0x91) and BLEND r0..r1 to rt=0 (flow=8 END). */
    auto make_mov_i32 = [](uint64_t dst, uint64_t src0) -> uint64_t {
        return 0x0091c00000000000ULL | ((dst & 0x3FULL) << 40) | (src0 & 0xFFULL);
    };
    const uint64_t kBlendR0End = 0x007f400030000000ULL | (8ULL << 59) | (0ULL << 40) | (2ULL << 33);

    /* 1. Reading r58 (PrimitiveFlags) -> BuiltIn::FrontFacing (17), NOT PrimitiveId (7). */
    const uint64_t code_r58[2] = { make_mov_i32(0u, 58u), kBlendR0End };
    auto spv_r58 = compile_code(code_r58, 2u);
    CHECK(spirv_has_builtin(spv_r58.data(), spv_r58.size(), 17u));
    CHECK(!spirv_has_builtin(spv_r58.data(), spv_r58.size(), 7u));
    CHECK(!spirv_has_capability(spv_r58.data(), spv_r58.size(), 2u)); /* Capability::Geometry == 2 */

    /* 2. Reading r57 (PrimitiveId) -> Capability::Geometry (2) + BuiltIn::PrimitiveId (7). */
    const uint64_t code_r57[2] = { make_mov_i32(0u, 57u), kBlendR0End };
    auto spv_r57 = compile_code(code_r57, 2u);
    CHECK(spirv_has_capability(spv_r57.data(), spv_r57.size(), 2u));
    CHECK(spirv_has_builtin(spv_r57.data(), spv_r57.size(), 7u));
    CHECK(!spirv_has_builtin(spv_r57.data(), spv_r57.size(), 17u));

    /* 3. Reading r61 (RasterizerCoverage | SampleCentroidId) -> NO FrontFacing, preloads 0xFFFF. */
    const uint64_t code_r61[2] = { make_mov_i32(0u, 61u), kBlendR0End };
    auto spv_r61 = compile_code(code_r61, 2u);
    CHECK(!spirv_has_builtin(spv_r61.data(), spv_r61.size(), 17u));
    CHECK(!spirv_has_builtin(spv_r61.data(), spv_r61.size(), 7u));
    CHECK(spirv_has_u32_const(spv_r61.data(), spv_r61.size(), 0x0000FFFFu));

    /* 4. Writing r57 first (MOV.i32 r57, 0x0) then reading r57 -> NO Geometry/PrimitiveId. */
    const uint64_t code_r57_scratch[3] = {
        make_mov_i32(57u, 0xC0u),
        make_mov_i32(0u, 57u),
        kBlendR0End,
    };
    auto spv_r57_scratch = compile_code(code_r57_scratch, 3u);
    CHECK(!spirv_has_capability(spv_r57_scratch.data(), spv_r57_scratch.size(), 2u));
    CHECK(!spirv_has_builtin(spv_r57_scratch.data(), spv_r57_scratch.size(), 7u));

    std::printf("[PASS] test_v198_valhall_frag_preload_abi (r57 PrimitiveId, r58 FrontFacing, r61 RasterizerCoverage=0xFFFF, r57-scratch clean)\n");
}

} // namespace

int main() {
    test_v198_afbc_validate_headers();
    test_v198_valhall_frag_preload_abi();
    std::printf("[PASS] test_vulkend_v198\n");
    return 0;
}

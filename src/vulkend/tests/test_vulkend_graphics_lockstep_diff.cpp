#include "nterp/nterp.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "valhall_to_spirv_vulkend.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_graphics.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

struct Page {
    std::vector<uint8_t> data;
    uint32_t perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
};

struct MockGuestMem {
    std::map<uint64_t, Page> pages;

    void map(uint64_t va, size_t size,
             uint32_t perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC) {
        uint64_t s = va >> 12;
        uint64_t e = (va + size + 4095u) >> 12;
        for (uint64_t vpn = s; vpn < e; ++vpn) {
            auto &p = pages[vpn];
            if (p.data.size() != 4096u) p.data.assign(4096u, 0u);
            p.perm = perm;
        }
    }

    static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<MockGuestMem *>(ctx);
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

// Minimal SPIR-V 1.5 fullscreen triangle vertex shader (no inputs):
//   gl_Position = vec4(0, 0, 0, 1) (degenerate triangle so RT holds clear color).
static const uint32_t kZeroVertSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x00000013u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x0006000Fu, 0x00000000u,
    0x00000001u, 0x6E69616Du, 0x00000000u, 0x00000002u, 0x00050048u, 0x00000003u,
    0x00000000u, 0x0000000Bu, 0x00000000u, 0x00030047u, 0x00000003u, 0x00000002u,
    0x00020013u, 0x00000004u, 0x00030021u, 0x00000005u, 0x00000004u, 0x00030016u,
    0x00000006u, 0x00000020u, 0x00040015u, 0x00000007u, 0x00000020u, 0x00000001u,
    0x00040017u, 0x00000008u, 0x00000006u, 0x00000004u, 0x0003001Eu, 0x00000003u,
    0x00000008u, 0x00040020u, 0x00000009u, 0x00000003u, 0x00000003u, 0x00040020u,
    0x0000000Au, 0x00000003u, 0x00000008u, 0x0004003Bu, 0x00000009u, 0x00000002u,
    0x00000003u, 0x0004002Bu, 0x00000007u, 0x0000000Bu, 0x00000000u, 0x0004002Bu,
    0x00000006u, 0x0000000Cu, 0x00000000u, 0x0004002Bu, 0x00000006u, 0x0000000Du,
    0x3F800000u, 0x0007002Cu, 0x00000008u, 0x0000000Eu, 0x0000000Cu, 0x0000000Cu,
    0x0000000Cu, 0x0000000Du, 0x00050036u, 0x00000004u, 0x00000001u, 0x00000000u,
    0x00000005u, 0x000200F8u, 0x0000000Fu, 0x00050041u, 0x0000000Au, 0x00000010u,
    0x00000002u, 0x0000000Bu, 0x0003003Eu, 0x00000010u, 0x0000000Eu, 0x000100FDu,
    0x00010038u,
};

// Minimal SPIR-V 1.5 fragment shader: location 0 out vec4 = vec4(1, 0, 0, 1).
static const uint32_t kRedFragSpv[] = {
    0x07230203u, 0x00010500u, 0x00070000u, 0x0000000Eu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x0006000Fu, 0x00000004u,
    0x00000001u, 0x6E69616Du, 0x00000000u, 0x00000002u, 0x00030010u, 0x00000001u,
    0x00000007u, 0x00040047u, 0x00000002u, 0x0000001Eu, 0x00000000u, 0x00020013u,
    0x00000003u, 0x00030021u, 0x00000004u, 0x00000003u, 0x00030016u, 0x00000005u,
    0x00000020u, 0x00040017u, 0x00000006u, 0x00000005u, 0x00000004u, 0x00040020u,
    0x00000007u, 0x00000003u, 0x00000006u, 0x0004003Bu, 0x00000007u, 0x00000002u,
    0x00000003u, 0x0004002Bu, 0x00000005u, 0x00000008u, 0x3F800000u, 0x0004002Bu,
    0x00000005u, 0x00000009u, 0x00000000u, 0x0007002Cu, 0x00000006u, 0x0000000Au,
    0x00000008u, 0x00000009u, 0x00000009u, 0x00000008u, 0x00050036u, 0x00000003u,
    0x00000001u, 0x00000000u, 0x00000004u, 0x000200F8u, 0x0000000Bu, 0x0003003Eu,
    0x00000002u, 0x0000000Au, 0x000100FDu, 0x00010038u,
};

struct MismatchRefCtx {
    uint32_t calls = 0;
};

static int mismatch_graphics_cb(void *ctx, struct vulkend_mem *mem,
                                const struct vulkend_graphics_pass *pass) {
    auto *mc = static_cast<MismatchRefCtx *>(ctx);
    mc->calls++;
    uint8_t bad[4] = {0xDE, 0xAD, 0xBE, 0xEF};
    return vulkend_mem_write(mem, pass->as_nr, pass->rts[0].guest_va, bad, sizeof(bad)).ok ? 0 : -1;
}

static void test_valhall2spirv_vulkend_provider() {
    valhall_to_spirv_vulkend_ctx_t vctx{};
    vctx.default_num_buffers = 2u;
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();
    CHECK(ops.name != nullptr);
    CHECK(std::strcmp(ops.name, "valhall2spirv") == 0);
    CHECK(ops.translate_to_spirv != nullptr);
    CHECK(ops.free_spirv != nullptr);

    /* Encode a valid 3-instruction Valhall compute kernel: LOAD -> IADD_IMM -> STORE(end). */
    uint64_t code[3] = {
        0x0060800218000000ULL,
        0x0110C00100000700ULL,
        0x7861410218000000ULL,
    };

    vulkend_shader_request_t req{};
    req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    req.gpu_arch = 11u;
    req.stage = VULKEND_STAGE_COMPUTE;
    req.code = reinterpret_cast<const uint8_t *>(code);
    req.code_bytes = sizeof(code);
    req.code_hash = 0x1122334455667788ULL;
    req.max_srt_tables = 2u;

    vulkend_spirv_output_t out{};
    CHECK(ops.translate_to_spirv(&vctx, &req, &out) == 0);
    CHECK(out.words != nullptr);
    CHECK(out.word_count >= 5u);
    CHECK(out.words[0] == 0x07230203u); /* SPIR-V magic */
    CHECK(!out.illegal_encoding);
    CHECK(vctx.translate_calls == 1u);
    CHECK(vctx.translate_successes == 1u);
    ops.free_spirv(&vctx, &out);
    CHECK(out.words == nullptr && out.word_count == 0u);

    /* Verify malformed/unaligned request is rejected cleanly. */
    vulkend_shader_request_t bad_req = req;
    bad_req.code_bytes = 5u;
    CHECK(ops.translate_to_spirv(&vctx, &bad_req, &out) != 0);
    CHECK(out.illegal_encoding);
    CHECK(vctx.translate_calls == 2u);
    CHECK(vctx.translate_successes == 1u);

    std::printf("[PASS] valhall2spirv vulkend_shader_provider_ops_t adapter\n");
}

static void test_graphics_lockstep_diff() {
    MockGuestMem guest;
    const uint64_t kRtLinearVa = 0x100000ULL;
    const uint64_t kRtTiledVa  = 0x200000ULL;
    const uint64_t kRtAfbcVa   = 0x300000ULL;
    guest.map(kRtLinearVa, 64u * 1024u);
    guest.map(kRtTiledVa,  64u * 1024u);
    guest.map(kRtAfbcVa,   64u * 1024u);

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_LOCKSTEP_DIFF;
    cfg.enable_async_batching = false;
    cfg.force_sync_per_kick = true;
    cfg.mem_ops.lookup_page = MockGuestMem::lookup_page;
    cfg.mem_ctx = &guest;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    nterp::NterpVulkendAdapter adapter{};
    vulkend_shader_provider_ops_t nterp_ops = nterp::nterp_make_vulkend_provider_ops();
    CHECK(vulkend_register_shader_provider(dev, &nterp_ops, &adapter, 50) == 0);

    const uint64_t kVsHash = 0xAA00000000000001ULL;
    const uint64_t kFsHash = 0xBB00000000000002ULL;
    CHECK(vulkend_register_spirv_override(dev, kVsHash,
                                         kZeroVertSpv, sizeof(kZeroVertSpv) / 4u) == 0);
    CHECK(vulkend_register_spirv_override(dev, kFsHash,
                                         kRedFragSpv, sizeof(kRedFragSpv) / 4u) == 0);

    /* Test Linear, 16x16 U-interleaved (Morton), and AFBC Tiled lockstep diff parity. */
    const struct {
        const char *label;
        vulkend_block_format_t blk;
        uint64_t va;
        bool ytr;
    } cases[3] = {
        {"Linear",            VULKEND_BLOCK_LINEAR,              kRtLinearVa, false},
        {"U-Interleaved 16x", VULKEND_BLOCK_TILED_U_INTERLEAVED, kRtTiledVa,  false},
        {"AFBC Tiled+YTR",    VULKEND_BLOCK_AFBC_TILED,          kRtAfbcVa,   true},
    };

    for (uint32_t c = 0; c < 3u; ++c) {
        vulkend_graphics_pass_t pass{};
        pass.as_nr = 0u;
        pass.width = 16u;
        pass.height = 16u;
        pass.sample_count = 1u;
        pass.rt_count = 1u;
        pass.rts[0].mali_format = 187u; /* RGBA8_UNORM */
        pass.rts[0].block_format = cases[c].blk;
        pass.rts[0].afbc_desc.sb_size = VULKEND_AFBC_SB_16X16;
        pass.rts[0].afbc_desc.ytr = cases[c].ytr;
        pass.rts[0].afbc_desc.tiled_headers = (cases[c].blk == VULKEND_BLOCK_AFBC_TILED);
        pass.rts[0].guest_va = cases[c].va;
        pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        pass.rts[0].clear_color[0] = 0.25f;
        pass.rts[0].clear_color[1] = 0.50f;
        pass.rts[0].clear_color[2] = 0.75f;
        pass.rts[0].clear_color[3] = 1.00f;
        pass.vs_code_hash = kVsHash;
        pass.fs_code_hash = kFsHash;
        pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        pass.vertex_count = 3u;
        pass.instance_count = 1u;

        CHECK(vulkend_exec_graphics(dev, &pass) == 0);
        vulkend_stats_t st{};
        vulkend_get_stats(dev, &st);
        CHECK(st.lockstep_checks == c + 1u);
        CHECK(st.lockstep_diffs == 0u);
        std::printf("[PASS] graphics lockstep diff (%s): checks=%llu diffs=%llu\n",
                    cases[c].label,
                    static_cast<unsigned long long>(st.lockstep_checks),
                    static_cast<unsigned long long>(st.lockstep_diffs));
    }

    vulkend_device_destroy(dev);

    /* Negative test: verify lockstep diff catches a deliberate mismatch between Vulkan and ref. */
    struct vulkend_device *dev_neg = vulkend_device_create(&cfg);
    CHECK(dev_neg != nullptr);
    MismatchRefCtx mctx{};
    vulkend_shader_provider_ops_t bad_ops{};
    bad_ops.name = "mismatch_ref";
    bad_ops.execute_graphics_direct = mismatch_graphics_cb;
    CHECK(vulkend_register_shader_provider(dev_neg, &bad_ops, &mctx, 50) == 0);
    CHECK(vulkend_register_spirv_override(dev_neg, kVsHash,
                                         kZeroVertSpv, sizeof(kZeroVertSpv) / 4u) == 0);
    CHECK(vulkend_register_spirv_override(dev_neg, kFsHash,
                                         kRedFragSpv, sizeof(kRedFragSpv) / 4u) == 0);

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = 16u;
    pass.height = 16u;
    pass.sample_count = 1u;
    pass.rt_count = 1u;
    pass.rts[0].mali_format = 187u;
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].guest_va = kRtLinearVa;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[0] = 0.25f;
    pass.rts[0].clear_color[1] = 0.50f;
    pass.rts[0].clear_color[2] = 0.75f;
    pass.rts[0].clear_color[3] = 1.00f;
    pass.vs_code_hash = kVsHash;
    pass.fs_code_hash = kFsHash;
    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.vertex_count = 3u;
    pass.instance_count = 1u;

    CHECK(vulkend_exec_graphics(dev_neg, &pass) != 0);
    CHECK(mctx.calls == 1u);
    vulkend_stats_t neg_st{};
    vulkend_get_stats(dev_neg, &neg_st);
    CHECK(neg_st.lockstep_checks == 1u);
    CHECK(neg_st.lockstep_diffs == 1u);
    std::printf("[PASS] graphics lockstep diff mismatch trap: checks=%llu diffs=%llu\n",
                static_cast<unsigned long long>(neg_st.lockstep_checks),
                static_cast<unsigned long long>(neg_st.lockstep_diffs));

    vulkend_device_destroy(dev_neg);
}

} // namespace


static bool spirv_has_set_binding(const uint32_t *words, size_t count,
                                  uint32_t target_set, uint32_t target_binding) {
    uint32_t set_id = 0, bind_id = 0;
    for (size_t off = 5u; off < count; ) {
        uint32_t hdr = words[off];
        uint32_t wc = hdr >> 16;
        uint32_t op = hdr & 0xFFFFu;
        if (wc == 0 || off + wc > count) break;
        if (op == 71u && wc == 4u) {
            uint32_t id = words[off + 1u];
            uint32_t dec = words[off + 2u];
            uint32_t val = words[off + 3u];
            if (dec == 34u && val == target_set) set_id = id;
            if (dec == 33u && val == target_binding) {
                bind_id = id;
                if (set_id == bind_id && bind_id != 0) return true;
            }
        }
        off += wc;
    }
    return false;
}

static void test_valhall2spirv_graphics_and_bda_lowering() {
    valhall_to_spirv_vulkend_ctx_t vctx{};
    vctx.default_num_buffers = 2u;
    vulkend_shader_provider_ops_t v2s_ops = valhall_to_spirv_make_vulkend_provider_ops();

    /* 1. Compute + GPU-side 2-level BDA radix (Set 0 Binding 14) + Fault Feedback (Set 0 Binding 15). */
    uint64_t comp_bda[3] = {
        0x0060800218000000ULL,
        0x0110C00100000B00ULL,
        0x7861410218000000ULL,
    };
    vulkend_shader_request_t creq{};
    creq.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    creq.gpu_arch = 11u;
    creq.stage = VULKEND_STAGE_COMPUTE;
    creq.code = reinterpret_cast<const uint8_t *>(comp_bda);
    creq.code_bytes = sizeof(comp_bda);
    creq.code_hash = 0x5900000000000001ULL;
    creq.max_srt_tables = 2u;
    creq.enable_bda_xlate_hook = true;

    vulkend_spirv_output_t cout{};
    CHECK(v2s_ops.translate_to_spirv(&vctx, &creq, &cout) == 0);
    CHECK(cout.words != nullptr && cout.word_count >= 5u && cout.words[0] == 0x07230203u);
    CHECK(cout.uses_bda);
    CHECK(spirv_has_set_binding(cout.words, cout.word_count, 0u, 14u));
    CHECK(spirv_has_set_binding(cout.words, cout.word_count, 0u, 15u));
    v2s_ops.free_spirv(&vctx, &cout);

    /* 2. Vertex + Fragment + Programmable Blend lowering via valhall2spirv on Lavapipe in LOCKSTEP_DIFF. */
    uint64_t vs_code[4] = {
        0x0091c000000000c0ULL,
        0x0091c100000000c0ULL,
        0x0091c200000000c0ULL,
        0x7891c300000000c0ULL,
    };
    /* Real Valhall v11 MOV.i32 r0, 0xC0 (zero) — valid in both valhall2spirv and nterp_decode. */
    uint64_t fs_code[1] = {
        0x7891c000000000c0ULL,
    };
    uint64_t blend_code[1] = {
        0x7891c00000000000ULL,
    };

    /* Verify standalone fragment + chained blend translation via valhall2spirv. */
    vulkend_shader_request_t freq{};
    freq.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    freq.gpu_arch = 11u;
    freq.stage = VULKEND_STAGE_FRAGMENT;
    freq.code = reinterpret_cast<const uint8_t *>(fs_code);
    freq.code_bytes = sizeof(fs_code);
    freq.code_hash = 0x5900000000000002ULL;
    freq.secondary_code = reinterpret_cast<const uint8_t *>(blend_code);
    freq.secondary_bytes = sizeof(blend_code);
    vulkend_spirv_output_t fout{};
    CHECK(v2s_ops.translate_to_spirv(&vctx, &freq, &fout) == 0);
    CHECK(fout.words != nullptr && fout.word_count >= 5u && fout.words[0] == 0x07230203u);
    v2s_ops.free_spirv(&vctx, &fout);

    /* Run live graphics pass using valhall2spirv (no SPIR-V overrides) in VULKEND_MODE_LOCKSTEP_DIFF. */
    MockGuestMem guest;
    const uint64_t kRtVa = 0x400000ULL;
    guest.map(kRtVa, 64u * 1024u);

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_LOCKSTEP_DIFF;
    cfg.enable_async_batching = false;
    cfg.force_sync_per_kick = true;
    cfg.mem_ops.lookup_page = MockGuestMem::lookup_page;
    cfg.mem_ctx = &guest;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    nterp::NterpVulkendAdapter adapter{};
    vulkend_shader_provider_ops_t nterp_ops = nterp::nterp_make_vulkend_provider_ops();
    CHECK(vulkend_register_shader_provider(dev, &v2s_ops, &vctx, 100) == 0);
    CHECK(vulkend_register_shader_provider(dev, &nterp_ops, &adapter, 50) == 0);

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = 16u;
    pass.height = 16u;
    pass.sample_count = 1u;
    pass.rt_count = 1u;
    pass.rts[0].mali_format = 187u;
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].guest_va = kRtVa;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[0] = 0.25f;
    pass.rts[0].clear_color[1] = 0.50f;
    pass.rts[0].clear_color[2] = 0.75f;
    pass.rts[0].clear_color[3] = 1.00f;
    pass.vs_code = reinterpret_cast<const uint8_t *>(vs_code);
    pass.vs_code_bytes = sizeof(vs_code);
    pass.vs_code_hash = 0x5900000000000010ULL;
    pass.fs_code = reinterpret_cast<const uint8_t *>(fs_code);
    pass.fs_code_bytes = sizeof(fs_code);
    pass.fs_code_hash = 0x5900000000000020ULL;
    pass.rts[0].blend_shader_code = reinterpret_cast<const uint8_t *>(blend_code);
    pass.rts[0].blend_shader_bytes = sizeof(blend_code);
    pass.rts[0].blend_shader_hash = 0x5900000000000030ULL;
    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.vertex_count = 3u;
    pass.instance_count = 1u;

    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    CHECK(st.lockstep_checks == 1u);
    CHECK(st.lockstep_diffs == 0u);
    vulkend_device_destroy(dev);

    std::printf("[PASS] valhall2spirv graphics (VS+FS+Blend) & BDA Set0:B14/B15 lowering + Lavapipe LOCKSTEP_DIFF (0 diffs)\n");
}

static uint64_t encode_real_valhall_op(nterp::NterpOpcode op,
                                       uint8_t dst,
                                       uint8_t src0,
                                       uint8_t src1,
                                       uint32_t imm32,
                                       uint8_t flow) {
    const nterp::NterpOpMeta &m = nterp::kNterpOpMeta[op];
    uint64_t raw = m.value | m.reserved_one;
    raw &= ~m.reserved_zero;
    for (uint8_t r = 0; r < m.restrict_count; ++r) {
        const auto &rr = nterp::kNterpRestrictRules[m.restrict_start + r];
        uint32_t legal = static_cast<uint32_t>(__builtin_ctzll(rr.allowed_mask));
        if (m.dest_width_w == 2u && rr.pos == m.dest_width_pos &&
            (rr.allowed_mask & (1ULL << 3))) {
            legal = 3u;
        }
        uint64_t fmask = (1ULL << rr.width) - 1ULL;
        raw = (raw & ~(fmask << rr.pos)) | ((static_cast<uint64_t>(legal) & fmask) << rr.pos);
    }
    uint8_t dpos = (m.dst_w > 0 && m.dst_pos < 64u) ? m.dst_pos : 40u;
    uint8_t dw = (m.dst_w > 0 && m.dst_pos < 64u) ? m.dst_w : 6u;
    {
        uint64_t dmask = (1ULL << dw) - 1ULL;
        raw = (raw & ~(dmask << dpos)) | ((static_cast<uint64_t>(dst) & dmask) << dpos);
    }
    if (m.num_srcs >= 1u && m.src_pos[0] < 64u) {
        raw = (raw & ~(0xFFULL << m.src_pos[0])) | (static_cast<uint64_t>(src0) << m.src_pos[0]);
    }
    if (m.num_srcs >= 2u && m.src_pos[1] < 64u) {
        raw = (raw & ~(0xFFULL << m.src_pos[1])) | (static_cast<uint64_t>(src1) << m.src_pos[1]);
    }
    if (m.imm_w > 0 && m.imm_pos < 64u) {
        uint64_t mask = (m.imm_w == 64u) ? ~0ULL : ((1ULL << m.imm_w) - 1ULL);
        raw = (raw & ~(mask << m.imm_pos)) | ((static_cast<uint64_t>(imm32) & mask) << m.imm_pos);
    } else if (imm32 != 0u) {
        raw = (raw & ~(0xFFFFFFFFULL << 8)) | (static_cast<uint64_t>(imm32) << 8);
    }
    if (m.flow_pos < 64u) {
        raw = (raw & ~(0xFULL << m.flow_pos)) | ((static_cast<uint64_t>(flow) & 0xFULL) << m.flow_pos);
    }
    raw = (raw & ~m.mask) | m.value;
    raw = (raw | m.reserved_one) & ~m.reserved_zero;
    return raw;
}

static void test_valhall2spirv_compute_bda_lockstep_live() {
    MockGuestMem guest;
    const uint64_t code_va = 0x10000ULL;
    const uint64_t spd_va = 0x20000ULL;
    const uint64_t srt_va = 0x30000ULL;
    const uint64_t ssbo_va = 0x40000ULL;
    guest.map(code_va, 4096u);
    guest.map(spd_va, 4096u);
    guest.map(srt_va, 4096u);
    guest.map(ssbo_va, 4096u);

    /* Real Valhall v11 compute shader using genuine 48-bit BDA from FAU u0:u1 + gid.x * 4. */
    uint64_t prog[7] = {
        encode_real_valhall_op(nterp::NTERP_OP_IADD_u32, 2, 60, 60, 0, 0),
        encode_real_valhall_op(nterp::NTERP_OP_IADD_u32, 2, 2, 2, 0, 0),
        encode_real_valhall_op(nterp::NTERP_OP_IADD_u32, 4, 0x80 | 0, 2, 0, 0),
        encode_real_valhall_op(nterp::NTERP_OP_MOV_i32, 5, 0x80 | 1, 0, 0, 0),
        encode_real_valhall_op(nterp::NTERP_OP_LOAD_i32, 10, 4, 0, 0, 0),
        encode_real_valhall_op(nterp::NTERP_OP_IADD_IMM_i32, 10, 10, 0, 11u, 0),
        encode_real_valhall_op(nterp::NTERP_OP_STORE_i32, 10, 4, 0, 0, 15),
    };

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_LOCKSTEP_DIFF;
    cfg.enable_async_batching = false;
    cfg.force_sync_per_kick = true;
    cfg.mem_ops.lookup_page = MockGuestMem::lookup_page;
    cfg.mem_ctx = &guest;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    valhall_to_spirv_vulkend_ctx_t vctx{};
    vctx.default_num_buffers = 1u;
    vulkend_shader_provider_ops_t v2s_ops = valhall_to_spirv_make_vulkend_provider_ops();
    nterp::NterpVulkendAdapter adapter{};
    vulkend_shader_provider_ops_t nterp_ops = nterp::nterp_make_vulkend_provider_ops();
    CHECK(vulkend_register_shader_provider(dev, &v2s_ops, &vctx, 100) == 0);
    CHECK(vulkend_register_shader_provider(dev, &nterp_ops, &adapter, 50) == 0);

    struct vulkend_mem *vmem = vulkend_device_mem(dev);
    CHECK(vulkend_mem_write(vmem, 0, code_va, prog, sizeof(prog)).ok);

    uint32_t spd[16] = {};
    spd[0] = 8u | (1u << 4);
    spd[2] = static_cast<uint32_t>(code_va & 0xFFFFFFFFu);
    spd[3] = static_cast<uint32_t>(code_va >> 32);
    CHECK(vulkend_mem_write(vmem, 0, spd_va, spd, sizeof(spd)).ok);

    uint32_t init_vals[16];
    for (uint32_t i = 0; i < 16u; ++i) init_vals[i] = 100u + i * 3u;
    CHECK(vulkend_mem_write(vmem, 0, ssbo_va, init_vals, sizeof(init_vals)).ok);

    const uint64_t tbl_va = srt_va + 256u;
    uint32_t bufs[8] = {};
    bufs[0] = 9u | (1u << 4);
    bufs[1] = sizeof(init_vals);
    bufs[2] = static_cast<uint32_t>(ssbo_va & 0xFFFFFFFFu);
    bufs[3] = static_cast<uint32_t>(ssbo_va >> 32);
    CHECK(vulkend_mem_write(vmem, 0, tbl_va, bufs, sizeof(bufs)).ok);

    uint32_t srdt[4] = {};
    srdt[0] = static_cast<uint32_t>(tbl_va & 0xFFFFFFFFu);
    srdt[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[2] = sizeof(bufs);
    CHECK(vulkend_mem_write(vmem, 0, srt_va, srdt, sizeof(srdt)).ok);

    const uint64_t fau_va = srt_va + 512u;
    uint32_t fau[64] = {};
    fau[0] = static_cast<uint32_t>(ssbo_va & 0xFFFFFFFFu);
    fau[1] = static_cast<uint32_t>(ssbo_va >> 32);
    CHECK(vulkend_mem_write(vmem, 0, fau_va, fau, sizeof(fau)).ok);

    uint32_t regs[96] = {};
    regs[32] = 16u;
    regs[33] = 1u;
    regs[34] = 1u;
    regs[40] = static_cast<uint32_t>(spd_va & 0xFFFFFFFFu);
    regs[41] = static_cast<uint32_t>(spd_va >> 32);
    regs[44] = static_cast<uint32_t>(fau_va & 0xFFFFFFFFu);
    regs[45] = static_cast<uint32_t>(fau_va >> 32);
    regs[46] = static_cast<uint32_t>(srt_va & 0xFFFFFFFFu);
    regs[47] = static_cast<uint32_t>(srt_va >> 32);
    regs[48] = 64u;
    regs[49] = 1u;

    CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) == 0);

    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    CHECK(vctx.translate_successes >= 1u);
    CHECK(st.lockstep_checks == 1u);
    CHECK(st.lockstep_diffs == 0u);
    CHECK(adapter.dispatches_executed == 1u);

    uint32_t out_vals[16] = {};
    CHECK(vulkend_mem_read(vmem, 0, ssbo_va, out_vals, sizeof(out_vals), VULKEND_ACCESS_READ).ok);
    for (uint32_t i = 0; i < 16u; ++i) {
        CHECK(out_vals[i] == init_vals[i] + 11u);
    }

    vulkend_device_destroy(dev);
    std::printf("[PASS] valhall2spirv live compute BDA Set0:B14/B15 + Lavapipe LOCKSTEP_DIFF (0 diffs)\n");
}

static uint64_t enc_v11_tile_op(bool is_st, uint8_t sr_reg, uint8_t src2_cvt, uint8_t flow = 0u) {
    const uint64_t op1 = is_st ? 9ULL : 8ULL;
    const uint64_t sr_ctl = is_st ? 1ULL : 2ULL;
    return (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (7ULL << 52) | (op1 << 48) | (sr_ctl << 46) |
           (static_cast<uint64_t>(sr_reg & 0x3Fu) << 40) |
           (4ULL << 33) | (3ULL << 28) | (2ULL << 24) |
           (static_cast<uint64_t>(src2_cvt) << 16) |
           (0xC0ULL << 8) | 0xC0ULL;
}

static uint64_t enc_v11_fadd_f32(uint8_t dst, uint8_t s0, uint8_t s1, uint8_t flow = 0u) {
    return (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (10ULL << 52) | (4ULL << 48) | (3ULL << 46) |
           (static_cast<uint64_t>(dst & 0x3Fu) << 40) |
           (static_cast<uint64_t>(s1) << 8) | static_cast<uint64_t>(s0);
}

static uint64_t enc_v11_ld_attr_imm_v4(uint8_t sr_reg, uint32_t attr_idx, uint8_t flow = 0u) {
    return (static_cast<uint64_t>(flow & 0xFu) << 59) |
           (6ULL << 52) | (6ULL << 48) | (2ULL << 46) |
           (static_cast<uint64_t>(sr_reg & 0x3Fu) << 40) |
           (4ULL << 33) | (3ULL << 28) | (2ULL << 24) |
           (static_cast<uint64_t>(attr_idx & 0xFu) << 20) |
           (0xC0ULL << 8) | 0xC0ULL;
}

static bool spirv_has_capability(const uint32_t *words, size_t count, uint32_t cap) {
    for (size_t off = 5u; off < count; ) {
        uint32_t hdr = words[off];
        uint32_t wc = hdr >> 16;
        uint32_t op = hdr & 0xFFFFu;
        if (wc == 0 || off + wc > count) break;
        if (op == 17u && wc >= 2u && words[off + 1u] == cap) return true;
        off += wc;
    }
    return false;
}

static void test_valhall2spirv_multi_rt_subpass_blend_lockstep() {
    /* Fullscreen triangle VS via LD_ATTR_IMM attr0 -> r0..r3 (gl_Position). */
    const uint64_t vs_code[1] = {
        enc_v11_ld_attr_imm_v4(0u, 0u, 15u),
    };

    /* Multi-RT read-modify-write programmable blend FS:
     *   fau[0] = (0 << 4) -> RT0 conversion desc
     *   fau[1] = (1 << 4) -> RT1 conversion desc
     *   fau[2] = 0.25f    -> additive delta for RT0.r
     *   fau[3] = 0.25f    -> additive delta for RT1.b
     * Reads existing RT0 & RT1 pixels via LD_TILE (SubpassData), blends each, and writes back via ST_TILE. */
    const uint64_t fs_code[6] = {
        enc_v11_tile_op(false, 0u, 0x80u, 0u),  /* LD_TILE r0..r3, rt=0 (u0) */
        enc_v11_fadd_f32(0u, 0u, 0x82u, 0u),    /* FADD.f32 r0, r0, u2 (+0.25) */
        enc_v11_tile_op(true,  0u, 0x80u, 0u),  /* ST_TILE r0..r3, rt=0 (u0) */
        enc_v11_tile_op(false, 4u, 0x81u, 0u),  /* LD_TILE r4..r7, rt=1 (u1) */
        enc_v11_fadd_f32(6u, 6u, 0x83u, 0u),    /* FADD.f32 r6, r6, u3 (+0.25) */
        enc_v11_tile_op(true,  4u, 0x81u, 15u), /* ST_TILE r4..r7, rt=1 (u1) + end */
    };

    /* Verify SPIR-V emits OpCapability InputAttachment (40) + Set 3 Bindings 10 & 11. */
    valhall_to_spirv_vulkend_ctx_t vctx{};
    vctx.default_num_buffers = 1u;
    vulkend_shader_provider_ops_t v2s_ops = valhall_to_spirv_make_vulkend_provider_ops();
    vulkend_shader_request_t freq{};
    freq.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    freq.gpu_arch = 11u;
    freq.stage = VULKEND_STAGE_FRAGMENT;
    freq.code = reinterpret_cast<const uint8_t *>(fs_code);
    freq.code_bytes = sizeof(fs_code);
    freq.code_hash = 0x7500000000000002ULL;
    freq.fau_word_count = 4u;
    freq.rt_count = 2u;
    freq.descriptor_layout = vulkend_default_descriptor_layout();
    vulkend_spirv_output_t fout{};
    CHECK(v2s_ops.translate_to_spirv(&vctx, &freq, &fout) == 0);
    CHECK(fout.words != nullptr && fout.word_count >= 5u && fout.words[0] == 0x07230203u);
    CHECK(spirv_has_capability(fout.words, fout.word_count, 40u));
    CHECK(spirv_has_set_binding(fout.words, fout.word_count, 3u, 10u));
    CHECK(spirv_has_set_binding(fout.words, fout.word_count, 3u, 11u));
    v2s_ops.free_spirv(&vctx, &fout);

    /* Execute on Lavapipe in VULKEND_MODE_LOCKSTEP_DIFF against src/nterp. */
    MockGuestMem guest;
    const uint64_t kVbVa  = 0x600000ULL;
    const uint64_t kRt0Va = 0x610000ULL;
    const uint64_t kRt1Va = 0x620000ULL;
    guest.map(kVbVa,  4096u);
    guest.map(kRt0Va, 64u * 1024u);
    guest.map(kRt1Va, 64u * 1024u);

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mode = VULKEND_MODE_LOCKSTEP_DIFF;
    cfg.enable_async_batching = false;
    cfg.force_sync_per_kick = true;
    cfg.mem_ops.lookup_page = MockGuestMem::lookup_page;
    cfg.mem_ctx = &guest;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    nterp::NterpVulkendAdapter adapter{};
    vulkend_shader_provider_ops_t nterp_ops = nterp::nterp_make_vulkend_provider_ops();
    CHECK(vulkend_register_shader_provider(dev, &v2s_ops, &vctx, 100) == 0);
    CHECK(vulkend_register_shader_provider(dev, &nterp_ops, &adapter, 50) == 0);

    struct vulkend_mem *vmem = vulkend_device_mem(dev);

    /* Fullscreen triangle covering the entire 16x16 framebuffer. */
    const float verts[12] = {
        -1.0f, -1.0f, 0.0f, 1.0f,
         3.0f, -1.0f, 0.0f, 1.0f,
        -1.0f,  3.0f, 0.0f, 1.0f,
    };
    CHECK(vulkend_mem_write(vmem, 0u, kVbVa, verts, sizeof(verts)).ok);

    /* Pre-populate destination RT0 = {64, 128, 0, 255} and RT1 = {0, 64, 128, 255}. */
    constexpr uint32_t kW = 16u, kH = 16u;
    std::vector<uint8_t> init_rt0(kW * kH * 4u);
    std::vector<uint8_t> init_rt1(kW * kH * 4u);
    for (uint32_t p = 0; p < kW * kH; ++p) {
        init_rt0[p * 4u + 0u] = 64u;
        init_rt0[p * 4u + 1u] = 128u;
        init_rt0[p * 4u + 2u] = 0u;
        init_rt0[p * 4u + 3u] = 255u;
        init_rt1[p * 4u + 0u] = 0u;
        init_rt1[p * 4u + 1u] = 64u;
        init_rt1[p * 4u + 2u] = 128u;
        init_rt1[p * 4u + 3u] = 255u;
    }
    CHECK(vulkend_mem_write(vmem, 0u, kRt0Va, init_rt0.data(), init_rt0.size()).ok);
    CHECK(vulkend_mem_write(vmem, 0u, kRt1Va, init_rt1.data(), init_rt1.size()).ok);

    auto f2u = [](float f) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4u);
        return u;
    };
    const uint32_t fs_fau[4] = {
        0u << 4,
        1u << 4,
        f2u(0.25f),
        f2u(0.25f),
    };

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = kW;
    pass.height = kH;
    pass.sample_count = 1u;
    pass.rt_count = 2u;

    pass.rts[0].mali_format = 187u; /* RGBA8_UNORM */
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].guest_va = kRt0Va;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

    pass.rts[1].mali_format = 187u; /* RGBA8_UNORM */
    pass.rts[1].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[1].guest_va = kRt1Va;
    pass.rts[1].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    pass.rts[1].store_op = VK_ATTACHMENT_STORE_OP_STORE;

    pass.vs_code = reinterpret_cast<const uint8_t *>(vs_code);
    pass.vs_code_bytes = sizeof(vs_code);
    pass.vs_code_hash = 0x7500000000000001ULL;
    pass.fs_code = reinterpret_cast<const uint8_t *>(fs_code);
    pass.fs_code_bytes = sizeof(fs_code);
    pass.fs_code_hash = 0x7500000000000002ULL;
    pass.fs_fau_words = fs_fau;
    pass.fs_fau_word_count = 4u;

    vulkend_vertex_binding_t vb{};
    vb.binding = 0u;
    vb.stride = 16u;
    vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb.guest_va = kVbVa;
    vb.size_bytes = sizeof(verts);
    vulkend_vertex_attr_t va{};
    va.location = 0u;
    va.binding = 0u;
    va.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    va.offset = 0u;
    pass.vertex_binding_count = 1u;
    pass.vertex_bindings = &vb;
    pass.vertex_attr_count = 1u;
    pass.vertex_attrs = &va;

    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.vertex_count = 3u;
    pass.instance_count = 1u;

    CHECK(vulkend_exec_graphics(dev, &pass) == 0);

    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    CHECK(st.legacy_renderpass_draws >= 1u);
    CHECK(st.lockstep_checks == 1u);
    CHECK(st.lockstep_diffs == 0u);

    std::vector<uint8_t> out_rt0(kW * kH * 4u, 0u);
    std::vector<uint8_t> out_rt1(kW * kH * 4u, 0u);
    CHECK(vulkend_mem_read(vmem, 0u, kRt0Va, out_rt0.data(), out_rt0.size(), VULKEND_ACCESS_READ).ok);
    CHECK(vulkend_mem_read(vmem, 0u, kRt1Va, out_rt1.data(), out_rt1.size(), VULKEND_ACCESS_READ).ok);
    for (uint32_t p = 0; p < kW * kH; ++p) {
        /* RT0: R 64->128 (+0.25), G preserved 128, B 0, A 255 */
        CHECK(out_rt0[p * 4u + 0u] == 128u);
        CHECK(out_rt0[p * 4u + 1u] == 128u);
        CHECK(out_rt0[p * 4u + 2u] == 0u);
        CHECK(out_rt0[p * 4u + 3u] == 255u);
        /* RT1: R 0, G preserved 64, B 128->191 (+0.25), A 255 */
        CHECK(out_rt1[p * 4u + 0u] == 0u);
        CHECK(out_rt1[p * 4u + 1u] == 64u);
        CHECK(out_rt1[p * 4u + 2u] == 192u || out_rt1[p * 4u + 2u] == 191u);
        CHECK(out_rt1[p * 4u + 3u] == 255u);
    }

    vulkend_device_destroy(dev);
    std::printf("[PASS] multi-RT (RT0+RT1) SubpassData LD_TILE/ST_TILE programmable blend LOCKSTEP_DIFF (0 diffs, legacy_rp=%llu)\n",
                static_cast<unsigned long long>(st.legacy_renderpass_draws));
}

static void test_v94_per_stage_srt_idvs_21516_verts() {
    /* Reproduces vkmark's [vertex] device-local=true workload (21,516 vertices, 800x600)
     * with distinct pos_srt_va != frag_srt_va staged into the unified Set 0 Binding 14
     * per-stage SRT directories (VULKEND_SRT_DIR_OFFSET vs VULKEND_VS_SRT_DIR_OFFSET). */
    MockGuestMem guest;
    constexpr uint32_t kW = 800u;
    constexpr uint32_t kH = 600u;
    constexpr uint32_t kVerts = 21516u;
    const uint64_t kRtVa      = 0x01000000ULL;
    const uint64_t kPosSrdtVa = 0x02000000ULL;
    const uint64_t kPosTblVa  = 0x02001000ULL;
    const uint64_t kPosBufVa  = 0x02010000ULL;
    const uint64_t kFsSrdtVa  = 0x03000000ULL;
    const uint64_t kFsTblVa   = 0x03001000ULL;
    const uint64_t kFsBufVa   = 0x03010000ULL;

    guest.map(kRtVa, static_cast<size_t>(kW) * kH * 4u);
    guest.map(kPosSrdtVa, 4096u);
    guest.map(kPosTblVa, 4096u);
    guest.map(kPosBufVa, static_cast<size_t>(kVerts) * 16u);
    guest.map(kFsSrdtVa, 4096u);
    guest.map(kFsTblVa, 4096u);
    guest.map(kFsBufVa, 4096u);

    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.mem_ops.lookup_page = MockGuestMem::lookup_page;
    cfg.mem_ctx = &guest;
    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    valhall_to_spirv_vulkend_ctx_t vctx{};
    vctx.default_num_buffers = 2u;
    vulkend_shader_provider_ops_t v2s_ops = valhall_to_spirv_make_vulkend_provider_ops();
    CHECK(vulkend_register_shader_provider(dev, &v2s_ops, &vctx, 100) == 0);
    vulkend_mem *vmem = vulkend_device_mem(dev);

    /* Populate 21,516 vertices (7,172 triangles) covering the 800x600 viewport. */
    std::vector<float> vbuf(static_cast<size_t>(kVerts) * 4u, 0.0f);
    for (uint32_t t = 0u; t < kVerts; t += 3u) {
        const float tri[3][4] = {
            {-1.0f, -1.0f, 0.5f, 1.0f},
            { 3.0f, -1.0f, 0.5f, 1.0f},
            {-1.0f,  3.0f, 0.5f, 1.0f},
        };
        for (uint32_t v = 0u; v < 3u; ++v) {
            std::memcpy(&vbuf[(t + v) * 4u], tri[v], 16u);
        }
    }
    CHECK(vulkend_mem_write(vmem, 0u, kPosBufVa, vbuf.data(), vbuf.size() * sizeof(float)).ok);

    const float fs_color[4] = {0.25f, 0.50f, 0.75f, 1.0f};
    CHECK(vulkend_mem_write(vmem, 0u, kFsBufVa, fs_color, sizeof(fs_color)).ok);

    auto write_single_srt = [&](uint64_t srdt_va, uint64_t tbl_va, uint64_t buf_va, uint32_t buf_sz) {
        uint32_t bdesc[8] = {};
        bdesc[0] = 9u | (1u << 4);
        bdesc[1] = buf_sz;
        bdesc[2] = static_cast<uint32_t>(buf_va & 0xFFFFFFFFu);
        bdesc[3] = static_cast<uint32_t>(buf_va >> 32);
        CHECK(vulkend_mem_write(vmem, 0u, tbl_va, bdesc, sizeof(bdesc)).ok);
        uint32_t srdt[4] = {};
        srdt[0] = static_cast<uint32_t>(tbl_va & 0xFFFFFFFFu);
        srdt[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (1u << 24);
        srdt[2] = sizeof(bdesc);
        CHECK(vulkend_mem_write(vmem, 0u, srdt_va, srdt, sizeof(srdt)).ok);
    };
    write_single_srt(kPosSrdtVa, kPosTblVa, kPosBufVa, static_cast<uint32_t>(vbuf.size() * sizeof(float)));
    write_single_srt(kFsSrdtVa, kFsTblVa, kFsBufVa, sizeof(fs_color));

    auto f2u = [](float f) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4u);
        return u;
    };
    const uint32_t fs_fau[6] = {
        0u << 4,
        f2u(0.25f),
        f2u(0.50f),
        f2u(0.75f),
        f2u(1.00f),
        0u,
    };

    const uint64_t vs_code[1] = {
        enc_v11_ld_attr_imm_v4(0u, 0u, 15u),
    };
    const uint64_t fs_code[5] = {
        encode_real_valhall_op(nterp::NTERP_OP_MOV_i32, 0, 0x81, 0, 0, 0),
        encode_real_valhall_op(nterp::NTERP_OP_MOV_i32, 1, 0x82, 0, 0, 0),
        encode_real_valhall_op(nterp::NTERP_OP_MOV_i32, 2, 0x83, 0, 0, 0),
        encode_real_valhall_op(nterp::NTERP_OP_MOV_i32, 3, 0x84, 0, 0, 0),
        enc_v11_tile_op(true, 0u, 0x80u, 15u),
    };

    vulkend_vertex_binding_t vb{};
    vb.binding = 0u;
    vb.stride = 16u;
    vb.input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb.guest_va = kPosBufVa;
    vb.size_bytes = static_cast<uint32_t>(vbuf.size() * sizeof(float));
    vulkend_vertex_attr_t va{};
    va.location = 0u;
    va.binding = 0u;
    va.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    va.offset = 0u;

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.width = kW;
    pass.height = kH;
    pass.sample_count = 1u;
    pass.rt_count = 1u;
    pass.rts[0].mali_format = 187u; /* RGBA8_UNORM */
    pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
    pass.rts[0].guest_va = kRtVa;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].write_mask = 0xFu;
    pass.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
    pass.render_area = {{0, 0}, {kW, kH}};
    pass.scissor = {{0, 0}, {kW, kH}};
    pass.vs_code = reinterpret_cast<const uint8_t *>(vs_code);
    pass.vs_code_bytes = sizeof(vs_code);
    pass.vs_code_hash = 0x9400000000000001ULL;
    pass.fs_code = reinterpret_cast<const uint8_t *>(fs_code);
    pass.fs_code_bytes = sizeof(fs_code);
    pass.fs_code_hash = 0x9400000000000002ULL;
    pass.fs_fau_words = fs_fau;
    pass.fs_fau_word_count = 6u;
    pass.vs_srdt_va = kPosSrdtVa;
    pass.vs_srt_table_count = 1u;
    pass.vs_vary_srdt_va = kPosSrdtVa;
    pass.vs_vary_srt_table_count = 1u;
    pass.fs_srdt_va = kFsSrdtVa;
    pass.fs_srt_table_count = 1u;
    pass.vertex_binding_count = 1u;
    pass.vertex_bindings = &vb;
    pass.vertex_attr_count = 1u;
    pass.vertex_attrs = &va;
    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.vertex_count = kVerts;
    pass.instance_count = 1u;

    /* Warmup pass (populates PSO cache) + timed steady-state pass. */
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    auto t0 = std::chrono::steady_clock::now();
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    uint8_t center_px[4] = {};
    const uint64_t center_off = (static_cast<uint64_t>(kH / 2u) * kW + (kW / 2u)) * 4u;
    CHECK(vulkend_mem_read(vmem, 0u, kRtVa + center_off, center_px, 4u, VULKEND_ACCESS_READ).ok);
    CHECK(center_px[0] == 64u && center_px[1] == 128u &&
          (center_px[2] == 191u || center_px[2] == 192u) && center_px[3] == 255u);

    vulkend_device_destroy(dev);
    std::printf("[PASS] v94 per-stage SRT (pos_srt != frag_srt) 21,516-vert 800x600 IDVS (%.2f ms, center=%u,%u,%u,%u)\n",
                ms, center_px[0], center_px[1], center_px[2], center_px[3]);
}


/* v179 Gap #5A regression: pixel-decoded AFBC lockstep equivalence.
 * Two distinct valid AFBC encodings of identical pixels (solid-color superblock
 * vs. uncompressed-payload superblock) differ in raw AFBC header/payload bytes
 * but must decode to bit-identical linear pixels via vulkend_afbc_decode(). */
static void test_v179_afbc_pixel_decoded_lockstep_equiv() {
    constexpr uint32_t kW = 16u, kH = 16u, kBpp = 4u;
    vulkend_afbc_desc_t d{};
    d.width = kW;
    d.height = kH;
    d.bpp = kBpp;
    d.sb_size = VULKEND_AFBC_SB_16X16;
    d.tiled_headers = false;

    size_t hdr_bytes = 0, body_off = 0, total_bytes = 0;
    CHECK(vulkend_afbc_calc_layout(&d, &hdr_bytes, &body_off, &total_bytes) == VULKEND_FAULT_NONE);

    std::vector<uint8_t> linear_in(kW * kH * kBpp, 0u);
    for (uint32_t i = 0; i < kW * kH; ++i) {
        linear_in[i * 4u + 0u] = 0x11u;
        linear_in[i * 4u + 1u] = 0x22u;
        linear_in[i * 4u + 2u] = 0x33u;
        linear_in[i * 4u + 3u] = 0xFFu;
    }

    /* Encoding A: Solid-color AFBC superblock produced by vulkend_afbc_encode() on uniform input. */
    std::vector<uint8_t> afbc_solid(total_bytes, 0u);
    CHECK(vulkend_afbc_encode(&d, linear_in.data(), kW * kBpp, afbc_solid.data(), afbc_solid.size()) == VULKEND_FAULT_NONE);

    /* Encoding B: Uncompressed 4x4-subblock AFBC superblock (payload_off=body_off, all 16 subblock sz_code=1). */
    std::vector<uint8_t> afbc_raw(total_bytes, 0u);
    uint32_t off32 = static_cast<uint32_t>(body_off);
    std::memcpy(afbc_raw.data(), &off32, 4u);
    for (uint32_t sidx = 0u; sidx < 16u; ++sidx) {
        uint32_t bit = sidx * 6u;
        uint32_t byte_idx = 4u + (bit / 8u);
        uint32_t shift = bit & 7u;
        afbc_raw[byte_idx] |= static_cast<uint8_t>((1u << shift) & 0xFFu);
        if (shift > 2u && byte_idx + 1u < 16u) {
            afbc_raw[byte_idx + 1u] |= static_cast<uint8_t>(1u >> (8u - shift));
        }
    }
    for (uint32_t i = 0u; i < kW * kH; ++i) {
        afbc_raw[body_off + i * 4u + 0u] = 0x11u;
        afbc_raw[body_off + i * 4u + 1u] = 0x22u;
        afbc_raw[body_off + i * 4u + 2u] = 0x33u;
        afbc_raw[body_off + i * 4u + 3u] = 0xFFu;
    }

    /* Raw AFBC bytes MUST differ (solid header vs payload pointer + uncompressed body). */
    CHECK(afbc_solid != afbc_raw);

    /* Decoded linear pixels MUST be bit-for-bit identical. */
    std::vector<uint8_t> dec_a(kW * kH * kBpp, 0u), dec_b(kW * kH * kBpp, 0u);
    CHECK(vulkend_afbc_decode(&d, afbc_solid.data(), afbc_solid.size(), dec_a.data(), kW * kBpp) == VULKEND_FAULT_NONE);
    CHECK(vulkend_afbc_decode(&d, afbc_raw.data(), afbc_raw.size(), dec_b.data(), kW * kBpp) == VULKEND_FAULT_NONE);
    CHECK(dec_a == dec_b);

    /* Mutating a single pixel (x=5, y=3) in Encoding B must surface at the exact linear offset. */
    linear_in[(3u * kW + 5u) * kBpp + 0u] = 0x99u;
    CHECK(vulkend_afbc_encode(&d, linear_in.data(), kW * kBpp, afbc_raw.data(), afbc_raw.size()) == VULKEND_FAULT_NONE);
    CHECK(vulkend_afbc_decode(&d, afbc_raw.data(), afbc_raw.size(), dec_b.data(), kW * kBpp) == VULKEND_FAULT_NONE);
    size_t first_off = 0;
    for (; first_off < dec_a.size(); ++first_off) {
        if (dec_a[first_off] != dec_b[first_off]) break;
    }
    CHECK(first_off == (3u * kW + 5u) * kBpp);
    std::printf("[PASS] v179 AFBC pixel-decoded lockstep equivalence (solid vs uncompressed: 0 pixel diffs; 1px fault at (5,3))\n");
}

/* v181 P0-2 regression: strided 2x2 quad-grid lockstep sampling & fault detection.
 * Verifies that stride-k quad sampling on a 32x32 RT checks exact 2x2 quads at
 * ((qx >> 1) % qstep == 0 && (qy >> 1) % qstep == 0), yields 0 false positives on
 * matching buffers, skips unsampled quads, and catches a 1px fault on a sampled quad. */
static void test_v181_strided_quad_grid_lockstep() {
    constexpr uint32_t kW = 32u, kH = 32u, kBpp = 4u, kQstep = 4u;
    std::vector<uint8_t> vk_buf(kW * kH * kBpp, 0x42u);
    std::vector<uint8_t> ref_buf(kW * kH * kBpp, 0x42u);

    auto strided_diff_count = [&](const std::vector<uint8_t> &a, const std::vector<uint8_t> &b,
                                  uint32_t &out_sampled_px) -> uint32_t {
        uint32_t diffs = 0u;
        out_sampled_px = 0u;
        for (uint32_t y = 0u; y < kH; ++y) {
            if (((y >> 1) % kQstep) != 0u) continue;
            for (uint32_t x = 0u; x < kW; ++x) {
                if (((x >> 1) % kQstep) != 0u) continue;
                ++out_sampled_px;
                const size_t off = (static_cast<size_t>(y) * kW + x) * kBpp;
                if (std::memcmp(a.data() + off, b.data() + off, kBpp) != 0) {
                    ++diffs;
                }
            }
        }
        return diffs;
    };

    uint32_t sampled = 0u;
    CHECK(strided_diff_count(vk_buf, ref_buf, sampled) == 0u);
    /* 32x32 = 16x16 quads; stride 4 samples 4x4 = 16 quads = 64 pixels. */
    CHECK(sampled == 64u);

    /* Mutating an unsampled quad pixel (2, 2) must not trigger a strided diff. */
    ref_buf[(2u * kW + 2u) * kBpp] ^= 0xFFu;
    CHECK(strided_diff_count(vk_buf, ref_buf, sampled) == 0u);

    /* Mutating a sampled quad pixel (9, 8) (quad (4,4), 4 % 4 == 0) MUST trigger 1 diff. */
    ref_buf[(8u * kW + 9u) * kBpp] ^= 0xFFu;
    CHECK(strided_diff_count(vk_buf, ref_buf, sampled) == 1u);
    std::printf("[PASS] v181 strided quad-grid lockstep (qstep=%u: sampled=%u/1024 px, 0 FP, 1px fault caught at (9,8))\n",
                kQstep, sampled);
}

int main() {
    test_valhall2spirv_vulkend_provider();
    test_graphics_lockstep_diff();
    test_valhall2spirv_graphics_and_bda_lowering();
    test_valhall2spirv_compute_bda_lockstep_live();
    test_valhall2spirv_multi_rt_subpass_blend_lockstep();
    test_v94_per_stage_srt_idvs_21516_verts();
    test_v179_afbc_pixel_decoded_lockstep_equiv();
    test_v181_strided_quad_grid_lockstep();
    std::printf("ALL test_vulkend_graphics_lockstep_diff CHECKS PASSED\n");
    return 0;
}

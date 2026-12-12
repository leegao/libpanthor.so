#include "nterp/nterp.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "valhall_to_spirv_vulkend.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_format_tile.h"
#include "vulkend/vulkend_graphics.h"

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
        valhall_encode_insn(VH_OP_LOAD_I32, 0u, 0u, 0u, 0u, false),
        valhall_encode_alu_imm16(VH_OP_IADD_IMM_I32, 1u, 0u, 7u, false),
        valhall_encode_insn(VH_OP_STORE_I32, 1u, 1u, 0u, 0u, true),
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

int main() {
    test_valhall2spirv_vulkend_provider();
    test_graphics_lockstep_diff();
    std::printf("ALL test_vulkend_graphics_lockstep_diff CHECKS PASSED\n");
    return 0;
}

#include "analysis/vh_structurize.h"
#include "ir/spv_validate.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "valhall_to_spirv_vulkend.h"
#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,      \
                         #cond);                                                              \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

namespace {

uint64_t encode_vh_op(uint16_t op_id,
                      uint8_t dst_or_sr,
                      uint8_t src0,
                      uint8_t src1,
                      uint32_t imm16,
                      uint8_t flow_ctrl,
                      uint64_t extra_bits = 0ULL) {
    CHECK(op_id < nterp::kNterpTotalSpecs);
    const auto &m = nterp::kNterpOpMeta[op_id];
    uint64_t raw = 0ULL;
    raw |= static_cast<uint64_t>(src0 & 0xFFu);
    raw |= static_cast<uint64_t>(src1 & 0xFFu) << 8;
    if (imm16 != 0u) {
        raw |= static_cast<uint64_t>(imm16 & 0xFFFFu) << 8;
    }
    if (v2s::kVhLowerRules[op_id].dispatch <= v2s::VH_LDISP_ALU64) {
        raw |= (3ULL << 46);
    }
    raw |= static_cast<uint64_t>(dst_or_sr & 0x3Fu) << 40;
    raw |= static_cast<uint64_t>(flow_ctrl & 0xFu) << 59;
    raw |= extra_bits;
    raw = (raw & ~m.mask) | m.value;
    raw = (raw | m.reserved_one) & ~m.reserved_zero;
    const auto &dm = v2s::kVhOpMeta[op_id];
    for (uint16_t ri = 0; ri < dm.restrict_count; ++ri) {
        const auto &rule = v2s::kVhRestrictRules[dm.restrict_start + ri];
        const uint64_t fmask = (1ULL << rule.width) - 1ULL;
        const uint32_t cur = static_cast<uint32_t>((raw >> rule.pos) & fmask);
        if (((rule.allowed_mask >> cur) & 1ULL) == 0ULL && rule.allowed_mask != 0ULL) {
            const uint32_t first_ok = static_cast<uint32_t>(__builtin_ctzll(rule.allowed_mask));
            raw = (raw & ~(fmask << rule.pos)) | (static_cast<uint64_t>(first_ok) << rule.pos);
        }
    }
    return raw;
}

uint64_t encode_lea_buf_imm(uint8_t dst, uint8_t off_src, uint32_t tbl, uint32_t idx, uint8_t flow = 0u) {
    uint32_t enc_tbl = (tbl >= 60u) ? ((tbl & 3u) | 12u) : (tbl & 0xFu);
    uint64_t extra = (static_cast<uint64_t>(enc_tbl & 0xFu) << 8) |
                     (static_cast<uint64_t>(idx & 0xFu) << 12);
    return encode_vh_op(nterp::NTERP_OP_LEA_BUF_IMM, dst, off_src, 0u, 0u, flow, extra);
}

uint32_t count_spv_opcode(const std::vector<uint32_t> &spv, uint16_t target_op) {
    uint32_t count = 0u;
    size_t i = 5u;
    while (i < spv.size()) {
        const uint32_t w = spv[i];
        const uint16_t wc = static_cast<uint16_t>(w >> 16);
        const uint16_t op = static_cast<uint16_t>(w & 0xFFFFu);
        if (wc == 0u || i + wc > spv.size()) break;
        if (op == target_op) count++;
        i += wc;
    }
    return count;
}

struct SlabMmu {
    std::unordered_map<uint64_t, std::pair<void *, uint32_t>> pages;

    void map_pages(uint64_t guest_va, void *host_ptr, size_t size_bytes, uint32_t perms) {
        auto *base = static_cast<uint8_t *>(host_ptr);
        for (size_t off = 0; off < size_bytes; off += 4096u) {
            pages[(guest_va + off) >> 12] = {base + off, perms};
        }
    }

    static bool lookup(void *ctx, uint32_t /*as_nr*/, uint64_t vpn,
                       vulkend_page_info_t *out) {
        auto *self = static_cast<SlabMmu *>(ctx);
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->valid = true;
        out->host_ptr = it->second.first;
        out->phys_addr = vpn << 12;
        out->perm_flags = it->second.second;
        return true;
    }
};

struct FaultRecorder {
    std::vector<vulkend_fault_info_t> faults;
    static void on_fault(const vulkend_fault_info_t *fault, void *user) {
        auto *self = static_cast<FaultRecorder *>(user);
        if (fault) self->faults.push_back(*fault);
    }
};

/*
 * 9-instruction Valhall compute kernel using BDA loads & store:
 *   r9 = gid.x * 4
 *   r10:r11 = LEA_BUF_IMM(tbl=0, idx=0) + r9  (in buffer)
 *   r12 = LOAD.i32(r10:r11)                   (1st read -> fills TLB slot 0)
 *   r13 = LOAD.i32(r10:r11)                   (2nd read -> hits TLB slot 0!)
 *   r12 = r12 + r13 + 7
 *   r14:r15 = LEA_BUF_IMM(tbl=0, idx=1) + r9  (out buffer)
 *   STORE.i32(r14:r15, r12)                   (write -> fills TLB slot 0, shifts in to slot 1)
 */
static void build_bda_double_load_store_prog(uint64_t prog[9]) {
    prog[0] = encode_vh_op(nterp::NTERP_OP_IADD_u32, 9, 60, 60, 0, 0);
    prog[1] = encode_vh_op(nterp::NTERP_OP_IADD_u32, 9, 9, 9, 0, 0);
    prog[2] = encode_lea_buf_imm(10, 9, 0u, 0u, 0u);
    prog[3] = encode_vh_op(nterp::NTERP_OP_LOAD_i32, 12, 10, 0, 0, 0);
    prog[4] = encode_vh_op(nterp::NTERP_OP_LOAD_i32, 13, 10, 0, 0, 0);
    prog[5] = encode_vh_op(nterp::NTERP_OP_IADD_u32, 12, 12, 13, 0, 0);
    prog[6] = encode_vh_op(nterp::NTERP_OP_IADD_IMM_i32, 12, 12, 0, 7u, 0);
    prog[7] = encode_lea_buf_imm(14, 9, 0u, 1u, 0u);
    prog[8] = encode_vh_op(nterp::NTERP_OP_STORE_i32, 12, 14, 0, 0, 15);
}

static void test_spirv_structure_and_validation() {
    uint64_t prog[9] = {};
    build_bda_double_load_store_prog(prog);

    constexpr uint16_t kOpGroupNonUniformElect = 333u;
    constexpr uint16_t kOpGroupNonUniformAll = 334u;
    constexpr uint16_t kOpGroupNonUniformBroadcastFirst = 338u;

    auto translate_and_validate = [&](bool tlb, bool sg, std::vector<uint32_t> &spv_out) {
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.workgroup_size[0] = 64u;
        opts.srt_ssbo_count = 2u;
        opts.enable_bda_xlate_hook = true;
        opts.enable_gpu_desc_walk = true;
        opts.enable_bda_tlb = tlb;
        opts.enable_bda_tlb_subgroup = sg;

        v2s::VhCfgTranslateStats stats{};
        v2s::VhCfgDiag diag{};
        auto st = v2s::vh_translate_compute_cfg(prog, 9u, opts, spv_out, &stats, &diag);
        if (st != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "translate failed st=%d msg=%s\n", (int)st, diag.message.c_str());
        }
        CHECK(st == v2s::VhCfgStatus::Ok);
        CHECK(stats.uses_bda);
        v2s::SpvValidateReport vr = v2s::validate_spirv_out_of_process(spv_out.data(), spv_out.size());
        if (vr.status == v2s::SpvValidateStatus::InvalidSpirv ||
            vr.status == v2s::SpvValidateStatus::SpawnError) {
            std::fprintf(stderr, "[FAIL] spirv-val failed (tlb=%d sg=%d):\n%s\n",
                         tlb ? 1 : 0, sg ? 1 : 0, vr.validator_stderr.c_str());
            std::abort();
        }
    };

    // Mode A: TLB disabled
    {
        std::vector<uint32_t> spv;
        translate_and_validate(false, false, spv);
        CHECK(count_spv_opcode(spv, kOpGroupNonUniformBroadcastFirst) == 0u);
        CHECK(count_spv_opcode(spv, kOpGroupNonUniformAll) == 0u);
        CHECK(count_spv_opcode(spv, kOpGroupNonUniformElect) == 0u);
    }

    // Mode B: 2-slot TLB only (no subgroup broadcast)
    {
        std::vector<uint32_t> spv;
        translate_and_validate(true, false, spv);
        CHECK(count_spv_opcode(spv, kOpGroupNonUniformBroadcastFirst) == 0u);
        CHECK(count_spv_opcode(spv, kOpGroupNonUniformAll) == 0u);
        CHECK(count_spv_opcode(spv, kOpGroupNonUniformElect) == 0u);
    }

    auto count_fn_ctrl = [](const std::vector<uint32_t> &spv, uint32_t ctrl_bit) -> uint32_t {
        uint32_t hits = 0u;
        for (size_t i = 5u; i < spv.size();) {
            const uint32_t wc = spv[i] >> 16;
            const uint16_t op = static_cast<uint16_t>(spv[i] & 0xFFFFu);
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 54u /* OpFunction */ && wc >= 4u && (spv[i + 3u] & ctrl_bit) != 0u) {
                ++hits;
            }
            i += wc;
        }
        return hits;
    };

    // Mode C: 2-slot TLB + subgroup broadcast fast-path + P7.2a Inline fn_bda_translate
    {
        std::vector<uint32_t> spv;
        translate_and_validate(true, true, spv);
        CHECK(count_spv_opcode(spv, kOpGroupNonUniformBroadcastFirst) >= 3u);
        CHECK(count_spv_opcode(spv, kOpGroupNonUniformAll) >= 1u);
        CHECK(count_spv_opcode(spv, kOpGroupNonUniformElect) >= 1u);
        CHECK(count_fn_ctrl(spv, 1u /* Inline */) >= 1u);
        CHECK(count_fn_ctrl(spv, 2u /* DontInline (fn_bda_walk_page) */) >= 1u);
    }

    // Mode D (P7.2a): Vertex stage enables subgroup BDA broadcast + Inline fn_bda_translate;
    // Fragment stage must NOT emit subgroup BDA broadcast (helper invocations).
    for (v2s::VhShaderStage stg : {v2s::VhShaderStage::Vertex, v2s::VhShaderStage::Fragment}) {
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.stage = stg;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.srt_ssbo_count = 2u;
        opts.enable_bda_xlate_hook = true;
        opts.enable_gpu_desc_walk = true;
        opts.enable_bda_tlb = true;
        opts.enable_bda_tlb_subgroup = true;
        std::vector<uint32_t> spv;
        v2s::VhCfgTranslateStats stats{};
        v2s::VhCfgDiag diag{};
        auto st = v2s::vh_translate_shader_cfg(prog, 9u, opts, spv, &stats, &diag);
        CHECK(st == v2s::VhCfgStatus::Ok);
        CHECK(stats.uses_bda);
        v2s::SpvValidateReport vr = v2s::validate_spirv_out_of_process(spv.data(), spv.size());
        CHECK(vr.status != v2s::SpvValidateStatus::InvalidSpirv &&
              vr.status != v2s::SpvValidateStatus::SpawnError);
        CHECK(count_fn_ctrl(spv, 1u /* Inline */) >= 1u);
        if (stg == v2s::VhShaderStage::Vertex) {
            CHECK(count_spv_opcode(spv, kOpGroupNonUniformBroadcastFirst) >= 3u);
            CHECK(count_spv_opcode(spv, kOpGroupNonUniformAll) >= 1u);
            CHECK(count_spv_opcode(spv, kOpGroupNonUniformElect) >= 1u);
        } else {
            CHECK(count_spv_opcode(spv, kOpGroupNonUniformBroadcastFirst) == 0u);
            CHECK(count_spv_opcode(spv, kOpGroupNonUniformAll) == 0u);
            CHECK(count_spv_opcode(spv, kOpGroupNonUniformElect) == 0u);
        }
    }

    std::printf("[PASS] test_spirv_structure_and_validation (TLB off / TLB only / TLB+subgroup / P7.2a VS+FS+Inline)\n");
}

static void run_live_gpu_suite(bool enable_bda_tlb) {
    unsetenv("PANTHOR_STRICT_EMU");
    unsetenv("VULKEND_PERSISTENT_GPU_PT");
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    setenv("VULKEND_BDA_TLB", enable_bda_tlb ? "1" : "0", 1);
    setenv("VALHALL2SPIRV_VALIDATE_SPIRV", "1", 1);

    uint64_t prog[9] = {};
    build_bda_double_load_store_prog(prog);

    SlabMmu mmu;
    FaultRecorder fr;
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.mem_ops.lookup_page = SlabMmu::lookup;
    cfg.mem_ctx = &mmu;
    cfg.on_fault = FaultRecorder::on_fault;
    cfg.on_fault_user = &fr;

    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    valhall_to_spirv_vulkend_ctx_t v2s_ctx{};
    v2s_ctx.default_num_buffers = 2u;
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();
    CHECK(vulkend_register_shader_provider(dev, &ops, &v2s_ctx, 100) == 0);

    const size_t kSlabBytes = 1024u * 1024u;
    void *slab = mmap(nullptr, kSlabBytes, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(slab != MAP_FAILED);
    std::memset(slab, 0, kSlabBytes);

    int reg_rc = vulkend_register_phys_slab(dev, slab, kSlabBytes, 0x80000000ULL);
    auto *slab_u8 = static_cast<uint8_t *>(slab);

    uint8_t *in_pg0   = slab_u8 + 0u * 4096u;
    uint8_t *out_pg0  = slab_u8 + 1u * 4096u;
    uint8_t *bin_host = slab_u8 + 2u * 4096u;
    uint8_t *spd_host = slab_u8 + 3u * 4096u;
    uint8_t *fau_host = slab_u8 + 4u * 4096u;
    uint8_t *tbl_host = slab_u8 + 5u * 4096u;
    uint8_t *srdt_host = slab_u8 + 6u * 4096u;
    uint8_t *in_pg1   = slab_u8 + 10u * 4096u;  // Non-adjacent physical page!
    uint8_t *out_pg1  = slab_u8 + 12u * 4096u;  // Non-adjacent physical page!

    std::memcpy(bin_host, prog, sizeof(prog));

    const uint64_t in_va   = 0x000010000000ULL;
    const uint64_t out_va  = 0x000050400000ULL;
    const uint64_t bin_va  = 0x000020000000ULL;
    const uint64_t spd_va  = 0x000020001000ULL;
    const uint64_t fau_va  = 0x000020002000ULL;
    const uint64_t tbl_va  = 0x000030800000ULL;
    const uint64_t srdt_va = 0x000040C00000ULL;

    // Cross-page boundary guest VAs: starts 128 bytes (32 u32s) before 4 KiB page boundary!
    const uint64_t cross_in_pg0_va   = 0x000060000000ULL;
    const uint64_t cross_in_pg1_va   = 0x000060001000ULL;
    const uint64_t cross_in_base_va  = 0x000060000F80ULL;
    const uint64_t cross_out_pg0_va  = 0x000070000000ULL;
    const uint64_t cross_out_pg1_va  = 0x000070001000ULL;
    const uint64_t cross_out_base_va = 0x000070000F80ULL;

    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.map_pages(in_va, in_pg0, 4096u, rw);
    mmu.map_pages(out_va, out_pg0, 4096u, rw);
    mmu.map_pages(bin_va, bin_host, 4096u, rw | VULKEND_ACCESS_EXEC);
    mmu.map_pages(spd_va, spd_host, 4096u, rw);
    mmu.map_pages(fau_va, fau_host, 4096u, rw);
    mmu.map_pages(tbl_va, tbl_host, 4096u, rw);
    mmu.map_pages(srdt_va, srdt_host, 4096u, rw);
    mmu.map_pages(cross_in_pg0_va, in_pg0, 4096u, rw);
    mmu.map_pages(cross_in_pg1_va, in_pg1, 4096u, rw);
    mmu.map_pages(cross_out_pg0_va, out_pg0, 4096u, rw);
    mmu.map_pages(cross_out_pg1_va, out_pg1, 4096u, rw);

    if (reg_rc == 0) {
        CHECK(vulkend_notify_va_map(dev, 0u, in_va, in_pg0, 4096u, rw) == 0);
        CHECK(vulkend_notify_va_map(dev, 0u, out_va, out_pg0, 4096u, rw) == 0);
        CHECK(vulkend_notify_va_map(dev, 0u, tbl_va, tbl_host, 4096u, rw) == 0);
        CHECK(vulkend_notify_va_map(dev, 0u, srdt_va, srdt_host, 4096u, rw) == 0);
        CHECK(vulkend_notify_va_map(dev, 0u, cross_in_pg0_va, in_pg0, 4096u, rw) == 0);
        CHECK(vulkend_notify_va_map(dev, 0u, cross_in_pg1_va, in_pg1, 4096u, rw) == 0);
        CHECK(vulkend_notify_va_map(dev, 0u, cross_out_pg0_va, out_pg0, 4096u, rw) == 0);
        CHECK(vulkend_notify_va_map(dev, 0u, cross_out_pg1_va, out_pg1, 4096u, rw) == 0);
    }

    uint32_t spd[8] = {};
    spd[0] = 8u | (1u << 4);
    spd[2] = static_cast<uint32_t>(bin_va);
    spd[3] = static_cast<uint32_t>(bin_va >> 32);
    std::memcpy(spd_host, spd, sizeof(spd));

    uint32_t srdt[4] = {};
    srdt[0] = static_cast<uint32_t>(tbl_va);
    srdt[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[2] = 64u;
    std::memcpy(srdt_host, srdt, sizeof(srdt));

    auto run_dispatch = [&](uint64_t src_va, uint64_t dst_va, uint32_t wg_x, bool expect_ok) {
        uint32_t bufs[16] = {};
        bufs[0] = 9u | (1u << 4); bufs[1] = wg_x * 4u;
        bufs[2] = static_cast<uint32_t>(src_va); bufs[3] = static_cast<uint32_t>(src_va >> 32);
        bufs[8] = 9u | (1u << 4); bufs[9] = wg_x * 4u;
        bufs[10] = static_cast<uint32_t>(dst_va); bufs[11] = static_cast<uint32_t>(dst_va >> 32);
        std::memcpy(tbl_host, bufs, sizeof(bufs));

        uint32_t regs[96] = {};
        regs[32] = wg_x; regs[33] = 1u; regs[34] = 1u;
        regs[40] = static_cast<uint32_t>(spd_va);
        regs[41] = static_cast<uint32_t>(spd_va >> 32);
        regs[44] = static_cast<uint32_t>(fau_va);
        regs[45] = static_cast<uint32_t>(fau_va >> 32);
        regs[46] = static_cast<uint32_t>(srdt_va);
        regs[47] = static_cast<uint32_t>(srdt_va >> 32);
        regs[48] = 128u;
        regs[49] = 1u;

        int rc1 = vulkend_exec_cs_compute(dev, 0u, 0x04u, regs, 96u);
        int rc2 = vulkend_flush_pending(dev);
        if (expect_ok) {
            if (rc1 != 0 || rc2 != 0) {
                std::fprintf(stderr, "dispatch failed: src=0x%llx dst=0x%llx wg=%u rc1=%d rc2=%d faults=%zu\n",
                             (unsigned long long)src_va, (unsigned long long)dst_va, wg_x, rc1, rc2, fr.faults.size());
                CHECK(false);
            }
        }
    };

    // Case 1: Uniform-page 64-lane compute dispatch (2-slot TLB hit + subgroup broadcast)
    {
        fr.faults.clear();
        auto *in_u32 = reinterpret_cast<uint32_t *>(in_pg0);
        auto *out_u32 = reinterpret_cast<uint32_t *>(out_pg0);
        for (uint32_t i = 0u; i < 64u; ++i) {
            in_u32[i] = 100u + i * 3u;
            out_u32[i] = 0u;
        }
        run_dispatch(in_va, out_va, 64u, true);
        CHECK(fr.faults.empty());
        for (uint32_t i = 0u; i < 64u; ++i) {
            CHECK(out_u32[i] == 2u * (100u + i * 3u) + 7u);
        }
    }

    // Case 2: Cross-page boundary 64-lane compute dispatch (lanes 0..31 in pg0, 32..63 in pg1)
    {
        fr.faults.clear();
        std::memset(in_pg0, 0, 4096u);
        std::memset(in_pg1, 0, 4096u);
        std::memset(out_pg0, 0, 4096u);
        std::memset(out_pg1, 0, 4096u);
        auto *in_lo = reinterpret_cast<uint32_t *>(in_pg0 + 0xF80u);
        auto *in_hi = reinterpret_cast<uint32_t *>(in_pg1);
        for (uint32_t i = 0u; i < 32u; ++i) {
            in_lo[i] = 1000u + i;
            in_hi[i] = 2000u + i;
        }
        run_dispatch(cross_in_base_va, cross_out_base_va, 64u, true);
        CHECK(fr.faults.empty());
        auto *out_lo = reinterpret_cast<uint32_t *>(out_pg0 + 0xF80u);
        auto *out_hi = reinterpret_cast<uint32_t *>(out_pg1);
        for (uint32_t i = 0u; i < 32u; ++i) {
            CHECK(out_lo[i] == 2u * (1000u + i) + 7u);
            CHECK(out_hi[i] == 2u * (2000u + i) + 7u);
        }
    }

    // Case 3: Unmapped-page fault path (valid read + unmapped store VA = 0xDEADBEEF0040)
    {
        fr.faults.clear();
        const uint64_t bad_va = 0x0000DEADBEEF0040ULL;
        run_dispatch(in_va, bad_va, 1u, false);
        CHECK(!fr.faults.empty());
        CHECK(fr.faults[0].fault_va == bad_va);
        CHECK(fr.faults[0].kind == VULKEND_FAULT_MMU_TRANSLATION);
    }

    // Case 4 (W2.4): ARM Valhall bit-63 null/discard sentinel (0x8000000000000000 & +0x10)
    // must return 0 on LOAD and drop STORE with zero BDA faults, while VA=0x0 still faults.
    {
        const uint64_t sentinels[2] = {0x8000000000000000ULL, 0x8000000000000010ULL};
        for (uint64_t sva : sentinels) {
            // Bit-63 sentinel as STORE destination: write dropped, 0 faults.
            fr.faults.clear();
            run_dispatch(in_va, sva, 1u, true);
            CHECK(fr.faults.empty());

            // Bit-63 sentinel as LOAD source: read returns 0 -> out[i] = 2*0 + 7 = 7, 0 faults.
            fr.faults.clear();
            std::memset(out_pg0, 0xAA, 4096u);
            run_dispatch(sva, out_va, 1u, true);
            CHECK(fr.faults.empty());
            auto *out_u32 = reinterpret_cast<uint32_t *>(out_pg0);
            CHECK(out_u32[0] == 7u);
        }

        // Genuine null VA=0x0 must still raise an MMU translation fault.
        fr.faults.clear();
        run_dispatch(in_va, 0x0ULL, 1u, false);
        CHECK(!fr.faults.empty());
        CHECK(fr.faults[0].fault_va == 0x0ULL);
        CHECK(fr.faults[0].kind == VULKEND_FAULT_MMU_TRANSLATION);
    }

    // Case 5 (W6.5): ATOM_RETURN.i32 at ARM Valhall bit-63 null/discard sentinel
    // (0x8000000000000000 & +0x10) must drop the atomic and return 0 with 0 faults,
    // while valid mapped VA increments and returns old value, and VA=0x0 still faults.
    {
        auto encode_atom_ret = [&](uint8_t sr_in, uint8_t sr_out, uint8_t addr_src, uint32_t sub_opc) -> uint64_t {
            uint64_t extra = (static_cast<uint64_t>(sr_out & 0x3Fu) << 16) |
                             (static_cast<uint64_t>(sub_opc & 0xFu) << 22);
            return encode_vh_op(nterp::NTERP_OP_ATOM_RETURN_i32, sr_in, addr_src, 0u, 0u, 0u, extra);
        };
        // r10:r11 = LEA_BUF_IMM(tbl=0, idx=0) (target_va)
        // r14:r15 = LEA_BUF_IMM(tbl=0, idx=1) (out_va)
        // r8 = gid.x + 5 (= 5 for wg_x=1)
        // r12 = ATOM_RETURN.i32(add, r10:r11, r8)
        // STORE.i32(r14:r15, r12)
        const uint64_t atom_prog[6] = {
            encode_vh_op(nterp::NTERP_OP_IADD_u32, 9u, 60u, 60u, 0u, 0u),
            encode_lea_buf_imm(10u, 9u, 0u, 0u, 0u),
            encode_lea_buf_imm(14u, 9u, 0u, 1u, 0u),
            encode_vh_op(nterp::NTERP_OP_IADD_IMM_i32, 8u, 60u, 0u, 5u, 0u),
            encode_atom_ret(8u, 12u, 10u, 0u /* add */),
            encode_vh_op(nterp::NTERP_OP_STORE_i32, 12u, 14u, 0u, 0u, 15u),
        };
        const uint64_t atom_bin_va = bin_va + 256u;
        const uint64_t atom_spd_va = spd_va + 64u;
        std::memcpy(bin_host + 256u, atom_prog, sizeof(atom_prog));
        uint32_t atom_spd[8] = {};
        atom_spd[0] = 8u | (1u << 4);
        atom_spd[2] = static_cast<uint32_t>(atom_bin_va);
        atom_spd[3] = static_cast<uint32_t>(atom_bin_va >> 32);
        std::memcpy(spd_host + 64u, atom_spd, sizeof(atom_spd));

        auto run_atom = [&](uint64_t target_va, uint64_t dst_va, bool expect_ok) {
            uint32_t bufs[16] = {};
            bufs[0] = 9u | (1u << 4); bufs[1] = 4u;
            bufs[2] = static_cast<uint32_t>(target_va); bufs[3] = static_cast<uint32_t>(target_va >> 32);
            bufs[8] = 9u | (1u << 4); bufs[9] = 4u;
            bufs[10] = static_cast<uint32_t>(dst_va); bufs[11] = static_cast<uint32_t>(dst_va >> 32);
            std::memcpy(tbl_host, bufs, sizeof(bufs));

            uint32_t regs[96] = {};
            regs[32] = 1u; regs[33] = 1u; regs[34] = 1u;
            regs[40] = static_cast<uint32_t>(atom_spd_va);
            regs[41] = static_cast<uint32_t>(atom_spd_va >> 32);
            regs[44] = static_cast<uint32_t>(fau_va);
            regs[45] = static_cast<uint32_t>(fau_va >> 32);
            regs[46] = static_cast<uint32_t>(srdt_va);
            regs[47] = static_cast<uint32_t>(srdt_va >> 32);
            regs[48] = 128u;
            regs[49] = 1u;

            int rc1 = vulkend_exec_cs_compute(dev, 0u, 0x04u, regs, 96u);
            int rc2 = vulkend_flush_pending(dev);
            if (expect_ok) {
                if (rc1 != 0 || rc2 != 0) {
                    std::fprintf(stderr, "atom dispatch failed: target=0x%llx rc1=%d rc2=%d faults=%zu\n",
                                 (unsigned long long)target_va, rc1, rc2, fr.faults.size());
                    CHECK(false);
                }
            }
        };

        auto *in_u32 = reinterpret_cast<uint32_t *>(in_pg0);
        auto *out_u32 = reinterpret_cast<uint32_t *>(out_pg0);

        // Valid mapped VA: 40 + 5 -> mem=45, ret=40, 0 faults.
        fr.faults.clear();
        in_u32[0] = 40u;
        out_u32[0] = 0xDEADBEEFu;
        run_atom(in_va, out_va, true);
        CHECK(fr.faults.empty());
        CHECK(in_u32[0] == 45u);
        CHECK(out_u32[0] == 40u);

        // Bit-63 sentinels: atomic dropped, returns 0, 0 faults.
        const uint64_t sentinels[2] = {0x8000000000000000ULL, 0x8000000000000010ULL};
        for (uint64_t sva : sentinels) {
            fr.faults.clear();
            out_u32[0] = 0xCAFEBABEu;
            run_atom(sva, out_va, true);
            CHECK(fr.faults.empty());
            CHECK(out_u32[0] == 0u);
        }

        // Genuine null VA=0x0 must still raise an MMU translation fault.
        fr.faults.clear();
        run_atom(0x0ULL, out_va, false);
        CHECK(!fr.faults.empty());
        CHECK(fr.faults[0].fault_va == 0x0ULL);
        CHECK(fr.faults[0].kind == VULKEND_FAULT_MMU_TRANSLATION);
    }

    munmap(slab, kSlabBytes);
    vulkend_device_destroy(dev);
    unsetenv("VULKEND_BDA_TLB");
    unsetenv("VULKEND_FAST_UMA_DESC");

    std::printf("[PASS] run_live_gpu_suite (VULKEND_BDA_TLB=%d: uniform-page, cross-page boundary, unmapped fault)\n",
                enable_bda_tlb ? 1 : 0);
}

}  // namespace

int main() {
    test_spirv_structure_and_validation();
    run_live_gpu_suite(true);
    run_live_gpu_suite(false);
    std::printf("ALL test_valhall2spirv_bda_tlb CHECKS PASSED\n");
    return 0;
}

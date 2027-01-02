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

struct SlabMmu {
    std::unordered_map<uint64_t, std::pair<void *, uint32_t>> pages;

    void map_pages(uint64_t guest_va, void *host_ptr, size_t size_bytes, uint32_t perms) {
        auto *base = static_cast<uint8_t *>(host_ptr);
        for (size_t off = 0; off < size_bytes; off += 4096u) {
            pages[(guest_va + off) >> 12] = {base + off, perms};
        }
    }

    void unmap_pages(uint64_t guest_va, size_t size_bytes) {
        for (size_t off = 0; off < size_bytes; off += 4096u) {
            pages.erase((guest_va + off) >> 12);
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

/* 7-instruction Valhall compute kernel: out[gid.x] = in[gid.x] + 42. */
static void build_add42_program(uint64_t prog[7]) {
    prog[0] = encode_vh_op(nterp::NTERP_OP_IADD_u32, 9, 60, 60, 0, 0);
    prog[1] = encode_vh_op(nterp::NTERP_OP_IADD_u32, 9, 9, 9, 0, 0);
    prog[2] = encode_lea_buf_imm(10, 9, 0u, 0u, 0u);
    prog[3] = encode_vh_op(nterp::NTERP_OP_LOAD_i32, 12, 10, 0, 0, 0);
    prog[4] = encode_vh_op(nterp::NTERP_OP_IADD_IMM_i32, 12, 12, 0, 42u, 0);
    prog[5] = encode_lea_buf_imm(14, 9, 0u, 1u, 0u);
    prog[6] = encode_vh_op(nterp::NTERP_OP_STORE_i32, 12, 14, 0, 0, 15);
}

/**
 * Verifies SPIR-V validation and live Lavapipe execution parity for Valhall
 * LEA_BUF_IMM + LOAD.i32 + IADD_IMM + STORE.i32 between:
 *   - Legacy Set 1 static SSBO path (VULKEND_FAST_UMA_DESC=0)
 *   - Phase 2 GPU-side 2-level persistent PT + SRDT walk (VULKEND_FAST_UMA_DESC=1)
 */
static void test_v128_gpu_desc_walk_ssbo_parity() {
    uint64_t prog[7] = {};
    build_add42_program(prog);

    /* First verify direct valhall2spirv translation + spirv-val with enable_gpu_desc_walk=true. */
    {
        v2s::VhCfgTranslateOptions opts{};
        opts.gpu_arch = 11u;
        opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
        opts.workgroup_size[0] = 16u;
        opts.srt_ssbo_count = 2u;
        opts.enable_bda_xlate_hook = true;
        opts.enable_gpu_desc_walk = true;

        std::vector<uint32_t> spv;
        v2s::VhCfgTranslateStats stats{};
        v2s::VhCfgDiag diag{};
        auto st = v2s::vh_translate_compute_cfg(prog, 7u, opts, spv, &stats, &diag);
        if (st != v2s::VhCfgStatus::Ok) {
            std::fprintf(stderr, "translate failed st=%d pc=%u op=%u msg=%s\n",
                         (int)st, diag.fault_pc, diag.fault_opcode, diag.message.c_str());
        }
        CHECK(st == v2s::VhCfgStatus::Ok);
        CHECK(stats.uses_bda);
        v2s::SpvValidateReport vr = v2s::validate_spirv_out_of_process(spv.data(), spv.size());
        if (vr.status == v2s::SpvValidateStatus::InvalidSpirv ||
            vr.status == v2s::SpvValidateStatus::SpawnError) {
            std::fprintf(stderr, "[FAIL] spirv-val failed:\n%s\n%s\n",
                         vr.validator_stderr.c_str(), vr.disassembly.c_str());
            std::abort();
        }
    }

    auto run_mode = [&](bool fast_uma_desc) -> std::vector<uint32_t> {
        unsetenv("PANTHOR_STRICT_EMU");
        unsetenv("VULKEND_PERSISTENT_GPU_PT");
        setenv("VULKEND_FAST_UMA_DESC", fast_uma_desc ? "1" : "0", 1);
        setenv("VALHALL2SPIRV_VALIDATE_SPIRV", "1", 1);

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

        /* Place SRDT, Buffer table, input SSBO, and output SSBO in distinct 4 MiB L2 leaves. */
        const uint64_t in_va   = 0x000010000000ULL;
        const uint64_t out_va  = 0x000050400000ULL;
        const uint64_t bin_va  = 0x000020000000ULL;
        const uint64_t spd_va  = 0x000020001000ULL;
        const uint64_t fau_va  = 0x000020002000ULL;
        const uint64_t tbl_va  = 0x000030800000ULL;
        const uint64_t srdt_va = 0x000040C00000ULL;

        uint32_t *in_host   = reinterpret_cast<uint32_t *>(slab_u8 + 0u * 4096u);
        uint32_t *out_host  = reinterpret_cast<uint32_t *>(slab_u8 + 1u * 4096u);
        uint8_t *bin_host   = slab_u8 + 2u * 4096u;
        uint8_t *spd_host   = slab_u8 + 3u * 4096u;
        uint32_t *fau_host  = reinterpret_cast<uint32_t *>(slab_u8 + 4u * 4096u);
        uint8_t *tbl_host   = slab_u8 + 5u * 4096u;
        uint8_t *srdt_host  = slab_u8 + 6u * 4096u;

        for (uint32_t i = 0; i < 16u; ++i) {
            in_host[i] = 1000u + i * 13u;
            out_host[i] = 0u;
        }
        std::memcpy(bin_host, prog, sizeof(prog));

        const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
        mmu.map_pages(in_va, in_host, 4096u, rw);
        mmu.map_pages(out_va, out_host, 4096u, rw);
        mmu.map_pages(bin_va, bin_host, 4096u, rw | VULKEND_ACCESS_EXEC);
        mmu.map_pages(spd_va, spd_host, 4096u, rw);
        mmu.map_pages(fau_va, fau_host, 4096u, rw);
        mmu.map_pages(tbl_va, tbl_host, 4096u, rw);
        mmu.map_pages(srdt_va, srdt_host, 4096u, rw);

        if (reg_rc == 0 && fast_uma_desc) {
            CHECK(vulkend_notify_va_map(dev, 0u, in_va, in_host, 4096u, rw) == 0);
            CHECK(vulkend_notify_va_map(dev, 0u, out_va, out_host, 4096u, rw) == 0);
            CHECK(vulkend_notify_va_map(dev, 0u, tbl_va, tbl_host, 4096u, rw) == 0);
            CHECK(vulkend_notify_va_map(dev, 0u, srdt_va, srdt_host, 4096u, rw) == 0);
        }

        uint32_t spd[8] = {};
        spd[0] = 8u | (1u << 4);
        spd[2] = static_cast<uint32_t>(bin_va);
        spd[3] = static_cast<uint32_t>(bin_va >> 32);
        std::memcpy(spd_host, spd, sizeof(spd));

        uint32_t bufs[16] = {};
        bufs[0] = 9u | (1u << 4); bufs[1] = 64u;
        bufs[2] = static_cast<uint32_t>(in_va); bufs[3] = static_cast<uint32_t>(in_va >> 32);
        bufs[8] = 9u | (1u << 4); bufs[9] = 64u;
        bufs[10] = static_cast<uint32_t>(out_va); bufs[11] = static_cast<uint32_t>(out_va >> 32);
        std::memcpy(tbl_host, bufs, sizeof(bufs));

        uint32_t srdt[4] = {};
        srdt[0] = static_cast<uint32_t>(tbl_va);
        srdt[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (1u << 24);
        srdt[2] = sizeof(bufs);
        std::memcpy(srdt_host, srdt, sizeof(srdt));

        uint32_t regs[96] = {};
        regs[32] = 16u; regs[33] = 1u; regs[34] = 1u;
        regs[40] = static_cast<uint32_t>(spd_va);
        regs[41] = static_cast<uint32_t>(spd_va >> 32);
        regs[44] = static_cast<uint32_t>(fau_va);
        regs[45] = static_cast<uint32_t>(fau_va >> 32);
        regs[46] = static_cast<uint32_t>(srdt_va);
        regs[47] = static_cast<uint32_t>(srdt_va >> 32);
        regs[48] = 128u;
        regs[49] = 1u;

        CHECK(vulkend_exec_cs_compute(dev, 0u, 0x04u, regs, 96u) == 0);
        CHECK(vulkend_flush_pending(dev) == 0);
        CHECK(fr.faults.empty());

        std::vector<uint32_t> result(out_host, out_host + 16u);
        munmap(slab, kSlabBytes);
        vulkend_device_destroy(dev);
        return result;
    };

    std::vector<uint32_t> legacy_out = run_mode(false);
    std::vector<uint32_t> gpu_walk_out = run_mode(true);
    CHECK(legacy_out.size() == 16u && gpu_walk_out.size() == 16u);
    for (uint32_t i = 0; i < 16u; ++i) {
        const uint32_t expected = (1000u + i * 13u) + 42u;
        CHECK(legacy_out[i] == expected);
        CHECK(gpu_walk_out[i] == expected);
    }

    unsetenv("VULKEND_FAST_UMA_DESC");
    std::printf("[PASS] test_v128_gpu_desc_walk_ssbo_parity (16 lanes exact match)\n");
}

/**
 * Verifies GPU-side 2-level persistent PT fault safety with scratch_page_bda:
 *   A. Unmapped VA in Buffer descriptor 0 -> VULKEND_FAULT_MMU_TRANSLATION,
 *      zero GPU crash/hang, scratch page returns 0 -> out[i] = 0 + 42.
 *   B. Read-only VA in Buffer descriptor 1 -> VULKEND_FAULT_MMU_PERMISSION,
 *      zero GPU crash/hang, store redirected to scratch_page_bda so RO buffer
 *      retains 0xDEADBEEF untouched.
 */
static void test_v128_gpu_desc_walk_fault_safety_scratch_page() {
    uint64_t prog[7] = {};
    build_add42_program(prog);

    unsetenv("PANTHOR_STRICT_EMU");
    unsetenv("VULKEND_PERSISTENT_GPU_PT");
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    setenv("VALHALL2SPIRV_VALIDATE_SPIRV", "1", 1);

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
    if (reg_rc != 0) {
        std::printf("[INFO] UMA host slab import unsupported on this ICD (rc=%d); "
                    "skipping GPU PT fault safety subtest\n", reg_rc);
        munmap(slab, kSlabBytes);
        vulkend_device_destroy(dev);
        unsetenv("VULKEND_FAST_UMA_DESC");
        return;
    }

    auto *slab_u8 = static_cast<uint8_t *>(slab);
    const uint64_t in_va       = 0x000010000000ULL;
    const uint64_t out_va      = 0x000050400000ULL;
    const uint64_t ro_out_va   = 0x000060800000ULL;
    const uint64_t unmapped_va = 0x000090000000ULL;
    const uint64_t bin_va      = 0x000020000000ULL;
    const uint64_t spd_va      = 0x000020001000ULL;
    const uint64_t fau_va      = 0x000020002000ULL;
    const uint64_t tbl_va      = 0x000030800000ULL;
    const uint64_t srdt_va     = 0x000040C00000ULL;

    uint32_t *in_host     = reinterpret_cast<uint32_t *>(slab_u8 + 0u * 4096u);
    uint32_t *out_host    = reinterpret_cast<uint32_t *>(slab_u8 + 1u * 4096u);
    uint32_t *ro_out_host = reinterpret_cast<uint32_t *>(slab_u8 + 2u * 4096u);
    uint8_t *bin_host     = slab_u8 + 3u * 4096u;
    uint8_t *spd_host     = slab_u8 + 4u * 4096u;
    uint32_t *fau_host    = reinterpret_cast<uint32_t *>(slab_u8 + 5u * 4096u);
    uint8_t *tbl_host     = slab_u8 + 6u * 4096u;
    uint8_t *srdt_host    = slab_u8 + 7u * 4096u;

    for (uint32_t i = 0; i < 16u; ++i) {
        in_host[i] = 500u + i;
        out_host[i] = 0xAAAAAAAAu;
        ro_out_host[i] = 0xDEADBEEFu;
    }
    std::memcpy(bin_host, prog, sizeof(prog));

    const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
    mmu.map_pages(in_va, in_host, 4096u, rw);
    mmu.map_pages(out_va, out_host, 4096u, rw);
    mmu.map_pages(ro_out_va, ro_out_host, 4096u, VULKEND_ACCESS_READ);
    mmu.map_pages(bin_va, bin_host, 4096u, rw | VULKEND_ACCESS_EXEC);
    mmu.map_pages(spd_va, spd_host, 4096u, rw);
    mmu.map_pages(fau_va, fau_host, 4096u, rw);
    mmu.map_pages(tbl_va, tbl_host, 4096u, rw);
    mmu.map_pages(srdt_va, srdt_host, 4096u, rw);

    CHECK(vulkend_notify_va_map(dev, 0u, in_va, in_host, 4096u, rw) == 0);
    CHECK(vulkend_notify_va_map(dev, 0u, out_va, out_host, 4096u, rw) == 0);
    CHECK(vulkend_notify_va_map(dev, 0u, ro_out_va, ro_out_host, 4096u, VULKEND_ACCESS_READ) == 0);
    CHECK(vulkend_notify_va_map(dev, 0u, tbl_va, tbl_host, 4096u, rw) == 0);
    CHECK(vulkend_notify_va_map(dev, 0u, srdt_va, srdt_host, 4096u, rw) == 0);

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

    uint32_t regs[96] = {};
    regs[32] = 16u; regs[33] = 1u; regs[34] = 1u;
    regs[40] = static_cast<uint32_t>(spd_va);
    regs[41] = static_cast<uint32_t>(spd_va >> 32);
    regs[44] = static_cast<uint32_t>(fau_va);
    regs[45] = static_cast<uint32_t>(fau_va >> 32);
    regs[46] = static_cast<uint32_t>(srdt_va);
    regs[47] = static_cast<uint32_t>(srdt_va >> 32);
    regs[48] = 128u;
    regs[49] = 1u;

    /* Subtest A: Unmapped input VA -> TRANSLATION fault, scratch page returns 0. */
    {
        fr.faults.clear();
        uint32_t bufs[16] = {};
        bufs[0] = 9u | (1u << 4); bufs[1] = 64u;
        bufs[2] = static_cast<uint32_t>(unmapped_va);
        bufs[3] = static_cast<uint32_t>(unmapped_va >> 32);
        bufs[8] = 9u | (1u << 4); bufs[9] = 64u;
        bufs[10] = static_cast<uint32_t>(out_va);
        bufs[11] = static_cast<uint32_t>(out_va >> 32);
        std::memcpy(tbl_host, bufs, sizeof(bufs));

        int rc = vulkend_exec_cs_compute(dev, 0u, 0x04u, regs, 96u);
        (void)rc;
        vulkend_flush_pending(dev);

        bool saw_translation = false;
        for (const auto &f : fr.faults) {
            if (f.kind == VULKEND_FAULT_MMU_TRANSLATION &&
                f.fault_va >= unmapped_va && f.fault_va < unmapped_va + 64u) {
                saw_translation = true;
            }
        }
        CHECK(saw_translation);
        /* Scratch page was zero-initialized, so out[i] should be 0 + 42 = 42. */
        for (uint32_t i = 0; i < 16u; ++i) {
            CHECK(out_host[i] == 42u);
        }
    }

    /* Subtest B: Read-only output VA -> PERMISSION fault, store redirected to scratch page,
     * RO buffer retains 0xDEADBEEF untouched. */
    {
        fr.faults.clear();
        uint32_t bufs[16] = {};
        bufs[0] = 9u | (1u << 4); bufs[1] = 64u;
        bufs[2] = static_cast<uint32_t>(in_va);
        bufs[3] = static_cast<uint32_t>(in_va >> 32);
        bufs[8] = 9u | (1u << 4); bufs[9] = 64u;
        bufs[10] = static_cast<uint32_t>(ro_out_va);
        bufs[11] = static_cast<uint32_t>(ro_out_va >> 32);
        std::memcpy(tbl_host, bufs, sizeof(bufs));

        int rc = vulkend_exec_cs_compute(dev, 0u, 0x04u, regs, 96u);
        (void)rc;
        vulkend_flush_pending(dev);

        bool saw_permission = false;
        for (const auto &f : fr.faults) {
            if (f.kind == VULKEND_FAULT_MMU_PERMISSION &&
                f.fault_va >= ro_out_va && f.fault_va < ro_out_va + 64u) {
                saw_permission = true;
            }
        }
        CHECK(saw_permission);
        for (uint32_t i = 0; i < 16u; ++i) {
            CHECK(ro_out_host[i] == 0xDEADBEEFu);
        }
    }

    munmap(slab, kSlabBytes);
    vulkend_device_destroy(dev);
    unsetenv("VULKEND_FAST_UMA_DESC");
    std::printf("[PASS] test_v128_gpu_desc_walk_fault_safety_scratch_page\n");
}

void test_v131_uses_bda_store_metadata() {
    uint64_t rw_prog[7] = {};
    build_add42_program(rw_prog);
    /* Read-only variant: keep LEA_BUF_IMM + LOAD.i32 + IADD_IMM, replace STORE.i32 with NOP.end. */
    uint64_t ro_prog[7] = {};
    std::memcpy(ro_prog, rw_prog, sizeof(rw_prog));
    ro_prog[5] = encode_vh_op(nterp::NTERP_OP_NOP, 0u, 0u, 0u, 0u, 8u);
    ro_prog[6] = encode_vh_op(nterp::NTERP_OP_NOP, 0u, 0u, 0u, 0u, 8u);

    valhall_to_spirv_vulkend_ctx_t ctx{};
    ctx.default_num_buffers = 2u;
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();

    vulkend_shader_request_t req{};
    req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    req.stage = VULKEND_STAGE_COMPUTE;
    req.gpu_arch = 11u;
    req.workgroup_size[0] = 16u;
    req.workgroup_size[1] = 1u;
    req.workgroup_size[2] = 1u;
    req.enable_gpu_desc_walk = true;

    vulkend_spirv_output_t out_ro{};
    req.code = reinterpret_cast<const uint8_t *>(ro_prog);
    req.code_bytes = sizeof(ro_prog);
    CHECK(ops.translate_to_spirv(&ctx, &req, &out_ro) == 0);
    CHECK(out_ro.words != nullptr && out_ro.word_count > 0u);
    CHECK(!out_ro.uses_bda_store);
    ops.free_spirv(&ctx, &out_ro);

    vulkend_spirv_output_t out_rw{};
    req.code = reinterpret_cast<const uint8_t *>(rw_prog);
    req.code_bytes = sizeof(rw_prog);
    CHECK(ops.translate_to_spirv(&ctx, &req, &out_rw) == 0);
    CHECK(out_rw.words != nullptr && out_rw.word_count > 0u);
    CHECK(out_rw.uses_bda_store);
    ops.free_spirv(&ctx, &out_rw);

    std::printf("[PASS] test_v131_uses_bda_store_metadata\n");
}

} // namespace

void test_v133_vertex_st_cvt_and_idvs_out_not_bda_store() {
    valhall_to_spirv_vulkend_ctx_t ctx{};
    ctx.default_num_buffers = 2u;
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();

    /* 1. Vertex shader with ST_CVT (gl_Position output via VhGfxLower::lower_st_cvt) -> uses_bda_store MUST be false */
    const uint64_t vs_st_cvt_prog[] = {
        encode_vh_op(nterp::NTERP_OP_IADD_IMM_i32, 0u, 0xC0u, 0u, 0x3F800000u, 0u),
        0x5071404836460044ULL | (8ULL << 59), /* Real DDK r54p3 ST_CVT with FLOW_END */
    };
    {
        vulkend_shader_request_t req{};
        req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        req.stage = VULKEND_STAGE_VERTEX;
        req.gpu_arch = 11u;
        req.enable_gpu_desc_walk = true;
        req.code = reinterpret_cast<const uint8_t *>(vs_st_cvt_prog);
        req.code_bytes = sizeof(vs_st_cvt_prog);
        vulkend_spirv_output_t out{};
        CHECK(ops.translate_to_spirv(&ctx, &req, &out) == 0);
        CHECK(out.words != nullptr && out.word_count > 0u);
        CHECK(!out.uses_bda_store);
        ops.free_spirv(&ctx, &out);
    }

    /* 2. Vertex shader with LEA_BUF_IMM(tbl=61, idx=0 -> IdvsPosOut) + STORE.i32 -> uses_bda_store MUST be false */
    const uint64_t vs_idvs_pos_prog[] = {
        encode_vh_op(nterp::NTERP_OP_IADD_IMM_i32, 0u, 0xC0u, 0u, 0x3F800000u, 0u),
        encode_lea_buf_imm(4u, 0xC0u, 61u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_STORE_i32, 0u, 4u, 0u, 0u, 8u),
    };
    {
        vulkend_shader_request_t req{};
        req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        req.stage = VULKEND_STAGE_VERTEX;
        req.gpu_arch = 11u;
        req.enable_gpu_desc_walk = true;
        req.code = reinterpret_cast<const uint8_t *>(vs_idvs_pos_prog);
        req.code_bytes = sizeof(vs_idvs_pos_prog);
        vulkend_spirv_output_t out{};
        CHECK(ops.translate_to_spirv(&ctx, &req, &out) == 0);
        CHECK(out.words != nullptr && out.word_count > 0u);
        CHECK(!out.uses_bda_store);
        ops.free_spirv(&ctx, &out);
    }

    /* 3. Vertex shader with real SSBO STORE (tbl=0, idx=0) -> uses_bda_store MUST be true */
    const uint64_t vs_ssbo_store_prog[] = {
        encode_vh_op(nterp::NTERP_OP_IADD_IMM_i32, 0u, 0xC0u, 0u, 0x12345678u, 0u),
        encode_lea_buf_imm(4u, 0xC0u, 0u, 0u, 0u),
        encode_vh_op(nterp::NTERP_OP_STORE_i32, 0u, 4u, 0u, 0u, 8u),
    };
    {
        vulkend_shader_request_t req{};
        req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        req.stage = VULKEND_STAGE_VERTEX;
        req.gpu_arch = 11u;
        req.enable_gpu_desc_walk = true;
        req.code = reinterpret_cast<const uint8_t *>(vs_ssbo_store_prog);
        req.code_bytes = sizeof(vs_ssbo_store_prog);
        vulkend_spirv_output_t out{};
        CHECK(ops.translate_to_spirv(&ctx, &req, &out) == 0);
        CHECK(out.words != nullptr && out.word_count > 0u);
        CHECK(out.uses_bda_store);
        ops.free_spirv(&ctx, &out);
    }

    /* 4. Compute shader with ST_CVT (lower_st_cvt_bda) -> uses_bda_store MUST be true */
    {
        vulkend_shader_request_t req{};
        req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
        req.stage = VULKEND_STAGE_COMPUTE;
        req.gpu_arch = 11u;
        req.workgroup_size[0] = 1u;
        req.workgroup_size[1] = 1u;
        req.workgroup_size[2] = 1u;
        req.enable_gpu_desc_walk = true;
        req.code = reinterpret_cast<const uint8_t *>(vs_st_cvt_prog);
        req.code_bytes = sizeof(vs_st_cvt_prog);
        vulkend_spirv_output_t out{};
        CHECK(ops.translate_to_spirv(&ctx, &req, &out) == 0);
        CHECK(out.words != nullptr && out.word_count > 0u);
        CHECK(out.uses_bda_store);
        ops.free_spirv(&ctx, &out);
    }

    std::printf("[PASS] test_v133_vertex_st_cvt_and_idvs_out_not_bda_store\n");
}

static void test_v210_pure_alu_skips_bda_under_gpu_desc_walk() {
    // Pure-ALU shader (IADD.u32 r9, r60, r60 + END) with enable_gpu_desc_walk=true must NOT
    // force PhysicalStorageBuffer64 / fn_bda_translate when no memory or descriptor ops exist.
    const uint64_t pure_alu_prog[2] = {
        encode_vh_op(nterp::NTERP_OP_IADD_u32, 9, 60, 60, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_IMM_i32, 9, 9, 0, 1u, 15),
    };
    v2s::VhCfgTranslateOptions opts{};
    opts.gpu_arch = 11u;
    opts.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts.workgroup_size[0] = 16u;
    opts.enable_bda_xlate_hook = true;
    opts.enable_gpu_desc_walk = true;
    std::vector<uint32_t> spv;
    v2s::VhCfgTranslateStats stats{};
    v2s::VhCfgDiag diag{};
    auto st = v2s::vh_translate_compute_cfg(pure_alu_prog, 2u, opts, spv, &stats, &diag);
    if (st != v2s::VhCfgStatus::Ok) {
        std::fprintf(stderr, "translate failed st=%d pc=%u op=%u msg=%s\n",
                     (int)st, diag.fault_pc, diag.fault_opcode, diag.message.c_str());
    }
    CHECK(st == v2s::VhCfgStatus::Ok);
    CHECK(!stats.uses_bda);
    CHECK(!spv.empty());
    v2s::SpvValidateReport vr = v2s::validate_spirv_out_of_process(spv.data(), spv.size());
    CHECK(vr.status != v2s::SpvValidateStatus::InvalidSpirv &&
          vr.status != v2s::SpvValidateStatus::SpawnError);
    // Inspect OpMemoryModel (opcode 14): operand 1 must be Logical (0), not PhysicalStorageBuffer64 (5348).
    bool saw_mem_model = false;
    uint32_t addr_model = 0xFFFFFFFFu;
    for (size_t i = 5u; i < spv.size();) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        CHECK(wc > 0u);
        if (op == 14u && wc >= 3u) {
            saw_mem_model = true;
            addr_model = spv[i + 1u];
            break;
        }
        i += wc;
    }
    CHECK(saw_mem_model);
    CHECK(addr_model == 0u); // spv::AddressingModel::Logical
    std::printf("[PASS] test_v210_pure_alu_skips_bda_under_gpu_desc_walk\n");
}

static uint32_t count_spv_opcode(const std::vector<uint32_t> &spv, uint32_t target_op) {
    uint32_t cnt = 0u;
    for (size_t i = 5u; i < spv.size();) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        CHECK(wc > 0u);
        if (op == target_op) ++cnt;
        i += wc;
    }
    return cnt;
}

static void test_v231_relaxed_mmu_lowering_and_cache_isolation() {
    // BDA store shader: ST_CVT.u32 (triggers fn_bda_translate + fault_fb in strict mode).
    const uint64_t bda_prog[2] = {
        encode_vh_op(nterp::NTERP_OP_STORE_i32, 0, 60, 0, 0, 0),
        encode_vh_op(nterp::NTERP_OP_IADD_IMM_i32, 9, 9, 0, 1u, 15),
    };
    v2s::VhCfgTranslateOptions opts_strict{};
    opts_strict.gpu_arch = 11u;
    opts_strict.abi_mode = v2s::VhComputeAbiMode::VulkendReconciled;
    opts_strict.workgroup_size[0] = 16u;
    opts_strict.enable_bda_xlate_hook = true;
    opts_strict.enable_gpu_desc_walk = true;
    opts_strict.enable_bda_tlb = true;
    opts_strict.mmu_mode_relaxed = false;

    v2s::VhCfgTranslateOptions opts_relaxed = opts_strict;
    opts_relaxed.mmu_mode_relaxed = true;

    std::vector<uint32_t> spv_strict, spv_relaxed;
    v2s::VhCfgTranslateStats st_s{}, st_r{};
    v2s::VhCfgDiag diag_s{}, diag_r{};
    CHECK(v2s::vh_translate_compute_cfg(bda_prog, 2u, opts_strict, spv_strict, &st_s, &diag_s) ==
          v2s::VhCfgStatus::Ok);
    CHECK(v2s::vh_translate_compute_cfg(bda_prog, 2u, opts_relaxed, spv_relaxed, &st_r, &diag_r) ==
          v2s::VhCfgStatus::Ok);
    CHECK(st_s.uses_bda && st_r.uses_bda);

    // Both must pass spirv-val.
    auto vr_s = v2s::validate_spirv_out_of_process(spv_strict.data(), spv_strict.size());
    auto vr_r = v2s::validate_spirv_out_of_process(spv_relaxed.data(), spv_relaxed.size());
    CHECK(vr_s.status != v2s::SpvValidateStatus::InvalidSpirv &&
          vr_s.status != v2s::SpvValidateStatus::SpawnError);
    CHECK(vr_r.status != v2s::SpvValidateStatus::InvalidSpirv &&
          vr_r.status != v2s::SpvValidateStatus::SpawnError);

    // Relaxed mode suppresses dead persistent-GPU-PT walk + atomic fault_fb logging.
    const uint32_t atomic_strict = count_spv_opcode(spv_strict, 234u /* OpAtomicIAdd */);
    const uint32_t atomic_relaxed = count_spv_opcode(spv_relaxed, 234u /* OpAtomicIAdd */);
    CHECK(atomic_strict >= 1u);
    CHECK(atomic_relaxed == 0u);
    CHECK(spv_relaxed.size() < spv_strict.size());

    // Verify vulkend shader provider cache key isolates strict vs relaxed modules.
    valhall_to_spirv_vulkend_ctx_t ctx{};
    vulkend_shader_provider_ops_t ops = valhall_to_spirv_make_vulkend_provider_ops();

    vulkend_shader_request_t req{};
    req.abi_version = VULKEND_SHADER_PROVIDER_ABI_VERSION;
    req.stage = VULKEND_STAGE_COMPUTE;
    req.gpu_arch = 11u;
    req.workgroup_size[0] = 16u;
    req.workgroup_size[1] = 1u;
    req.workgroup_size[2] = 1u;
    req.enable_bda_xlate_hook = true;
    req.enable_gpu_desc_walk = true;
    req.enable_bda_tlb = true;
    req.code = reinterpret_cast<const uint8_t *>(bda_prog);
    req.code_bytes = sizeof(bda_prog);

    req.mmu_mode_relaxed = false;
    vulkend_spirv_output_t out_s{};
    CHECK(ops.translate_to_spirv(&ctx, &req, &out_s) == 0);

    req.mmu_mode_relaxed = true;
    vulkend_spirv_output_t out_r{};
    CHECK(ops.translate_to_spirv(&ctx, &req, &out_r) == 0);

    CHECK(out_r.word_count > 0u && out_r.word_count < out_s.word_count);
    ops.free_spirv(&ctx, &out_s);
    ops.free_spirv(&ctx, &out_r);

    std::printf("[PASS] test_v231_relaxed_mmu_lowering_and_cache_isolation (strict=%zu words, relaxed=%zu words, -%.1f%%)\n",
                spv_strict.size(), spv_relaxed.size(),
                100.0 * (1.0 - static_cast<double>(spv_relaxed.size()) / static_cast<double>(spv_strict.size())));
}

int main() {
    test_v128_gpu_desc_walk_ssbo_parity();
    test_v128_gpu_desc_walk_fault_safety_scratch_page();
    test_v131_uses_bda_store_metadata();
    test_v133_vertex_st_cvt_and_idvs_out_not_bda_store();
    test_v210_pure_alu_skips_bda_under_gpu_desc_walk();
    test_v231_relaxed_mmu_lowering_and_cache_isolation();
    std::printf("ALL v128 GPU DESC WALK TESTS PASSED\n");
    return 0;
}

#include "nterp/nterp.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "vulkend/vulkend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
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

    void map(uint64_t va, size_t size, uint32_t perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC) {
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

static uint64_t encode_valhall_op(nterp::NterpOpcode op,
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

static std::vector<uint32_t> assemble_spirv(const std::string &asm_src, const char *tag) {
    std::string spvasm = std::string("/tmp/vulkend_lockstep_") + tag + ".spvasm";
    std::string spv = std::string("/tmp/vulkend_lockstep_") + tag + ".spv";
    {
        std::ofstream out(spvasm);
        CHECK(out.is_open());
        out << asm_src;
    }
    std::string cmd = "spirv-as --target-env vulkan1.2 \"" + spvasm + "\" -o \"" + spv + "\"";
    CHECK(std::system(cmd.c_str()) == 0);

    std::ifstream in(spv, std::ios::binary | std::ios::ate);
    CHECK(in.is_open());
    std::streamsize sz = in.tellg();
    CHECK(sz > 0 && (sz % 4) == 0);
    in.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(sz) / 4u);
    in.read(reinterpret_cast<char *>(words.data()), sz);
    return words;
}

/* SPIR-V compute shader: ssbo0[gid] = ssbo0[gid] + delta */
static std::string make_add_spvasm(uint32_t delta) {
    std::ostringstream ss;
    ss << "OpCapability Shader\n"
       << "OpMemoryModel Logical GLSL450\n"
       << "OpEntryPoint GLCompute %main \"main\" %gid %ssbo0\n"
       << "OpExecutionMode %main LocalSize 1 1 1\n"
       << "OpDecorate %gid BuiltIn GlobalInvocationId\n"
       << "OpDecorate %rtarr ArrayStride 4\n"
       << "OpMemberDecorate %ssbo_t 0 Offset 0\n"
       << "OpDecorate %ssbo_t Block\n"
       << "OpDecorate %ssbo0 DescriptorSet 1\n"
       << "OpDecorate %ssbo0 Binding 0\n"
       << "%void = OpTypeVoid\n"
       << "%fn = OpTypeFunction %void\n"
       << "%u32 = OpTypeInt 32 0\n"
       << "%v3u32 = OpTypeVector %u32 3\n"
       << "%ptr_in_v3 = OpTypePointer Input %v3u32\n"
       << "%ptr_in_u32 = OpTypePointer Input %u32\n"
       << "%rtarr = OpTypeRuntimeArray %u32\n"
       << "%ssbo_t = OpTypeStruct %rtarr\n"
       << "%ptr_ssbo = OpTypePointer StorageBuffer %ssbo_t\n"
       << "%ptr_u32 = OpTypePointer StorageBuffer %u32\n"
       << "%gid = OpVariable %ptr_in_v3 Input\n"
       << "%ssbo0 = OpVariable %ptr_ssbo StorageBuffer\n"
       << "%c0 = OpConstant %u32 0\n"
       << "%cdelta = OpConstant %u32 " << delta << "\n"
       << "%main = OpFunction %void None %fn\n"
       << "%lbl = OpLabel\n"
       << "%gx_ptr = OpAccessChain %ptr_in_u32 %gid %c0\n"
       << "%gx = OpLoad %u32 %gx_ptr\n"
       << "%elem_ptr = OpAccessChain %ptr_u32 %ssbo0 %c0 %gx\n"
       << "%cur = OpLoad %u32 %elem_ptr\n"
       << "%sum = OpIAdd %u32 %cur %cdelta\n"
       << "OpStore %elem_ptr %sum\n"
       << "OpReturn\n"
       << "OpFunctionEnd\n";
    return ss.str();
}

static void write_csf_compute_descriptors(vulkend_mem *mem,
                                          uint64_t spd_va,
                                          uint64_t code_va,
                                          uint64_t srt_va,
                                          uint64_t ssbo_va,
                                          uint32_t ssbo_size,
                                          const uint64_t *prog,
                                          size_t prog_bytes,
                                          uint32_t regs[96]) {
    CHECK(vulkend_mem_write(mem, 0, code_va, prog, prog_bytes).ok);

    /* Minimal v10 Shader Program Descriptor (64B): word 2..3 = binary VA */
    uint32_t spd[16] = {};
    spd[0] = 8u | (1u << 4);
    spd[2] = static_cast<uint32_t>(code_va & 0xFFFFFFFFu);
    spd[3] = static_cast<uint32_t>(code_va >> 32);
    CHECK(vulkend_mem_write(mem, 0, spd_va, spd, sizeof(spd)).ok);

    /* SRDT at srt_va pointing to buffer descriptor table at srt_va + 256 */
    const uint64_t tbl_va = srt_va + 256u;
    uint32_t bufs[8] = {};
    bufs[0] = 9u | (1u << 4); /* Buffer descriptor type */
    bufs[1] = ssbo_size;
    bufs[2] = static_cast<uint32_t>(ssbo_va & 0xFFFFFFFFu);
    bufs[3] = static_cast<uint32_t>(ssbo_va >> 32);
    CHECK(vulkend_mem_write(mem, 0, tbl_va, bufs, sizeof(bufs)).ok);

    uint32_t srdt[4] = {};
    srdt[0] = static_cast<uint32_t>(tbl_va & 0xFFFFFFFFu);
    srdt[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[2] = sizeof(bufs);
    CHECK(vulkend_mem_write(mem, 0, srt_va, srdt, sizeof(srdt)).ok);

    std::memset(regs, 0, 96u * sizeof(uint32_t));
    regs[32] = 16u; /* wg_x */
    regs[33] = 1u;  /* wg_y */
    regs[34] = 1u;  /* wg_z */
    const uint64_t fau_va = srt_va + 512u;
    uint32_t fau[64] = {};
    CHECK(vulkend_mem_write(mem, 0, fau_va, fau, sizeof(fau)).ok);
    regs[40] = static_cast<uint32_t>(spd_va & 0xFFFFFFFFu);
    regs[41] = static_cast<uint32_t>(spd_va >> 32);
    regs[44] = static_cast<uint32_t>(fau_va & 0xFFFFFFFFu);
    regs[45] = static_cast<uint32_t>(fau_va >> 32);
    regs[46] = static_cast<uint32_t>(srt_va & 0xFFFFFFFFu);
    regs[47] = static_cast<uint32_t>(srt_va >> 32);
    regs[48] = 64u; /* fau_word_count */
    regs[49] = 1u;  /* srt_table_count */
}

} // namespace

int main() {
    MockGuestMem gmem;
    const uint64_t code_va = 0x10000ULL;
    const uint64_t spd_va = 0x20000ULL;
    const uint64_t srt_va = 0x30000ULL;
    const uint64_t ssbo_va = 0x40000ULL;
    gmem.map(code_va, 4096u);
    gmem.map(spd_va, 4096u);
    gmem.map(srt_va, 4096u);
    gmem.map(ssbo_va, 4096u);

    /* Real Valhall v10 compute shader: ssbo0[gid] = ssbo0[gid] + 7 */
    uint64_t prog[3] = {
        encode_valhall_op(nterp::NTERP_OP_LOAD_i32, 10, 0, 0, 0, 0),
        encode_valhall_op(nterp::NTERP_OP_IADD_IMM_i32, 10, 10, 0, 7u, 0),
        encode_valhall_op(nterp::NTERP_OP_STORE_i32, 10, 0, 0, 0, 15),
    };
    uint64_t code_hash = vulkend_hash_code(prog, sizeof(prog));

    auto spv_match = assemble_spirv(make_add_spvasm(7u), "match");
    auto spv_mismatch = assemble_spirv(make_add_spvasm(8u), "mismatch");

    vulkend_config_t cfg{};
    cfg.gpu_arch = 10;
    cfg.mode = VULKEND_MODE_LOCKSTEP_DIFF;
    cfg.mem_ops.lookup_page = MockGuestMem::lookup_page;
    cfg.mem_ctx = &gmem;
    cfg.on_fault = [](const vulkend_fault_info_t *f, void *) {
        std::fprintf(stderr, "[fault] kind=%d va=0x%llx\n", (int)f->kind, (unsigned long long)f->fault_va);
    };

    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    nterp::NterpVulkendAdapter adapter{};
    vulkend_shader_provider_ops_t nterp_ops = nterp::nterp_make_vulkend_provider_ops();
    CHECK(vulkend_register_shader_provider(dev, &nterp_ops, &adapter, 50) == 0);
    CHECK(vulkend_register_spirv_override(dev, code_hash, spv_match.data(), spv_match.size()) == 0);

    vulkend_mem *vmem = vulkend_device_mem(dev);
    uint32_t init_vals[16];
    for (uint32_t i = 0; i < 16u; ++i) init_vals[i] = 10u * i;
    CHECK(vulkend_mem_write(vmem, 0, ssbo_va, init_vals, sizeof(init_vals)).ok);

    uint32_t regs[96];
    write_csf_compute_descriptors(vmem, spd_va, code_va, srt_va, ssbo_va,
                                  sizeof(init_vals), prog, sizeof(prog), regs);

    /* Case 1: Matching SPIR-V (+7) vs Valhall nterp (+7) -> 0 lockstep diffs */
    CHECK(vulkend_exec_cs_compute(dev, 0, 0x04 /* RUN_COMPUTE */, regs, 96) == 0);
    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    CHECK(st.lockstep_checks == 1u);
    CHECK(st.lockstep_diffs == 0u);
    CHECK(adapter.dispatches_executed == 1u);

    uint32_t out_vals[16] = {};
    CHECK(vulkend_mem_read(vmem, 0, ssbo_va, out_vals, sizeof(out_vals), VULKEND_ACCESS_READ).ok);
    for (uint32_t i = 0; i < 16u; ++i) {
        CHECK(out_vals[i] == 10u * i + 7u);
    }
    std::printf("[PASS] Case 1: VULKEND_MODE_LOCKSTEP_DIFF matched Lavapipe vs src/nterp (0 diffs).\n");

    /* Case 2: Divergent SPIR-V (+8) vs Valhall nterp (+7) -> caught cleanly (lockstep_diffs == 1)
     * and emits Workstream 4C one-command reproducer bundle under VULKEND_REPRO_DIR. */
    vulkend_device_destroy(dev);

    const std::string repro_root = "vulkend_repro_test_out";
    setenv("VULKEND_REPRO_DIR", repro_root.c_str(), 1);

    dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    CHECK(vulkend_register_shader_provider(dev, &nterp_ops, &adapter, 50) == 0);
    CHECK(vulkend_register_spirv_override(dev, code_hash, spv_mismatch.data(), spv_mismatch.size()) == 0);
    vmem = vulkend_device_mem(dev);
    CHECK(vulkend_mem_write(vmem, 0, ssbo_va, init_vals, sizeof(init_vals)).ok);
    write_csf_compute_descriptors(vmem, spd_va, code_va, srt_va, ssbo_va,
                                  sizeof(init_vals), prog, sizeof(prog), regs);

    CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) != 0);
    vulkend_get_stats(dev, &st);
    CHECK(st.lockstep_checks == 1u);
    CHECK(st.lockstep_diffs == 1u);

    char hash_dir[256];
    std::snprintf(hash_dir, sizeof(hash_dir), "%s/repro_shader_%016llx",
                  repro_root.c_str(), (unsigned long long)code_hash);
    const char *expected_files[6] = {
        "guest_shader.bin", "translated.spv", "initial_state.bin",
        "nterp_final.bin", "vulkend_final.bin", "repro.sh",
    };
    for (const char *fn : expected_files) {
        std::string full = std::string(hash_dir) + "/" + fn;
        FILE *fp = std::fopen(full.c_str(), "rb");
        CHECK(fp != nullptr);
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fclose(fp);
        CHECK(sz > 0);
    }
    std::string run_repro = std::string("env -u BASH_ENV bash ") + hash_dir + "/repro.sh > /dev/null 2>&1";
    CHECK(std::system(run_repro.c_str()) == 0);
    unsetenv("VULKEND_REPRO_DIR");
    std::printf("[PASS] Case 2: VULKEND_MODE_LOCKSTEP_DIFF detected mismatch + emitted reproducer bundle.\n");

    vulkend_device_destroy(dev);

    /* Case 3 (v168 Cluster D + E1): Verify build_dispatch_ctx populates dctx->srt_va & srt_count,
     * AND verify RW BDA lockstep diff catches mismatches even when ssbo_count == 0 (PanVK blit shape). */
    {
        struct SrtCaptureCtx {
            nterp::NterpVulkendAdapter *real_adapter = nullptr;
            vulkend_shader_provider_ops_t real_ops{};
            uint64_t seen_srt_va = 0;
            uint32_t seen_srt_count = 0;
            uint64_t bda_va = 0;
            uint32_t write_val = 0;
            bool override_write = false;
        };
        SrtCaptureCtx cap{};
        cap.real_adapter = &adapter;
        cap.real_ops = nterp_ops;
        cap.bda_va = 0x50000ULL;
        gmem.map(cap.bda_va, 4096u);

        vulkend_shader_provider_ops_t wrap_ops = nterp_ops;
        wrap_ops.execute_direct = [](void *u, const vulkend_dispatch_ctx_t *dctx) -> int {
            auto *c = static_cast<SrtCaptureCtx *>(u);
            c->seen_srt_va = dctx->srt_va;
            c->seen_srt_count = dctx->srt_count;
            if (c->override_write) {
                uint32_t v = c->write_val;
                if (!vulkend_mem_write(dctx->mem, dctx->as_nr, c->bda_va, &v, sizeof(v)).ok) return -1;
                return 0;
            }
            return c->real_ops.execute_direct(c->real_adapter, dctx);
        };

        // 3a: Verify dctx->srt_va == srt_va && dctx->srt_count >= 1 on standard SRDT dispatch.
        dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        CHECK(vulkend_register_shader_provider(dev, &wrap_ops, &cap, 50) == 0);
        CHECK(vulkend_register_spirv_override(dev, code_hash, spv_match.data(), spv_match.size()) == 0);
        vmem = vulkend_device_mem(dev);
        CHECK(vulkend_mem_write(vmem, 0, ssbo_va, init_vals, sizeof(init_vals)).ok);
        write_csf_compute_descriptors(vmem, spd_va, code_va, srt_va, ssbo_va,
                                      sizeof(init_vals), prog, sizeof(prog), regs);
        CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) == 0);
        CHECK(cap.seen_srt_va == srt_va);
        CHECK(cap.seen_srt_count >= 1u);
        vulkend_device_destroy(dev);

        // 3b: BDA-only RW write with ssbo_count == 0 (PanVK vkCmdCopyImageToBuffer shape):
        // Put bda_va in FAU[0..1] so stage_indirect_bda_ptrs stages it RW into batch_.ssbos,
        // while SRDT table has 0 SSBOs. Vulkan leaves bda_va=0x11223344 (from initial), while
        // nterp writes 0x00000000 -> lockstep MUST detect the BDA diff instead of silently passing!
        const uint64_t empty_srt_va = 0x34000ULL;
        const uint64_t bda_fau_va = 0x35000ULL;
        gmem.map(empty_srt_va, 4096u);
        gmem.map(bda_fau_va, 4096u);
        // Trivial SPIR-V compute shader that touches nothing (leaves bda_va at initial 0x11223344)
        const std::string noop_spvasm = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%main = OpFunction %void None %fn
%entry = OpLabel
OpReturn
OpFunctionEnd
)";
        auto spv_noop = assemble_spirv(noop_spvasm, "noop_bda");
        uint64_t noop_prog[1] = { encode_valhall_op(nterp::NTERP_OP_NOP, 0, 0, 0, 0, 15) };
        uint64_t noop_hash = vulkend_hash_code(noop_prog, sizeof(noop_prog));

        dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        cap.override_write = true;
        cap.write_val = 0x00000000u; // simulates broken nterp overwriting BDA buffer with zeros
        cap.seen_srt_va = 0;
        CHECK(vulkend_register_shader_provider(dev, &wrap_ops, &cap, 50) == 0);
        CHECK(vulkend_register_spirv_override(dev, noop_hash, spv_noop.data(), spv_noop.size()) == 0);
        vmem = vulkend_device_mem(dev);

        uint32_t init_bda = 0x11223344u;
        CHECK(vulkend_mem_write(vmem, 0, cap.bda_va, &init_bda, sizeof(init_bda)).ok);
        uint32_t bda_fau[16] = {};
        bda_fau[0] = static_cast<uint32_t>(cap.bda_va & 0xFFFFFFFFu);
        bda_fau[1] = static_cast<uint32_t>(cap.bda_va >> 32);
        CHECK(vulkend_mem_write(vmem, 0, bda_fau_va, bda_fau, sizeof(bda_fau)).ok);

        write_csf_compute_descriptors(vmem, spd_va, code_va, empty_srt_va, 0ULL,
                                      0u, noop_prog, sizeof(noop_prog), regs);
        // Zero out SRDT table so ssbo_count == 0, point FAU to bda_fau_va, keep srt_va non-zero.
        uint64_t zero_rtd[2] = {0ULL, 0ULL};
        CHECK(vulkend_mem_write(vmem, 0, empty_srt_va, zero_rtd, sizeof(zero_rtd)).ok);
        regs[44] = static_cast<uint32_t>(bda_fau_va & 0xFFFFFFFFu);
        regs[45] = static_cast<uint32_t>(bda_fau_va >> 32);
        regs[46] = static_cast<uint32_t>(empty_srt_va & 0xFFFFFFFFu);
        regs[47] = static_cast<uint32_t>(empty_srt_va >> 32);
        regs[48] = 16u;
        regs[49] = 1u;

        // Must fail lockstep and report lockstep_diffs == 1 despite ssbo_count == 0!
        CHECK(vulkend_exec_cs_compute(dev, 0, 0x04, regs, 96) != 0);
        CHECK(cap.seen_srt_va == empty_srt_va);
        vulkend_get_stats(dev, &st);
        CHECK(st.lockstep_checks == 1u);
        CHECK(st.lockstep_diffs == 1u);
        vulkend_device_destroy(dev);

        std::printf("[PASS] Case 3 (v168 Cluster D+E1): srt_va=0x%llx propagated + RW BDA lockstep diff caught ssbo_count==0 mismatch.\n",
                    (unsigned long long)srt_va);
    }

    // Case 4 (v169 Cluster E2): 16B-aligned (non-64B) SRDT + 8-bit LEA_BUF_IMM index=17
    // + desc_type 8/9 + 56-bit Resource.address preservation.
    {
        MockGuestMem mem_e2;
        const uint64_t srt_va = 0x30010ULL;        // 16B-aligned, intentionally not 64B-aligned
        const uint64_t res_tbl_va = 0x32000ULL;
        const uint64_t buf17_va = 0x0001000000040000ULL; // >48-bit (56-bit) VA
        const uint64_t buf18_va = 0x0002000000080000ULL;
        mem_e2.map(srt_va & ~0xFFFULL, 4096u);
        mem_e2.map(res_tbl_va, 4096u);

        vulkend_mem_ops_t mops{};
        mops.lookup_page = MockGuestMem::lookup_page;
        vulkend_mem *vmem = vulkend_mem_create(&mops, &mem_e2);
        CHECK(vmem != nullptr);

        // Valhall CSF RTD[1] at srt_va + 16: word0 = table_va (56-bit), word1 = size/flags
        const uint64_t rtd1[2] = {res_tbl_va, 32ULL};
        CHECK(vulkend_mem_write(vmem, 0, srt_va + 16u, rtd1, sizeof(rtd1)).ok);

        // 32-byte Buffer descriptor[17] (desc_type=8, buf_type=3 structured, stride=16) at res_tbl_va + 17*32
        const uint32_t res17[8] = {
            (3u << 4) | 8u,
            4096u,
            static_cast<uint32_t>(buf17_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((buf17_va >> 32) & 0x00FFFFFFu),
            16u, 0u, 0u, 0u
        };
        CHECK(vulkend_mem_write(vmem, 0, res_tbl_va + 17u * 32u, res17, sizeof(res17)).ok);

        // 32-byte Buffer descriptor[18] (desc_type=9, buf_type=3 structured, stride=32) at res_tbl_va + 18*32
        const uint32_t res18[8] = {
            (3u << 4) | 9u,
            4096u,
            static_cast<uint32_t>(buf18_va & 0xFFFFFFFFu),
            static_cast<uint32_t>((buf18_va >> 32) & 0x00FFFFFFu),
            32u, 0u, 0u, 0u
        };
        CHECK(vulkend_mem_write(vmem, 0, res_tbl_va + 18u * 32u, res18, sizeof(res18)).ok);

        // LEA_BUF_IMM r4, r60, table=1 (1<<8), index=17 (0x11<<12) + NOP.end
        const uint64_t prog17[2] = {0x005e84040001113cULL, 0x7800c00000000000ULL};
        // LEA_BUF_IMM r4, r60, table=1 (1<<8), index=18 (0x12<<12) + NOP.end
        const uint64_t prog18[2] = {0x005e84040001213cULL, 0x7800c00000000000ULL};

        nterp::NterpVulkendAdapter adapter{};
        auto run_lea = [&](const uint64_t (&prog)[2], uint32_t off) -> uint64_t {
            nterp::NterpDecodedShader sh{};
            CHECK(adapter.decode_shader(reinterpret_cast<const uint8_t *>(prog), sizeof(prog), 11u, &sh) == 0);
            vulkend_dispatch_ctx_t dctx{};
            dctx.as_nr = 0u;
            dctx.gpu_arch = 11u;
            dctx.mem = vmem;
            dctx.srt_va = srt_va;
            dctx.code = reinterpret_cast<const uint8_t *>(prog);
            dctx.code_bytes = sizeof(prog);
            nterp::NterpWarpState warp{};
            warp.gpu_arch = 11u;
            warp.num_lanes = 1u;
            warp.active_mask = 1u;
            warp.gpr[0][60] = off;
            CHECK(adapter.execute_graphics_warp(&dctx, sh, warp, nullptr) == 0);
            return (static_cast<uint64_t>(warp.gpr[0][5]) << 32) | warp.gpr[0][4];
        };

        CHECK(run_lea(prog17, 2u) == buf17_va + 2u * 16u);
        CHECK(run_lea(prog18, 3u) == buf18_va + 3u * 32u);
        vulkend_mem_destroy(vmem);
        std::printf("[PASS] Case 4 (v169 Cluster E2): 16B-aligned SRDT + 8-bit LEA_BUF_IMM idx=17/18 + desc_type 8/9 + 56-bit VA.\n");
    }

    /* Case 5 (v171): Aliasing SRT buffer descriptors (two SSBO views of the same guest VA,
     * mirroring DDK r54p3 vkCmdCopyBuffer's vec4 + u8 destination views) must read all Vulkan
     * outputs BEFORE restoring any initial guest memory in VULKEND_MODE_LOCKSTEP_DIFF. */
    {
        vulkend_device *dev5 = vulkend_device_create(&cfg);
        CHECK(dev5 != nullptr);
        CHECK(vulkend_register_shader_provider(dev5, &nterp_ops, &adapter, 50) == 0);
        CHECK(vulkend_register_spirv_override(dev5, code_hash, spv_match.data(), spv_match.size()) == 0);
        vulkend_mem *vmem5 = vulkend_device_mem(dev5);
        CHECK(vulkend_mem_write(vmem5, 0, ssbo_va, init_vals, sizeof(init_vals)).ok);
        write_csf_compute_descriptors(vmem5, spd_va, code_va, srt_va, ssbo_va,
                                      sizeof(init_vals), prog, sizeof(prog), regs);
        /* Overwrite SRT buffer table with 2 descriptors aliasing the exact same ssbo_va. */
        const uint64_t tbl_va = srt_va + 256u;
        uint32_t bufs2[16] = {};
        for (int b = 0; b < 2; ++b) {
            bufs2[b * 8 + 0] = 9u | (1u << 4);
            bufs2[b * 8 + 1] = sizeof(init_vals);
            bufs2[b * 8 + 2] = static_cast<uint32_t>(ssbo_va & 0xFFFFFFFFu);
            bufs2[b * 8 + 3] = static_cast<uint32_t>(ssbo_va >> 32);
        }
        CHECK(vulkend_mem_write(vmem5, 0, tbl_va, bufs2, sizeof(bufs2)).ok);
        uint32_t srdt2[4] = {};
        srdt2[0] = static_cast<uint32_t>(tbl_va & 0xFFFFFFFFu);
        srdt2[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (2u << 24);
        srdt2[2] = sizeof(bufs2);
        CHECK(vulkend_mem_write(vmem5, 0, srt_va, srdt2, sizeof(srdt2)).ok);

        CHECK(vulkend_exec_cs_compute(dev5, 0, 0x04 /* RUN_COMPUTE */, regs, 96) == 0);
        vulkend_stats_t st5{};
        vulkend_get_stats(dev5, &st5);
        CHECK(st5.lockstep_checks == 1u);
        CHECK(st5.lockstep_diffs == 0u);
        uint32_t out5[16] = {};
        CHECK(vulkend_mem_read(vmem5, 0, ssbo_va, out5, sizeof(out5), VULKEND_ACCESS_READ).ok);
        for (uint32_t i = 0; i < 16u; ++i) {
            CHECK(out5[i] == 10u * i + 7u);
        }
        vulkend_device_destroy(dev5);
        std::printf("[PASS] Case 5 (v171): Aliasing SRT SSBOs pass VULKEND_MODE_LOCKSTEP_DIFF (0 diffs).\n");
    }

    // Case 6 (v187 G4b): build_dispatch_ctx must propagate dctx->shader_va = job.spd.binary_va
    // into NterpVulkendAdapter (warp.specials.shader_base_va) so PC-relative FAU 0xFE/0xFF
    // rodata loads resolve cleanly in VULKEND_MODE_LOCKSTEP_DIFF.
    {
        constexpr uint32_t kRodataMagic = 0xDEADBEEFu;
        constexpr uint32_t kRodataOffset = 64u;
        // Valhall v10 compute shader:
        //   r2 = FAU 0xFE (shader_base_va lo, fau_page=3)
        //   r3 = FAU 0xFF (shader_base_va hi, fau_page=3)
        //   r10 = LOAD.i32 [r2:r3 + 64]
        //   STORE.i32 r10, [r0:r1] (ssbo0[gid])
        const uint64_t pcrel_prog[4] = {
            encode_valhall_op(nterp::NTERP_OP_MOV_i32, 2, 0xFEu, 0, 0, 0) | (3ULL << 57),
            encode_valhall_op(nterp::NTERP_OP_MOV_i32, 3, 0xFFu, 0, 0, 0) | (3ULL << 57),
            encode_valhall_op(nterp::NTERP_OP_LOAD_i32, 10, 2, 0, kRodataOffset, 0),
            encode_valhall_op(nterp::NTERP_OP_STORE_i32, 10, 0, 0, 0, 15),
        };
        const uint64_t pcrel_hash = vulkend_hash_code(pcrel_prog, sizeof(pcrel_prog));
        // SPIR-V override that writes kRodataMagic to ssbo0[gid]
        const std::string magic_spvasm = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %ssbo0
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %rtarr ArrayStride 4
OpMemberDecorate %ssbo_t 0 Offset 0
OpDecorate %ssbo_t Block
OpDecorate %ssbo0 DescriptorSet 1
OpDecorate %ssbo0 Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%u32 = OpTypeInt 32 0
%v3u32 = OpTypeVector %u32 3
%ptr_in_v3 = OpTypePointer Input %v3u32
%ptr_in_u32 = OpTypePointer Input %u32
%rtarr = OpTypeRuntimeArray %u32
%ssbo_t = OpTypeStruct %rtarr
%ptr_ssbo = OpTypePointer StorageBuffer %ssbo_t
%ptr_u32 = OpTypePointer StorageBuffer %u32
%gid = OpVariable %ptr_in_v3 Input
%ssbo0 = OpVariable %ptr_ssbo StorageBuffer
%c0 = OpConstant %u32 0
%cmagic = OpConstant %u32 3735928559
%main = OpFunction %void None %fn
%lbl = OpLabel
%gx_ptr = OpAccessChain %ptr_in_u32 %gid %c0
%gx = OpLoad %u32 %gx_ptr
%elem_ptr = OpAccessChain %ptr_u32 %ssbo0 %c0 %gx
OpStore %elem_ptr %cmagic
OpReturn
OpFunctionEnd
)";
        auto spv_magic = assemble_spirv(magic_spvasm, "pcrel_magic");

        struct ShaderVaCapture {
            nterp::NterpVulkendAdapter *real_adapter = nullptr;
            vulkend_shader_provider_ops_t real_ops{};
            uint64_t seen_shader_va = 0;
        } cap6{&adapter, nterp_ops, 0};

        vulkend_shader_provider_ops_t wrap6 = nterp_ops;
        wrap6.execute_direct = [](void *u, const vulkend_dispatch_ctx_t *dctx) -> int {
            auto *c = static_cast<ShaderVaCapture *>(u);
            c->seen_shader_va = dctx->shader_va;
            return c->real_ops.execute_direct(c->real_adapter, dctx);
        };

        vulkend_device *dev6 = vulkend_device_create(&cfg);
        CHECK(dev6 != nullptr);
        CHECK(vulkend_register_shader_provider(dev6, &wrap6, &cap6, 50) == 0);
        CHECK(vulkend_register_spirv_override(dev6, pcrel_hash, spv_magic.data(), spv_magic.size()) == 0);
        vulkend_mem *vmem6 = vulkend_device_mem(dev6);
        CHECK(vulkend_mem_write(vmem6, 0, ssbo_va, init_vals, sizeof(init_vals)).ok);
        write_csf_compute_descriptors(vmem6, spd_va, code_va, srt_va, ssbo_va,
                                      sizeof(init_vals), pcrel_prog, sizeof(pcrel_prog), regs);
        regs[32] = 1u; // single workgroup (gid=0)
        // PC-relative FAU 0xFE at PC=0 returns shader_base_va + pc + 8 = code_va + 8;
        // LOAD.i32 adds kRodataOffset -> effective address code_va + 8 + kRodataOffset.
        CHECK(vulkend_mem_write(vmem6, 0, code_va + 8u + kRodataOffset, &kRodataMagic, sizeof(kRodataMagic)).ok);

        CHECK(vulkend_exec_cs_compute(dev6, 0, 0x04 /* RUN_COMPUTE */, regs, 96) == 0);
        CHECK(cap6.seen_shader_va == code_va);
        vulkend_stats_t st6{};
        vulkend_get_stats(dev6, &st6);
        CHECK(st6.lockstep_checks == 1u);
        CHECK(st6.lockstep_diffs == 0u);
        uint32_t out6[16] = {};
        CHECK(vulkend_mem_read(vmem6, 0, ssbo_va, out6, sizeof(out6), VULKEND_ACCESS_READ).ok);
        CHECK(out6[0] == kRodataMagic);
        vulkend_device_destroy(dev6);
        std::printf("[PASS] Case 6 (v187 G4b): shader_va=0x%llx propagated to nterp for PC-relative FAU 0xFE/0xFF (0 diffs).\n",
                    (unsigned long long)cap6.seen_shader_va);
    }

    // Case 7 (v190 Gap 4): build_dispatch_ctx must propagate dctx->tls_base_va and
    // dctx->wls_base_va from job.tsd so NterpVulkendAdapter resolves TLS/WLS pointers
    // in VULKEND_MODE_LOCKSTEP_DIFF without hitting lockstep_nterp_fault.
    {
        const uint64_t tsd_va = 0x60000ULL;
        const uint64_t tls_va = 0x61000ULL;
        const uint64_t wls_va = 0x62000ULL;
        gmem.map(tsd_va, 4096u); gmem.map(tls_va, 4096u); gmem.map(wls_va, 4096u);
        const uint32_t kTlsMagic = 0xCAFEBABEu;
        // Valhall v10 compute shader:
        //   r2 = FAU 0xF8 (tls_ptr lo, fau_page=3)
        //   r3 = FAU 0xF9 (tls_ptr hi, fau_page=3)
        //   r10 = LOAD.i32 [r2:r3 + 0]
        //   STORE.i32 r10, [r0:r1] (ssbo0[gid])
        const uint64_t tls_prog[4] = {
            encode_valhall_op(nterp::NTERP_OP_MOV_i32, 2, 0xE2u, 0, 0, 0) | (1ULL << 57),
            encode_valhall_op(nterp::NTERP_OP_MOV_i32, 3, 0xE3u, 0, 0, 0) | (1ULL << 57),
            encode_valhall_op(nterp::NTERP_OP_LOAD_i32, 10, 2, 0, 0, 0),
            encode_valhall_op(nterp::NTERP_OP_STORE_i32, 10, 0, 0, 0, 15),
        };
        const uint64_t tls_hash = vulkend_hash_code(tls_prog, sizeof(tls_prog));
        const std::string tls_spvasm = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %ssbo0
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %rtarr ArrayStride 4
OpMemberDecorate %ssbo_t 0 Offset 0
OpDecorate %ssbo_t Block
OpDecorate %ssbo0 DescriptorSet 1
OpDecorate %ssbo0 Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%u32 = OpTypeInt 32 0
%v3u32 = OpTypeVector %u32 3
%ptr_in_v3 = OpTypePointer Input %v3u32
%ptr_in_u32 = OpTypePointer Input %u32
%rtarr = OpTypeRuntimeArray %u32
%ssbo_t = OpTypeStruct %rtarr
%ptr_ssbo = OpTypePointer StorageBuffer %ssbo_t
%ptr_u32 = OpTypePointer StorageBuffer %u32
%gid = OpVariable %ptr_in_v3 Input
%ssbo0 = OpVariable %ptr_ssbo StorageBuffer
%c0 = OpConstant %u32 0
%cmagic = OpConstant %u32 3405691582
%main = OpFunction %void None %fn
%lbl = OpLabel
%gx_ptr = OpAccessChain %ptr_in_u32 %gid %c0
%gx = OpLoad %u32 %gx_ptr
%elem_ptr = OpAccessChain %ptr_u32 %ssbo0 %c0 %gx
OpStore %elem_ptr %cmagic
OpReturn
OpFunctionEnd
)";
        auto spv_tls = assemble_spirv(tls_spvasm, "tls_magic");

        struct TsdCapture {
            nterp::NterpVulkendAdapter *real_adapter = nullptr;
            vulkend_shader_provider_ops_t real_ops{};
            uint64_t seen_tls_va = 0;
            uint64_t seen_wls_va = 0;
            uint32_t seen_tls_size = 0;
            uint32_t seen_wls_size = 0;
        } cap7{&adapter, nterp_ops, 0, 0, 0, 0};

        vulkend_shader_provider_ops_t wrap7 = nterp_ops;
        wrap7.execute_direct = [](void *u, const vulkend_dispatch_ctx_t *dctx) -> int {
            auto *c = static_cast<TsdCapture *>(u);
            c->seen_tls_va = dctx->tls_base_va;
            c->seen_wls_va = dctx->wls_base_va;
            c->seen_tls_size = dctx->tls_size_bytes;
            c->seen_wls_size = dctx->wls_size_bytes;
            return c->real_ops.execute_direct(c->real_adapter, dctx);
        };

        vulkend_device *dev7 = vulkend_device_create(&cfg);
        CHECK(dev7 != nullptr);
        CHECK(vulkend_register_shader_provider(dev7, &wrap7, &cap7, 50) == 0);
        CHECK(vulkend_register_spirv_override(dev7, tls_hash, spv_tls.data(), spv_tls.size()) == 0);
        vulkend_mem *vmem7 = vulkend_device_mem(dev7);
        CHECK(vulkend_mem_write(vmem7, 0, ssbo_va, init_vals, sizeof(init_vals)).ok);
        CHECK(vulkend_mem_write(vmem7, 0, tls_va, &kTlsMagic, sizeof(kTlsMagic)).ok);
        uint32_t wls_zero[16] = {};
        CHECK(vulkend_mem_write(vmem7, 0, wls_va, wls_zero, sizeof(wls_zero)).ok);
        write_csf_compute_descriptors(vmem7, spd_va, code_va, srt_va, ssbo_va,
                                      sizeof(init_vals), tls_prog, sizeof(tls_prog), regs);
        // Populate Mali CSF Thread Storage Descriptor (32B):
        //   w0[4:0]   = log2(tls_size) = 6 (64B)
        //   w1[4:0]   = log2(wls_size) = 6 (64B), w1[12:8] = log2(wls_instances) = 0 (1)
        //   w2..w3    = tls_alloc_va
        //   w4..w5    = wls_alloc_va
        uint32_t tsd[8] = {};
        tsd[0] = 2u;                  // tls_size = 16 << 2 = 64B
        tsd[1] = (1u << 5) | (6u << 8);      // wls_size_base=1, wls_size_scale=6 -> 64B
        tsd[2] = static_cast<uint32_t>(tls_va & 0xFFFFFFFFu);
        tsd[3] = static_cast<uint32_t>(tls_va >> 32);
        tsd[4] = static_cast<uint32_t>(wls_va & 0xFFFFFFFFu);
        tsd[5] = static_cast<uint32_t>(wls_va >> 32);
        CHECK(vulkend_mem_write(vmem7, 0, tsd_va, tsd, sizeof(tsd)).ok);
        regs[42] = static_cast<uint32_t>(tsd_va & 0xFFFFFFFFu);
        regs[43] = static_cast<uint32_t>(tsd_va >> 32);
        regs[32] = 1u;

        CHECK(vulkend_exec_cs_compute(dev7, 0, 0x04 /* RUN_COMPUTE */, regs, 96) == 0);
        CHECK(cap7.seen_tls_va == tls_va);
        CHECK(cap7.seen_wls_va == wls_va);
        CHECK(cap7.seen_tls_size == 64u);
        CHECK(cap7.seen_wls_size == 64u);
        vulkend_stats_t st7{};
        vulkend_get_stats(dev7, &st7);
        CHECK(st7.lockstep_checks == 1u);
        CHECK(st7.lockstep_diffs == 0u);
        uint32_t out7[16] = {};
        CHECK(vulkend_mem_read(vmem7, 0, ssbo_va, out7, sizeof(out7), VULKEND_ACCESS_READ).ok);
        CHECK(out7[0] == kTlsMagic);
        vulkend_device_destroy(dev7);
        std::printf("[PASS] Case 7 (v190 Gap 4): tls_base_va=0x%llx wls_base_va=0x%llx propagated to nterp (0 diffs).\n",
                    (unsigned long long)cap7.seen_tls_va, (unsigned long long)cap7.seen_wls_va);
    }

    std::printf("ALL test_vulkend_lockstep_diff PASSED\n");
    return 0;
}

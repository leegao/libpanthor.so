#include "nterp/nterp.h"
#include "nterp/nterp_alu.h"
#include "nterp/nterp_control_flow.h"
#include "nterp/nterp_gfx.h"
#include "nterp/nterp_mem.h"
#include "nterp/nterp_softfloat.h"
#include "nterp/nterp_vulkend_adapter.h"
#include "nterp/nterp_warp.h"
#include "vulkend/vulkend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

using namespace nterp;

namespace {

struct Page {
    std::vector<uint8_t> bytes;
    uint32_t perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
};

struct GuestMemory {
    std::map<uint64_t, Page> pages;

    void map(uint64_t va, size_t size, uint32_t perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE) {
        uint64_t start = va >> 12;
        uint64_t end = (va + size + 4095u) >> 12;
        for (uint64_t vpn = start; vpn < end; ++vpn) {
            auto &p = pages[vpn];
            if (p.bytes.size() != 4096u) p.bytes.assign(4096u, 0u);
            p.perm = perm;
        }
    }

    static bool lookup_page(void *ctx, uint32_t /*as_nr*/, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<GuestMemory *>(ctx);
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->valid = true;
        out->host_ptr = it->second.bytes.data();
        out->phys_addr = vpn << 12;
        out->perm_flags = it->second.perm;
        out->fault_level = 0;
        return true;
    }
};

/* Helper: encode a valid Valhall instruction directly from kNterpOpMeta. */
static uint64_t encode_op(NterpOpcode op,
                          uint8_t dst,
                          uint8_t src0,
                          uint8_t src1,
                          uint32_t imm32,
                          uint8_t flow) {
    const NterpOpMeta &m = kNterpOpMeta[op];
    uint64_t raw = m.value | m.reserved_one;
    raw &= ~m.reserved_zero;
    for (uint8_t r = 0; r < m.restrict_count; ++r) {
        const auto &rr = nterp::kNterpRestrictRules[m.restrict_start + r];
        uint32_t legal = static_cast<uint32_t>(__builtin_ctzll(rr.allowed_mask));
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

/* Tier 1: Full 639-spec metadata & core unit sanity matrix */
static void test_tier1_639_spec_matrix() {
    uint32_t gen_counts[15] = {};
    for (uint32_t id = 0; id < kNterpTotalSpecs; ++id) {
        const NterpOpMeta &m = kNterpOpMeta[id];
        CHECK(m.id == id);
        CHECK(m.name != nullptr && m.name[0] != '\0');
        CHECK(m.since >= 9u && m.since <= m.until && m.until <= 14u);
        for (uint8_t g = m.since; g <= m.until; ++g) {
            gen_counts[g]++;
        }
    }
    for (uint8_t g = 9u; g <= 14u; ++g) {
        CHECK(gen_counts[g] > 200u);
    }

    /* Representative Stage A/B/C + Softfloat + SWAR sanity across all categories */
    CHECK(alu_iadd_v2i16(0x0000FFFFu, 0x00000001u) == 0x00000000u);
    CHECK(sf32_min(0x80000000u, 0x00000000u) == 0x80000000u); /* -0.0 < +0.0 */
    CHECK(alu_mux_i32(0x11111111u, 0x22222222u, 0u, NTERP_MUX_INT_ZERO) == 0x11111111u);
    std::printf("[PASS] Tier 1: 639-spec Valhall v9-v14 matrix verified.\n");
}

/* Tier 2: Real-shader corpus decode (68,229 instructions across v10-v12) */
static void test_tier2_real_shader_corpus() {
    const char *corpus_path = VALHALL_CORPUS_PATH;
    std::ifstream f(corpus_path, std::ios::binary);
    CHECK(f.is_open());

    char magic[4] = {};
    uint32_t version = 0, count = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char *>(&version), 4);
    f.read(reinterpret_cast<char *>(&count), 4);
    CHECK(std::memcmp(magic, "NVHC", 4) == 0);
    CHECK(version == 1u);
    CHECK(count == 57u);

    uint64_t total_insns = 0;
    for (uint32_t s = 0; s < count; ++s) {
        uint8_t arch = 0, name_len = 0;
        uint16_t reserved = 0;
        uint32_t num_insns = 0;
        f.read(reinterpret_cast<char *>(&arch), 1);
        f.read(reinterpret_cast<char *>(&name_len), 1);
        f.read(reinterpret_cast<char *>(&reserved), 2);
        f.read(reinterpret_cast<char *>(&num_insns), 4);
        CHECK(arch >= 10u && arch <= 12u);
        CHECK(num_insns > 0);
        std::vector<char> name_buf(name_len);
        if (name_len > 0) f.read(name_buf.data(), name_len);
        std::vector<uint64_t> insns(num_insns);
        f.read(reinterpret_cast<char *>(insns.data()), static_cast<std::streamsize>(num_insns * 8u));
        for (uint32_t i = 0; i < num_insns; ++i) {
            NterpInsn insn{};
            NterpFault flt = nterp_decode(insns[i], arch, &insn);
            CHECK(flt == NTERP_FAULT_NONE);
            total_insns++;
        }
    }
    CHECK(total_insns == 68229u);
    std::printf("[PASS] Tier 2: decoded %llu real Valhall instructions across %u shaders (0 errors).\n",
                static_cast<unsigned long long>(total_insns), count);
}

/* Tier 3: End-to-end direct Valhall compute dispatch via NterpVulkendAdapter + LPAE memory */
static void test_tier3_direct_dispatch_and_faults() {
    GuestMemory gmem;
    const uint64_t ssbo_va = 0x100000ULL;
    const uint64_t ro_va = 0x200000ULL;
    gmem.map(ssbo_va, 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    gmem.map(ro_va, 4096u, VULKEND_ACCESS_READ);

    vulkend_mem_ops_t mops{};
    mops.lookup_page = GuestMemory::lookup_page;
    vulkend_mem *vmem = vulkend_mem_create(&mops, &gmem);
    CHECK(vmem != nullptr);

    /* Initialize 16 uint32_t elements in SSBO 0 */
    uint32_t init_data[16];
    for (uint32_t i = 0; i < 16u; ++i) init_data[i] = 100u + i;
    CHECK(vulkend_mem_write(vmem, 0, ssbo_va, init_data, sizeof(init_data)).ok);

    /*
     * Build a 3-instruction Valhall v10 compute shader:
     *   0: LOAD.i32     r10, [r0:r1]          (loads ssbo[gid])
     *   1: IADD_IMM.i32 r10, r10, 42          (adds 42)
     *   2: STORE.i32.end [r0:r1], r10         (stores ssbo[gid] and terminates)
     */
    uint64_t prog[3] = {
        encode_op(NTERP_OP_LOAD_i32, 10, 0, 0, 0, 0),
        encode_op(NTERP_OP_IADD_IMM_i32, 10, 10, 0, 42u, 0),
        encode_op(NTERP_OP_STORE_i32, 10, 0, 0, 0, 8), /* flow=8 (END) */
    };

    /* Verify each instruction decodes cleanly */
    for (int i = 0; i < 3; ++i) {
        NterpInsn insn{};
        CHECK(nterp_decode(prog[i], 10u, &insn) == NTERP_FAULT_NONE);
    }

    NterpVulkendAdapter adapter{};
    vulkend_shader_provider_ops_t prov = nterp_make_vulkend_provider_ops();

    vulkend_dispatch_ctx_t dctx{};
    dctx.as_nr = 0;
    dctx.gpu_arch = 10;
    dctx.wg_count[0] = 1; dctx.wg_count[1] = 1; dctx.wg_count[2] = 1;
    dctx.wg_size[0] = 16; dctx.wg_size[1] = 1; dctx.wg_size[2] = 1;
    dctx.code = reinterpret_cast<const uint8_t *>(prog);
    dctx.code_bytes = sizeof(prog);
    dctx.code_hash = vulkend_hash_code(prog, sizeof(prog));
    dctx.ssbo_count = 1;
    dctx.ssbo_vas[0] = ssbo_va;
    dctx.ssbo_sizes[0] = sizeof(init_data);
    dctx.mem = vmem;

    CHECK(prov.execute_direct(&adapter, &dctx) == 0);
    CHECK(adapter.dispatches_executed == 1u);
    CHECK(adapter.warps_executed == 1u);
    CHECK(adapter.instructions_executed == 3u);

    uint32_t out_data[16] = {};
    CHECK(vulkend_mem_read(vmem, 0, ssbo_va, out_data, sizeof(out_data), VULKEND_ACCESS_READ).ok);
    for (uint32_t i = 0; i < 16u; ++i) {
        CHECK(out_data[i] == 142u + i);
    }

    /* Negative 1: writing to read-only page traps NTERP_FAULT_MMU_PERMISSION */
    dctx.ssbo_vas[0] = ro_va;
    CHECK(prov.execute_direct(&adapter, &dctx) != 0);
    CHECK(adapter.last_fault == NTERP_FAULT_MMU_PERMISSION);

    /* Negative 2: illegal Valhall encoding traps NTERP_FAULT_INSTR_INVALID_ENC */
    uint64_t bad_prog[1] = {0xFFFFFFFFFFFFFFFFULL};
    dctx.ssbo_vas[0] = ssbo_va;
    dctx.code = reinterpret_cast<const uint8_t *>(bad_prog);
    dctx.code_bytes = sizeof(bad_prog);
    CHECK(prov.execute_direct(&adapter, &dctx) != 0);
    CHECK(adapter.last_fault == NTERP_FAULT_INSTR_INVALID_ENC);

    vulkend_mem_destroy(vmem);
    std::printf("[PASS] Tier 3: NterpVulkendAdapter direct compute + MMU/encoding fault traps verified.\n");
}

} // namespace

int main() {
    test_tier1_639_spec_matrix();
    test_tier2_real_shader_corpus();
    test_tier3_direct_dispatch_and_faults();
    std::printf("ALL test_valhall_isa_cts PASSED\n");
    return 0;
}

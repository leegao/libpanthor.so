#include "vulkend_csf_internal.h"
#include "vulkend_csf_v10_v14_gen.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

struct MockMmu {
    std::unordered_map<uint64_t, std::vector<uint8_t>> pages;

    void map_rw(uint64_t va, const void *src, size_t len) {
        const auto *p = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < len;) {
            uint64_t cur = va + i;
            uint64_t vpn = cur >> 12;
            size_t off = static_cast<size_t>(cur & 4095ULL);
            size_t chunk = std::min(len - i, 4096u - off);
            auto &pg = pages[vpn];
            if (pg.empty()) pg.resize(4096u, 0);
            std::memcpy(pg.data() + off, p + i, chunk);
            i += chunk;
        }
    }

    static bool lookup(void *ctx, uint32_t, uint64_t vpn, vulkend_page_info_t *out) {
        auto *self = static_cast<MockMmu *>(ctx);
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->valid = true;
        out->host_ptr = it->second.data();
        out->phys_addr = vpn << 12;
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        return true;
    }
};

struct FaultLog {
    int count = 0;
    vulkend_fault_info_t last{};
};

void on_fault(const vulkend_fault_info_t *f, void *u) {
    auto *fl = static_cast<FaultLog *>(u);
    fl->count++;
    fl->last = *f;
}

} // namespace

int main() {
    /* 1. Verify v10..v14 generated structs cover RUN_IDVS2 (v12+) and RUN_FRAGMENT2 (v14) */
    uint32_t idvs2_words[2] = {0x12345678u, (0x2Au << 24) | (7u << 8) | 0x7u};
    auto idvs2 = vulkend::csf::v12::CsRunIdvs2::unpack(idvs2_words);
    assert(idvs2.flags_override == 0x12345678u);
    assert(idvs2.draw_id == 7u);
    assert(idvs2.opcode == 0x2Au);

    uint32_t frag2_words[2] = {(3u << 24) | (5u << 16) | (2u << 4) | 1u, (0x3Bu << 24) | (16u << 16)};
    auto frag2 = vulkend::csf::v14::CsRunFragment2::unpack(frag2_words);
    assert(frag2.enable_tem == true);
    assert(frag2.tile_order == 2u);
    assert(frag2.ep_offset == 5u);
    assert(frag2.staging_count == 3u);
    assert(frag2.base_register == 16u);

    /* 2. Build non-SAME_VA compute job with 80-insn (>512B) shader, 256-word FAU, 2D SRT */
    MockMmu mmu;
    vulkend_mem_ops_t ops{MockMmu::lookup, nullptr};
    struct vulkend_mem *mem = vulkend_mem_create(&ops, &mmu);

    /* 80 instructions (640 bytes): insn 0 branches forward +70 to insn 70; insn 20 has early END; insn 79 has final END */
    std::vector<uint64_t> insns(80, 0x0000000000000000ULL);
    insns[0] = (0x001fc00000000000ULL | ((static_cast<uint64_t>(70ULL) & 0x07FFFFFFULL) << 8)); /* Forward BRANCH +70 */
    insns[20] = (0xFULL << 59);           /* Non-dominant END */
    insns[79] = (0xFULL << 59);           /* Final terminal END */
    const uint64_t kBinVa = 0x5000010F80ULL; /* Crosses 4 KiB page boundary! */
    mmu.map_rw(kBinVa, insns.data(), insns.size() * sizeof(uint64_t));

    /* ShaderProgram descriptor (64B aligned) */
    uint32_t spd[8] = {};
    spd[0] = 8u | (1u << 4); /* type=8 (Shader), stage=1 (Compute) */
    spd[1] = 0x000Fu;        /* preload */
    spd[2] = static_cast<uint32_t>(kBinVa & 0xFFFFFFFFu);
    spd[3] = static_cast<uint32_t>(kBinVa >> 32);
    const uint64_t kSpdVa = 0x5000020000ULL;
    mmu.map_rw(kSpdVa, spd, sizeof(spd));

    /* FAU 256 words (Pages 0..3) */
    uint32_t fau[256] = {};
    fau[70] = 0xCAFEBABEu;
    fau[250] = 0x12345678u;
    const uint64_t kFauVa = 0x5000030000ULL;
    mmu.map_rw(kFauVa, fau, sizeof(fau));

    /* 2 SRT tables: table 0 -> buf0 at entry 1, table 1 -> buf1 at entry 0 */
    uint32_t buf0[8] = {};
    buf0[0] = 9u | (1u << 4);
    buf0[1] = 4096u;
    buf0[2] = 0x10000u;
    uint32_t buf1[8] = {};
    buf1[0] = 9u | (1u << 4);
    buf1[1] = 8192u;
    buf1[2] = 0x20000u;

    uint32_t tbl0_descs[16] = {};
    std::memcpy(tbl0_descs + 8, buf0, 32); /* entry_idx = 1 */
    const uint64_t kTbl0Va = 0x5000040000ULL;
    mmu.map_rw(kTbl0Va, tbl0_descs, sizeof(tbl0_descs));

    const uint64_t kTbl1Va = 0x5000041000ULL;
    mmu.map_rw(kTbl1Va, buf1, sizeof(buf1)); /* entry_idx = 0 */

    uint32_t srdt[8] = {};
    srdt[0] = static_cast<uint32_t>(kTbl0Va);
    srdt[1] = (static_cast<uint32_t>(kTbl0Va >> 32) & 0xFFFFFFu) | (1u << 24); /* contains_descriptors=1 */
    srdt[2] = 64u;
    srdt[4] = static_cast<uint32_t>(kTbl1Va);
    srdt[5] = (static_cast<uint32_t>(kTbl1Va >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[6] = 32u;
    const uint64_t kSrdtVa = 0x5000050000ULL;
    mmu.map_rw(kSrdtVa, srdt, sizeof(srdt));

    uint32_t regs[96] = {};
    regs[32] = 4; regs[33] = 2; regs[34] = 1;
    regs[40] = static_cast<uint32_t>(kSpdVa);
    regs[41] = static_cast<uint32_t>(kSpdVa >> 32);
    regs[44] = static_cast<uint32_t>(kFauVa);
    regs[45] = static_cast<uint32_t>(kFauVa >> 32);
    regs[46] = static_cast<uint32_t>(kSrdtVa);
    regs[47] = static_cast<uint32_t>(kSrdtVa >> 32);
    regs[48] = 256u; /* FAU words */
    regs[49] = 2u;   /* SRT table count */

    FaultLog fl{};
    vulkend::gpu::DecodedComputeJob job{};
    assert(vulkend::gpu::decode_compute_job(mem, 11, 0, 0x04, regs, 96, &job, on_fault, &fl));
    assert(fl.count == 0);
    assert(job.spd.code.size() == 640u && "Must scan full 80 insns past 512B and early END");
    assert(job.fau.word_count == 256u);
    assert(job.fau.words[70] == 0xCAFEBABEu);
    assert(job.fau.words[250] == 0x12345678u);
    assert(job.srt_tables.size() == 2u);
    assert(job.srt_tables[0].buffers.size() == 1u);
    assert(job.srt_tables[0].buffers[0].table_idx == 0u);
    assert(job.srt_tables[0].buffers[0].entry_idx == 1u);
    assert(job.srt_tables[1].buffers[0].table_idx == 1u);
    assert(job.srt_tables[1].buffers[0].entry_idx == 0u);

    /* 2b. 32B-aligned SPD (specs/csf/v11.xml align="32") -> valid */
    const uint64_t spd32_va = kSpdVa + 32ULL;
    mmu.map_rw(spd32_va, spd, sizeof(spd));
    regs[40] = static_cast<uint32_t>(spd32_va & 0xFFFFFFFFu);
    regs[41] = static_cast<uint32_t>(spd32_va >> 32);
    assert(vulkend::gpu::decode_compute_job(mem, 11, 0, 0x04, regs, 96, &job, on_fault, &fl));
    assert(fl.count == 0);

    /* 3. Misaligned SPD (not 32B aligned) -> DATA_INVALID_FAULT (0x58) */
    regs[40] += 4u;
    assert(!vulkend::gpu::decode_compute_job(mem, 11, 0, 0x04, regs, 96, &job, on_fault, &fl));
    assert(fl.count == 1);
    assert(fl.last.kind == VULKEND_FAULT_DATA_INVALID);

    /* 4. DDK Attribute descriptor (desc_type=5) with contains_descriptors=0 SRDT */
    uint32_t ddk_buf[8] = {};
    ddk_buf[0] = 9u | (1u << 4);
    ddk_buf[1] = 256u;
    ddk_buf[2] = 0x00008000u;
    ddk_buf[3] = 0x00000050u;
    const uint64_t kDdkTbl0 = 0x5000060000ULL;
    mmu.map_rw(kDdkTbl0, ddk_buf, sizeof(ddk_buf));

    uint32_t ddk_attr[8] = {};
    ddk_attr[0] = 5u | (0x00002000u << 10); /* Attribute (5) */
    ddk_attr[1] = 0u; /* buf_table = 0 */
    ddk_attr[2] = 64u; /* offset = 64 */
    ddk_attr[3] = 0u; /* buf_index = 0 */
    ddk_attr[4] = 16u; /* stride = 16 */
    const uint64_t kDdkTbl1 = 0x5000061000ULL;
    mmu.map_rw(kDdkTbl1, ddk_attr, sizeof(ddk_attr));

    uint32_t ddk_srdt[8] = {};
    ddk_srdt[0] = static_cast<uint32_t>(kDdkTbl0);
    ddk_srdt[1] = static_cast<uint32_t>(kDdkTbl0 >> 32) & 0xFFFFFFu; /* contains_descriptors=0 */
    ddk_srdt[2] = 32u;
    ddk_srdt[4] = static_cast<uint32_t>(kDdkTbl1);
    ddk_srdt[5] = static_cast<uint32_t>(kDdkTbl1 >> 32) & 0xFFFFFFu; /* contains_descriptors=0 */
    ddk_srdt[6] = 32u;
    const uint64_t kDdkSrdt = 0x5000062000ULL;
    mmu.map_rw(kDdkSrdt, ddk_srdt, sizeof(ddk_srdt));
    std::vector<vulkend::gpu::SrtTable> ddk_tables;
    assert(vulkend::gpu::decode_srt_tables(mem, 11, 0, kDdkSrdt, 2u, &ddk_tables, on_fault, &fl));
    assert(ddk_tables.size() == 2u);
    assert(ddk_tables[0].buffers.size() == 1u);
    assert(ddk_tables[1].textures.size() == 1u);
    assert(ddk_tables[1].textures[0].is_attr);
    assert(ddk_tables[1].textures[0].plane_va == 0x5000008000ULL + 64ULL);
    assert(ddk_tables[1].textures[0].row_stride == 16u);

    vulkend_mem_destroy(mem);
    std::printf("PASS: test_vulkend_csf_decode (v10..v14, >64-insn scan, 256-word FAU, 2D SRT, DDK Attr)\n");
    return 0;
}

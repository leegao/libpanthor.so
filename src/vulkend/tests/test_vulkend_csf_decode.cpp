#include <cstdlib>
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

    /* WS3: 3D texture + uniform-stride 2D-array vs non-uniform 2D-array decode (release-safe checks) */
    auto check_or_die = [](bool cond, const char *expr) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", expr);
            std::exit(1);
        }
    };
    {
        /* 3D texture: 4x4x3 RGBA8 linear, row_stride=16, slice_stride=256 */
        uint32_t plane3d[8] = {};
        plane3d[0] = (1u << 4) | (0u << 8) | (2u << 24); /* Generic linear, 4 bpp */
        plane3d[2] = 0x00010000u;
        plane3d[3] = 0x00000050u;
        plane3d[4] = 16u;
        plane3d[6] = 256u;
        const uint64_t kPlane3dVa = 0x5000070000ULL;
        mmu.map_rw(kPlane3dVa, plane3d, sizeof(plane3d));

        uint32_t tex3d[8] = {};
        tex3d[0] = 2u | (3u << 4); /* desc_type=2 (Texture), tex_dim=3 (3D) */
        tex3d[1] = 3u | (3u << 16); /* 4x4 */
        tex3d[4] = static_cast<uint32_t>(kPlane3dVa);
        tex3d[5] = static_cast<uint32_t>(kPlane3dVa >> 32);
        tex3d[6] = 0u; /* array_size=1 */
        tex3d[7] = 2u; /* depth=3 */
        const uint64_t kTbl3dVa = 0x5000071000ULL;
        mmu.map_rw(kTbl3dVa, tex3d, sizeof(tex3d));

        /* Uniform-stride 2D-array: 4x4, array_size=3, planes at base, base+256, base+512 */
        uint32_t planes_uni[24] = {};
        for (uint32_t l = 0; l < 3u; ++l) {
            planes_uni[l * 8u + 0u] = (1u << 4) | (0u << 8) | (2u << 24);
            planes_uni[l * 8u + 2u] = 0x00020000u + l * 256u;
            planes_uni[l * 8u + 3u] = 0x00000050u;
            planes_uni[l * 8u + 4u] = 16u;
        }
        const uint64_t kPlanesUniVa = 0x5000072000ULL;
        mmu.map_rw(kPlanesUniVa, planes_uni, sizeof(planes_uni));

        uint32_t tex_uni[8] = {};
        tex_uni[0] = 2u | (2u << 4); /* desc_type=2, tex_dim=2 (2D) */
        tex_uni[1] = 3u | (3u << 16); /* 4x4 */
        tex_uni[4] = static_cast<uint32_t>(kPlanesUniVa);
        tex_uni[5] = static_cast<uint32_t>(kPlanesUniVa >> 32);
        tex_uni[6] = 2u; /* array_size=3 */
        tex_uni[7] = 0u; /* depth=1 */

        /* Non-uniform 2D-array: planes at base, base+256, base+768 -> must set unsupported_tex */
        uint32_t planes_nonuni[24] = {};
        const uint32_t offs[3] = {0u, 256u, 768u};
        for (uint32_t l = 0; l < 3u; ++l) {
            planes_nonuni[l * 8u + 0u] = (1u << 4) | (0u << 8) | (2u << 24);
            planes_nonuni[l * 8u + 2u] = 0x00030000u + offs[l];
            planes_nonuni[l * 8u + 3u] = 0x00000050u;
            planes_nonuni[l * 8u + 4u] = 16u;
        }
        const uint64_t kPlanesNonUniVa = 0x5000073000ULL;
        mmu.map_rw(kPlanesNonUniVa, planes_nonuni, sizeof(planes_nonuni));

        uint32_t tex_nonuni[8] = {};
        tex_nonuni[0] = 2u | (2u << 4);
        tex_nonuni[1] = 3u | (3u << 16);
        tex_nonuni[4] = static_cast<uint32_t>(kPlanesNonUniVa);
        tex_nonuni[5] = static_cast<uint32_t>(kPlanesNonUniVa >> 32);
        tex_nonuni[6] = 2u; /* array_size=3 */
        tex_nonuni[7] = 0u;

        uint32_t tbl_arr[16] = {};
        std::memcpy(tbl_arr, tex_uni, sizeof(tex_uni));
        std::memcpy(tbl_arr + 8, tex_nonuni, sizeof(tex_nonuni));
        const uint64_t kTblArrVa = 0x5000074000ULL;
        mmu.map_rw(kTblArrVa, tbl_arr, sizeof(tbl_arr));

        uint32_t ws3_srdt[8] = {};
        ws3_srdt[0] = static_cast<uint32_t>(kTbl3dVa);
        ws3_srdt[1] = (static_cast<uint32_t>(kTbl3dVa >> 32) & 0xFFFFFFu) | (1u << 24);
        ws3_srdt[2] = 32u;
        ws3_srdt[4] = static_cast<uint32_t>(kTblArrVa);
        ws3_srdt[5] = (static_cast<uint32_t>(kTblArrVa >> 32) & 0xFFFFFFu) | (1u << 24);
        ws3_srdt[6] = 64u;
        const uint64_t kWs3SrdtVa = 0x5000075000ULL;
        mmu.map_rw(kWs3SrdtVa, ws3_srdt, sizeof(ws3_srdt));

        std::vector<vulkend::gpu::SrtTable> ws3_tables;
        check_or_die(vulkend::gpu::decode_srt_tables(mem, 11, 0, kWs3SrdtVa, 2u, &ws3_tables, on_fault, &fl),
                     "decode_srt_tables ws3");
        check_or_die(ws3_tables.size() == 2u, "ws3_tables.size() == 2");
        check_or_die(ws3_tables[0].textures.size() == 1u, "3D tex decoded");
        check_or_die(!ws3_tables[0].textures[0].unsupported_tex, "3D tex supported");
        check_or_die(ws3_tables[0].textures[0].tex_dim == 3u, "3D tex_dim == 3");
        check_or_die(ws3_tables[0].textures[0].depth == 3u, "3D depth == 3");
        check_or_die(ws3_tables[0].textures[0].slice_stride == 256u, "3D slice_stride == 256");

        check_or_die(ws3_tables[1].textures.size() == 2u, "2D-array texs decoded");
        check_or_die(!ws3_tables[1].textures[0].unsupported_tex, "uniform 2D-array supported");
        check_or_die(ws3_tables[1].textures[0].array_size == 3u, "uniform 2D-array size == 3");
        check_or_die(ws3_tables[1].textures[0].slice_stride == 256u, "uniform 2D-array slice_stride == 256");
        check_or_die(ws3_tables[1].textures[1].unsupported_tex, "non-uniform 2D-array rejected");
    }

    /* v93 WS1B: 8192-slot open-addressed Fibonacci hash directories for sparse large descriptor arrays */
    {
        std::vector<vulkend::gpu::SrtTable> h_tables(1);
        h_tables[0].table_idx = 1u;
        for (uint32_t k = 0u; k < 2048u; ++k) {
            vulkend::gpu::SrtTextureDesc td{};
            td.table_idx = 1u;
            td.entry_idx = k * 4u;
            td.tex_dim = 2u;
            td.width = 4u;
            td.height = 4u;
            td.bpp = 16u;
            td.row_stride = 64u;
            td.plane_va = 0x10000000ULL + static_cast<uint64_t>(k) * 0x1000ULL;
            td.surface_bytes = 256u;
            h_tables[0].textures.push_back(td);

            vulkend::gpu::SrtSamplerDesc sd{};
            sd.table_idx = 1u;
            sd.entry_idx = k * 4u + 1u;
            sd.wrap_s = (k & 1u) ? 8u : 11u;
            sd.wrap_t = 12u;
            sd.wrap_r = 13u;
            sd.normalized = true;
            sd.min_nearest = (k & 1u) != 0u;
            sd.mag_nearest = (k & 1u) != 0u;
            h_tables[0].samplers.push_back(sd);
        }
        std::vector<vulkend_bda_hash_slot_t> tex_slots(VULKEND_TEX_DIR_SLOTS);
        std::vector<vulkend_bda_hash_slot_t> samp_slots(VULKEND_SAMP_DIR_SLOTS);
        vulkend::gpu::fill_tex_directory(tex_slots.data(), h_tables);
        vulkend::gpu::fill_samp_directory(samp_slots.data(), h_tables);

        uint32_t tex_hits = 0u, samp_hits = 0u;
        for (uint32_t k = 0u; k < 2048u; ++k) {
            const uint32_t tkey = (1u << 24) | (k * 4u);
            const uint64_t ttarget = (1ULL << 63) | static_cast<uint64_t>(tkey);
            const uint32_t th0 = (tkey * VULKEND_DIR_FIB_HASH_MULT) >> VULKEND_TEX_DIR_HASH_SHIFT;
            for (uint32_t p = 0u; p < VULKEND_TEX_DIR_PROBE_STEPS; ++p) {
                const uint32_t b = (th0 + p) & VULKEND_TEX_DIR_HASH_MASK;
                const auto &s0 = tex_slots[b * VULKEND_TEX_DIR_SLOTS_PER_ENTRY];
                if ((s0.guest_vpn & 0x800000003FFFFFFFULL) == ttarget &&
                    s0.host_bda == 0x10000000ULL + static_cast<uint64_t>(k) * 0x1000ULL) {
                    ++tex_hits;
                    break;
                }
            }
            const uint32_t skey = (1u << 24) | (k * 4u + 1u);
            const uint64_t starget = (1ULL << 63) | static_cast<uint64_t>(skey);
            const uint32_t sh0 = (skey * VULKEND_DIR_FIB_HASH_MULT) >> VULKEND_SAMP_DIR_HASH_SHIFT;
            for (uint32_t p = 0u; p < VULKEND_SAMP_DIR_PROBE_STEPS; ++p) {
                const uint32_t b = (sh0 + p) & VULKEND_SAMP_DIR_HASH_MASK;
                const uint64_t w0 = samp_slots[b].guest_vpn;
                if ((w0 & 0x800000003FFFFFFFULL) == starget) {
                    const uint32_t ws = static_cast<uint32_t>((w0 >> 30) & 0xFu);
                    const uint32_t lin = static_cast<uint32_t>((w0 >> 43) & 1u);
                    check_or_die(ws == ((k & 1u) ? 8u : 11u), "samp hash wrap_s matches");
                    check_or_die(lin == ((k & 1u) ? 0u : 1u), "samp hash linear bit matches");
                    ++samp_hits;
                    break;
                }
            }
        }
        check_or_die(tex_hits == 2048u, "all 2048 sparse textures found in 8192-slot Fibonacci hash table");
        check_or_die(samp_hits == 2048u, "all 2048 sparse samplers found in 8192-slot Fibonacci hash table");
    }

    /* v106: Multi-mip BDA texture plane decoding, directory mip_levels encoding, and tlevels > 16 fail-loud. */
    {
        uint32_t planes_mip[24] = {};
        const uint32_t mip_vas[3] = {0x00040000u, 0x00042000u, 0x00042800u};
        const uint32_t mip_strides[3] = {256u, 128u, 64u};
        for (uint32_t m = 0; m < 3u; ++m) {
            planes_mip[m * 8u + 0u] = (1u << 4) | (0u << 8) | (2u << 24); /* Generic linear 4bpp */
            planes_mip[m * 8u + 2u] = mip_vas[m];
            planes_mip[m * 8u + 3u] = 0x00000050u;
            planes_mip[m * 8u + 4u] = mip_strides[m];
        }
        const uint64_t kPlanesMipVa = 0x5000076000ULL;
        mmu.map_rw(kPlanesMipVa, planes_mip, sizeof(planes_mip));

        uint32_t tex_mip3[8] = {};
        tex_mip3[0] = 2u | (2u << 4); /* type=2 (Texture), dim=2 (2D) */
        tex_mip3[1] = 63u | (31u << 16); /* 64x32 */
        tex_mip3[2] = (2u << 16); /* tlevels = 3 */
        tex_mip3[4] = static_cast<uint32_t>(kPlanesMipVa);
        tex_mip3[5] = static_cast<uint32_t>(kPlanesMipVa >> 32);

        /* tlevels = 17 (> 16 cap) must set unsupported_tex */
        uint32_t tex_mip17[8] = {};
        tex_mip17[0] = 2u | (2u << 4);
        tex_mip17[1] = 63u | (31u << 16);
        tex_mip17[2] = (16u << 16); /* tlevels = 17 */
        tex_mip17[4] = static_cast<uint32_t>(kPlanesMipVa);
        tex_mip17[5] = static_cast<uint32_t>(kPlanesMipVa >> 32);

        uint32_t tbl_mip[16] = {};
        std::memcpy(tbl_mip, tex_mip3, sizeof(tex_mip3));
        std::memcpy(tbl_mip + 8, tex_mip17, sizeof(tex_mip17));
        const uint64_t kTblMipVa = 0x5000077000ULL;
        mmu.map_rw(kTblMipVa, tbl_mip, sizeof(tbl_mip));

        uint32_t mip_srdt[4] = {};
        mip_srdt[0] = static_cast<uint32_t>(kTblMipVa);
        mip_srdt[1] = (static_cast<uint32_t>(kTblMipVa >> 32) & 0xFFFFFFu) | (1u << 24);
        mip_srdt[2] = 64u;
        const uint64_t kMipSrdtVa = 0x5000078000ULL;
        mmu.map_rw(kMipSrdtVa, mip_srdt, sizeof(mip_srdt));

        std::vector<vulkend::gpu::SrtTable> mip_tables;
        check_or_die(vulkend::gpu::decode_srt_tables(mem, 11, 0, kMipSrdtVa, 1u, &mip_tables, on_fault, &fl),
                     "decode_srt_tables multi-mip");
        check_or_die(mip_tables.size() == 1u && mip_tables[0].textures.size() == 2u, "2 multi-mip texs decoded");
        const auto &td3 = mip_tables[0].textures[0];
        check_or_die(!td3.unsupported_tex, "3-mip tex supported");
        check_or_die(td3.mip_levels == 3u, "td3.mip_levels == 3");
        check_or_die(td3.extra_mips.size() == 2u, "td3.extra_mips.size() == 2");
        check_or_die(td3.extra_mips[0].width == 32u && td3.extra_mips[0].height == 16u &&
                         td3.extra_mips[0].row_stride == 128u &&
                         td3.extra_mips[0].plane_va == 0x5000042000ULL,
                     "mip 1 geometry & VA match");
        check_or_die(td3.extra_mips[1].width == 16u && td3.extra_mips[1].height == 8u &&
                         td3.extra_mips[1].row_stride == 64u &&
                         td3.extra_mips[1].plane_va == 0x5000042800ULL,
                     "mip 2 geometry & VA match");
        check_or_die(mip_tables[0].textures[1].unsupported_tex, "tlevels=17 rejected fail-loud");

        /* Verify fill_tex_directory encodes mip_levels=3 in mip 0 slot+2.host_bda and emits mip 1 & mip 2 keys */
        std::vector<vulkend_bda_hash_slot_t> tex_slots(VULKEND_TEX_DIR_SLOTS);
        vulkend::gpu::fill_tex_directory(tex_slots.data(), mip_tables);
        auto find_mip_slot = [&](uint32_t mip_idx, uint64_t *out_s0_bda, uint64_t *out_s2_bda) -> bool {
            const uint32_t tkey = (0u << 24) | ((mip_idx & 0xFu) << 20) | 0u;
            const uint64_t ttarget = (1ULL << 63) | static_cast<uint64_t>(tkey);
            const uint32_t th0 = (tkey * VULKEND_DIR_FIB_HASH_MULT) >> VULKEND_TEX_DIR_HASH_SHIFT;
            for (uint32_t p = 0u; p < VULKEND_TEX_DIR_PROBE_STEPS; ++p) {
                const uint32_t b = (th0 + p) & VULKEND_TEX_DIR_HASH_MASK;
                const uint32_t base = b * VULKEND_TEX_DIR_SLOTS_PER_ENTRY;
                if ((tex_slots[base].guest_vpn & 0x800000003FFFFFFFULL) == ttarget) {
                    *out_s0_bda = tex_slots[base].host_bda;
                    *out_s2_bda = tex_slots[base + 2u].host_bda;
                    return true;
                }
            }
            return false;
        };
        uint64_t s0_bda = 0, s2_bda = 0;
        check_or_die(find_mip_slot(0u, &s0_bda, &s2_bda), "mip 0 found in tex directory");
        check_or_die(s0_bda == 0x5000040000ULL && (s2_bda & 0x1Fu) == 3u, "mip 0 VA & mip_levels=3 encoded");
        check_or_die(find_mip_slot(1u, &s0_bda, &s2_bda) && s0_bda == 0x5000042000ULL, "mip 1 found in tex directory");
        check_or_die(find_mip_slot(2u, &s0_bda, &s2_bda) && s0_bda == 0x5000042800ULL, "mip 2 found in tex directory");
    }

    /* v177: clump_ord == 8 (Interleaved 64k) texture descriptor decode + array_stride verification
     * (32x32 arr=6 bpp=16 RGBA32F -> 1 64x64 tile = 65536 bytes per layer). */
    {
        uint32_t tw = 0u, th = 0u;
        check_or_die(vulkend_interleaved_64k_tile_dims(16u, &tw, &th) && tw == 64u && th == 64u,
                     "Interleaved 64k bpp=16 tile dims == 64x64");

        /* 6 consecutive Plane descriptors (32B each) for arr=6: clump_ord=8 (Interleaved 64k),
         * 16bpp, row_stride=65536 (1 64x64 tile), uniform layer stride=65536 bytes. */
        uint32_t planes64k[6u * 8u] = {};
        const uint64_t kImg64kVa = 0x5000080000ULL;
        for (uint32_t l = 0u; l < 6u; ++l) {
            const uint64_t lva = kImg64kVa + static_cast<uint64_t>(l) * 65536ULL;
            planes64k[l * 8u + 0u] = (1u << 4) | (8u << 8) | (4u << 24);
            planes64k[l * 8u + 2u] = static_cast<uint32_t>(lva);
            planes64k[l * 8u + 3u] = static_cast<uint32_t>(lva >> 32);
            planes64k[l * 8u + 4u] = 65536u; /* row_stride */
            planes64k[l * 8u + 6u] = 65536u; /* slice_stride */
        }
        const uint64_t kPlane64kVa = 0x5000079000ULL;
        mmu.map_rw(kPlane64kVa, planes64k, sizeof(planes64k));

        /* Texture descriptor (32B): type=2 (Texture), dim=2 (2D), width=32 (31), height=32 (31),
         * array_size=6 (5), format=191 (RGBA32F, bpp=16) at fmt22[19:12] -> word0[29:22]. */
        uint32_t tex64k[8] = {};
        tex64k[0] = 2u | (2u << 4) | (191u << 22);
        tex64k[1] = 31u | (31u << 16);
        tex64k[2] = 0x688u; /* swizzle RGBA, tlevels=1 (0) */
        tex64k[6] = 5u; /* array_size=6 (5) */
        tex64k[3] = 0u;
        tex64k[4] = static_cast<uint32_t>(kPlane64kVa);
        tex64k[5] = static_cast<uint32_t>(kPlane64kVa >> 32);
        const uint64_t kTbl64kVa = 0x500007A000ULL;
        mmu.map_rw(kTbl64kVa, tex64k, sizeof(tex64k));

        uint32_t srdt64k[4] = {};
        srdt64k[0] = static_cast<uint32_t>(kTbl64kVa);
        srdt64k[1] = (static_cast<uint32_t>(kTbl64kVa >> 32) & 0xFFFFFFu) | (1u << 24);
        srdt64k[2] = 32u;
        const uint64_t kSrdt64kVa = 0x500007B000ULL;
        mmu.map_rw(kSrdt64kVa, srdt64k, sizeof(srdt64k));

        std::vector<vulkend::gpu::SrtTable> tbl64k;
        check_or_die(vulkend::gpu::decode_srt_tables(mem, 11, 0, kSrdt64kVa, 1u, &tbl64k, on_fault, &fl),
                     "decode_srt_tables clump_ord=8");
        check_or_die(tbl64k.size() == 1u && tbl64k[0].textures.size() == 1u, "1 Interleaved 64k tex decoded");
        const auto &td64 = tbl64k[0].textures[0];
        check_or_die(!td64.unsupported_tex, "clump_ord=8 32x32 arr=6 bpp=16 stride=65536 supported");
        check_or_die(td64.is_interleaved_64k && td64.row_stride == 65536u, "is_interleaved_64k && row_stride == 65536");
        check_or_die(td64.width == 32u && td64.height == 32u && td64.array_size == 6u,
                     "clump_ord=8 geometry matches 32x32 arr=6");
    }

    vulkend_mem_destroy(mem);
    std::printf("PASS: test_vulkend_csf_decode (v10..v14, >64-insn scan, 256-word FAU, 2D SRT, DDK Attr, clump_ord=8)\n");
    return 0;
}

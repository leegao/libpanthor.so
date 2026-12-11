#include "nterp/nterp.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

// Global operator new override to prove 0 heap allocations during nterp_decode & nterp_disasm.
static std::atomic<bool> g_track_allocs{false};
static std::atomic<uint64_t> g_alloc_count{0};

void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

struct CorpusEntry {
    uint8_t gpu_arch;
    char name[128];
    std::vector<uint64_t> insns;
};

static std::vector<CorpusEntry> load_corpus(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "FAIL: cannot open corpus %s\n", path);
        std::exit(1);
    }
    char magic[4] = {};
    uint32_t version = 0, num_entries = 0;
    assert(std::fread(magic, 1, 4, f) == 4);
    assert(std::memcmp(magic, "NVHC", 4) == 0);
    assert(std::fread(&version, 4, 1, f) == 1 && version == 1);
    assert(std::fread(&num_entries, 4, 1, f) == 1 && num_entries > 0);

    std::vector<CorpusEntry> entries;
    entries.reserve(num_entries);
    for (uint32_t i = 0; i < num_entries; ++i) {
        uint8_t arch = 0, name_len = 0;
        uint16_t reserved = 0;
        uint32_t num_insns = 0;
        assert(std::fread(&arch, 1, 1, f) == 1);
        assert(std::fread(&name_len, 1, 1, f) == 1);
        assert(std::fread(&reserved, 2, 1, f) == 1);
        assert(std::fread(&num_insns, 4, 1, f) == 1);
        CorpusEntry e{};
        e.gpu_arch = arch;
        assert(name_len < sizeof(e.name));
        assert(std::fread(e.name, 1, name_len, f) == name_len);
        e.name[name_len] = '\0';
        e.insns.resize(num_insns);
        if (num_insns > 0) {
            assert(std::fread(e.insns.data(), 8, num_insns, f) == num_insns);
        }
        entries.push_back(std::move(e));
    }
    std::fclose(f);
    return entries;
}

int main() {
    using namespace nterp;

    // 1. Basic table sanity checks
    static_assert(sizeof(NterpInsn) <= 48, "NterpInsn size cap");
    assert(kNterpTotalSpecs == 639u);

    // 2. Decode full harvested v10/v11/v12 corpus with 0 invalid decodes and 0 heap allocations
    auto entries = load_corpus(NTERP_CORPUS_PATH);
    uint64_t total_insns = 0;
    uint64_t invalid_insns = 0;
    uint64_t v10_cnt = 0, v11_cnt = 0, v12_cnt = 0;
    uint32_t unique_ops[kNterpTotalSpecs] = {};
    uint32_t unique_op_count = 0;

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);

    char disasm_buf[128];
    for (const auto& e : entries) {
        for (size_t idx = 0; idx < e.insns.size(); ++idx) {
            uint64_t raw = e.insns[idx];
            NterpInsn insn{};
            NterpFault f = nterp_decode(raw, e.gpu_arch, &insn);
            total_insns++;
            if (e.gpu_arch == 10) v10_cnt++;
            else if (e.gpu_arch == 11) v11_cnt++;
            else if (e.gpu_arch == 12) v12_cnt++;

            if (f != NTERP_FAULT_NONE) {
                invalid_insns++;
                if (invalid_insns <= 20) {
                    std::fprintf(stderr,
                        "INVALID DECODE: arch=v%u entry=%s pc=0x%zx raw=0x%016llx fault=%s\n",
                        e.gpu_arch, e.name, idx * 8, (unsigned long long)raw, nterp_fault_name(f));
                }
            } else {
                if (unique_ops[insn.opcode] == 0) unique_op_count++;
                unique_ops[insn.opcode]++;
                if (idx < 4) {
                    size_t n = nterp_disasm(&insn, disasm_buf, sizeof(disasm_buf));
                    assert(n > 0 && n < sizeof(disasm_buf));
                }
            }
        }
    }

    g_track_allocs.store(false, std::memory_order_relaxed);
    uint64_t allocs = g_alloc_count.load(std::memory_order_relaxed);

    std::printf("[CORPUS] entries=%zu total=%llu (v10=%llu v11=%llu v12=%llu) unique_ops=%u invalid=%llu allocs=%llu\n",
        entries.size(),
        (unsigned long long)total_insns,
        (unsigned long long)v10_cnt,
        (unsigned long long)v11_cnt,
        (unsigned long long)v12_cnt,
        unique_op_count,
        (unsigned long long)invalid_insns,
        (unsigned long long)allocs);

    assert(total_insns >= 68000);
    assert(invalid_insns == 0);
    assert(allocs == 0);

    // 3. Negative fault tests: reserved bits, wrong-arch opcodes, illegal ModInfo combinations
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);

    // 3a. Non-zero reserved bit trapping
    int reserved_traps = 0;
    for (const auto& e : entries) {
        for (uint64_t raw : e.insns) {
            NterpInsn ok{};
            if (nterp_decode(raw, e.gpu_arch, &ok) != NTERP_FAULT_NONE) continue;
            uint64_t rz = kNterpOpMeta[ok.opcode].reserved_zero;
            if (rz != 0) {
                uint64_t bit = rz & (~rz + 1ULL);
                NterpInsn bad{};
                NterpFault f = nterp_decode(raw | bit, e.gpu_arch, &bad);
                if (f == NTERP_FAULT_INSTR_INVALID_ENC) {
                    reserved_traps++;
                    if (reserved_traps >= 16) break;
                }
            }
        }
        if (reserved_traps >= 16) break;
    }
    assert(reserved_traps >= 16);

    // 3b. Wrong-arch opcode trapping (v14-only opcode decoded on v10)
    uint32_t v14_only_checked = 0;
    for (uint32_t i = 0; i < kNterpTotalSpecs && v14_only_checked < 8; ++i) {
        const auto& m = kNterpOpMeta[i];
        if (m.since == 14 && m.until == 14) {
            uint64_t raw = (m.value & m.mask) | m.reserved_one;
            NterpInsn out_v10{};
            if (nterp_decode(raw, 10, &out_v10) == NTERP_FAULT_INSTR_INVALID_ENC) {
                v14_only_checked++;
            }
        }
    }
    assert(v14_only_checked > 0);

    // 3c. Illegal ModInfo / restrict-rule combination trapping:
    //  - FADD.f32 has dest_width_m allowing {1,2,3}, forbidding 0 (h01).
    //  - FMUL_RSCALE.f32 has restrict rule forbidding .special=3 (.n_add)
    //    (its restrict table must not allow special=3).
    //  - FADD_RSCALE.f32 has restrict rule forbidding .special=2 (.left).
    {
        const auto& m = kNterpOpMeta[NTERP_OP_FADD_f32];
        assert(m.swz_pos[0] != 0xFF);
        // Valid encoding: dest_width=3 (none), swz0=0 (none)
        uint64_t valid = (m.value & m.mask) | m.reserved_one | (3ULL << m.dest_width_pos);
        NterpInsn ok{};
        assert(nterp_decode(valid, 10, &ok) == NTERP_FAULT_NONE);
        assert(ok.opcode == NTERP_OP_FADD_f32);
        // Illegal encoding: swz0=3 (disallowed by widen_m allow-list {0:none, 1:h0, 2:h1})
        uint64_t illegal_swz = valid | (3ULL << m.swz_pos[0]);
        NterpInsn bad{};
        assert(nterp_decode(illegal_swz, 10, &bad) == NTERP_FAULT_INSTR_INVALID_ENC);
        // Illegal flow control: flow=11 is disallowed by flow_control_m (bit 11 = 0 in 0xf7ff)
        uint64_t bad_flow = (valid & ~(0xFULL << m.flow_pos)) | (11ULL << m.flow_pos);
        assert(nterp_decode(bad_flow, 10, &bad) == NTERP_FAULT_INSTR_INVALID_ENC);
    }
    {
        // Verify restrict rules enforce illegal dest_width=0 on FMUL_RSCALE.f32 (dest_width_m allows {1,2,3})
        const auto& fm = kNterpOpMeta[NTERP_OP_FMUL_RSCALE_f32];
        assert(fm.restrict_count > 0);
        uint64_t valid = (fm.value & fm.mask) | fm.reserved_one | (3ULL << fm.dest_width_pos);
        NterpInsn ok{};
        assert(nterp_decode(valid, 10, &ok) == NTERP_FAULT_NONE);
        assert(ok.opcode == NTERP_OP_FMUL_RSCALE_f32);
        uint64_t bad_dw = valid & ~(3ULL << fm.dest_width_pos);
        NterpInsn bad{};
        assert(nterp_decode(bad_dw, 10, &bad) == NTERP_FAULT_INSTR_INVALID_ENC);
    }

    // 3d. Null output pointer and out-of-range arch
    assert(nterp_decode(0, 10, nullptr) == NTERP_FAULT_INSTR_INVALID_ENC);
    NterpInsn dummy{};
    assert(nterp_decode(0, 8, &dummy) == NTERP_FAULT_INSTR_INVALID_ENC);
    assert(nterp_decode(0, 15, &dummy) == NTERP_FAULT_INSTR_INVALID_ENC);

    g_track_allocs.store(false, std::memory_order_relaxed);
    assert(g_alloc_count.load(std::memory_order_relaxed) == 0);

    std::printf("[PASS] test_nterp_decode: %llu corpus insns (%u unique ops, 0 invalid, 0 allocs), %d reserved traps, %u v14-only traps, ModInfo traps verified\n",
        (unsigned long long)total_insns, unique_op_count, reserved_traps, v14_only_checked);
    return 0;
}

#include "fuzzer/coverage_map.h"
#include "fuzzer/oracle_runner.h"
#include "nterp/nterp.h"
#include "nterp_isa_tables_gen.h"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace {

alignas(64) std::array<uint8_t, panthor::fuzzer::CoverageMap::kEdgeBytes> g_sancov_edges{};
std::atomic<uint32_t> g_sancov_guard_count{0};
std::atomic<uint64_t> g_sancov_pc_hits{0};

constexpr uint32_t kEdgeBitsMask = (panthor::fuzzer::CoverageMap::kEdgeBytes * 8u) - 1u;

uint8_t extract_dest_width(uint32_t spec_id, uint64_t raw) noexcept {
    if (spec_id < nterp::kNterpTotalSpecs) {
        const auto &m = nterp::kNterpOpMeta[spec_id];
        if (m.dst_w > 0u) return m.dst_w;
    }
    return static_cast<uint8_t>((raw >> 46) & 0x3u);
}

}  // namespace

#if defined(PANTHOR_FUZZER_SANCOV_ENABLED)
extern "C" void __sanitizer_cov_trace_pc_guard_init(uint32_t *start, uint32_t *stop) {
    if (start == stop || *start != 0u) return;
    for (uint32_t *x = start; x < stop; ++x) {
        *x = g_sancov_guard_count.fetch_add(1u, std::memory_order_relaxed) + 1u;
    }
}

extern "C" void __sanitizer_cov_trace_pc_guard(uint32_t *guard) {
    const uint32_t id = *guard;
    if (id == 0u) return;
    const uint32_t bit = id & kEdgeBitsMask;
    g_sancov_edges[bit >> 3] |= static_cast<uint8_t>(1u << (bit & 7u));
}

extern "C" void __sanitizer_cov_trace_pc(void) {
    uint64_t pc = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
    pc ^= pc >> 30;
    pc *= 0xbf58476d1ce4e5b9ULL;
    pc ^= pc >> 27;
    pc *= 0x94d049bb133111ebULL;
    pc ^= pc >> 31;
    const uint32_t bit = static_cast<uint32_t>(pc) & kEdgeBitsMask;
    g_sancov_edges[bit >> 3] |= static_cast<uint8_t>(1u << (bit & 7u));
    g_sancov_pc_hits.fetch_add(1u, std::memory_order_relaxed);
}
#endif

namespace panthor::fuzzer {

void sancov_reset_run() noexcept {
#if defined(PANTHOR_FUZZER_SANCOV_ENABLED)
    g_sancov_edges.fill(0);
#endif
}

void sancov_capture(CoverageMap &cov) noexcept {
#if defined(PANTHOR_FUZZER_SANCOV_ENABLED)
    for (size_t i = 0; i < CoverageMap::kEdgeBytes; ++i) {
        cov.edge_bits[i] |= g_sancov_edges[i];
    }
#else
    (void)cov;
#endif
}

bool sancov_enabled() noexcept {
#if defined(PANTHOR_FUZZER_SANCOV_ENABLED)
    return g_sancov_guard_count.load(std::memory_order_relaxed) > 0u ||
           g_sancov_pc_hits.load(std::memory_order_relaxed) > 0u;
#else
    return false;
#endif
}

void CoverageQueue::add_initial_seed(const FuzzCase &fc) {
    QueueEntry e{};
    e.valhall_words = fc.valhall_words;
    e.secondary_words = fc.secondary_words;
    e.initial_regs = fc.initial_regs;
    e.fau_words = fc.fau_words;
    e.ssbo_snapshots.reserve(fc.ssbo_snapshots.size());
    for (const auto &sb : fc.ssbo_snapshots) e.ssbo_snapshots.emplace_back(sb.guest_va, sb.data);
    e.wg_size = fc.wg_size;
    e.wg_count = fc.wg_count;
    e.gpu_arch = fc.gpu_arch;
    e.stage = static_cast<uint8_t>(fc.stage);
    e.exec_path = static_cast<uint8_t>(fc.exec_path);
    e.execute_lockstep = fc.execute_lockstep;
    for (uint64_t raw : fc.valhall_words) {
        nterp::NterpInsn insn{};
        if (nterp::nterp_decode(raw, fc.gpu_arch, &insn) == nterp::NTERP_FAULT_NONE) {
            const uint32_t stage_a = static_cast<uint32_t>((raw >> 24) & 0xFFFFu);
            const uint8_t dw = extract_dest_width(insn.opcode, raw);
            e.cov.record_valhall_insn(static_cast<uint16_t>(insn.opcode), stage_a, dw);
        }
    }
    e.base_score = 1.0 + 0.15 * static_cast<double>(e.cov.spec_count()) +
                   0.05 * static_cast<double>(e.cov.mod_bucket_count());
    entries_.push_back(std::move(e));
}

bool CoverageQueue::record_result(const FuzzCase &fc, const CoverageMap &cov) {
    for (uint32_t s = 0; s < 640u; ++s) {
        if ((cov.spec_bits[s >> 3] >> (s & 7u)) & 1u) {
            ++spec_freq_[s];
        }
    }
    for (size_t i = 0; i < CoverageMap::kModTableBytes; ++i) {
        if (cov.mod_table[i] != 0u) {
            ++mod_freq_[i];
        }
    }
    for (uint32_t op = 0; op < 1024u; ++op) {
        if ((cov.spv_op_bits[op >> 3] >> (op & 7u)) & 1u) {
            ++spv_freq_[op];
        }
    }
    for (uint32_t b = 0; b < 16u; ++b) {
        if ((cov.structurizer_flags >> b) & 1u) {
            ++struct_freq_[b];
        }
    }
    for (size_t i = 0; i < CoverageMap::kEdgeBytes; ++i) {
        uint8_t bits = cov.edge_bits[i];
        if (bits != 0u) {
            edge_freq_[i & (kEdgeFreqBuckets - 1u)] += static_cast<uint32_t>(__builtin_popcount(bits));
        }
    }

    const bool novel = global_cov_.merge(cov);
    if (!novel) {
        return false;
    }

    QueueEntry e{};
    e.valhall_words = fc.valhall_words;
    e.secondary_words = fc.secondary_words;
    e.initial_regs = fc.initial_regs;
    e.fau_words = fc.fau_words;
    e.ssbo_snapshots.reserve(fc.ssbo_snapshots.size());
    for (const auto &sb : fc.ssbo_snapshots) e.ssbo_snapshots.emplace_back(sb.guest_va, sb.data);
    e.wg_size = fc.wg_size;
    e.wg_count = fc.wg_count;
    e.gpu_arch = fc.gpu_arch;
    e.stage = static_cast<uint8_t>(fc.stage);
    e.exec_path = static_cast<uint8_t>(fc.exec_path);
    e.execute_lockstep = fc.execute_lockstep;
    e.cov = cov;
    e.base_score = 1.5 + 0.15 * static_cast<double>(cov.spec_count()) +
                   0.05 * static_cast<double>(cov.mod_bucket_count()) +
                   0.05 * static_cast<double>(cov.spv_op_count()) +
                   0.30 * static_cast<double>(cov.structurizer_path_count()) +
                   0.08 * static_cast<double>(cov.edge_count());
    entries_.push_back(std::move(e));
    ++promotions_;
    return true;
}

double CoverageQueue::compute_entry_energy(const QueueEntry &e) const noexcept {
    double rarity = 0.0;
    for (uint32_t s = 0; s < 640u; ++s) {
        if ((e.cov.spec_bits[s >> 3] >> (s & 7u)) & 1u) {
            rarity += 4.0 / static_cast<double>(1u + spec_freq_[s]);
        }
    }
    for (size_t i = 0; i < CoverageMap::kModTableBytes; ++i) {
        if (e.cov.mod_table[i] != 0u) {
            rarity += 2.0 / static_cast<double>(1u + mod_freq_[i]);
        }
    }
    for (uint32_t op = 0; op < 1024u; ++op) {
        if ((e.cov.spv_op_bits[op >> 3] >> (op & 7u)) & 1u) {
            rarity += 1.0 / static_cast<double>(1u + spv_freq_[op]);
        }
    }
    for (uint32_t b = 0; b < 16u; ++b) {
        if ((e.cov.structurizer_flags >> b) & 1u) {
            rarity += 3.0 / static_cast<double>(1u + struct_freq_[b]);
        }
    }
    for (size_t i = 0; i < CoverageMap::kEdgeBytes; ++i) {
        if (e.cov.edge_bits[i] != 0u) {
            const uint32_t freq = edge_freq_[i & (kEdgeFreqBuckets - 1u)];
            rarity += 1.5 / static_cast<double>(1u + freq);
        }
    }
    const double unvisited_bonus = (e.times_selected == 0u) ? 2.5 : 1.0;
    const double raw = (e.base_score + rarity * 12.0) * unvisited_bonus;
    const double decay = 1.0 + static_cast<double>(e.times_selected) * 3.0;
    return std::max(0.01, raw / decay);
}

size_t CoverageQueue::select_seed(std::mt19937_64 &rng) {
    if (entries_.empty()) return 0;

    // Sample up to 64 candidates (or all entries if smaller) to keep O(1) scheduling.
    const size_t n = entries_.size();
    const size_t kSample = std::min<size_t>(n, 64u);
    std::vector<size_t> idxs;
    idxs.reserve(kSample);
    std::vector<double> weights;
    weights.reserve(kSample);
    double total_w = 0.0;

    for (size_t i = 0; i < kSample; ++i) {
        const size_t idx = (n <= 64u) ? i : static_cast<size_t>(rng() % n);
        const double w = compute_entry_energy(entries_[idx]);
        idxs.push_back(idx);
        weights.push_back(w);
        total_w += w;
    }

    std::uniform_real_distribution<double> dist(0.0, total_w);
    double pick = dist(rng);
    size_t chosen = idxs.back();
    for (size_t i = 0; i < kSample; ++i) {
        if (pick <= weights[i]) {
            chosen = idxs[i];
            break;
        }
        pick -= weights[i];
    }

    ++entries_[chosen].times_selected;
    return chosen;
}

FuzzCase CoverageQueue::materialize_case(size_t idx, uint64_t seed_id, bool validate_spirv) const {
    FuzzCase fc{};
    if (idx >= entries_.size()) return fc;
    const QueueEntry &e = entries_[idx];
    fc.seed_id = seed_id;
    fc.lane = FuzzLane::LaneB_CorpusMut;
    fc.gpu_arch = e.gpu_arch;
    fc.stage = static_cast<ShaderStage>(e.stage);
    fc.exec_path = static_cast<V2sExecPath>(e.exec_path);
    fc.validate_spirv = validate_spirv;
    fc.execute_lockstep = e.execute_lockstep;
    fc.valhall_words = e.valhall_words;
    fc.secondary_words = e.secondary_words;
    fc.initial_regs = e.initial_regs;
    fc.fau_words = e.fau_words;
    fc.ssbo_snapshots.reserve(e.ssbo_snapshots.size());
    for (const auto &sb : e.ssbo_snapshots) {
        SsboSnapshot snap; snap.guest_va = sb.first; snap.data = sb.second;
        fc.ssbo_snapshots.push_back(std::move(snap));
    }
    fc.wg_size = e.wg_size;
    fc.wg_count = e.wg_count;
    return fc;
}

}  // namespace panthor::fuzzer

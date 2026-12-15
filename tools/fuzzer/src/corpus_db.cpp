#include "fuzzer/corpus_db.h"

#include "nterp_decode_gen.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace panthor::fuzzer {

namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffa,  0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

struct Sha256Ctx {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint64_t bit_len = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;

    void transform(const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t *data, size_t len) noexcept {
        for (size_t i = 0; i < len; ++i) {
            buf[buf_len++] = data[i];
            if (buf_len == 64) {
                transform(buf);
                bit_len += 512;
                buf_len = 0;
            }
        }
    }

    std::array<uint8_t, 32> finish() noexcept {
        bit_len += static_cast<uint64_t>(buf_len) * 8ULL;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            while (buf_len < 64) buf[buf_len++] = 0;
            transform(buf);
            buf_len = 0;
        }
        while (buf_len < 56) buf[buf_len++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf[buf_len++] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
        }
        transform(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
        return out;
    }
};

template <typename T>
bool write_pod(std::ostream &os, const T &v) {
    os.write(reinterpret_cast<const char *>(&v), sizeof(T));
    return os.good();
}

template <typename T>
bool read_pod(std::istream &is, T &v) {
    is.read(reinterpret_cast<char *>(&v), sizeof(T));
    return is.good();
}

}  // namespace

std::array<uint8_t, 32> sha256_bytes(const uint8_t *data, size_t len) noexcept {
    Sha256Ctx ctx;
    if (data && len > 0) ctx.update(data, len);
    return ctx.finish();
}

std::array<uint8_t, 32> compute_entry_sha256(const CorpusEntry &entry) noexcept {
    Sha256Ctx ctx;
    ctx.update(&entry.gpu_arch, 1);
    const uint8_t st = static_cast<uint8_t>(entry.stage);
    ctx.update(&st, 1);
    if (!entry.valhall_bytes.empty()) {
        ctx.update(entry.valhall_bytes.data(), entry.valhall_bytes.size());
    }
    if (!entry.secondary_bytes.empty()) {
        const uint8_t sep = 0x5Eu;
        ctx.update(&sep, 1);
        ctx.update(entry.secondary_bytes.data(), entry.secondary_bytes.size());
    }
    return ctx.finish();
}

std::string sha256_hex(const std::array<uint8_t, 32> &digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2 + 0] = kHex[(digest[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[digest[i] & 0xFu];
    }
    return out;
}

uint32_t compute_spec_bitmap(const std::vector<uint8_t> &valhall_bytes,
                             uint8_t gpu_arch,
                             std::array<uint8_t, 80> &out_bitmap) noexcept {
    out_bitmap.fill(0);
    uint32_t decoded = 0;
    const size_t nwords = valhall_bytes.size() / 8u;
    for (size_t i = 0; i < nwords; ++i) {
        uint64_t raw = 0;
        std::memcpy(&raw, valhall_bytes.data() + i * 8u, 8u);
        nterp::NterpInsn insn{};
        if (nterp::nterp_decode(raw, gpu_arch, &insn) == nterp::NTERP_FAULT_NONE) {
            ++decoded;
            const uint16_t op = static_cast<uint16_t>(insn.opcode);
            if (op < 640u) {
                out_bitmap[op >> 3] |= static_cast<uint8_t>(1u << (op & 7u));
            }
        }
    }
    return decoded;
}

uint32_t popcount_spec_bitmap(const std::array<uint8_t, 80> &bitmap) noexcept {
    uint32_t c = 0;
    for (uint8_t b : bitmap) c += static_cast<uint32_t>(__builtin_popcount(b));
    return c;
}

size_t CorpusDb::Sha256Hash::operator()(const std::array<uint8_t, 32> &k) const noexcept {
    size_t h = 0;
    std::memcpy(&h, k.data(), sizeof(h));
    return h;
}

static uint32_t entry_richness_score(const CorpusEntry &e) noexcept {
    uint32_t score = 0u;
    if (!e.exec_snapshot.ssbos.empty()) score += 100u + static_cast<uint32_t>(e.exec_snapshot.ssbos.size());
    if (!e.secondary_bytes.empty()) score += 20u;
    if (!e.exec_snapshot.fau_words.empty()) score += 10u;
    if (!e.source_spirv_bytes.empty()) score += 5u;
    if (e.compiler != SourceCompiler::Unknown && e.compiler != SourceCompiler::Synth) score += 2u;
    return score;
}

bool CorpusDb::add(CorpusEntry entry) {
    entry.sha256 = compute_entry_sha256(entry);
    auto it = seen_.find(entry.sha256);
    if (it != seen_.end()) {
        // On SHA-256 collision, upgrade in place if the incoming entry carries
        // richer execution metadata (e.g., live SSBO snapshots or paired FS/blend).
        CorpusEntry &cur = entries_[it->second];
        if (entry_richness_score(entry) > entry_richness_score(cur)) {
            if (entry.secondary_bytes.empty() && !cur.secondary_bytes.empty()) {
                entry.secondary_bytes = std::move(cur.secondary_bytes);
            }
            if (entry.source_spirv_bytes.empty() && !cur.source_spirv_bytes.empty()) {
                entry.source_spirv_bytes = std::move(cur.source_spirv_bytes);
            }
            compute_spec_bitmap(entry.valhall_bytes, entry.gpu_arch, entry.spec_id_bitmap);
            cur = std::move(entry);
        }
        return false;
    }
    compute_spec_bitmap(entry.valhall_bytes, entry.gpu_arch, entry.spec_id_bitmap);
    seen_.emplace(entry.sha256, entries_.size());
    entries_.push_back(std::move(entry));
    return true;
}

bool CorpusDb::save_nvh2(const std::string &path) const {
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    if (!os.is_open()) return false;

    const char magic[4] = {'N', 'V', 'H', '2'};
    const uint32_t version = 2u;
    const uint32_t count = static_cast<uint32_t>(entries_.size());
    uint64_t index_offset = 0;

    os.write(magic, 4);
    write_pod(os, version);
    write_pod(os, count);
    write_pod(os, index_offset);

    std::vector<uint64_t> offsets;
    offsets.reserve(entries_.size());

    for (const CorpusEntry &e : entries_) {
        offsets.push_back(static_cast<uint64_t>(os.tellp()));
        os.write(reinterpret_cast<const char *>(e.sha256.data()), 32);
        write_pod(os, e.gpu_arch);
        const uint8_t st = static_cast<uint8_t>(e.stage);
        const uint8_t comp = static_cast<uint8_t>(e.compiler);
        const uint8_t flags = e.exec_snapshot.empty() ? 0u : 1u;
        write_pod(os, st);
        write_pod(os, comp);
        write_pod(os, flags);
        os.write(reinterpret_cast<const char *>(e.spec_id_bitmap.data()), 80);

        const uint32_t name_len = static_cast<uint32_t>(e.name.size());
        const uint32_t vh_len = static_cast<uint32_t>(e.valhall_bytes.size());
        const uint32_t sec_len = static_cast<uint32_t>(e.secondary_bytes.size());
        const uint32_t spv_len = static_cast<uint32_t>(e.source_spirv_bytes.size());
        write_pod(os, name_len);
        write_pod(os, vh_len);
        write_pod(os, sec_len);
        write_pod(os, spv_len);
        if (name_len) os.write(e.name.data(), name_len);
        if (vh_len) os.write(reinterpret_cast<const char *>(e.valhall_bytes.data()), vh_len);
        if (sec_len) os.write(reinterpret_cast<const char *>(e.secondary_bytes.data()), sec_len);
        if (spv_len) os.write(reinterpret_cast<const char *>(e.source_spirv_bytes.data()), spv_len);

        if (flags & 1u) {
            for (int k = 0; k < 3; ++k) write_pod(os, e.exec_snapshot.wg_size[k]);
            for (int k = 0; k < 3; ++k) write_pod(os, e.exec_snapshot.wg_count[k]);
            const uint32_t fau_n = static_cast<uint32_t>(e.exec_snapshot.fau_words.size());
            write_pod(os, fau_n);
            if (fau_n) {
                os.write(reinterpret_cast<const char *>(e.exec_snapshot.fau_words.data()),
                         fau_n * sizeof(uint32_t));
            }
            const uint32_t ssbo_n = static_cast<uint32_t>(e.exec_snapshot.ssbos.size());
            write_pod(os, ssbo_n);
            for (const auto &sb : e.exec_snapshot.ssbos) {
                write_pod(os, sb.guest_va);
                const uint32_t sb_len = static_cast<uint32_t>(sb.data.size());
                write_pod(os, sb_len);
                if (sb_len) os.write(reinterpret_cast<const char *>(sb.data.data()), sb_len);
            }
        }
    }

    index_offset = static_cast<uint64_t>(os.tellp());
    for (size_t i = 0; i < entries_.size(); ++i) {
        os.write(reinterpret_cast<const char *>(entries_[i].sha256.data()), 32);
        write_pod(os, offsets[i]);
    }

    os.seekp(12, std::ios::beg);
    write_pod(os, index_offset);
    return os.good();
}

bool CorpusDb::load_nvh2(const std::string &path) {
    std::ifstream is(path, std::ios::binary);
    if (!is.is_open()) return false;

    char magic[4]{};
    uint32_t version = 0, count = 0;
    uint64_t index_offset = 0;
    is.read(magic, 4);
    if (!read_pod(is, version) || !read_pod(is, count) || !read_pod(is, index_offset)) return false;
    if (std::memcmp(magic, "NVH2", 4) != 0 || version != 2u) return false;

    for (uint32_t i = 0; i < count; ++i) {
        CorpusEntry e{};
        is.read(reinterpret_cast<char *>(e.sha256.data()), 32);
        uint8_t st = 0, comp = 0, flags = 0;
        if (!read_pod(is, e.gpu_arch) || !read_pod(is, st) ||
            !read_pod(is, comp) || !read_pod(is, flags)) {
            return false;
        }
        e.stage = static_cast<ShaderStage>(st);
        e.compiler = static_cast<SourceCompiler>(comp);
        is.read(reinterpret_cast<char *>(e.spec_id_bitmap.data()), 80);

        uint32_t name_len = 0, vh_len = 0, sec_len = 0, spv_len = 0;
        if (!read_pod(is, name_len) || !read_pod(is, vh_len) ||
            !read_pod(is, sec_len) || !read_pod(is, spv_len)) {
            return false;
        }
        if (name_len) {
            e.name.resize(name_len);
            is.read(e.name.data(), name_len);
        }
        if (vh_len) {
            e.valhall_bytes.resize(vh_len);
            is.read(reinterpret_cast<char *>(e.valhall_bytes.data()), vh_len);
        }
        if (sec_len) {
            e.secondary_bytes.resize(sec_len);
            is.read(reinterpret_cast<char *>(e.secondary_bytes.data()), sec_len);
        }
        if (spv_len) {
            e.source_spirv_bytes.resize(spv_len);
            is.read(reinterpret_cast<char *>(e.source_spirv_bytes.data()), spv_len);
        }
        if (flags & 1u) {
            for (int k = 0; k < 3; ++k) read_pod(is, e.exec_snapshot.wg_size[k]);
            for (int k = 0; k < 3; ++k) read_pod(is, e.exec_snapshot.wg_count[k]);
            uint32_t fau_n = 0;
            read_pod(is, fau_n);
            if (fau_n) {
                e.exec_snapshot.fau_words.resize(fau_n);
                is.read(reinterpret_cast<char *>(e.exec_snapshot.fau_words.data()),
                        fau_n * sizeof(uint32_t));
            }
            uint32_t ssbo_n = 0;
            read_pod(is, ssbo_n);
            e.exec_snapshot.ssbos.resize(ssbo_n);
            for (uint32_t s = 0; s < ssbo_n; ++s) {
                read_pod(is, e.exec_snapshot.ssbos[s].guest_va);
                uint32_t sb_len = 0;
                read_pod(is, sb_len);
                if (sb_len) {
                    e.exec_snapshot.ssbos[s].data.resize(sb_len);
                    is.read(reinterpret_cast<char *>(e.exec_snapshot.ssbos[s].data.data()), sb_len);
                }
            }
        }
        if (!is.good()) return false;
        add(std::move(e));
    }
    return true;
}

bool CorpusDb::import_nvh1(const std::string &path, SourceCompiler default_compiler) {
    std::ifstream is(path, std::ios::binary);
    if (!is.is_open()) return false;

    char magic[4]{};
    uint32_t version = 0, count = 0;
    is.read(magic, 4);
    if (!read_pod(is, version) || !read_pod(is, count)) return false;
    if (std::memcmp(magic, "NVHC", 4) != 0 || version != 1u) return false;

    for (uint32_t i = 0; i < count; ++i) {
        uint8_t arch = 0, name_len = 0;
        uint16_t reserved = 0;
        uint32_t num_insns = 0;
        if (!read_pod(is, arch) || !read_pod(is, name_len) ||
            !read_pod(is, reserved) || !read_pod(is, num_insns)) {
            return false;
        }
        CorpusEntry e{};
        e.gpu_arch = arch;
        e.stage = ShaderStage::Compute;
        e.compiler = default_compiler;
        if (name_len) {
            e.name.resize(name_len);
            is.read(e.name.data(), name_len);
        }
        e.valhall_bytes.resize(static_cast<size_t>(num_insns) * 8u);
        if (num_insns) {
            is.read(reinterpret_cast<char *>(e.valhall_bytes.data()),
                    static_cast<std::streamsize>(e.valhall_bytes.size()));
        }
        if (!is.good()) return false;
        add(std::move(e));
    }
    return true;
}

std::array<uint8_t, 80> CorpusDb::merged_spec_bitmap() const noexcept {
    std::array<uint8_t, 80> merged{};
    for (const CorpusEntry &e : entries_) {
        for (size_t i = 0; i < 80; ++i) {
            merged[i] |= e.spec_id_bitmap[i];
        }
    }
    return merged;
}


size_t CorpusDb::ingest_tap_dir(const std::string &dir_path, SourceCompiler compiler) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(dir_path, ec) || !fs::is_directory(dir_path, ec)) return 0;

    size_t added = 0;
    for (const auto &de : fs::directory_iterator(dir_path, ec)) {
        if (!de.is_regular_file()) continue;
        const fs::path p = de.path();
        if (p.extension() != ".bin") continue;
        const std::string fname = p.filename().string();
        // Skip sidecar snapshot and secondary shader binaries.
        if (fname.find(".ssbo") != std::string::npos ||
            (fname.size() > 8u && fname.rfind(".sec.bin") == fname.size() - 8u)) {
            continue;
        }

        std::ifstream ifs(p, std::ios::binary);
        if (!ifs.is_open()) continue;
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                                   std::istreambuf_iterator<char>());
        if (bytes.empty() || (bytes.size() % 8u) != 0u) continue;

        CorpusEntry entry;
        entry.name = p.stem().string();
        entry.gpu_arch = 11u;
        entry.stage = ShaderStage::Compute;
        entry.compiler = compiler;
        entry.valhall_bytes = std::move(bytes);

        const std::string base_path = (p.parent_path() / p.stem()).string();

        // Parse sibling .meta if present for stage, gpu_arch, FAU, workgroup, and SSBO VAs.
        fs::path meta_p = p;
        meta_p.replace_extension(".meta");
        std::ifstream mfs(meta_p);
        if (mfs.is_open()) {
            std::string line;
            while (std::getline(mfs, line)) {
                if (line.rfind("stage=", 0) == 0) {
                    std::string st = line.substr(6);
                    if (st == "vertex") entry.stage = ShaderStage::Vertex;
                    else if (st == "varying") entry.stage = ShaderStage::Varying;
                    else if (st == "fragment") entry.stage = ShaderStage::Fragment;
                    else if (st == "pilot") entry.stage = ShaderStage::Pilot;
                    else if (st == "blend") entry.stage = ShaderStage::Blend;
                    else entry.stage = ShaderStage::Compute;
                } else if (line.rfind("gpu_arch=", 0) == 0) {
                    entry.gpu_arch = static_cast<uint8_t>(std::strtoul(line.substr(9).c_str(), nullptr, 10));
                } else if (line.rfind("fau_hex=", 0) == 0) {
                    std::istringstream ss(line.substr(8));
                    std::string tok;
                    while (std::getline(ss, tok, ',')) {
                        if (!tok.empty()) {
                            entry.exec_snapshot.fau_words.push_back(
                                static_cast<uint32_t>(std::strtoul(tok.c_str(), nullptr, 16)));
                        }
                    }
                } else if (line.rfind("wg_size=", 0) == 0) {
                    unsigned x = 1, y = 1, z = 1;
                    if (std::sscanf(line.c_str() + 8, "%u,%u,%u", &x, &y, &z) == 3) {
                        entry.exec_snapshot.wg_size[0] = x; entry.exec_snapshot.wg_size[1] = y; entry.exec_snapshot.wg_size[2] = z;
                    }
                } else if (line.rfind("wg_count=", 0) == 0) {
                    unsigned x = 1, y = 1, z = 1;
                    if (std::sscanf(line.c_str() + 9, "%u,%u,%u", &x, &y, &z) == 3) {
                        entry.exec_snapshot.wg_count[0] = x; entry.exec_snapshot.wg_count[1] = y; entry.exec_snapshot.wg_count[2] = z;
                    }
                } else if (line.rfind("ssbo_va_", 0) == 0) {
                    const size_t eq = line.find('=');
                    if (eq != std::string::npos) {
                        const unsigned idx = static_cast<unsigned>(
                            std::strtoul(line.substr(8, eq - 8).c_str(), nullptr, 10));
                        const uint64_t va =
                            std::strtoull(line.substr(eq + 1).c_str(), nullptr, 16);
                        const std::string spath = base_path + ".ssbo" + std::to_string(idx) + ".bin";
                        std::ifstream sfs(spath, std::ios::binary);
                        if (sfs.is_open()) {
                            SsboSnapshot sb;
                            sb.guest_va = va;
                            sb.data.assign((std::istreambuf_iterator<char>(sfs)),
                                           std::istreambuf_iterator<char>());
                            if (!sb.data.empty()) {
                                entry.exec_snapshot.ssbos.push_back(std::move(sb));
                            }
                        }
                    }
                }
            }
        }

        // Ingest optional sibling secondary shader (.sec.bin) and source SPIR-V (.spv).
        {
            std::ifstream secfs(base_path + ".sec.bin", std::ios::binary);
            if (secfs.is_open()) {
                entry.secondary_bytes.assign((std::istreambuf_iterator<char>(secfs)),
                                             std::istreambuf_iterator<char>());
            }
            std::ifstream spvfs(base_path + ".spv", std::ios::binary);
            if (spvfs.is_open()) {
                entry.source_spirv_bytes.assign((std::istreambuf_iterator<char>(spvfs)),
                                                std::istreambuf_iterator<char>());
            }
        }

        if (add(std::move(entry))) {
            ++added;
        }
    }
    return added;
}

size_t CorpusDb::fill_missing_specs() {
    auto covered = merged_spec_bitmap();
    size_t added = 0;
    constexpr uint64_t kNopEnd = 0x0000c00000000000ULL | (15ULL << 59);

    for (uint32_t id = 0; id < nterp::kNterpTotalSpecs; ++id) {
        if ((covered[id >> 3] >> (id & 7u)) & 1u) continue;

        const nterp::NterpOpMeta &m = nterp::kNterpOpMeta[id];
        uint8_t arch = (m.since <= 11u && 11u <= m.until) ? 11u : m.since;

        uint64_t w = (m.value | m.reserved_one) & ~m.reserved_zero;
        for (uint8_t r = 0; r < m.restrict_count; ++r) {
            const auto &rule = nterp::kNterpRestrictRules[m.restrict_start + r];
            uint64_t fmask = (rule.width >= 64u) ? ~0ULL : ((1ULL << rule.width) - 1ULL);
            uint64_t cur = (w >> rule.pos) & fmask;
            if (cur >= 64u || (((rule.allowed_mask >> cur) & 1ULL) == 0ULL && rule.allowed_mask != 0ULL)) {
                uint64_t best = static_cast<uint64_t>(__builtin_ctzll(rule.allowed_mask));
                w = (w & ~(fmask << rule.pos)) | ((best & fmask) << rule.pos);
            }
        }

        // Verify decode hits this exact spec_id; if a higher-priority spec overlaps,
        // try clearing/setting non-fixed free bits systematically.
        nterp::NterpInsn dec{};
        bool ok = (nterp::nterp_decode(w, arch, &dec) == nterp::NTERP_FAULT_NONE &&
                   dec.opcode == id);
        if (!ok) {
            // Try each arch in [since..until] as fallback.
            for (uint8_t a = m.since; a <= m.until && !ok; ++a) {
                if (nterp::nterp_decode(w, a, &dec) == nterp::NTERP_FAULT_NONE &&
                    dec.opcode == id) {
                    arch = a;
                    ok = true;
                }
            }
        }
        if (!ok) continue;

        uint64_t words[2] = {w, kNopEnd};
        CorpusEntry entry;
        entry.name = std::string("spec_") + std::to_string(id) + "_" + m.name +
                     (m.variant && m.variant[0] ? (std::string(".") + m.variant) : "");
        entry.gpu_arch = arch;
        entry.stage = ShaderStage::Compute;
        entry.compiler = SourceCompiler::Synth;
        entry.valhall_bytes.resize(sizeof(words));
        std::memcpy(entry.valhall_bytes.data(), words, sizeof(words));

        if (add(std::move(entry))) {
            ++added;
            covered[id >> 3] |= static_cast<uint8_t>(1u << (id & 7u));
        }
    }
    return added;
}

}  // namespace panthor::fuzzer

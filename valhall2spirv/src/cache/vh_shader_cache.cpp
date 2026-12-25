#include "cache/vh_shader_cache.h"

#include "valhall_spirv_lower_gen.h"
#include "vh_decode_gen.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <elf.h>
#include <link.h>
#endif

namespace {

constexpr uint32_t kCacheMagic = 0x56325343u;  // "V2SC"
constexpr uint32_t kCacheVersion = 25u;
constexpr size_t kMaxCacheEntries = 2048u;

struct Sha256Ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t buf[64];
    size_t buflen;
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(Sha256Ctx &ctx, const uint8_t data[64]) noexcept {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t m[64];
    for (uint32_t i = 0u; i < 16u; ++i) {
        m[i] = (static_cast<uint32_t>(data[i * 4u]) << 24u) |
               (static_cast<uint32_t>(data[i * 4u + 1u]) << 16u) |
               (static_cast<uint32_t>(data[i * 4u + 2u]) << 8u) |
               static_cast<uint32_t>(data[i * 4u + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; ++i) {
        const uint32_t s0 = rotr32(m[i - 15u], 7u) ^ rotr32(m[i - 15u], 18u) ^ (m[i - 15u] >> 3u);
        const uint32_t s1 = rotr32(m[i - 2u], 17u) ^ rotr32(m[i - 2u], 19u) ^ (m[i - 2u] >> 10u);
        m[i] = m[i - 16u] + s0 + m[i - 7u] + s1;
    }

    uint32_t a = ctx.state[0], b = ctx.state[1], c = ctx.state[2], d = ctx.state[3];
    uint32_t e = ctx.state[4], f = ctx.state[5], g = ctx.state[6], h = ctx.state[7];
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + kK[i] + m[i];
        const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx.state[0] += a; ctx.state[1] += b; ctx.state[2] += c; ctx.state[3] += d;
    ctx.state[4] += e; ctx.state[5] += f; ctx.state[6] += g; ctx.state[7] += h;
}

static void sha256_init(Sha256Ctx &ctx) noexcept {
    ctx.state[0] = 0x6a09e667u; ctx.state[1] = 0xbb67ae85u;
    ctx.state[2] = 0x3c6ef372u; ctx.state[3] = 0xa54ff53au;
    ctx.state[4] = 0x510e527fu; ctx.state[5] = 0x9b05688cu;
    ctx.state[6] = 0x1f83d9abu; ctx.state[7] = 0x5be0cd19u;
    ctx.bitlen = 0u;
    ctx.buflen = 0u;
}

static void sha256_update(Sha256Ctx &ctx, const void *ptr, size_t len) noexcept {
    const auto *bytes = static_cast<const uint8_t *>(ptr);
    for (size_t i = 0u; i < len; ++i) {
        ctx.buf[ctx.buflen++] = bytes[i];
        if (ctx.buflen == 64u) {
            sha256_transform(ctx, ctx.buf);
            ctx.bitlen += 512u;
            ctx.buflen = 0u;
        }
    }
}

static void sha256_final(Sha256Ctx &ctx, uint8_t out[32]) noexcept {
    const uint64_t total_bits = ctx.bitlen + static_cast<uint64_t>(ctx.buflen) * 8u;
    ctx.buf[ctx.buflen++] = 0x80u;
    if (ctx.buflen > 56u) {
        while (ctx.buflen < 64u) ctx.buf[ctx.buflen++] = 0u;
        sha256_transform(ctx, ctx.buf);
        ctx.buflen = 0u;
    }
    while (ctx.buflen < 56u) ctx.buf[ctx.buflen++] = 0u;
    for (int i = 7; i >= 0; --i) {
        ctx.buf[56u + static_cast<size_t>(7 - i)] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFu);
    }
    sha256_transform(ctx, ctx.buf);
    for (uint32_t i = 0u; i < 8u; ++i) {
        out[i * 4u + 0u] = static_cast<uint8_t>((ctx.state[i] >> 24u) & 0xFFu);
        out[i * 4u + 1u] = static_cast<uint8_t>((ctx.state[i] >> 16u) & 0xFFu);
        out[i * 4u + 2u] = static_cast<uint8_t>((ctx.state[i] >> 8u) & 0xFFu);
        out[i * 4u + 3u] = static_cast<uint8_t>(ctx.state[i] & 0xFFu);
    }
}

struct Key256 {
    std::array<uint8_t, 32> b{};
    bool operator==(const Key256 &o) const noexcept { return b == o.b; }
};

struct Key256Hash {
    size_t operator()(const Key256 &k) const noexcept {
        uint64_t h0 = 0u, h1 = 0u;
        std::memcpy(&h0, k.b.data(), sizeof(h0));
        std::memcpy(&h1, k.b.data() + 8u, sizeof(h1));
        return static_cast<size_t>(h0 ^ (h1 * 0x9e3779b97f4a7c15ULL));
    }
};

static Key256 from_c_key(const vh_shader_cache_key_t &ck) noexcept {
    Key256 k{};
    std::memcpy(k.b.data(), ck.bytes, 32u);
    return k;
}

struct NegEntry {
    int32_t status = 0;
    uint32_t unsupported_op = 0u;
    uint32_t fault_pc = 0u;
};

struct DiskCacheState {
    std::mutex mu;
    bool loaded = false;
    std::string loaded_path;
    uint8_t loaded_icd_sha[32] = {};
    uint8_t spec_sha256[32] = {};
    bool spec_computed = false;
    std::unordered_map<Key256, std::vector<uint32_t>, Key256Hash> entries;
    std::unordered_map<Key256, NegEntry, Key256Hash> neg_entries;
};

static DiskCacheState &get_state() {
    static DiskCacheState s;
    return s;
}

static bool cache_disabled() {
    /* TODO: Re-enable by default once shader lifting stabilizes (see README.md). */
    const char *en = std::getenv("VALHALL2SPIRV_CACHE_ENABLE");
    if (en && en[0] == '1') return false;
    const char *dis = std::getenv("VALHALL2SPIRV_CACHE_DISABLE");
    if (dis && dis[0] == '0') return false;
    return true;
}

static std::string cache_path() {
    const char *env = std::getenv("VALHALL2SPIRV_CACHE_PATH");
    if (env && env[0] != '\0') return std::string(env);
    const char *xdg = std::getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0] != '\0') {
        return std::string(xdg) + "/libpanthor/shadercache.bin";
    }
    const char *home = std::getenv("HOME");
    if (home && home[0] != '\0') {
        return std::string(home) + "/.cache/libpanthor/shadercache.bin";
    }
    return {};
}

static void ensure_parent_dirs(const std::string &file_path) {
    const size_t slash = file_path.find_last_of('/');
    if (slash == std::string::npos || slash == 0u) return;
    std::string dir = file_path.substr(0u, slash);
    std::string cur;
    size_t pos = 0u;
    if (!dir.empty() && dir[0] == '/') {
        cur = "/";
        pos = 1u;
    }
    while (pos < dir.size()) {
        size_t next = dir.find('/', pos);
        if (next == std::string::npos) next = dir.size();
        if (next > pos) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur.append(dir, pos, next - pos);
            (void)mkdir(cur.c_str(), 0755);
        }
        pos = next + 1u;
    }
}

static bool is_icd_so_name(const char *name) {
    if (!name || name[0] == '\0') return false;
    std::string lower;
    for (const char *p = name; *p; ++p) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    return lower.find("vulkan_") != std::string::npos ||
           lower.find("libvulkan_lvp") != std::string::npos ||
           lower.find("panfrost") != std::string::npos ||
           lower.find("panvk") != std::string::npos ||
           lower.find("libgles_mali") != std::string::npos ||
           lower.find("libmali") != std::string::npos ||
           lower.find("_icd") != std::string::npos;
}

#if defined(__linux__)
struct IcdNoteCollector {
    std::vector<std::pair<std::string, std::vector<uint8_t>>> items;
};

static int collect_icd_build_id_cb(struct dl_phdr_info *info, size_t /*size*/, void *data) {
    if (!info || !info->dlpi_name || !is_icd_so_name(info->dlpi_name)) return 0;
    auto *col = static_cast<IcdNoteCollector *>(data);
    std::vector<uint8_t> bid;
    for (ElfW(Half) i = 0u; i < info->dlpi_phnum; ++i) {
        const ElfW(Phdr) &ph = info->dlpi_phdr[i];
        if (ph.p_type != PT_NOTE || ph.p_memsz < sizeof(ElfW(Nhdr))) continue;
        const auto *base = reinterpret_cast<const uint8_t *>(info->dlpi_addr + ph.p_vaddr);
        size_t off = 0u;
        while (off + sizeof(ElfW(Nhdr)) <= ph.p_memsz) {
            ElfW(Nhdr) nh{};
            std::memcpy(&nh, base + off, sizeof(nh));
            off += sizeof(nh);
            const size_t namesz_aligned = (nh.n_namesz + 3u) & ~size_t(3u);
            const size_t descsz_aligned = (nh.n_descsz + 3u) & ~size_t(3u);
            if (off + namesz_aligned + descsz_aligned > ph.p_memsz) break;
            const char *note_name = reinterpret_cast<const char *>(base + off);
            const uint8_t *note_desc = base + off + namesz_aligned;
            if (nh.n_type == NT_GNU_BUILD_ID && nh.n_namesz == 4u &&
                std::memcmp(note_name, "GNU", 4u) == 0 && nh.n_descsz > 0u && nh.n_descsz <= 64u) {
                bid.assign(note_desc, note_desc + nh.n_descsz);
                break;
            }
            off += namesz_aligned + descsz_aligned;
        }
        if (!bid.empty()) break;
    }
    col->items.emplace_back(std::string(info->dlpi_name), std::move(bid));
    return 0;
}
#endif

static void compute_icd_build_id_sha256(uint8_t out_digest[32]) {
    Sha256Ctx ctx{};
    sha256_init(ctx);
    const char *override_id = std::getenv("VALHALL2SPIRV_ICD_BUILD_ID");
    if (override_id && override_id[0] != '\0') {
        const char tag[] = "ENV_ICD_BUILD_ID:";
        sha256_update(ctx, tag, sizeof(tag) - 1u);
        sha256_update(ctx, override_id, std::strlen(override_id));
        sha256_final(ctx, out_digest);
        return;
    }

#if defined(__linux__)
    IcdNoteCollector col{};
    dl_iterate_phdr(collect_icd_build_id_cb, &col);
    if (!col.items.empty()) {
        std::sort(col.items.begin(), col.items.end());
        const char tag[] = "ELF_ICD_BUILD_ID:";
        sha256_update(ctx, tag, sizeof(tag) - 1u);
        for (const auto &it : col.items) {
            const uint32_t nlen = static_cast<uint32_t>(it.first.size());
            const uint32_t blen = static_cast<uint32_t>(it.second.size());
            sha256_update(ctx, &nlen, sizeof(nlen));
            sha256_update(ctx, it.first.data(), it.first.size());
            sha256_update(ctx, &blen, sizeof(blen));
            if (!it.second.empty()) {
                sha256_update(ctx, it.second.data(), it.second.size());
            }
        }
        sha256_final(ctx, out_digest);
        return;
    }
#endif

    const char *icd_files = std::getenv("VK_ICD_FILENAMES");
    const char *fallback = (icd_files && icd_files[0] != '\0') ? icd_files : "default-icd";
    const char tag[] = "VK_ICD_FILENAMES:";
    sha256_update(ctx, tag, sizeof(tag) - 1u);
    sha256_update(ctx, fallback, std::strlen(fallback));
    sha256_final(ctx, out_digest);
}

static void ensure_spec_hash_locked(DiskCacheState &st) {
    if (st.spec_computed) return;
    Sha256Ctx ctx{};
    sha256_init(ctx);
    const uint32_t ver = kCacheVersion;
    sha256_update(ctx, &ver, sizeof(ver));
    const uint32_t nspecs = v2s::kVhTotalSpecs;
    sha256_update(ctx, &nspecs, sizeof(nspecs));
    sha256_update(ctx, v2s::kVhLowerRules, sizeof(v2s::VhLowerRule) * v2s::kVhTotalSpecs);
    for (uint32_t i = 0u; i < v2s::kVhTotalSpecs; ++i) {
        const auto &m = v2s::kVhOpMeta[i];
        sha256_update(ctx, &m.mask, sizeof(m.mask));
        sha256_update(ctx, &m.value, sizeof(m.value));
    }
    sha256_final(ctx, st.spec_sha256);
    st.spec_computed = true;
}

static void ensure_loaded_locked(DiskCacheState &st, const std::string &path, const uint8_t icd_sha[32]) {
    if (st.loaded && st.loaded_path == path && std::memcmp(st.loaded_icd_sha, icd_sha, 32u) == 0) {
        return;
    }
    st.entries.clear();
    st.loaded = true;
    st.loaded_path = path;
    std::memcpy(st.loaded_icd_sha, icd_sha, 32u);
    if (path.empty()) return;

    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) return;

    uint32_t magic = 0u, ver = 0u, count = 0u;
    uint8_t file_spec_sha[32] = {};
    uint8_t file_icd_sha[32] = {};
    if (std::fread(&magic, sizeof(magic), 1u, fp) != 1u ||
        std::fread(&ver, sizeof(ver), 1u, fp) != 1u ||
        std::fread(file_spec_sha, sizeof(file_spec_sha), 1u, fp) != 1u ||
        std::fread(file_icd_sha, sizeof(file_icd_sha), 1u, fp) != 1u ||
        std::fread(&count, sizeof(count), 1u, fp) != 1u ||
        magic != kCacheMagic || ver != kCacheVersion ||
        std::memcmp(file_spec_sha, st.spec_sha256, 32u) != 0 ||
        std::memcmp(file_icd_sha, icd_sha, 32u) != 0 ||
        count > kMaxCacheEntries) {
        std::fclose(fp);
        return;
    }

    for (uint32_t i = 0u; i < count; ++i) {
        Key256 key{};
        uint32_t wc = 0u;
        if (std::fread(key.b.data(), 1u, 32u, fp) != 32u ||
            std::fread(&wc, sizeof(wc), 1u, fp) != 1u ||
            wc == 0u || wc > (4u * 1024u * 1024u)) {
            break;
        }
        std::vector<uint32_t> words(wc);
        if (std::fread(words.data(), sizeof(uint32_t), wc, fp) != wc) {
            break;
        }
        st.entries.emplace(key, std::move(words));
    }
    std::fclose(fp);
}

static void flush_disk_locked(const DiskCacheState &st, const std::string &path, const uint8_t icd_sha[32]) {
    if (path.empty()) return;
    ensure_parent_dirs(path);
    const std::string tmp = path + ".tmp";
    FILE *fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return;

    const uint32_t magic = kCacheMagic;
    const uint32_t ver = kCacheVersion;
    const uint32_t count = static_cast<uint32_t>(st.entries.size());
    bool ok = (std::fwrite(&magic, sizeof(magic), 1u, fp) == 1u &&
               std::fwrite(&ver, sizeof(ver), 1u, fp) == 1u &&
               std::fwrite(st.spec_sha256, sizeof(st.spec_sha256), 1u, fp) == 1u &&
               std::fwrite(icd_sha, 32u, 1u, fp) == 1u &&
               std::fwrite(&count, sizeof(count), 1u, fp) == 1u);
    for (const auto &kv : st.entries) {
        if (!ok) break;
        const uint32_t wc = static_cast<uint32_t>(kv.second.size());
        ok = (std::fwrite(kv.first.b.data(), 1u, 32u, fp) == 32u &&
              std::fwrite(&wc, sizeof(wc), 1u, fp) == 1u &&
              std::fwrite(kv.second.data(), sizeof(uint32_t), wc, fp) == wc);
    }
    std::fclose(fp);
    if (ok) {
        (void)std::rename(tmp.c_str(), path.c_str());
    } else {
        (void)std::remove(tmp.c_str());
    }
}

}  // namespace

extern "C" {

void vh_shader_cache_spec_sha256(uint8_t out_digest[32]) {
    if (!out_digest) return;
    auto &st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);
    ensure_spec_hash_locked(st);
    std::memcpy(out_digest, st.spec_sha256, 32u);
}

void vh_shader_cache_icd_build_id_sha256(uint8_t out_digest[32]) {
    if (!out_digest) return;
    compute_icd_build_id_sha256(out_digest);
}

void vh_shader_cache_make_key(uint32_t stage,
                              uint32_t gpu_arch,
                              const uint8_t *code,
                              size_t code_bytes,
                              const uint8_t *secondary_code,
                              size_t secondary_bytes,
                              uint32_t layout_hash,
                              vh_shader_cache_key_t *out_key) {
    if (!out_key) return;
    Sha256Ctx ctx{};
    sha256_init(ctx);
    const char domain[] = "V2SC_KEY_V7";
    sha256_update(ctx, domain, sizeof(domain) - 1u);
    const char *sfp_e = std::getenv("VALHALL2SPIRV_STRICT_FP");
    const uint8_t sfp_flag = (sfp_e && sfp_e[0] == '1') ? 1u : 0u;
    sha256_update(ctx, &sfp_flag, sizeof(sfp_flag));
    sha256_update(ctx, &stage, sizeof(stage));
    sha256_update(ctx, &gpu_arch, sizeof(gpu_arch));
    sha256_update(ctx, &layout_hash, sizeof(layout_hash));
    const uint64_t cb = static_cast<uint64_t>(code_bytes);
    sha256_update(ctx, &cb, sizeof(cb));
    if (code && code_bytes > 0u) {
        sha256_update(ctx, code, code_bytes);
    }
    const uint64_t sb = static_cast<uint64_t>(secondary_bytes);
    sha256_update(ctx, &sb, sizeof(sb));
    if (secondary_code && secondary_bytes > 0u) {
        sha256_update(ctx, secondary_code, secondary_bytes);
    }
    sha256_final(ctx, out_key->bytes);
}

int vh_shader_cache_lookup(const vh_shader_cache_key_t *key,
                           uint32_t **out_words,
                           size_t *out_word_count) {
    if (!key || !out_words || !out_word_count || cache_disabled()) return 0;
    const std::string path = cache_path();
    if (path.empty()) return 0;

    uint8_t icd_sha[32] = {};
    compute_icd_build_id_sha256(icd_sha);

    auto &st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);
    ensure_spec_hash_locked(st);
    ensure_loaded_locked(st, path, icd_sha);

    auto it = st.entries.find(from_c_key(*key));
    if (it == st.entries.end()) return 0;

    const size_t wc = it->second.size();
    auto *buf = static_cast<uint32_t *>(std::malloc(wc * sizeof(uint32_t)));
    if (!buf) return 0;
    std::memcpy(buf, it->second.data(), wc * sizeof(uint32_t));
    *out_words = buf;
    *out_word_count = wc;
    return 1;
}

void vh_shader_cache_store(const vh_shader_cache_key_t *key,
                           const uint32_t *words,
                           size_t word_count) {
    if (!key || !words || word_count == 0u || cache_disabled()) return;
    const std::string path = cache_path();
    if (path.empty()) return;

    uint8_t icd_sha[32] = {};
    compute_icd_build_id_sha256(icd_sha);

    auto &st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);
    ensure_spec_hash_locked(st);
    ensure_loaded_locked(st, path, icd_sha);

    if (st.entries.size() >= kMaxCacheEntries) {
        st.entries.clear();
    }
    st.entries[from_c_key(*key)] = std::vector<uint32_t>(words, words + word_count);
    flush_disk_locked(st, path, icd_sha);
}

int vh_shader_cache_lookup_negative(const vh_shader_cache_key_t *key,
                                    int32_t *out_status,
                                    uint32_t *out_unsupported_op,
                                    uint32_t *out_fault_pc) {
    if (!key) return 0;
    auto &st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);
    auto it = st.neg_entries.find(from_c_key(*key));
    if (it == st.neg_entries.end()) return 0;
    if (out_status) *out_status = it->second.status;
    if (out_unsupported_op) *out_unsupported_op = it->second.unsupported_op;
    if (out_fault_pc) *out_fault_pc = it->second.fault_pc;
    return 1;
}

void vh_shader_cache_store_negative(const vh_shader_cache_key_t *key,
                                    int32_t status,
                                    uint32_t unsupported_op,
                                    uint32_t fault_pc) {
    if (!key) return;
    auto &st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.neg_entries.size() >= kMaxCacheEntries) {
        st.neg_entries.clear();
    }
    NegEntry ne{};
    ne.status = status;
    ne.unsupported_op = unsupported_op;
    ne.fault_pc = fault_pc;
    st.neg_entries[from_c_key(*key)] = ne;
}

size_t vh_shader_cache_get_path(char *out_buf, size_t out_cap) {
    const std::string p = cache_disabled() ? std::string() : cache_path();
    if (out_buf && out_cap > 0u) {
        const size_t n = std::min(p.size(), out_cap - 1u);
        if (n > 0u) std::memcpy(out_buf, p.data(), n);
        out_buf[n] = '\0';
    }
    return p.size();
}

void vh_shader_cache_reset_memory(void) {
    auto &st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.entries.clear();
    st.neg_entries.clear();
    st.loaded = false;
    st.loaded_path.clear();
    std::memset(st.loaded_icd_sha, 0, sizeof(st.loaded_icd_sha));
}

}  // extern "C"

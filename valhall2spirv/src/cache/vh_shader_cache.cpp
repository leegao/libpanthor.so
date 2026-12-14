#include "cache/vh_shader_cache.h"

#include "valhall_spirv_lower_gen.h"
#include "vh_decode_gen.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kCacheMagic = 0x56325343u;  // "V2SC"
constexpr uint32_t kCacheVersion = 2u;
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

static uint64_t fnv1a_update(uint64_t h, const void *ptr, size_t len) noexcept {
    const auto *b = static_cast<const uint8_t *>(ptr);
    for (size_t i = 0u; i < len; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct DiskCacheState {
    std::mutex mu;
    bool loaded = false;
    std::string loaded_path;
    uint8_t spec_sha256[32] = {};
    bool spec_computed = false;
    std::unordered_map<uint64_t, std::vector<uint32_t>> entries;
};

static DiskCacheState &get_state() {
    static DiskCacheState s;
    return s;
}

static bool cache_disabled() {
    const char *env = std::getenv("VALHALL2SPIRV_CACHE_DISABLE");
    return (env && env[0] == '1');
}

static std::string cache_path() {
    const char *env = std::getenv("VALHALL2SPIRV_CACHE_PATH");
    if (env && env[0] != '\0') return std::string(env);
    return {};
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

static void ensure_loaded_locked(DiskCacheState &st, const std::string &path) {
    if (st.loaded && st.loaded_path == path) return;
    st.entries.clear();
    st.loaded = true;
    st.loaded_path = path;
    if (path.empty()) return;

    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) return;

    uint32_t magic = 0u, ver = 0u, count = 0u;
    uint8_t file_sha[32] = {};
    if (std::fread(&magic, sizeof(magic), 1u, fp) != 1u ||
        std::fread(&ver, sizeof(ver), 1u, fp) != 1u ||
        std::fread(file_sha, sizeof(file_sha), 1u, fp) != 1u ||
        std::fread(&count, sizeof(count), 1u, fp) != 1u ||
        magic != kCacheMagic || ver != kCacheVersion ||
        std::memcmp(file_sha, st.spec_sha256, 32u) != 0 ||
        count > kMaxCacheEntries) {
        std::fclose(fp);
        return;
    }

    for (uint32_t i = 0u; i < count; ++i) {
        uint64_t key = 0u;
        uint32_t wc = 0u;
        if (std::fread(&key, sizeof(key), 1u, fp) != 1u ||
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

static void flush_disk_locked(const DiskCacheState &st, const std::string &path) {
    if (path.empty()) return;
    const std::string tmp = path + ".tmp";
    FILE *fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return;

    const uint32_t magic = kCacheMagic;
    const uint32_t ver = kCacheVersion;
    const uint32_t count = static_cast<uint32_t>(st.entries.size());
    bool ok = (std::fwrite(&magic, sizeof(magic), 1u, fp) == 1u &&
               std::fwrite(&ver, sizeof(ver), 1u, fp) == 1u &&
               std::fwrite(st.spec_sha256, sizeof(st.spec_sha256), 1u, fp) == 1u &&
               std::fwrite(&count, sizeof(count), 1u, fp) == 1u);
    for (const auto &kv : st.entries) {
        if (!ok) break;
        const uint64_t key = kv.first;
        const uint32_t wc = static_cast<uint32_t>(kv.second.size());
        ok = (std::fwrite(&key, sizeof(key), 1u, fp) == 1u &&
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

uint64_t vh_shader_cache_make_key(uint32_t stage,
                                  uint32_t gpu_arch,
                                  const uint8_t *code,
                                  size_t code_bytes,
                                  const uint8_t *secondary_code,
                                  size_t secondary_bytes,
                                  uint32_t layout_hash) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &stage, sizeof(stage));
    h = fnv1a_update(h, &gpu_arch, sizeof(gpu_arch));
    h = fnv1a_update(h, &layout_hash, sizeof(layout_hash));
    h = fnv1a_update(h, &code_bytes, sizeof(code_bytes));
    if (code && code_bytes > 0u) {
        h = fnv1a_update(h, code, code_bytes);
    }
    h = fnv1a_update(h, &secondary_bytes, sizeof(secondary_bytes));
    if (secondary_code && secondary_bytes > 0u) {
        h = fnv1a_update(h, secondary_code, secondary_bytes);
    }
    return h;
}

int vh_shader_cache_lookup(uint64_t key, uint32_t **out_words, size_t *out_word_count) {
    if (!out_words || !out_word_count || cache_disabled()) return 0;
    const std::string path = cache_path();
    if (path.empty()) return 0;

    auto &st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);
    ensure_spec_hash_locked(st);
    ensure_loaded_locked(st, path);

    auto it = st.entries.find(key);
    if (it == st.entries.end()) return 0;

    const size_t wc = it->second.size();
    auto *buf = static_cast<uint32_t *>(std::malloc(wc * sizeof(uint32_t)));
    if (!buf) return 0;
    std::memcpy(buf, it->second.data(), wc * sizeof(uint32_t));
    *out_words = buf;
    *out_word_count = wc;
    return 1;
}

void vh_shader_cache_store(uint64_t key, const uint32_t *words, size_t word_count) {
    if (!words || word_count == 0u || cache_disabled()) return;
    const std::string path = cache_path();
    if (path.empty()) return;

    auto &st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);
    ensure_spec_hash_locked(st);
    ensure_loaded_locked(st, path);

    if (st.entries.size() >= kMaxCacheEntries) {
        st.entries.clear();
    }
    st.entries[key] = std::vector<uint32_t>(words, words + word_count);
    flush_disk_locked(st, path);
}

void vh_shader_cache_reset_memory(void) {
    auto &st = get_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.entries.clear();
    st.loaded = false;
    st.loaded_path.clear();
}

}  // extern "C"

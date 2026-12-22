#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

/* Validated Vulkan 1.3 SPIR-V: out[gid.x] = in[gid.x] + fau[70] */
static const uint32_t kSpvAddFau70[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x0000001au, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0009000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
    0x00000003u, 0x00000004u, 0x00000005u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u,
    0x00000001u, 0x00040047u, 0x00000002u, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000006u, 0x00000006u,
    0x00000004u, 0x00050048u, 0x00000007u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000007u,
    0x00000002u, 0x00040047u, 0x00000003u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000003u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000004u, 0x00000022u, 0x00000001u, 0x00040047u, 0x00000004u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000005u, 0x00000022u, 0x00000001u, 0x00040047u, 0x00000005u, 0x00000021u,
    0x00000001u, 0x00020013u, 0x00000008u, 0x00030021u, 0x00000009u, 0x00000008u, 0x00040015u, 0x0000000au,
    0x00000020u, 0x00000000u, 0x00040017u, 0x0000000bu, 0x0000000au, 0x00000003u, 0x00040020u, 0x0000000cu,
    0x00000001u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x00000002u, 0x00000001u, 0x0004002bu, 0x0000000au,
    0x0000000du, 0x00000000u, 0x0004002bu, 0x0000000au, 0x0000000eu, 0x00000046u, 0x0003001du, 0x00000006u,
    0x0000000au, 0x0003001eu, 0x00000007u, 0x00000006u, 0x00040020u, 0x0000000fu, 0x0000000cu, 0x00000007u,
    0x0004003bu, 0x0000000fu, 0x00000003u, 0x0000000cu, 0x0004003bu, 0x0000000fu, 0x00000004u, 0x0000000cu,
    0x0004003bu, 0x0000000fu, 0x00000005u, 0x0000000cu, 0x00040020u, 0x00000010u, 0x0000000cu, 0x0000000au,
    0x00050036u, 0x00000008u, 0x00000001u, 0x00000000u, 0x00000009u, 0x000200f8u, 0x00000011u, 0x0004003du,
    0x0000000bu, 0x00000012u, 0x00000002u, 0x00050051u, 0x0000000au, 0x00000013u, 0x00000012u, 0x00000000u,
    0x00060041u, 0x00000010u, 0x00000014u, 0x00000003u, 0x0000000du, 0x0000000eu, 0x0004003du, 0x0000000au,
    0x00000015u, 0x00000014u, 0x00060041u, 0x00000010u, 0x00000016u, 0x00000004u, 0x0000000du, 0x00000013u,
    0x0004003du, 0x0000000au, 0x00000017u, 0x00000016u, 0x00050080u, 0x0000000au, 0x00000018u, 0x00000017u,
    0x00000015u, 0x00060041u, 0x00000010u, 0x00000019u, 0x00000005u, 0x0000000du, 0x00000013u, 0x0003003eu,
    0x00000019u, 0x00000018u, 0x000100fdu, 0x00010038u,
};

static const uint32_t kVertSpv[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x0000001Bu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x0009000Fu, 0x00000000u,
    0x00000001u, 0x6E69616Du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u,
    0x00000005u, 0x00050048u, 0x00000006u, 0x00000000u, 0x0000000Bu, 0x00000000u,
    0x00030047u, 0x00000006u, 0x00000002u, 0x00040047u, 0x00000003u, 0x0000001Eu,
    0x00000000u, 0x00040047u, 0x00000004u, 0x0000001Eu, 0x00000001u, 0x00040047u,
    0x00000005u, 0x0000001Eu, 0x00000000u, 0x00020013u, 0x00000007u, 0x00030021u,
    0x00000008u, 0x00000007u, 0x00030016u, 0x00000009u, 0x00000020u, 0x00040015u,
    0x0000000Au, 0x00000020u, 0x00000001u, 0x00040017u, 0x0000000Bu, 0x00000009u,
    0x00000002u, 0x00040017u, 0x0000000Cu, 0x00000009u, 0x00000004u, 0x0003001Eu,
    0x00000006u, 0x0000000Cu, 0x00040020u, 0x0000000Du, 0x00000003u, 0x00000006u,
    0x00040020u, 0x0000000Eu, 0x00000003u, 0x0000000Cu, 0x00040020u, 0x0000000Fu,
    0x00000001u, 0x0000000Bu, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000Cu,
    0x0004003Bu, 0x0000000Du, 0x00000002u, 0x00000003u, 0x0004003Bu, 0x0000000Fu,
    0x00000003u, 0x00000001u, 0x0004003Bu, 0x00000010u, 0x00000004u, 0x00000001u,
    0x0004003Bu, 0x0000000Eu, 0x00000005u, 0x00000003u, 0x0004002Bu, 0x0000000Au,
    0x00000011u, 0x00000000u, 0x0004002Bu, 0x00000009u, 0x00000012u, 0x00000000u,
    0x0004002Bu, 0x00000009u, 0x00000013u, 0x3F800000u, 0x00050036u, 0x00000007u,
    0x00000001u, 0x00000000u, 0x00000008u, 0x000200F8u, 0x00000014u, 0x0004003Du,
    0x0000000Bu, 0x00000015u, 0x00000003u, 0x0004003Du, 0x0000000Cu, 0x00000016u,
    0x00000004u, 0x00050051u, 0x00000009u, 0x00000017u, 0x00000015u, 0x00000000u,
    0x00050051u, 0x00000009u, 0x00000018u, 0x00000015u, 0x00000001u, 0x00070050u,
    0x0000000Cu, 0x00000019u, 0x00000017u, 0x00000018u, 0x00000012u, 0x00000013u,
    0x00050041u, 0x0000000Eu, 0x0000001Au, 0x00000002u, 0x00000011u, 0x0003003Eu,
    0x0000001Au, 0x00000019u, 0x0003003Eu, 0x00000005u, 0x00000016u, 0x000100FDu,
    0x00010038u,
};

static const uint32_t kFragSpv[] = {
    0x07230203u, 0x00010600u, 0x00070000u, 0x0000000Cu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0003000Eu, 0x00000000u, 0x00000001u, 0x0007000Fu, 0x00000004u,
    0x00000001u, 0x6E69616Du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00030010u,
    0x00000001u, 0x00000007u, 0x00040047u, 0x00000002u, 0x0000001Eu, 0x00000000u,
    0x00040047u, 0x00000003u, 0x0000001Eu, 0x00000000u, 0x00020013u, 0x00000004u,
    0x00030021u, 0x00000005u, 0x00000004u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
    0x00000001u, 0x00000007u, 0x00040020u, 0x00000009u, 0x00000003u, 0x00000007u,
    0x0004003Bu, 0x00000008u, 0x00000002u, 0x00000001u, 0x0004003Bu, 0x00000009u,
    0x00000003u, 0x00000003u, 0x00050036u, 0x00000004u, 0x00000001u, 0x00000000u,
    0x00000005u, 0x000200F8u, 0x0000000Au, 0x0004003Du, 0x00000007u, 0x0000000Bu,
    0x00000002u, 0x0003003Eu, 0x00000003u, 0x0000000Bu, 0x000100FDu, 0x00010038u,
};

struct SlabMem {
    uint8_t *base = nullptr;
    size_t size = 0;
    uint64_t va_base = 0x20000000ULL;

    explicit SlabMem(size_t sz) : size(sz) {
        void *p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(p != MAP_FAILED);
        base = static_cast<uint8_t *>(p);
        std::memset(base, 0, sz);
    }
    ~SlabMem() {
        if (base) munmap(base, size);
    }

    uint8_t *ptr_at(uint64_t va) {
        CHECK(va >= va_base && va < va_base + size);
        return base + (va - va_base);
    }
};

static bool slab_lookup_page(void *user, uint32_t /*as_nr*/, uint64_t vpn,
                             vulkend_page_info_t *out) {
    auto *m = static_cast<SlabMem *>(user);
    const uint64_t va = vpn << 12;
    if (va < m->va_base || va >= m->va_base + m->size) {
        out->valid = false;
        out->fault_level = 3;
        return false;
    }
    out->valid = true;
    out->host_ptr = m->base + (va - m->va_base);
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    out->phys_addr = va;
    out->fault_level = 0;
    return true;
}

static bool slab_lookup_range(void *user, uint32_t /*as_nr*/, uint64_t va, size_t len,
                              void **out_host_ptr, uint32_t *out_perms) {
    auto *m = static_cast<SlabMem *>(user);
    if (va < m->va_base || va + len > m->va_base + m->size) {
        return false;
    }
    if (out_host_ptr) *out_host_ptr = m->base + (va - m->va_base);
    if (out_perms) *out_perms = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static int test_translate_spirv(void *, const vulkend_shader_request_t *req,
                                vulkend_spirv_output_t *out) {
    std::memset(out, 0, sizeof(*out));
    const uint32_t *src = nullptr;
    size_t words = 0;
    if (req->stage == VULKEND_STAGE_VERTEX) {
        src = kVertSpv;
        words = sizeof(kVertSpv) / sizeof(kVertSpv[0]);
    } else if (req->stage == VULKEND_STAGE_FRAGMENT) {
        src = kFragSpv;
        words = sizeof(kFragSpv) / sizeof(kFragSpv[0]);
    } else {
        return -1;
    }
    auto *buf = static_cast<uint32_t *>(std::malloc(words * sizeof(uint32_t)));
    CHECK(buf != nullptr);
    std::memcpy(buf, src, words * sizeof(uint32_t));
    out->words = buf;
    out->word_count = words;
    return 0;
}

static void test_free_spirv(void *, vulkend_spirv_output_t *out) {
    if (out && out->words) {
        std::free(const_cast<uint32_t *>(out->words));
        out->words = nullptr;
        out->word_count = 0;
    }
}

static struct vulkend_device *create_test_dev(SlabMem *mem) {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11u;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.enable_async_batching = true;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ctx = mem;
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);
    vulkend_shader_provider_ops_t prov{};
    prov.name = "test_v129";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    return dev;
}

static uint64_t extract_json_u64(const std::string &json, const std::string &key) {
    const std::string pat = "\"" + key + "\":";
    const size_t pos = json.find(pat);
    CHECK(pos != std::string::npos);
    const char *p = json.c_str() + pos + pat.size();
    char *endp = nullptr;
    unsigned long long val = std::strtoull(p, &endp, 10);
    CHECK(endp != p);
    return static_cast<uint64_t>(val);
}

static std::string read_file_text(const std::string &path) {
    std::ifstream ifs(path);
    CHECK(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

/**
 * Verifies RADV synchronization fixes and rich Perfetto Chrome-JSON trace output:
 * - Reused resident RT barriers on LOAD_OP_CLEAR and rt_preload_uma_g2g
 * - Same-layout non-coalesced LOAD_OP_LOAD attachment barriers across render passes / async slots
 * - Compute G2G overlap -> UMA BDA -> RT preload G2G coherency
 * - Rich Perfetto metadata, CPU/Sync/GPU Slot tracks, counter tracks, and summary fields.
 */
static void test_v129_radv_barriers_and_perfetto_trace() {
    const std::string trace_path =
        (std::filesystem::temp_directory_path() /
         ("test_v129_perfetto_trace_" + std::to_string(getpid()) + ".json")).string();
    std::error_code ec;
    std::filesystem::remove(trace_path, ec);

    setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    setenv("VULKEND_TRACE_FLUSH_EVERY_N", "1", 1);
    setenv("VULKEND_MAX_INFLIGHT", "3", 1);
    setenv("VULKEND_COALESCE_DRAWS", "0", 1);
    setenv("VULKEND_COMP_G2G_BDA", "1", 1);
    setenv("VULKEND_ASYNC_UMA_WRITES", "1", 1);
    setenv("VULKEND_UMA_ZEROCOPY", "1", 1);
    setenv("VULKEND_LINEAR_UMA_RT", "0", 1);

    SlabMem mem(2u * 1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&mem);
    (void)vulkend_register_phys_slab(dev, mem.base, mem.size, 0x80000000ULL);

    const uint32_t kW = 64u, kH = 64u;
    const uint64_t kRtVa = mem.va_base + 0x100000u;
    const uint64_t kVbVa = mem.va_base + 0x10000u;
    const uint64_t kCsBinVa = mem.va_base + 0x20000u;
    const uint64_t kCsSpdVa = mem.va_base + 0x21000u;
    const uint64_t kCsFauVa = mem.va_base + 0x22000u;
    const uint64_t kCsTblVa = mem.va_base + 0x23000u;
    const uint64_t kCsSrdtVa = mem.va_base + 0x24000u;

    /* Small green triangle in bottom-right corner [0.5..1.0], leaving (0,0) untouched. */
    const float verts[18] = {
        0.5f, 0.5f, 0.0f, 1.0f, 0.0f, 1.0f,
        1.0f, 0.5f, 0.0f, 1.0f, 0.0f, 1.0f,
        0.5f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f,
    };
    std::memcpy(mem.ptr_at(kVbVa), verts, sizeof(verts));

    static const uint8_t kVsTag[16] = {29, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    static const uint8_t kFsTag[16] = {29, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36};

    uint64_t cs_code[2] = {0x0000000000000011ULL, (0xFULL << 59) | 1ULL};
    std::memcpy(mem.ptr_at(kCsBinVa), cs_code, sizeof(cs_code));
    uint64_t cs_hash = vulkend_hash_code(cs_code, sizeof(cs_code));
    CHECK(vulkend_register_spirv_override(dev, cs_hash, kSpvAddFau70,
                                          sizeof(kSpvAddFau70) / sizeof(uint32_t)) == 0);

    uint32_t spd[8] = {};
    spd[0] = 8u | (1u << 4);
    spd[2] = static_cast<uint32_t>(kCsBinVa);
    spd[3] = static_cast<uint32_t>(kCsBinVa >> 32);
    std::memcpy(mem.ptr_at(kCsSpdVa), spd, sizeof(spd));

    uint32_t bufs[16] = {};
    bufs[0] = 9u | (1u << 4);
    bufs[1] = kW * kH * 4u;
    bufs[2] = static_cast<uint32_t>(kRtVa);
    bufs[3] = static_cast<uint32_t>(kRtVa >> 32);
    bufs[8] = 9u | (1u << 4);
    bufs[9] = kW * kH * 4u;
    bufs[10] = static_cast<uint32_t>(kRtVa);
    bufs[11] = static_cast<uint32_t>(kRtVa >> 32);
    std::memcpy(mem.ptr_at(kCsTblVa), bufs, sizeof(bufs));

    uint32_t srdt[4] = {};
    srdt[0] = static_cast<uint32_t>(kCsTblVa);
    srdt[1] = (static_cast<uint32_t>(kCsTblVa >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[2] = sizeof(bufs);
    std::memcpy(mem.ptr_at(kCsSrdtVa), srdt, sizeof(srdt));

    uint32_t fau[80] = {};
    fau[70] = 0x00000100u; /* +1 on green channel */
    std::memcpy(mem.ptr_at(kCsFauVa), fau, sizeof(fau));

    vulkend_vertex_binding_t vbind{};
    vbind.binding = 0u;
    vbind.stride = 24u;
    vbind.guest_va = kVbVa;
    vbind.size_bytes = sizeof(verts);
    vulkend_vertex_attr_t vattrs[2]{};
    vattrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, 0u};
    vattrs[1] = {1u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, 8u};

    auto make_pass = [&](VkAttachmentLoadOp load_op, float cr, float cg, float cb) {
        vulkend_graphics_pass_t p{};
        p.as_nr = 0u;
        p.width = kW;
        p.height = kH;
        p.sample_count = 1u;
        p.rt_count = 1u;
        p.rts[0].guest_va = kRtVa;
        p.rts[0].mali_format = 187u; /* RGBA8_UNORM */
        p.rts[0].row_stride = kW * 4u;
        p.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        p.rts[0].load_op = load_op;
        p.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        p.rts[0].clear_color[0] = cr;
        p.rts[0].clear_color[1] = cg;
        p.rts[0].clear_color[2] = cb;
        p.rts[0].clear_color[3] = 1.0f;
        p.rts[0].write_mask = 0xFu;
        p.viewport = {0.0f, 0.0f, static_cast<float>(kW), static_cast<float>(kH), 0.0f, 1.0f};
        p.scissor = {{0, 0}, {kW, kH}};
        p.vs_code = kVsTag;
        p.vs_code_bytes = sizeof(kVsTag);
        p.fs_code = kFsTag;
        p.fs_code_bytes = sizeof(kFsTag);
        p.vertex_bindings = &vbind;
        p.vertex_binding_count = 1u;
        p.vertex_attrs = vattrs;
        p.vertex_attr_count = 2u;
        p.vertex_count = 3u;
        p.instance_count = 1u;
        p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        return p;
    };

    /* Frame 1: CLEAR -> non-coalesced LOAD_OP_LOAD (exercises same_layout_att_barriers) -> async submit */
    auto p0 = make_pass(VK_ATTACHMENT_LOAD_OP_CLEAR, 1.0f, 0.0f, 0.0f);
    CHECK(vulkend_exec_graphics(dev, &p0) == 0);
    auto p1 = make_pass(VK_ATTACHMENT_LOAD_OP_LOAD, 0.0f, 0.0f, 0.0f);
    CHECK(vulkend_exec_graphics(dev, &p1) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

    /* Frame 2: Reuse resident RT with LOAD_OP_CLEAR (exercises reused_img_barriers),
     * then overlapping compute G2G + LOAD_OP_LOAD RT preload -> full D2H flush. */
    auto p2 = make_pass(VK_ATTACHMENT_LOAD_OP_CLEAR, 1.0f, 0.0f, 0.0f);
    CHECK(vulkend_exec_graphics(dev, &p2) == 0);

    uint32_t cs_regs[96] = {};
    cs_regs[32] = 16u;
    cs_regs[33] = 1u;
    cs_regs[34] = 1u;
    cs_regs[40] = static_cast<uint32_t>(kCsSpdVa);
    cs_regs[41] = static_cast<uint32_t>(kCsSpdVa >> 32);
    cs_regs[44] = static_cast<uint32_t>(kCsFauVa);
    cs_regs[45] = static_cast<uint32_t>(kCsFauVa >> 32);
    cs_regs[46] = static_cast<uint32_t>(kCsSrdtVa);
    cs_regs[47] = static_cast<uint32_t>(kCsSrdtVa >> 32);
    cs_regs[48] = 128u;
    cs_regs[49] = 1u;
    CHECK(vulkend_exec_cs_compute(dev, 0u, 0x04u, cs_regs, 96u) == 0);

    auto p3 = make_pass(VK_ATTACHMENT_LOAD_OP_LOAD, 0.0f, 0.0f, 0.0f);
    CHECK(vulkend_exec_graphics(dev, &p3) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    /* Pixel (0, 0) was cleared to red (255,0,0,255) and incremented by compute (+1 green). */
    const uint8_t *px = mem.ptr_at(kRtVa);
    CHECK(px[0] == 255u && px[1] == 1u && px[2] == 0u && px[3] == 255u);

    vulkend_device_destroy(dev);

    /* Validate rich Perfetto Chrome-JSON trace output. */
    const std::string json = read_file_text(trace_path);
    CHECK(json.find("{\"traceEvents\":[") == 0u);
    CHECK(json.find("\"process_name\"") != std::string::npos);
    CHECK(json.find("\"thread_name\"") != std::string::npos);
    CHECK(json.find("\"thread_sort_index\"") != std::string::npos);
    CHECK(json.find("\"CPU Dispatch & Recording\"") != std::string::npos);
    CHECK(json.find("\"D2H Readback & Sync\"") != std::string::npos);
    CHECK(json.find("\"GPU Slot 0\"") != std::string::npos);
    CHECK(json.find("\"Counters\"") != std::string::npos);
    CHECK(json.find("\"exec_graphics_pass\"") != std::string::npos);
    CHECK(json.find("\"exec_compute\"") != std::string::npos);
    CHECK(json.find("\"batch_async_submit\"") != std::string::npos);
    CHECK(json.find("\"batch_sync_submit\"") != std::string::npos);
    CHECK(json.find("\"d2h_readback\"") != std::string::npos);
    CHECK(json.find("\"wait_all_slots\"") != std::string::npos);
    CHECK(json.find("\"reclaim_slot\"") != std::string::npos);
    CHECK(json.find("\"ph\":\"C\"") != std::string::npos);
    CHECK(json.find("\"inflight_slots\"") != std::string::npos);
    CHECK(json.find("\"dirty_surfaces\"") != std::string::npos);
    CHECK(json.find("\"readback_bytes\"") != std::string::npos);
    CHECK(json.find("\"vulkend_summary\"") != std::string::npos);

    const uint64_t reused_bar = extract_json_u64(json, "reused_img_barriers");
    const uint64_t same_layout_bar = extract_json_u64(json, "same_layout_att_barriers");
    CHECK(reused_bar >= 1u);
    CHECK(same_layout_bar >= 1u);

    std::filesystem::remove(trace_path, ec);
    unsetenv("VULKEND_TRACE_JSON");
    unsetenv("VULKEND_TRACE_FLUSH_EVERY_N");
    unsetenv("VULKEND_MAX_INFLIGHT");
    unsetenv("VULKEND_COALESCE_DRAWS");
    unsetenv("VULKEND_COMP_G2G_BDA");
    unsetenv("VULKEND_ASYNC_UMA_WRITES");
    unsetenv("VULKEND_UMA_ZEROCOPY");

    std::printf("[PASS] test_v129_radv_barriers_and_perfetto_trace (reused_img_bar=%llu, same_layout_bar=%llu)\n",
                static_cast<unsigned long long>(reused_bar),
                static_cast<unsigned long long>(same_layout_bar));
}

}  // namespace

int main() {
    test_v129_radv_barriers_and_perfetto_trace();
    std::printf("ALL v129 VULKEND TESTS PASSED\n");
    return 0;
}

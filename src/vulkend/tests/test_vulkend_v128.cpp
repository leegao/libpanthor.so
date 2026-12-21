#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    uint64_t va_base = 0x10000000ULL;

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
    const uint64_t off = va - m->va_base;
    out->valid = true;
    out->host_ptr = m->base + off;
    out->phys_addr = 0x80000000ULL + off;
    out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
    return true;
}

static bool slab_lookup_range(void *user, uint32_t /*as_nr*/, uint64_t va, size_t len,
                              void **out_host_ptr, uint32_t *out_perm) {
    auto *m = static_cast<SlabMem *>(user);
    if (va < m->va_base || va + len > m->va_base + m->size) return false;
    if (out_host_ptr) *out_host_ptr = m->base + (va - m->va_base);
    if (out_perm) *out_perm = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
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
    prov.name = "test_v128";
    prov.translate_to_spirv = test_translate_spirv;
    prov.free_spirv = test_free_spirv;
    CHECK(vulkend_register_shader_provider(dev, &prov, nullptr, 100) == 0);
    return dev;
}

/**
 * Reproduces the AIO-Graphics-Test RADV flickering & stale rt_preload hazard:
 *   1. Graphics pass renders into cached RT (marks e.dirty_on_gpu = true).
 *   2. Without flushing, a compute dispatch overlaps the RT VA as an SSBO
 *      (triggering G2G overlap sync: image -> uma_buf, clearing dirty_on_gpu,
 *      setting batch_.has_uma_bda_writes = true) and mutates pixel (0, 0).
 *   3. Without flushing, a second graphics pass reloads the same RT with
 *      LOAD_OP_LOAD (drawing only in the bottom-right corner, leaving (0, 0)
 *      untouched).
 *
 * Verifies that pixel (0, 0) reflects the compute shader's mutation on every
 * frame with both VULKEND_ASYNC_UMA_WRITES=0 and =1 (no stale/torn readback).
 */
static void run_g2g_overlap_rt_preload_case(bool async_uma_writes, bool register_uma) {
    setenv("VULKEND_ASYNC_UMA_WRITES", async_uma_writes ? "1" : "0", 1);
    setenv("VULKEND_WRITE_WATCH", "1", 1);
    unsetenv("PANTHOR_STRICT_EMU");
    unsetenv("VULKEND_FAST_UMA_DESC");
    unsetenv("VULKEND_PERSISTENT_GPU_PT");

    SlabMem mem(2u * 1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&mem);

    bool uma_active = false;
    if (register_uma) {
        int reg_rc = vulkend_register_phys_slab(dev, mem.base, mem.size, 0x80000000ULL);
        uma_active = (reg_rc == 0);
    }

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

    static const uint8_t kVsTag[16] = {31, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    static const uint8_t kFsTag[16] = {41, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36};

    /* Register compute SPIR-V override: out[gid.x] = in[gid.x] + fau[70]. */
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

    /* Both SSBO 0 (in) and SSBO 1 (out) alias kRtVa so the compute shader
     * reads the rendered RT pixel (after G2G sync) and adds fau[70] in-place. */
    uint32_t bufs[16] = {};
    bufs[0] = 9u | (1u << 4); bufs[1] = kW * kH * 4u;
    bufs[2] = static_cast<uint32_t>(kRtVa); bufs[3] = static_cast<uint32_t>(kRtVa >> 32);
    bufs[8] = 9u | (1u << 4); bufs[9] = kW * kH * 4u;
    bufs[10] = static_cast<uint32_t>(kRtVa); bufs[11] = static_cast<uint32_t>(kRtVa >> 32);
    std::memcpy(mem.ptr_at(kCsTblVa), bufs, sizeof(bufs));

    uint32_t srdt[4] = {};
    srdt[0] = static_cast<uint32_t>(kCsTblVa);
    srdt[1] = (static_cast<uint32_t>(kCsTblVa >> 32) & 0xFFFFFFu) | (1u << 24);
    srdt[2] = sizeof(bufs);
    std::memcpy(mem.ptr_at(kCsSrdtVa), srdt, sizeof(srdt));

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
        p.vs_code_hash = vulkend_hash_code(kVsTag, sizeof(kVsTag));
        p.fs_code = kFsTag;
        p.fs_code_bytes = sizeof(kFsTag);
        p.fs_code_hash = vulkend_hash_code(kFsTag, sizeof(kFsTag));
        p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        p.vertex_binding_count = 1u;
        p.vertex_bindings = &vbind;
        p.vertex_attr_count = 2u;
        p.vertex_attrs = vattrs;
        p.vertex_count = 3u;
        p.instance_count = 1u;
        return p;
    };

    uint32_t *fau_host = reinterpret_cast<uint32_t *>(mem.ptr_at(kCsFauVa));
    uint32_t *rt_u32 = reinterpret_cast<uint32_t *>(mem.ptr_at(kRtVa));

    uint32_t cs_regs[96] = {};
    cs_regs[32] = 16u; cs_regs[33] = 1u; cs_regs[34] = 1u;
    cs_regs[40] = static_cast<uint32_t>(kCsSpdVa);
    cs_regs[41] = static_cast<uint32_t>(kCsSpdVa >> 32);
    cs_regs[44] = static_cast<uint32_t>(kCsFauVa);
    cs_regs[45] = static_cast<uint32_t>(kCsFauVa >> 32);
    cs_regs[46] = static_cast<uint32_t>(kCsSrdtVa);
    cs_regs[47] = static_cast<uint32_t>(kCsSrdtVa >> 32);
    cs_regs[48] = 128u;
    cs_regs[49] = 1u;

    /* Run 5 consecutive frames with distinct compute deltas to catch any
     * stale-frame flicker or missing GPU->GPU / GPU->CPU barrier. */
    for (uint32_t frame = 0; frame < 5u; ++frame) {
        /* Clear to (R=0x10, G=0x00, B=0x00, A=0xFF) -> 0xFF000010 in little-endian RGBA8. */
        const float r_clear = 16.0f / 255.0f;
        vulkend_graphics_pass_t p_clear = make_pass(VK_ATTACHMENT_LOAD_OP_CLEAR, r_clear, 0.0f, 0.0f);
        CHECK(vulkend_exec_graphics(dev, &p_clear) == 0);

        /* Compute adds delta to pixel (0,0): R += (1 + frame), G += (10 + frame * 5). */
        const uint32_t delta_r = 1u + frame;
        const uint32_t delta_g = 10u + frame * 5u;
        const uint32_t delta_word = delta_r | (delta_g << 8);
        fau_host[70] = delta_word;

        /* Do NOT flush between graphics CLEAR -> compute overlap -> graphics LOAD_OP_LOAD. */
        CHECK(vulkend_exec_cs_compute(dev, 0u, 0x04u, cs_regs, 96u) == 0);

        vulkend_graphics_pass_t p_load = make_pass(VK_ATTACHMENT_LOAD_OP_LOAD, 0.0f, 0.0f, 0.0f);
        CHECK(vulkend_exec_graphics(dev, &p_load) == 0);

        /* Flush to inspect final guest-visible RT memory. */
        CHECK(vulkend_flush_pending(dev) == 0);

        const uint32_t expected_px0 = 0xFF000010u + delta_word;
        if (rt_u32[0] != expected_px0) {
            std::fprintf(stderr,
                         "[FAIL] frame=%u async_uma=%d uma=%d: px0=0x%08X expected=0x%08X\n",
                         frame, (int)async_uma_writes, (int)uma_active, rt_u32[0], expected_px0);
            std::abort();
        }
    }

    vulkend_device_destroy(dev);
    std::printf("[PASS] test_v128_g2g_compute_overlap_rt_preload_coherency "
                "(async_uma=%d, uma_active=%d)\n",
                (int)async_uma_writes, (int)uma_active);
}

static void test_v128_strict_emu_disables_fast_uma_desc() {
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    setenv("VULKEND_PERSISTENT_GPU_PT", "1", 1);
    setenv("PANTHOR_STRICT_EMU", "1", 1);

    SlabMem mem(1024u * 1024u);
    struct vulkend_device *dev = create_test_dev(&mem);

    vulkend_gpu_pt_info_t info{};
    CHECK(vulkend_get_gpu_pt_info(dev, 0u, &info) == 0);
    CHECK(info.enabled == 0u);
    CHECK(info.scratch_page_bda == 0ULL);
    CHECK(info.l1_bda == 0ULL);

    vulkend_device_destroy(dev);
    unsetenv("PANTHOR_STRICT_EMU");
    unsetenv("VULKEND_FAST_UMA_DESC");
    unsetenv("VULKEND_PERSISTENT_GPU_PT");
    std::printf("[PASS] test_v128_strict_emu_disables_fast_uma_desc\n");
}

} // namespace

int main() {
    run_g2g_overlap_rt_preload_case(/*async_uma_writes=*/false, /*register_uma=*/true);
    run_g2g_overlap_rt_preload_case(/*async_uma_writes=*/true, /*register_uma=*/true);
    run_g2g_overlap_rt_preload_case(/*async_uma_writes=*/false, /*register_uma=*/false);
    test_v128_strict_emu_disables_fast_uma_desc();
    std::printf("ALL v128 VULKEND TESTS PASSED\n");
    return 0;
}

#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend_csf_internal.h"
#include "vulkend_csf_v10_v14_gen.h"

#include <atomic>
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

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);\
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

namespace {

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

// Compute shader: out[gid.x] = in[gid.x] + fau[70]
static const uint32_t kCompCopySpv[] = {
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

static vulkend_config_t make_cfg(SlabMem *mem) {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 10u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.mem_ops.lookup_page = slab_lookup_page;
    cfg.mem_ops.lookup_range = slab_lookup_range;
    cfg.mem_ctx = mem;
    cfg.enable_async_batching = true;
    cfg.force_sync_per_kick = false;
    cfg.disable_gfx_lockstep = true;
    return cfg;
}

static vulkend_graphics_pass_t make_fullscreen_pass(uint64_t vb_va, uint64_t rt_va,
                                                    uint32_t w, uint32_t h,
                                                    vulkend_block_format_t bf,
                                                    vulkend_vertex_binding_t *vb,
                                                    const uint8_t *vs_code, size_t vs_sz,
                                                    const uint8_t *fs_code, size_t fs_sz) {
    static const vulkend_vertex_attr_t kAttrs[2] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 8},
    };
    *vb = {};
    vb->binding = 0;
    vb->stride = 24u;
    vb->input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
    vb->guest_va = vb_va;
    vb->size_bytes = 3u * 24u;

    vulkend_graphics_pass_t pass{};
    pass.as_nr = 0u;
    pass.fbd_va = rt_va - 0x1000u;
    pass.width = w;
    pass.height = h;
    pass.sample_count = 1u;
    pass.rt_count = 1u;
    pass.rts[0].guest_va = rt_va;
    pass.rts[0].mali_format = 187u; /* R8G8B8A8_UNORM */
    pass.rts[0].block_format = bf;
    pass.rts[0].row_stride = w * 4u;
    pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
    pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
    pass.rts[0].clear_color[0] = 0.0f;
    pass.rts[0].clear_color[1] = 0.0f;
    pass.rts[0].clear_color[2] = 0.0f;
    pass.rts[0].clear_color[3] = 1.0f;
    pass.rts[0].write_mask = 0xFu;

    pass.vs_code = vs_code;
    pass.vs_code_bytes = vs_sz;
    pass.vs_code_hash = vulkend_hash_code(vs_code, vs_sz);
    pass.fs_code = fs_code;
    pass.fs_code_bytes = fs_sz;
    pass.fs_code_hash = vulkend_hash_code(fs_code, fs_sz);

    pass.vertex_binding_count = 1u;
    pass.vertex_bindings = vb;
    pass.vertex_attr_count = 2u;
    pass.vertex_attrs = kAttrs;

    pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    pass.cull_mode = VK_CULL_MODE_NONE;
    pass.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    pass.viewport = {0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
    pass.scissor = {{0, 0}, {w, h}};
    pass.vertex_count = 3u;
    pass.instance_count = 1u;
    return pass;
}

static int comp_copy_translate(void *, const vulkend_shader_request_t *req, vulkend_spirv_output_t *out) {
    if (req->stage != VULKEND_STAGE_COMPUTE) return -1;
    std::memset(out, 0, sizeof(*out));
    const size_t wc = sizeof(kCompCopySpv) / 4u;
    out->words = static_cast<uint32_t *>(std::malloc(wc * sizeof(uint32_t)));
    std::memcpy(out->words, kCompCopySpv, wc * sizeof(uint32_t));
    out->word_count = wc;
    out->status = VULKEND_TRANSLATE_OK;
    out->used_fau_words = 80u;
    out->used_ssbo_mask = 0x3u;
    return 0;
}

static void comp_copy_free(void *, vulkend_spirv_output_t *out) {
    if (out && out->words) { std::free(out->words); out->words = nullptr; }
}

static void test_7e_compute_to_gfx_zerocopy_uma() {
    setenv("VULKEND_UMA_ZEROCOPY", "1", 1);
    SlabMem mem(4u * 1024u * 1024u);
    vulkend_config_t cfg = make_cfg(&mem);
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    (void)vulkend_register_phys_slab(dev, mem.base, mem.size, 0x80000000ULL);

    const uint8_t vs_tag[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const uint8_t fs_tag[16] = {21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36};
    const uint8_t cs_tag[16] = {41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56};
    vulkend_register_spirv_override(dev, vulkend_hash_code(vs_tag, sizeof(vs_tag)),
                                    kVertSpv, sizeof(kVertSpv) / 4u);
    vulkend_register_spirv_override(dev, vulkend_hash_code(fs_tag, sizeof(fs_tag)),
                                    kFragSpv, sizeof(kFragSpv) / 4u);
    vulkend_register_spirv_override(dev, vulkend_hash_code(cs_tag, sizeof(cs_tag)),
                                    kCompCopySpv, sizeof(kCompCopySpv) / 4u);

    const uint64_t src_vb_va = mem.va_base + 0x10000u;
    const uint64_t dst_vb_va = mem.va_base + 0x20000u;
    const uint64_t fau_va = mem.va_base + 0x30000u;
    const uint64_t srt_va = mem.va_base + 0x31000u;
    const uint64_t rtd_va = mem.va_base + 0x31800u;
    const uint64_t spd_va = mem.va_base + 0x32000u;
    const uint64_t cs_code_va = mem.va_base + 0x33000u;
    const uint64_t rt_va = mem.va_base + 0x100000u;

    const float verts[18] = {
        -1.0f, -1.0f,  0.0f, 1.0f, 0.0f, 1.0f,
         3.0f, -1.0f,  0.0f, 1.0f, 0.0f, 1.0f,
        -1.0f,  3.0f,  0.0f, 1.0f, 0.0f, 1.0f,
    };
    std::memcpy(mem.ptr_at(src_vb_va), verts, sizeof(verts));
    uint8_t cs_code_buf[64] = {};
    std::memcpy(cs_code_buf, cs_tag, sizeof(cs_tag));
    std::memcpy(mem.ptr_at(cs_code_va), cs_code_buf, sizeof(cs_code_buf));
    vulkend_shader_provider_ops_t cprov{};
    cprov.name = "test_7e_comp";
    cprov.translate_to_spirv = comp_copy_translate;
    cprov.free_spirv = comp_copy_free;
    CHECK(vulkend_register_shader_provider(dev, &cprov, nullptr, 100) == 0);

    uint32_t *srt = reinterpret_cast<uint32_t *>(mem.ptr_at(srt_va));
    srt[0] = 9u | (1u << 4);
    srt[1] = 4096u;
    srt[2] = static_cast<uint32_t>(src_vb_va & 0xFFFFFFFFu);
    srt[3] = static_cast<uint32_t>(src_vb_va >> 32);
    srt[8] = 9u | (1u << 4);
    srt[9] = 4096u;
    srt[10] = static_cast<uint32_t>(dst_vb_va & 0xFFFFFFFFu);
    srt[11] = static_cast<uint32_t>(dst_vb_va >> 32);

    uint32_t *rtd = reinterpret_cast<uint32_t *>(mem.ptr_at(rtd_va));
    rtd[0] = static_cast<uint32_t>(srt_va & 0xFFFFFFFFu);
    rtd[1] = (static_cast<uint32_t>(srt_va >> 32) & 0xFFFFFFu) | (1u << 24);
    rtd[2] = 64u;

    uint32_t *spd = reinterpret_cast<uint32_t *>(mem.ptr_at(spd_va));
    spd[0] = 8u | (1u << 4);
    spd[1] = 64u;
    spd[2] = static_cast<uint32_t>(cs_code_va & 0xFFFFFFFFu);
    spd[3] = static_cast<uint32_t>(cs_code_va >> 32);

    uint32_t vregs[96] = {};
    vregs[32] = 18u; vregs[33] = 1u; vregs[34] = 1u;
    vregs[36] = 1u;  vregs[37] = 1u; vregs[38] = 1u;
    vregs[40] = static_cast<uint32_t>(spd_va & 0xFFFFFFFFu);
    vregs[41] = static_cast<uint32_t>(spd_va >> 32);
    vregs[44] = static_cast<uint32_t>(fau_va & 0xFFFFFFFFu);
    vregs[45] = static_cast<uint32_t>(fau_va >> 32);
    vregs[46] = static_cast<uint32_t>(rtd_va & 0xFFFFFFFFu);
    vregs[47] = static_cast<uint32_t>(rtd_va >> 32);
    vregs[48] = 128u;
    vregs[49] = 1u;
    CHECK(vulkend_on_csf_gpu_run(dev, 0u, 0x04u, vregs, 96u) == 0);

    vulkend_vertex_binding_t vb{};
    vulkend_graphics_pass_t pass = make_fullscreen_pass(
        dst_vb_va, rt_va, 64u, 64u, VULKEND_BLOCK_LINEAR,
        &vb, vs_tag, sizeof(vs_tag), fs_tag, sizeof(fs_tag));
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    const uint8_t *px = mem.ptr_at(rt_va) + (32u * 64u + 32u) * 4u;
    CHECK(px[0] == 0u && px[1] == 255u && px[2] == 0u && px[3] == 255u);

    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    CHECK(st.uma_vb_ib_hits >= 1u);
    std::printf("  [PASS] 7E unified compute->gfx zero-copy: uma_vb_ib_hits=%llu\n",
                static_cast<unsigned long long>(st.uma_vb_ib_hits));
    vulkend_device_destroy(dev);
}

static void test_7b_async_sync_and_demand_d2h() {
    setenv("VULKEND_DEMAND_D2H", "1", 1);
    setenv("VULKEND_ASYNC_SYNC", "1", 1);

    SlabMem mem(4u * 1024u * 1024u);
    vulkend_config_t cfg = make_cfg(&mem);
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint8_t vs_tag[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    const uint8_t fs_tag[8] = {11, 21, 31, 41, 51, 61, 71, 81};
    vulkend_register_spirv_override(dev, vulkend_hash_code(vs_tag, sizeof(vs_tag)),
                                    kVertSpv, sizeof(kVertSpv) / 4u);
    vulkend_register_spirv_override(dev, vulkend_hash_code(fs_tag, sizeof(fs_tag)),
                                    kFragSpv, sizeof(kFragSpv) / 4u);

    const uint64_t vb_va = mem.va_base + 0x10000u;
    const uint64_t rt_va = mem.va_base + 0x100000u;
    const float verts[18] = {
        -1.0f, -1.0f,  1.0f, 0.0f, 0.0f, 1.0f,
         3.0f, -1.0f,  1.0f, 0.0f, 0.0f, 1.0f,
        -1.0f,  3.0f,  1.0f, 0.0f, 0.0f, 1.0f,
    };
    std::memcpy(mem.ptr_at(vb_va), verts, sizeof(verts));

    vulkend_vertex_binding_t vb{};
    vulkend_graphics_pass_t pass = make_fullscreen_pass(
        vb_va, rt_va, 64u, 64u, VULKEND_BLOCK_LINEAR,
        &vb, vs_tag, sizeof(vs_tag), fs_tag, sizeof(fs_tag));
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);

    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_SUBMIT_ASYNC) == 0);

    vulkend_stats_t st_before{};
    vulkend_get_stats(dev, &st_before);
    CHECK(st_before.sync_async_submits >= 1u);
    CHECK(st_before.demand_d2h_faults == 0u);

    /* Guest CPU reads a pixel -> PROT_NONE fault -> broker flushes ONLY rt_va! */
    const volatile uint8_t *px = mem.ptr_at(rt_va) + (32u * 64u + 32u) * 4u;
    uint8_t r = px[0], g = px[1], b = px[2], a = px[3];
    CHECK(r == 255u && g == 0u && b == 0u && a == 255u);

    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_WAIT_ONLY) == 0);
    vulkend_stats_t st_after{};
    vulkend_get_stats(dev, &st_after);
    CHECK(st_after.demand_d2h_faults >= 1u);
    std::printf("  [PASS] 7B async SYNC_ADD + DemandD2H PROT_NONE: async_submits=%llu demand_faults=%llu\n",
                static_cast<unsigned long long>(st_after.sync_async_submits),
                static_cast<unsigned long long>(st_after.demand_d2h_faults));
    vulkend_device_destroy(dev);
    unsetenv("VULKEND_DEMAND_D2H");
}

static void test_7c_gpu_retile_and_7a_trace() {
    const std::string trace_path = "test_v117_trace_out.json";
    std::filesystem::remove(trace_path);
    setenv("VULKEND_GPU_DETILE", "1", 1);
    setenv("VULKEND_PROFILE", "2", 1);
    setenv("VULKEND_TRACE_JSON", trace_path.c_str(), 1);
    setenv("VULKEND_TRACE_FLUSH_EVERY_N", "1", 1);

    SlabMem mem(4u * 1024u * 1024u);
    vulkend_config_t cfg = make_cfg(&mem);
    struct vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint8_t vs_tag[8] = {100, 101, 102, 103, 104, 105, 106, 107};
    const uint8_t fs_tag[8] = {110, 111, 112, 113, 114, 115, 116, 117};
    vulkend_register_spirv_override(dev, vulkend_hash_code(vs_tag, sizeof(vs_tag)),
                                    kVertSpv, sizeof(kVertSpv) / 4u);
    vulkend_register_spirv_override(dev, vulkend_hash_code(fs_tag, sizeof(fs_tag)),
                                    kFragSpv, sizeof(kFragSpv) / 4u);

    const uint64_t vb_va = mem.va_base + 0x10000u;
    const uint64_t rt_va = mem.va_base + 0x100000u;
    const float verts[18] = {
        -1.0f, -1.0f,  0.0f, 0.0f, 1.0f, 1.0f,
         3.0f, -1.0f,  0.0f, 0.0f, 1.0f, 1.0f,
        -1.0f,  3.0f,  0.0f, 0.0f, 1.0f, 1.0f,
    };
    std::memcpy(mem.ptr_at(vb_va), verts, sizeof(verts));

    vulkend_vertex_binding_t vb{};
    vulkend_graphics_pass_t pass = make_fullscreen_pass(
        vb_va, rt_va, 64u, 64u, VULKEND_BLOCK_TILED_U_INTERLEAVED,
        &vb, vs_tag, sizeof(vs_tag), fs_tag, sizeof(fs_tag));
    CHECK(vulkend_exec_graphics(dev, &pass) == 0);
    CHECK(vulkend_flush_pending_ex(dev, VULKEND_FLUSH_FULL_D2H) == 0);

    vulkend_stats_t st{};
    vulkend_get_stats(dev, &st);
    CHECK(st.gpu_tile_dispatches >= 1u);

    std::vector<uint8_t> linear(64u * 64u * 4u, 0u);
    CHECK(vulkend_morton_detile(mem.ptr_at(rt_va), linear.size(), linear.data(), linear.size(),
                                64u, 64u, 4u, 64u * 4u) == VULKEND_FAULT_NONE);
    for (uint32_t y = 0; y < 64u; ++y) {
        for (uint32_t x = 0; x < 64u; ++x) {
            const uint8_t *p = &linear[(y * 64u + x) * 4u];
            CHECK(p[0] == 0u && p[1] == 0u && p[2] == 255u && p[3] == 255u);
        }
    }

    vulkend_device_destroy(dev);

    std::ifstream ifs(trace_path);
    CHECK(ifs.is_open());
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string json = ss.str();
    CHECK(json.find("\"gpu_ms\"") != std::string::npos);
    CHECK(json.find("\"desc_parse_ms\"") != std::string::npos);
    CHECK(json.find("\"shader_lift_ms\"") != std::string::npos);
    CHECK(json.find("\"pso_lookup_ms\"") != std::string::npos);
    CHECK(json.find("\"h2d_upload_ms\"") != std::string::npos);
    CHECK(json.find("\"cmd_record_ms\"") != std::string::npos);
    CHECK(json.find("\"vk_submit_ms\"") != std::string::npos);
    CHECK(json.find("\"fence_wait_ms\"") != std::string::npos);
    CHECK(json.find("\"d2h_readback_ms\"") != std::string::npos);
    std::filesystem::remove(trace_path);

    std::printf("  [PASS] 7C GPU compute retile (dispatches=%llu, 4096/4096 px bit-exact) + 7A trace JSON\n",
                static_cast<unsigned long long>(st.gpu_tile_dispatches));
    unsetenv("VULKEND_TRACE_JSON");
    unsetenv("VULKEND_TRACE_FLUSH_EVERY_N");
    unsetenv("VULKEND_PROFILE");
}

struct CountingProviderCtx {
    std::atomic<uint32_t> calls{0};
};

static int counting_translate(void *ctx, const vulkend_shader_request_t *req, vulkend_spirv_output_t *out) {
    auto *c = static_cast<CountingProviderCtx *>(ctx);
    c->calls.fetch_add(1u, std::memory_order_relaxed);
    std::memset(out, 0, sizeof(*out));
    const uint32_t *src = (req->stage == VULKEND_STAGE_VERTEX) ? kVertSpv : kFragSpv;
    const size_t wc = (req->stage == VULKEND_STAGE_VERTEX) ? (sizeof(kVertSpv) / 4u) : (sizeof(kFragSpv) / 4u);
    out->words = static_cast<uint32_t *>(std::malloc(wc * sizeof(uint32_t)));
    std::memcpy(out->words, src, wc * sizeof(uint32_t));
    out->word_count = wc;
    out->status = VULKEND_TRANSLATE_OK;
    return 0;
}

static void counting_free(void * /*ctx*/, vulkend_spirv_output_t *out) {
    if (out && out->words) {
        std::free(out->words);
        out->words = nullptr;
    }
}

static void test_8a_persistent_spv_disk_cache() {
    const std::string cache_dir = "test_v117_spv_cache";
    std::error_code ec;
    std::filesystem::remove_all(cache_dir, ec);
    setenv("VULKEND_SPV_DISK_CACHE", "1", 1);
    setenv("VULKEND_SPV_CACHE_DIR", cache_dir.c_str(), 1);

    SlabMem mem(4u * 1024u * 1024u);
    vulkend_config_t cfg = make_cfg(&mem);

    const uint8_t vs_bin[16] = {7, 7, 7, 7, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2};
    const uint8_t fs_bin[16] = {8, 8, 8, 8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2};
    const uint64_t vb_va = mem.va_base + 0x10000u;
    const uint64_t rt_va = mem.va_base + 0x100000u;
    const float verts[18] = {
        -1.0f, -1.0f,  1.0f, 1.0f, 0.0f, 1.0f,
         3.0f, -1.0f,  1.0f, 1.0f, 0.0f, 1.0f,
        -1.0f,  3.0f,  1.0f, 1.0f, 0.0f, 1.0f,
    };
    std::memcpy(mem.ptr_at(vb_va), verts, sizeof(verts));

    CountingProviderCtx pctx;
    vulkend_shader_provider_ops_t pops{};
    pops.name = "counting_test";
    pops.translate_to_spirv = counting_translate;
    pops.free_spirv = counting_free;

    {
        struct vulkend_device *dev1 = vulkend_device_create(&cfg);
        CHECK(dev1 != nullptr);
        vulkend_register_shader_provider(dev1, &pops, &pctx, 100);
        vulkend_vertex_binding_t vb{};
        vulkend_graphics_pass_t pass = make_fullscreen_pass(
            vb_va, rt_va, 16u, 16u, VULKEND_BLOCK_LINEAR,
            &vb, vs_bin, sizeof(vs_bin), fs_bin, sizeof(fs_bin));
        CHECK(vulkend_exec_graphics(dev1, &pass) == 0);
        CHECK(vulkend_flush_pending_ex(dev1, VULKEND_FLUSH_FULL_D2H) == 0);
        CHECK(pctx.calls.load() >= 2u);
        vulkend_device_destroy(dev1);
    }
    const uint32_t cold_calls = pctx.calls.load();

    {
        struct vulkend_device *dev2 = vulkend_device_create(&cfg);
        CHECK(dev2 != nullptr);
        vulkend_register_shader_provider(dev2, &pops, &pctx, 100);
        vulkend_vertex_binding_t vb{};
        vulkend_graphics_pass_t pass = make_fullscreen_pass(
            vb_va, rt_va, 16u, 16u, VULKEND_BLOCK_LINEAR,
            &vb, vs_bin, sizeof(vs_bin), fs_bin, sizeof(fs_bin));
        CHECK(vulkend_exec_graphics(dev2, &pass) == 0);
        CHECK(vulkend_flush_pending_ex(dev2, VULKEND_FLUSH_FULL_D2H) == 0);
        CHECK(pctx.calls.load() == cold_calls);
        vulkend_device_destroy(dev2);
    }

    std::filesystem::remove_all(cache_dir, ec);
    unsetenv("VULKEND_SPV_CACHE_DIR");
    std::printf("  [PASS] 8A persistent on-disk SPIR-V lift cache: cold=%u lifts, warm=0 lifts\n",
                cold_calls);
}

} // namespace

int main() {
    std::printf("=== test_vulkend_compute_to_gfx_zerocopy ===\n");
    test_7e_compute_to_gfx_zerocopy_uma();
    test_7b_async_sync_and_demand_d2h();
    test_7c_gpu_retile_and_7a_trace();
    test_8a_persistent_spv_disk_cache();
    std::printf("=== ALL PASSED ===\n");
    return 0;
}

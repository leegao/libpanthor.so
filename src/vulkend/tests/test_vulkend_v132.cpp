#include "vulkend/vulkend.h"
#include "vulkend/vulkend_graphics.h"
#include "vulkend/vulkend_mem.h"
#include "vulkend_gpu_pt.h"

#include <climits>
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

struct MultiAsMem {
    static constexpr uint64_t kVaBase = 0x30000000ULL;
    static constexpr size_t kSlabSize = 256u * 1024u;
    uint8_t *slabs[4] = {};

    MultiAsMem() {
        for (int as = 1; as <= 2; ++as) {
            void *p = mmap(nullptr, kSlabSize, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            CHECK(p != MAP_FAILED);
            slabs[as] = static_cast<uint8_t *>(p);
            std::memset(slabs[as], 0, kSlabSize);
        }
    }
    ~MultiAsMem() {
        for (int as = 0; as < 4; ++as) {
            if (slabs[as]) munmap(slabs[as], kSlabSize);
        }
    }

    static bool lookup_page(void *ctx, uint32_t as_nr, uint64_t vpn,
                            vulkend_page_info_t *out) {
        auto *self = static_cast<MultiAsMem *>(ctx);
        /* AS 0 is intentionally unmapped to catch any hardcoded as_nr=0 bug! */
        if (as_nr >= 4u || !self->slabs[as_nr]) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        const uint64_t va = vpn << 12;
        if (va < kVaBase || va >= kVaBase + kSlabSize) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->valid = true;
        out->host_ptr = self->slabs[as_nr] + (va - kVaBase);
        out->perm_flags = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE | VULKEND_ACCESS_EXEC;
        out->phys_addr = va;
        out->fault_level = 0;
        return true;
    }
};

void test_gpu_pt_clear_all() {
    using namespace vulkend::runtime;
    uint64_t next_bda = 0x80000000ULL;
    GpuPtBufferOps ops{};
    ops.alloc_coherent_bda = [&](size_t bytes, GpuPtBuffer *out) -> bool {
        void *p = std::calloc(1, bytes);
        if (!p) return false;
        out->mapped = p;
        out->size = bytes;
        out->bda = next_bda;
        next_bda += (bytes + 0xFFFULL) & ~0xFFFULL;
        return true;
    };
    ops.free_buffer = [](GpuPtBuffer *buf) {
        std::free(buf->mapped);
        buf->mapped = nullptr;
        buf->bda = 0ULL;
        buf->size = 0u;
    };

    const uint64_t kScratchBda = 0x70000000ULL;
    PersistentGpuPageTable pt;
    CHECK(pt.init(ops, kScratchBda, 64u));

    CHECK(pt.map_range(ops, 0x10000000ULL, 0x90000000ULL, 2u * 4096u,
                       VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE));
    CHECK(pt.map_range(ops, 0x20000000ULL, 0x90005000ULL, 2u * 4096u,
                       VULKEND_ACCESS_READ));

    auto st = pt.stats();
    CHECK(st.mapped_pages == 4u);
    const uint64_t gen_before = st.generation;

    bool faulted = false;
    uint64_t bda = pt.translate_cpu(0x10001040ULL, VULKEND_ACCESS_WRITE, &faulted);
    CHECK(!faulted && bda == 0x90001040ULL);

    const uint64_t cleared = pt.clear_all();
    CHECK(cleared == 4u);
    st = pt.stats();
    CHECK(st.mapped_pages == 0u);
    CHECK(st.generation > gen_before);

    /* Translations after clear_all must fault to scratch page */
    faulted = false;
    bda = pt.translate_cpu(0x10001040ULL, VULKEND_ACCESS_READ, &faulted);
    CHECK(faulted && bda == kScratchBda + 0x040ULL);

    /* Re-mapping after clear_all works cleanly */
    CHECK(pt.map_range(ops, 0x10000000ULL, 0xA0000000ULL, 4096u, VULKEND_ACCESS_READ));
    st = pt.stats();
    CHECK(st.mapped_pages == 1u);
    faulted = false;
    bda = pt.translate_cpu(0x10000080ULL, VULKEND_ACCESS_READ, &faulted);
    CHECK(!faulted && bda == 0xA0000080ULL);

    pt.destroy(ops);
    std::printf("  [PASS] test_gpu_pt_clear_all\n");
}

void test_multi_as_graphics_isolation_and_clear_all() {
    MultiAsMem mem;

    vulkend_config_t cfg{};
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.gpu_arch = 11u;
    cfg.mem_ops.lookup_page = MultiAsMem::lookup_page;
    cfg.mem_ctx = &mem;

    vulkend_device *dev = vulkend_device_create(&cfg);
    CHECK(dev != nullptr);

    const uint64_t vs_hash = vulkend_hash_code(kVertSpv, sizeof(kVertSpv));
    const uint64_t fs_hash = vulkend_hash_code(kFragSpv, sizeof(kFragSpv));
    vulkend_register_spirv_override(dev, vs_hash, kVertSpv, sizeof(kVertSpv) / 4u);
    vulkend_register_spirv_override(dev, fs_hash, kFragSpv, sizeof(kFragSpv) / 4u);

    /* Notify VA mappings for AS 1 and AS 2 at the EXACT same guest VA (AS 0 stays unmapped). */
    vulkend_notify_va_map(dev, 1u, MultiAsMem::kVaBase, mem.slabs[1], MultiAsMem::kSlabSize,
                          VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);
    vulkend_notify_va_map(dev, 2u, MultiAsMem::kVaBase, mem.slabs[2], MultiAsMem::kSlabSize,
                          VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE);

    auto run_clear_pass = [&](uint32_t as_nr, float r, float g, float b, float a) {
        vulkend_graphics_pass_t pass{};
        pass.as_nr = as_nr;
        pass.width = 4u;
        pass.height = 4u;
        pass.viewport = {0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f};
        pass.scissor = {{0, 0}, {4u, 4u}};
        pass.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        pass.cull_mode = VK_CULL_MODE_NONE;
        pass.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        pass.vertex_count = 0u;
        pass.instance_count = 1u;
        pass.vs_code_hash = vs_hash;
        pass.fs_code_hash = fs_hash;
        pass.rt_count = 1u;
        pass.rts[0].guest_va = MultiAsMem::kVaBase;
        pass.rts[0].mali_format = 187u; /* R8G8B8A8_UNORM */
        pass.rts[0].row_stride = 16u;
        pass.rts[0].block_format = VULKEND_BLOCK_LINEAR;
        pass.rts[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
        pass.rts[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
        pass.rts[0].clear_color[0] = r;
        pass.rts[0].clear_color[1] = g;
        pass.rts[0].clear_color[2] = b;
        pass.rts[0].clear_color[3] = a;
        CHECK(vulkend_exec_graphics_batch(dev, &pass, 1u) == 0);
        vulkend_flush_pending(dev);
    };

    /* Render red to AS 1 and blue to AS 2 at the same guest VA */
    run_clear_pass(1u, 1.0f, 0.0f, 0.0f, 1.0f);
    run_clear_pass(2u, 0.0f, 0.0f, 1.0f, 1.0f);

    CHECK(mem.slabs[1][0] == 255u && mem.slabs[1][1] == 0u &&
          mem.slabs[1][2] == 0u && mem.slabs[1][3] == 255u);
    CHECK(mem.slabs[2][0] == 0u && mem.slabs[2][1] == 0u &&
          mem.slabs[2][2] == 255u && mem.slabs[2][3] == 255u);

    /* Full-AS unmap of AS 1 (guest_va=0, size=SIZE_MAX) must not disturb AS 2 */
    vulkend_notify_va_unmap(dev, 1u, 0ULL, SIZE_MAX);

    /* Re-render green into AS 2 to prove AS 2 is still intact */
    run_clear_pass(2u, 0.0f, 1.0f, 0.0f, 1.0f);
    CHECK(mem.slabs[2][0] == 0u && mem.slabs[2][1] == 255u &&
          mem.slabs[2][2] == 0u && mem.slabs[2][3] == 255u);

    /* AS 1 slab must still hold its old red value (untouched by AS 2) */
    CHECK(mem.slabs[1][0] == 255u && mem.slabs[1][1] == 0u &&
          mem.slabs[1][2] == 0u && mem.slabs[1][3] == 255u);

    vulkend_device_destroy(dev);
    std::printf("  [PASS] test_multi_as_graphics_isolation_and_clear_all\n");
}

}  // namespace

int main() {
    test_gpu_pt_clear_all();
    test_multi_as_graphics_isolation_and_clear_all();
    std::printf("test_vulkend_v132: PASS (2/2)\n");
    return 0;
}

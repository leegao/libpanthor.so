#include "vulkend/vulkend.h"
#include "vulkend/vulkend_mem.h"
#include "../src/runtime/vulkend_gpu_pt.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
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

struct MockPtAllocator {
    uint64_t next_bda = 0x0000700000000000ULL;
    std::vector<void *> live_allocs;

    vulkend::runtime::GpuPtBufferOps ops() {
        vulkend::runtime::GpuPtBufferOps o{};
        o.alloc_coherent_bda = [this](size_t bytes, vulkend::runtime::GpuPtBuffer *out) -> bool {
            void *ptr = nullptr;
            if (posix_memalign(&ptr, 4096u, bytes) != 0 || !ptr) return false;
            out->buf = reinterpret_cast<VkBuffer>(ptr);
            out->mem = reinterpret_cast<VkDeviceMemory>(ptr);
            out->mapped = ptr;
            out->bda = next_bda;
            out->size = bytes;
            next_bda += (static_cast<uint64_t>(bytes) + 0xFFFFULL) & ~0xFFFFULL;
            live_allocs.push_back(ptr);
            return true;
        };
        o.free_buffer = [this](vulkend::runtime::GpuPtBuffer *b) {
            if (!b || !b->mapped) return;
            for (auto it = live_allocs.begin(); it != live_allocs.end(); ++it) {
                if (*it == b->mapped) {
                    live_allocs.erase(it);
                    break;
                }
            }
            std::free(b->mapped);
            *b = vulkend::runtime::GpuPtBuffer{};
        };
        return o;
    }
};

void test_gpu_pt_unit_map_unmap_sparse_48bit() {
    MockPtAllocator alloc;
    auto ops = alloc.ops();

    vulkend::runtime::PersistentGpuScratchPage scratch;
    CHECK(scratch.init(ops));
    CHECK(scratch.valid());
    CHECK((scratch.bda() & 0xFFFULL) == 0ULL);

    const auto *scratch_bytes = static_cast<const uint8_t *>(scratch.mapped());
    for (size_t i = 0; i < vulkend::runtime::kGpuPtScratchBytes; ++i) {
        CHECK(scratch_bytes[i] == 0u);
    }

    vulkend::runtime::PersistentGpuPageTable pt;
    CHECK(pt.init(ops, scratch.bda()));
    CHECK(pt.initialized());
    CHECK(pt.l1_bda() != 0ULL);
    CHECK(pt.l1_slots() == vulkend::runtime::kGpuPtL1DefaultSlots);

    /* Unmapped VA and NULL VA must return scratch_page_bda + offset (never 0). */
    bool faulted = false;
    uint64_t bda = pt.translate_cpu(0ULL, VULKEND_ACCESS_READ, &faulted);
    CHECK(faulted);
    CHECK(bda == scratch.bda());

    bda = pt.translate_cpu(0x000012345678ULL, VULKEND_ACCESS_READ, &faulted);
    CHECK(faulted);
    CHECK(bda == scratch.bda() + 0x678ULL);

    /* Map 3 sparse 48-bit VA regions spanning > 64 GiB (4 distinct L2 leaves). */
    const uint64_t va0 = 0x0000000100000000ULL;
    const uint64_t bda0 = 0x0000500000000000ULL;
    const uint64_t va1 = 0x0000001004002000ULL;
    const uint64_t bda1 = 0x0000500010000000ULL;
    const uint64_t va2 = 0x0000AB00003FF000ULL; /* Crosses a 4 MiB L2 leaf boundary */
    const uint64_t bda2 = 0x0000500020000000ULL;

    uint32_t new_l2 = 0u;
    CHECK(pt.map_range(ops, va0, bda0, 16u * 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, &new_l2));
    CHECK(new_l2 == 1u);

    CHECK(pt.map_range(ops, va1, bda1, 8u * 4096u, VULKEND_ACCESS_READ, &new_l2));
    CHECK(new_l2 == 1u);

    /* 3 pages starting at 0x...3FF000 spans two 4 MiB regions (2 new L2 leaves). */
    CHECK(pt.map_range(ops, va2, bda2, 3u * 4096u, VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE, &new_l2));
    CHECK(new_l2 == 2u);

    auto st = pt.stats();
    CHECK(st.mapped_pages == 27u);
    CHECK(st.l2_leaves_allocated == 4u);
    CHECK(st.l2_chunks_allocated == 1u);

    /* Verify CPU shadow walk and direct GPU buffer walk match bit-for-bit. */
    uint64_t gpu_bda = 0ULL;
    bool gpu_faulted = false;
    bda = pt.translate_cpu(va0 + 0x3456ULL, VULKEND_ACCESS_WRITE, &faulted);
    CHECK(!faulted);
    CHECK(bda == bda0 + 0x3456ULL);
    CHECK(pt.verify_gpu_walk(va0 + 0x3456ULL, VULKEND_ACCESS_WRITE, &gpu_bda, &gpu_faulted));
    CHECK(!gpu_faulted);
    CHECK(gpu_bda == bda);

    /* Permission check: va1 is READ-only; WRITE must fault to scratch_page_bda. */
    bda = pt.translate_cpu(va1 + 0x123ULL, VULKEND_ACCESS_READ, &faulted);
    CHECK(!faulted);
    CHECK(bda == bda1 + 0x123ULL);
    bda = pt.translate_cpu(va1 + 0x123ULL, VULKEND_ACCESS_WRITE, &faulted);
    CHECK(faulted);
    CHECK(bda == scratch.bda() + 0x123ULL);
    CHECK(pt.verify_gpu_walk(va1 + 0x123ULL, VULKEND_ACCESS_WRITE, &gpu_bda, &gpu_faulted));
    CHECK(gpu_faulted);
    CHECK(gpu_bda == scratch.bda() + 0x123ULL);

    /* Cross-leaf contiguous run lookup for va2 (3 pages across 2 L2 leaves). */
    uint64_t run_bda = 0ULL;
    size_t run_bytes = 0u;
    CHECK(pt.lookup_contig_run(va2, va2 + 3u * 4096u,
                               VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE,
                               &run_bda, &run_bytes));
    CHECK(run_bda == bda2);
    CHECK(run_bytes == 3u * 4096u);

    /* Unmap middle pages of va0 and verify generation bump + scratch fallback. */
    const uint64_t gen_before = pt.stats().generation;
    const uint64_t cleared = pt.unmap_range(va0 + 4096ULL, 2u * 4096u);
    CHECK(cleared == 2u);
    CHECK(pt.stats().generation == gen_before + 1u);
    CHECK(pt.stats().mapped_pages == 25u);

    bda = pt.translate_cpu(va0 + 4096ULL + 0x88ULL, VULKEND_ACCESS_READ, &faulted);
    CHECK(faulted);
    CHECK(bda == scratch.bda() + 0x88ULL);
    CHECK(pt.verify_gpu_walk(va0 + 4096ULL + 0x88ULL, VULKEND_ACCESS_READ, &gpu_bda, &gpu_faulted));
    CHECK(gpu_faulted);
    CHECK(gpu_bda == scratch.bda() + 0x88ULL);

    /* Surviving neighbor page still translates cleanly. */
    bda = pt.translate_cpu(va0 + 3u * 4096ULL + 0x40ULL, VULKEND_ACCESS_READ, &faulted);
    CHECK(!faulted);
    CHECK(bda == bda0 + 3u * 4096ULL + 0x40ULL);

    pt.destroy(ops);
    scratch.destroy(ops);
    CHECK(alloc.live_allocs.empty());
    std::printf("[PASS] test_gpu_pt_unit_map_unmap_sparse_48bit\n");
}

struct SlabMmu {
    std::unordered_map<uint64_t, std::pair<void *, uint32_t>> pages;

    void map_pages(uint64_t guest_va, void *host_ptr, size_t size_bytes, uint32_t perms) {
        auto *base = static_cast<uint8_t *>(host_ptr);
        for (size_t off = 0; off < size_bytes; off += 4096u) {
            pages[(guest_va + off) >> 12] = {base + off, perms};
        }
    }

    static bool lookup(void *ctx, uint32_t /*as_nr*/, uint64_t vpn,
                       vulkend_page_info_t *out) {
        auto *self = static_cast<SlabMmu *>(ctx);
        auto it = self->pages.find(vpn);
        if (it == self->pages.end()) {
            out->valid = false;
            out->fault_level = 3;
            return false;
        }
        out->valid = true;
        out->host_ptr = it->second.first;
        out->phys_addr = vpn << 12;
        out->perm_flags = it->second.second;
        return true;
    }
};

static vulkend_config_t make_test_cfg(SlabMmu *mmu) {
    vulkend_config_t cfg{};
    cfg.gpu_arch = 11;
    cfg.gpu_id = 0xB8A20000u;
    cfg.mode = VULKEND_MODE_VULKAN_ONLY;
    cfg.mem_ops.lookup_page = SlabMmu::lookup;
    cfg.mem_ctx = mmu;
    return cfg;
}

void test_gpu_pt_device_guardrails_and_live_ssbo() {
    /* Default off check */
    unsetenv("VULKEND_PERSISTENT_GPU_PT");
    unsetenv("VULKEND_FAST_UMA_DESC");
    unsetenv("PANTHOR_STRICT_EMU");
    {
        SlabMmu mmu;
        vulkend_config_t cfg = make_test_cfg(&mmu);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        vulkend_gpu_pt_info_t info{};
        CHECK(vulkend_get_gpu_pt_info(dev, 0u, &info) == 0);
        CHECK(info.enabled == 0u);
        CHECK(info.scratch_page_bda == 0ULL);
        vulkend_device_destroy(dev);
    }

    /* Strict-emu guardrail disables VULKEND_PERSISTENT_GPU_PT */
    setenv("VULKEND_PERSISTENT_GPU_PT", "1", 1);
    setenv("PANTHOR_STRICT_EMU", "1", 1);
    {
        SlabMmu mmu;
        vulkend_config_t cfg = make_test_cfg(&mmu);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);
        vulkend_gpu_pt_info_t info{};
        CHECK(vulkend_get_gpu_pt_info(dev, 0u, &info) == 0);
        CHECK(info.enabled == 0u);
        vulkend_device_destroy(dev);
    }

    /* Opt-in via VULKEND_FAST_UMA_DESC=1 on live Lavapipe + UMA SSBO dispatch */
    unsetenv("VULKEND_PERSISTENT_GPU_PT");
    unsetenv("PANTHOR_STRICT_EMU");
    setenv("VULKEND_FAST_UMA_DESC", "1", 1);
    {
        SlabMmu mmu;
        vulkend_config_t cfg = make_test_cfg(&mmu);
        struct vulkend_device *dev = vulkend_device_create(&cfg);
        CHECK(dev != nullptr);

        vulkend_gpu_pt_info_t info{};
        CHECK(vulkend_get_gpu_pt_info(dev, 0u, &info) == 0);
        CHECK(info.enabled == 1u);
        CHECK(info.scratch_page_bda != 0ULL);
        CHECK((info.scratch_page_bda & 0xFFFULL) == 0ULL);

        /* Unmapped VA on an uninitialized AS must still return scratch_page_bda + off. */
        int faulted = 0;
        uint64_t unmapped_bda = vulkend_translate_gpu_pt(dev, 0u, 0x000010000123ULL,
                                                         VULKEND_ACCESS_READ, &faulted);
        CHECK(faulted == 1);
        CHECK(unmapped_bda == info.scratch_page_bda + 0x123ULL);

        /* Allocate a 1 MiB page-aligned slab and register it as UMA. */
        const size_t kSlabBytes = 1024u * 1024u;
        void *slab = mmap(nullptr, kSlabBytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(slab != MAP_FAILED);
        std::memset(slab, 0, kSlabBytes);

        int reg_rc = vulkend_register_phys_slab(dev, slab, kSlabBytes, 0x80000000ULL);
        if (reg_rc == 0) {
            auto *slab_u8 = static_cast<uint8_t *>(slab);
            const uint64_t in_va = 0x000010000000ULL;
            const uint64_t out_va = 0x000050400000ULL; /* > 1 GiB away -> separate L2 leaf */
            const uint64_t as1_va = 0x000010000000ULL; /* Same VA in AS 1 -> isolated PT */
            const uint64_t bin_va = 0x000020000000ULL;
            const uint64_t spd_va = 0x000020001000ULL;
            const uint64_t fau_va = 0x000020002000ULL;
            const uint64_t tbl_va = 0x000020003000ULL;
            const uint64_t srdt_va = 0x000020004000ULL;

            uint32_t *in_host = reinterpret_cast<uint32_t *>(slab_u8 + 0u * 4096u);
            uint32_t *out_host = reinterpret_cast<uint32_t *>(slab_u8 + 1u * 4096u);
            uint8_t *as1_host = slab_u8 + 2u * 4096u;
            uint8_t *bin_host = slab_u8 + 3u * 4096u;
            uint8_t *spd_host = slab_u8 + 4u * 4096u;
            uint32_t *fau_host = reinterpret_cast<uint32_t *>(slab_u8 + 5u * 4096u);
            uint8_t *tbl_host = slab_u8 + 6u * 4096u;
            uint8_t *srdt_host = slab_u8 + 7u * 4096u;

            for (uint32_t i = 0; i < 16u; ++i) {
                in_host[i] = 100u + i;
                out_host[i] = 0u;
            }

            const uint32_t rw = VULKEND_ACCESS_READ | VULKEND_ACCESS_WRITE;
            mmu.map_pages(in_va, in_host, 4096u, rw);
            mmu.map_pages(out_va, out_host, 4096u, rw);
            mmu.map_pages(bin_va, bin_host, 4096u, rw | VULKEND_ACCESS_EXEC);
            mmu.map_pages(spd_va, spd_host, 4096u, rw);
            mmu.map_pages(fau_va, fau_host, 4096u, rw);
            mmu.map_pages(tbl_va, tbl_host, 4096u, rw);
            mmu.map_pages(srdt_va, srdt_host, 4096u, rw);

            CHECK(vulkend_notify_va_map(dev, 0u, in_va, in_host, 4096u, rw) == 0);
            CHECK(vulkend_notify_va_map(dev, 0u, out_va, out_host, 4096u, rw) == 0);
            CHECK(vulkend_notify_va_map(dev, 1u, as1_va, as1_host, 4096u, VULKEND_ACCESS_READ) == 0);

            vulkend_gpu_pt_info_t as0_info{}, as1_info{};
            CHECK(vulkend_get_gpu_pt_info(dev, 0u, &as0_info) == 0);
            CHECK(vulkend_get_gpu_pt_info(dev, 1u, &as1_info) == 0);
            CHECK(as0_info.l1_bda != 0ULL);
            CHECK(as1_info.l1_bda != 0ULL);
            CHECK(as0_info.l1_bda != as1_info.l1_bda);
            CHECK(as0_info.mapped_pages == 2u);
            CHECK(as0_info.l2_leaves_allocated == 2u);
            CHECK(as1_info.mapped_pages == 1u);
            CHECK(as1_info.l2_leaves_allocated == 1u);

            int f0 = 0, f1 = 0;
            uint64_t bda_as0 = vulkend_translate_gpu_pt(dev, 0u, in_va + 0x10ULL, rw, &f0);
            uint64_t bda_as1 = vulkend_translate_gpu_pt(dev, 1u, as1_va + 0x10ULL, VULKEND_ACCESS_READ, &f1);
            CHECK(f0 == 0 && f1 == 0);
            CHECK(bda_as0 != bda_as1);
            CHECK(bda_as1 == bda_as0 + 2u * 4096ULL);

            /* Register SPIR-V override and build Valhall compute descriptors. */
            uint64_t valhall_add[2] = {0x0000000000000001ULL, (0xFULL << 59) | 1ULL};
            std::memcpy(bin_host, valhall_add, sizeof(valhall_add));
            uint64_t hash_add = vulkend_hash_code(valhall_add, sizeof(valhall_add));
            CHECK(vulkend_register_spirv_override(dev, hash_add, kSpvAddFau70,
                                                  sizeof(kSpvAddFau70) / sizeof(uint32_t)) == 0);

            uint32_t spd[8] = {};
            spd[0] = 8u | (1u << 4);
            spd[2] = static_cast<uint32_t>(bin_va);
            spd[3] = static_cast<uint32_t>(bin_va >> 32);
            std::memcpy(spd_host, spd, sizeof(spd));

            fau_host[70] = 7u;

            uint32_t bufs[16] = {};
            bufs[0] = 9u | (1u << 4); bufs[1] = 64u;
            bufs[2] = static_cast<uint32_t>(in_va); bufs[3] = static_cast<uint32_t>(in_va >> 32);
            bufs[8] = 9u | (1u << 4); bufs[9] = 64u;
            bufs[10] = static_cast<uint32_t>(out_va); bufs[11] = static_cast<uint32_t>(out_va >> 32);
            std::memcpy(tbl_host, bufs, sizeof(bufs));

            uint32_t srdt[4] = {};
            srdt[0] = static_cast<uint32_t>(tbl_va);
            srdt[1] = (static_cast<uint32_t>(tbl_va >> 32) & 0xFFFFFFu) | (1u << 24);
            srdt[2] = sizeof(bufs);
            std::memcpy(srdt_host, srdt, sizeof(srdt));

            uint32_t regs[96] = {};
            regs[32] = 16u; regs[33] = 1u; regs[34] = 1u;
            regs[40] = static_cast<uint32_t>(spd_va);
            regs[41] = static_cast<uint32_t>(spd_va >> 32);
            regs[44] = static_cast<uint32_t>(fau_va);
            regs[45] = static_cast<uint32_t>(fau_va >> 32);
            regs[46] = static_cast<uint32_t>(srdt_va);
            regs[47] = static_cast<uint32_t>(srdt_va >> 32);
            regs[48] = 128u;
            regs[49] = 1u;

            CHECK(vulkend_exec_cs_compute(dev, 0u, 0x04u, regs, 96u) == 0);
            CHECK(vulkend_flush_pending(dev) == 0);
            for (uint32_t i = 0; i < 16u; ++i) {
                CHECK(out_host[i] == 107u + i);
            }
            CHECK(vulkend_get_gpu_pt_info(dev, 0u, &as0_info) == 0);
            CHECK(as0_info.ssbo_hits >= 2u);

            /* Unmap out_va and verify subsequent translation faults to scratch_page_bda. */
            CHECK(vulkend_notify_va_unmap(dev, 0u, out_va, 4096u) == 0);
            int f_after = 0;
            uint64_t bda_after = vulkend_translate_gpu_pt(dev, 0u, out_va + 0x20ULL,
                                                          VULKEND_ACCESS_READ, &f_after);
            CHECK(f_after == 1);
            CHECK(bda_after == info.scratch_page_bda + 0x20ULL);

            CHECK(vulkend_get_gpu_pt_info(dev, 0u, &as0_info) == 0);
            CHECK(as0_info.mapped_pages == 1u);
        } else {
            std::printf("[INFO] UMA host slab import unsupported on this ICD (rc=%d); skipped live UMA map subtest\n",
                        reg_rc);
        }

        munmap(slab, kSlabBytes);
        vulkend_device_destroy(dev);
    }

    unsetenv("VULKEND_FAST_UMA_DESC");
    std::printf("[PASS] test_gpu_pt_device_guardrails_and_live_ssbo\n");
}

} // namespace

int main() {
    setenv("PANTHOR_MMU_MODE", "strict", 1);
    test_gpu_pt_unit_map_unmap_sparse_48bit();
    test_gpu_pt_device_guardrails_and_live_ssbo();
    std::printf("ALL v127 TESTS PASSED\n");
    return 0;
}

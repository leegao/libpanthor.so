/* SPDX-License-Identifier: MIT */
#include "spv_legalize_pass.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint16_t kOpConstantTrue = 41u;
constexpr uint16_t kOpConstantComposite = 44u;
constexpr uint16_t kOpSpecConstantTrue = 48u;
constexpr uint16_t kOpSpecConstantComposite = 51u;
constexpr uint16_t kOpFunction = 54u;

inline uint32_t op_word(uint16_t op, uint16_t wc) {
    return (static_cast<uint32_t>(wc) << 16) | static_cast<uint32_t>(op);
}

std::vector<uint32_t> make_header(uint32_t bound) {
    return {kSpirvMagic, 0x00010300u, 0u, bound, 0u};
}

}  // namespace

int main() {
    /* Direct DXVK pattern: OpConstantComposite %v4bool %t0_bound x4 -> promoted to OpSpecConstantComposite. */
    {
        auto spv = make_header(16u);
        spv.push_back(op_word(kOpSpecConstantTrue, 3u));
        spv.push_back(2u); /* bool type */
        spv.push_back(5u); /* %t0_bound */

        const size_t comp_off = spv.size();
        spv.push_back(op_word(kOpConstantComposite, 7u));
        spv.push_back(3u); /* v4bool type */
        spv.push_back(6u); /* result */
        spv.push_back(5u);
        spv.push_back(5u);
        spv.push_back(5u);
        spv.push_back(5u);

        spv.push_back(op_word(kOpFunction, 5u));
        spv.push_back(1u);
        spv.push_back(7u);
        spv.push_back(0u);
        spv.push_back(4u);

        std::vector<uint32_t> out;
        auto lr = spv_legalize::legalize_spec_const_composites(spv.data(), spv.size(), out);
        CHECK(lr.modified);
        CHECK(lr.promoted_composites == 1u);
        CHECK(out.size() == spv.size());
        CHECK((out[comp_off] & 0xFFFFu) == kOpSpecConstantComposite);
        CHECK((out[comp_off] >> 16) == 7u);
        for (size_t i = 0; i < spv.size(); ++i) {
            if (i != comp_off) CHECK(out[i] == spv[i]);
        }
    }

    /* Transitive chain: OpConstantComposite #2 references promoted OpConstantComposite #1. */
    {
        auto spv = make_header(16u);
        spv.push_back(op_word(kOpSpecConstantTrue, 3u));
        spv.push_back(2u);
        spv.push_back(5u);

        const size_t c1_off = spv.size();
        spv.push_back(op_word(kOpConstantComposite, 5u));
        spv.push_back(3u);
        spv.push_back(6u);
        spv.push_back(5u);
        spv.push_back(5u);

        const size_t c2_off = spv.size();
        spv.push_back(op_word(kOpConstantComposite, 5u));
        spv.push_back(4u);
        spv.push_back(7u);
        spv.push_back(6u);
        spv.push_back(6u);

        std::vector<uint32_t> out;
        auto lr = spv_legalize::legalize_spec_const_composites(spv.data(), spv.size(), out);
        CHECK(lr.modified);
        CHECK(lr.promoted_composites == 2u);
        CHECK((out[c1_off] & 0xFFFFu) == kOpSpecConstantComposite);
        CHECK((out[c2_off] & 0xFFFFu) == kOpSpecConstantComposite);
    }

    /* Pure non-spec OpConstantComposite -> zero-copy no-op. */
    {
        auto spv = make_header(16u);
        spv.push_back(op_word(kOpConstantTrue, 3u));
        spv.push_back(2u);
        spv.push_back(5u);
        spv.push_back(op_word(kOpConstantComposite, 5u));
        spv.push_back(3u);
        spv.push_back(6u);
        spv.push_back(5u);
        spv.push_back(5u);

        std::vector<uint32_t> out;
        auto lr = spv_legalize::legalize_spec_const_composites(spv.data(), spv.size(), out);
        CHECK(!lr.modified);
        CHECK(lr.promoted_composites == 0u);
        CHECK(out.empty());
    }

    /* Invalid / truncated / non-SPIR-V buffers -> safe no-op. */
    {
        uint32_t bad[4] = {0xDEADBEEFu, 0u, 0u, 0u};
        std::vector<uint32_t> out;
        CHECK(!spv_legalize::legalize_spec_const_composites(bad, 4u, out).modified);
        CHECK(!spv_legalize::legalize_spec_const_composites(nullptr, 0u, out).modified);
    }

    std::printf("ALL test_spv_legalize_layer PASSED\n");
    return 0;
}

#include "nterp/nterp_control_flow.h"
#include "nterp/nterp_mem.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);\
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

static void test_divergent_diamond_and_nested_cfg() {
    using namespace nterp;
    NterpWarpState w{};
    w.init(10, 16);
    NterpReconvStack stack{};

    // Program layout (8-byte PCs):
    //   0x00: BRANCHZ (even lanes -> 0x18 else-block, odd lanes -> 0x08 then-block), reconv=0x28
    //   0x08: (odd lanes) r1 = lane * 10; nested BRANCHZ (lane < 8 -> 0x10, else reconv=0x18)
    //   0x10: (odd lanes < 8) r1 += 100; JUMP -> 0x28
    //   0x18: (even lanes) r1 = lane * 2 + 1; JUMP -> 0x28
    //   0x28: reconv -> r2 = r1 + 1; END
    uint32_t cond_even[kNterpMaxLanes] = {};
    for (uint8_t i = 0; i < 16; ++i) {
        w.gpr[i][0] = i;
        cond_even[i] = (i & 1u); // 0 for even (taken -> 0x18), 1 for odd (fallthrough -> 0x08)
    }

    w.pc = 0x00;
    CHECK(nterp_exec_branch(w, stack, NterpBranchMode::BRANCHZ, 3, 0x28, cond_even) == NterpCfStatus::CONTINUE);
    CHECK(w.pc == 0x08);
    CHECK(w.active_mask == 0xAAAAu); // odd lanes

    // Odd lanes execute then-block with nested branch
    uint32_t cond_hi[kNterpMaxLanes] = {};
    for (uint8_t i = 0; i < 16; ++i) {
        if (w.active_mask & (1u << i)) {
            w.gpr[i][1] = i * 10u;
            cond_hi[i] = (i < 8) ? 0u : 1u; // odd < 8 take -> 0x10
        }
    }
    CHECK(nterp_exec_branch(w, stack, NterpBranchMode::BRANCHZ, 1, 0x18, cond_hi) == NterpCfStatus::CONTINUE);
    // Fallthrough: odd >= 8 (lanes 9,11,13,15) at PC 0x10? Wait: offset=1 from 0x08 -> target 0x10 == fallthrough!
    // Use explicit distinct PCs for nested test below; here verify diamond first.
    w.init(10, 16);
    stack.reset();
    w.pc = 0x00;
    CHECK(nterp_exec_branch(w, stack, NterpBranchMode::BRANCHZ, 3, 0x28, cond_even) == NterpCfStatus::CONTINUE);
    CHECK(w.pc == 0x08 && w.active_mask == 0xAAAAu);

    // Nested divergent branch inside odd-lane then-block:
    //   0x08: BRANCHZ +2 (-> 0x18) with reconv 0x20; fallthrough 0x10 (odd >= 8)
    CHECK(nterp_exec_branch(w, stack, NterpBranchMode::BRANCHZ, 2, 0x20, cond_hi) == NterpCfStatus::CONTINUE);
    CHECK(w.pc == 0x10 && w.active_mask == 0xAA00u); // odd >= 8
    for (uint8_t i = 0; i < 16; ++i) if (w.active_mask & (1u << i)) w.gpr[i][1] = i * 10u + 1u;
    CHECK(nterp_exec_jump(w, 2) == NterpCfStatus::CONTINUE); // 0x10 -> 0x20
    CHECK(nterp_check_reconverge(w, stack));
    CHECK(w.pc == 0x18 && w.active_mask == 0x00AAu); // odd < 8
    for (uint8_t i = 0; i < 16; ++i) if (w.active_mask & (1u << i)) w.gpr[i][1] = i * 10u + 100u;
    w.pc = 0x20;
    CHECK(nterp_check_reconverge(w, stack));
    CHECK(w.pc == 0x20 && w.active_mask == 0xAAAAu); // all odd lanes merged

    // Odd lanes jump to outer reconv 0x28 -> triggers deferred even-lane else-block at 0x18
    CHECK(nterp_exec_jump(w, 1) == NterpCfStatus::CONTINUE); // 0x20 -> 0x28
    CHECK(nterp_check_reconverge(w, stack));
    CHECK(w.pc == 0x18 && w.active_mask == 0x5555u); // even lanes
    for (uint8_t i = 0; i < 16; ++i) if (w.active_mask & (1u << i)) w.gpr[i][1] = i * 2u + 5u;
    CHECK(nterp_exec_jump(w, 2) == NterpCfStatus::CONTINUE); // 0x18 -> 0x28
    CHECK(nterp_check_reconverge(w, stack));
    CHECK(w.pc == 0x28 && w.active_mask == 0xFFFFu && stack.empty());

    for (uint8_t i = 0; i < 16; ++i) {
        uint32_t exp = ((i & 1u) == 0) ? (i * 2u + 5u)
                                       : ((i < 8) ? (i * 10u + 100u) : (i * 10u + 1u));
        CHECK(w.gpr[i][1] == exp);
    }
    std::printf("  [OK] Nested divergent if/else reconvergence stack verified across all 16 lanes\n");
}

static void test_divergent_loop_and_branch_modes() {
    using namespace nterp;
    NterpWarpState w{};
    w.init(10, 16);
    NterpReconvStack stack{};

    // Each lane i sums 1..(i+1) using a divergent back-edge loop:
    //   0x00: r0 = counter (starts at i+1), r1 = sum (0)
    //   loop body at 0x08: r1 += r0; r0 -= 1; BRANCHNZ -0 (back to 0x08 if r0 != 0), reconv=0x10
    for (uint8_t i = 0; i < 16; ++i) {
        w.gpr[i][0] = i + 1u;
        w.gpr[i][1] = 0u;
    }
    w.pc = 0x08;
    uint32_t iters = 0;
    while (w.pc != 0x10 || !stack.empty()) {
        nterp_check_reconverge(w, stack);
        if (w.pc == 0x10 && stack.empty()) break;
        CHECK(w.pc == 0x08);
        uint32_t cond[kNterpMaxLanes] = {};
        for (uint8_t i = 0; i < 16; ++i) {
            if (w.active_mask & (1u << i)) {
                w.gpr[i][1] += w.gpr[i][0];
                w.gpr[i][0] -= 1u;
                cond[i] = w.gpr[i][0];
            }
        }
        CHECK(nterp_exec_branch(w, stack, NterpBranchMode::BRANCHNZ, 0, 0x10, cond) == NterpCfStatus::CONTINUE);
        CHECK(++iters < 64u);
    }
    CHECK(w.active_mask == 0xFFFFu);
    for (uint8_t i = 0; i < 16; ++i) {
        uint32_t n = i + 1u;
        CHECK(w.gpr[i][1] == n * (n + 1u) / 2u);
    }

    // BRANCH.and / BRANCH.or uniform reduction + JUMP_EX alignment fault
    uint32_t mixed[kNterpMaxLanes] = {};
    mixed[0] = 1;
    w.pc = 0x100;
    CHECK(nterp_exec_branch(w, stack, NterpBranchMode::BRANCH_AND, 4, 0, mixed) == NterpCfStatus::CONTINUE);
    CHECK(w.pc == 0x108); // not all true -> fallthrough
    CHECK(nterp_exec_branch(w, stack, NterpBranchMode::BRANCH_OR, 4, 0, mixed) == NterpCfStatus::CONTINUE);
    CHECK(w.pc == 0x128); // at least one true -> taken

    NterpFault f = NTERP_FAULT_NONE;
    CHECK(nterp_exec_jump_ex(w, 0x200, &f) == NterpCfStatus::CONTINUE && w.pc == 0x200 && f == NTERP_FAULT_NONE);
    CHECK(nterp_exec_jump_ex(w, 0x204, &f) == NterpCfStatus::FAULT && f == NTERP_FAULT_INSTR_INVALID_PC);
    CHECK(nterp_exec_kaboom(&f) == NterpCfStatus::FAULT && f == NTERP_FAULT_KABOOM);

    std::printf("  [OK] Divergent loop, BRANCH.and/or, JUMP_EX alignment fault, and KABOOM verified\n");
}

static void test_quad_discard_helper_lanes_clper_and_wmask() {
    using namespace nterp;
    NterpWarpState w{};
    w.init(10, 16);

    // Discard lanes 1, 2, 3 in Quad 0 (lane 0 stays live -> 1,2,3 become helper lanes!)
    // Discard all 4 lanes in Quad 1 (lanes 4,5,6,7 -> entire Quad 1 retired from active_mask!)
    uint32_t kill = (1u << 1) | (1u << 2) | (1u << 3) | (0xFu << 4);
    CHECK(nterp_exec_discard(w, kill) == NterpCfStatus::CONTINUE);

    // Quad 0 must still have all 4 bits set in active_mask; Quad 1 must be 0 in active_mask
    CHECK((w.active_mask & 0x000Fu) == 0x000Fu);
    CHECK((w.active_mask & 0x00F0u) == 0x0000u);
    CHECK(nterp_non_helper_mask(w) == 0xFF01u); // lane 0 + quads 2 & 3

    // CLPER XOR 1 (dFdx) and XOR 2 (dFdy) on Quad 0 must still read helper lanes 1 & 2!
    uint32_t vals[kNterpMaxLanes] = {};
    uint32_t xor1[kNterpMaxLanes] = {};
    uint32_t xor2[kNterpMaxLanes] = {};
    uint32_t or_v[kNterpMaxLanes] = {};
    for (uint8_t i = 0; i < 16; ++i) {
        vals[i] = 100u + i;
        xor1[i] = 1u;
        xor2[i] = 2u;
        or_v[i] = 0x1000u;
    }
    nterp_exec_clper(w, 5, NterpClperMode::XOR, vals, xor1);
    CHECK(w.gpr[0][5] == 101u); // lane 0 reads helper lane 1
    nterp_exec_clper(w, 6, NterpClperMode::XOR, vals, xor2, or_v);
    CHECK(w.gpr[0][6] == (102u | 0x1000u)); // CLPER_OR reads helper lane 2 | 0x1000

    // WMASK ballot on 16-lane warp (with and without helper exclusion)
    uint32_t all_true[kNterpMaxLanes];
    for (uint8_t i = 0; i < 32; ++i) all_true[i] = 1u;
    uint32_t ballot_inc = nterp_exec_wmask(w, 7, all_true, false);
    uint32_t ballot_exc = nterp_exec_wmask(w, 8, all_true, true);
    CHECK(ballot_inc == 0xFF0Fu && w.gpr[0][7] == 0xFF0Fu);
    CHECK(ballot_exc == 0xFF01u && w.gpr[0][8] == 0xFF01u);

    // 32-lane Valhall v14 WMASK ballot
    NterpWarpState w32{};
    w32.init(14, 32);
    uint32_t alt[kNterpMaxLanes] = {};
    for (uint8_t i = 0; i < 32; ++i) alt[i] = (i & 1u);
    CHECK(nterp_exec_wmask(w32, 2, alt, false) == 0xAAAAAAAAu);
    CHECK(w32.gpr[31][2] == 0xAAAAAAAAu);

    std::printf("  [OK] 2x2 quad helper-lane DISCARD, CLPER/CLPER_OR dFdx/dFdy, and 16/32-lane WMASK verified\n");
}

static void test_multi_warp_workgroup_barrier() {
    using namespace nterp;
    constexpr uint32_t kNumWarps = 4;
    NterpWarpState warps[kNumWarps]{};
    NterpReconvStack stacks[kNumWarps]{};
    uint32_t shared_wls[kNumWarps] = {};

    for (uint32_t i = 0; i < kNumWarps; ++i) {
        warps[i].init(10, 16);
        warps[i].pc = 0x00;
    }

    NterpWorkgroup wg{};
    wg.init(kNumWarps, warps, stacks);

    // Program per warp:
    //   PC 0x00: write (warp_idx + 1) * 100 into shared_wls[warp_idx]; advance PC -> 0x08
    //   PC 0x08: BARRIER (advance PC -> 0x10 and return BARRIER_WAIT)
    //   PC 0x10: sum all shared_wls[0..3] into r0; END
    NterpFault res = wg.run([&](uint32_t wi, NterpWarpState& w, NterpReconvStack&, NterpFault*) -> NterpCfStatus {
        if (w.pc == 0x00) {
            shared_wls[wi] = (wi + 1u) * 100u;
            w.pc = 0x08;
            return NterpCfStatus::CONTINUE;
        }
        if (w.pc == 0x08) {
            w.pc = 0x10;
            return NterpCfStatus::BARRIER_WAIT;
        }
        if (w.pc == 0x10) {
            uint32_t sum = 0;
            for (uint32_t k = 0; k < kNumWarps; ++k) sum += shared_wls[k];
            for (uint8_t lane = 0; lane < w.num_lanes; ++lane) w.gpr[lane][0] = sum;
            return nterp_exec_end(w);
        }
        return NterpCfStatus::FAULT;
    });

    CHECK(res == NTERP_FAULT_NONE);
    CHECK(wg.barrier_epochs == 1u);
    for (uint32_t i = 0; i < kNumWarps; ++i) {
        CHECK(warps[i].gpr[0][0] == 1000u); // 100 + 200 + 300 + 400
    }
    std::printf("  [OK] Cooperative 4-warp workgroup BARRIER + WLS visibility verified (epochs=%u)\n",
                wg.barrier_epochs);
}


static void test_min_pc_waterfall_loop() {
    using namespace nterp;
    NterpWarpState w{};
    w.init(11, 16);
    NterpReconvStack stack{};

    // Simulate PanVK subgroup waterfall loop (reconv_pc=0 -> min-PC SIMT mode):
    //   0x290: peel lowest active lane (c = lsb(active_mask))
    //   0x2e8: BRANCHZ (lane != c ? 0 : 1) +2 (-> 0x2f8)
    //   0x2f0: JUMP +2 (-> 0x300, exit loop for peeled lane)
    //   0x2f8: JUMP -13 (-> 0x290, back-edge for remaining lanes)
    //   0x300: reconvergence post-dominator
    uint32_t peeled_order[16] = {};
    uint32_t peeled_count = 0;
    w.pc = 0x290;
    uint32_t iters = 0;
    while (w.pc != 0x300 || !stack.empty()) {
        nterp_check_reconverge(w, stack);
        if (w.pc == 0x300 && stack.empty()) break;
        if (w.pc == 0x290) {
            uint32_t lowest = static_cast<uint32_t>(__builtin_ctz(w.active_mask));
            uint32_t cond[kNterpMaxLanes] = {};
            for (uint8_t l = 0; l < 16; ++l) {
                if (w.active_mask & (1u << l)) {
                    cond[l] = (l == lowest) ? 1u : 0u; // non-lowest takes branch to 0x2f8
                }
            }
            w.pc = 0x2e8;
            CHECK(nterp_exec_branch(w, stack, NterpBranchMode::BRANCHZ, 2, 0, cond) == NterpCfStatus::CONTINUE);
        } else if (w.pc == 0x2f0) {
            CHECK((w.active_mask & (w.active_mask - 1u)) == 0u);
            peeled_order[peeled_count++] = static_cast<uint32_t>(__builtin_ctz(w.active_mask));
            CHECK(nterp_exec_jump(w, 2) == NterpCfStatus::CONTINUE); // 0x2f0 -> 0x300
        } else if (w.pc == 0x2f8) {
            CHECK(nterp_exec_jump(w, -13) == NterpCfStatus::CONTINUE); // 0x2f8 -> 0x290
        } else {
            CHECK(false && "unexpected PC in waterfall loop");
        }
        CHECK(++iters < 128u);
    }
    CHECK(w.pc == 0x300 && w.active_mask == 0xFFFFu && stack.empty());
    CHECK(peeled_count == 16u);
    for (uint32_t i = 0; i < 16u; ++i) CHECK(peeled_order[i] == i);
    std::printf("  [OK] Min-PC SIMT waterfall loop reconvergence verified across all 16 lanes\n");
}

int main() {
    test_divergent_diamond_and_nested_cfg();
    test_divergent_loop_and_branch_modes();
    test_min_pc_waterfall_loop();
    test_quad_discard_helper_lanes_clper_and_wmask();
    test_multi_warp_workgroup_barrier();
    std::printf("[PASS] test_nterp_control_flow\n");
    return 0;
}

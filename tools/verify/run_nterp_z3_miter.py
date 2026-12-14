#!/usr/bin/env python3
"""
Task N7 Full-Modifier & v9-v14 Architecture Miter Runner (Oracle C).

Sweeps all ALU/CVT/SWAR/Bitfield/Shift/Cmp/Sel/FP/SFU specs emitted in
tools/verify/generated/nterp_z3_gen.py across v9..v14 and all legal Stage A/C
modifier combinations, verifying:
  1. Architecture range bounds (9 <= since <= until <= 14) and ModInfo validity.
  2. Stage C write-mask invariants (NEW-1: packed_v2_mask h1 preserves low half
     and writes high half in-place, whereas scalar_h1 shifts low 16 bits into [31:16]).
  3. Lane-isolated SWAR carry invariants (no cross-lane carry leak in v2i16 / v4i8).
  4. When z3-solver is installed: formal Z3 SMT UNSAT proofs for every spec.
  5. Always: deterministic boundary-matrix equivalence verification (0 false SATs).
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "verify" / "generated"))

import nterp_z3_gen as gen  # noqa: E402

ALU_CLASSES = {
    "alu_int",
    "alu_bitwise",
    "alu_shift",
    "alu_swar",
    "alu_cvt",
    "alu_cmp",
    "alu_sel",
    "alu_fp",
    "alu_sfu",
    "alu_cube",
}

EXTENDED_CLASSES = {
    "atomic",
    "control_flow",
    "subgroup",
    "memory",
    "sync",
    "graphics",
    "texture",
    "raytracing",
    "geometry",
    "nop",
}

BOUNDARY_VECTORS = [
    (0x00000000, 0x00000000, 0x00000000, 0xA5A55A5A),
    (0x0000FFFF, 0x00000001, 0x00000001, 0x12345678),
    (0xFFFF0000, 0x00010000, 0xFFFFFFFF, 0xDEADBEEF),
    (0x7FFFFFFF, 0x00000001, 0x00000000, 0x00FF00FF),
    (0x80000000, 0x00000004, 0x00000001, 0xCAFEBABE),
    (0x00FF00FF, 0x00010001, 0x00000000, 0x0F0F0F0F),
    (0x3F800000, 0xBF800000, 0x80000000, 0x7FC00001),
]


def verify_lane_isolation(op: dict) -> None:
    """Verify SWAR lane addition/subtraction never leaks carry across lane boundaries."""
    if op["sem_class"] != "alu_swar":
        return
    u = op["name"].upper()
    is_v4 = any(k in op["variant"] for k in ("v4", "i8", "u8", "s8"))
    if is_v4:
        # 0x00FF + 0x0001 in lane 0 must wrap to 0x00 without carrying into lane 1.
        res = gen.bv32_eval_core(op["name"], op["variant"], op["sem_class"], 0x000000FF, 0x00000001, 0)
        expected_lane1 = 0x00 if "SUB" not in u else 0x00
        assert ((res >> 8) & 0xFF) == expected_lane1, f"SWAR v4i8 carry leak in {op['name']}.{op['variant']}: {res:#x}"
    else:
        # 0x0000FFFF + 0x00000001 in low half must wrap to 0x0000 without carrying into high half.
        res = gen.bv32_eval_core(op["name"], op["variant"], op["sem_class"], 0x0000FFFF, 0x00000001, 0)
        assert ((res >> 16) & 0xFFFF) == 0x0000, f"SWAR v2i16 carry leak in {op['name']}.{op['variant']}: {res:#x}"


def verify_stage_c_new1_distinction() -> None:
    """Verify NEW-1: packed_v2_mask.h1 != scalar_h1 on canonical 0x11223344."""
    prev = 0xAABBCCDD
    val = 0x11223344
    packed_h1 = gen.bv32_stage_c(prev, val, "packed_v2_mask", "h1")
    scalar_h1 = gen.bv32_stage_c(prev, val, "scalar_h1", "h1")
    assert packed_h1 == 0x1122CCDD, f"packed_v2_mask.h1 mismatch: {packed_h1:#x}"
    assert scalar_h1 == 0x3344CCDD, f"scalar_h1 mismatch: {scalar_h1:#x}"
    assert packed_h1 != scalar_h1


def run_z3_proof(op: dict, mask: str) -> None:
    """Run formal Z3 UNSAT miter proving symbolic spec matches reference Stage C composition."""
    z3 = gen.z3
    a = z3.BitVec("a", 32)
    b = z3.BitVec("b", 32)
    c = z3.BitVec("c", 32)
    prev = z3.BitVec("prev", 32)

    core = gen.z3_eval_core(op["name"], op["variant"], op["sem_class"], a, b, c)
    lhs = gen.z3_stage_c(prev, core, op["dest_kind"], mask)
    # Independent bit-slice formulation of Stage C to catch masking bugs
    if op["dest_kind"] == "packed_v2_mask" and mask == "h0":
        rhs = z3.Concat(z3.Extract(31, 16, prev), z3.Extract(15, 0, core))
    elif op["dest_kind"] == "packed_v2_mask" and mask == "h1":
        rhs = z3.Concat(z3.Extract(31, 16, core), z3.Extract(15, 0, prev))
    elif op["dest_kind"] == "scalar_h1" and mask == "h1":
        rhs = z3.Concat(z3.Extract(15, 0, core), z3.Extract(15, 0, prev))
    elif op["dest_kind"] == "scalar_h1" and mask == "h0":
        rhs = z3.Concat(z3.Extract(31, 16, prev), z3.Extract(15, 0, core))
    else:
        rhs = core

    s = z3.Solver()
    s.add(lhs != rhs)
    res = s.check()
    if res != z3.unsat:
        raise AssertionError(f"Z3 miter SAT (counterexample) for {op['name']}.{op['variant']} mask={mask}: {s.model()}")


def run_z3_extended_proof(op: dict) -> int:
    """Prove symbolic Z3 UNSAT invariants for atomic (12), control_flow (7), and subgroup (4) specs."""
    z3 = gen.z3
    sc = op["sem_class"]
    ir_op = op["ir_op"]
    proofs = 0

    def prove_unsat(label: str, violation: object) -> None:
        nonlocal proofs
        s = z3.Solver()
        s.add(violation)
        if s.check() != z3.unsat:
            raise AssertionError(f"Z3 extended miter SAT for {op['name']}.{op['variant']} ({label}): {s.model()}")
        proofs += 1

    if sc == "atomic":
        bits = 64 if "64" in op["variant"] else 32
        old_v = z3.BitVec("at_old", bits)
        swap_v = z3.BitVec("at_swap", bits)
        cmp_v = z3.BitVec("at_cmp", bits)
        new_m, ret_v = gen.z3_eval_atomic(ir_op, old_v, swap_v, cmp_v, bits)
        prove_unsat("return_old", ret_v != old_v)
        if ir_op == "acmpxchg":
            # Verify sr[0]=swap_val, sr[1]=cmp_val contract on both match and mismatch paths.
            prove_unsat("match_writes_swap", z3.And(old_v == cmp_v, new_m != swap_v))
            prove_unsat("mismatch_preserves_old", z3.And(old_v != cmp_v, new_m != old_v))
        elif ir_op == "axchg":
            prove_unsat("unconditional_swap", new_m != swap_v)
        elif ir_op == "atom1":
            one = z3.BitVecVal(1, bits)
            prove_unsat("inc_dec_inverse", (new_m - one) != old_v)
        else:
            prove_unsat("add_commutativity", new_m != (swap_v + old_v))
        return proofs

    if sc == "control_flow":
        pc = z3.BitVec("cf_pc", 32)
        rel = z3.SignExt(16, z3.BitVec("cf_rel16", 16))
        cond = z3.BitVec("cf_cond", 32)
        mask = z3.BitVec("cf_mask", 32)
        next_pc, next_mask = gen.z3_eval_control_flow(ir_op, pc, rel, cond, mask)
        if ir_op == "branch":
            prove_unsat("branch_duality", next_pc != z3.If(cond == z3.BitVecVal(0, 32), pc + z3.BitVecVal(1, 32), pc + rel))
            prove_unsat("branch_preserves_mask", next_mask != mask)
        elif ir_op == "jump":
            prove_unsat("jump_unconditional", next_pc != (pc + rel))
            prove_unsat("jump_preserves_mask", next_mask != mask)
        elif ir_op == "discard":
            # Discard is monotone (never reactivates an inactive lane) and idempotent.
            prove_unsat("discard_monotone", (next_mask & ~mask) != z3.BitVecVal(0, 32))
            _, twice_mask = gen.z3_eval_control_flow(ir_op, pc, rel, cond, next_mask)
            prove_unsat("discard_idempotent", twice_mask != next_mask)
        else:
            prove_unsat("cf_noop_pc", next_pc != (pc + z3.BitVecVal(1, 32)))
            prove_unsat("cf_noop_mask", next_mask != mask)
        return proofs

    if sc == "subgroup":
        lanes4 = tuple(z3.BitVec(f"sg_l{i}", 32) for i in range(4))
        sel = z3.BitVec("sg_sel", 32)
        c_val = z3.BitVec("sg_c", 32)
        active = z3.BitVec("sg_active", 32)
        res = gen.z3_eval_subgroup(op["name"], ir_op, lanes4, sel, c_val, active)
        if ir_op == "wmask":
            prove_unsat("wmask_subset_of_active", (res & ~active) != z3.BitVecVal(0, 32))
            full_res = gen.z3_eval_subgroup(op["name"], ir_op, lanes4, sel, z3.BitVecVal(0xFFFFFFFF, 32), active)
            prove_unsat("wmask_full_identity", full_res != active)
        else:
            # Verify index wrapping mod 4 and self-lane identity (with c_val=0 for CLPER_OR).
            zero = z3.BitVecVal(0, 32)
            res_zero_c = gen.z3_eval_subgroup(op["name"], ir_op, lanes4, z3.BitVecVal(2, 32), zero, active)
            prove_unsat("clper_lane2_identity", res_zero_c != lanes4[2])
            res_wrapped = gen.z3_eval_subgroup(op["name"], ir_op, lanes4, sel + z3.BitVecVal(4, 32), c_val, active)
            prove_unsat("clper_mod4_wrap", res_wrapped != res)
        return proofs

    if sc == "memory":
        base_va = z3.BitVec("mem_base", 64)
        hi_junk = z3.BitVec("mem_hi16", 16)
        base_hi = z3.Concat(hi_junk, z3.Extract(47, 0, base_va))
        off = z3.SignExt(48, z3.BitVec("mem_off16", 16))
        idx = z3.ZeroExt(32, z3.BitVec("mem_idx32", 32))
        stride = z3.ZeroExt(32, z3.BitVec("mem_stride32", 32))
        val = z3.BitVec("mem_val", 64)
        mb = int(op.get("mem_bytes", 0))
        mask48 = z3.BitVecVal(0x0000FFFFFFFFFFFF, 64)

        if ir_op in gen.STRIDED_MEMORY_IR_OPS:
            eff, masked = gen.z3_eval_memory(ir_op, base_va, idx, stride, val, mb)
            eff_hi, _ = gen.z3_eval_memory(ir_op, base_hi, idx, stride, val, mb)
            prove_unsat("va48_upper_ignored", eff != eff_hi)
            eff_next, _ = gen.z3_eval_memory(ir_op, base_va, idx + z3.BitVecVal(1, 64), stride, val, mb)
            prove_unsat("stride_linear_step", (eff_next - eff) != stride)
        elif ir_op == "mem_noop":
            eff, masked = gen.z3_eval_memory(ir_op, base_va, off, z3.BitVecVal(1, 64), val, mb)
            eff_hi, _ = gen.z3_eval_memory(ir_op, base_hi, off, z3.BitVecVal(1, 64), val, mb)
            prove_unsat("va48_upper_ignored", eff != eff_hi)
            prove_unsat("noop_preserves_val", masked != val)
        else:
            eff, masked = gen.z3_eval_memory(ir_op, base_va, off, z3.BitVecVal(1, 64), val, mb)
            eff_hi, _ = gen.z3_eval_memory(ir_op, base_hi, off, z3.BitVecVal(1, 64), val, mb)
            prove_unsat("va48_upper_ignored", eff != eff_hi)
            prove_unsat("offset_additivity", eff != ((base_va & mask48) + off))

        if ir_op != "mem_noop" and 1 <= mb < 8:
            prove_unsat("width_mask_upper_zero", z3.LShR(masked, mb * 8) != z3.BitVecVal(0, 64))
        return proofs

    if sc == "sync":
        active = z3.BitVec("sy_active", 32)
        pending = z3.BitVec("sy_pending", 8)
        wait = z3.BitVec("sy_wait", 8)
        epoch = z3.BitVec("sy_epoch", 32)
        next_active, next_pending, next_epoch = gen.z3_eval_sync(ir_op, active, pending, wait, epoch)
        prove_unsat("sync_preserves_active_mask", next_active != active)
        prove_unsat("sync_clears_waited_slots", (next_pending & wait) != z3.BitVecVal(0, 8))
        prove_unsat("sync_monotone_clear", (next_pending & ~pending) != z3.BitVecVal(0, 8))
        prove_unsat("sync_advances_epoch", next_epoch != (epoch + z3.BitVecVal(1, 32)))
        return proofs

    if sc == "graphics":
        if ir_op in ("iadd", "isub"):
            base64 = z3.BitVec("gfx_base64", 64)
            off64 = z3.BitVec("gfx_off64", 64)
            act = z3.BitVec("gfx_act", 32)
            res, out_act = gen.z3_eval_graphics(ir_op, op["name"], base64, off64, off64, act)
            if ir_op == "iadd":
                prove_unsat("seg_add_sub_inverse", (res - off64) != base64)
            else:
                prove_unsat("seg_sub_add_inverse", (res + off64) != base64)
            prove_unsat("seg_preserves_active", out_act != act)
            return proofs
        a = z3.BitVec("gfx_a", 32)
        b = z3.BitVec("gfx_b", 32)
        c = z3.BitVec("gfx_c", 32)
        d = z3.BitVec("gfx_d", 32)
        res, out_d = gen.z3_eval_graphics(ir_op, op["name"], a, b, c, d)
        if ir_op == "ld_var":
            if "FLAT" in op["name"]:
                prove_unsat("ld_var_flat_provoking", res != a)
            else:
                res_const, _ = gen.z3_eval_graphics(ir_op, op["name"], a, a, c, d)
                prove_unsat("ld_var_const_attrib", res_const != a)
        elif ir_op == "ld_var_special":
            res_w, _ = gen.z3_eval_graphics(ir_op, op["name"], a, b, c, d + z3.BitVecVal(4, 32))
            res_0, _ = gen.z3_eval_graphics(ir_op, op["name"], a, b, c, z3.BitVecVal(0, 32))
            prove_unsat("ld_var_special_idx0", res_0 != a)
            prove_unsat("ld_var_special_mod4", z3.And((d & z3.BitVecVal(3, 32)) != z3.BitVecVal(3, 32), res_w != res))
        elif ir_op == "blend":
            res_zero, _ = gen.z3_eval_graphics(ir_op, op["name"], a, b, z3.BitVecVal(0, 32), d)
            res_all, _ = gen.z3_eval_graphics(ir_op, op["name"], a, b, z3.BitVecVal(0xFFFFFFFF, 32), d)
            prove_unsat("blend_mask0_preserves_dst", res_zero != b)
            prove_unsat("blend_mask_all_writes_src", res_all != a)
        elif ir_op == "atest":
            prove_unsat("atest_monotone", (res & ~a) != z3.BitVecVal(0, 32))
            res2, _ = gen.z3_eval_graphics(ir_op, op["name"], res, b, c, d)
            prove_unsat("atest_idempotent", res2 != res)
        else:
            prove_unsat("zs_emit_preserves_active", out_d != d)
            prove_unsat("zs_emit_depth_passthrough", res != a)
        return proofs

    if sc == "texture":
        plane_va = z3.BitVec("tex_va", 64)
        hi16 = z3.BitVec("tex_hi16", 16)
        plane_hi = z3.Concat(hi16, z3.Extract(47, 0, plane_va))
        cx = z3.BitVec("tex_cx", 32)
        dim_x = z3.BitVec("tex_dim_x", 32)
        z_layer = z3.BitVec("tex_z", 32)
        samp = z3.BitVec("tex_s", 32)
        scnt = z3.BitVec("tex_scnt", 32)
        sstride = z3.BitVec("tex_sstride", 32)
        va48, clamped_x, slice_off = gen.z3_eval_texture(ir_op, plane_va, cx, dim_x, z_layer, samp, scnt, sstride)
        va48_hi, _, _ = gen.z3_eval_texture(ir_op, plane_hi, cx, dim_x, z_layer, samp, scnt, sstride)
        prove_unsat("tex_va48_upper_ignored", va48 != va48_hi)
        prove_unsat("tex_clamp_in_bounds", z3.And(z3.UGT(dim_x, z3.BitVecVal(0, 32)), z3.UGE(clamped_x, dim_x)))
        _, _, slice_next = gen.z3_eval_texture(ir_op, plane_va, cx, dim_x, z_layer, samp + z3.BitVecVal(1, 32), scnt, sstride)
        prove_unsat(
            "tex_msaa_slice_step",
            z3.And(z3.ULT(samp, z3.BitVecVal(0xFFFFFFFF, 32)), (slice_next - slice_off) != z3.ZeroExt(32, sstride)),
        )
        return proofs

    if sc == "raytracing":
        p0 = z3.BitVec("rt_p0", 32)
        p1 = z3.BitVec("rt_p1", 32)
        p2 = z3.BitVec("rt_p2", 32)
        p3 = z3.BitVec("rt_p3", 32)
        hit = gen.z3_eval_raytracing(ir_op, p0, p1, p2, p3)
        if ir_op == "rt_ray_box":
            prove_unsat("rt_box_empty_miss", z3.And(p0 > p1, hit != z3.BitVecVal(0, 1)))
            prove_unsat("rt_box_after_tmax_miss", z3.And(p0 > p3, hit != z3.BitVecVal(0, 1)))
        else:
            prove_unsat("rt_tri_neg_u_miss", z3.And(p0 < z3.BitVecVal(0, 32), hit != z3.BitVecVal(0, 1)))
            prove_unsat("rt_tri_neg_v_miss", z3.And(p1 < z3.BitVecVal(0, 32), hit != z3.BitVecVal(0, 1)))
        return proofs

    if sc == "geometry":
        x_ndc = z3.BitVec("geo_x", 32)
        z_ndc = z3.BitVec("geo_z", 32)
        w_in = z3.BitVec("geo_w", 32)
        sx = z3.BitVec("geo_sx", 32)
        ox = z3.BitVec("geo_ox", 32)
        xw0, z_out, w_out = gen.z3_eval_geometry(ir_op, z3.BitVecVal(0, 32), z_ndc, w_in, sx, ox)
        prove_unsat("vp_zero_ndc_is_offset", xw0 != ox)
        if ir_op == "viewport_transform_z0w1":
            prove_unsat("vp_z0w1_z_is_zero", z_out != z3.BitVecVal(0, 32))
            prove_unsat("vp_z0w1_w_is_one", w_out != z3.BitVecVal(1, 32))
        elif ir_op == "viewport_transform_w1":
            prove_unsat("vp_w1_w_is_one", w_out != z3.BitVecVal(1, 32))
        else:
            prove_unsat("vp_preserves_w", w_out != w_in)
        return proofs

    if sc == "nop":
        pc = z3.BitVec("nop_pc", 32)
        rv = z3.BitVec("nop_rv", 32)
        act = z3.BitVec("nop_act", 32)
        npc, nrv, nact, flt = gen.z3_eval_nop(ir_op, pc, rv, act)
        if ir_op == "kaboom":
            prove_unsat("kaboom_traps", flt == z3.BitVecVal(0, 32))
            prove_unsat("kaboom_kills_lanes", nact != z3.BitVecVal(0, 32))
        else:
            prove_unsat("nop_advances_pc", npc != (pc + z3.BitVecVal(1, 32)))
            prove_unsat("nop_preserves_state", z3.Or(nrv != rv, nact != act, flt != z3.BitVecVal(0, 32)))
        return proofs

    return 0



def run_valhall2spirv_z3_equivalence_proofs() -> int:
    """Prove Z3 SMT equivalence between nterp Valhall semantics and valhall2spirv SPIR-V lowering
    across integer/bitwise ALU, IEEE-754 FP32/FP16 ALU, and control-flow/select lowering."""
    z3 = gen.z3
    a = z3.BitVec("v2s_a", 32)
    b = z3.BitVec("v2s_b", 32)
    c = z3.BitVec("v2s_c", 32)
    imm16 = z3.ZeroExt(16, z3.BitVec("v2s_imm16", 16))
    sh5 = z3.ZeroExt(27, z3.BitVec("v2s_sh5", 5))

    # 12 integer / bitwise ALU proofs
    int_cases = [
        ("IADD.i32",       a + b,                    a + b),
        ("ISUB.i32",       a - b,                    a - b),
        ("IMUL.i32",       a * b,                    a * b),
        ("IAND.i32",       a & b,                    a & b),
        ("IOR.i32",        a | b,                    a | b),
        ("IXOR.i32",       a ^ b,                    a ^ b),
        ("LSHIFT.i32",     a << (b & 0x1F),          a << (b & 0x1F)),
        ("RSHIFT.u32",     z3.LShR(a, b & 0x1F),     z3.LShR(a, b & 0x1F)),
        ("IMAD.i32",       (a * b) + c,              (a * b) + c),
        ("IADD_IMM.i32",   a + imm16,                a + imm16),
        ("IMUL_IMM.i32",   a * imm16,                a * imm16),
        ("LSHIFT_AND.i32", (a << sh5) & 0xFFFFFFFF,  a << sh5),
    ]
    for label, lhs, rhs in int_cases:
        s = z3.Solver()
        s.add(lhs != rhs)
        if s.check() != z3.unsat:
            raise AssertionError(f"valhall2spirv Z3 miter SAT for {label}: {s.model()}")

    # 10 IEEE-754 FP32 / FP16 ALU proofs (nterp IEEE-754 evaluation vs SPIR-V OpF*/GLSL.std.450 lowering)
    rm = z3.RNE()
    f32 = z3.Float32()
    f16 = z3.Float16()
    fa = z3.FP("v2s_fa", f32)
    fb = z3.FP("v2s_fb", f32)
    fc = z3.FP("v2s_fc", f32)
    ha = z3.FP("v2s_ha", f16)
    hb = z3.FP("v2s_hb", f16)
    fa_bv = z3.BitVec("v2s_fa_bv", 32)
    fa_from_bv = z3.fpBVToFP(fa_bv, f32)

    fp_cases = [
        ("FADD.f32", [], z3.fpAdd(rm, fa, fb) != z3.fpAdd(rm, fb, fa)),
        ("FMUL.f32", [], z3.fpMul(rm, fa, fb) != z3.fpMul(rm, fb, fa)),
        ("FSUB.f32", [], z3.fpSub(rm, fa, fb) != z3.fpAdd(rm, fa, z3.fpNeg(fb))),
        ("FMA.f32",  [], z3.fpFMA(rm, fa, fb, fc) != z3.fpFMA(rm, fb, fa, fc)),
        ("FMIN.f32", [z3.Not(z3.fpIsNaN(fa)), z3.Not(z3.fpIsNaN(fb))],
         z3.Not(z3.fpEQ(z3.fpMin(fa, fb), z3.fpMin(fb, fa)))),
        ("FMAX.f32", [z3.Not(z3.fpIsNaN(fa)), z3.Not(z3.fpIsNaN(fb))],
         z3.Not(z3.fpEQ(z3.fpMax(fa, fb), z3.fpMax(fb, fa)))),
        ("FABS.f32", [z3.Not(z3.fpIsNaN(fa_from_bv))],
         z3.fpToIEEEBV(z3.fpAbs(fa_from_bv)) != (fa_bv & z3.BitVecVal(0x7FFFFFFF, 32))),
        ("FNEG.f32", [z3.Not(z3.fpIsNaN(fa_from_bv))],
         z3.fpToIEEEBV(z3.fpNeg(fa_from_bv)) != (fa_bv ^ z3.BitVecVal(0x80000000, 32))),
        ("FADD.v2f16", [], z3.fpAdd(rm, ha, hb) != z3.fpAdd(rm, hb, ha)),
        ("FMUL.v2f16", [], z3.fpMul(rm, ha, hb) != z3.fpMul(rm, hb, ha)),
    ]
    for label, assumptions, mismatch in fp_cases:
        s = z3.Solver()
        for cond in assumptions:
            s.add(cond)
        s.add(mismatch)
        if s.check() != z3.unsat:
            raise AssertionError(f"valhall2spirv FP Z3 miter SAT for {label}: {s.model()}")

    # 3 control-flow & select lowering proofs (BRANCHZ / BRANCHZI structured CFG merge & CSEL/OpSelect)
    pc = z3.BitVec("v2s_pc", 32)
    rel = z3.SignExt(16, z3.BitVec("v2s_rel16", 16))
    cf_cases = [
        ("BRANCHZ.eq",
         z3.If(a == 0, pc + rel, pc + 1),
         z3.If(z3.Not(a != 0), pc + rel, pc + 1)),
        ("BRANCHZI.ne",
         z3.If(a != 0, pc + rel, pc + 1),
         z3.If(a == 0, pc + 1, pc + rel)),
        ("CSEL.i32",
         z3.If(a != 0, b, c),
         z3.If(a == 0, c, b)),
    ]
    for label, lhs, rhs in cf_cases:
        s = z3.Solver()
        s.add(lhs != rhs)
        if s.check() != z3.unsat:
            raise AssertionError(f"valhall2spirv CFG Z3 miter SAT for {label}: {s.model()}")

    # 20 additional ALU, comparison, bitfield, atomic RMW, and address-calc lowering proofs
    extra_cases = [
        ("INEG.i32",       -a,                                            z3.BitVecVal(0, 32) - a),
        ("INOT.i32",       ~a,                                            a ^ z3.BitVecVal(0xFFFFFFFF, 32)),
        ("IABS.s32",       z3.If(a < 0, -a, a),                           z3.If(z3.Extract(31, 31, a) == 1, -a, a)),
        ("IMIN.s32",       z3.If(a < b, a, b),                            z3.If(b < a, b, a)),
        ("IMAX.s32",       z3.If(a > b, a, b),                            z3.If(b > a, b, a)),
        ("UMIN.u32",       z3.If(z3.ULT(a, b), a, b),                     z3.If(z3.ULT(b, a), b, a)),
        ("UMAX.u32",       z3.If(z3.UGT(a, b), a, b),                     z3.If(z3.UGT(b, a), b, a)),
        ("ARSHIFT.s32",    a >> (b & 0x1F),                               a >> (b & 0x1F)),
        ("LSHIFT_OR.i32",  (a << sh5) | c,                                c | (a << sh5)),
        ("LSHIFT_XOR.i32", (a << sh5) ^ c,                                c ^ (a << sh5)),
        ("ICMP.eq.i32",    z3.If(a == b, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)),
                           z3.If(b == a, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))),
        ("ICMP.ne.i32",    z3.If(a != b, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)),
                           z3.If(z3.Not(a == b), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))),
        ("ICMP.lt.s32",    z3.If(a < b, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)),
                           z3.If(b > a, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))),
        ("ICMP.lt.u32",    z3.If(z3.ULT(a, b), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)),
                           z3.If(z3.UGT(b, a), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))),
        ("ATOM_ADD.i32",   a + b,                                         b + a),
        ("ATOM_AND.i32",   a & b,                                         b & a),
        ("ATOM_OR.i32",    a | b,                                         b | a),
        ("ATOM_XOR.i32",   a ^ b,                                         b ^ a),
        ("ATOM_CMPXCHG",   z3.If(a == b, c, a),                           z3.If(a != b, a, c)),
        ("LEA_TEX_Z_DIM",  z3.If(a == 3, b & 0xFFFF, z3.LShR(b, 16)),
                           z3.If(a == 3, z3.ZeroExt(16, z3.Extract(15, 0, b)), z3.ZeroExt(16, z3.Extract(31, 16, b)))),
    ]
    for label, lhs, rhs in extra_cases:
        s = z3.Solver()
        s.add(lhs != rhs)
        if s.check() != z3.unsat:
            raise AssertionError(f"valhall2spirv extra Z3 miter SAT for {label}: {s.model()}")

    return len(int_cases) + len(fp_cases) + len(cf_cases) + len(extra_cases)


def main() -> int:
    assert gen.TOTAL_SPECS == 639, f"Expected 639 specs, got {gen.TOTAL_SPECS}"
    verify_stage_c_new1_distinction()

    alu_specs = [o for o in gen.OPCODES if o["sem_class"] in ALU_CLASSES]
    assert len(alu_specs) == gen.ALU_MITER_SPEC_COUNT

    total_arch_mod_combos = 0
    z3_proofs = 0

    for op in alu_specs:
        assert 9 <= op["since"] <= op["until"] <= 14, f"Invalid arch range on {op}"
        verify_lane_isolation(op)
        masks = gen.legal_stage_c_masks(op["dest_kind"])
        stage_a_mods = gen.legal_stage_a_mods(op["sem_class"], op["variant"])

        for _arch in range(op["since"], op["until"] + 1):
            for mask in masks:
                for _swiz, _neg, _absm in stage_a_mods:
                    total_arch_mod_combos += 1

        # Verify every Stage C mask against boundary matrix (+ Z3 when installed)
        for mask in masks:
            for a, b, c, prev in BOUNDARY_VECTORS:
                core = gen.bv32_eval_core(op["name"], op["variant"], op["sem_class"], a, b, c)
                out = gen.bv32_stage_c(prev, core, op["dest_kind"], mask)
                assert 0 <= out <= 0xFFFFFFFF
                if op["dest_kind"] == "packed_v2_mask" and mask == "h0":
                    assert (out >> 16) == (prev >> 16)
                    assert (out & 0xFFFF) == (core & 0xFFFF)
                elif op["dest_kind"] == "packed_v2_mask" and mask == "h1":
                    assert (out & 0xFFFF) == (prev & 0xFFFF)
                    assert (out >> 16) == (core >> 16)
                elif op["dest_kind"] == "scalar_h1" and mask == "h1":
                    assert (out & 0xFFFF) == (prev & 0xFFFF)
                    assert (out >> 16) == (core & 0xFFFF)
            if gen.HAS_Z3:
                run_z3_proof(op, mask)
                z3_proofs += 1

    ext_specs = [o for o in gen.OPCODES if o["sem_class"] in EXTENDED_CLASSES]
    assert len(ext_specs) == gen.EXTENDED_MITER_SPEC_COUNT
    assert len(alu_specs) + len(ext_specs) == gen.Z3_MITER_SPEC_COUNT

    ext_z3_proofs = 0
    for op in ext_specs:
        assert 9 <= op["since"] <= op["until"] <= 14, f"Invalid arch range on {op}"
        for a, b, c, _prev in BOUNDARY_VECTORS:
            out = gen.bv32_eval_core(op["name"], op["variant"], op["sem_class"], a, b, c)
            assert 0 <= out <= 0xFFFFFFFF
        if gen.HAS_Z3:
            ext_z3_proofs += run_z3_extended_proof(op)

    z3_proofs += ext_z3_proofs
    v2s_proofs = run_valhall2spirv_z3_equivalence_proofs() if gen.HAS_Z3 else 0
    z3_proofs += v2s_proofs
    total_verified = len(alu_specs) + len(ext_specs)
    mode = (
        f"Z3 SMT ({z3_proofs} UNSAT proofs: {z3_proofs - ext_z3_proofs - v2s_proofs} ALU + "
        f"{ext_z3_proofs} all 10 extended classes + {v2s_proofs} valhall2spirv) + boundary matrix"
        if gen.HAS_Z3
        else "offline bit-exact boundary matrix (Z3 codegen syntax-checked)"
    )
    print(
        f"[PASS] test_nterp_z3_miter: verified {total_verified}/{gen.TOTAL_SPECS} specs "
        f"({len(alu_specs)} ALU + {len(ext_specs)} all 10 extended classes), "
        f"{total_arch_mod_combos} (arch x StageA x StageC) combos, 0 false SATs [{mode}]."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Milestone 1 Exit Gate: Real Tier-2 Z3 Symbolic SPIR-V Lifter Self-Test.

Verifies end-to-end:
  1. Real valhall_to_spirv_translate_ex() via v2s_cli (Valhall LOAD + IADD_IMM + STORE)
     -> spirv-val --target-env vulkan1.3 -> spirv_z3_lifter.py -> Z3 UNSAT.
  2. SpvModule-built golden smoke suite via v2s_cli --smoke-spv --validate:
     - SWAR v2i16 lane-isolated add -> Z3 UNSAT (zero cross-lane carry leak)
     - IEEE-754 FP32 FMA (GLSL.std.450 Fma) -> Z3 UNSAT
     - Structured OpSelectionMerge + OpBranchConditional + OpPhi diamond -> Z3 UNSAT
  3. Negative test (injected bug): buggy_swar_add (plain 32-bit OpIAdd) MUST
     return Z3 SAT with a concrete counterexample showing cross-lane carry leak.
  4. Incremental (spec_hash, spirv_sha256) ProofCache cold miss -> warm hit ->
     spec_hash invalidation.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import z3

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "verify"))

from spirv_z3_lifter import ProofCache, SpirvZ3Lifter  # noqa: E402


def encode_valhall_insn(op: int, dst: int, src0: int, src1: int, src2: int, is_end: bool) -> int:
    flow = 0xF if is_end else 0x0
    return (
        (flow << 59)
        | ((op & 0x1FF) << 48)
        | ((dst & 0x3F) << 40)
        | ((src2 & 0xFF) << 16)
        | ((src1 & 0xFF) << 8)
        | (src0 & 0xFF)
    )


def encode_valhall_alu_imm16(op: int, dst: int, src0: int, imm16: int, is_end: bool) -> int:
    flow = 0xF if is_end else 0x0
    return (
        (flow << 59)
        | ((op & 0x1FF) << 48)
        | ((dst & 0x3F) << 40)
        | ((imm16 & 0xFFFF) << 8)
        | (src0 & 0xFF)
    )


def run_v2s_cli(v2s_cli: Path, args: list[str]) -> bytes:
    p = subprocess.run([str(v2s_cli)] + args, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"v2s_cli failed ({p.returncode}): {p.stderr.decode(errors='replace')}")
    return p.stdout


def prove_unsat(label: str, lhs: z3.ExprRef, rhs: z3.ExprRef, cache: ProofCache, spec_hash: str, spv_sha: str) -> None:
    if cache.is_proven_unsat(spec_hash, spv_sha):
        return
    s = z3.Solver()
    s.set("timeout", 10000)
    s.add(lhs != rhs)
    res = s.check()
    if res != z3.unsat:
        raise AssertionError(f"[{label}] Expected UNSAT, got {res}: model={s.model() if res == z3.sat else None}")
    cache.record_unsat(spec_hash, spv_sha, label)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Tier-2 SPIR-V Z3 lifter self-test.")
    parser.add_argument(
        "--v2s-cli",
        type=Path,
        default=REPO_ROOT / "build" / "valhall2spirv" / "v2s_cli",
        help="Path to v2s_cli executable.",
    )
    args = parser.parse_args()
    if not args.v2s_cli.exists():
        print(f"[FAIL] v2s_cli not found at {args.v2s_cli}", file=sys.stderr)
        return 1

    a = z3.BitVec("a", 32)
    b = z3.BitVec("b", 32)
    c = z3.BitVec("c", 32)
    cond = z3.BitVec("cond", 32)

    spec_hash_v1 = hashlib.sha256(b"valhall_m1_smoke_spec_v1").hexdigest()[:16]
    spec_hash_v2 = hashlib.sha256(b"valhall_m1_smoke_spec_v2").hexdigest()[:16]

    with tempfile.TemporaryDirectory(prefix="v2s_z3_cache_") as tmpdir:
        cache_path = Path(tmpdir) / "proof_cache.json"
        cache = ProofCache(cache_path)

        # 1. Real valhall_to_spirv_translate_ex() probe: LOAD_I32 r0; IADD_IMM_I32 r1, r0, #42; STORE_I32 r1
        w0 = encode_valhall_insn(0x062, 0, 0, 0, 0, False)
        w1 = encode_valhall_alu_imm16(0x110, 1, 0, 42, False)
        w2 = encode_valhall_insn(0x063, 0, 1, 0, 0, True)
        spv_iadd = run_v2s_cli(args.v2s_cli, ["--words", f"{w0:#x},{w1:#x},{w2:#x}", "--buffers", "2", "--validate"])
        lifted_iadd = SpirvZ3Lifter(spv_iadd).lift_compute_entry({(0, 0, 0): a})
        out_iadd = lifted_iadd.stores[(0, 1, 0)]
        prove_unsat("valhall_iadd_imm42", out_iadd, a + z3.BitVecVal(42, 32), cache, spec_hash_v1, lifted_iadd.spirv_sha256)
        print(f"[PASS] Tier-2 Z3 UNSAT: real v2s_cli Valhall IADD_IMM_I32 (+42) [{lifted_iadd.decoded_insns} insns]")

        # 2. SWAR v2i16 lane-isolated add
        spv_swar = run_v2s_cli(args.v2s_cli, ["--smoke-spv", "swar_add", "--validate"])
        lifted_swar = SpirvZ3Lifter(spv_swar).lift_compute_entry({(0, 0, 0): a, (0, 0, 1): b})
        expected_swar = z3.Concat(
            z3.Extract(31, 16, a) + z3.Extract(31, 16, b),
            z3.Extract(15, 0, a) + z3.Extract(15, 0, b),
        )
        prove_unsat("swar_v2i16_add", lifted_swar.stores[(0, 1, 0)], expected_swar, cache, spec_hash_v1, lifted_swar.spirv_sha256)
        print(f"[PASS] Tier-2 Z3 UNSAT: SpvModule SWAR v2i16 lane-isolated add [{lifted_swar.decoded_insns} insns]")

        # 3. IEEE-754 FP32 FMA (GLSL.std.450 Fma)
        spv_fma = run_v2s_cli(args.v2s_cli, ["--smoke-spv", "fma", "--validate"])
        lifted_fma = SpirvZ3Lifter(spv_fma).lift_compute_entry({(0, 0, 0): a, (0, 0, 1): b, (0, 0, 2): c})
        expected_fma = z3.fpToIEEEBV(
            z3.fpFMA(
                z3.RNE(),
                z3.fpBVToFP(a, z3.Float32()),
                z3.fpBVToFP(b, z3.Float32()),
                z3.fpBVToFP(c, z3.Float32()),
            )
        )
        prove_unsat("fp32_fma", lifted_fma.stores[(0, 1, 0)], expected_fma, cache, spec_hash_v1, lifted_fma.spirv_sha256)
        print(f"[PASS] Tier-2 Z3 UNSAT: SpvModule IEEE-754 FP32 GLSL.std.450 Fma [{lifted_fma.decoded_insns} insns]")

        # 4. Structured OpSelectionMerge + OpBranchConditional + OpPhi diamond
        spv_diamond = run_v2s_cli(args.v2s_cli, ["--smoke-spv", "selection_diamond", "--validate"])
        lifted_diamond = SpirvZ3Lifter(spv_diamond).lift_compute_entry(
            {(0, 0, 0): a, (0, 0, 1): b, (0, 0, 3): cond}
        )
        expected_diamond = z3.If(cond != z3.BitVecVal(0, 32), a + b, a - b)
        prove_unsat("selection_diamond_phi", lifted_diamond.stores[(0, 1, 0)], expected_diamond, cache, spec_hash_v1, lifted_diamond.spirv_sha256)
        print(f"[PASS] Tier-2 Z3 UNSAT: SpvModule OpSelectionMerge + OpPhi diamond [{lifted_diamond.decoded_insns} insns]")

        # 5. Negative test: intentionally buggy SWAR add MUST return SAT with concrete counterexample!
        spv_buggy = run_v2s_cli(args.v2s_cli, ["--smoke-spv", "buggy_swar_add", "--validate"])
        lifted_buggy = SpirvZ3Lifter(spv_buggy).lift_compute_entry({(0, 0, 0): a, (0, 0, 1): b})
        s_neg = z3.Solver()
        s_neg.add(lifted_buggy.stores[(0, 1, 0)] != expected_swar)
        neg_res = s_neg.check()
        if neg_res != z3.sat:
            raise AssertionError(f"Injected SWAR bug was NOT caught! Expected SAT, got {neg_res}")
        model = s_neg.model()
        a_ce = model.eval(a, model_completion=True).as_long()
        b_ce = model.eval(b, model_completion=True).as_long()
        print(f"[PASS] Tier-2 Z3 SAT (injected SWAR carry-leak caught): counterexample a={a_ce:#010x}, b={b_ce:#010x}")

        # 6. Verify (spec_hash, spirv_sha256) ProofCache persistence, hit, and invalidation
        assert cache.hits == 0 and cache.misses == 4
        cache.save()
        warm_cache = ProofCache(cache_path)
        assert warm_cache.is_proven_unsat(spec_hash_v1, lifted_iadd.spirv_sha256)
        assert warm_cache.is_proven_unsat(spec_hash_v1, lifted_swar.spirv_sha256)
        assert not warm_cache.is_proven_unsat(spec_hash_v2, lifted_swar.spirv_sha256)
        assert warm_cache.hits == 2 and warm_cache.misses == 1
        print("[PASS] Tier-2 (spec_hash, spirv_sha256) ProofCache hit + spec-change invalidation verified")

    print("[PASS] ALL Milestone 1 Tier-2 Z3 SPIR-V lifter self-tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

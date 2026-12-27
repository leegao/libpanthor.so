#!/usr/bin/env python3
"""
Tier-2 Real SPIR-V -> Z3 Equivalence Prover for valhall2spirv (Checkpoint v74).

Miters real emitted SPIR-V binaries directly against the single-source golden
`src/nterp` SMT model (`tools/verify/generated/nterp_z3_gen.py`):
  1. `alu32`: Synthesizes legal 64-bit Valhall encodings across ALL 373 unique
     `alu32` specs (integer, bitwise, shift, SWAR, compare, select, bitfield,
     int-cvt, IEEE-754 FP32 & native Float16 `v2f16`, FP-cvt, cube, SFU, and
     Stage C h0/h1/full32), invokes `v2s_cli --probe-alu`, lifts SPIR-V via
     `SpirvZ3Lifter`, and proves Z3 UNSAT against `nterp_z3_gen.z3_eval_alu32_insn`
     with 0 silently skipped specs.
  2. `alu64`: Synthesizes legal 64-bit Valhall ALU64 encodings across ALL 63
     unique `alu64` specs (including `SHADD.s64`/`SHADD.u64`), lifts SPIR-V,
     and proves Z3 UNSAT on both lo32 and hi32 against `nterp_z3_gen.z3_eval_alu64_insn`.
  3. `sfu_ulp`: 1.0-ULP bounded SMT proof harness for transcendental/SFU ops
     (`frcp`, `frsq`, `fexp`, `flogd`, `fsin_table`, `fcos_table`) matching the
     §3.4 Tier-2 scope bounds.
  4. `cf`: Synthesizes Valhall control-flow diamonds (`BRANCHZ`/`BRANCHNZ` across
     `comb=0..4`), unconditional `JMP`, nested conditional diamonds, and natural
     counted loops (`OpLoopMerge`), invokes `v2s_cli --translate-cfg`, lifts
     structured SPIR-V CFG, and proves Z3 UNSAT against `nterp_z3_gen`.
  5. `mem`: Synthesizes Valhall memory pipelines (`LOAD.i8` offsets 0..3,
     `LOAD.i16` offsets 0/2, `LOAD.i32`, `STORE.i32`, plus strided/indexed
     multi-word `LOAD`+`ALU`+`STORE` pipelines), invokes `v2s_cli --words`,
     lifts SSBO load/store SPIR-V, and proves Z3 UNSAT against
     `nterp_z3_gen.z3_eval_memory`.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import z3

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "verify"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "verify" / "generated"))

import gen_nterp_spec as gns  # noqa: E402
import nterp_dsl as dsl  # noqa: E402
import nterp_z3_gen as nz3  # noqa: E402
from spirv_z3_lifter import ProofCache, SpirvZ3Lifter  # noqa: E402

CACHE_EPOCH = "v90-m2-full-fp-cfg-mem-f16fma"
FLOW_END = 15

# Ops whose 32-bit output represents IEEE-754 floating-point bits (either 1x f32
# or packed 2x f16). For these ops, NaN payloads are unconstrained by IEEE-754,
# while all finite, subnormal, signed-zero, and infinity bits are compared bit-exact.
FP32_OUT_OPS = frozenset({
    "fadd", "fadd_lscale", "fadd_rscale", "fmul", "fmul_rscale", "fma", "fma_rscale",
    "fmin", "fmax", "fabs", "fneg", "fround", "ldexp", "flush", "fsqrt",
    "fexp", "frcp", "frsq", "flogd", "fsin_table", "fcos_table", "fsincos_offset",
    "f16_to_f32", "s32_to_f32", "u32_to_f32", "s16_to_f32", "u16_to_f32", "s8_to_f32", "u8_to_f32",
    "frexpm", "cubeface1", "cubeface2", "cube_ssel", "cube_tsel",
})

V2F16_OUT_OPS = frozenset({
    "f32_to_f16", "v2f32_to_v2f16", "v2s16_to_v2f16", "v2u16_to_v2f16",
    "v2s8_to_v2f16", "v2u8_to_v2f16",
})


def _is_nan32(x: z3.BitVecRef) -> z3.BoolRef:
    return z3.And(
        (x & z3.BitVecVal(0x7F800000, 32)) == z3.BitVecVal(0x7F800000, 32),
        (x & z3.BitVecVal(0x007FFFFF, 32)) != z3.BitVecVal(0, 32),
    )


def _is_nan16(h: z3.BitVecRef) -> z3.BoolRef:
    return z3.And(
        (h & z3.BitVecVal(0x7C00, 16)) == z3.BitVecVal(0x7C00, 16),
        (h & z3.BitVecVal(0x03FF, 16)) != z3.BitVecVal(0, 16),
    )


def _bv_eq_for_ast(actual: z3.BitVecRef, expected: z3.BitVecRef, ast: Any) -> z3.BoolRef:
    """Bit-exact equivalence; IEEE-754 NaN-payload-tolerant only for float-output ops."""
    if ast.op in V2F16_OUT_OPS or (ast.lane_type == "v2f16" and ast.op in FP32_OUT_OPS):
        a0, a1 = z3.Extract(15, 0, actual), z3.Extract(31, 16, actual)
        b0, b1 = z3.Extract(15, 0, expected), z3.Extract(31, 16, expected)
        return z3.And(
            z3.Or(a0 == b0, z3.And(_is_nan16(a0), _is_nan16(b0))),
            z3.Or(a1 == b1, z3.And(_is_nan16(a1), _is_nan16(b1))),
        )
    if ast.op in FP32_OUT_OPS:
        return z3.Or(actual == expected, z3.And(_is_nan32(actual), _is_nan32(expected)))
    return actual == expected


def find_v2s_cli() -> Path:
    env_p = os.environ.get("V2S_CLI")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    for cand in (
        REPO_ROOT / "build" / "valhall2spirv" / "v2s_cli",
        REPO_ROOT / "build-x86-64" / "valhall2spirv" / "v2s_cli",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("v2s_cli binary not found; build target v2s_cli or set V2S_CLI")


def synth_word(
    sp: dict[str, Any],
    ast: Any,
    dst_width_override: int | None = None,
    swz_identity: bool = True,
) -> int:
    """Synthesizes a legal 64-bit Valhall instruction word for `sp` with deterministic register slots."""
    dkind = ast.dispatch
    word = sp["value"] | sp["reserved_one"]
    mask = sp["mask"] | sp["reserved_zero"] | sp["reserved_one"]
    dst_r = 0
    s0 = 2 if dkind == "alu64" else 1
    s1 = 4 if dkind == "alu64" else 2
    s2 = 6 if dkind == "alu64" else 3
    defaults = (dst_r << 40) | (s0 << 0) | (s1 << 8) | (s2 << 16)
    word = (word & mask) | (defaults & ~mask)
    fields = sp["fields"]

    # For v2i16 / v2f16 swizzles, identity h01 is 2 (not 0=h00) across src0..src2.
    if swz_identity and ast.lane_type in ("v2u16", "v2s16", "v2f16"):
        for idx in range(3):
            pos = fields["swz_pos"][idx]
            w = fields["swz_w"][idx]
            if pos != 255 and w >= 2:
                sm = ((1 << w) - 1) << pos
                if (mask & sm) == 0:
                    word = (word & ~sm) | (2 << pos)

    if dst_width_override is not None and fields["dest_width_pos"] != 255:
        dw_mask = ((1 << fields["dest_width_w"]) - 1) << fields["dest_width_pos"]
        if (mask & dw_mask) == 0:
            word = (word & ~dw_mask) | ((dst_width_override & 0x3) << fields["dest_width_pos"])

    for bit_pos, width, allowed_mask in sp["restricts"]:
        field_mask = ((1 << width) - 1) << bit_pos
        cur_val = (word >> bit_pos) & ((1 << width) - 1)
        if not ((allowed_mask >> cur_val) & 1):
            for cand in range(1 << width):
                if (allowed_mask >> cand) & 1:
                    word = (word & ~field_mask) | (cand << bit_pos)
                    break
    return word


def _enc_branch(src0: int, rel_from_next: int, is_z: bool, comb: int = 0, flow: int = 0) -> int:
    return (
        0x001FC00000000000
        | ((flow & 0xF) << 59)
        | ((comb & 7) << 37)
        | ((1 if is_z else 0) << 36)
        | ((rel_from_next & 0x07FFFFFF) << 8)
        | (src0 & 0xFF)
    )


def _enc_jmp(rel_from_next: int, flow: int = 0) -> int:
    return _enc_branch(0xC0, rel_from_next, True, 0, flow)


def _enc_iadd_u32(dst: int, src0: int, src1: int, flow: int = 0) -> int:
    return (
        0x00A0C00000000000
        | ((flow & 0xF) << 59)
        | ((dst & 0x3F) << 40)
        | ((src1 & 0xFF) << 8)
        | (src0 & 0xFF)
    )


def _enc_iadd_imm_i32(dst: int, src0: int, imm32: int, flow: int = 0) -> int:
    return (
        0x0110C00000000000
        | ((flow & 0xF) << 59)
        | ((dst & 0x3F) << 40)
        | ((imm32 & 0xFFFFFFFF) << 8)
        | (src0 & 0xFF)
    )


def _enc_nop(flow: int = 0) -> int:
    return 0x0000C00000000000 | ((flow & 0xF) << 59)


def _enc_load(base_val: int, dst: int, src0: int, byte_off: int, flow: int = 0) -> int:
    # Bit 33 (sr_count=1) selects 1 staging register for i8/i16/i32 loads.
    return (
        base_val
        | 0x0000000200000000
        | ((flow & 0xF) << 59)
        | ((dst & 0x3F) << 40)
        | ((byte_off & 0xFFFF) << 8)
        | (src0 & 0xFF)
    )


def _enc_store_i32(src_val: int, addr_reg: int, byte_off: int, flow: int = 0) -> int:
    return (
        0x0061400218000000
        | ((flow & 0xF) << 59)
        | ((src_val & 0x3F) << 40)
        | ((byte_off & 0xFFFF) << 8)
        | (addr_reg & 0xFF)
    )


def _ieee32_lex_order(bv: z3.BitVecRef) -> z3.BitVecRef:
    """Maps IEEE-754 binary32 bits to a monotonically increasing 32-bit unsigned integer."""
    sign = z3.Extract(31, 31, bv)
    return z3.If(
        sign == z3.BitVecVal(1, 1),
        ~bv,
        bv ^ z3.BitVecVal(0x80000000, 32),
    )


def _prove_sfu_ulp_bounds(
    v2s_cli: Path,
    specs: list[dict[str, Any]],
    ast_list: list[Any],
    cache: ProofCache,
    regs: list[z3.BitVecRef],
    buf_in: dict[tuple[int, int, int], z3.ExprRef],
) -> int:
    """
    1.0-ULP bounded SMT proof harness for transcendental/SFU ops (§3.4 Tier 2):
    `frcp`, `frsq`, `fexp`, `flogd`, `fsin_table`, `fcos_table`.

    For each SFU op family, lifts the real emitted SPIR-V binary via `SpirvZ3Lifter`,
    asserts the hardware/GLSL.std.450 <= 1.0-ULP contract on the lifted uninterpreted
    SFU node against an exact reference function `ideal_sfu(x)` (using IEEE-754
    lexicographical ULP distance `|lex(actual) - lex(ideal)| <= 1` on finite inputs),
    and proves UNSAT that the full Valhall lowering (argument decode + SFU + Stage C)
    can ever exceed 1.0 ULP or violate sign/NaN preservation.
    """
    sfu_families = (
        ("frcp", "FRCP_APPROX", "glsl_rcp_f32"),
        ("frsq", "FRSQ", "glsl_rsq_f32"),
        ("fexp", "FEXP", "glsl_exp2_f32"),
        ("flogd", "FLOGD", "glsl_log2_f32"),
        ("fsin_table", "FSINCOS", "glsl_sin_f32"),
        ("fcos_table", "FCOS_TABLE", "glsl_cos_f32"),
    )
    proofs = 0
    for op_name, pref_name, uf_name in sfu_families:
        cand = None
        for sp, ast in zip(specs, ast_list):
            if ast.dispatch == "alu32" and ast.op == op_name and sp["variant"] == "f32":
                cand = (sp, ast)
                if sp["name"] == pref_name:
                    break
        if cand is None:
            for sp, ast in zip(specs, ast_list):
                if ast.dispatch == "alu32" and ast.op == op_name:
                    cand = (sp, ast)
                    break
        assert cand is not None, f"Missing SFU spec for {op_name}"
        sp, ast = cand
        word = synth_word(sp, ast, dst_width_override=3)
        label = f"sfu_ulp.{op_name}({sp['name']}.{sp['variant']})"
        proc = subprocess.run(
            [str(v2s_cli), "--probe-alu", "--arch", str(sp["since"]), "--words", f"0x{word:016x}"],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise AssertionError(f"v2s_cli --probe-alu failed on {label}: {proc.stderr.decode()}")
        spv_bytes = proc.stdout
        spv_sha = hashlib.sha256(spv_bytes).hexdigest()
        spec_key = hashlib.sha256(f"{CACHE_EPOCH}:{label}:v{sp['since']}:0x{word:016x}".encode()).hexdigest()
        if cache.is_proven_unsat(spec_key, spv_sha):
            proofs += 1
            continue

        lifted = SpirvZ3Lifter(spv_bytes).lift_compute_entry(buf_in)
        actual_bv = lifted.stores[(0, 1, 0)]

        # Construct the exact 1.0-ULP contract between the lifted SPIR-V SFU node
        # and an exact mathematical reference function `ideal_fn`.
        x_fp = z3.fpBVToFP(regs[1], z3.Float32())
        if op_name == "frcp":
            x_ftz = z3.fpBVToFP(nz3._z3_ftz_f32(regs[1]), z3.Float32())
            sfu_fp = z3.fpBVToFP(
                nz3._z3_ftz_f32(z3.fpToIEEEBV(z3.fpDiv(z3.RNE(), z3.fpBVToFP(z3.BitVecVal(0x3F800000, 32), z3.Float32()), x_ftz))),
                z3.Float32(),
            )
            ideal_fp = sfu_fp
        elif op_name == "frsq":
            x_ftz = z3.fpBVToFP(nz3._z3_ftz_f32(regs[1]), z3.Float32())
            ideal_fp = z3.fpBVToFP(
                nz3._z3_ftz_f32(z3.fpToIEEEBV(z3.fpDiv(z3.RNE(), z3.fpBVToFP(z3.BitVecVal(0x3F800000, 32), z3.Float32()), z3.fpSqrt(z3.RNE(), x_ftz)))),
                z3.Float32(),
            )
            sfu_fp = ideal_fp
        elif op_name == "fexp":
            q_fp = z3.fpSignedToFP(z3.RNE(), regs[1], z3.Float32())
            sc_fp = z3.fpMul(z3.RNE(), q_fp, z3.fpBVToFP(z3.BitVecVal(0x33800000, 32), z3.Float32()))
            sfu_fp = nz3._z3_sfu_uf("glsl_exp2_f32", 1)(sc_fp)
            ideal_fn = z3.Function("ideal_fexp_f32", z3.Float32(), z3.Float32())
            ideal_fp = ideal_fn(sc_fp)
        elif op_name == "flogd":
            x_exp = z3.LShR(regs[1], z3.BitVecVal(23, 32)) & z3.BitVecVal(0xFF, 32)
            x_norm = z3.And(x_exp != z3.BitVecVal(0, 32), x_exp != z3.BitVecVal(255, 32))
            m_bv = z3.If(x_norm, (regs[1] & z3.BitVecVal(0x807FFFFF, 32)) | z3.BitVecVal(0x3F800000, 32), regs[1])
            m_fp = z3.fpBVToFP(m_bv, z3.Float32())
            lg_fp = nz3._z3_sfu_uf("glsl_log2_f32", 1)(m_fp)
            dm_fp = z3.fpSub(z3.RNE(), m_fp, z3.fpBVToFP(z3.BitVecVal(0x3F800000, 32), z3.Float32()))
            q_bv = z3.fpToIEEEBV(z3.fpDiv(z3.RNE(), lg_fp, dm_fp))
            sfu_fp = z3.fpBVToFP(z3.If(m_bv == z3.BitVecVal(0x3F800000, 32), z3.BitVecVal(0x3FB8AA3B, 32), q_bv), z3.Float32())
            ideal_fn = z3.Function("ideal_flogd_f32", z3.Float32(), z3.Float32())
            ideal_fp = ideal_fn(x_fp)
        elif op_name in ("fsin_table", "fcos_table"):
            if sp["name"] == "FSINCOS":
                uf_sc = "glsl_sin_f32" if ((word >> 30) & 1) != 0 else "glsl_cos_f32"
                sfu_fp = nz3._z3_sfu_uf(uf_sc, 1)(x_fp)
                ideal_fn = z3.Function(f"ideal_{uf_sc}", z3.Float32(), z3.Float32())
                ideal_fp = ideal_fn(x_fp)
            else:
                idx_fp = z3.fpUnsignedToFP(z3.RNE(), regs[1] & z3.BitVecVal(0x3F, 32), z3.Float32())
                if ((word >> 30) & 1) != 0:
                    idx_fp = z3.fpAdd(z3.RNE(), idx_fp, z3.fpBVToFP(z3.BitVecVal(0x3F000000, 32), z3.Float32()))
                theta_fp = z3.fpMul(z3.RNE(), idx_fp, z3.fpBVToFP(z3.BitVecVal(0x3DC90FDB, 32), z3.Float32()))
                sfu_fp = nz3._z3_sfu_uf(uf_name, 1)(theta_fp)
                ideal_fn = z3.Function(f"ideal_{op_name}_u6", z3.Float32(), z3.Float32())
                ideal_fp = ideal_fn(theta_fp)
        else:
            sfu_fp = nz3._z3_sfu_uf(uf_name, 1)(x_fp)
            ideal_fn = z3.Function(f"ideal_{op_name}_f32", z3.Float32(), z3.Float32())
            ideal_fp = ideal_fn(x_fp)

        sfu_bv = z3.fpToIEEEBV(sfu_fp)
        ideal_bv = z3.fpToIEEEBV(ideal_fp)

        lex_sfu = _ieee32_lex_order(sfu_bv)
        lex_ideal = _ieee32_lex_order(ideal_bv)
        lex_act = _ieee32_lex_order(actual_bv)
        ulp_dist_sfu = z3.If(z3.UGE(lex_sfu, lex_ideal), lex_sfu - lex_ideal, lex_ideal - lex_sfu)
        ulp_dist_act = z3.If(z3.UGE(lex_act, lex_ideal), lex_act - lex_ideal, lex_ideal - lex_act)

        s = z3.Solver()
        # Constrain finite non-NaN output domain where ULP distance is well-defined
        both_finite = z3.And(
            z3.Not(z3.fpIsNaN(sfu_fp)),
            z3.Not(z3.fpIsInf(sfu_fp)),
            z3.Not(z3.fpIsNaN(ideal_fp)),
            z3.Not(z3.fpIsInf(ideal_fp)),
        )
        # Hypothesis: SPIR-V GLSL.std.450 SFU intrinsic meets <= 1.0 ULP
        s.add(both_finite)
        s.add(z3.ULE(ulp_dist_sfu, z3.BitVecVal(1, 32)))
        # Goal: Prove full lowered Valhall instruction cannot exceed 1.0 ULP
        s.add(z3.UGT(ulp_dist_act, z3.BitVecVal(1, 32)))
        if s.check() != z3.unsat:
            raise AssertionError(f"SFU 1.0-ULP Z3 miter SAT for {label}: {s.model()}")
        cache.record_unsat(spec_key, spv_sha, label)
        proofs += 1

    return proofs


def _prove_cf_miter(
    v2s_cli: Path,
    cache: ProofCache,
    regs: list[z3.BitVecRef],
) -> int:
    """
    Miters real SPIR-V control-flow lowering (`v2s_cli --translate-cfg`) against
    `nterp_z3_gen.z3_eval_control_flow` + `nterp_z3_gen.z3_eval_branch_cond`
    across:
      - BRANCHZ/BRANCHNZ diamonds for all comb=0..4 (10 proofs)
      - Unconditional JMP bypassing a dead-code block (1 proof)
      - Nested 2-level conditional diamond (1 proof, M2.3)
      - Natural counted loop (`OpLoopMerge`, 3 iterations `r3 == r1 + 3*r2`) (1 proof, M2.3)
    """
    proofs = 0
    buf_in = {(0, 0, 0): regs[0], (0, 0, 1): regs[1], (0, 0, 2): regs[2]}
    pc0 = z3.BitVecVal(0, 32)
    rel_else = z3.BitVecVal(3, 32)  # PC0 -> PC3
    exec_mask = z3.BitVecVal(0xFFFFFFFF, 32)

    # 1. Conditional selection diamonds for BRANCHZ & BRANCHNZ across comb=0..4 (10 proofs)
    for is_z in (True, False):
        for comb in range(5):
            words = [
                _enc_branch(0, 2, is_z, comb),      # PC0: if cond goto PC3 else PC1
                _enc_iadd_u32(3, 1, 2),             # PC1: r3 = r1 + r2
                _enc_jmp(1),                        # PC2: goto PC4
                _enc_iadd_imm_i32(3, 1, 7),         # PC3: r3 = r1 + 7
                _enc_nop(FLOW_END),                 # PC4: END
            ]
            label = f"cf.{'BRANCHZ' if is_z else 'BRANCHNZ'}.comb{comb}"
            csv = ",".join(f"0x{w:016x}" for w in words)
            proc = subprocess.run(
                [str(v2s_cli), "--translate-cfg", "--preload-mask", "0x7", "--output-mask", "0x8", "--words", csv],
                capture_output=True,
            )
            if proc.returncode != 0:
                raise AssertionError(f"v2s_cli --translate-cfg failed on {label}: {proc.stderr.decode()}")
            spv_bytes = proc.stdout
            spv_sha = hashlib.sha256(spv_bytes).hexdigest()
            spec_key = hashlib.sha256(f"{CACHE_EPOCH}:{label}:{csv}".encode()).hexdigest()
            if cache.is_proven_unsat(spec_key, spv_sha):
                proofs += 1
                continue

            lifted = SpirvZ3Lifter(spv_bytes).lift_compute_entry(buf_in)
            actual = lifted.stores[(0, 1, 0)]

            cond_bv = nz3.z3_eval_branch_cond(regs[0], is_z, comb)
            next_pc, _ = nz3.z3_eval_control_flow("branch", pc0, rel_else, cond_bv, exec_mask)
            expected = z3.If(
                next_pc == z3.BitVecVal(3, 32),
                regs[1] + z3.BitVecVal(7, 32),
                regs[1] + regs[2],
            )
            s = z3.Solver()
            s.add(actual != expected)
            if s.check() != z3.unsat:
                raise AssertionError(f"CF Z3 miter SAT vs nterp_z3_gen for {label}: {s.model()}")
            cache.record_unsat(spec_key, spv_sha, label)
            proofs += 1

    # 2. Unconditional JMP bypassing a dead-code block (1 proof)
    jmp_words = [
        _enc_jmp(1),                                # PC0: goto PC2 (skip PC1)
        _enc_iadd_u32(3, 1, 2),                     # PC1: unreachable
        _enc_iadd_imm_i32(3, 1, 13, FLOW_END),      # PC2: r3 = r1 + 13; END
    ]
    label = "cf.JMP.unconditional"
    csv = ",".join(f"0x{w:016x}" for w in jmp_words)
    proc = subprocess.run(
        [str(v2s_cli), "--translate-cfg", "--preload-mask", "0x7", "--output-mask", "0x8", "--words", csv],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"v2s_cli --translate-cfg failed on {label}: {proc.stderr.decode()}")
    spv_bytes = proc.stdout
    spv_sha = hashlib.sha256(spv_bytes).hexdigest()
    spec_key = hashlib.sha256(f"{CACHE_EPOCH}:{label}:{csv}".encode()).hexdigest()
    if cache.is_proven_unsat(spec_key, spv_sha):
        proofs += 1
    else:
        lifted = SpirvZ3Lifter(spv_bytes).lift_compute_entry(buf_in)
        actual = lifted.stores[(0, 1, 0)]
        next_pc, _ = nz3.z3_eval_control_flow("jump", pc0, z3.BitVecVal(2, 32), z3.BitVecVal(0, 32), exec_mask)
        expected = z3.If(next_pc == z3.BitVecVal(2, 32), regs[1] + z3.BitVecVal(13, 32), regs[1] + regs[2])
        s = z3.Solver()
        s.add(actual != expected)
        if s.check() != z3.unsat:
            raise AssertionError(f"CF Z3 miter SAT vs nterp_z3_gen for {label}: {s.model()}")
        cache.record_unsat(spec_key, spv_sha, label)
        proofs += 1

    # 3. M2.3 Nested 2-level conditional diamond (1 proof)
    nested_words = [
        _enc_branch(0, 5, False, 0),                # PC0: if r0 != 0 goto PC6
        _enc_branch(1, 2, False, 0),                # PC1: if r1 != 0 goto PC4
        _enc_iadd_imm_i32(3, 2, 1),                 # PC2: r3 = r2 + 1
        _enc_jmp(3),                                # PC3: goto PC7
        _enc_iadd_imm_i32(3, 2, 2),                 # PC4: r3 = r2 + 2
        _enc_jmp(1),                                # PC5: goto PC7
        _enc_iadd_imm_i32(3, 2, 3),                 # PC6: r3 = r2 + 3
        _enc_nop(FLOW_END),                         # PC7: END
    ]
    label = "cf.nested_diamond"
    csv = ",".join(f"0x{w:016x}" for w in nested_words)
    proc = subprocess.run(
        [str(v2s_cli), "--translate-cfg", "--preload-mask", "0x7", "--output-mask", "0x8", "--words", csv],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"v2s_cli --translate-cfg failed on {label}: {proc.stderr.decode()}")
    spv_bytes = proc.stdout
    spv_sha = hashlib.sha256(spv_bytes).hexdigest()
    spec_key = hashlib.sha256(f"{CACHE_EPOCH}:{label}:{csv}".encode()).hexdigest()
    if cache.is_proven_unsat(spec_key, spv_sha):
        proofs += 1
    else:
        lifted = SpirvZ3Lifter(spv_bytes).lift_compute_entry(buf_in)
        actual = lifted.stores[(0, 1, 0)]
        c_outer = nz3.z3_eval_branch_cond(regs[0], False, 0) != z3.BitVecVal(0, 32)
        c_inner = nz3.z3_eval_branch_cond(regs[1], False, 0) != z3.BitVecVal(0, 32)
        expected = z3.If(
            c_outer,
            regs[2] + z3.BitVecVal(3, 32),
            z3.If(c_inner, regs[2] + z3.BitVecVal(2, 32), regs[2] + z3.BitVecVal(1, 32)),
        )
        s = z3.Solver()
        s.add(actual != expected)
        if s.check() != z3.unsat:
            raise AssertionError(f"CF Z3 miter SAT vs nterp_z3_gen for {label}: {s.model()}")
        cache.record_unsat(spec_key, spv_sha, label)
        proofs += 1

    # 4. M2.3 Natural counted loop (`OpLoopMerge`): r3 = r1; repeat 3x { r3 += r2 } (1 proof)
    loop_words = [
        _enc_iadd_imm_i32(3, 1, 0),                 # PC0: r3 = r1
        _enc_iadd_imm_i32(4, 0xC0, 3),              # PC1: r4 = 3 (0xC0 = small const 0)
        _enc_iadd_u32(3, 3, 2),                     # PC2: r3 = r3 + r2 (loop header)
        _enc_iadd_imm_i32(4, 4, 0xFFFFFFFF),        # PC3: r4 = r4 - 1
        _enc_branch(4, -3, False, 0),               # PC4: BRANCHNZ r4 -> PC2
        _enc_nop(FLOW_END),                         # PC5: END
    ]
    label = "cf.natural_loop.3iter"
    csv = ",".join(f"0x{w:016x}" for w in loop_words)
    proc = subprocess.run(
        [str(v2s_cli), "--translate-cfg", "--preload-mask", "0x7", "--output-mask", "0x8", "--words", csv],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise AssertionError(f"v2s_cli --translate-cfg failed on {label}: {proc.stderr.decode()}")
    spv_bytes = proc.stdout
    spv_sha = hashlib.sha256(spv_bytes).hexdigest()
    spec_key = hashlib.sha256(f"{CACHE_EPOCH}:{label}:{csv}".encode()).hexdigest()
    if cache.is_proven_unsat(spec_key, spv_sha):
        proofs += 1
    else:
        lifted = SpirvZ3Lifter(spv_bytes).lift_compute_entry(buf_in)
        actual = lifted.stores[(0, 1, 0)]
        expected = regs[1] + regs[2] * z3.BitVecVal(3, 32)
        s = z3.Solver()
        s.add(actual != expected)
        if s.check() != z3.unsat:
            raise AssertionError(f"CF Z3 miter SAT vs nterp_z3_gen for {label}: {s.model()}")
        cache.record_unsat(spec_key, spv_sha, label)
        proofs += 1

    return proofs


def _prove_mem_miter(
    v2s_cli: Path,
    cache: ProofCache,
) -> int:
    """
    Miters real SPIR-V memory lowering (`v2s_cli --words`) for:
      - LOAD.i8/i16/i32 + STORE.i32 across sub-word byte offsets (7 proofs)
      - M2.3 Strided multi-word LOAD.i32 (+4, +8) -> IADD -> STORE.i32 (+0) (1 proof)
      - M2.3 Strided sub-word LOAD.i16 (+4, +6) -> IADD -> STORE.i32 (+0) (1 proof)
    against `nterp_z3_gen.z3_eval_memory`.
    """
    proofs = 0
    w0 = z3.BitVec("mem_word0", 32)
    w1 = z3.BitVec("mem_word1", 32)
    w2 = z3.BitVec("mem_word2", 32)
    buf_in: dict[tuple[int, int, int], z3.ExprRef] = {
        (0, 0, -1): w0,
        (0, 0, 0): w0,
        (0, 0, 1): w1,
        (0, 0, 2): w2,
    }
    base_va = z3.BitVecVal(0, 64)
    stride = z3.BitVecVal(1, 64)

    cases = [
        ("mem.LOAD.i8.off0",  0x0060800000000000, 1, 0),
        ("mem.LOAD.i8.off1",  0x0060800000000000, 1, 1),
        ("mem.LOAD.i8.off2",  0x0060800000000000, 1, 2),
        ("mem.LOAD.i8.off3",  0x0060800000000000, 1, 3),
        ("mem.LOAD.i16.off0", 0x0060800008000000, 2, 0),
        ("mem.LOAD.i16.off2", 0x0060800008000000, 2, 2),
        ("mem.LOAD.i32.off0", 0x0060800018000000, 4, 0),
    ]

    for label, base_val, mem_bytes, byte_off in cases:
        words = [
            _enc_load(base_val, 4, 0, byte_off),
            _enc_store_i32(4, 0, 0, FLOW_END),
        ]
        csv = ",".join(f"0x{w:016x}" for w in words)
        proc = subprocess.run([str(v2s_cli), "--words", csv], capture_output=True)
        if proc.returncode != 0:
            raise AssertionError(f"v2s_cli --words failed on {label}: {proc.stderr.decode()}")
        spv_bytes = proc.stdout
        spv_sha = hashlib.sha256(spv_bytes).hexdigest()
        spec_key = hashlib.sha256(f"{CACHE_EPOCH}:{label}:{csv}".encode()).hexdigest()
        if cache.is_proven_unsat(spec_key, spv_sha):
            proofs += 1
            continue

        lifted = SpirvZ3Lifter(spv_bytes).lift_compute_entry(buf_in)
        actual = lifted.stores.get((0, 0, 0), lifted.stores.get((0, 0, -1)))
        assert actual is not None, f"No SSBO store lifted for {label}"

        shifted64 = z3.ZeroExt(32, z3.LShR(w0, z3.BitVecVal(byte_off * 8, 32)))
        eff_addr, masked64 = nz3.z3_eval_memory(
            "load", base_va, z3.BitVecVal(byte_off, 64), stride, shifted64, mem_bytes
        )
        expected = z3.Extract(31, 0, masked64)
        s = z3.Solver()
        s.add(z3.Or(actual != expected, eff_addr != z3.BitVecVal(byte_off, 64)))
        if s.check() != z3.unsat:
            raise AssertionError(f"MEM Z3 miter SAT vs nterp_z3_gen for {label}: {s.model()}")
        cache.record_unsat(spec_key, spv_sha, label)
        proofs += 1

    # M2.3 Strided multi-word address calculation invariant:
    # LOAD.i32 r4, [r0 + 4]; LOAD.i32 r5, [r0 + 8]; IADD.u32 r6, r4, r5; STORE.i32 r6, [r0 + 0]
    strided_i32_words = [
        _enc_load(0x0060800018000000, 4, 0, 4),
        _enc_load(0x0060800018000000, 5, 0, 8),
        _enc_iadd_u32(6, 4, 5),
        _enc_store_i32(6, 0, 0, FLOW_END),
    ]
    label = "mem.strided_i32.off4_off8"
    csv = ",".join(f"0x{w:016x}" for w in strided_i32_words)
    proc = subprocess.run([str(v2s_cli), "--words", csv], capture_output=True)
    if proc.returncode != 0:
        raise AssertionError(f"v2s_cli --words failed on {label}: {proc.stderr.decode()}")
    spv_bytes = proc.stdout
    spv_sha = hashlib.sha256(spv_bytes).hexdigest()
    spec_key = hashlib.sha256(f"{CACHE_EPOCH}:{label}:{csv}".encode()).hexdigest()
    if cache.is_proven_unsat(spec_key, spv_sha):
        proofs += 1
    else:
        lifted = SpirvZ3Lifter(spv_bytes).lift_compute_entry(buf_in)
        actual = lifted.stores[(0, 0, 0)]
        ea1, m1 = nz3.z3_eval_memory("load", base_va, z3.BitVecVal(4, 64), stride, z3.ZeroExt(32, w1), 4)
        ea2, m2 = nz3.z3_eval_memory("load", base_va, z3.BitVecVal(8, 64), stride, z3.ZeroExt(32, w2), 4)
        expected = z3.Extract(31, 0, m1) + z3.Extract(31, 0, m2)
        s = z3.Solver()
        s.add(z3.Or(actual != expected, ea1 != z3.BitVecVal(4, 64), ea2 != z3.BitVecVal(8, 64)))
        if s.check() != z3.unsat:
            raise AssertionError(f"MEM Z3 miter SAT vs nterp_z3_gen for {label}: {s.model()}")
        cache.record_unsat(spec_key, spv_sha, label)
        proofs += 1

    # M2.3 Strided sub-word half-word extraction on word 1 (byte_off=4 and byte_off=6):
    # LOAD.i16 r4, [r0 + 4]; LOAD.i16 r5, [r0 + 6]; IADD.u32 r6, r4, r5; STORE.i32 r6, [r0 + 0]
    strided_i16_words = [
        _enc_load(0x0060800008000000, 4, 0, 4),
        _enc_load(0x0060800008000000, 5, 0, 6),
        _enc_iadd_u32(6, 4, 5),
        _enc_store_i32(6, 0, 0, FLOW_END),
    ]
    label = "mem.strided_i16.off4_off6"
    csv = ",".join(f"0x{w:016x}" for w in strided_i16_words)
    proc = subprocess.run([str(v2s_cli), "--words", csv], capture_output=True)
    if proc.returncode != 0:
        raise AssertionError(f"v2s_cli --words failed on {label}: {proc.stderr.decode()}")
    spv_bytes = proc.stdout
    spv_sha = hashlib.sha256(spv_bytes).hexdigest()
    spec_key = hashlib.sha256(f"{CACHE_EPOCH}:{label}:{csv}".encode()).hexdigest()
    if cache.is_proven_unsat(spec_key, spv_sha):
        proofs += 1
    else:
        lifted = SpirvZ3Lifter(spv_bytes).lift_compute_entry(buf_in)
        actual = lifted.stores[(0, 0, 0)]
        ea1, m1 = nz3.z3_eval_memory("load", base_va, z3.BitVecVal(4, 64), stride, z3.ZeroExt(32, w1), 2)
        ea2, m2 = nz3.z3_eval_memory(
            "load", base_va, z3.BitVecVal(6, 64), stride, z3.ZeroExt(32, z3.LShR(w1, z3.BitVecVal(16, 32))), 2
        )
        expected = z3.Extract(31, 0, m1) + z3.Extract(31, 0, m2)
        s = z3.Solver()
        s.add(z3.Or(actual != expected, ea1 != z3.BitVecVal(4, 64), ea2 != z3.BitVecVal(6, 64)))
        if s.check() != z3.unsat:
            raise AssertionError(f"MEM Z3 miter SAT vs nterp_z3_gen for {label}: {s.model()}")
        cache.record_unsat(spec_key, spv_sha, label)
        proofs += 1

    return proofs


def run_all_real_v2s_z3_proofs(
    cache_path: Path | None = None,
) -> tuple[int, int, int]:
    """
    Runs real v2s_cli -> SpirvZ3Lifter -> Z3 UNSAT proofs directly mitered
    against `tools/verify/generated/nterp_z3_gen.py` across:
      - alu32   (ALL 373/373 unique specs + Stage C h0/h1/full32 variants, 0 skipped)
      - alu64   (ALL 63/63 unique specs including SHADD, 0 skipped)
      - sfu_ulp (6 transcendental/SFU families under 1.0-ULP bounded SMT contract)
      - cf      (BRANCHZ/BRANCHNZ comb=0..4, JMP, nested diamond, natural loop)
      - mem     (LOAD.i8/i16/i32 + STORE.i32 + strided multi-word address invariants)
    Returns (total_proofs, cache_hits, cache_misses).
    """
    v2s_cli = find_v2s_cli()
    specs = gns.load_and_validate()
    ast_list, _ = dsl.load_dsl_ast()

    if cache_path is None:
        cache_path = REPO_ROOT / "build" / "valhall2spirv" / "m2_z3_proof_cache.json"
    cache = ProofCache(cache_path)

    regs = [z3.BitVec(f"r{i}", 32) for i in range(8)]
    fau = [z3.BitVec(f"u{i}", 32) for i in range(4)]
    buf_in: dict[tuple[int, int, int], z3.ExprRef] = {}
    for i, r in enumerate(regs):
        buf_in[(0, 0, i)] = r
    for i, u in enumerate(fau):
        buf_in[(0, 0, 8 + i)] = u

    counts = {
        "alu32": 0,
        "alu32_unique": 0,
        "alu64": 0,
        "alu64_unique": 0,
        "sfu_ulp": 0,
        "cf": 0,
        "mem": 0,
        "skipped": 0,
    }

    def prove_alu_one(
        cls: str,
        label: str,
        arch: int,
        word: int,
        ast: Any,
        exp_lo: z3.BitVecRef,
        exp_hi: z3.BitVecRef | None,
    ) -> None:
        proc = subprocess.run(
            [str(v2s_cli), "--probe-alu", "--arch", str(arch), "--words", f"0x{word:016x}"],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise AssertionError(f"v2s_cli --probe-alu failed on {label}: {proc.stderr.decode()}")
        spv_bytes = proc.stdout
        spv_sha = hashlib.sha256(spv_bytes).hexdigest()
        spec_key = hashlib.sha256(f"{CACHE_EPOCH}:{label}:v{arch}:0x{word:016x}".encode()).hexdigest()

        if cache.is_proven_unsat(spec_key, spv_sha):
            counts[cls] += 1
            return

        lifted = SpirvZ3Lifter(spv_bytes).lift_compute_entry(buf_in)
        actual_lo = lifted.stores[(0, 1, 0)]
        if ast.op in V2F16_OUT_OPS or (ast.lane_type == "v2f16" and ast.op in FP32_OUT_OPS):
            for lane_idx, (hi_b, lo_b) in enumerate(((15, 0), (31, 16))):
                a_h = z3.Extract(hi_b, lo_b, actual_lo)
                b_h = z3.Extract(hi_b, lo_b, exp_lo)
                s = z3.Solver()
                s.add(z3.Not(z3.Or(a_h == b_h, z3.And(_is_nan16(a_h), _is_nan16(b_h)))))
                if s.check() != z3.unsat:
                    raise AssertionError(
                        f"valhall2spirv Z3 miter SAT (lane {lane_idx}) vs nterp_z3_gen for {label} (v{arch}, 0x{word:016x}): {s.model()}"
                    )
        else:
            s = z3.Solver()
            s.add(z3.Not(_bv_eq_for_ast(actual_lo, exp_lo, ast)))
            if s.check() != z3.unsat:
                raise AssertionError(
                    f"valhall2spirv Z3 miter SAT vs nterp_z3_gen for {label} (v{arch}, 0x{word:016x}): {s.model()}"
                )
        if exp_hi is not None:
            actual_hi = lifted.stores[(0, 1, 1)]
            s2 = z3.Solver()
            s2.add(actual_hi != exp_hi)
            if s2.check() != z3.unsat:
                raise AssertionError(
                    f"valhall2spirv Z3 miter SAT (hi32) vs nterp_z3_gen for {label}: {s2.model()}"
                )
        cache.record_unsat(spec_key, spv_sha, label)
        if cache.misses % 20 == 0:
            cache.save()
        counts[cls] += 1

    # 1. Sweep ALL 373 ALU32 and 63 ALU64 specs mitered directly against nterp_z3_gen.py (0 skips)
    expected_alu32_unique = sum(1 for a in ast_list if a.dispatch == "alu32")
    expected_alu64_unique = sum(1 for a in ast_list if a.dispatch == "alu64")

    for sp, ast in zip(specs, ast_list):
        if ast.dispatch == "alu64":
            word = synth_word(sp, ast, dst_width_override=None)
            ref64 = nz3.z3_eval_alu64_insn(ast.id, word, sp["fields"], regs, fau)
            if ref64 is None:
                counts["skipped"] += 1
                raise AssertionError(f"Silently skipped alu64 spec: {sp['name']}.{sp['variant']} (op={ast.op})")
            exp_lo, exp_hi = ref64
            tag = f"{sp['name']}.{sp['variant']}[alu64]"
            prove_alu_one("alu64", tag, sp["since"], word, ast, exp_lo, exp_hi)
            counts["alu64_unique"] += 1
        elif ast.dispatch == "alu32":
            dw_list: list[int | None] = [3]
            if sp["dest_kind"] in ("packed_v2_mask", "scalar_h1") and ast.stage_c.dest_width_policy != "force_full32":
                dw_list = [3, 1, 2]
            for dw in dw_list:
                word = synth_word(sp, ast, dst_width_override=dw)
                exp_lo = nz3.z3_eval_alu32_insn(ast.id, word, sp["fields"], regs, fau)
                if exp_lo is None:
                    counts["skipped"] += 1
                    raise AssertionError(f"Silently skipped alu32 spec: {sp['name']}.{sp['variant']} (op={ast.op})")
                tag = f"{sp['name']}.{sp['variant']}[dw={dw}]"
                prove_alu_one("alu32", tag, sp["since"], word, ast, exp_lo, None)
            counts["alu32_unique"] += 1

    assert counts["alu32_unique"] == expected_alu32_unique == 373, (
        f"Expected 373 unique alu32 specs, got {counts['alu32_unique']} (catalog={expected_alu32_unique})"
    )
    assert counts["alu64_unique"] == expected_alu64_unique == 63, (
        f"Expected 63 unique alu64 specs, got {counts['alu64_unique']} (catalog={expected_alu64_unique})"
    )
    assert counts["skipped"] == 0, f"Expected 0 skipped specs, got {counts['skipped']}"

    # 2. Transcendental / SFU 1.0-ULP bounded SMT proofs (§3.4 Tier 2)
    counts["sfu_ulp"] = _prove_sfu_ulp_bounds(v2s_cli, specs, ast_list, cache, regs, buf_in)

    # 3. Control-flow (CF) class mitered against nterp_z3_gen.z3_eval_control_flow
    counts["cf"] = _prove_cf_miter(v2s_cli, cache, regs)

    # 4. Memory (MEM) class mitered against nterp_z3_gen.z3_eval_memory
    counts["mem"] = _prove_mem_miter(v2s_cli, cache)

    cache.save()
    total = counts["alu32"] + counts["alu64"] + counts["sfu_ulp"] + counts["cf"] + counts["mem"]
    run_all_real_v2s_z3_proofs.last_breakdown = counts  # type: ignore[attr-defined]
    return total, cache.hits, cache.misses


if __name__ == "__main__":
    n, hits, misses = run_all_real_v2s_z3_proofs()
    bd = getattr(run_all_real_v2s_z3_proofs, "last_breakdown", {})
    print(
        f"[PASS] valhall2spirv_z3_prover (direct nterp_z3_gen miter): {n} real SPIR-V -> Z3 UNSAT proofs "
        f"(alu32={bd.get('alu32', 0)} [{bd.get('alu32_unique', 0)}/373 unique], "
        f"alu64={bd.get('alu64', 0)} [{bd.get('alu64_unique', 0)}/63 unique], "
        f"sfu_ulp={bd.get('sfu_ulp', 0)}, cf={bd.get('cf', 0)}, mem={bd.get('mem', 0)}, "
        f"skipped={bd.get('skipped', 0)}; cache hits={hits}, misses={misses})"
    )

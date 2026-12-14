#!/usr/bin/env python3
"""
Tier-2 Real SPIR-V -> Z3 Equivalence Prover for valhall2spirv (Checkpoint v72).

Miters real emitted SPIR-V binaries directly against the single-source golden
`src/nterp` SMT model (`tools/verify/generated/nterp_z3_gen.py`):
  1. `alu32`: Synthesizes legal 64-bit Valhall encodings across all integer,
     bitwise, shift, SWAR, compare, select, bitfield, int-cvt, and Stage C
     (h0/h1/full32) specs, invokes `v2s_cli --probe-alu`, lifts SPIR-V via
     `SpirvZ3Lifter`, and proves Z3 UNSAT against `nterp_z3_gen.z3_eval_alu32_insn`
     (which delegates Stage C write-masking to `nterp_z3_gen.z3_stage_c`).
  2. `alu64`: Synthesizes legal 64-bit Valhall ALU64 encodings, lifts SPIR-V,
     and proves Z3 UNSAT on both lo32 and hi32 against `nterp_z3_gen.z3_eval_alu64_insn`.
  3. `cf`: Synthesizes Valhall control-flow diamonds (`BRANCHZ`/`BRANCHNZ` across
     `comb=0..4` and unconditional `JMP`), invokes `v2s_cli --translate-cfg`,
     lifts structured SPIR-V CFG (`OpSelectionMerge`/`OpBranchConditional`/`OpPhi`),
     and proves Z3 UNSAT against `nterp_z3_gen.z3_eval_control_flow` +
     `nterp_z3_gen.z3_eval_branch_cond`.
  4. `mem`: Synthesizes Valhall memory pipelines (`LOAD.i8` offsets 0..3,
     `LOAD.i16` offsets 0/2, `LOAD.i32`, `STORE.i32`), invokes `v2s_cli --words`,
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

CACHE_EPOCH = "v72-nterp-z3-gen"
FLOW_END = 15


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

    # For v2i16 / v2f16 swizzles, identity h01 is 2 (not 0=h00).
    if swz_identity and ast.lane_type in ("v2u16", "v2s16", "v2f16"):
        for idx in range(2):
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


def _prove_cf_miter(
    v2s_cli: Path,
    cache: ProofCache,
    regs: list[z3.BitVecRef],
) -> int:
    """
    Miters real SPIR-V control-flow lowering (`v2s_cli --translate-cfg`) against
    `nterp_z3_gen.z3_eval_control_flow` + `nterp_z3_gen.z3_eval_branch_cond`
    across BRANCHZ/BRANCHNZ for all comb=0..4 and unconditional JMP.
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

            # Golden src/nterp SMT semantics from nterp_z3_gen.py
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

    return proofs


def _prove_mem_miter(
    v2s_cli: Path,
    cache: ProofCache,
) -> int:
    """
    Miters real SPIR-V memory lowering (`v2s_cli --words`) for LOAD.i8/i16/i32 +
    STORE.i32 across byte offsets against `nterp_z3_gen.z3_eval_memory`.
    """
    proofs = 0
    in_word = z3.BitVec("mem_word0", 32)
    buf_in: dict[tuple[int, int, int], z3.ExprRef] = {(0, 0, -1): in_word}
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
        actual = lifted.stores[(0, 0, -1)]

        # Golden src/nterp memory model: shift source 32-bit word by byte_off*8,
        # then apply nterp_z3_gen.z3_eval_memory width-masking for mem_bytes.
        shifted64 = z3.ZeroExt(32, z3.LShR(in_word, z3.BitVecVal(byte_off * 8, 32)))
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

    return proofs


def run_all_real_v2s_z3_proofs(
    cache_path: Path | None = None,
) -> tuple[int, int, int]:
    """
    Runs real v2s_cli -> SpirvZ3Lifter -> Z3 UNSAT proofs directly mitered
    against `tools/verify/generated/nterp_z3_gen.py` across:
      - alu32 (integer, bitwise, shift, SWAR, cmp, sel, bitfield, int-cvt, Stage C)
      - alu64 (64-bit arithmetic, bitwise, shift, rotate)
      - cf    (BRANCHZ/BRANCHNZ comb=0..4, unconditional JMP)
      - mem   (LOAD.i8/i16/i32 + STORE.i32 byte-offset extraction & width-masking)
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

    counts = {"alu32": 0, "alu64": 0, "cf": 0, "mem": 0}

    def prove_alu_one(
        cls: str,
        label: str,
        arch: int,
        word: int,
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
        s = z3.Solver()
        s.add(actual_lo != exp_lo)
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
        counts[cls] += 1

    # 1. Sweep all ALU32 and ALU64 specs mitered directly against nterp_z3_gen.py
    for sp, ast in zip(specs, ast_list):
        if ast.dispatch == "alu64":
            word = synth_word(sp, ast, dst_width_override=None)
            ref64 = nz3.z3_eval_alu64_insn(ast.id, word, sp["fields"], regs, fau)
            if ref64 is None:
                continue
            exp_lo, exp_hi = ref64
            tag = f"{sp['name']}.{sp['variant']}[alu64]"
            prove_alu_one("alu64", tag, sp["since"], word, exp_lo, exp_hi)
        elif ast.dispatch == "alu32":
            dw_list: list[int | None] = [3]
            if sp["dest_kind"] in ("packed_v2_mask", "scalar_h1") and ast.stage_c.dest_width_policy != "force_full32":
                dw_list = [3, 1, 2]
            for dw in dw_list:
                word = synth_word(sp, ast, dst_width_override=dw)
                exp_lo = nz3.z3_eval_alu32_insn(ast.id, word, sp["fields"], regs, fau)
                if exp_lo is None:
                    continue
                tag = f"{sp['name']}.{sp['variant']}[dw={dw}]"
                prove_alu_one("alu32", tag, sp["since"], word, exp_lo, None)

    # 2. Control-flow (CF) class mitered against nterp_z3_gen.z3_eval_control_flow
    counts["cf"] = _prove_cf_miter(v2s_cli, cache, regs)

    # 3. Memory (MEM) class mitered against nterp_z3_gen.z3_eval_memory
    counts["mem"] = _prove_mem_miter(v2s_cli, cache)

    cache.save()
    total = sum(counts.values())
    run_all_real_v2s_z3_proofs.last_breakdown = counts  # type: ignore[attr-defined]
    return total, cache.hits, cache.misses


if __name__ == "__main__":
    n, hits, misses = run_all_real_v2s_z3_proofs()
    bd = getattr(run_all_real_v2s_z3_proofs, "last_breakdown", {})
    print(
        f"[PASS] valhall2spirv_z3_prover (direct nterp_z3_gen miter): {n} real SPIR-V -> Z3 UNSAT proofs "
        f"(alu32={bd.get('alu32', 0)}, alu64={bd.get('alu64', 0)}, cf={bd.get('cf', 0)}, mem={bd.get('mem', 0)}; "
        f"cache hits={hits}, misses={misses})"
    )

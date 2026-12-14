#!/usr/bin/env python3
"""Tier-4 Full-ISA + Real-Corpus Differential Fuzzer for valhall2spirv (Checkpoint v72).

Combines two complementary fuzzing engines in continuous (`--duration-sec`) or
fixed-count (`--iterations`) mode:
  1. Spec-driven Full-ISA CFG Differential Lockstep Fuzzing:
     - Loads legal Valhall v11 encoders directly from `specs/valhall_v9_v14` across
       integer ALU, SWAR (v2i16/v4i8), bitwise, shifts/rotates, compare/select/mux,
       int conversions, bit-exact FP sign/abs, and 64-bit ALU64.
     - Embeds randomized multi-ISA instruction streams inside 9 CFG topologies:
         1. straight_ssa        - Straight-line ALU (zero OpVariable fast path)
         2. diamond             - If/else diamond (BRANCHZ/BRANCHNZ, comb 0..4)
         3. nested_diamond      - 2-level nested if/else diamonds
         4. natural_loop        - Single bounded natural loop
         5. nested_loop         - 2-level nested bounded natural loops
         6. loop_break_continue - Loop with break + continue (synthetic latch)
         7. early_flow_end      - Early FLOW_END inside a loop (multi-exit)
         8. irreducible_2entry  - Classic 2-entry irreducible SCC
         9. alu64_diamond_loop  - 64-bit register-pair ALU64 in diamond/loop CFG
     - Every shader must translate cleanly, pass `spirv-val --target-env vulkan1.3`,
       and match `src/nterp` vs host Lavapipe register-for-register bit-for-bit.
  2. Real Mali Hardware Corpus + Mutation Fuzzing (`--corpus`):
     - Seeds from `src/nterp/tests/fixtures/valhall_corpus_v10_v12.bin` (57 real
       Mali v10..v12 shaders in NVHC format).
     - Applies window slicing, bit flips, field mutations, instruction swaps, and
       cross-shader splicing; verifies zero crashes, zero hangs, and zero
       `spirv-val` failures (mutated unsupported/illegal ops must return a clean
       `VhCfgStatus` error code, never `ErrInternal`).

On any failure, saves the reproducer JSON to `--save-failures` and optionally
invokes `tools/verify/ddmin.py` to shrink it automatically.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import gen_nterp_spec as gns  # noqa: E402
import nterp_dsl as dsl  # noqa: E402

FLOW_END = 15

# Bit-exact Valhall v11 integer/bitwise/shift/SWAR/cmp/sel/cvt/alu64 ops safe for
# arbitrary 32-bit/64-bit register bit-patterns in Lavapipe vs src/nterp lockstep.
SAFE_FUZZ_ALU32_OPS = frozenset({
    "iadd", "iadd_imm", "isub", "imul", "iabs", "hadd", "shadd", "idpadd",
    "and", "or", "xor", "and_imm", "or_imm", "xor_imm", "not",
    "mov", "mov_imm", "swz", "mkvec",
    "lshift", "lshift_or", "lshift_and", "lshift_xor",
    "rshift", "rshift_or", "rshift_and", "rshift_xor",
    "arshift", "arshift_or", "arshift_and", "arshift_xor",
    "lrot", "lrot_or", "lrot_and", "lrot_xor",
    "rrot", "rrot_or", "rrot_and", "rrot_xor",
    "clz", "popcount", "bitrev",
    "icmp", "csel", "mux",
    "s8_to_s32", "u8_to_u32", "s16_to_s32", "u16_to_u32",
    "v2s8_to_v2s16", "v2u8_to_v2u16",
    "fabs", "fneg",
})

SAFE_FUZZ_ALU64_OPS = frozenset({
    "iadd", "isub", "imul", "and", "or", "xor", "not", "mov",
    "lshift", "lshift_or", "lshift_and", "lshift_xor",
    "rshift", "rshift_or", "rshift_and", "rshift_xor",
    "arshift", "arshift_or", "arshift_and", "arshift_xor",
    "lrot", "lrot_or", "lrot_and", "lrot_xor",
    "rrot", "rrot_or", "rrot_and", "rrot_xor",
})


def load_v11_fuzz_specs() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load legal Valhall v11 ALU32 and ALU64 specs directly from specs/valhall_v9_v14."""
    specs = gns.load_and_validate()
    ast_list, _ = dsl.load_dsl_ast()
    alu32_specs: List[Dict[str, Any]] = []
    alu64_specs: List[Dict[str, Any]] = []
    for sp, ast in zip(specs, ast_list):
        if not (sp["since"] <= 11 <= sp["until"]):
            continue
        if ast.dispatch == "alu32" and ast.op in SAFE_FUZZ_ALU32_OPS:
            if ast.op == "csel" and ast.lane_type in ("f32", "v2f16", "f16"):
                continue
            # Exclude ops that require 4 register sources when src_pos[3] isn't a plain GPR slot
            alu32_specs.append({"sp": sp, "ast": ast, "label": f"{sp['name']}.{sp['variant']}"})
        elif ast.dispatch == "alu64" and ast.op in SAFE_FUZZ_ALU64_OPS:
            alu64_specs.append({"sp": sp, "ast": ast, "label": f"{sp['name']}.{sp['variant']}"})
    return alu32_specs, alu64_specs


def load_nvhc_corpus(path: str) -> List[Tuple[int, str, List[int]]]:
    """Load real Mali shaders from an NVHC v1 binary corpus (valhall_corpus_v10_v12.bin)."""
    entries: List[Tuple[int, str, List[int]]] = []
    with open(path, "rb") as f:
        hdr = f.read(12)
        if len(hdr) < 12 or hdr[:4] != b"NVHC":
            raise ValueError(f"Invalid NVHC corpus magic in {path}")
        version, num_entries = struct.unpack("<II", hdr[4:12])
        if version != 1:
            raise ValueError(f"Unsupported NVHC corpus version {version}")
        for _ in range(num_entries):
            eh = f.read(8)
            if len(eh) < 8:
                break
            arch, name_len, _res, num_insns = struct.unpack("<BBHI", eh)
            name = f.read(name_len).decode("utf-8", errors="replace")
            raw = f.read(num_insns * 8)
            if len(raw) < num_insns * 8:
                break
            words = list(struct.unpack(f"<{num_insns}Q", raw))
            if words:
                entries.append((arch, name, words))
    return entries


# Verified Valhall v11 core control-flow & loop-counter encoders
def enc_nop(flow: int = 0) -> int:
    return 0x0000C00000000000 | ((flow & 0xF) << 59)


def enc_mov_i32(dst: int, src0: int, flow: int = 0) -> int:
    return (
        0x0091C00000000000
        | ((flow & 0xF) << 59)
        | ((dst & 0x3F) << 40)
        | (src0 & 0xFF)
    )


def enc_iadd_u32(dst: int, src0: int, src1: int, flow: int = 0) -> int:
    return (
        0x00A0C00000000000
        | ((flow & 0xF) << 59)
        | ((dst & 0x3F) << 40)
        | ((src1 & 0xFF) << 8)
        | (src0 & 0xFF)
    )


def enc_iadd_imm_i32(dst: int, src0: int, imm32: int, flow: int = 0) -> int:
    return (
        0x0110C00000000000
        | ((flow & 0xF) << 59)
        | ((dst & 0x3F) << 40)
        | ((imm32 & 0xFFFFFFFF) << 8)
        | (src0 & 0xFF)
    )


def enc_icmp_s32(dst: int, src0: int, src1: int, cmpf: int, flow: int = 0) -> int:
    return (
        0x00F8C00000C00000
        | ((flow & 0xF) << 59)
        | ((dst & 0x3F) << 40)
        | ((cmpf & 7) << 32)
        | ((src1 & 0xFF) << 8)
        | (src0 & 0xFF)
    )


def enc_branch(
    src0: int, rel_from_next: int, is_z: bool, comb: int = 0, flow: int = 0
) -> int:
    return (
        0x001FC00000000000
        | ((flow & 0xF) << 59)
        | ((comb & 7) << 37)
        | ((1 if is_z else 0) << 36)
        | ((rel_from_next & 0x07FFFFFF) << 8)
        | (src0 & 0xFF)
    )


def enc_jmp(rel_from_next: int, flow: int = 0) -> int:
    return enc_branch(0xC0, rel_from_next, True, 0, flow)


def synth_spec_insn(
    rng: random.Random,
    entry: Dict[str, Any],
    dst: int,
    read_regs: List[int],
    flow: int = 0,
) -> int:
    """Synthesize a legal 64-bit Valhall v11 instruction from a spec entry with randomized operands/modifiers."""
    sp = entry["sp"]
    ast = entry["ast"]
    fields = sp["fields"]
    word = sp["value"] | sp["reserved_one"]
    mask = sp["mask"] | sp["reserved_zero"] | sp["reserved_one"]

    # Place dst and source register slots
    dyn = (dst & 0x3F) << 40
    for idx in range(4):
        pos = fields["src_pos"][idx]
        if pos != 255:
            r = rng.choice(read_regs)
            # Exercise Valhall register-discard bit (^rN, 0x40..0x7F) on ~20% of GPR reads
            if r < 64 and rng.random() < 0.20:
                r |= 0x40
            dyn |= (r & 0xFF) << pos

    if fields["imm_w"] > 0 and fields["imm_pos"] != 255:
        imm = rng.randint(-512, 512) & ((1 << fields["imm_w"]) - 1)
        dyn |= imm << fields["imm_pos"]
    elif ast.op in ("iadd_imm", "and_imm", "or_imm", "xor_imm", "mov_imm"):
        imm = rng.randint(-512, 512) & 0xFFFFFFFF
        dyn |= imm << 8

    if fields["cmpf_pos"] != 255 and fields["cmpf_w"] > 0:
        dyn |= rng.randint(0, 5) << fields["cmpf_pos"]
        # Result type bits [31:30]: 0 (i1), 1 (f1), 2 (m1) — only for ICMP/FCMP, not CSEL (which uses bits [31:24] for src3)
        if ast.op != "csel":
            dyn |= rng.choice([0, 1, 2]) << 30
    if fields["muxf_pos"] != 255:
        dyn |= rng.randint(0, 3) << fields["muxf_pos"]

    word = (word & mask) | (dyn & ~mask)

    # Set valid swizzles (identity h01=2 or randomized legal lane swizzles for v2i16)
    if ast.lane_type in ("v2u16", "v2s16", "v2f16"):
        for idx in range(2):
            pos = fields["swz_pos"][idx]
            w = fields["swz_w"][idx]
            if pos != 255 and w >= 2:
                sm = ((1 << w) - 1) << pos
                if (mask & sm) == 0:
                    sw_val = rng.choice([0, 1, 2, 3])
                    word = (word & ~sm) | (sw_val << pos)

    # Randomize Stage C dest_width on packed_v2_mask / scalar_h1 ops;
    # keep dest_width=3 on FULL32 f32 ops (e.g. FABS.f32/FNEG.f32) so arbitrary random
    # bit-patterns don't hit IEEE-754 implementation-defined f32->f16 NaN payload diffs.
    if fields["dest_width_pos"] != 255 and fields["dest_width_w"] >= 2:
        dw_mask = ((1 << fields["dest_width_w"]) - 1) << fields["dest_width_pos"]
        if (mask & dw_mask) == 0:
            if sp["dest_kind"] == "full32" and ast.lane_type == "f32":
                dw = 3
            else:
                dw = rng.choice([1, 2, 3])
            word = (word & ~dw_mask) | (dw << fields["dest_width_pos"])

    # Randomize not2 (bit 35) / not_res (bit 30) when supported and unmasked
    if ast.stage_a.not2 and (mask & (1 << 35)) == 0 and rng.random() < 0.35:
        word |= 1 << 35
    if ast.stage_a.not_res and (mask & (1 << 30)) == 0 and rng.random() < 0.35:
        word |= 1 << 30

    # Enforce all spec bit-field restrictions
    for bit_pos, width, allowed_mask in sp["restricts"]:
        field_mask = ((1 << width) - 1) << bit_pos
        cur_val = (word >> bit_pos) & ((1 << width) - 1)
        if not ((allowed_mask >> cur_val) & 1):
            cands = [c for c in range(1 << width) if (allowed_mask >> c) & 1]
            if cands:
                word = (word & ~field_mask) | (rng.choice(cands) << bit_pos)

    # Apply explicit flow control bits [62:59]
    word = (word & ~(0xF << 59)) | ((flow & 0xF) << 59)
    return word


def rand_alu_insn(
    rng: random.Random,
    write_regs: List[int],
    read_regs: List[int],
    alu32_specs: List[Dict[str, Any]],
    op_hist: Dict[str, int],
) -> int:
    dst = rng.choice(write_regs)
    entry = rng.choice(alu32_specs)
    op_hist[entry["label"]] = op_hist.get(entry["label"], 0) + 1
    return synth_spec_insn(rng, entry, dst, read_regs)


def gen_alu_seq(
    rng: random.Random,
    count: int,
    write_regs: List[int],
    read_regs: List[int],
    alu32_specs: List[Dict[str, Any]],
    op_hist: Dict[str, int],
) -> List[int]:
    return [rand_alu_insn(rng, write_regs, read_regs, alu32_specs, op_hist) for _ in range(count)]


def set_end(words: List[int]) -> None:
    if words:
        words[-1] = (words[-1] & ~(0xF << 59)) | (FLOW_END << 59)


class ShaderCase:
    __slots__ = (
        "topo",
        "words",
        "init_regs",
        "preload_mask",
        "output_mask",
        "trip_guard",
        "allow_clean_reject",
        "gpu_arch",
    )

    def __init__(
        self,
        topo: str,
        words: List[int],
        init_regs: List[int],
        preload_mask: int,
        output_mask: int,
        trip_guard: int = 0,
        allow_clean_reject: bool = False,
        gpu_arch: int = 11,
    ) -> None:
        self.topo = topo
        self.words = words
        self.init_regs = init_regs
        self.preload_mask = preload_mask
        self.output_mask = output_mask
        self.trip_guard = trip_guard
        self.allow_clean_reject = allow_clean_reject
        self.gpu_arch = gpu_arch


def _rand_init_u32(rng: random.Random) -> int:
    if rng.random() < 0.25:
        return rng.choice([
            0, 1, 2, 0xFFFF, 0xFFFF0000, 0x7FFFFFFF, 0x80000000,
            0xFFFFFFFF, 0x00FF00FF, 0x12345678, 0xDEADBEEF,
        ])
    return rng.randint(0, 0xFFFFFFFF)


def gen_straight_ssa(
    rng: random.Random,
    alu32_specs: List[Dict[str, Any]],
    _alu64_specs: List[Dict[str, Any]],
    op_hist: Dict[str, int],
) -> ShaderCase:
    n = rng.randint(3, 14)
    words = gen_alu_seq(rng, n, [3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7], alu32_specs, op_hist)
    words.append(enc_iadd_u32(7, 5, 6, FLOW_END))
    init = [_rand_init_u32(rng) for _ in range(8)]
    return ShaderCase("straight_ssa", words, init, 0xFF, 0xFF)


def gen_diamond(
    rng: random.Random,
    alu32_specs: List[Dict[str, Any]],
    _alu64_specs: List[Dict[str, Any]],
    op_hist: Dict[str, int],
) -> ShaderCase:
    comb = rng.choice([0, 0, 1, 2, 3, 4])
    is_z = rng.choice([True, False])
    then_body = gen_alu_seq(rng, rng.randint(1, 5), [3, 4, 5], [0, 1, 2, 3, 4, 5, 6], alu32_specs, op_hist)
    else_body = gen_alu_seq(rng, rng.randint(1, 5), [3, 4, 5], [0, 1, 2, 3, 4, 5, 6], alu32_specs, op_hist)
    tail = gen_alu_seq(rng, rng.randint(1, 3), [4, 5, 6], [1, 2, 3, 4, 5, 6], alu32_specs, op_hist)
    set_end(tail)

    words: List[int] = [enc_branch(0, len(then_body) + 1, is_z, comb)]
    words.extend(then_body)
    words.append(enc_jmp(len(else_body)))
    words.extend(else_body)
    words.extend(tail)

    init = [rng.choice([0, 1, 0x00010000, 0x00000001, 0x00010001, _rand_init_u32(rng)])]
    init.extend(_rand_init_u32(rng) for _ in range(6))
    return ShaderCase("diamond", words, init, 0x7F, 0x7F)


def gen_nested_diamond(
    rng: random.Random,
    alu32_specs: List[Dict[str, Any]],
    _alu64_specs: List[Dict[str, Any]],
    op_hist: Dict[str, int],
) -> ShaderCase:
    inner_a = gen_alu_seq(rng, rng.randint(1, 3), [4, 5], [0, 1, 2, 3, 4, 5], alu32_specs, op_hist)
    inner_b = gen_alu_seq(rng, rng.randint(1, 3), [4, 5], [0, 1, 2, 3, 4, 5], alu32_specs, op_hist)
    outer_else = gen_alu_seq(rng, rng.randint(1, 3), [4, 5], [0, 1, 2, 3, 4, 5], alu32_specs, op_hist)
    tail = gen_alu_seq(rng, rng.randint(1, 2), [5, 6], [2, 3, 4, 5, 6], alu32_specs, op_hist)
    set_end(tail)

    inner: List[int] = [enc_branch(1, len(inner_a) + 1, rng.choice([True, False]), rng.randint(0, 4))]
    inner.extend(inner_a)
    inner.append(enc_jmp(len(inner_b)))
    inner.extend(inner_b)

    words: List[int] = [enc_branch(0, len(inner) + 1, rng.choice([True, False]), rng.randint(0, 4))]
    words.extend(inner)
    words.append(enc_jmp(len(outer_else)))
    words.extend(outer_else)
    words.extend(tail)

    init = [rng.choice([0, 1, 0x00010000, 2]), rng.choice([0, 1, 0x00010001, 2])]
    init.extend(_rand_init_u32(rng) for _ in range(5))
    return ShaderCase("nested_diamond", words, init, 0x7F, 0x7F)


def gen_natural_loop(
    rng: random.Random,
    alu32_specs: List[Dict[str, Any]],
    _alu64_specs: List[Dict[str, Any]],
    op_hist: Dict[str, int],
) -> ShaderCase:
    body = gen_alu_seq(rng, rng.randint(1, 5), [1, 2, 3], [0, 1, 2, 3, 4], alu32_specs, op_hist)
    words: List[int] = [enc_branch(0, len(body) + 2, True, 0)]
    words.extend(body)
    words.append(enc_iadd_imm_i32(0, 0, -1))
    words.append(enc_jmp(-(len(body) + 3)))
    words.append(enc_iadd_u32(5, 1, 2, FLOW_END))

    init = [rng.randint(0, 10)] + [_rand_init_u32(rng) for _ in range(5)]
    return ShaderCase("natural_loop", words, init, 0x3F, 0x3F)


def gen_nested_loop(
    rng: random.Random,
    alu32_specs: List[Dict[str, Any]],
    _alu64_specs: List[Dict[str, Any]],
    op_hist: Dict[str, int],
) -> ShaderCase:
    inner_body = gen_alu_seq(rng, rng.randint(1, 3), [3, 4], [0, 2, 3, 4], alu32_specs, op_hist)
    inner_len = len(inner_body)
    words: List[int] = [
        enc_branch(0, 4 + inner_len + 2, True, 0),
        enc_mov_i32(2, 1),
        enc_branch(2, inner_len + 2, True, 0),
    ]
    words.extend(inner_body)
    words.append(enc_iadd_imm_i32(2, 2, -1))
    words.append(enc_jmp(-(inner_len + 3)))
    words.append(enc_iadd_imm_i32(0, 0, -1))
    words.append(enc_jmp(-(4 + inner_len + 3)))
    words.append(enc_iadd_u32(5, 3, 4, FLOW_END))

    init = [rng.randint(0, 5), rng.randint(0, 4), 0, _rand_init_u32(rng), _rand_init_u32(rng), 0]
    return ShaderCase("nested_loop", words, init, 0x3F, 0x3F)


def gen_loop_break_continue(
    rng: random.Random,
    alu32_specs: List[Dict[str, Any]],
    _alu64_specs: List[Dict[str, Any]],
    op_hist: Dict[str, int],
) -> ShaderCase:
    body = gen_alu_seq(rng, rng.randint(1, 3), [1, 5], [0, 1, 3, 4, 5], alu32_specs, op_hist)
    exit_pc = 6 + len(body) + 1
    words: List[int] = [
        enc_branch(0, exit_pc - 0 - 1, True, 0),
        enc_iadd_imm_i32(0, 0, -1),
        enc_icmp_s32(2, 0, 3, 0),
        enc_branch(2, exit_pc - 3 - 1, False, 0),
        enc_icmp_s32(2, 0, 4, 0),
        enc_branch(2, 0 - 5 - 1, False, 0),
    ]
    words.extend(body)
    jmp_pc = len(words)
    words.append(enc_jmp(0 - jmp_pc - 1))
    words.append(enc_iadd_u32(5, 1, 0, FLOW_END))

    init = [rng.randint(0, 10), _rand_init_u32(rng), 0, rng.randint(0, 12), rng.randint(0, 12), 0]
    return ShaderCase("loop_break_continue", words, init, 0x3F, 0x3F)


def gen_early_flow_end(
    rng: random.Random,
    alu32_specs: List[Dict[str, Any]],
    _alu64_specs: List[Dict[str, Any]],
    op_hist: Dict[str, int],
) -> ShaderCase:
    body = gen_alu_seq(rng, rng.randint(1, 3), [1, 4], [0, 1, 4], alu32_specs, op_hist)
    early_imm = rng.randint(10, 500)
    tail_imm = rng.randint(1, 50)
    b_len = len(body)
    exit_pc = 1 + b_len + 5
    words: List[int] = [enc_branch(0, exit_pc - 0 - 1, True, 0)]
    words.extend(body)
    words.append(enc_icmp_s32(2, 0, 3, 0))
    words.append(enc_branch(2, 1, True, 0))
    words.append(enc_iadd_imm_i32(4, 1, early_imm, FLOW_END))
    words.append(enc_iadd_imm_i32(0, 0, -1))
    jmp_pc = len(words)
    words.append(enc_jmp(0 - jmp_pc - 1))
    words.append(enc_iadd_imm_i32(4, 1, tail_imm, FLOW_END))

    init = [rng.randint(0, 8), _rand_init_u32(rng), 0, rng.randint(0, 10), 0]
    return ShaderCase("early_flow_end", words, init, 0x1F, 0x1F)


def gen_irreducible_2entry(
    rng: random.Random,
    alu32_specs: List[Dict[str, Any]],
    _alu64_specs: List[Dict[str, Any]],
    op_hist: Dict[str, int],
) -> ShaderCase:
    alu1 = gen_alu_seq(rng, rng.randint(1, 3), [1, 3], [0, 1, 2, 3], alu32_specs, op_hist)
    alu2 = gen_alu_seq(rng, rng.randint(1, 3), [1, 3], [0, 1, 2, 3], alu32_specs, op_hist)
    b1_pc = 1
    b2_pc = b1_pc + len(alu1) + 2
    b3_pc = b2_pc + len(alu2) + 2

    words: List[int] = [enc_branch(0, b2_pc - 0 - 1, False, 0)]
    words.extend(alu1)
    words.append(enc_iadd_imm_i32(2, 2, -1))
    b1_br_pc = len(words)
    words.append(enc_branch(2, b3_pc - b1_br_pc - 1, True, 0))
    words.extend(alu2)
    words.append(enc_iadd_imm_i32(2, 2, -1))
    b2_br_pc = len(words)
    words.append(enc_branch(2, b1_pc - b2_br_pc - 1, False, 0))
    words.append(enc_iadd_u32(4, 1, 3, FLOW_END))

    init = [rng.choice([0, 1]), _rand_init_u32(rng), rng.randint(1, 10), _rand_init_u32(rng), 0]
    return ShaderCase("irreducible_2entry", words, init, 0x1F, 0x1F, trip_guard=256)


def gen_alu64_diamond_loop(
    rng: random.Random,
    _alu32_specs: List[Dict[str, Any]],
    alu64_specs: List[Dict[str, Any]],
    op_hist: Dict[str, int],
) -> ShaderCase:
    # r0 = loop counter (0..6), r2:r3, r4:r5, r6:r7 = 64-bit register pairs
    even_pairs = [2, 4, 6]
    def rand64() -> int:
        entry = rng.choice(alu64_specs)
        op_hist[entry["label"]] = op_hist.get(entry["label"], 0) + 1
        return synth_spec_insn(rng, entry, rng.choice([2, 4]), even_pairs)

    then_body = [rand64() for _ in range(rng.randint(1, 3))]
    else_body = [rand64() for _ in range(rng.randint(1, 3))]
    # Loop around a 64-bit diamond
    # PC0: BRANCHZ r0 -> exit
    # PC1: BRANCHZ r1 -> else_body
    # then_body
    # jmp -> dec
    # else_body
    # dec: r0 -= 1; jmp -> PC0
    # exit: NOP.end
    diamond_len = 1 + len(then_body) + 1 + len(else_body)
    words: List[int] = [
        enc_branch(0, diamond_len + 2, True, 0),
        enc_branch(1, len(then_body) + 1, rng.choice([True, False]), 0),
    ]
    words.extend(then_body)
    words.append(enc_jmp(len(else_body)))
    words.extend(else_body)
    words.append(enc_iadd_imm_i32(0, 0, -1))
    words.append(enc_jmp(-(len(words) + 1)))
    words.append(enc_nop(FLOW_END))

    init = [rng.randint(0, 6), rng.choice([0, 1])] + [_rand_init_u32(rng) for _ in range(6)]
    return ShaderCase("alu64_diamond_loop", words, init, 0xFF, 0xFF)


GENERATORS = [
    gen_straight_ssa,
    gen_diamond,
    gen_nested_diamond,
    gen_natural_loop,
    gen_nested_loop,
    gen_loop_break_continue,
    gen_early_flow_end,
    gen_irreducible_2entry,
    gen_alu64_diamond_loop,
]


def gen_corpus_mutation(
    rng: random.Random,
    corpus: List[Tuple[int, str, List[int]]],
) -> ShaderCase:
    """Slice and mutate a real Mali v10..v12 hardware shader from valhall_corpus_v10_v12.bin."""
    arch, _name, src_words = rng.choice(corpus)
    n = len(src_words)
    win_len = rng.randint(1, min(n, 32))
    start = rng.randint(0, max(0, n - win_len))
    words = list(src_words[start : start + win_len])

    mut_kind = rng.randint(0, 4)
    if mut_kind == 0:
        # Clean unmutated window (tests authentic hardware encodings)
        pass
    elif mut_kind == 1:
        # 1..3 single-bit flips in payload/modifier bits
        for _ in range(rng.randint(1, 3)):
            idx = rng.randrange(len(words))
            bit = rng.randrange(64)
            words[idx] ^= 1 << bit
    elif mut_kind == 2 and len(words) >= 2:
        # Swap two instructions
        i, j = rng.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    elif mut_kind == 3:
        # Splice a window from a second corpus shader
        _a2, _n2, w2 = rng.choice(corpus)
        s2 = rng.randint(0, max(0, len(w2) - 4))
        words.extend(w2[s2 : s2 + rng.randint(1, min(8, len(w2) - s2))])
    else:
        # Mutate flow control nibble [62:59] on a random instruction
        idx = rng.randrange(len(words))
        words[idx] = (words[idx] & ~(0xF << 59)) | (rng.randint(0, 15) << 59)

    set_end(words)
    return ShaderCase(
        "corpus_mutation",
        words,
        [0] * 8,
        0xFF,
        0xFF,
        trip_guard=128,
        allow_clean_reject=True,
        gpu_arch=arch,
    )


def _try_ddmin_shrink(
    fail_path: str, runner_bin: str, vk_icd: Optional[str]
) -> Optional[str]:
    ddmin_py = REPO_ROOT / "tools" / "verify" / "ddmin.py"
    if not ddmin_py.is_file():
        return None
    out_min = fail_path.replace(".json", "_minimized.json")
    cmd = [sys.executable, "-B", str(ddmin_py), "--in", fail_path, "--out", out_min, "--runner", runner_bin]
    if vk_icd:
        cmd.extend(["--vk-icd", vk_icd])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and os.path.isfile(out_min):
            return out_min
    except Exception:
        pass
    return None


def run_shard(
    shard_id: int,
    start_idx: int,
    count: int,
    duration_sec: float,
    deadline: float,
    seed: int,
    runner_bin: str,
    spirv_val_every: int,
    lavapipe_every: int,
    corpus_ratio: float,
    corpus_path: Optional[str],
    vk_icd: Optional[str],
    save_failures_dir: Optional[str],
    auto_shrink: bool,
) -> Dict[str, object]:
    rng = random.Random(seed + shard_id * 1000003)
    alu32_specs, alu64_specs = load_v11_fuzz_specs()
    corpus = load_nvhc_corpus(corpus_path) if (corpus_path and os.path.isfile(corpus_path)) else []

    topo_counts: Dict[str, int] = {g.__name__[4:]: 0 for g in GENERATORS}
    if corpus:
        topo_counts["corpus_mutation"] = 0
    op_hist: Dict[str, int] = {}

    chunk_size = 200 if duration_sec > 0 else 500
    total_run = 0
    total_val = 0
    total_vk = 0
    total_reducible = 0
    total_irred = 0
    total_corpus_ok = 0
    total_corpus_rej = 0
    failures: List[Dict[str, object]] = []

    env = os.environ.copy()
    if vk_icd:
        env["VK_ICD_FILENAMES"] = vk_icd

    offset = 0
    while True:
        if duration_sec > 0:
            if time.monotonic() >= deadline:
                break
            cur_n = chunk_size
        else:
            if offset >= count:
                break
            cur_n = min(chunk_size, count - offset)

        cases: List[ShaderCase] = []
        buf = bytearray()
        for k in range(cur_n):
            gi = start_idx + offset + k
            if corpus and rng.random() < corpus_ratio:
                c = gen_corpus_mutation(rng, corpus)
            else:
                gen = GENERATORS[rng.randrange(len(GENERATORS))]
                c = gen(rng, alu32_specs, alu64_specs, op_hist)
            topo_counts[c.topo] = topo_counts.get(c.topo, 0) + 1
            cases.append(c)

            flags = (c.gpu_arch & 0xFF) << 8
            if spirv_val_every > 0 and (gi % spirv_val_every == 0):
                flags |= 1
            if c.allow_clean_reject:
                flags |= 4
            elif lavapipe_every > 0 and (gi % lavapipe_every == 0):
                flags |= 2

            buf.extend(
                struct.pack(
                    "<IIQQII",
                    len(c.words),
                    len(c.init_regs),
                    c.preload_mask,
                    c.output_mask,
                    c.trip_guard,
                    flags,
                )
            )
            for w in c.words:
                buf.extend(struct.pack("<Q", w & 0xFFFFFFFFFFFFFFFF))
            for r in c.init_regs:
                buf.extend(struct.pack("<I", r & 0xFFFFFFFF))

        with tempfile.NamedTemporaryFile(
            prefix=f"v2s_fuzz_s{shard_id}_", suffix=".bin", delete=False
        ) as tf:
            tmp_path = tf.name
            tf.write(buf)

        try:
            proc = subprocess.run(
                [runner_bin, "--batch-lockstep", tmp_path],
                capture_output=True,
                text=True,
                env=env,
                timeout=300,
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout).strip()
            m = re.search(r"(?:FAIL_CASE=|record )(\d+)", err_msg)
            rec_idx = int(m.group(1)) if m else 0
            bad = cases[rec_idx] if rec_idx < len(cases) else cases[0]
            fail_info: Dict[str, object] = {
                "shard": shard_id,
                "global_index": start_idx + offset + rec_idx,
                "topo": bad.topo,
                "gpu_arch": bad.gpu_arch,
                "allow_clean_reject": bad.allow_clean_reject,
                "error": err_msg,
                "preload_mask": bad.preload_mask,
                "output_mask": bad.output_mask,
                "trip_guard": bad.trip_guard,
                "init_regs": bad.init_regs,
                "words": [f"0x{w:016x}" for w in bad.words],
            }
            if save_failures_dir:
                os.makedirs(save_failures_dir, exist_ok=True)
                fpath = os.path.join(
                    save_failures_dir, f"fail_s{shard_id}_{start_idx + offset + rec_idx}.json"
                )
                with open(fpath, "w", encoding="utf-8") as ff:
                    json.dump(fail_info, ff, indent=2)
                if auto_shrink and not bad.allow_clean_reject:
                    min_p = _try_ddmin_shrink(fpath, runner_bin, vk_icd)
                    if min_p:
                        fail_info["minimized_path"] = min_p
            failures.append(fail_info)
            break

        m = re.search(
            r"total=(\d+)\s+validated=(\d+)\s+executed_vk=(\d+)\s+reducible=(\d+)\s+irreducible=(\d+)"
            r"(?:\s+corpus_ok=(\d+)\s+corpus_rejected=(\d+))?",
            proc.stdout,
        )
        if m:
            total_run += int(m.group(1))
            total_val += int(m.group(2))
            total_vk += int(m.group(3))
            total_reducible += int(m.group(4))
            total_irred += int(m.group(5))
            if m.group(6) is not None:
                total_corpus_ok += int(m.group(6))
                total_corpus_rej += int(m.group(7))
        else:
            total_run += cur_n

        offset += cur_n

    return {
        "total": total_run,
        "validated": total_val,
        "lavapipe": total_vk,
        "reducible": total_reducible,
        "irred": total_irred,
        "corpus_ok": total_corpus_ok,
        "corpus_rejected": total_corpus_rej,
        "topo_counts": topo_counts,
        "unique_opcodes": len(op_hist),
        "op_hist": op_hist,
        "failures": failures,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-4 Full-ISA + Corpus differential fuzzer for valhall2spirv")
    ap.add_argument("--iterations", type=int, default=1000, help="Total shader iterations (ignored if --duration-sec > 0)")
    ap.add_argument("--duration-sec", type=float, default=0.0, help="Continuous time-boxed fuzzing duration in seconds (e.g. 480 for 8m, 86400 for 24h)")
    ap.add_argument("--seed", type=int, default=72, help="Base PRNG seed")
    ap.add_argument("--workers", type=int, default=2, help="Parallel worker processes")
    ap.add_argument(
        "--runner",
        default="build/valhall2spirv/test_valhall2spirv_m3_cfg",
        help="Path to test_valhall2spirv_m3_cfg binary",
    )
    ap.add_argument(
        "--corpus",
        default="src/nterp/tests/fixtures/valhall_corpus_v10_v12.bin",
        help="Path to NVHC real Mali shader corpus (empty string to disable)",
    )
    ap.add_argument(
        "--corpus-ratio",
        type=float,
        default=0.20,
        help="Fraction of fuzz cases drawn from real-corpus mutation (0.0..1.0)",
    )
    ap.add_argument(
        "--spirv-val-every",
        type=int,
        default=1,
        help="Run spirv-val every K iterations (1 = every shader)",
    )
    ap.add_argument(
        "--lavapipe-every",
        type=int,
        default=1,
        help="Run Lavapipe lockstep every M iterations (1 = every shader)",
    )
    ap.add_argument("--vk-icd", default=None, help="Optional VK_ICD_FILENAMES override")
    ap.add_argument("--save-failures", default=None, help="Directory to save failing JSONs")
    ap.add_argument("--auto-shrink", action="store_true", help="Invoke ddmin.py automatically on lockstep failures")
    ap.add_argument("--json-report", default=None, help="Write JSON summary report")
    args = ap.parse_args()

    if not os.path.isfile(args.runner):
        print(f"[FAIL] runner binary not found: {args.runner}", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    deadline = t0 + args.duration_sec if args.duration_sec > 0 else 0.0
    workers = max(1, args.workers if args.duration_sec > 0 else min(args.workers, args.iterations))
    base = args.iterations // workers if args.duration_sec <= 0 else 0
    rem = args.iterations % workers if args.duration_sec <= 0 else 0

    corpus_path = args.corpus if (args.corpus and os.path.isfile(args.corpus)) else None

    futures = []
    cur = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for sid in range(workers):
            cnt = base + (1 if sid < rem else 0)
            futures.append(
                ex.submit(
                    run_shard,
                    sid,
                    cur,
                    cnt,
                    args.duration_sec,
                    deadline,
                    args.seed,
                    args.runner,
                    args.spirv_val_every,
                    args.lavapipe_every,
                    args.corpus_ratio,
                    corpus_path,
                    args.vk_icd,
                    args.save_failures,
                    args.auto_shrink,
                )
            )
            cur += cnt if args.duration_sec <= 0 else 100000000

        results = [f.result() for f in futures]

    elapsed = time.monotonic() - t0
    agg_topo: Dict[str, int] = {}
    agg_ops: Dict[str, int] = {}
    all_failures: List[Dict[str, object]] = []
    total = validated = lavapipe = reducible = irred = corpus_ok = corpus_rej = 0
    for r in results:
        total += int(r["total"])
        validated += int(r["validated"])
        lavapipe += int(r["lavapipe"])
        reducible += int(r["reducible"])
        irred += int(r["irred"])
        corpus_ok += int(r["corpus_ok"])
        corpus_rej += int(r["corpus_rejected"])
        for k, v in dict(r["topo_counts"]).items():
            agg_topo[k] = agg_topo.get(k, 0) + int(v)
        for k, v in dict(r["op_hist"]).items():
            agg_ops[k] = agg_ops.get(k, 0) + int(v)
        all_failures.extend(list(r["failures"]))

    summary = {
        "mode": "time_boxed" if args.duration_sec > 0 else "fixed_iterations",
        "duration_sec_requested": args.duration_sec,
        "iterations_requested": args.iterations if args.duration_sec <= 0 else None,
        "iterations_completed": total,
        "seed": args.seed,
        "workers": workers,
        "corpus": corpus_path,
        "corpus_ratio": args.corpus_ratio if corpus_path else 0.0,
        "unique_isa_specs_fuzzed": len(agg_ops),
        "spirv_val_checked": validated,
        "lavapipe_lockstep_checked": lavapipe,
        "reducible_fast_path": reducible,
        "irreducible_fallback": irred,
        "corpus_translated_ok": corpus_ok,
        "corpus_clean_rejected": corpus_rej,
        "failures": len(all_failures),
        "elapsed_sec": round(elapsed, 2),
        "rate_per_sec": round(total / max(elapsed, 1e-6), 1),
        "topologies": agg_topo,
    }

    if args.json_report:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_report)), exist_ok=True)
        with open(args.json_report, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    if all_failures:
        print(f"[FAIL] fuzz_valhall2spirv: {len(all_failures)} failure(s)!", file=sys.stderr)
        print(json.dumps(all_failures[0], indent=2), file=sys.stderr)
        return 1

    print(
        f"[PASS] fuzz_valhall2spirv: {total} shaders "
        f"(unique_isa_specs={len(agg_ops)}, spirv-val={validated}, lavapipe={lavapipe}, "
        f"reducible={reducible}, irred_fallback={irred}, "
        f"corpus_ok={corpus_ok}, corpus_clean_rej={corpus_rej}) "
        f"in {elapsed:.2f}s ({summary['rate_per_sec']} shaders/s), 0 errors, 0 diffs"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

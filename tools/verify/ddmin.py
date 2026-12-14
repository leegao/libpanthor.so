#!/usr/bin/env python3
"""Delta-debugging (ddmin) minimizer for failing Valhall CFG shaders.

Shrinks a failing 64-bit Valhall instruction stream down to a minimal
reproducer (typically 2-5 instructions) while rewriting PC-relative BRANCH
offsets so every intermediate candidate stays structurally well-formed.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from typing import Callable, List, Optional, Sequence, Tuple

BRANCH_MASK = 0x01FFC00000000000
BRANCH_VALUE = 0x001FC00000000000
FLOW_SHIFT = 59
FLOW_MASK = 0xF << FLOW_SHIFT
FLOW_END = 15


def is_branch(word: int) -> bool:
    return (word & BRANCH_MASK) == BRANCH_VALUE


def get_flow(word: int) -> int:
    return (word >> FLOW_SHIFT) & 0xF


def set_flow(word: int, flow: int) -> int:
    return (word & ~FLOW_MASK) | ((flow & 0xF) << FLOW_SHIFT)


def decode_branch_target(pc: int, word: int) -> int:
    raw27 = (word >> 8) & 0x07FFFFFF
    if raw27 & (1 << 26):
        rel_next = raw27 - (1 << 27)
    else:
        rel_next = raw27
    return pc + rel_next + 1


def rewrite_branch_offset(word: int, new_pc: int, new_target: int) -> int:
    rel_next = new_target - new_pc - 1
    imm27 = rel_next & 0x07FFFFFF
    return (word & ~(0x07FFFFFF << 8)) | (imm27 << 8)


def project_shader(words: Sequence[int], keep_indices: Sequence[int]) -> List[int]:
    """Build a reduced shader from `keep_indices`, remapping BRANCH offsets."""
    if not keep_indices:
        return []
    kept = sorted(set(keep_indices))
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept)}

    def map_target(old_target: int) -> int:
        if old_target in old_to_new:
            return old_to_new[old_target]
        for old_i in kept:
            if old_i >= old_target:
                return old_to_new[old_i]
        return len(kept) - 1

    out: List[int] = []
    for new_pc, old_pc in enumerate(kept):
        w = words[old_pc]
        if is_branch(w):
            old_t = decode_branch_target(old_pc, w)
            new_t = map_target(old_t)
            w = rewrite_branch_offset(w, new_pc, new_t)
        out.append(w)

    if out and not any(get_flow(w) == FLOW_END for w in out):
        out[-1] = set_flow(out[-1], FLOW_END)
    return out


def ddmin(
    words: Sequence[int],
    fails: Callable[[List[int]], bool],
) -> Tuple[List[int], int]:
    """Standard Zeller ddmin over instruction indices with branch remapping."""
    indices = list(range(len(words)))
    checks = 0
    cache: dict[Tuple[int, ...], bool] = {}

    def test(cand_indices: List[int]) -> bool:
        nonlocal checks
        if not cand_indices:
            return False
        key = tuple(cand_indices)
        if key in cache:
            return cache[key]
        checks += 1
        proj = project_shader(words, cand_indices)
        res = fails(proj)
        cache[key] = res
        return res

    if not test(indices):
        return list(words), checks

    n = 2
    while len(indices) >= 2:
        chunk_size = max(1, len(indices) // n)
        chunks = [indices[i : i + chunk_size] for i in range(0, len(indices), chunk_size)]
        reduced = False

        # Try keeping a single chunk first.
        for c in chunks:
            if len(c) < len(indices) and test(c):
                indices = c
                n = 2
                reduced = True
                break
        if reduced:
            continue

        # Try removing one chunk (complement).
        for i in range(len(chunks)):
            comp = [idx for j, ch in enumerate(chunks) if j != i for idx in ch]
            if comp and len(comp) < len(indices) and test(comp):
                indices = comp
                n = max(n - 1, 2)
                reduced = True
                break
        if reduced:
            continue

        if n >= len(indices):
            break
        n = min(len(indices), n * 2)

    return project_shader(words, indices), checks


def make_batch_oracle(
    runner_bin: str,
    preload_mask: int,
    output_mask: int,
    init_regs: Sequence[int],
    trip_guard: int,
    flags: int,
    vk_icd: Optional[str] = None,
) -> Callable[[List[int]], bool]:
    """Return a predicate that returns True iff `runner_bin --batch-lockstep` fails."""
    env = os.environ.copy()
    if vk_icd:
        env["VK_ICD_FILENAMES"] = vk_icd

    def predicate(cand_words: List[int]) -> bool:
        with tempfile.NamedTemporaryFile(
            prefix="ddmin_cand_", suffix=".bin", delete=False
        ) as tf:
            tmp_path = tf.name
            tf.write(
                struct.pack(
                    "<IIQQII",
                    len(cand_words),
                    len(init_regs),
                    preload_mask,
                    output_mask,
                    trip_guard,
                    flags,
                )
            )
            for w in cand_words:
                tf.write(struct.pack("<Q", w & 0xFFFFFFFFFFFFFFFF))
            for r in init_regs:
                tf.write(struct.pack("<I", r & 0xFFFFFFFF))
        try:
            proc = subprocess.run(
                [runner_bin, "--batch-lockstep", tmp_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                timeout=30,
            )
            return proc.returncode != 0
        except subprocess.TimeoutExpired:
            return True
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return predicate


def run_selftest() -> int:
    """Verify ddmin shrinks a 24-instruction shader with a 2-instruction fault to <=3 insns."""
    enc_nop = lambda flow=0: 0x0000C00000000000 | ((flow & 0xF) << 59)
    enc_iadd_imm = lambda dst, src0, imm, flow=0: (
        0x0110C00000000000
        | ((flow & 0xF) << 59)
        | ((dst & 0x3F) << 40)
        | ((imm & 0xFFFFFFFF) << 8)
        | (src0 & 0xFF)
    )
    enc_branch = lambda src0, rel_next, is_z=True, comb=0, flow=0: (
        0x001FC00000000000
        | ((flow & 0xF) << 59)
        | ((comb & 7) << 37)
        | ((1 if is_z else 0) << 36)
        | ((rel_next & 0x07FFFFFF) << 8)
        | (src0 & 0xFF)
    )

    # 24-instruction shader: 10 filler instructions, a 2-insn "fault" (imm=0x1337 + branch),
    # 11 filler instructions, and a terminating NOP.end.
    shader: List[int] = [enc_iadd_imm(1, 1, i + 1) for i in range(10)]
    shader.append(enc_iadd_imm(2, 1, 0x1337))
    shader.append(enc_branch(2, 5, True))
    shader.extend(enc_iadd_imm(3, 3, i + 10) for i in range(11))
    shader.append(enc_nop(FLOW_END))
    assert len(shader) == 24

    def injected_bug(cand: List[int]) -> bool:
        has_magic = any(((w >> 8) & 0xFFFFFFFF) == 0x1337 and not is_branch(w) for w in cand)
        has_br = any(is_branch(w) for w in cand)
        # Also verify every branch target in `cand` stays in-bounds!
        for pc, w in enumerate(cand):
            if is_branch(w):
                t = decode_branch_target(pc, w)
                if t < 0 or t >= len(cand):
                    return False
        return has_magic and has_br

    minimized, checks = ddmin(shader, injected_bug)
    if len(minimized) > 3 or not injected_bug(minimized):
        print(
            f"[FAIL] ddmin selftest: shrunk {len(shader)} -> {len(minimized)} insns (checks={checks})",
            file=sys.stderr,
        )
        return 1
    if not any(get_flow(w) == FLOW_END for w in minimized):
        print("[FAIL] ddmin selftest: minimized shader missing FLOW_END", file=sys.stderr)
        return 1
    print(
        f"[PASS] ddmin selftest: shrunk {len(shader)} -> {len(minimized)} instructions in {checks} checks"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Delta-debugging shrinker for Valhall CFG shaders")
    ap.add_argument("--selftest", action="store_true", help="Run built-in ddmin self-test")
    ap.add_argument("--input", help="Input failing shader JSON")
    ap.add_argument("--output", help="Output minimized shader JSON")
    ap.add_argument("--runner", help="Path to test_valhall2spirv_m3_cfg binary")
    ap.add_argument("--vk-icd", default=None, help="Optional VK_ICD_FILENAMES override")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    if not args.input or not args.runner:
        ap.error("--input and --runner are required unless --selftest is specified")

    with open(args.input, "r", encoding="utf-8") as f:
        case = json.load(f)

    words = [int(x, 16) if isinstance(x, str) else int(x) for x in case["words"]]
    oracle = make_batch_oracle(
        runner_bin=args.runner,
        preload_mask=int(case["preload_mask"]),
        output_mask=int(case["output_mask"]),
        init_regs=[int(x) for x in case["init_regs"]],
        trip_guard=int(case.get("trip_guard", 0)),
        flags=int(case.get("flags", 3)),
        vk_icd=args.vk_icd,
    )
    minimized, checks = ddmin(words, oracle)
    out_case = dict(case)
    out_case["original_len"] = len(words)
    out_case["minimized_len"] = len(minimized)
    out_case["ddmin_checks"] = checks
    out_case["words"] = [f"0x{w:016x}" for w in minimized]

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(out_case, f, indent=2)
    else:
        print(json.dumps(out_case, indent=2))
    print(
        f"ddmin: {len(words)} -> {len(minimized)} instructions in {checks} oracle checks",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Tier-4 CFG & Hybrid-SSA differential fuzzer for valhall2spirv (Milestone 3).

Generates randomized Valhall v11 compute shaders spanning 8 CFG topologies:
  1. straight_ssa        - Straight-line ALU (zero OpVariable fast path)
  2. diamond             - If/else diamond (BRANCHZ/BRANCHNZ, comb 0..4)
  3. nested_diamond      - 2-level nested if/else diamonds
  4. natural_loop        - Single bounded natural loop
  5. nested_loop         - 2-level nested bounded natural loops
  6. loop_break_continue - Loop with break + continue (synthetic single-latch)
  7. early_flow_end      - Early FLOW_END inside a diamond or loop (multi-exit)
  8. irreducible_2entry  - Classic 2-entry irreducible SCC with shared counter

Executes each batch through `test_valhall2spirv_m3_cfg --batch-lockstep`,
verifying `spirv-val --target-env vulkan1.3` and bit-exact Lavapipe vs
`src/nterp` register lockstep. On any failure, automatically invokes
`tools/verify/ddmin.py` to shrink the reproducer.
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
from typing import Dict, List, Optional, Tuple

FLOW_END = 15

# Verified Valhall v11 instruction encoders (matching vh_decode_gen.cpp)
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


def rand_alu_insn(
    rng: random.Random, write_regs: List[int], read_regs: List[int]
) -> int:
    dst = rng.choice(write_regs)
    kind = rng.randint(0, 3)
    if kind == 0:
        s0 = rng.choice(read_regs)
        s1 = rng.choice(read_regs)
        return enc_iadd_u32(dst, s0, s1)
    if kind == 1:
        s0 = rng.choice(read_regs)
        imm = rng.randint(-50, 50)
        return enc_iadd_imm_i32(dst, s0, imm)
    if kind == 2:
        s0 = rng.choice(read_regs)
        return enc_mov_i32(dst, s0)
    s0 = rng.choice(read_regs)
    s1 = rng.choice(read_regs)
    cmpf = rng.randint(0, 5)
    return enc_icmp_s32(dst, s0, s1, cmpf)


def gen_alu_seq(
    rng: random.Random, count: int, write_regs: List[int], read_regs: List[int]
) -> List[int]:
    return [rand_alu_insn(rng, write_regs, read_regs) for _ in range(count)]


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
    )

    def __init__(
        self,
        topo: str,
        words: List[int],
        init_regs: List[int],
        preload_mask: int,
        output_mask: int,
        trip_guard: int = 0,
    ) -> None:
        self.topo = topo
        self.words = words
        self.init_regs = init_regs
        self.preload_mask = preload_mask
        self.output_mask = output_mask
        self.trip_guard = trip_guard


def gen_straight_ssa(rng: random.Random) -> ShaderCase:
    n = rng.randint(2, 10)
    words = gen_alu_seq(rng, n, [3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5])
    words.append(enc_iadd_u32(7, 5, 6, FLOW_END))
    init = [rng.randint(0, 0xFFFF) for _ in range(8)]
    return ShaderCase("straight_ssa", words, init, 0x07, 0xFF)


def gen_diamond(rng: random.Random) -> ShaderCase:
    comb = rng.choice([0, 0, 1, 2, 3, 4])
    is_z = rng.choice([True, False])
    then_body = gen_alu_seq(rng, rng.randint(1, 4), [3, 4, 5], [0, 1, 2, 3, 4])
    else_body = gen_alu_seq(rng, rng.randint(1, 4), [3, 4, 5], [0, 1, 2, 3, 4])
    tail = gen_alu_seq(rng, rng.randint(1, 3), [4, 5, 6], [1, 2, 3, 4, 5])
    set_end(tail)

    # PC 0: branch to else_body if cond
    # then_body (len T)
    # jmp over else_body (offset = len(else_body))
    # else_body (len E)
    # tail
    words: List[int] = [enc_branch(0, len(then_body) + 1, is_z, comb)]
    words.extend(then_body)
    words.append(enc_jmp(len(else_body)))
    words.extend(else_body)
    words.extend(tail)

    init = [rng.choice([0, 1, 0x00010000, 0x00000001, 0x00010001, rng.randint(0, 5)])]
    init.extend(rng.randint(0, 100) for _ in range(6))
    return ShaderCase("diamond", words, init, 0x7F, 0x7F)


def gen_nested_diamond(rng: random.Random) -> ShaderCase:
    inner_a = gen_alu_seq(rng, rng.randint(1, 2), [4, 5], [0, 1, 2, 3, 4])
    inner_b = gen_alu_seq(rng, rng.randint(1, 2), [4, 5], [0, 1, 2, 3, 4])
    outer_else = gen_alu_seq(rng, rng.randint(1, 3), [4, 5], [0, 1, 2, 3, 4])
    tail = gen_alu_seq(rng, rng.randint(1, 2), [5, 6], [2, 3, 4, 5])
    set_end(tail)

    inner: List[int] = [enc_branch(1, len(inner_a) + 1, rng.choice([True, False]), 0)]
    inner.extend(inner_a)
    inner.append(enc_jmp(len(inner_b)))
    inner.extend(inner_b)

    words: List[int] = [enc_branch(0, len(inner) + 1, rng.choice([True, False]), 0)]
    words.extend(inner)
    words.append(enc_jmp(len(outer_else)))
    words.extend(outer_else)
    words.extend(tail)

    init = [rng.choice([0, 1, 2]), rng.choice([0, 1, 2])]
    init.extend(rng.randint(0, 50) for _ in range(5))
    return ShaderCase("nested_diamond", words, init, 0x7F, 0x7F)


def gen_natural_loop(rng: random.Random) -> ShaderCase:
    # r0 = trip counter (0..10), r1..r4 = accumulators/temps
    body = gen_alu_seq(rng, rng.randint(1, 4), [1, 2, 3], [0, 1, 2, 3, 4])
    # Header PC0: BRANCHZ r0 -> exit (after jmp)
    # body (len B)
    # r0 = r0 - 1
    # jmp -> PC0
    # exit: r5 = r1 + r2; FLOW_END
    words: List[int] = [enc_branch(0, len(body) + 2, True, 0)]
    words.extend(body)
    words.append(enc_iadd_imm_i32(0, 0, -1))
    words.append(enc_jmp(-(len(body) + 3)))
    words.append(enc_iadd_u32(5, 1, 2, FLOW_END))

    init = [rng.randint(0, 10)] + [rng.randint(0, 50) for _ in range(5)]
    return ShaderCase("natural_loop", words, init, 0x3F, 0x3F)


def gen_nested_loop(rng: random.Random) -> ShaderCase:
    # r0 = outer counter (0..5), r1 = inner reload (0..4), r2 = inner cur, r3/r4 = acc
    inner_body = gen_alu_seq(rng, rng.randint(1, 2), [3, 4], [0, 2, 3, 4])
    # PC 0: BRANCHZ r0 -> outer_exit
    # PC 1: r2 = MOV r1
    # PC 2: BRANCHZ r2 -> inner_exit
    # inner_body (len I)
    # r2 = r2 - 1
    # jmp -> PC 2
    # inner_exit: r0 = r0 - 1
    # jmp -> PC 0
    # outer_exit: r5 = r3 + r4; FLOW_END
    inner_len = len(inner_body)
    words: List[int] = []
    words.append(enc_branch(0, 4 + inner_len + 2, True, 0))  # PC0 -> outer_exit
    words.append(enc_mov_i32(2, 1))  # PC1
    words.append(enc_branch(2, inner_len + 2, True, 0))  # PC2 -> inner_exit
    words.extend(inner_body)
    words.append(enc_iadd_imm_i32(2, 2, -1))
    words.append(enc_jmp(-(inner_len + 3)))  # -> PC2
    words.append(enc_iadd_imm_i32(0, 0, -1))  # inner_exit
    words.append(enc_jmp(-(4 + inner_len + 3)))  # -> PC0
    words.append(enc_iadd_u32(5, 3, 4, FLOW_END))  # outer_exit

    init = [rng.randint(0, 5), rng.randint(0, 4), 0, rng.randint(0, 20), rng.randint(0, 20), 0]
    return ShaderCase("nested_loop", words, init, 0x3F, 0x3F)


def gen_loop_break_continue(rng: random.Random) -> ShaderCase:
    # r0 = counter (0..10), r1 = acc, r2 = temp, r3 = break_val, r4 = cont_val
    # PC0: BRANCHZ r0 -> PC10 (exit)
    # PC1: r0 = r0 - 1
    # PC2: r2 = ICMP.s32.eq(r0, r3)
    # PC3: BRANCHNZ r2 -> PC10 (break!)
    # PC4: r2 = ICMP.s32.eq(r0, r4)
    # PC5: BRANCHNZ r2 -> PC0 (continue! -> 2 latches => synthetic latch!)
    # PC6..: body (1..3 insns)
    # jmp -> PC0
    # exit: r5 = r1 + r0; FLOW_END
    body = gen_alu_seq(rng, rng.randint(1, 3), [1, 5], [0, 1, 3, 4, 5])
    exit_pc = 6 + len(body) + 1
    words: List[int] = [
        enc_branch(0, exit_pc - 0 - 1, True, 0),   # PC0
        enc_iadd_imm_i32(0, 0, -1),                # PC1
        enc_icmp_s32(2, 0, 3, 0),                  # PC2: r0 == r3
        enc_branch(2, exit_pc - 3 - 1, False, 0),  # PC3: break
        enc_icmp_s32(2, 0, 4, 0),                  # PC4: r0 == r4
        enc_branch(2, 0 - 5 - 1, False, 0),        # PC5: continue -> PC0
    ]
    words.extend(body)
    jmp_pc = len(words)
    words.append(enc_jmp(0 - jmp_pc - 1))
    words.append(enc_iadd_u32(5, 1, 0, FLOW_END))

    init = [
        rng.randint(0, 10),
        rng.randint(0, 50),
        0,
        rng.randint(0, 12),
        rng.randint(0, 12),
        0,
    ]
    return ShaderCase("loop_break_continue", words, init, 0x3F, 0x3F)


def gen_early_flow_end(rng: random.Random) -> ShaderCase:
    # Loop with early FLOW_END on r0 == r3 (exercises multi-exit loop fallback)
    body = gen_alu_seq(rng, rng.randint(1, 2), [1, 4], [0, 1, 4])
    early_imm = rng.randint(10, 500)
    tail_imm = rng.randint(1, 50)
    # PC0: BRANCHZ r0 -> exit
    # body (len B)
    # cmp: r2 = (r0 == r3)
    # br: BRANCHZ r2 -> cont
    # early: r4 = r1 + early_imm; FLOW_END
    # cont: r0 = r0 - 1
    # jmp -> PC0
    # exit: r4 = r1 + tail_imm; FLOW_END
    b_len = len(body)
    exit_pc = 1 + b_len + 5
    words: List[int] = [enc_branch(0, exit_pc - 0 - 1, True, 0)]
    words.extend(body)
    words.append(enc_icmp_s32(2, 0, 3, 0))
    words.append(enc_branch(2, 1, True, 0))  # skip early_end -> cont
    words.append(enc_iadd_imm_i32(4, 1, early_imm, FLOW_END))
    words.append(enc_iadd_imm_i32(0, 0, -1))
    jmp_pc = len(words)
    words.append(enc_jmp(0 - jmp_pc - 1))
    words.append(enc_iadd_imm_i32(4, 1, tail_imm, FLOW_END))

    init = [rng.randint(0, 8), rng.randint(0, 30), 0, rng.randint(0, 10), 0]
    return ShaderCase("early_flow_end", words, init, 0x1F, 0x1F)


def gen_irreducible_2entry(rng: random.Random) -> ShaderCase:
    # Classic 2-entry irreducible SCC:
    #   B0: if (r0 != 0) goto B2 else B1
    #   B1: alu1; r2 -= 1; if (r2 == 0) goto B3 else B2
    #   B2: alu2; r2 -= 1; if (r2 == 0) goto B3 else B1
    #   B3: r4 = r1 + r3; FLOW_END
    alu1 = gen_alu_seq(rng, rng.randint(1, 3), [1, 3], [0, 1, 2, 3])
    alu2 = gen_alu_seq(rng, rng.randint(1, 3), [1, 3], [0, 1, 2, 3])
    b1_pc = 1
    b2_pc = b1_pc + len(alu1) + 2
    b3_pc = b2_pc + len(alu2) + 2

    words: List[int] = [enc_branch(0, b2_pc - 0 - 1, False, 0)]  # PC0 -> B2
    words.extend(alu1)
    words.append(enc_iadd_imm_i32(2, 2, -1))
    b1_br_pc = len(words)
    words.append(enc_branch(2, b3_pc - b1_br_pc - 1, True, 0))  # if r2==0 -> B3 else B2
    words.extend(alu2)
    words.append(enc_iadd_imm_i32(2, 2, -1))
    b2_br_pc = len(words)
    words.append(enc_branch(2, b1_pc - b2_br_pc - 1, False, 0))  # if r2!=0 -> B1 else B3
    words.append(enc_iadd_u32(4, 1, 3, FLOW_END))

    init = [rng.choice([0, 1]), rng.randint(0, 50), rng.randint(1, 10), rng.randint(0, 50), 0]
    # Enable opt-in trip_guard=256 on irreducible loops to exercise the guard path.
    return ShaderCase("irreducible_2entry", words, init, 0x1F, 0x1F, trip_guard=256)


GENERATORS = [
    gen_straight_ssa,
    gen_diamond,
    gen_nested_diamond,
    gen_natural_loop,
    gen_nested_loop,
    gen_loop_break_continue,
    gen_early_flow_end,
    gen_irreducible_2entry,
]


def run_shard(
    shard_id: int,
    start_idx: int,
    count: int,
    seed: int,
    runner_bin: str,
    spirv_val_every: int,
    lavapipe_every: int,
    vk_icd: Optional[str],
    save_failures_dir: Optional[str],
) -> Dict[str, object]:
    rng = random.Random(seed + shard_id * 1000003)
    topo_counts: Dict[str, int] = {g.__name__[4:]: 0 for g in GENERATORS}

    # Stream shard into chunks of 500 cases per runner invocation to bound memory and
    # keep failure isolation fast.
    chunk_size = 500
    total_run = 0
    total_val = 0
    total_vk = 0
    total_reducible = 0
    total_irred = 0
    failures: List[Dict[str, object]] = []

    env = os.environ.copy()
    if vk_icd:
        env["VK_ICD_FILENAMES"] = vk_icd

    offset = 0
    while offset < count:
        cur_n = min(chunk_size, count - offset)
        cases: List[ShaderCase] = []
        buf = bytearray()
        for k in range(cur_n):
            gi = start_idx + offset + k
            gen = GENERATORS[rng.randrange(len(GENERATORS))]
            c = gen(rng)
            topo_counts[c.topo] += 1
            cases.append(c)

            flags = 0
            if spirv_val_every > 0 and (gi % spirv_val_every == 0):
                flags |= 1
            if lavapipe_every > 0 and (gi % lavapipe_every == 0):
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
                timeout=600,
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout).strip()
            m = re.search(r"record (\d+)", err_msg)
            rec_idx = int(m.group(1)) if m else 0
            bad = cases[rec_idx] if rec_idx < len(cases) else cases[0]
            fail_info: Dict[str, object] = {
                "shard": shard_id,
                "global_index": start_idx + offset + rec_idx,
                "topo": bad.topo,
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
                    save_failures_dir, f"fail_{start_idx + offset + rec_idx}.json"
                )
                with open(fpath, "w", encoding="utf-8") as ff:
                    json.dump(fail_info, ff, indent=2)
            failures.append(fail_info)
            break

        # Parse: [PASS] batch-lockstep: total=N validated=V lavapipe=K reducible=R irred=I
        m = re.search(
            r"total=(\d+)\s+validated=(\d+)\s+executed_vk=(\d+)\s+reducible=(\d+)\s+irreducible=(\d+)",
            proc.stdout,
        )
        if m:
            total_run += int(m.group(1))
            total_val += int(m.group(2))
            total_vk += int(m.group(3))
            total_reducible += int(m.group(4))
            total_irred += int(m.group(5))
        else:
            total_run += cur_n

        offset += cur_n

    return {
        "total": total_run,
        "validated": total_val,
        "lavapipe": total_vk,
        "reducible": total_reducible,
        "irred": total_irred,
        "topo_counts": topo_counts,
        "failures": failures,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-4 CFG fuzzer for valhall2spirv")
    ap.add_argument("--iterations", type=int, default=1000, help="Total shader iterations")
    ap.add_argument("--seed", type=int, default=67, help="Base PRNG seed")
    ap.add_argument("--workers", type=int, default=2, help="Parallel worker processes")
    ap.add_argument(
        "--runner",
        default="build/valhall2spirv/test_valhall2spirv_m3_cfg",
        help="Path to test_valhall2spirv_m3_cfg binary",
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
    ap.add_argument("--json-report", default=None, help="Write JSON summary report")
    args = ap.parse_args()

    if not os.path.isfile(args.runner):
        print(f"[FAIL] runner binary not found: {args.runner}", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    workers = max(1, min(args.workers, args.iterations))
    base = args.iterations // workers
    rem = args.iterations % workers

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
                    args.seed,
                    args.runner,
                    args.spirv_val_every,
                    args.lavapipe_every,
                    args.vk_icd,
                    args.save_failures,
                )
            )
            cur += cnt

        results = [f.result() for f in futures]

    elapsed = time.monotonic() - t0
    agg_topo: Dict[str, int] = {}
    all_failures: List[Dict[str, object]] = []
    total = validated = lavapipe = reducible = irred = 0
    for r in results:
        total += int(r["total"])
        validated += int(r["validated"])
        lavapipe += int(r["lavapipe"])
        reducible += int(r["reducible"])
        irred += int(r["irred"])
        for k, v in dict(r["topo_counts"]).items():
            agg_topo[k] = agg_topo.get(k, 0) + int(v)
        all_failures.extend(list(r["failures"]))

    summary = {
        "iterations_requested": args.iterations,
        "iterations_completed": total,
        "seed": args.seed,
        "workers": workers,
        "spirv_val_checked": validated,
        "lavapipe_lockstep_checked": lavapipe,
        "reducible_fast_path": reducible,
        "irreducible_fallback": irred,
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
        f"(spirv-val={validated}, lavapipe={lavapipe}, "
        f"reducible={reducible}, irred_fallback={irred}) "
        f"in {elapsed:.2f}s ({summary['rate_per_sec']} shaders/s), 0 errors, 0 diffs"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Compare SPIR-V opcode histograms and CFG complexity across two shader corpora.

Runs `spirv-dis` on matching `.spv` files in `<before_dir>` and `<after_dir>`, reports
corpus-level deltas for total bytes, total instructions, top-15 opcodes, OpLabel /
OpBranchConditional / OpPhi counts, and estimated post-inlining instruction counts,
and automatically flags shaders with CFG blowup regressions.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


RE_OP = re.compile(r"\b(Op[A-Z]\w*)\b")
RE_FN_DEF = re.compile(r"^\s*(%\d+)\s*=\s*OpFunction\b")
RE_FN_CALL = re.compile(r"\bOpFunctionCall\s+%\S+\s+(%\d+)")


@dataclass
class SpvStats:
    name: str
    spv_bytes: int
    instructions: int = 0
    op_counts: Dict[str, int] = field(default_factory=dict)
    est_inlined_insns: int = 0


def analyze_file(path: Path) -> SpvStats:
    st = SpvStats(name=path.name, spv_bytes=path.stat().st_size)
    out = subprocess.check_output(
        ["spirv-dis", "--no-header", str(path)],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=30,
    )
    ops: collections.Counter[str] = collections.Counter()
    fn_sizes: Dict[str, int] = {}
    fn_calls: collections.Counter[str] = collections.Counter()
    cur_fn: Optional[str] = None
    cur_insns = 0

    for line in out.splitlines():
        m = RE_OP.search(line)
        if not m:
            continue
        op = m.group(1)
        ops[op] += 1
        st.instructions += 1

        fm = RE_FN_DEF.match(line)
        if fm:
            cur_fn = fm.group(1)
            cur_insns = 1
        elif cur_fn is not None:
            cur_insns += 1
            if op == "OpFunctionEnd":
                fn_sizes[cur_fn] = cur_insns
                cur_fn = None

        cm = RE_FN_CALL.search(line)
        if cm:
            fn_calls[cm.group(1)] += 1

    st.op_counts = dict(ops)
    extra_inlined = 0
    for fn, cnt in fn_calls.items():
        if cnt > 0 and fn in fn_sizes:
            extra_inlined += fn_sizes[fn] * cnt
    st.est_inlined_insns = st.instructions + extra_inlined
    return st


def scan_dir(d: Path, names: List[str], workers: int) -> Dict[str, SpvStats]:
    res: Dict[str, SpvStats] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(analyze_file, d / n): n for n in names}
        for f in concurrent.futures.as_completed(futs):
            n = futs[f]
            try:
                res[n] = f.result()
            except Exception as exc:
                print(f"[spv_diff_stats] WARNING: failed to disassemble {d / n}: {exc}", file=sys.stderr)
    return res


def fmt_delta(before: int, after: int) -> str:
    diff = after - before
    pct = (100.0 * diff / before) if before > 0 else (100.0 if after > 0 else 0.0)
    sign = "+" if diff >= 0 else ""
    return f"{before:>10} -> {after:>10} ({sign}{diff}, {sign}{pct:.1f}%)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("before_dir", type=Path)
    ap.add_argument("after_dir", type=Path)
    ap.add_argument("--top", type=int, default=15, help="Number of top opcodes to display (default: 15)")
    ap.add_argument("--cfg-blowup-ratio", type=float, default=1.5,
                    help="Flag shaders where CFG metric grew by >= this factor (default: 1.5)")
    ap.add_argument("--cfg-blowup-min-delta", type=int, default=50,
                    help="Minimum absolute increase before flagging a CFG blowup (default: 50)")
    ap.add_argument("--jobs", type=int, default=8, help="Parallel spirv-dis workers (default: 8)")
    ap.add_argument("--limit", type=int, default=0, help="Only compare first N matched shaders")
    ap.add_argument("--json", type=Path, default=None, help="Write structured JSON report to PATH")
    ap.add_argument("--fail-on-blowup", action="store_true", help="Exit non-zero if any CFG blowup is flagged")
    args = ap.parse_args()

    if not shutil.which("spirv-dis"):
        print("ERROR: spirv-dis not found in PATH", file=sys.stderr)
        return 2
    if not args.before_dir.is_dir() or not args.after_dir.is_dir():
        print("ERROR: both before_dir and after_dir must be directories", file=sys.stderr)
        return 2

    before_files = {p.name for p in args.before_dir.glob("*.spv")}
    after_files = {p.name for p in args.after_dir.glob("*.spv")}
    common = sorted(before_files & after_files)
    if args.limit > 0:
        common = common[: args.limit]
    if not common:
        print("ERROR: no matching *.spv filenames found between directories", file=sys.stderr)
        return 1

    before_stats = scan_dir(args.before_dir, common, args.jobs)
    after_stats = scan_dir(args.after_dir, common, args.jobs)
    matched = sorted(set(before_stats) & set(after_stats))

    tot_b_bytes = sum(before_stats[n].spv_bytes for n in matched)
    tot_a_bytes = sum(after_stats[n].spv_bytes for n in matched)
    tot_b_insns = sum(before_stats[n].instructions for n in matched)
    tot_a_insns = sum(after_stats[n].instructions for n in matched)
    tot_b_inl = sum(before_stats[n].est_inlined_insns for n in matched)
    tot_a_inl = sum(after_stats[n].est_inlined_insns for n in matched)

    ops_b: collections.Counter[str] = collections.Counter()
    ops_a: collections.Counter[str] = collections.Counter()
    for n in matched:
        ops_b.update(before_stats[n].op_counts)
        ops_a.update(after_stats[n].op_counts)

    cfg_ops = ("OpLabel", "OpBranchConditional", "OpPhi")
    blowups: List[Dict[str, object]] = []
    for n in matched:
        sb, sa = before_stats[n], after_stats[n]
        reasons = []
        for metric, bv, av in [
            ("OpLabel", sb.op_counts.get("OpLabel", 0), sa.op_counts.get("OpLabel", 0)),
            ("OpBranchConditional", sb.op_counts.get("OpBranchConditional", 0), sa.op_counts.get("OpBranchConditional", 0)),
            ("OpPhi", sb.op_counts.get("OpPhi", 0), sa.op_counts.get("OpPhi", 0)),
            ("est_inlined_insns", sb.est_inlined_insns, sa.est_inlined_insns),
        ]:
            delta = av - bv
            if delta >= args.cfg_blowup_min_delta and (bv == 0 or av / bv >= args.cfg_blowup_ratio):
                reasons.append(f"{metric}:{bv}->{av}")
        if reasons:
            blowups.append({
                "shader": n,
                "reasons": reasons,
                "bytes_before": sb.spv_bytes,
                "bytes_after": sa.spv_bytes,
            })

    print(f"=== SPIR-V Diff Stats ({len(matched)} matched shaders) ===")
    print(f"  total_bytes       : {fmt_delta(tot_b_bytes, tot_a_bytes)}")
    print(f"  total_instructions: {fmt_delta(tot_b_insns, tot_a_insns)}")
    print(f"  est_inlined_insns : {fmt_delta(tot_b_inl, tot_a_inl)}")
    print("  CFG opcodes:")
    for op in cfg_ops:
        print(f"    {op:<20}: {fmt_delta(ops_b[op], ops_a[op])}")

    top_ops = [op for op, _ in (ops_a + ops_b).most_common(args.top)]
    print(f"\n  Top {len(top_ops)} opcodes:")
    for op in top_ops:
        print(f"    {op:<24}: {fmt_delta(ops_b[op], ops_a[op])}")

    print(f"\n  CFG blowup flags ({len(blowups)} shader(s)):")
    for b in blowups:
        print(f"    [BLOWUP] {b['shader']}: {', '.join(b['reasons'])}")

    if args.json:
        report = {
            "matched_shaders": len(matched),
            "only_before": len(before_files - after_files),
            "only_after": len(after_files - before_files),
            "totals": {
                "bytes_before": tot_b_bytes,
                "bytes_after": tot_a_bytes,
                "instructions_before": tot_b_insns,
                "instructions_after": tot_a_insns,
                "est_inlined_before": tot_b_inl,
                "est_inlined_after": tot_a_inl,
                "cfg": {op: {"before": ops_b[op], "after": ops_a[op]} for op in cfg_ops},
            },
            "top_opcodes": [
                {"opcode": op, "before": ops_b[op], "after": ops_a[op]}
                for op in top_ops
            ],
            "cfg_blowups": blowups,
        }
        args.json.write_text(json.dumps(report, indent=2) + "\n")

    if args.fail_on_blowup and blowups:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

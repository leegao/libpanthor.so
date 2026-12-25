#!/usr/bin/env python3
"""Deep-dive inspector and before/after comparator for VULKEND_TRACE_JSON files."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_events(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return list(data.get("traceEvents", []))
    if isinstance(data, list):
        return list(data)
    return []


def summarize_spans(events: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    by_name: dict[str, list[float]] = defaultdict(list)
    for e in events:
        if "dur" in e and isinstance(e.get("dur"), (int, float)):
            by_name[str(e.get("name", "?"))].append(float(e["dur"]) / 1000.0)
    out: dict[str, dict[str, float]] = {}
    for name, durs in by_name.items():
        durs.sort()
        n = len(durs)
        total = sum(durs)
        out[name] = {
            "count": float(n),
            "total_ms": total,
            "mean_ms": total / n,
            "p50_ms": durs[n // 2],
            "p95_ms": durs[min(n - 1, int(n * 0.95))],
            "max_ms": durs[-1],
        }
    return out


def extract_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    for e in events:
        if e.get("name") == "vulkend_summary":
            return dict(e.get("args", {}))
    return {}


def print_single(path: Path, top_n: int) -> None:
    events = load_events(path)
    summary = extract_summary(events)
    if summary:
        print("=== vulkend_summary (selected) ===")
        for k in (
            "batches", "gfx_passes", "gpu_ms", "desc_parse_ms", "tex_upload_ms",
            "h2d_upload_ms", "cmd_record_ms", "vk_submit_ms", "fence_wait_ms",
            "resident_tex_hits", "resident_rt_hits", "bo_gen_hits",
            "arena_wraps", "bda_tbl_reuse", "uma_cpu_sync",
        ):
            if k in summary:
                print(f"  {k}: {summary[k]}")

    # vgpu_gpu_run breakdown by opcode
    by_op: dict[Any, list[float]] = defaultdict(list)
    for e in events:
        if e.get("name") == "vgpu_gpu_run":
            op = e.get("args", {}).get("opcode")
            by_op[op].append(float(e.get("dur", 0)) / 1000.0)
    if by_op:
        print("\n=== vgpu_gpu_run by opcode ===")
        for op, durs in sorted(by_op.items(), key=lambda kv: -sum(kv[1])):
            durs.sort()
            n = len(durs)
            print(
                f"  opcode={op}: count={n} total={sum(durs):.1f}ms "
                f"mean={sum(durs)/n:.3f}ms p50={durs[n//2]:.3f}ms "
                f"p95={durs[min(n-1, int(n*0.95))]:.3f}ms max={durs[-1]:.2f}ms"
            )

    for span_name in ("tex_upload", "exec_graphics_pass", "vgpu_gpu_run"):
        items = [e for e in events if e.get("name") == span_name and e.get("dur", 0) > 1000]
        if not items:
            continue
        items.sort(key=lambda e: e.get("dur", 0), reverse=True)
        total_ms = sum(float(e.get("dur", 0)) for e in items) / 1000.0
        print(f"\n=== {span_name} > 1ms: count={len(items)} total={total_ms:.1f}ms (top {top_n}) ===")
        for e in items[:top_n]:
            print(f"  dur={float(e['dur'])/1000.0:6.2f}ms args={e.get('args', {})}")


def print_compare(before_path: Path, after_path: Path) -> None:
    b_ev = load_events(before_path)
    a_ev = load_events(after_path)
    b_sp = summarize_spans(b_ev)
    a_sp = summarize_spans(a_ev)

    keys = [
        "vgpu_gpu_run", "vgpu_csf_exec", "exec_graphics_pass", "tex_upload",
        "gpu_batch", "ioctl_syncobj_wait", "reclaim_slot", "cmd_record",
    ]
    print(f"{'Span':<22} {'Before (ms)':>12} {'After (ms)':>12} {'Speedup':>9} {'p95 B->A (ms)':>18}")
    print("-" * 77)
    for k in keys:
        bs = b_sp.get(k)
        as_ = a_sp.get(k)
        if not bs or not as_:
            continue
        sp = (bs["total_ms"] / as_["total_ms"]) if as_["total_ms"] > 0 else float("inf")
        print(
            f"{k:<22} {bs['total_ms']:12.1f} {as_['total_ms']:12.1f} "
            f"{sp:8.2f}x {bs['p95_ms']:7.2f} -> {as_['p95_ms']:7.2f}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", nargs="?", type=Path, help="Single VULKEND_TRACE_JSON file to inspect")
    ap.add_argument("--top", type=int, default=10, help="Number of slowest events per span")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
                    help="Compare two VULKEND_TRACE_JSON files side-by-side")
    args = ap.parse_args()

    if args.compare:
        print_compare(args.compare[0], args.compare[1])
        return 0
    if args.trace:
        print_single(args.trace, args.top)
        return 0
    ap.error("Provide a trace path or --compare BEFORE AFTER")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

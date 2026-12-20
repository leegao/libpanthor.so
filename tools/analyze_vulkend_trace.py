#!/usr/bin/env python3
"""Analyze vulkend VULKEND_TRACE_JSON traces and VULKEND_PROFILE=1/2 logs.

Pure Python 3 stdlib; zero external dependencies.

Usage:
  python3 tools/analyze_vulkend_trace.py --trace trace.json --log run.log
  python3 tools/analyze_vulkend_trace.py --trace trace.json --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SUMMARY_RE = re.compile(r"\[vulkend:prof:summary\]\s+(.*)$")
KV_RE = re.compile(r"([a-zA-Z0-9_]+)=([0-9.]+)(ms)?")


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[int(k)]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def summarize_durations(vals_us: list[float]) -> dict[str, Any]:
    s = sorted(vals_us)
    n = len(s)
    if n == 0:
        return {"count": 0, "total_ms": 0.0, "mean_ms": 0.0, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    return {
        "count": n,
        "total_ms": round(sum(s) / 1000.0, 4),
        "mean_ms": round((sum(s) / n) / 1000.0, 4),
        "min_ms": round(s[0] / 1000.0, 4),
        "p50_ms": round(percentile(s, 50.0) / 1000.0, 4),
        "p95_ms": round(percentile(s, 95.0) / 1000.0, 4),
        "p99_ms": round(percentile(s, 99.0) / 1000.0, 4),
        "max_ms": round(s[-1] / 1000.0, 4),
    }


def parse_trace(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    events = raw.get("traceEvents", []) if isinstance(raw, dict) else []
    by_name: dict[str, list[float]] = defaultdict(list)
    slot_counts: Counter[int] = Counter()
    kicks_list: list[int] = []
    max_end_us = 0.0
    min_ts_us = float("inf")

    for ev in events:
        name = str(ev.get("name", "unknown"))
        dur = float(ev.get("dur", 0.0))
        ts = float(ev.get("ts", 0.0))
        by_name[name].append(dur)
        min_ts_us = min(min_ts_us, ts)
        max_end_us = max(max_end_us, ts + dur)
        args = ev.get("args", {}) or {}
        if "slot" in args:
            slot_counts[int(args["slot"])] += 1
        if "kicks" in args:
            kicks_list.append(int(args["kicks"]))

    wall_span_ms = (max_end_us - min_ts_us) / 1000.0 if events and max_end_us >= min_ts_us else 0.0
    return {
        "total_events": len(events),
        "wall_span_ms": round(wall_span_ms, 4),
        "spans": {k: summarize_durations(v) for k, v in sorted(by_name.items())},
        "slot_distribution": dict(sorted(slot_counts.items())),
        "kicks_per_batch": {
            "count": len(kicks_list),
            "total": sum(kicks_list),
            "mean": round(sum(kicks_list) / len(kicks_list), 2) if kicks_list else 0.0,
            "max": max(kicks_list) if kicks_list else 0,
        },
    }


def parse_prof_summaries(text: str) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for line in text.splitlines():
        m = SUMMARY_RE.search(line)
        if not m:
            continue
        row: dict[str, float] = {}
        for k, v, _unit in KV_RE.findall(m.group(1)):
            row[k] = float(v)
        if row:
            out.append(row)
    return out


def diagnose(trace_data: dict[str, Any] | None, summaries: list[dict[str, float]]) -> list[str]:
    findings: list[str] = []
    for i, s in enumerate(summaries):
        tag = f"summary[{i}]"
        batches = s.get("batches", 0)
        gfx = s.get("gfx", 0)
        coalesced = s.get("coalesced_draws", 0)
        cpu_hash = s.get("cpu_hash", 0.0)
        smp_miss = s.get("sampler_misses", 0)
        smp_hit = s.get("sampler_hits", 0)
        async_sub = s.get("async_submits", 0)
        d2h_skip = s.get("d2h_skipped", 0)
        uma_pages = s.get("uma_zc_pages", 0)
        compute = s.get("compute", 0)

        if gfx >= 16 and batches >= gfx:
            findings.append(f"[WARN] {tag}: async batching inactive ({int(gfx)} gfx passes in {int(batches)} batches).")
        if gfx >= 16 and coalesced == 0:
            findings.append(f"[INFO] {tag}: 0 coalesced draws across {int(gfx)} gfx passes (check render target / loadOp / barrier transitions).")
        if cpu_hash >= 0.5:
            findings.append(f"[WARN] {tag}: cpu_hash={cpu_hash:.2f} ms (verify VULKEND_BO_GEN_TRACKING=1 or test VULKEND_WRITE_WATCH=1).")
        if smp_hit + smp_miss >= 10 and smp_miss > max(4, (smp_hit + smp_miss) * 0.2):
            findings.append(f"[WARN] {tag}: high sampler miss rate ({int(smp_miss)} misses / {int(smp_hit)} hits).")
        if gfx >= 16 and d2h_skip == 0:
            findings.append(f"[INFO] {tag}: d2h_skipped=0 (check VULKEND_LAZY_D2H=1 or readback-forced draws).")
        if compute >= 4 and uma_pages == 0:
            findings.append(f"[INFO] {tag}: uma_zc_pages=0 across {int(compute)} compute dispatches (check VULKEND_UMA_ZEROCOPY=1).")
        if batches >= 3 and async_sub == 0:
            findings.append(f"[INFO] {tag}: async_submits=0 (all batches waited synchronously; >64 draws/batch triggers async ring submit).")

    if trace_data and trace_data.get("slot_distribution"):
        slots = trace_data["slot_distribution"]
        if len(slots) == 1 and trace_data["total_events"] >= 6:
            findings.append("[INFO] trace: only 1 FrameSlot used (check VULKEND_MAX_INFLIGHT=3).")
    if not findings:
        findings.append("[OK] No obvious structural bottlenecks flagged.")
    return findings


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = ["### vulkend Trace & Profile Analysis"]
    if report.get("trace"):
        tr = report["trace"]
        lines.append(
            f"- **Trace Events:** `{tr['total_events']}` | **Wall Span:** `{tr['wall_span_ms']:.3f} ms` | "
            f"**Slots:** `{tr['slot_distribution']}` | **Kicks/Batch:** mean `{tr['kicks_per_batch']['mean']}` (max `{tr['kicks_per_batch']['max']}`)"
        )
        if tr["spans"]:
            lines.append("")
            lines.append("| Span | Count | Total (ms) | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for name, st in tr["spans"].items():
                lines.append(
                    f"| `{name}` | {st['count']} | {st['total_ms']:.3f} | {st['mean_ms']:.3f} | "
                    f"{st['p50_ms']:.3f} | {st['p95_ms']:.3f} | {st['p99_ms']:.3f} | {st['max_ms']:.3f} |"
                )
    if report.get("prof_summaries"):
        lines.append("")
        lines.append("| # | batches | async | gfx | coalesced | submit_wait (ms) | readback (ms) | gpu (ms) | cpu_hash (ms) | smp hit/miss | d2h_skip | uma_zc_pages |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for idx, s in enumerate(report["prof_summaries"]):
            lines.append(
                f"| {idx} | {int(s.get('batches', 0))} | {int(s.get('async_submits', 0))} | {int(s.get('gfx', 0))} | "
                f"{int(s.get('coalesced_draws', 0))} | {s.get('submit_wait', 0.0):.2f} | {s.get('readback', 0.0):.2f} | "
                f"{s.get('gpu_ms', 0.0):.2f} | {s.get('cpu_hash', 0.0):.2f} | {int(s.get('sampler_hits', 0))}/{int(s.get('sampler_misses', 0))} | "
                f"{int(s.get('d2h_skipped', 0))} | {int(s.get('uma_zc_pages', 0))} |"
            )
        has_stages = any(
            any(k in s for k in ("desc_parse", "shader_lift", "pso_lookup", "h2d_upload", "cmd_record", "vk_submit", "fence_wait", "d2h_readback"))
            for s in report["prof_summaries"]
        )
        if has_stages:
            lines.append("")
            lines.append("| # | desc_parse | shader_lift | pso_lookup | h2d_upload | cmd_record | vk_submit | fence_wait | d2h_readback | gpu_tile_ops | demand_d2h |")
            lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for idx, s in enumerate(report["prof_summaries"]):
                lines.append(
                    f"| {idx} | {s.get('desc_parse', 0.0):.2f} | {s.get('shader_lift', 0.0):.2f} | {s.get('pso_lookup', 0.0):.2f} | "
                    f"{s.get('h2d_upload', 0.0):.2f} | {s.get('cmd_record', 0.0):.2f} | {s.get('vk_submit', 0.0):.2f} | "
                    f"{s.get('fence_wait', 0.0):.2f} | {s.get('d2h_readback', 0.0):.2f} | "
                    f"{int(s.get('gpu_tile_ops', 0))} | {int(s.get('demand_d2h_faults', 0))} |"
                )
    if report.get("diagnostics"):
        lines.append("")
        lines.append("**Diagnostics:**")
        for f in report["diagnostics"]:
            lines.append(f"- {f}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze vulkend JSON traces and VULKEND_PROFILE logs.")
    ap.add_argument("--trace", type=Path, help="Path to VULKEND_TRACE_JSON output file")
    ap.add_argument("--log", type=Path, help="Path to stderr/stdout log containing [vulkend:prof:summary]")
    ap.add_argument("--json", type=Path, dest="out_json", help="Write structured JSON report to this path")
    args = ap.parse_args()

    if not args.trace and not args.log:
        ap.error("Provide at least --trace or --log")

    trace_data = parse_trace(args.trace) if args.trace and args.trace.exists() else None
    summaries = (
        parse_prof_summaries(args.log.read_text(encoding="utf-8", errors="replace"))
        if args.log and args.log.exists()
        else []
    )
    report: dict[str, Any] = {
        "trace": trace_data,
        "prof_summaries": summaries,
        "diagnostics": diagnose(trace_data, summaries),
    }
    print(render_markdown(report))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

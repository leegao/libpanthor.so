#!/usr/bin/env python3
"""Summarize GFXReconstruct lockstep divergences and frame diffs against an LVP control run."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

FRAME_RE = re.compile(r"_frame_(\d+)\.png$")
LOCKSTEP_DIFF_RE = re.compile(
    r"(VULKEND_GFX_LOCKSTEP|VULKEND_LOCKSTEP|LOCKSTEP)\s+DIFF\b.*"
)
GFX_LOCKSTEP_DIFF_RE = re.compile(r"VULKEND_GFX_LOCKSTEP\s+DIFF\b")
COMP_LOCKSTEP_DIFF_RE = re.compile(r"(?:^|[^A-Za-z0-9_])(?:VULKEND_LOCKSTEP|LOCKSTEP)\s+DIFF\b")
BDA_FAULT_RE = re.compile(r"\[BDA_FAULT\]")
COMPUTE_REJECT_RE = re.compile(r"COMPUTE_REJECT")
CTX_RE = re.compile(
    r"\[(nterp_csf_gfx|nterp_csf_bridge|vulkend_gfx|tex_stage|vulkend_attr)\]\s+"
    r"(PREPARE_VULKEND|VULKEND_ROUTE|VULKEND_GFX_ROUTE|VULKEND_GFX_FAIL_EARLY|"
    r"VULKEND_COMPUTE_FAIL_EARLY|ok\b|tbl=)"
)
MAX_DELTA_RE = re.compile(r"max_delta=(\d+)")


def collect_frames(directory: Path) -> dict[int, Path]:
    frames: dict[int, Path] = {}
    if not directory.is_dir():
        return frames
    for p in sorted(directory.glob("*.png")):
        m = FRAME_RE.search(p.name)
        if m:
            frames[int(m.group(1))] = p
    return frames


def cmd_compare_frames(args: argparse.Namespace) -> int:
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        print(f"ERROR: numpy/Pillow required for compare-frames: {exc}", file=sys.stderr)
        return 2

    ctrl = collect_frames(Path(args.control_dir))
    test = collect_frames(Path(args.test_dir))
    if not ctrl:
        print(f"No control frames found in {args.control_dir}")
        return 0
    if not test:
        print(f"No test frames found in {args.test_dir}")
        return 0

    all_nums = sorted(set(ctrl.keys()) | set(test.keys()))
    first_div: dict | None = None
    rows: list[str] = []

    for n in all_nums:
        if n not in ctrl:
            rows.append(f"| {n} | missing in control | - | - | ⚠️ |")
            if first_div is None:
                first_div = {"frame": n, "reason": "missing in control"}
            continue
        if n not in test:
            rows.append(f"| {n} | missing in test | - | - | ⚠️ |")
            if first_div is None:
                first_div = {"frame": n, "reason": "missing in test"}
            continue

        im_c = np.asarray(Image.open(ctrl[n]).convert("RGB"), dtype=np.float32)
        im_t = np.asarray(Image.open(test[n]).convert("RGB"), dtype=np.float32)
        if im_c.shape != im_t.shape:
            rows.append(f"| {n} | shape mismatch {im_t.shape} vs {im_c.shape} | - | - | ❌ |")
            if first_div is None:
                first_div = {
                    "frame": n,
                    "reason": f"shape mismatch {im_t.shape} vs {im_c.shape}",
                }
            continue

        diff = np.abs(im_t - im_c)
        mae = float(diff.mean())
        max_err = float(diff.max())
        pct_gt = float((diff.max(axis=2) > args.threshold).mean() * 100.0)
        diverged = (mae > args.max_mae) or (pct_gt > args.max_pct_diff)
        status = "❌ DIFF" if diverged else "✅ MATCH"
        rows.append(f"| {n} | {mae:.4f} | {max_err:.1f} | {pct_gt:.3f}% | {status} |")

        if diverged and first_div is None:
            first_div = {
                "frame": n,
                "reason": f"MAE={mae:.4f}, max={max_err:.1f}, pct_gt_{args.threshold:g}={pct_gt:.3f}%",
                "ctrl": ctrl[n],
                "test": test[n],
                "diff": diff,
            }

    print("### Frame Diff vs Vanilla LVP Control")
    print()
    print(f"| Frame | MAE | Max err | Pixels > {args.threshold:g} | Status |")
    print("| ---: | ---: | ---: | ---: | :---: |")
    for r in rows:
        print(r)
    print()
    if first_div is None:
        print(f"**First divergence vs LVP control:** None (all {len(all_nums)} frames within MAE ≤ {args.max_mae}, pct ≤ {args.max_pct_diff}%).")
    else:
        print(f"**First divergence vs LVP control:** Frame `{first_div['frame']}` — {first_div['reason']}")
        if args.diff_out and "diff" in first_div:
            out_path = Path(args.diff_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            vis = np.clip(first_div["diff"] * 4.0, 0, 255).astype(np.uint8)
            Image.fromarray(vis).save(out_path)
            print(f"Saved 4x amplified diff PNG: `{out_path}`")
    return 0


def cmd_first_divergence(args: argparse.Namespace) -> int:
    log_path = Path(args.log)
    if not log_path.is_file():
        print(f"No log file found at {log_path}")
        return 0

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    recent_ctx: list[str] = []
    first_idx: int | None = None
    diff_lines: list[str] = []
    max_delta = 0

    for idx, line in enumerate(lines):
        if LOCKSTEP_DIFF_RE.search(line):
            diff_lines.append(line.strip())
            dm = MAX_DELTA_RE.search(line)
            if dm:
                max_delta = max(max_delta, int(dm.group(1)))
            if first_idx is None:
                first_idx = idx
                # Keep up to 10 preceding context lines leading to the first divergence.
                start = max(0, idx - 12)
                for c in lines[start:idx]:
                    s = c.strip()
                    if s and (CTX_RE.search(s) or s.startswith("p0:")):
                        recent_ctx.append(s)

    print("### Lockstep Trace (vulkend/valhall2spirv vs nterp)")
    print()
    if first_idx is None:
        print("**First lockstep divergence:** None detected (0 DIFF lines).")
        return 0

    print(f"- **Total DIFF lines:** `{len(diff_lines)}`")
    print(f"- **Max byte delta:** `{max_delta}`")
    print(f"- **First divergence (log line {first_idx + 1}):**")
    print()
    print("```log")
    for c in recent_ctx[-10:]:
        print(c)
    print(diff_lines[0])
    print("```")
    if len(diff_lines) > 1:
        print()
        print("<details><summary>Additional lockstep DIFF lines (first 20)</summary>")
        print()
        print("```log")
        for dl in diff_lines[1:21]:
            print(dl)
        print("```")
        print("</details>")
    return 0


def summarize_replay_log(lines: list[str]) -> dict[str, object]:
    bda_fault_count = 0
    compute_reject_count = 0
    gfx_lockstep_diffs = 0
    comp_lockstep_diffs = 0
    distinct_bda_faults: list[str] = []
    seen_bda: set[str] = set()

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if BDA_FAULT_RE.search(line):
            bda_fault_count += 1
            if line not in seen_bda and len(distinct_bda_faults) < 16:
                seen_bda.add(line)
                distinct_bda_faults.append(line)
        if COMPUTE_REJECT_RE.search(line):
            compute_reject_count += 1
        if GFX_LOCKSTEP_DIFF_RE.search(line):
            gfx_lockstep_diffs += 1
        elif COMP_LOCKSTEP_DIFF_RE.search(line):
            comp_lockstep_diffs += 1

    return {
        "bda_fault_count": bda_fault_count,
        "compute_reject_count": compute_reject_count,
        "gfx_lockstep_diffs": gfx_lockstep_diffs,
        "comp_lockstep_diffs": comp_lockstep_diffs,
        "distinct_bda_faults": distinct_bda_faults,
    }


def cmd_summarize_log(args: argparse.Namespace) -> int:
    log_path = Path(args.log)
    if not log_path.is_file():
        print(f"No log file found at {log_path}")
        return 0

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    summary = summarize_replay_log(lines)

    print("### Runtime Diagnostics Summary")
    print()
    print("| Metric | Count |")
    print("| :--- | ---: |")
    print(f"| `bda_fault_count` | `{summary['bda_fault_count']}` |")
    print(f"| `compute_reject_count` | `{summary['compute_reject_count']}` |")
    print(f"| `gfx_lockstep_diffs` | `{summary['gfx_lockstep_diffs']}` |")
    print(f"| `comp_lockstep_diffs` | `{summary['comp_lockstep_diffs']}` |")

    distinct_bda: list[str] = summary["distinct_bda_faults"]  # type: ignore[assignment]
    if distinct_bda:
        print()
        print(f"<details><summary>Distinct [BDA_FAULT] signatures ({len(distinct_bda)})</summary>")
        print()
        print("```log")
        for sig in distinct_bda:
            print(sig)
        print("```")
        print("</details>")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GFXReconstruct divergence and control diff helper")
    sub = p.add_subparsers(dest="subcmd", required=True)

    pc = sub.add_parser("compare-frames", help="Compare replayed PNG frames against LVP control")
    pc.add_argument("--control-dir", required=True)
    pc.add_argument("--test-dir", required=True)
    pc.add_argument("--threshold", type=float, default=2.0)
    pc.add_argument("--max-mae", type=float, default=1.0)
    pc.add_argument("--max-pct-diff", type=float, default=1.0)
    pc.add_argument("--diff-out", help="Optional path to save 4x amplified diff PNG of first divergent frame")
    pc.set_defaults(func=cmd_compare_frames)

    pf = sub.add_parser("first-divergence", help="Extract first lockstep divergence from replay log")
    pf.add_argument("--log", required=True)
    pf.set_defaults(func=cmd_first_divergence)

    ps = sub.add_parser("summarize-log", help="Summarize BDA faults, compute rejects, and lockstep diffs from replay log")
    ps.add_argument("--log", required=True)
    ps.set_defaults(func=cmd_summarize_log)
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

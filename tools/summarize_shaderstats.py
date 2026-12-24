#!/usr/bin/env python3
"""Summarize RADV_DEBUG=shaderstats output sorted by code size / spills.

Pure Python 3 stdlib; zero external dependencies.

Usage:
  MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats <cmd> 2>&1 | python3 tools/summarize_shaderstats.py
  python3 tools/summarize_shaderstats.py --log radv_stats.log --top 15
  python3 tools/summarize_shaderstats.py --log radv_stats.log --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

FIELD_PATTERNS: dict[str, re.Pattern[str]] = {
    "code_size": re.compile(r"Code size:\s*(\d+)"),
    "vgprs": re.compile(r"(?<!Spilled )(?<!Pre-Sched )VGPRs:\s*(\d+)"),
    "sgprs": re.compile(r"(?<!Spilled )(?<!Pre-Sched )SGPRs:\s*(\d+)"),
    "spilled_vgprs": re.compile(r"Spilled VGPRs:\s*(\d+)"),
    "spilled_sgprs": re.compile(r"Spilled SGPRs:\s*(\d+)"),
    "scratch_size": re.compile(r"Scratch size:\s*(\d+)"),
    "lds_size": re.compile(r"LDS size:\s*(\d+)"),
    "pre_sched_sgprs": re.compile(r"Pre-Sched SGPRs:\s*(\d+)"),
    "pre_sched_vgprs": re.compile(r"Pre-Sched VGPRs:\s*(\d+)"),
}


def parse_shaderstats(text: str) -> list[dict[str, Any]]:
    blocks = re.findall(
        r"\*\*\* SHADER STATS \*\*\*(.*?)(?=\*\*\* SHADER STATS \*\*\*|\[vulkend|\Z)",
        text,
        re.S,
    )
    rows: list[dict[str, Any]] = []
    for idx, blk in enumerate(blocks):
        entry: dict[str, Any] = {"index": idx}
        for key, pat in FIELD_PATTERNS.items():
            m = pat.search(blk)
            if m:
                entry[key] = int(m.group(1))
        if "code_size" in entry:
            rows.append(entry)
    return rows


def format_table(rows: list[dict[str, Any]], top: int) -> str:
    if not rows:
        return "No *** SHADER STATS *** blocks found (try MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats).\n"
    sorted_rows = sorted(
        rows,
        key=lambda r: (
            r.get("code_size", 0),
            r.get("spilled_vgprs", 0),
            r.get("spilled_sgprs", 0),
        ),
        reverse=True,
    )
    total_spilled_vgpr = sum(r.get("spilled_vgprs", 0) for r in rows)
    total_spilled_sgpr = sum(r.get("spilled_sgprs", 0) for r in rows)
    max_code = sorted_rows[0].get("code_size", 0)
    lines = [
        f"shaders={len(rows)} max_code_size={max_code} "
        f"total_spilled_vgprs={total_spilled_vgpr} total_spilled_sgprs={total_spilled_sgpr}",
        f"{'CodeSize':>9} {'VGPRs':>6} {'SGPRs':>6} {'SpillV':>7} {'SpillS':>7} {'Scratch':>8} {'PreV':>5} {'PreS':>5}",
        "-" * 61,
    ]
    for r in sorted_rows[:top]:
        lines.append(
            f"{r.get('code_size', -1):9d} "
            f"{r.get('vgprs', -1):6d} "
            f"{r.get('sgprs', -1):6d} "
            f"{r.get('spilled_vgprs', 0):7d} "
            f"{r.get('spilled_sgprs', 0):7d} "
            f"{r.get('scratch_size', 0):8d} "
            f"{r.get('pre_sched_vgprs', -1):5d} "
            f"{r.get('pre_sched_sgprs', -1):5d}"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize RADV_DEBUG=shaderstats output.")
    ap.add_argument("--log", type=Path, help="Input log file (defaults to stdin)")
    ap.add_argument("--top", type=int, default=15, help="Number of top shaders to display")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    text = args.log.read_text(errors="replace") if args.log else sys.stdin.read()
    rows = parse_shaderstats(text)
    if args.json:
        sorted_rows = sorted(rows, key=lambda r: r.get("code_size", 0), reverse=True)
        print(json.dumps({"count": len(rows), "shaders": sorted_rows[: args.top]}, indent=2))
    else:
        sys.stdout.write(format_table(rows, args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

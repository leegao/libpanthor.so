#!/usr/bin/env python3
"""Generic local profiling suite for libpanthor / vulkend.

Pure Python 3 stdlib; works on Lavapipe (sandbox) and host GPUs (RADV/ANV/NVIDIA/PanVK/DDK).

Subcommands:
  bench    Compile & run tools/bench_vulkend_frame.cpp across Phase 6 ablation presets
  app      Run any local binary (vkmark, vkcube, Wine/DXVK app, etc.) under VULKEND_PROFILE=2 + trace
  compare  Diff two JSON reports produced by `bench` or `app` and flag regressions
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import analyze_vulkend_trace as avt  # noqa: E402

ABLATION_PRESETS: dict[str, dict[str, str]] = {
    "full_default": {},
    "single_slot": {"VULKEND_MAX_INFLIGHT": "1"},
    "no_coalesce": {"VULKEND_COALESCE_DRAWS": "0"},
    "no_bo_gen": {"VULKEND_BO_GEN_TRACKING": "0"},
    "no_disk_cache": {"VULKEND_DISK_CACHE": "0"},
    "write_watch": {"VULKEND_WRITE_WATCH": "1"},
}


def find_vulkan_headers(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_sdk = os.environ.get("VULKAN_SDK")
    if env_sdk:
        candidates.append(Path(env_sdk) / "include")
    cpath = os.environ.get("CPATH", "")
    for p in cpath.split(":"):
        if p:
            candidates.append(Path(p))
    # Search session build_env if present
    parent = REPO_ROOT.parent
    candidates.append(parent / "build_env" / "tools" / "vulkan-headers" / "include")
    candidates.append(Path("/usr/include"))
    for c in candidates:
        if (c / "vulkan" / "vulkan.h").exists():
            return c
    raise FileNotFoundError("Could not locate vulkan/vulkan.h; pass --vulkan-include <dir>")


def compile_bench(build_dir: Path, out_bin: Path, vulkan_include: Path) -> None:
    libvulkend = build_dir / "src" / "vulkend" / "libvulkend.a"
    if not libvulkend.exists():
        raise FileNotFoundError(f"Missing {libvulkend}; build vulkend first")
    cmd = [
        "g++", "-O3", "-std=gnu++20",
        f"-I{REPO_ROOT / 'src/vulkend/include'}",
        f"-I{REPO_ROOT / 'src/vulkend/generated'}",
        f"-I{REPO_ROOT / 'src/vulkend/src/valhall_csf_gpu'}",
        f"-I{REPO_ROOT / 'src/vulkend/src/runtime'}",
        f"-I{vulkan_include}",
        str(REPO_ROOT / "tools" / "bench_vulkend_frame.cpp"),
        str(libvulkend),
        "-ldl", "-lpthread",
        "-o", str(out_bin),
    ]
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)


def run_with_rss(cmd: list[str], env: dict[str, str], timeout_s: int) -> tuple[int, str, str, float, float]:
    t0 = time.monotonic()
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        proc = subprocess.run(
            cmd, env=env, text=True, capture_output=True, timeout=timeout_s
        )
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc = 124
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    # Note: ru_maxrss on Linux is in KiB and tracks lifetime max across children
    peak_rss_mb = max(r0.ru_maxrss, r1.ru_maxrss) / 1024.0
    return rc, out, err, elapsed_ms, peak_rss_mb


def cmd_bench(args: argparse.Namespace) -> int:
    vk_inc = find_vulkan_headers(args.vulkan_include)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_bin = out_dir / "bench_vulkend_frame"
    compile_bench(Path(args.build_dir), bench_bin, vk_inc)

    presets = [p.strip() for p in args.presets.split(",") if p.strip()]
    results: dict[str, Any] = {"mode": "bench", "presets": {}}

    for preset in presets:
        if preset not in ABLATION_PRESETS:
            print(f"[SKIP] Unknown preset: {preset}", file=sys.stderr)
            continue
        env = dict(os.environ)
        env["VULKEND_PROFILE"] = str(args.profile_level)
        trace_path = out_dir / f"trace_{preset}.json"
        if trace_path.exists():
            trace_path.unlink()
        env["VULKEND_TRACE_JSON"] = str(trace_path)
        env.update(ABLATION_PRESETS[preset])

        bench_json = out_dir / f"bench_{preset}.json"
        cmd = [str(bench_bin), "--frames", str(args.frames), "--draws", str(args.draws), "--json", str(bench_json)]
        rc, out, err, elapsed_ms, peak_rss_mb = run_with_rss(cmd, env, args.timeout)
        log_path = out_dir / f"bench_{preset}.log"
        log_path.write_text(out + "\n" + err, encoding="utf-8")

        metrics: dict[str, Any] = {}
        if bench_json.exists():
            metrics = json.loads(bench_json.read_text(encoding="utf-8"))
        trace_data = avt.parse_trace(trace_path) if trace_path.exists() else None
        summaries = avt.parse_prof_summaries(out + "\n" + err)

        results["presets"][preset] = {
            "rc": rc,
            "elapsed_ms": round(elapsed_ms, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "metrics": metrics,
            "trace": trace_data,
            "prof_summaries": summaries,
            "diagnostics": avt.diagnose(trace_data, summaries),
        }
        status = "OK" if rc == 0 else f"RC={rc}"
        print(f"[{status}] preset={preset} elapsed={elapsed_ms:.1f}ms peak_rss={peak_rss_mb:.1f}MiB")

    # Print comparison summary across presets
    print("\n| Preset | Color+D32 Async (ms/fr) | FPS | 2D_ARRAY (ms/fr) | Ring-70 (ms/batch) | 16 MiB Read Range (ms) | Hash 8.3 MB (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for preset, data in results["presets"].items():
        m = data.get("metrics", {}).get("benchmarks", {})
        c32 = m.get("gfx_color_d32_async_ms", 0.0)
        fps = (1000.0 / c32) if c32 > 0 else 0.0
        arr = m.get("gfx_2d_array_async_ms", 0.0)
        ring = m.get("gfx_ring70_ms_per_batch", 0.0)
        memr = m.get("mem_read_16m_range_ms", 0.0)
        hms = m.get("fnv1a_8_3mb_ms", 0.0)
        print(f"| `{preset}` | {c32:.2f} | {fps:.1f} | {arr:.2f} | {ring:.2f} | {memr:.3f} | {hms:.3f} |")

    out_json = out_dir / "profile_report.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nReport written to {out_json}")
    return 0


def cmd_app(args: argparse.Namespace) -> int:
    if not args.command:
        print("Provide a command after `--`", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "app_trace.json"
    if trace_path.exists():
        trace_path.unlink()
    env = dict(os.environ)
    env["VULKEND_PROFILE"] = str(args.profile_level)
    env["VULKEND_TRACE_JSON"] = str(trace_path)

    rc, out, err, elapsed_ms, peak_rss_mb = run_with_rss(args.command, env, args.timeout)
    log_path = out_dir / "app.log"
    log_path.write_text(out + "\n" + err, encoding="utf-8")
    trace_data = avt.parse_trace(trace_path) if trace_path.exists() else None
    summaries = avt.parse_prof_summaries(out + "\n" + err)
    report = {
        "mode": "app",
        "command": args.command,
        "rc": rc,
        "elapsed_ms": round(elapsed_ms, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "trace": trace_data,
        "prof_summaries": summaries,
        "diagnostics": avt.diagnose(trace_data, summaries),
    }
    print(f"rc={rc} elapsed={elapsed_ms:.1f}ms peak_rss={peak_rss_mb:.1f}MiB")
    print(avt.render_markdown(report))
    out_json = out_dir / "app_profile_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if rc == 0 else rc


def cmd_compare(args: argparse.Namespace) -> int:
    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.cand).read_text(encoding="utf-8"))
    bp = base.get("presets", {}).get(args.preset, {}).get("metrics", {}).get("benchmarks", {})
    cp = cand.get("presets", {}).get(args.preset, {}).get("metrics", {}).get("benchmarks", {})
    if not bp or not cp:
        print(f"Preset `{args.preset}` missing benchmark metrics in one of the reports.", file=sys.stderr)
        return 1
    print(f"| Metric ({args.preset}) | Base | Candidate | Delta | Speedup | Status |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    regressions = 0
    for k in sorted(set(bp.keys()) & set(cp.keys())):
        bv = float(bp[k])
        cv = float(cp[k])
        if bv <= 0:
            continue
        delta_pct = ((cv - bv) / bv) * 100.0
        speedup = (bv / cv) if cv > 0 else 0.0
        status = "OK"
        if delta_pct > args.threshold_pct:
            status = "REGRESSION"
            regressions += 1
        elif delta_pct < -args.threshold_pct:
            status = "FASTER"
        print(f"| `{k}` | {bv:.3f} | {cv:.3f} | {delta_pct:+.1f}% | {speedup:.2f}x | {status} |")
    return 1 if regressions > 0 and args.fail_on_regression else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Generic local profiling suite for libpanthor / vulkend.")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    pb = sub.add_parser("bench", help="Compile & run bench_vulkend_frame across ablation presets")
    pb.add_argument("--build-dir", default="build")
    pb.add_argument("--vulkan-include", default=None)
    pb.add_argument("--out-dir", default="profile_out")
    pb.add_argument("--presets", default="full_default,single_slot,no_coalesce,no_bo_gen")
    pb.add_argument("--frames", type=int, default=5)
    pb.add_argument("--draws", type=int, default=16)
    pb.add_argument("--profile-level", type=int, default=1)
    pb.add_argument("--timeout", type=int, default=120)
    pb.set_defaults(func=cmd_bench)

    pa = sub.add_parser("app", help="Profile any command with VULKEND_PROFILE + trace + RSS")
    pa.add_argument("--out-dir", default="profile_out")
    pa.add_argument("--profile-level", type=int, default=2)
    pa.add_argument("--timeout", type=int, default=120)
    pa.add_argument("command", nargs=argparse.REMAINDER)
    pa.set_defaults(func=cmd_app)

    pc = sub.add_parser("compare", help="Compare two bench JSON reports")
    pc.add_argument("base")
    pc.add_argument("cand")
    pc.add_argument("--preset", default="full_default")
    pc.add_argument("--threshold-pct", type=float, default=10.0)
    pc.add_argument("--fail-on-regression", action="store_true")
    pc.set_defaults(func=cmd_compare)

    args = ap.parse_args()
    if args.subcmd == "app" and args.command and args.command[0] == "--":
        args.command = args.command[1:]
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

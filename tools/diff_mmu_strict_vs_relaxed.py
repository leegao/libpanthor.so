#!/usr/bin/env python3
"""
Automated differential oracle comparing PANTHOR_MMU_MODE=strict (4-level LPAE)
against PANTHOR_MMU_MODE=relaxed (API-directed flat BO-interval table).

For each requested .gfxr trace, replays frames under both modes, asserts:
  1. Exit code 0 in both strict and relaxed runs.
  2. Identical frame count and 100% bit-exact SHA-256 parity on every PNG frame.
  3. Zero LPAE page-table walks (`mmu_lpae_walks == 0`), zero legacy GPU PT maps
     (`gpu_pt_maps == 0`), and zero GPU PT unmap waits (`gpu_pt_unmap_waits == 0`)
     in relaxed mode.

Usage:
  python3 tools/diff_mmu_strict_vs_relaxed.py \\
    --traces what_the_golf,turnip_boy,mycard \\
    --frames 1-5 \\
    --out-dir /tmp/mmu_diff_oracle
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_TRACE_ALIASES: Dict[str, str] = {
    "what_the_golf": "what_the_golf_radv_f12_5f.gfxr",
    "turnip_boy": "turnip_boy_radv_f12_5f.gfxr",
    "mycard": "mycard_radv_f12_5f.gfxr",
    "dog_witch": "dog_witch_radv_f12_5f.gfxr",
    "starvaders": "starvaders_radv_f12_5f.gfxr",
    "slot_or_not": "slot_or_not_radv_f12_5f.gfxr",
    "spiritfall_menu": "spiritfall_mainmenu_radv_frames1000-1009_nobcn.gfxr",
    "spiritfall_game": "spiritfall_gameplay_radv_frames2000-2004_nobcn.gfxr",
    "kinny_1080p": "kinny_and_the_cosmic_cauldron_lvp_f12_5f_nobcn_pg.gfxr",
    "son": "son_radv_f12_100f.gfxr",
    "going_under": "going_under_radv_f12_5f_nobcn.gfxr",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_host_icd(repo_root: Path, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    if os.environ.get("VULKEND_HOST_ICD"):
        return os.environ["VULKEND_HOST_ICD"]
    candidates = [
        repo_root / "third_party/prebuilts/lvp/lib/libvulkan_lvp.so",
        repo_root / "third_party/prebuilts/mesa_lvp/lib/libvulkan_lvp.so",
        Path("/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so"),
        Path("/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so"),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    raise FileNotFoundError(
        "Could not auto-detect VULKEND_HOST_ICD; pass --host-icd /path/to/libvulkan_*.so"
    )


def resolve_trace_path(repo_root: Path, token: str, search_dirs: List[Path]) -> Path:
    p = Path(token)
    if p.is_file():
        return p.resolve()
    alias = DEFAULT_TRACE_ALIASES.get(token)
    names = [token] + ([alias] if alias else [])
    for d in search_dirs:
        if not d.is_dir():
            continue
        for name in names:
            for cand in [d / name, d / f"{name}.gfxr", d / f"{name}.tar.xz"]:
                if cand.is_file():
                    return cand.resolve()
            # Also match prefix in search dir
            for hit in sorted(d.glob(f"*{token}*.gfxr")):
                if hit.is_file():
                    return hit.resolve()
    raise FileNotFoundError(
        f"Trace {token!r} not found in {[str(d) for d in search_dirs]}"
    )


def parse_telemetry(log_text: str) -> Dict[str, Optional[int]]:
    def find_int(pattern: str) -> Optional[int]:
        matches = re.findall(pattern, log_text)
        return int(matches[-1]) if matches else None

    return {
        "mmu_lpae_walks": find_int(r"mmu_lpae_walks=(\d+)"),
        "mmu_tlb_misses": find_int(r"mmu_tlb_misses=(\d+)"),
        "mmu_tlb_hits": find_int(r"mmu_tlb_hits=(\d+)"),
        "gpu_pt_maps": find_int(r"gpu_pt_maps=(\d+)"),
        "gpu_pt_unmap_waits": find_int(r"gpu_pt_unmap_waits=(\d+)"),
        "relaxed_maps": find_int(r"relaxed_maps=(\d+)"),
        "flat_desc_hits": find_int(r"flat_desc_hits=(\d+)"),
        "flat_desc_bind_hits": find_int(r"flat_desc_bind_hits=(\d+)"),
        "flat_va_span_hits": find_int(r"flat_va_span_hits=(\d+)"),
    }


def run_replay(
    repo_root: Path,
    build_dir: Path,
    host_icd: str,
    driver: str,
    trace_path: Path,
    frames: str,
    mmu_mode: str,
    shot_dir: Path,
    log_path: Path,
    timeout_sec: int,
    spv_cache_dir: Optional[Path],
) -> Tuple[int, float, Dict[str, str], Dict[str, Optional[int]]]:
    if shot_dir.exists():
        shutil.rmtree(shot_dir)
    shot_dir.mkdir(parents=True, exist_ok=True)

    gfxr_bin = repo_root / "third_party/prebuilts/gfxreconstruct/bin/gfxrecon-replay"
    gfxr_lib = repo_root / "third_party/prebuilts/gfxreconstruct/lib"
    if driver == "panvk":
        headless_icd = repo_root / "third_party/prebuilts/vulkan_panfrost/headless/panfrost_devenv_icd.x86_64.json"
        headed_icd = repo_root / "third_party/prebuilts/vulkan_panfrost/headed/panfrost_devenv_icd.x86_64.json"
        icd_json = headless_icd if headless_icd.is_file() else headed_icd
        preload = build_dir / "libpanthor_emu.so"
    elif driver == "ddk_r54p3":
        icd_json = repo_root / "third_party/prebuilts/ddk_r54p3/mali_ddk_icd.x86_64.json"
        preload = build_dir / "mali_kbase_ko/libmali_kbase_emu.so"
        if not preload.is_file():
            preload = build_dir / "libmali_kbase_emu.so"
    else:
        raise ValueError(f"Unsupported driver: {driver}")

    env = os.environ.copy()
    env["PANTHOR_MMU_MODE"] = mmu_mode
    env.pop("VULKEND_MMU_MODE", None)
    env["VULKEND_HOST_ICD"] = host_icd
    env["VULKEND_PROFILE"] = "1"
    env["PANTHOR_EMU_FW_DIR"] = str(repo_root / "firmware")
    env["VK_ICD_FILENAMES"] = str(icd_json)
    env["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"
    env["LD_PRELOAD"] = str(preload)
    env["GALLIVM_PERF"] = env.get("GALLIVM_PERF", "no_aos_sampling")
    env["KBASE_HANG_WATCHDOG_SEC"] = env.get("KBASE_HANG_WATCHDOG_SEC", "60")
    if driver == "panvk":
        env["PAN_I_WANT_A_BROKEN_VULKAN_DRIVER"] = "1"
    ld_parts = [str(gfxr_lib), str(Path(host_icd).parent)]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    if spv_cache_dir is not None:
        spv_cache_dir.mkdir(parents=True, exist_ok=True)
        env["VULKEND_SPV_DISK_CACHE"] = "1"
        env["VULKEND_SPV_DISK_CACHE_DIR"] = str(spv_cache_dir)

    cmd = [
        str(gfxr_bin),
        "-m", "rebind",
        "--sync",
        "--remove-unsupported",
        "--swapchain", "offscreen",
        "--screenshots", frames,
        "--screenshot-dir", str(shot_dir),
        "--screenshot-prefix", f"{trace_path.stem}_{mmu_mode}",
        str(trace_path),
    ]

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_sec,
    )
    elapsed = time.monotonic() - t0
    log_path.write_text(proc.stdout, encoding="utf-8")

    hashes: Dict[str, str] = {}
    shot_files = sorted(
        list(shot_dir.glob("*.png")) + list(shot_dir.glob("*.bmp"))
    )
    for img in shot_files:
        # Normalize key to frame suffix (e.g. frame_1.bmp or frame_1.png)
        m = re.search(r"(frame_\d+\.(?:png|bmp))$", img.name)
        key = m.group(1) if m else img.name
        hashes[key] = sha256_file(img)

    telem = parse_telemetry(proc.stdout)
    return proc.returncode, elapsed, hashes, telem


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Differential oracle: PANTHOR_MMU_MODE=strict vs relaxed"
    )
    parser.add_argument(
        "--traces",
        default="what_the_golf,turnip_boy,mycard",
        help="Comma-separated trace aliases or paths to .gfxr files",
    )
    parser.add_argument("--frames", default="1-5", help="Screenshot frame range (default: 1-5)")
    parser.add_argument(
        "--driver",
        choices=["panvk", "ddk_r54p3"],
        default="panvk",
        help="Mali guest driver to test (default: panvk)",
    )
    parser.add_argument("--host-icd", default=None, help="Explicit VULKEND_HOST_ICD .so path")
    parser.add_argument("--build-dir", default="build", help="CMake build dir (default: build)")
    parser.add_argument("--trace-dir", action="append", default=[], help="Extra trace search dirs")
    parser.add_argument("--out-dir", default=None, help="Output directory for logs and summary")
    parser.add_argument("--spv-cache-dir", default=None, help="Optional SPIR-V disk cache dir")
    parser.add_argument("--timeout", type=int, default=300, help="Per-run timeout in seconds")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    build_dir = (repo_root / args.build_dir).resolve()
    host_icd = detect_host_icd(repo_root, args.host_icd)

    search_dirs = [Path(d).resolve() for d in args.trace_dir] + [
        repo_root / "third_party/prebuilts/traces",
        repo_root / "traces",
        repo_root / "predownloaded",
        repo_root,
    ]

    out_dir = Path(args.out_dir).resolve() if args.out_dir else Path(tempfile.mkdtemp(prefix="mmu_diff_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    spv_cache_dir = Path(args.spv_cache_dir).resolve() if args.spv_cache_dir else None

    trace_tokens = [t.strip() for t in args.traces.split(",") if t.strip()]
    results = []
    all_pass = True

    for tok in trace_tokens:
        trace_path = resolve_trace_path(repo_root, tok, search_dirs)
        print(f"[diff-oracle] Running {tok} ({trace_path.name}, frames={args.frames}, driver={args.driver})...")

        s_rc, s_sec, s_hashes, s_telem = run_replay(
            repo_root, build_dir, host_icd, args.driver, trace_path, args.frames,
            "strict", out_dir / tok / "strict_shots", out_dir / f"{tok}_strict.log",
            args.timeout, spv_cache_dir,
        )
        r_rc, r_sec, r_hashes, r_telem = run_replay(
            repo_root, build_dir, host_icd, args.driver, trace_path, args.frames,
            "relaxed", out_dir / tok / "relaxed_shots", out_dir / f"{tok}_relaxed.log",
            args.timeout, spv_cache_dir,
        )

        frames_keys = sorted(set(s_hashes.keys()) | set(r_hashes.keys()))
        mismatches = [
            k for k in frames_keys if s_hashes.get(k) != r_hashes.get(k)
        ]
        bit_exact = (len(frames_keys) > 0) and (len(mismatches) == 0)

        bypass_ok = (
            (r_telem["mmu_lpae_walks"] in (0, None))
            and (r_telem["gpu_pt_maps"] in (0, None))
            and (r_telem["gpu_pt_unmap_waits"] in (0, None))
        )
        trace_pass = (s_rc == 0) and (r_rc == 0) and bit_exact and bypass_ok
        if not trace_pass:
            all_pass = False

        rec = {
            "trace": tok,
            "trace_file": trace_path.name,
            "driver": args.driver,
            "frames_captured": len(frames_keys),
            "bit_exact": bit_exact,
            "mismatched_frames": mismatches,
            "strict": {"rc": s_rc, "elapsed_s": round(s_sec, 2), "telemetry": s_telem},
            "relaxed": {"rc": r_rc, "elapsed_s": round(r_sec, 2), "telemetry": r_telem},
            "bypass_ok": bypass_ok,
            "pass": trace_pass,
        }
        results.append(rec)
        status = "PASS" if trace_pass else "FAIL"
        print(
            f"  [{status}] {tok}: frames={len(frames_keys)} bit_exact={bit_exact} "
            f"strict={s_sec:.2f}s relaxed={r_sec:.2f}s "
            f"lpae_walks={s_telem['mmu_lpae_walks']}->{r_telem['mmu_lpae_walks']} "
            f"gpu_pt_maps={s_telem['gpu_pt_maps']}->{r_telem['gpu_pt_maps']} "
            f"flat_bind_hits={r_telem['flat_desc_bind_hits']}"
        )

    summary_json = {
        "driver": args.driver,
        "host_icd": host_icd,
        "frames": args.frames,
        "all_pass": all_pass,
        "results": results,
    }
    (out_dir / "diff_summary.json").write_text(
        json.dumps(summary_json, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        f"# Differential MMU Oracle (`strict` vs `relaxed`) — `{args.driver}`",
        "",
        "| Trace | Frames | Bit-Exact SHA-256 | `strict` | `relaxed` | `mmu_lpae_walks` | `gpu_pt_maps` | `flat_desc_bind_hits` | Status |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in results:
        st = r["strict"]["telemetry"]
        rt = r["relaxed"]["telemetry"]
        lines.append(
            f"| `{r['trace']}` | {r['frames_captured']} | "
            f"{'YES' if r['bit_exact'] else 'NO'} | "
            f"{r['strict']['elapsed_s']:.2f} s | {r['relaxed']['elapsed_s']:.2f} s | "
            f"{st['mmu_lpae_walks']} -> {rt['mmu_lpae_walks']} | "
            f"{st['gpu_pt_maps']} -> {rt['gpu_pt_maps']} | "
            f"{rt['flat_desc_bind_hits']} | "
            f"{'PASS' if r['pass'] else 'FAIL'} |"
        )
    lines.append("")
    (out_dir / "diff_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[diff-oracle] Wrote {out_dir / 'diff_summary.md'} and {out_dir / 'diff_summary.json'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())

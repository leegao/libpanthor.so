#!/usr/bin/env python3
"""Local host-side RADV verification harness for PANTHOR_MMU_MODE strict vs relaxed.

Runs:
  1. Optional incremental build of build/ (skipped with --skip-build).
  2. Targeted 13-test CTest suite against the selected host ICD (--skip-tests to skip).
  3. Profiled strict vs relaxed A/B replays on primary traces (son 15f, going_under 5f)
     with VULKEND_PERSISTENT_GPU_PT=1 VULKEND_PROFILE=1 VULKEND_PROFILE_FINE=1
     and NO screenshots.
  4. Optional multi-game local differential telemetry suite (incl. kinny_1080p),
     NO screenshots (--skip-suite to skip).
  5. Sprint 5 repository status snapshot.
  6. Generates summary.md + summary.json and packages everything into a .tar.xz
     (excluding raw perf.data by default; pass --include-perf-data to keep it).

Example:
  python3 tools/profile_fps_local.py
  python3 tools/profile_fps_local.py --host radv --skip-build
  python3 tools/profile_fps_local.py --traces son,going_under --skip-suite
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
FPS_PY = REPO_ROOT / "tools" / "gfxrecord" / "fps.py"

CTEST_REGEX = (
    "test_lpae_tlb_and_arena|test_lpae_pgtable|test_drm_gpuvm_lpae|"
    "test_flat_mmu_intervals|test_panthor_group_submit|"
    "test_vulkend_mem_faults|test_vulkend_relaxed_slab_reclaim|"
    "test_vulkend_flat_srdt|test_vulkend_v127|test_vulkend_v144|"
    "test_vulkend_v152|test_vulkend_v213"
)

PRIMARY_TRACES: List[Tuple[str, str, str]] = [
    ("son", "gfxr/son_radv_f12_100f.gfxr", "15"),
    ("going_under", "gfxr/going_under_radv_f12_5f_nobcn.gfxr", "5"),
]

SUITE_TRACES: List[Tuple[str, str, str]] = [
    ("what_the_golf", "gfxr/what_the_golf_lvp_f12_5f.gfxr", "1-5"),
    ("turnip_boy", "gfxr/turnip_boy_commits_tax_evasion_lvp_f12_5f.gfxr", "1-5"),
    ("mycard", "gfxr/mycardisbetterthanyourcard_lvp_f12_5f.gfxr", "1-5"),
    ("dog_witch", "gfxr/dog_witch_lvp_frames100-104.gfxr", "1-5"),
    ("starvaders", "gfxr/starvaders_radv_f12_5f.gfxr", "1-5"),
    ("slot_or_not", "gfxr/slot_or_not_battle_radv_frames2000-2004_nobcn.gfxr", "1-5"),
    ("spiritfall_menu", "gfxr/spiritfall_mainmenu_radv_frames1000-1009_nobcn.gfxr", "1-5"),
    ("spiritfall_game", "gfxr/spiritfall_gameplay_radv_frames2000-2004_nobcn.gfxr", "1-5"),
    ("kinny_1080p", "gfxr/kinny_and_the_cosmic_cauldron_lvp_f12_5f_nobcn_pg.gfxr", "1-5"),
]

HOST_ICD_JSON_MAP = {
    "radv": "/usr/share/vulkan/icd.d/radeon_icd.json",
    "lvp": "/usr/share/vulkan/icd.d/lvp_icd.json",
    "anv": "/usr/share/vulkan/icd.d/intel_icd.json",
}

PROF_SUMMARY_RE = re.compile(r"\[vulkend:prof:summary\]\s+(.+)")
KV_RE = re.compile(r"(\w+)=([^\s]+)")
PERF_LINE_RE = re.compile(r"^\s*([0-9]+\.[0-9]+)%\s+(\S+)")
AFBC_LINE_RE = re.compile(r"^\s*([0-9]+\.[0-9]+)%.*afbc_encode_impl")
TOTAL_TIME_RE = re.compile(r"Total time:\s*([0-9.]+)\s*seconds", re.IGNORECASE)
LOAD_TIME_RE = re.compile(r"Load time:\s*([0-9.]+)\s*seconds", re.IGNORECASE)
AVG_FPS_RE = re.compile(r"Avg FPS \(minus F1\)\*\*\s*\|\s*\*\*`([0-9.]+)\s*fps`")
TTFF_RE = re.compile(r"Time to first frame\*\*\s*\|\s*\*\*`([0-9.]+)\s*ms`")


def _to_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    cleaned = val.strip().rstrip("ms").rstrip("%")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _to_int(val: Optional[str]) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except ValueError:
        return None


def _run_cmd(
    cmd: List[str],
    cwd: Path = REPO_ROOT,
    env: Optional[Dict[str, str]] = None,
    log_path: Optional[Path] = None,
    timeout: Optional[int] = None,
) -> Tuple[int, float, str]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        rc = proc.returncode
        out = proc.stdout
    except subprocess.TimeoutExpired as exc:
        rc = 124
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        out += f"\n[profile_fps_local] TIMEOUT after {timeout}s\n"
    dt = time.monotonic() - t0
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(out, encoding="utf-8")
    return rc, round(dt, 2), out


def _git_info() -> Dict[str, str]:
    def g(args: List[str]) -> str:
        p = subprocess.run(
            ["git", *args],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return p.stdout.strip() if p.returncode == 0 else "unknown"

    return {
        "head": g(["rev-parse", "HEAD"]),
        "short": g(["rev-parse", "--short", "HEAD"]),
        "subject": g(["log", "-1", "--format=%s"]),
        "dirty": "yes" if g(["status", "--porcelain"]) else "no",
    }


def _parse_prof_summary(run_dir: Path) -> Dict[str, str]:
    for fname in ("replay_timestamped.log", "replay.log"):
        p = run_dir / fname
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        matches = PROF_SUMMARY_RE.findall(text)
        if matches:
            return dict(KV_RE.findall(matches[-1]))
    return {}


def _parse_perf_dso_pct(run_dir: Path, dso_name: str) -> Optional[float]:
    p = run_dir / "perf_dso.txt"
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = PERF_LINE_RE.match(line)
        if m and m.group(2) == dso_name:
            return float(m.group(1))
    return None


def _parse_afbc_pct(run_dir: Path) -> Optional[float]:
    p = run_dir / "perf_top_symbols.txt"
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = AFBC_LINE_RE.match(line)
        if m:
            return float(m.group(1))
    return None


def _parse_fps_metrics(run_dir: Path) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {
        "total_s": None,
        "load_s": None,
        "avg_fps_no_f1": None,
        "active_fps_no_f1": None,
        "ttff_ms": None,
    }
    for fname in ("replay_timestamped.log", "replay.log"):
        p = run_dir / fname
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        m_tot = TOTAL_TIME_RE.findall(txt)
        m_load = LOAD_TIME_RE.findall(txt)
        if m_tot:
            out["total_s"] = float(m_tot[-1])
        if m_load:
            out["load_s"] = float(m_load[-1])
        if m_tot or m_load:
            break
    attr = run_dir / "frame_attribution.md"
    if attr.is_file():
        txt = attr.read_text(encoding="utf-8", errors="replace")
        m_fps = AVG_FPS_RE.search(txt)
        m_ttff = TTFF_RE.search(txt)
        if m_fps:
            out["avg_fps_no_f1"] = float(m_fps.group(1))
        if m_ttff:
            out["ttff_ms"] = float(m_ttff.group(1))
    fps_json = run_dir / "fps_report.json"
    if fps_json.is_file():
        try:
            fdata = json.loads(fps_json.read_text(encoding="utf-8", errors="replace"))
            frames = fdata.get("frames") or fdata.get("frame_times_ms") or []
            durs = []
            for idx, fr in enumerate(frames):
                if idx == 0:
                    continue
                ms = fr.get("duration_ms") if isinstance(fr, dict) else fr
                if isinstance(ms, (int, float)) and ms >= 1.0:
                    durs.append(float(ms))
            if durs:
                out["active_fps_no_f1"] = round(1000.0 / (sum(durs) / len(durs)), 2)
        except Exception:
            pass
    return out


def _collect_run_metrics(run_dir: Path, rc: int, elapsed_s: float) -> Dict[str, Any]:
    prof = _parse_prof_summary(run_dir)
    fps = _parse_fps_metrics(run_dir)
    return {
        "rc": rc,
        "elapsed_s": elapsed_s,
        "total_s": fps["total_s"],
        "load_s": fps["load_s"],
        "avg_fps_no_f1": fps["avg_fps_no_f1"],
        "active_fps_no_f1": fps["active_fps_no_f1"],
        "ttff_ms": fps["ttff_ms"],
        "kernel_kallsyms_pct": _parse_perf_dso_pct(run_dir, "[kernel.kallsyms]"),
        "afbc_encode_impl_pct": _parse_afbc_pct(run_dir),
        "fence_wait_ms": _to_float(prof.get("fence_wait")),
        "desc_parse_net_ms": _to_float(prof.get("desc_parse_net")),
        "cpu_hash_ms": _to_float(prof.get("cpu_hash")),
        "shader_lift_ms": _to_float(prof.get("shader_lift")),
        "gpu_pt_maps": _to_int(prof.get("gpu_pt_maps")),
        "gpu_pt_unmaps": _to_int(prof.get("gpu_pt_unmaps")),
        "gpu_pt_l2": _to_int(prof.get("gpu_pt_l2")),
        "gpu_pt_ssbo_hits": _to_int(prof.get("gpu_pt_ssbo_hits")),
        "gpu_pt_unmap_waits": _to_int(prof.get("gpu_pt_unmap_waits")),
        "relaxed_maps": _to_int(prof.get("relaxed_maps")),
        "flat_desc_hits": _to_int(prof.get("flat_desc_hits")),
        "spv_disk_hits": _to_int(prof.get("spv_disk_hits")),
        "mmu_lpae_walks": _to_int(prof.get("mmu_lpae_walks")),
        "mmu_tlb_misses": _to_int(prof.get("mmu_tlb_misses")),
        "d2h_readback_ms": _to_float(prof.get("d2h_readback")),
        "pre_tex_flushes": _to_int(prof.get("pre_tex_flushes")),
        "fmt_alias_g2g_hits": _to_int(prof.get("fmt_alias_g2g_hits")),
        "afbc_gpu_dec_hits": _to_int(prof.get("afbc_gpu_dec_hits")),
        "afbc_gpu_enc_hits": _to_int(prof.get("afbc_gpu_enc_hits")),
        "afbc_gpu_dec_rej_tiled": _to_int(prof.get("afbc_gpu_dec_rej_tiled")),
        "bo_clamp_overlap_skips": _to_int(prof.get("bo_clamp_overlap_skips")),
        "d2h_wait_ms": _to_float(prof.get("d2h_wait")),
        "d2h_enc_ms": _to_float(prof.get("d2h_enc")),
    }


def _check_sprint5_status() -> Dict[str, Any]:
    diff_tool = REPO_ROOT / "tools" / "diff_mmu_strict_vs_relaxed.py"

    def grep_hits(pattern: str, rel_paths: List[str]) -> int:
        existing = [str(REPO_ROOT / p) for p in rel_paths if (REPO_ROOT / p).exists()]
        if not existing:
            return 0
        p = subprocess.run(
            ["grep", "-rnE", pattern, *existing],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return len([ln for ln in p.stdout.splitlines() if ln.strip()])

    flat_mmu_c = REPO_ROOT / "panthor_ko" / "src" / "panthor_flat_mmu.c"
    default_mode = "unknown"
    if flat_mmu_c.is_file():
        txt = flat_mmu_c.read_text(encoding="utf-8", errors="replace")
        if "m_vulkend >= 0) ? m_vulkend :\n\t\t\t\t\t  (int)PANTHOR_MMU_MODE_STRICT" in txt:
            default_mode = "strict"
        elif "PANTHOR_MMU_MODE_RELAXED" in txt and "PANTHOR_MMU_MODE_STRICT" in txt:
            # Fallback check for default assignment line
            m = re.search(r"resolved\s*=.*?:\s*\(int\)(PANTHOR_MMU_MODE_\w+)", txt, re.S)
            if m:
                default_mode = m.group(1).replace("PANTHOR_MMU_MODE_", "").lower()

    return {
        "diff_mmu_strict_vs_relaxed_py": diff_tool.is_file(),
        "kbase_flat_mmu_refs": grep_hits(r"flat_mmu|PANTHOR_MMU_MODE|mmu_mode_relaxed", ["mali_kbase_ko/src"]),
        "ci_relaxed_refs": grep_hits(r"PANTHOR_MMU_MODE", [".github/workflows"]),
        "default_mmu_mode": default_mode,
    }


def _pct_change(old: Optional[float], new: Optional[float]) -> str:
    if old is None or new is None or old == 0:
        return "n/a"
    return f"{((new - old) / old) * 100.0:+.1f}%"


def _fmt_num(val: Any, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    if isinstance(val, float):
        return f"{val:.2f}{suffix}"
    return f"{val}{suffix}"


def _build_summary_md(report: Dict[str, Any]) -> str:
    git = report["git"]
    lines: List[str] = [
        "# Local FPS & Relaxed MMU Verification Report",
        "",
        f"- **Timestamp:** `{report['timestamp']}`",
        f"- **Commit:** `{git['short']}` ({git['subject']}) — dirty: `{git['dirty']}`",
        f"- **Host ICD:** `{report['host']}`",
        f"- **Build dir:** `{report['build_dir']}`",
        f"- **Screenshots:** `disabled`",
        f"- **Warmup:** `{report.get('warmup', False)}`",
        f"- **SPV cache dir:** `{report.get('spv_cache_dir') or 'disabled'}`",
        "",
    ]

    if "ctest" in report:
        ct = report["ctest"]
        lines += [
            "## 1. Targeted CTest Suite",
            "",
            f"- **Result:** `rc={ct['rc']}` ({ct['elapsed_s']:.2f} s)",
            f"- **Summary:** `{ct.get('summary_line', 'see ctest.log')}`",
            "",
        ]

    if report.get("primary"):
        lines += [
            "## 2. Primary A/B Profile (`strict` vs `relaxed`)",
            "",
        ]
        for name, pair in report["primary"].items():
            s = pair.get("strict", {})
            r = pair.get("relaxed", {})
            s2_ok = (
                (r.get("gpu_pt_unmap_waits") == 0)
                and (r.get("mmu_lpae_walks") == 0)
                and (r.get("gpu_pt_maps") == 0)
            )
            lines += [
                f"### `{name}`",
                "",
                "| Metric | `strict` | `relaxed` | Delta |",
                "| :--- | ---: | ---: | ---: |",
                f"| Return code / elapsed | `{s.get('rc')}` / {_fmt_num(s.get('elapsed_s'), ' s')} | `{r.get('rc')}` / {_fmt_num(r.get('elapsed_s'), ' s')} | — |",
                f"| Total time | {_fmt_num(s.get('total_s'), ' s')} | {_fmt_num(r.get('total_s'), ' s')} | {_pct_change(s.get('total_s'), r.get('total_s'))} |",
                f"| Avg FPS (no F1) | {_fmt_num(s.get('avg_fps_no_f1'), ' fps')} | {_fmt_num(r.get('avg_fps_no_f1'), ' fps')} | {_pct_change(s.get('avg_fps_no_f1'), r.get('avg_fps_no_f1'))} |",
                f"| TTFF | {_fmt_num(s.get('ttff_ms'), ' ms')} | {_fmt_num(r.get('ttff_ms'), ' ms')} | {_pct_change(s.get('ttff_ms'), r.get('ttff_ms'))} |",
                f"| `[kernel.kallsyms]` | {_fmt_num(s.get('kernel_kallsyms_pct'), '%')} | {_fmt_num(r.get('kernel_kallsyms_pct'), '%')} | {_pct_change(s.get('kernel_kallsyms_pct'), r.get('kernel_kallsyms_pct'))} |",
                f"| `fence_wait_ms` | {_fmt_num(s.get('fence_wait_ms'), ' ms')} | {_fmt_num(r.get('fence_wait_ms'), ' ms')} | {_pct_change(s.get('fence_wait_ms'), r.get('fence_wait_ms'))} |",
                f"| `shader_lift_ms` | {_fmt_num(s.get('shader_lift_ms'), ' ms')} | {_fmt_num(r.get('shader_lift_ms'), ' ms')} | {_pct_change(s.get('shader_lift_ms'), r.get('shader_lift_ms'))} |",
                f"| `spv_disk_hits` | {_fmt_num(s.get('spv_disk_hits'))} | {_fmt_num(r.get('spv_disk_hits'))} | — |",
                f"| `gpu_pt_maps` | {_fmt_num(s.get('gpu_pt_maps'))} | {_fmt_num(r.get('gpu_pt_maps'))} | — |",
                f"| `gpu_pt_unmap_waits` | {_fmt_num(s.get('gpu_pt_unmap_waits'))} | {_fmt_num(r.get('gpu_pt_unmap_waits'))} | — |",
                f"| `mmu_lpae_walks` | {_fmt_num(s.get('mmu_lpae_walks'))} | {_fmt_num(r.get('mmu_lpae_walks'))} | — |",
                f"| `mmu_tlb_misses` | {_fmt_num(s.get('mmu_tlb_misses'))} | {_fmt_num(r.get('mmu_tlb_misses'))} | {_pct_change(s.get('mmu_tlb_misses'), r.get('mmu_tlb_misses'))} |",
                f"| `relaxed_maps` / `flat_desc_hits` | {_fmt_num(s.get('relaxed_maps'))} / {_fmt_num(s.get('flat_desc_hits'))} | {_fmt_num(r.get('relaxed_maps'))} / {_fmt_num(r.get('flat_desc_hits'))} | — |",
                f"| `desc_parse_net` | {_fmt_num(s.get('desc_parse_net_ms'), ' ms')} | {_fmt_num(r.get('desc_parse_net_ms'), ' ms')} | {_pct_change(s.get('desc_parse_net_ms'), r.get('desc_parse_net_ms'))} |",
                f"| `cpu_hash_ms` | {_fmt_num(s.get('cpu_hash_ms'), ' ms')} | {_fmt_num(r.get('cpu_hash_ms'), ' ms')} | {_pct_change(s.get('cpu_hash_ms'), r.get('cpu_hash_ms'))} |",
                f"| `afbc_encode_impl` | {_fmt_num(s.get('afbc_encode_impl_pct'), '%')} | {_fmt_num(r.get('afbc_encode_impl_pct'), '%')} | {_pct_change(s.get('afbc_encode_impl_pct'), r.get('afbc_encode_impl_pct'))} |",
                "",
                f"- Sprint 2 core bypass (`gpu_pt_maps=0`, `gpu_pt_unmap_waits=0`, `mmu_lpae_walks=0`): **{'PASS' if s2_ok else 'FAIL'}**",
                "",
            ]

    if report.get("suite"):
        lines += [
            "## 3. Local Multi-Game Suite (`strict` vs `relaxed`, no screenshots)",
            "",
            "| Trace | `strict` (rc / s) | `relaxed` (rc / s) | `mmu_lpae_walks` | `gpu_pt_maps` | `gpu_pt_unmap_waits` | `flat_desc_hits` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for name, pair in report["suite"].items():
            s = pair.get("strict", {})
            r = pair.get("relaxed", {})
            lines.append(
                f"| `{name}` | `{s.get('rc')}` / {_fmt_num(s.get('elapsed_s'), ' s')} | "
                f"`{r.get('rc')}` / {_fmt_num(r.get('elapsed_s'), ' s')} | "
                f"{_fmt_num(s.get('mmu_lpae_walks'))} -> {_fmt_num(r.get('mmu_lpae_walks'))} | "
                f"{_fmt_num(s.get('gpu_pt_maps'))} -> {_fmt_num(r.get('gpu_pt_maps'))} | "
                f"{_fmt_num(r.get('gpu_pt_unmap_waits'))} | "
                f"{_fmt_num(r.get('flat_desc_hits'))} |"
            )
        lines.append("")

    s5 = report.get("sprint5", {})
    lines += [
        "## 4. Sprint 5 Repository Status",
        "",
        f"- `tools/diff_mmu_strict_vs_relaxed.py` exists: `{s5.get('diff_mmu_strict_vs_relaxed_py')}`",
        f"- `mali_kbase_ko/src` flat MMU / mode refs: `{s5.get('kbase_flat_mmu_refs')}`",
        f"- `.github/workflows` `PANTHOR_MMU_MODE` refs: `{s5.get('ci_relaxed_refs')}`",
        f"- Default MMU mode: `{s5.get('default_mmu_mode')}`",
        "",
    ]
    return "\n".join(lines)


def _create_tar_xz(src_dir: Path, archive_path: Path, include_perf_data: bool) -> int:
    def _filter(info: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
        name = Path(info.name).name
        if not include_perf_data and name == "perf.data":
            return None
        if name.endswith(".png") or name.endswith(".bmp"):
            return None
        return info

    with tarfile.open(archive_path, "w:xz") as tf:
        tf.add(src_dir, arcname=src_dir.name, filter=_filter)
    return archive_path.stat().st_size


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run local RADV strict vs relaxed FPS/MMU verification (no screenshots) and package to .tar.xz."
    )
    p.add_argument("--host", default="radv", help="Vulkan host ICD for fps.py/ctest (default: radv).")
    p.add_argument("--build-dir", default=str(REPO_ROOT / "build"), help="CMake build directory.")
    p.add_argument("--out-dir", default=None, help="Output bundle directory (default: build/gfxrecord_fps/verify_<short>_<ts>).")
    p.add_argument("--archive", default=None, help="Output .tar.xz path (default: <out-dir>.tar.xz).")
    p.add_argument("--traces", default="all", help="Primary profiled traces: 'all', 'none', or comma list (son,going_under).")
    p.add_argument("--suite-traces", default="all", help="Suite traces: 'all', 'none', or comma list.")
    p.add_argument("--modes", default="strict,relaxed", help="MMU modes to run (comma list, default: strict,relaxed).")
    p.add_argument("--warmup", action="store_true", help="Run an unmeasured warmup pass before each measured primary replay.")
    p.add_argument("--warmup-suite", action="store_true", help="Also run an unmeasured warmup pass before each suite replay.")
    p.add_argument("--spv-cache-dir", default=None, help="Enable VULKEND_SPV_DISK_CACHE=1 and set VULKEND_SPV_CACHE_DIR to this path.")
    p.add_argument("--timeout", type=int, default=180, help="Per-replay timeout in seconds (default: 180).")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 4, help="Parallel build jobs.")
    p.add_argument("--skip-build", action="store_true", help="Skip cmake --build step.")
    p.add_argument("--skip-tests", action="store_true", help="Skip targeted CTest suite.")
    p.add_argument("--skip-suite", action="store_true", help="Skip multi-game local suite.")
    p.add_argument("--profile-suite", action="store_true", help="Also run --profile on suite traces (slower).")
    p.add_argument("--include-perf-data", action="store_true", help="Include raw perf.data files in the .tar.xz archive.")
    p.add_argument("--dry-run", action="store_true", help="Print planned actions without executing replays/builds.")
    p.add_argument("--compare", default=None, help="Path to a baseline summary.json to append a Markdown A/B comparison table.")
    p.add_argument("--compare-only", default=None, help="Compare --compare <baseline_summary.json> against this summary.json and exit.")
    return p.parse_args()


def _select_traces(spec: str, catalog: List[Tuple[str, str, str]]) -> List[Tuple[str, str, str]]:
    val = spec.strip().lower()
    if val in ("none", "off", "0", ""):
        return []
    if val == "all":
        return list(catalog)
    wanted = {x.strip() for x in val.split(",") if x.strip()}
    return [item for item in catalog if item[0] in wanted]



def _build_compare_md(base_report: Dict[str, Any], cur_report: Dict[str, Any]) -> str:
    lines: List[str] = []
    b_sha = base_report.get("git_short", "base")
    c_sha = cur_report.get("git_short", "current")
    lines.append(f"## Baseline Comparison (`{b_sha}` -> `{c_sha}`, `relaxed`)")
    lines.append("")
    lines.append("| Trace | Metric | Baseline | Current | Delta |")
    lines.append("| :--- | :--- | ---: | ---: | ---: |")
    b_prim = base_report.get("primary", {})
    c_prim = cur_report.get("primary", {})
    for trace in sorted(set(b_prim.keys()) | set(c_prim.keys())):
        bm = (b_prim.get(trace) or {}).get("relaxed") or {}
        cm = (c_prim.get(trace) or {}).get("relaxed") or {}
        if not bm and not cm:
            continue
        for label, key, unit in [
            ("Total time", "total_s", " s"),
            ("Avg FPS (no F1)", "avg_fps_no_f1", " fps"),
            ("Active FPS (>=1ms)", "active_fps_no_f1", " fps"),
            ("TTFF", "ttff_ms", " ms"),
            ("`d2h_readback`", "d2h_readback_ms", " ms"),
            ("`afbc_encode_impl`", "afbc_encode_impl_pct", "%"),
            ("`pre_tex_flushes`", "pre_tex_flushes", ""),
            ("`afbc_gpu_dec_hits`", "afbc_gpu_dec_hits", ""),
            ("`afbc_gpu_enc_hits`", "afbc_gpu_enc_hits", ""),
        ]:
            bv, cv = bm.get(key), cm.get(key)
            if bv is None and cv is None:
                continue
            lines.append(f"| `{trace}` | {label} | {_fmt_num(bv, unit)} | {_fmt_num(cv, unit)} | {_pct_change(bv, cv)} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = _parse_args()
    if args.compare_only:
        if not args.compare:
            print("ERROR: --compare-only requires --compare <baseline_summary.json>", file=sys.stderr)
            return 2
        base_rep = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        cur_rep = json.loads(Path(args.compare_only).read_text(encoding="utf-8"))
        print(_build_compare_md(base_rep, cur_rep))
        return 0
    git = _git_info()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    build_dir = Path(args.build_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (
        build_dir / "gfxrecord_fps" / f"verify_{git['short']}_{ts}"
    )
    archive_path = Path(args.archive).resolve() if args.archive else out_dir.with_suffix(".tar.xz")

    primary = _select_traces(args.traces, PRIMARY_TRACES)
    suite = [] if args.skip_suite else _select_traces(args.suite_traces, SUITE_TRACES)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ("strict", "relaxed"):
            print(f"[local-verify] ERROR: invalid mode '{m}' (expected strict or relaxed)", file=sys.stderr)
            return 2

    spv_cache_dir: Optional[Path] = None
    spv_flags: List[str] = []
    if args.spv_cache_dir:
        spv_cache_dir = Path(args.spv_cache_dir).resolve()
        spv_flags = [
            "--spv-disk-cache",
            "--env", f"VULKEND_SPV_CACHE_DIR={spv_cache_dir}",
        ]

    print(f"[local-verify] commit={git['short']} dirty={git['dirty']} host={args.host}")
    print(f"[local-verify] out_dir={out_dir}")
    print(f"[local-verify] archive={archive_path} (screenshots=OFF, include_perf_data={args.include_perf_data})")
    print(f"[local-verify] modes={modes} warmup={args.warmup} spv_cache_dir={spv_cache_dir or 'disabled'}")
    print(f"[local-verify] primary={[t[0] for t in primary]} suite={[t[0] for t in suite]}")

    if args.dry_run:
        print("[local-verify] DRY RUN: exiting without executing.")
        return 0

    if spv_cache_dir is not None:
        spv_cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "timestamp": ts,
        "git": git,
        "host": args.host,
        "build_dir": str(build_dir),
        "screenshots": False,
        "warmup": args.warmup,
        "spv_cache_dir": str(spv_cache_dir) if spv_cache_dir else None,
        "modes": modes,
        "primary": {},
        "suite": {},
        "sprint5": {},
    }

    # 1. Build
    if not args.skip_build:
        print(f"[local-verify] Building {build_dir} (-j{args.jobs})...", flush=True)
        rc, dt, _ = _run_cmd(
            ["cmake", "--build", str(build_dir), f"-j{args.jobs}"],
            log_path=out_dir / "build.log",
        )
        report["build"] = {"rc": rc, "elapsed_s": dt}
        print(f"[local-verify] Build finished: rc={rc} ({dt:.2f}s)", flush=True)
        if rc != 0:
            print("[local-verify] Build failed; see build.log", file=sys.stderr)
            return rc

    # 2. Targeted CTest
    if not args.skip_tests:
        print(f"[local-verify] Running targeted CTest suite on host={args.host}...", flush=True)
        ctest_env = os.environ.copy()
        icd_json = HOST_ICD_JSON_MAP.get(args.host, args.host if args.host.endswith(".json") else "")
        if icd_json:
            ctest_env["VK_ICD_FILENAMES"] = icd_json
        rc, dt, out = _run_cmd(
            ["ctest", "--output-on-failure", "-R", CTEST_REGEX],
            cwd=build_dir,
            env=ctest_env,
            log_path=out_dir / "ctest.log",
        )
        summary_line = ""
        for ln in reversed(out.splitlines()):
            if "tests passed" in ln or "tests failed" in ln:
                summary_line = ln.strip()
                break
        report["ctest"] = {"rc": rc, "elapsed_s": dt, "summary_line": summary_line}
        print(f"[local-verify] CTest finished: rc={rc} ({dt:.2f}s) {summary_line}", flush=True)

    # 3. Primary profiled A/B (NO screenshots)
    for name, rel_trace, frames in primary:
        trace_path = REPO_ROOT / rel_trace
        if not trace_path.is_file():
            print(f"[local-verify] [SKIP] primary {name}: missing {trace_path}", flush=True)
            continue
        pair: Dict[str, Any] = {}
        for mode in modes:
            warmup_info: Optional[Dict[str, Any]] = None
            if args.warmup:
                warm_dir = out_dir / "warmup" / f"{name}_{mode}"
                warm_cmd = [
                    sys.executable, str(FPS_PY), str(trace_path),
                    "--driver", "panvk",
                    "--host", args.host,
                    "--frames", frames,
                    "--out-dir", str(warm_dir),
                    "--env", "VULKEND_PERSISTENT_GPU_PT=1",
                    "--env", f"PANTHOR_MMU_MODE={mode}",
                    "--env", "PAN_MESA_DEBUG=nocrc",
                    *spv_flags,
                    "--timeout", str(args.timeout),
                ]
                print(f"[local-verify] Warmup primary {name} ({mode}, unmeasured, screenshots=OFF)...", flush=True)
                wrc, wdt, _ = _run_cmd(warm_cmd, log_path=out_dir / "warmup" / f"{name}_{mode}_stdout.log")
                warmup_info = {"rc": wrc, "elapsed_s": wdt}
                print(f"[local-verify]   warmup {name} ({mode}): rc={wrc} {wdt:.2f}s", flush=True)

            run_dir = out_dir / "primary" / f"{name}_{mode}"
            cmd = [
                sys.executable, str(FPS_PY), str(trace_path),
                "--driver", "panvk",
                "--host", args.host,
                "--frames", frames,
                "--profile",
                "--out-dir", str(run_dir),
                "--env", "VULKEND_PERSISTENT_GPU_PT=1",
                "--env", "VULKEND_PROFILE=1",
                "--env", "VULKEND_PROFILE_FINE=1",
                "--env", f"PANTHOR_MMU_MODE={mode}",
                "--env", "PAN_MESA_DEBUG=nocrc",
                *spv_flags,
                "--timeout", str(args.timeout),
            ]
            print(f"[local-verify] Running primary {name} ({mode}, profile=True, screenshots=OFF)...", flush=True)
            rc, dt, _ = _run_cmd(cmd, log_path=out_dir / "primary" / f"{name}_{mode}_stdout.log")
            metrics = _collect_run_metrics(run_dir, rc, dt)
            if warmup_info is not None:
                metrics["warmup"] = warmup_info
            pair[mode] = metrics
            print(
                f"[local-verify]   {name} ({mode}): rc={rc} {dt:.2f}s "
                f"total={_fmt_num(metrics['total_s'], 's')} "
                f"kallsyms={_fmt_num(metrics['kernel_kallsyms_pct'], '%')} "
                f"shader_lift={_fmt_num(metrics['shader_lift_ms'], 'ms')} "
                f"spv_hits={metrics['spv_disk_hits']} "
                f"walks={metrics['mmu_lpae_walks']} gpt_maps={metrics['gpu_pt_maps']} "
                f"waits={metrics['gpu_pt_unmap_waits']}",
                flush=True,
            )
        report["primary"][name] = pair

    # 4. Multi-game local suite (NO screenshots)
    for name, rel_trace, frames in suite:
        trace_path = REPO_ROOT / rel_trace
        if not trace_path.is_file():
            print(f"[local-verify] [SKIP] suite {name}: missing {trace_path}", flush=True)
            continue
        pair = {}
        for mode in modes:
            if args.warmup_suite:
                warm_dir = out_dir / "warmup_suite" / f"{name}_{mode}"
                warm_cmd = [
                    sys.executable, str(FPS_PY), str(trace_path),
                    "--driver", "panvk",
                    "--host", args.host,
                    "--frames", frames,
                    "--out-dir", str(warm_dir),
                    "--env", "VULKEND_PERSISTENT_GPU_PT=1",
                    "--env", f"PANTHOR_MMU_MODE={mode}",
                    "--env", "PAN_MESA_DEBUG=nocrc",
                    *spv_flags,
                    "--timeout", str(args.timeout),
                ]
                _run_cmd(warm_cmd, log_path=out_dir / "warmup_suite" / f"{name}_{mode}_stdout.log")

            run_dir = out_dir / "suite" / f"{name}_{mode}"
            cmd = [
                sys.executable, str(FPS_PY), str(trace_path),
                "--driver", "panvk",
                "--host", args.host,
                "--frames", frames,
                "--out-dir", str(run_dir),
                "--env", "VULKEND_PERSISTENT_GPU_PT=1",
                "--env", "VULKEND_PROFILE=1",
                "--env", "VULKEND_PROFILE_FINE=1",
                "--env", f"PANTHOR_MMU_MODE={mode}",
                "--env", "PAN_MESA_DEBUG=nocrc",
                *spv_flags,
                "--timeout", str(args.timeout),
            ]
            if args.profile_suite:
                cmd.append("--profile")
            rc, dt, _ = _run_cmd(cmd, log_path=out_dir / "suite" / f"{name}_{mode}_stdout.log")
            metrics = _collect_run_metrics(run_dir, rc, dt)
            pair[mode] = metrics
            print(
                f"[local-verify] suite {name:16s} ({mode:7s}): rc={rc} {dt:.2f}s "
                f"walks={metrics['mmu_lpae_walks']} gpt_maps={metrics['gpu_pt_maps']} "
                f"waits={metrics['gpu_pt_unmap_waits']} flat_hits={metrics['flat_desc_hits']}",
                flush=True,
            )
        report["suite"][name] = pair

    # 5. Sprint 5 status check
    report["sprint5"] = _check_sprint5_status()

    # 6. Write summary files and package .tar.xz
    summary_json_path = out_dir / "summary.json"
    summary_md_path = out_dir / "summary.md"
    summary_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_md = _build_summary_md(report)
    if args.compare and Path(args.compare).is_file():
        base_rep = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        summary_md += "\n" + _build_compare_md(base_rep, report)
    summary_md_path.write_text(summary_md, encoding="utf-8")

    print(f"[local-verify] Packaging {archive_path}...", flush=True)
    size_bytes = _create_tar_xz(out_dir, archive_path, include_perf_data=args.include_perf_data)
    print(f"[local-verify] Wrote {archive_path} ({size_bytes / (1024 * 1024):.2f} MiB)", flush=True)
    print(f"[local-verify] Summary: {summary_md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

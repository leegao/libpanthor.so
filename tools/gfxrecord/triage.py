#!/usr/bin/env python3
"""Automatic mismatch collation and initial triage for GFXReconstruct replays.

Collects frame diffs (including R/B swap and black/magenta checks), replay log
diagnostics (lockstep diffs, BDA faults, compute/gfx rejects, fail-loud errors,
SPIR-V/BCn/DDK crash signatures), and pointers to extra debug bundles
(`lockstep_repro/`, `flight_recorder_*.jsonl`, `dump_passes/`, `emu_dump/`,
`spv_dump/`, `vulkend_trace.json`).

Can be invoked standalone on an existing replay directory or called directly by
`tools/gfxrecord/replay.py`.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEBUGGING_DIR = REPO_ROOT / "tools" / "debugging"
if str(DEBUGGING_DIR) not in sys.path:
    sys.path.insert(0, str(DEBUGGING_DIR))

from gfxrecon_diff import (  # noqa: E402
    CTX_RE,
    LOCKSTEP_DIFF_RE,
    MAX_DELTA_RE,
    collect_frames,
    summarize_replay_log,
)

FAIL_LOUD_RE = re.compile(r"\[EMU_FAIL_LOUD\].*")
REJECT_RE = re.compile(
    r"(VULKEND_GFX_FAIL_EARLY|VULKEND_COMPUTE_FAIL_EARLY|PREPARE_REJECT|COMPUTE_REJECT).*"
)
DEVICE_LOST_RE = re.compile(r"(VK_ERROR_DEVICE_LOST|DEVICE_LOST|CSF fault|page fault)", re.IGNORECASE)
CRASH_RE = re.compile(
    r"(SIGSEGV|SIGABRT|Segmentation fault|malloc\(\): unaligned tcache chunk|Aborted \(core dumped\)|Assertion .* failed)"
)
CAPTURE_CORRUPT_RE = re.compile(
    r"(File did not contain any frames|Skipping unrecognized file block)"
)
MISSING_REBIND_RE = re.compile(
    r"(Skipping memory fill .* not mapped|specified memory type index .* exceeds)"
)
SPV_LEGALIZE_RE = re.compile(
    r"(OpConstantComposite|VK_LAYER_PANTHOR_spv_legalize|spirv-val|SPIR-V validation failed)"
)
BCN_RE = re.compile(
    r"(textureCompressionBC|VK_LAYER_BCN_BCnLayer|BCn|vkGetImageMemoryRequirements.*size=0|size=0)"
)
SHADER_DUMP_RE = re.compile(r"(vh_s\w+_[0-9a-f]{8}\.spv|valhall2spirv.*fail)", re.IGNORECASE)


@dataclass
class TriageFinding:
    code: str
    severity: str  # high | medium | info
    title: str
    evidence: str
    next_step: str


@dataclass
class FrameComparison:
    frame: int
    status: str  # MATCH | DIFF | MISSING_CTRL | MISSING_TEST | SHAPE_MISMATCH
    mae: Optional[float] = None
    rb_swap_mae: Optional[float] = None
    max_err: Optional[float] = None
    pct_gt_threshold: Optional[float] = None
    test_mean_rgb: Optional[Tuple[float, float, float]] = None
    ctrl_mean_rgb: Optional[Tuple[float, float, float]] = None
    test_black: bool = False
    ctrl_black: bool = False
    magenta_pct: float = 0.0
    note: str = ""
    diff_array: Any = field(default=None, repr=False)


def _extract_first_lockstep(lines: List[str]) -> Optional[Dict[str, Any]]:
    recent_ctx: List[str] = []
    first_idx: Optional[int] = None
    diff_lines: List[str] = []
    max_delta = 0

    for idx, raw in enumerate(lines):
        if LOCKSTEP_DIFF_RE.search(raw):
            diff_lines.append(raw.strip())
            dm = MAX_DELTA_RE.search(raw)
            if dm:
                max_delta = max(max_delta, int(dm.group(1)))
            if first_idx is None:
                first_idx = idx
                start = max(0, idx - 12)
                for ctx_raw in lines[start:idx]:
                    s = ctx_raw.strip()
                    if s and (CTX_RE.search(s) or s.startswith("p0:")):
                        recent_ctx.append(s)

    if first_idx is None:
        return None
    return {
        "line_number": first_idx + 1,
        "total_diff_lines": len(diff_lines),
        "max_byte_delta": max_delta,
        "context": recent_ctx[-10:],
        "first_diff_line": diff_lines[0],
        "extra_diff_lines": diff_lines[1:21],
    }


def analyze_log(log_path: Optional[Path]) -> Dict[str, Any]:
    if not log_path or not log_path.is_file():
        return {
            "present": False,
            "line_count": 0,
            "summary": {},
            "first_lockstep": None,
            "fail_loud": [],
            "rejects": [],
            "device_lost": [],
            "crashes": [],
            "capture_corrupt": [],
            "missing_rebind": [],
            "spv_issues": [],
            "bcn_issues": [],
            "shader_issues": [],
            "tail": [],
        }

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    summary = summarize_replay_log(lines)
    first_lockstep = _extract_first_lockstep(lines)

    def collect(pattern: re.Pattern[str], limit: int = 12) -> List[str]:
        out: List[str] = []
        seen = set()
        for raw in lines:
            s = raw.strip()
            if s and pattern.search(s) and s not in seen:
                seen.add(s)
                out.append(s)
                if len(out) >= limit:
                    break
        return out

    return {
        "present": True,
        "line_count": len(lines),
        "summary": summary,
        "first_lockstep": first_lockstep,
        "fail_loud": collect(FAIL_LOUD_RE),
        "rejects": collect(REJECT_RE),
        "device_lost": collect(DEVICE_LOST_RE),
        "crashes": collect(CRASH_RE),
        "capture_corrupt": collect(CAPTURE_CORRUPT_RE),
        "missing_rebind": collect(MISSING_REBIND_RE),
        "spv_issues": collect(SPV_LEGALIZE_RE),
        "bcn_issues": collect(BCN_RE),
        "shader_issues": collect(SHADER_DUMP_RE),
        "tail": [ln.rstrip() for ln in lines[-30:]],
    }


def compare_screenshot_dirs(
    control_dir: Optional[Path],
    test_dir: Path,
    *,
    threshold: float = 2.0,
    max_mae: float = 1.0,
    max_pct_diff: float = 1.0,
    diff_out: Optional[Path] = None,
) -> Tuple[List[FrameComparison], Optional[Dict[str, Any]]]:
    if not control_dir or not control_dir.is_dir():
        return [], None

    ctrl = collect_frames(control_dir)
    test = collect_frames(test_dir)
    if not ctrl and not test:
        return [], None

    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return [], {
            "error": "numpy/Pillow not installed; skipped pixel comparison.",
            "control_count": len(ctrl),
            "test_count": len(test),
        }

    all_nums = sorted(set(ctrl.keys()) | set(test.keys()))
    results: List[FrameComparison] = []
    first_div: Optional[Dict[str, Any]] = None

    for n in all_nums:
        if n not in ctrl:
            results.append(FrameComparison(frame=n, status="MISSING_CTRL", note="missing in control"))
            if first_div is None:
                first_div = {"frame": n, "reason": "missing in control"}
            continue
        if n not in test:
            results.append(FrameComparison(frame=n, status="MISSING_TEST", note="missing in test"))
            if first_div is None:
                first_div = {"frame": n, "reason": "missing in test"}
            continue

        im_c = np.asarray(Image.open(ctrl[n]).convert("RGB"), dtype=np.float32)
        im_t = np.asarray(Image.open(test[n]).convert("RGB"), dtype=np.float32)
        if im_c.shape != im_t.shape:
            results.append(
                FrameComparison(
                    frame=n,
                    status="SHAPE_MISMATCH",
                    note=f"{im_t.shape} vs {im_c.shape}",
                )
            )
            if first_div is None:
                first_div = {"frame": n, "reason": f"shape mismatch {im_t.shape} vs {im_c.shape}"}
            continue

        diff = np.abs(im_t - im_c)
        diff_rb = np.abs(im_t[:, :, ::-1] - im_c)
        mae = float(diff.mean())
        rb_mae = float(diff_rb.mean())
        max_err = float(diff.max())
        pct_gt = float((diff.max(axis=2) > threshold).mean() * 100.0)
        c_mean = tuple(float(x) for x in im_c.mean(axis=(0, 1)))
        t_mean = tuple(float(x) for x in im_t.mean(axis=(0, 1)))
        c_black = max(c_mean) < 1.0 and float(im_c.max()) < 2.0
        t_black = max(t_mean) < 1.0 and float(im_t.max()) < 2.0
        magenta_mask = (im_t[:, :, 0] > 200) & (im_t[:, :, 1] < 40) & (im_t[:, :, 2] > 200)
        magenta_pct = float(magenta_mask.mean() * 100.0)

        diverged = (mae > max_mae) or (pct_gt > max_pct_diff)
        note_parts: List[str] = []
        if t_black and not c_black:
            note_parts.append("test frame is solid black")
        if magenta_pct > 1.0:
            note_parts.append(f"magenta={magenta_pct:.1f}%")
        if diverged and rb_mae + 1.0 < mae * 0.5:
            note_parts.append(f"R/B swap suspected (rb_mae={rb_mae:.2f})")

        fc = FrameComparison(
            frame=n,
            status="DIFF" if diverged else "MATCH",
            mae=mae,
            rb_swap_mae=rb_mae,
            max_err=max_err,
            pct_gt_threshold=pct_gt,
            test_mean_rgb=t_mean,
            ctrl_mean_rgb=c_mean,
            test_black=t_black,
            ctrl_black=c_black,
            magenta_pct=magenta_pct,
            note="; ".join(note_parts),
            diff_array=diff if diverged else None,
        )
        results.append(fc)

        if diverged and first_div is None:
            first_div = {
                "frame": n,
                "reason": (
                    f"MAE={mae:.4f}, max={max_err:.1f}, pct_gt_{threshold:g}={pct_gt:.3f}%"
                    + (f" ({fc.note})" if fc.note else "")
                ),
            }
            if diff_out is not None:
                diff_out.parent.mkdir(parents=True, exist_ok=True)
                vis = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
                Image.fromarray(vis).save(diff_out)
                first_div["diff_png"] = str(diff_out)

    return results, first_div


def _discover_debug_artifacts(out_dir: Path) -> Dict[str, List[str]]:
    found: Dict[str, List[str]] = {}
    for label, pattern in (
        ("lockstep_repro", "lockstep_repro/**/*"),
        ("dump_passes", "dump_passes/**/*"),
        ("emu_dump", "emu_dump/**/*"),
        ("spv_dump", "spv_dump/**/*"),
        ("flight_recorder", "flight_recorder*"),
        ("vulkend_trace", "vulkend_trace*.json"),
    ):
        matches = sorted(str(p.relative_to(out_dir)) for p in out_dir.glob(pattern) if p.is_file())
        if matches:
            found[label] = matches[:25]
    return found


def classify_findings(
    *,
    returncode: int,
    timed_out: bool,
    driver: str,
    backend: str,
    trace_path: Optional[Path],
    log_info: Dict[str, Any],
    frames: List[FrameComparison],
    first_div: Optional[Dict[str, Any]],
) -> Tuple[str, List[TriageFinding]]:
    findings: List[TriageFinding] = []
    trace_arg = shlex.quote(str(trace_path)) if trace_path else "<trace.gfxr>"

    if log_info.get("capture_corrupt"):
        findings.append(
            TriageFinding(
                code="CAPTURE_CORRUPT",
                severity="high",
                title="Corrupt or empty .gfxr capture file",
                evidence=log_info["capture_corrupt"][0],
                next_step=(
                    "Re-capture with tools/gfxrecord/record.py (sets GFXRECON_CAPTURE_FILE_TIMESTAMP=true "
                    "for Wine/DXVK so explorer.exe does not overwrite the game trace)."
                ),
            )
        )

    if log_info.get("missing_rebind"):
        findings.append(
            TriageFinding(
                code="MISSING_REBIND",
                severity="high",
                title="Replay memory mapping / memory type mismatch",
                evidence=log_info["missing_rebind"][0],
                next_step="Ensure gfxrecon-replay is invoked with `-m rebind --remove-unsupported`.",
            )
        )

    if timed_out:
        findings.append(
            TriageFinding(
                code="TIMEOUT",
                severity="high",
                title="Replay timed out",
                evidence=f"Process exceeded timeout (rc={returncode}).",
                next_step=(
                    f"Re-run with `--timeout 240 --log-level debug --exec-debug 2 --flight-recorder 4096 "
                    f"--trace-json` on {trace_arg} to pinpoint where execution stalled."
                ),
            )
        )

    if log_info.get("crashes") or returncode < 0 or (returncode >= 128 and not timed_out):
        ev = log_info["crashes"][0] if log_info.get("crashes") else f"exit code {returncode}"
        next_step = (
            f"Re-run with `--log-level trace --backtrace all --unwind-on-error --flight-recorder 8192` "
            f"on {trace_arg}."
        )
        if "unaligned tcache" in ev and "ddk" in driver:
            next_step = (
                "Known upstream lifted DDK r54p3 allocator flake (`malloc(): unaligned tcache chunk`). "
                "Re-run to confirm non-determinism or compare with `--driver panvk-libpanthor`."
            )
        findings.append(
            TriageFinding(
                code="CRASH",
                severity="high",
                title="Replay crashed",
                evidence=ev,
                next_step=next_step,
            )
        )

    if log_info.get("device_lost"):
        findings.append(
            TriageFinding(
                code="DEVICE_LOST",
                severity="high",
                title="GPU device lost / CSF fault",
                evidence=log_info["device_lost"][0],
                next_step="Inspect `log_info.tail` and re-run with `--log-level trace --unwind-on-error --exec-debug 2`.",
            )
        )

    if log_info.get("fail_loud"):
        findings.append(
            TriageFinding(
                code="EMU_FAIL_LOUD",
                severity="high",
                title="Strict emulator fail-loud triggered",
                evidence=log_info["fail_loud"][0],
                next_step=f"Re-run with `--backend lockstep --exec-debug 2` on {trace_arg} to compare vs nterp.",
            )
        )

    ls = log_info.get("first_lockstep")
    if ls:
        findings.append(
            TriageFinding(
                code="LOCKSTEP_DIFF",
                severity="high",
                title="valhall2spirv vs nterp lockstep divergence",
                evidence=(
                    f"line {ls['line_number']}: {ls['first_diff_line']} "
                    f"(total={ls['total_diff_lines']}, max_byte_delta={ls['max_byte_delta']})"
                ),
                next_step=(
                    "Inspect the preceding PREPARE_VULKEND / tex_stage context lines in triage_report.md "
                    "and any generated lockstep_repro/ artifacts."
                ),
            )
        )

    summary = log_info.get("summary") or {}
    if summary.get("bda_fault_count", 0) > 0:
        distinct = summary.get("distinct_bda_faults") or []
        findings.append(
            TriageFinding(
                code="BDA_FAULT",
                severity="high",
                title=f"BDA faults detected ({summary['bda_fault_count']} total)",
                evidence=distinct[0] if distinct else f"{summary['bda_fault_count']} [BDA_FAULT] lines",
                next_step="Check descriptor/page-table setup; re-run with `--exec-debug 2 --no-demand-d2h` or `--env VULKEND_FAST_UMA_DESC=0`.",
            )
        )

    if log_info.get("rejects"):
        findings.append(
            TriageFinding(
                code="JOB_REJECT",
                severity="medium",
                title=f"vulkend/bridge rejected job ({len(log_info['rejects'])} unique line(s))",
                evidence=log_info["rejects"][0],
                next_step=f"Re-run with `--backend lockstep --exec-debug 2` or `--backend nterp` on {trace_arg}.",
            )
        )

    if log_info.get("spv_issues"):
        findings.append(
            TriageFinding(
                code="SPIRV_ISSUE",
                severity="medium",
                title="SPIR-V legalization or validation message",
                evidence=log_info["spv_issues"][0],
                next_step="Re-run with `--spv-legalize-log --dump-spv --validate-spirv` (DDK r54p3 requires VK_LAYER_PANTHOR_spv_legalize).",
            )
        )

    if any("size=0" in s or "textureCompressionBC" in s for s in log_info.get("bcn_issues", [])):
        findings.append(
            TriageFinding(
                code="BCN_LAYER",
                severity="medium",
                title="BCn texture compression / layer diagnostic",
                evidence=log_info["bcn_issues"][0],
                next_step="Verify VK_LAYER_BCN_BCnLayer is installed and enabled (`--bcn-layer`).",
            )
        )

    diff_frames = [f for f in frames if f.status != "MATCH"]
    if diff_frames:
        first_f = diff_frames[0]
        if first_f.test_black and not first_f.ctrl_black:
            findings.append(
                TriageFinding(
                    code="BLACK_FRAME",
                    severity="high",
                    title=f"Frame {first_f.frame} is solid black while control is non-black",
                    evidence=f"test_mean_rgb={first_f.test_mean_rgb}, ctrl_mean_rgb={first_f.ctrl_mean_rgb}",
                    next_step=(
                        "Check for ZS_EMIT-only fragment shaders clobbering color outputs in valhall2spirv, "
                        f"or re-run with `--backend nterp` and `--dump-passes` on {trace_arg}."
                    ),
                )
            )
        if first_f.rb_swap_mae is not None and first_f.mae is not None and first_f.rb_swap_mae + 1.0 < first_f.mae * 0.5:
            findings.append(
                TriageFinding(
                    code="RB_SWAP",
                    severity="high",
                    title=f"R/B channel swap suspected on frame {first_f.frame}",
                    evidence=f"direct MAE={first_f.mae:.3f}, R/B-swapped MAE={first_f.rb_swap_mae:.3f}",
                    next_step="Inspect `fmt22 & 0xFF` RGB order swizzle handling in nterp_csf_gfx.cpp / vulkend_descriptors.cpp.",
                )
            )
        if first_f.magenta_pct > 1.0:
            findings.append(
                TriageFinding(
                    code="MAGENTA_TEXTURE",
                    severity="medium",
                    title=f"Possible missing/magenta texture on frame {first_f.frame}",
                    evidence=f"magenta pixels={first_f.magenta_pct:.2f}%",
                    next_step="Check descriptor bindings and BCn layer transcoding; re-run with `--exec-debug 3 --dump-passes`.",
                )
            )
        if backend != "lockstep":
            findings.append(
                TriageFinding(
                    code="PIXEL_MISMATCH",
                    severity="high",
                    title=f"Frame mismatch vs control ({len(diff_frames)}/{len(frames)} frames)",
                    evidence=first_div["reason"] if first_div else first_f.note,
                    next_step=(
                        f"Narrow root cause with: python3 tools/gfxrecord/replay.py --driver {driver} "
                        f"--backend lockstep --exec-debug 2 --dump-passes {trace_arg}"
                    ),
                )
            )
    elif returncode == 0 and not timed_out and not findings:
        verdict = "PASS"
        return verdict, findings

    if any(f.code == "CAPTURE_CORRUPT" for f in findings):
        verdict = "CAPTURE_CORRUPT"
    elif timed_out:
        verdict = "TIMEOUT"
    elif any(f.code == "CRASH" for f in findings):
        verdict = "CRASH"
    elif any(f.code == "DEVICE_LOST" for f in findings):
        verdict = "DEVICE_LOST"
    elif any(f.code == "LOCKSTEP_DIFF" for f in findings):
        verdict = "LOCKSTEP_DIVERGENCE"
    elif any(f.code == "BLACK_FRAME" for f in findings):
        verdict = "MISMATCH_BLACK_FRAME"
    elif any(f.code == "RB_SWAP" for f in findings):
        verdict = "MISMATCH_RB_SWAP"
    elif diff_frames:
        verdict = "FRAME_MISMATCH"
    elif returncode != 0:
        verdict = f"FAIL_RC_{returncode}"
    else:
        verdict = "PASS_WITH_WARNINGS"

    return verdict, findings


def run_triage(
    *,
    out_dir: Path,
    driver: str,
    host: str,
    backend: str,
    trace_path: Optional[Path],
    replay_log: Optional[Path],
    control_log: Optional[Path],
    control_dir: Optional[Path],
    test_dir: Path,
    returncode: int,
    timed_out: bool = False,
    elapsed_s: Optional[float] = None,
    repro_sh: Optional[Path] = None,
    threshold: float = 2.0,
    max_mae: float = 1.0,
    max_pct_diff: float = 1.0,
) -> Dict[str, Any]:
    triage_dir = out_dir / "triage"
    triage_dir.mkdir(parents=True, exist_ok=True)
    diff_png = triage_dir / "first_diff.png"

    frames, first_div = compare_screenshot_dirs(
        control_dir,
        test_dir,
        threshold=threshold,
        max_mae=max_mae,
        max_pct_diff=max_pct_diff,
        diff_out=diff_png,
    )
    if diff_png.is_file() and (not first_div or "diff_png" not in first_div):
        diff_png.unlink(missing_ok=True)

    log_info = analyze_log(replay_log)
    verdict, findings = classify_findings(
        returncode=returncode,
        timed_out=timed_out,
        driver=driver,
        backend=backend,
        trace_path=trace_path,
        log_info=log_info,
        frames=frames,
        first_div=first_div,
    )
    artifacts = _discover_debug_artifacts(out_dir)

    if replay_log and replay_log.is_file() and replay_log.parent != triage_dir:
        shutil.copy2(replay_log, triage_dir / "replay.log")
    if control_log and control_log.is_file() and control_log.parent != triage_dir:
        shutil.copy2(control_log, triage_dir / "control.log")
    if repro_sh and repro_sh.is_file() and repro_sh.parent != triage_dir:
        shutil.copy2(repro_sh, triage_dir / "repro.sh")

    summary_data: Dict[str, Any] = {
        "verdict": verdict,
        "driver": driver,
        "host": host,
        "backend": backend,
        "trace": str(trace_path) if trace_path else None,
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_s": round(elapsed_s, 3) if elapsed_s is not None else None,
        "first_divergence": first_div,
        "frames": [
            {
                "frame": f.frame,
                "status": f.status,
                "mae": round(f.mae, 4) if f.mae is not None else None,
                "rb_swap_mae": round(f.rb_swap_mae, 4) if f.rb_swap_mae is not None else None,
                "max_err": round(f.max_err, 2) if f.max_err is not None else None,
                "pct_gt_threshold": round(f.pct_gt_threshold, 3) if f.pct_gt_threshold is not None else None,
                "test_black": f.test_black,
                "ctrl_black": f.ctrl_black,
                "magenta_pct": round(f.magenta_pct, 3),
                "note": f.note,
            }
            for f in frames
        ],
        "log_summary": log_info.get("summary", {}),
        "first_lockstep": log_info.get("first_lockstep"),
        "findings": [
            {
                "code": f.code,
                "severity": f.severity,
                "title": f.title,
                "evidence": f.evidence,
                "next_step": f.next_step,
            }
            for f in findings
        ],
        "artifacts": artifacts,
    }

    json_path = triage_dir / "triage_summary.json"
    json_path.write_text(json.dumps(summary_data, indent=2) + "\n", encoding="utf-8")

    md_lines: List[str] = [
        f"# GFXReconstruct Replay Triage — `{verdict}`",
        "",
        f"- **Driver:** `{driver}`",
        f"- **Host ICD:** `{host}`",
        f"- **Backend:** `{backend}`",
        f"- **Trace:** `{trace_path or 'unknown'}`",
        f"- **Exit code:** `{returncode}`{' (TIMEOUT)' if timed_out else ''}",
    ]
    if elapsed_s is not None:
        md_lines.append(f"- **Elapsed:** `{elapsed_s:.2f}s`")
    if first_div and "diff_png" in first_div:
        md_lines.append(f"- **First diff PNG (4x):** `{first_div['diff_png']}`")
    md_lines.append("")

    if findings:
        md_lines.append("## Automated Findings & Next Steps")
        md_lines.append("")
        for i, f in enumerate(findings, 1):
            md_lines.append(f"### {i}. [{f.severity.upper()}] `{f.code}` — {f.title}")
            md_lines.append(f"- **Evidence:** `{f.evidence}`")
            md_lines.append(f"- **Next step:** {f.next_step}")
            md_lines.append("")
    else:
        md_lines.append("## Automated Findings")
        md_lines.append("")
        md_lines.append("No errors or divergences detected.")
        md_lines.append("")

    if frames:
        md_lines.append("## Frame Comparison vs Control")
        md_lines.append("")
        md_lines.append(f"| Frame | Status | MAE | R/B MAE | Max err | Pixels > {threshold:g} | Notes |")
        md_lines.append("| ---: | :---: | ---: | ---: | ---: | ---: | :--- |")
        for f in frames:
            mae_s = f"{f.mae:.4f}" if f.mae is not None else "-"
            rb_s = f"{f.rb_swap_mae:.4f}" if f.rb_swap_mae is not None else "-"
            max_s = f"{f.max_err:.1f}" if f.max_err is not None else "-"
            pct_s = f"{f.pct_gt_threshold:.3f}%" if f.pct_gt_threshold is not None else "-"
            md_lines.append(f"| {f.frame} | `{f.status}` | {mae_s} | {rb_s} | {max_s} | {pct_s} | {f.note} |")
        md_lines.append("")
    elif first_div and "error" in first_div:
        md_lines.append(f"> Note: {first_div['error']}")
        md_lines.append("")

    ls_summary = log_info.get("summary") or {}
    if ls_summary:
        md_lines.append("## Replay Log Counters")
        md_lines.append("")
        md_lines.append("| Metric | Count |")
        md_lines.append("| :--- | ---: |")
        for key in ("bda_fault_count", "compute_reject_count", "gfx_lockstep_diffs", "comp_lockstep_diffs"):
            md_lines.append(f"| `{key}` | `{ls_summary.get(key, 0)}` |")
        md_lines.append("")

    first_ls = log_info.get("first_lockstep")
    if first_ls:
        md_lines.append("## First Lockstep Divergence")
        md_lines.append("")
        md_lines.append("```log")
        for c in first_ls["context"]:
            md_lines.append(c)
        md_lines.append(first_ls["first_diff_line"])
        md_lines.append("```")
        md_lines.append("")

    if artifacts:
        md_lines.append("## Collected Debug Artifacts")
        md_lines.append("")
        for label, files in artifacts.items():
            md_lines.append(f"- **`{label}`** ({len(files)} file(s) listed): `{', '.join(files[:5])}`")
        md_lines.append("")

    if log_info.get("present") and verdict != "PASS" and log_info.get("tail"):
        md_lines.append("## Replay Log Tail (last 30 lines)")
        md_lines.append("")
        md_lines.append("```log")
        md_lines.extend(log_info["tail"])
        md_lines.append("```")
        md_lines.append("")

    md_path = triage_dir / "triage_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    summary_data["report_md"] = str(md_path)
    summary_data["summary_json"] = str(json_path)
    summary_data["triage_dir"] = str(triage_dir)
    return summary_data


def print_triage_console(summary: Dict[str, Any]) -> None:
    print(f"\n[gfxrecord:triage] Verdict: {summary['verdict']}", file=sys.stderr)
    findings = summary.get("findings") or []
    if findings:
        for f in findings[:6]:
            print(
                f"  - [{f['severity'].upper()}] {f['code']}: {f['title']} | {f['evidence']}",
                file=sys.stderr,
            )
            print(f"    -> {f['next_step']}", file=sys.stderr)
    if summary.get("first_divergence"):
        print(f"  - First diff: {summary['first_divergence'].get('reason', '')}", file=sys.stderr)
        if summary["first_divergence"].get("diff_png"):
            print(f"  - Diff PNG:   {summary['first_divergence']['diff_png']}", file=sys.stderr)
    print(f"  - Report:     {summary['report_md']}", file=sys.stderr)
    print(f"  - JSON:       {summary['summary_json']}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run automatic triage on an existing GFXReconstruct replay directory.")
    p.add_argument("--out-dir", required=True, help="Replay output directory (triage written under <out-dir>/triage).")
    p.add_argument("--driver", default="panvk-libpanthor")
    p.add_argument("--host", default="lvp")
    p.add_argument("--backend", default="valhall2spirv")
    p.add_argument("--trace", default=None)
    p.add_argument("--replay-log", required=True)
    p.add_argument("--control-log", default=None)
    p.add_argument("--control-dir", default=None)
    p.add_argument("--test-dir", required=True)
    p.add_argument("--returncode", type=int, default=0)
    p.add_argument("--timed-out", action="store_true")
    p.add_argument("--threshold", type=float, default=2.0)
    p.add_argument("--max-mae", type=float, default=1.0)
    p.add_argument("--max-pct-diff", type=float, default=1.0)
    return p


def main() -> int:
    args = build_parser().parse_args()
    summary = run_triage(
        out_dir=Path(args.out_dir).resolve(),
        driver=args.driver,
        host=args.host,
        backend=args.backend,
        trace_path=Path(args.trace).resolve() if args.trace else None,
        replay_log=Path(args.replay_log).resolve() if args.replay_log else None,
        control_log=Path(args.control_log).resolve() if args.control_log else None,
        control_dir=Path(args.control_dir).resolve() if args.control_dir else None,
        test_dir=Path(args.test_dir).resolve(),
        returncode=args.returncode,
        timed_out=args.timed_out,
        threshold=args.threshold,
        max_mae=args.max_mae,
        max_pct_diff=args.max_pct_diff,
    )
    print_triage_console(summary)
    return 0 if summary["verdict"] in ("PASS", "PASS_WITH_WARNINGS") else 1


if __name__ == "__main__":
    raise SystemExit(main())

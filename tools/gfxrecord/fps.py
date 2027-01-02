#!/usr/bin/env python3
"""Replay a .gfxr trace and measure FPS + optional Perfetto/perf attribution.

Prints:
  1. Time to first frame (state load + frame 1)
  2. Average FPS (excluding first frame)
  3. p50 / p90 / p99 FPS (steady-state frames, excluding first frame)
  4. With --profile: captures VULKEND_TRACE_JSON Perfetto trace (tagged with
     phase/frame + injected Frames track), split standalone traces
     (perfetto_trace_load.json, perfetto_trace_first_frame.json,
     perfetto_trace_steady_state.json), Linux perf record + reports (with
     sudo fallback and periodic RSS/CPU + gdb backtrace fallback when perf is
     unavailable), /usr/bin/time -v, timestamped log + gap/shader stats,
     optional shader dumping (--dump-shaders) and screenshots (--screenshots),
     and a first-frame vs steady-state per-frame attribution breakdown.

Supports emulated drivers (`panvk`, `ddk_r54p3`) and baremetal ICD (`baremetal`).
"""

from __future__ import annotations

import argparse
import bisect
import glob
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    DEFAULT_BUILD_DIR,
    DEFAULT_PREBUILTS_DIR,
    REPO_ROOT,
    find_gfxrecon_lib_dir,
    find_gfxrecon_prefix,
    find_gfxrecon_tool,
    format_shell_command,
    normalize_driver,
    prepend_env_path,
    probe_trace_frame_count,
    resolve_icd_manifest,
    resolve_vulkend_host_icd,
)
from replay import _build_replay_env  # noqa: E402

LOAD_TIME_RE = re.compile(r"Load time:\s*([0-9.]+)\s*seconds", re.IGNORECASE)
TOTAL_TIME_RE = re.compile(r"Total time:\s*([0-9.]+)\s*seconds", re.IGNORECASE)
MEASURED_FPS_RE = re.compile(r"Measured FPS:\s*([0-9.]+)\s*fps", re.IGNORECASE)

BAREMETAL_ALIASES = {"baremetal", "native", "none", "host", "icd", "direct"}

# Must match vulkend_runtime_internal.h trace track IDs.
TRACE_TID_CPU = 1
TRACE_TID_SYNC = 2
TRACE_TID_KERNEL = 3
TRACE_TID_GPU_SLOT_BASE = 10
TRACE_TID_COUNTERS = 30
TRACE_TID_FRAMES = 99

# Sub-spans emitted nested inside exec_graphics_pass.
GFX_SUBSPANS = {
    "tex_upload", "rt_preload", "cmd_record",
    "rt_setup", "srdt_decode", "pso_lookup", "shader_lift", "h2d_upload",
}
SUBMIT_SUBSPANS = {"batch_submit_cpu", "batch_wait_cpu"}

KEY_EVENT_SUBSTRINGS = (
    "Load time",
    "Total time",
    "Measured FPS",
    "draws=205",
    "PROFILE",
    "profile",
    "srt_dir",
    "WritePngImage",
    "WriteBmpImage",
)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo))


def _resolve_driver(spec: str) -> Tuple[str, str]:
    key = spec.strip().lower()
    if key in BAREMETAL_ALIASES:
        return "baremetal", "baremetal"
    norm = normalize_driver(spec)
    return norm, ("panvk" if norm == "panvk-libpanthor" else "ddk_r54p3")


def _parse_frame_range(spec: Optional[str], trace_count: Optional[int]) -> Tuple[int, int]:
    """Return (start_frame, end_frame_exclusive) for --measurement-frame-range."""
    if spec:
        s = spec.strip()
        if "-" in s:
            lo_s, hi_s = s.split("-", 1)
            lo = int(lo_s.strip())
            hi = int(hi_s.strip())
            if lo < 1 or hi < lo:
                raise ValueError(f"Invalid --frames range '{spec}'")
            return lo, hi + 1
        n = int(s)
        if n < 1:
            raise ValueError(f"Invalid --frames count '{spec}'")
        return 1, n + 1
    if trace_count and trace_count > 0:
        return 1, trace_count + 1
    return 1, 101


def _build_replay_args_proxy(args: argparse.Namespace) -> argparse.Namespace:
    """Populate fields expected by replay._build_replay_env."""
    proxy = argparse.Namespace(**vars(args))
    proxy.unwind_on_error = None
    proxy.backtrace = None
    proxy.flight_recorder = None
    proxy.emu_dump = False
    proxy.emu_dump_dir = None
    proxy.dump_passes = False
    proxy.dump_passes_dir = None
    proxy.trace_json = False  # Handled explicitly in fps.py so we control path.
    proxy.strict_fp = False
    proxy.dump_spv = False  # Handled explicitly via --dump-shaders -> <out_dir>/shaders.
    proxy.validate_spirv = False
    proxy.demand_d2h = None
    proxy.lockstep_max_draws = None
    proxy.lockstep_max_pixels = None
    proxy.spv_legalize_log = False
    proxy.sync_doorbell = False
    proxy.kern_log = False
    proxy.debug_fault = False
    proxy.mali_debug_flags = None
    if proxy.vulkend_profile is None:
        proxy.vulkend_profile = 1 if args.profile else None
    return proxy


def _probe_perf() -> str:
    """Return 'direct', 'sudo', or 'none'."""
    if not shutil.which("perf"):
        return "none"
    try:
        res = subprocess.run(
            ["perf", "record", "-F", "99", "-o", "/dev/null", "--", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        if res.returncode == 0:
            return "direct"
    except Exception:
        pass
    if shutil.which("sudo"):
        try:
            res = subprocess.run(
                ["sudo", "-n", "perf", "record", "-F", "99", "-o", "/dev/null", "--", "true"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            if res.returncode == 0:
                return "sudo"
        except Exception:
            pass
    return "none"


def _find_descendant_pid(root_pid: int, name: str = "gfxrecon-replay") -> Optional[int]:
    """Find PID matching `name` that is `root_pid` or a descendant of it."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-x", name], text=True, stderr=subprocess.DEVNULL, timeout=5
        )
        pids = [int(x) for x in out.split() if x.isdigit()]
        return pids[-1] if pids else None
    except Exception:
        return None


def _start_periodic_sampler(
    stop_event: threading.Event,
    root_pid: int,
    out_path: Path,
    collect_gdb: bool,
    interval_s: float = 10.0,
) -> threading.Thread:
    has_gdb = collect_gdb and bool(shutil.which("gdb"))

    def _run() -> None:
        sample_idx = 0
        with out_path.open("w", encoding="utf-8", errors="replace") as fh:
            while not stop_event.wait(interval_s):
                sample_idx += 1
                gpid = _find_descendant_pid(root_pid, "gfxrecon-replay")
                if gpid is None:
                    continue
                ts = datetime.utcnow().strftime("%H:%M:%S")
                fh.write(f"=== sample #{sample_idx} @ {ts} pid={gpid} ===\n")
                try:
                    ps = subprocess.run(
                        ["ps", "-o", "pid,ppid,pcpu,pmem,rss,vsz,etime,stat,comm", "-p", str(gpid)],
                        capture_output=True, text=True, errors="replace", timeout=5,
                    )
                    fh.write(ps.stdout)
                except Exception:
                    pass
                if has_gdb:
                    for cmd in (
                        ["gdb", "-batch", "-ex", "thread apply all bt 16", "-p", str(gpid)],
                        ["sudo", "-n", "gdb", "-batch", "-ex", "thread apply all bt 16", "-p", str(gpid)],
                    ):
                        try:
                            gr = subprocess.run(
                                cmd, capture_output=True, text=True, errors="replace", timeout=15
                            )
                            if gr.returncode == 0 or gr.stdout:
                                fh.write(gr.stdout)
                                if gr.stderr:
                                    fh.write(gr.stderr)
                                break
                        except Exception:
                            continue
                fh.flush()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def _run_with_optional_timestamping(
    cmd: List[str],
    env: Dict[str, str],
    log_path: Path,
    timeout_s: float,
    timestamp_lines: bool,
    sampler_path: Optional[Path] = None,
    sampler_gdb: bool = False,
) -> Tuple[int, bool, float]:
    t0 = time.monotonic()
    timed_out = False
    stop_event = threading.Event()
    sampler_thread: Optional[threading.Thread] = None
    with log_path.open("w", encoding="utf-8", errors="replace") as log_fh:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE if timestamp_lines else log_fh,
            stderr=subprocess.STDOUT,
            text=timestamp_lines,
            bufsize=1 if timestamp_lines else -1,
            errors="replace" if timestamp_lines else None,
            start_new_session=True,
        )
        if sampler_path is not None:
            sampler_thread = _start_periodic_sampler(
                stop_event, proc.pid, sampler_path, collect_gdb=sampler_gdb
            )
        try:
            if timestamp_lines:
                assert proc.stdout is not None
                deadline = t0 + timeout_s
                for line in proc.stdout:
                    now = time.monotonic()
                    log_fh.write(f"[{now - t0:7.2f}s] {line}")
                    if now > deadline:
                        raise subprocess.TimeoutExpired(cmd, timeout_s)
                rc = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            else:
                rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            rc = 124
        except KeyboardInterrupt:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            proc.wait()
            rc = 130
        finally:
            stop_event.set()
            if sampler_thread is not None:
                sampler_thread.join(timeout=2.0)
    return rc, timed_out, time.monotonic() - t0


def _compute_fps_metrics(
    meas_path: Path,
    log_text: str,
    elapsed_s: float,
) -> Dict[str, Any]:
    load_m = LOAD_TIME_RE.search(log_text)
    total_m = TOTAL_TIME_RE.search(log_text)
    meas_fps_m = MEASURED_FPS_RE.search(log_text)
    load_time_s = float(load_m.group(1)) if load_m else 0.0
    log_total_s = float(total_m.group(1)) if total_m else elapsed_s

    meas: Dict[str, Any] = {}
    if meas_path.is_file():
        try:
            meas = json.loads(meas_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            meas = {}

    fr = meas.get("frame_range", {}) if isinstance(meas, dict) else {}
    durations_ns = [int(x) for x in fr.get("frame_durations", []) if isinstance(x, (int, float)) and x > 0]
    n_frames = len(durations_ns)

    first_frame_ms = durations_ns[0] / 1e6 if n_frames >= 1 else 0.0
    ttff_ms = load_time_s * 1000.0 + first_frame_ms

    steady_ns = durations_ns[1:] if n_frames >= 2 else durations_ns
    steady_sorted_ms = sorted(x / 1e6 for x in steady_ns)
    steady_total_s = sum(steady_ns) / 1e9 if steady_ns else 0.0
    avg_steady_fps = (len(steady_ns) / steady_total_s) if steady_total_s > 0 else 0.0
    avg_steady_ms = (steady_total_s * 1000.0 / len(steady_ns)) if steady_ns else 0.0

    # Latency-percentile FPS: p90 means 90% of frames are <= p90_ms (>= p90_fps).
    p50_ms = _percentile(steady_sorted_ms, 50.0)
    p90_ms = _percentile(steady_sorted_ms, 90.0)
    p99_ms = _percentile(steady_sorted_ms, 99.0)
    min_ms = steady_sorted_ms[0] if steady_sorted_ms else 0.0
    max_ms = steady_sorted_ms[-1] if steady_sorted_ms else 0.0

    return {
        "frame_count": n_frames,
        "steady_frame_count": len(steady_ns),
        "load_time_ms": round(load_time_s * 1000.0, 3),
        "first_frame_ms": round(first_frame_ms, 3),
        "time_to_first_frame_ms": round(ttff_ms, 3),
        "total_time_ms": round(log_total_s * 1000.0, 3),
        "steady_total_ms": round(steady_total_s * 1000.0, 3),
        "avg_fps_all": round(float(fr.get("fps", float(meas_fps_m.group(1)) if meas_fps_m else 0.0)), 3),
        "avg_fps": round(avg_steady_fps, 3),
        "avg_frame_ms": round(avg_steady_ms, 3),
        "p50_fps": round(1000.0 / p50_ms, 3) if p50_ms > 0 else 0.0,
        "p50_ms": round(p50_ms, 3),
        "p90_fps": round(1000.0 / p90_ms, 3) if p90_ms > 0 else 0.0,
        "p90_ms": round(p90_ms, 3),
        "p99_fps": round(1000.0 / p99_ms, 3) if p99_ms > 0 else 0.0,
        "p99_ms": round(p99_ms, 3),
        "min_frame_ms": round(min_ms, 3),
        "max_frame_ms": round(max_ms, 3),
        "start_time_monotonic": fr.get("start_time_monotonic"),
        "end_time_monotonic": fr.get("end_time_monotonic"),
        "frame_durations_ns": durations_ns,
    }


def _merge_intervals(intervals: List[Tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    cur_s, cur_e = intervals[0]
    total = 0.0
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def _write_json_atomic(path: Path, data: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _classify_event_phase(
    s: float,
    e: float,
    frame_starts: List[float],
    f1_s: float,
    f1_e: float,
    st_s: float,
    st_e: float,
    has_steady: bool,
) -> Tuple[str, int]:
    """Return (phase_tag, frame_num_1based_or_0) for a trace event interval."""
    mid = 0.5 * (s + e)
    if mid < f1_s:
        return "load", 0
    if mid < f1_e:
        return "first_frame", 1
    if has_steady and mid < st_e:
        idx = bisect.bisect_right(frame_starts, mid)
        return "steady_state", max(2, min(len(frame_starts), idx))
    return "teardown", 0


def _write_split_trace(
    out_path: Path,
    meta_events: List[Dict[str, Any]],
    frame_events: List[Dict[str, Any]],
    phase_events: List[Dict[str, Any]],
    origin_us: float,
    window_start_us: float,
    window_end_us: float,
) -> int:
    """Write a standalone Perfetto JSON trace clipped/rebased to origin_us."""
    if not phase_events:
        return 0
    out_events: List[Dict[str, Any]] = [dict(ev) for ev in meta_events]
    for fev in frame_events:
        fs = float(fev.get("ts", 0.0))
        fd = float(fev.get("dur", 0.0))
        fe = fs + fd
        if fe <= window_start_us or fs >= window_end_us:
            continue
        cpy = dict(fev)
        cpy["ts"] = round(max(0.0, fs - origin_us), 3)
        cpy["dur"] = round(max(0.0, min(fe, window_end_us) - max(fs, window_start_us)), 3)
        out_events.append(cpy)

    for ev in phase_events:
        ph = ev.get("ph")
        s = float(ev.get("ts", 0.0))
        cpy = dict(ev)
        if ph == "X":
            dur = float(ev.get("dur", 0.0))
            e = s + dur
            lo = s if s > window_start_us else window_start_us
            hi = e if e < window_end_us else window_end_us
            if hi <= lo:
                continue
            cpy["ts"] = round(max(0.0, lo - origin_us), 3)
            cpy["dur"] = round(hi - lo, 3)
        else:
            if s < window_start_us or s > window_end_us:
                continue
            cpy["ts"] = round(max(0.0, s - origin_us), 3)
        out_events.append(cpy)

    _write_json_atomic(out_path, {"traceEvents": out_events})
    return len(phase_events)


def _analyze_perfetto_by_frame(
    trace_path: Path,
    metrics: Dict[str, Any],
    inject_frames_track: bool = True,
    write_split_traces: bool = True,
) -> Optional[Dict[str, Any]]:
    if not trace_path.is_file():
        return None
    try:
        raw = json.loads(trace_path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return {"error": f"Failed to parse {trace_path}: {exc}"}

    events = raw.get("traceEvents", []) if isinstance(raw, dict) else []
    if not events:
        return {"error": "Empty traceEvents"}

    durations_ns = metrics.get("frame_durations_ns", [])
    start_mono_s = metrics.get("start_time_monotonic")
    end_mono_s = metrics.get("end_time_monotonic")
    if not durations_ns or start_mono_s is None:
        return {"error": "Missing frame_durations or start_time_monotonic in measurements.json"}

    summary_args: Dict[str, Any] = {}
    max_ev_end_us = 0.0
    for ev in events:
        if ev.get("name") == "vulkend_summary":
            summary_args = dict(ev.get("args", {}) or {})
        if ev.get("ph") == "X":
            end = float(ev.get("ts", 0.0)) + float(ev.get("dur", 0.0))
            if end > max_ev_end_us:
                max_ev_end_us = end

    # Align vulkend relative timestamps (us since trace_t0_us) to CLOCK_MONOTONIC.
    # Note: gfxrecon-replay's `start_time_monotonic` may use CLOCK_MONOTONIC_RAW
    # on Linux while std::chrono::steady_clock uses CLOCK_MONOTONIC (which can
    # diverge by seconds due to NTP slew). Detect and compensate automatically.
    trace_t0_us = summary_args.get("trace_t0_us")
    if isinstance(trace_t0_us, (int, float)) and trace_t0_us > 0:
        cand_direct = (float(start_mono_s) * 1e6) - float(trace_t0_us)
        span_us = ((float(end_mono_s) - float(start_mono_s)) * 1e6) if end_mono_s is not None else 0.0
        if 0.0 <= cand_direct <= max_ev_end_us:
            frame_start_rel_us = cand_direct
            align_mode = "exact (trace_t0_us, CLOCK_MONOTONIC)"
        elif hasattr(time, "CLOCK_MONOTONIC_RAW"):
            mono_minus_raw_us = (
                time.clock_gettime(time.CLOCK_MONOTONIC) - time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
            ) * 1e6
            cand_raw = (float(start_mono_s) * 1e6 + mono_minus_raw_us) - float(trace_t0_us)
            if -span_us <= cand_raw <= max_ev_end_us:
                frame_start_rel_us = cand_raw
                align_mode = "exact (trace_t0_us, MONOTONIC_RAW->MONOTONIC)"
            else:
                frame_start_rel_us = max_ev_end_us - span_us
                align_mode = "estimated (end_time_monotonic anchor)"
        else:
            frame_start_rel_us = max_ev_end_us - span_us
            align_mode = "estimated (end_time_monotonic anchor)"
    elif end_mono_s is not None:
        span_us = (float(end_mono_s) - float(start_mono_s)) * 1e6
        frame_start_rel_us = max_ev_end_us - span_us
        align_mode = "estimated (end_time_monotonic anchor)"
    else:
        frame_start_rel_us = 0.0
        align_mode = "unaligned (t=0)"

    # Build frame windows in trace-relative microseconds.
    frame_windows: List[Tuple[float, float]] = []
    frame_starts: List[float] = []
    cursor = frame_start_rel_us
    for d_ns in durations_ns:
        d_us = float(d_ns) / 1000.0
        frame_starts.append(cursor)
        frame_windows.append((cursor, cursor + d_us))
        cursor += d_us

    f1_s, f1_e = frame_windows[0]
    has_steady = len(frame_windows) >= 2
    st_s, st_e = (frame_windows[1][0], frame_windows[-1][1]) if has_steady else (f1_s, f1_e)
    n_steady = (len(frame_windows) - 1) if has_steady else 1

    # Strip any previously injected Frames track before re-tagging.
    base_events = [
        ev for ev in events
        if not (ev.get("tid") == TRACE_TID_FRAMES or str(ev.get("name", "")).startswith("frame_"))
    ]

    meta_events: List[Dict[str, Any]] = [ev for ev in base_events if ev.get("ph") == "M"]
    frame_meta_events: List[Dict[str, Any]] = [
        {
            "name": "thread_name", "ph": "M", "pid": 1, "tid": TRACE_TID_FRAMES,
            "args": {"name": "Frames (gfxrecon-replay)"},
        },
        {
            "name": "thread_sort_index", "ph": "M", "pid": 1, "tid": TRACE_TID_FRAMES,
            "args": {"sort_index": -1},
        },
    ]
    frame_slice_events: List[Dict[str, Any]] = []
    for idx, (ws, we) in enumerate(frame_windows):
        phase = "first_frame" if idx == 0 else "steady_state"
        frame_slice_events.append({
            "name": f"frame_{idx + 1}" + (" (first)" if idx == 0 else ""),
            "cat": f"frame.{phase}",
            "ph": "X",
            "pid": 1,
            "tid": TRACE_TID_FRAMES,
            "ts": round(max(0.0, ws), 3),
            "dur": round(max(0.0, we - ws), 3),
            "args": {"frame": idx + 1, "phase": phase, "ms": round((we - ws) / 1000.0, 3)},
        })

    # Tag every non-metadata event with phase + frame number, and partition for split traces.
    load_ev_list: List[Dict[str, Any]] = []
    f1_ev_list: List[Dict[str, Any]] = []
    st_ev_list: List[Dict[str, Any]] = []
    tagged_events: List[Dict[str, Any]] = []

    for ev in base_events:
        if ev.get("ph") == "M":
            tagged_events.append(ev)
            continue
        ph = ev.get("ph")
        s = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0)) if ph == "X" else 0.0
        e = s + dur
        phase_tag, frame_num = _classify_event_phase(
            s, e, frame_starts, f1_s, f1_e, st_s, st_e, has_steady
        )
        ev_args = dict(ev.get("args", {}) or {})
        if ev.get("name") != "vulkend_summary":
            ev_args["phase"] = phase_tag
            if frame_num > 0:
                ev_args["frame"] = frame_num
        ev_copy = dict(ev)
        ev_copy["args"] = ev_args
        tagged_events.append(ev_copy)

        if ev.get("name") == "vulkend_summary":
            continue
        if ph == "X":
            if s < f1_s:
                load_ev_list.append(ev_copy)
            if e > f1_s and s < f1_e:
                f1_ev_list.append(ev_copy)
            if has_steady and e > st_s and s < st_e:
                st_ev_list.append(ev_copy)
        else:
            if s < f1_s:
                load_ev_list.append(ev_copy)
            elif s < f1_e:
                f1_ev_list.append(ev_copy)
            elif has_steady and s < st_e:
                st_ev_list.append(ev_copy)

    if inject_frames_track:
        combined = [*tagged_events, *frame_meta_events, *frame_slice_events]
        _write_json_atomic(trace_path, {"traceEvents": combined})

    split_traces: Dict[str, Dict[str, Any]] = {}
    if write_split_traces:
        split_meta = [*meta_events, *frame_meta_events]
        parent = trace_path.parent
        stem = trace_path.stem
        for label, path, ev_list, origin, w0, w1 in (
            ("load", parent / f"{stem}_load.json", load_ev_list, 0.0, 0.0, f1_s),
            ("first_frame", parent / f"{stem}_first_frame.json", f1_ev_list, max(0.0, f1_s), f1_s, f1_e),
            ("steady_state", parent / f"{stem}_steady_state.json", st_ev_list, max(0.0, st_s), st_s, st_e),
        ):
            if label == "steady_state" and not has_steady:
                continue
            written = _write_split_trace(path, split_meta, frame_slice_events, ev_list, origin, w0, w1)
            if written > 0:
                split_traces[label] = {"path": str(path), "events": written}

    # Accumulate per-span overlap time for load, first frame, and steady state.
    def _new_bucket() -> Dict[str, Any]:
        return {
            "spans_us": defaultdict(float),
            "counts": defaultdict(int),
            "cpu_intervals": [],
            "sync_intervals": [],
            "cpu_sync_intervals": [],
            "gpu_intervals": [],
        }

    b_load = _new_bucket()
    b_first = _new_bucket()
    b_steady = _new_bucket()

    def _add_to_bucket(b: Dict[str, Any], name: str, tid: int, s: float, e: float, w0: float, w1: float) -> None:
        lo = s if s > w0 else w0
        hi = e if e < w1 else w1
        if hi <= lo:
            return
        dur = hi - lo
        b["spans_us"][name] += dur
        b["counts"][name] += 1
        if tid == TRACE_TID_CPU:
            b["cpu_intervals"].append((lo, hi))
            b["cpu_sync_intervals"].append((lo, hi))
        elif tid == TRACE_TID_SYNC:
            b["sync_intervals"].append((lo, hi))
            b["cpu_sync_intervals"].append((lo, hi))
        elif TRACE_TID_GPU_SLOT_BASE <= tid < TRACE_TID_COUNTERS:
            b["gpu_intervals"].append((lo, hi))

    for ev in base_events:
        if ev.get("ph") != "X":
            continue
        name = str(ev.get("name", "unknown"))
        tid = int(ev.get("tid", 0))
        s = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0))
        e = s + dur
        if e <= s:
            continue
        _add_to_bucket(b_load, name, tid, s, e, -1e18, f1_s)
        _add_to_bucket(b_first, name, tid, s, e, f1_s, f1_e)
        if has_steady:
            _add_to_bucket(b_steady, name, tid, s, e, st_s, st_e)

    def _finalize_bucket(b: Dict[str, Any], wall_ms: float, denom: int) -> Dict[str, Any]:
        cpu_ms = _merge_intervals(b["cpu_intervals"]) / 1000.0 / denom
        sync_ms = _merge_intervals(b["sync_intervals"]) / 1000.0 / denom
        cpu_sync_ms = _merge_intervals(b["cpu_sync_intervals"]) / 1000.0 / denom
        gpu_ms = _merge_intervals(b["gpu_intervals"]) / 1000.0 / denom
        spans_out: Dict[str, Dict[str, float]] = {}
        for k, tot_us in b["spans_us"].items():
            ms_per_frame = (tot_us / 1000.0) / denom
            pct = (ms_per_frame / wall_ms * 100.0) if wall_ms > 0 else 0.0
            spans_out[k] = {
                "ms_per_frame": round(ms_per_frame, 4),
                "total_ms": round(tot_us / 1000.0, 3),
                "pct_of_frame": round(pct, 2),
                "count_per_frame": round(b["counts"][k] / denom, 2),
                "total_count": int(b["counts"][k]),
                "is_gfx_subspan": k in GFX_SUBSPANS,
            }
        # Derive exec_graphics_pass "other (desc/state/submit)" time.
        if "exec_graphics_pass" in spans_out:
            parent_ms = spans_out["exec_graphics_pass"]["ms_per_frame"]
            sub_ms = sum(spans_out[s]["ms_per_frame"] for s in GFX_SUBSPANS if s in spans_out)
            other_ms = max(0.0, parent_ms - sub_ms)
            spans_out["gfx_pass_other"] = {
                "ms_per_frame": round(other_ms, 4),
                "total_ms": round(other_ms * denom, 3),
                "pct_of_frame": round((other_ms / wall_ms * 100.0) if wall_ms > 0 else 0.0, 2),
                "count_per_frame": spans_out["exec_graphics_pass"]["count_per_frame"],
                "total_count": spans_out["exec_graphics_pass"]["total_count"],
                "is_gfx_subspan": True,
            }
        return {
            "wall_ms_per_frame": round(wall_ms, 3),
            "vulkend_cpu_ms": round(cpu_ms, 3),
            "vulkend_sync_ms": round(sync_ms, 3),
            "vulkend_active_ms": round(cpu_sync_ms, 3),
            "outside_vulkend_ms": round(max(0.0, wall_ms - cpu_sync_ms), 3),
            "gpu_busy_ms": round(gpu_ms, 3),
            "spans": dict(sorted(spans_out.items(), key=lambda kv: -kv[1]["ms_per_frame"])),
        }

    f1_wall_ms = (f1_e - f1_s) / 1000.0
    st_wall_ms = ((st_e - st_s) / 1000.0 / n_steady) if has_steady else f1_wall_ms
    load_wall_ms = metrics.get("load_time_ms", 0.0)

    return {
        "align_mode": align_mode,
        "frame_count": len(frame_windows),
        "steady_frame_count": n_steady if has_steady else 0,
        "split_traces": split_traces,
        "load": _finalize_bucket(b_load, load_wall_ms, 1),
        "first_frame": _finalize_bucket(b_first, f1_wall_ms, 1),
        "steady_state": _finalize_bucket(b_steady, st_wall_ms, n_steady) if has_steady else None,
        "vulkend_summary": summary_args,
    }


def _generate_perf_reports(
    perf_data: Path,
    out_dir: Path,
    perf_mode: str,
    keep_perf_data: bool = True,
) -> Tuple[Optional[Path], Optional[Path]]:
    if not perf_data.is_file() or perf_data.stat().st_size == 0:
        return None, None
    perf_cmd = ["sudo", "perf"] if perf_mode == "sudo" else ["perf"]
    dso_txt = out_dir / "perf_dso.txt"
    sym_txt = out_dir / "perf_top_symbols.txt"
    try:
        r1 = subprocess.run(
            [*perf_cmd, "report", "-i", str(perf_data), "--stdio", "--no-children", "--sort", "dso"],
            capture_output=True, text=True, errors="replace", timeout=60,
        )
        dso_txt.write_text(r1.stdout + ("\n" + r1.stderr if r1.stderr else ""), encoding="utf-8")
    except Exception:
        dso_txt = None
    try:
        r2 = subprocess.run(
            [*perf_cmd, "report", "-i", str(perf_data), "--stdio", "--no-children", "--sort", "dso,symbol"],
            capture_output=True, text=True, errors="replace", timeout=60,
        )
        lines = (r2.stdout or "").splitlines()[:120]
        sym_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        sym_txt = None
    cg_txt = out_dir / "perf_callgraph_top.txt"
    try:
        r3 = subprocess.run(
            [*perf_cmd, "report", "-i", str(perf_data), "--stdio", "--call-graph", "folded,0.5,callee"],
            capture_output=True, text=True, errors="replace", timeout=60,
        )
        if r3.returncode == 0 and r3.stdout.strip():
            cg_lines = r3.stdout.splitlines()[:120]
            cg_txt.write_text("\n".join(cg_lines) + "\n", encoding="utf-8")
    except Exception:
        pass
    if not keep_perf_data:
        try:
            perf_data.unlink()
        except Exception:
            pass
    return dso_txt, sym_txt


def _write_top_gaps(log_path: Path, out_path: Path, shaders_dir: Optional[Path] = None) -> None:
    if not log_path.is_file():
        return
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    prev: Optional[Tuple[float, str]] = None
    gaps: List[Tuple[float, int, float, str, str]] = []
    for i, line in enumerate(lines):
        m = re.match(r"\[ *(\d+\.\d+)s\] (.*)", line)
        if not m:
            continue
        t = float(m.group(1))
        msg = m.group(2)
        if prev is not None and (t - prev[0]) >= 0.25:
            gaps.append((t - prev[0], i, prev[0], prev[1][:110], msg[:110]))
        prev = (t, msg)
    out_lines = [f"Total log lines: {len(lines)}"]
    if prev:
        out_lines.append(f"Last timestamp: {prev[0]:.2f}s")
    out_lines.append("\n=== Top 35 time gaps (>= 0.25s) ===")
    for dt, idx, t_s, a, b in sorted(gaps, reverse=True)[:35]:
        out_lines.append(f"  {dt:7.2f}s (@{t_s:7.2f}s L{idx}): {a!r} -> {b!r}")

    key_lines = [ln[:180] for ln in lines if any(k in ln for k in KEY_EVENT_SUBSTRINGS)]
    if key_lines:
        out_lines.append("\n=== Key events ===")
        for ln in key_lines[:80]:
            out_lines.append(f"  {ln}")

    if shaders_dir and shaders_dir.is_dir():
        spvs = sorted(glob.glob(str(shaders_dir / "*.spv")), key=os.path.getsize, reverse=True)
        if spvs:
            total_mb = sum(os.path.getsize(f) for f in spvs) / (1024 * 1024)
            out_lines.append(f"\n=== Dumped shaders: {len(spvs)} .spv files ({total_mb:.2f} MB) ===")
            for f in spvs[:25]:
                out_lines.append(f"  {os.path.getsize(f)/1024:6.1f} KB  {os.path.basename(f)}")

    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _print_perf_summary(dso_txt: Optional[Path], sym_txt: Optional[Path]) -> None:
    if dso_txt and dso_txt.is_file():
        rows = [ln for ln in dso_txt.read_text(errors="replace").splitlines() if re.match(r"\s*\d+\.\d+%", ln)]
        if rows:
            print("\nTop DSOs (perf):")
            for r in rows[:10]:
                print(" ", r)
    if sym_txt and sym_txt.is_file():
        rows = [ln for ln in sym_txt.read_text(errors="replace").splitlines() if re.match(r"\s*\d+\.\d+%", ln)]
        if rows:
            print("\nTop Symbols (perf):")
            for r in rows[:15]:
                print(" ", r)


def _format_attribution_markdown(
    metrics: Dict[str, Any],
    attr: Dict[str, Any],
) -> str:
    lines: List[str] = ["### FPS & Frame Attribution Breakdown"]
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Frames measured | `{metrics['frame_count']}` (steady-state: `{metrics['steady_frame_count']}`) |")
    lines.append(
        f"| **Time to first frame** | **`{metrics['time_to_first_frame_ms']:.2f} ms`** "
        f"(load `{metrics['load_time_ms']:.2f} ms` + F1 `{metrics['first_frame_ms']:.2f} ms`) |"
    )
    lines.append(
        f"| **Avg FPS (minus F1)** | **`{metrics['avg_fps']:.2f} fps`** (`{metrics['avg_frame_ms']:.2f} ms/frame`) |"
    )
    lines.append(f"| **p50 FPS** | `{metrics['p50_fps']:.2f} fps` (`{metrics['p50_ms']:.2f} ms`) |")
    lines.append(f"| **p90 FPS** | `{metrics['p90_fps']:.2f} fps` (`{metrics['p90_ms']:.2f} ms`) |")
    lines.append(f"| **p99 FPS** | `{metrics['p99_fps']:.2f} fps` (`{metrics['p99_ms']:.2f} ms`) |")
    lines.append(
        f"| Min / Max steady frame | `{metrics['min_frame_ms']:.2f} ms` / `{metrics['max_frame_ms']:.2f} ms` |"
    )

    if "error" in attr:
        lines.append("")
        lines.append(f"_Perfetto attribution unavailable: {attr['error']}_")
        return "\n".join(lines) + "\n"

    ld = attr["load"]
    f1 = attr["first_frame"]
    st = attr.get("steady_state")
    lines.append("")
    lines.append(f"**Alignment:** `{attr['align_mode']}`")
    if attr.get("split_traces"):
        lines.append("")
        lines.append("**Split Perfetto traces:**")
        for label, info in attr["split_traces"].items():
            lines.append(f"- `{Path(info['path']).name}` ({label}, `{info['events']}` events)")

    lines.append("")
    hdr = "| Metric / Span | Load (ms) | First Frame | Steady Avg/Frame |" if st else "| Metric / Span | Load (ms) | First Frame |"
    sep = "| :--- | :---: | :---: | :---: |" if st else "| :--- | :---: | :---: |"
    lines.extend([hdr, sep])

    def _mrow(label: str, ld_s: str, f1_s: str, st_s: str = "") -> str:
        return f"| {label} | {ld_s} | {f1_s} | {st_s} |" if st else f"| {label} | {ld_s} | {f1_s} |"

    lines.append(_mrow(
        "**wall time**",
        f"{ld['wall_ms_per_frame']:.2f} ms",
        f"{f1['wall_ms_per_frame']:.2f} ms (100%)",
        f"{st['wall_ms_per_frame']:.2f} ms (100%)" if st else "",
    ))
    for label, key in (
        ("vulkend active (CPU+sync)", "vulkend_active_ms"),
        ("CPU thread", "vulkend_cpu_ms"),
        ("Sync/readback thread", "vulkend_sync_ms"),
        ("outside vulkend (app/ICD)", "outside_vulkend_ms"),
        ("GPU busy (slot union)", "gpu_busy_ms"),
    ):
        lines.append(_mrow(
            label,
            f"{ld[key]:.2f} ms",
            f"{f1[key]:.2f} ms",
            f"{st[key]:.2f} ms" if st else "",
        ))

    all_keys = set(ld["spans"].keys()) | set(f1["spans"].keys()) | (set(st["spans"].keys()) if st else set())
    ordered = sorted(
        all_keys,
        key=lambda k: -(
            (st["spans"].get(k, {}).get("ms_per_frame", 0.0) if st else 0.0) * 100.0
            + f1["spans"].get(k, {}).get("ms_per_frame", 0.0) * 10.0
            + ld["spans"].get(k, {}).get("ms_per_frame", 0.0)
        ),
    )
    for k in ordered:
        dl = ld["spans"].get(k)
        d1 = f1["spans"].get(k)
        ds = st["spans"].get(k) if st else None
        is_sub = (dl and dl.get("is_gfx_subspan")) or (d1 and d1.get("is_gfx_subspan")) or (ds and ds.get("is_gfx_subspan"))
        label = f"&nbsp;&nbsp;`{k}`" if is_sub else f"`{k}`"
        sl = f"{dl['ms_per_frame']:.2f} ms" if dl else "-"
        s1 = f"{d1['ms_per_frame']:.2f} ms ({d1['pct_of_frame']:.1f}%)" if d1 else "-"
        ss = f"{ds['ms_per_frame']:.2f} ms ({ds['pct_of_frame']:.1f}%)" if ds else "-"
        lines.append(_mrow(label, sl, s1, ss))

    vs = attr.get("vulkend_summary") or {}
    if vs:
        stage_keys = (
            "desc_parse_ms", "srdt_parse_ms", "shader_lift_ms", "pso_lookup_ms",
            "h2d_upload_ms", "tex_upload_ms", "rt_preload_ms", "cmd_record_ms",
            "vk_submit_ms", "fence_wait_ms", "d2h_readback_ms", "gpu_ms",
        )
        present = [(k, vs[k]) for k in stage_keys if k in vs and float(vs[k]) > 0.0]
        if present:
            lines.append("")
            lines.append("**Cumulative `vulkend_summary` totals:** " + ", ".join(f"`{k}={float(v):.1f}`" for k, v in present))
    return "\n".join(lines) + "\n"


def _print_attribution_report(attr: Dict[str, Any]) -> None:
    if "error" in attr:
        print(f"\nPerfetto attribution unavailable: {attr['error']}")
        return
    ld = attr["load"]
    f1 = attr["first_frame"]
    st = attr.get("steady_state")
    print(f"\n=== Frame Attribution (Perfetto, align={attr['align_mode']}) ===")
    if attr.get("split_traces"):
        for label, info in attr["split_traces"].items():
            print(f"  split[{label:<12}]: {info['path']} ({info['events']} events)")
    hdr = f"{'Metric / Span':<26} {'Load':>12} {'First Frame':>18}"
    if st:
        hdr += f" {'Steady Avg/Frame':>22}"
    print(hdr)
    print("-" * len(hdr))

    def _row(label: str, ld_s: str, f1_s: str, st_s: str = "") -> None:
        line = f"{label:<26} {ld_s:>12} {f1_s:>18}"
        if st:
            line += f" {st_s:>22}"
        print(line)

    _row("wall time", f"{ld['wall_ms_per_frame']:.2f} ms",
         f"{f1['wall_ms_per_frame']:.2f} ms (100%)",
         f"{st['wall_ms_per_frame']:.2f} ms (100%)" if st else "")
    _row("vulkend active (CPU+sync)",
         f"{ld['vulkend_active_ms']:.2f} ms",
         f"{f1['vulkend_active_ms']:.2f} ms ({f1['vulkend_active_ms']/f1['wall_ms_per_frame']*100 if f1['wall_ms_per_frame'] else 0:.1f}%)",
         f"{st['vulkend_active_ms']:.2f} ms ({st['vulkend_active_ms']/st['wall_ms_per_frame']*100 if st['wall_ms_per_frame'] else 0:.1f}%)" if st else "")
    _row("  - CPU thread", f"{ld['vulkend_cpu_ms']:.2f} ms", f"{f1['vulkend_cpu_ms']:.2f} ms", f"{st['vulkend_cpu_ms']:.2f} ms" if st else "")
    _row("  - Sync/readback thread", f"{ld['vulkend_sync_ms']:.2f} ms", f"{f1['vulkend_sync_ms']:.2f} ms", f"{st['vulkend_sync_ms']:.2f} ms" if st else "")
    _row("outside vulkend (app/ICD)",
         f"{ld['outside_vulkend_ms']:.2f} ms",
         f"{f1['outside_vulkend_ms']:.2f} ms ({f1['outside_vulkend_ms']/f1['wall_ms_per_frame']*100 if f1['wall_ms_per_frame'] else 0:.1f}%)",
         f"{st['outside_vulkend_ms']:.2f} ms ({st['outside_vulkend_ms']/st['wall_ms_per_frame']*100 if st['wall_ms_per_frame'] else 0:.1f}%)" if st else "")
    _row("GPU busy (slot union)", f"{ld['gpu_busy_ms']:.2f} ms", f"{f1['gpu_busy_ms']:.2f} ms", f"{st['gpu_busy_ms']:.2f} ms" if st else "")

    all_keys = set(ld["spans"].keys()) | set(f1["spans"].keys()) | (set(st["spans"].keys()) if st else set())
    ordered = sorted(
        all_keys,
        key=lambda k: -(
            (st["spans"].get(k, {}).get("ms_per_frame", 0.0) if st else 0.0) * 100.0
            + f1["spans"].get(k, {}).get("ms_per_frame", 0.0) * 10.0
            + ld["spans"].get(k, {}).get("ms_per_frame", 0.0)
        ),
    )
    print("-" * len(hdr))
    for k in ordered:
        dl = ld["spans"].get(k)
        d1 = f1["spans"].get(k)
        ds = st["spans"].get(k) if st else None
        is_sub = (dl and dl.get("is_gfx_subspan")) or (d1 and d1.get("is_gfx_subspan")) or (ds and ds.get("is_gfx_subspan"))
        label = f"  {k}" if is_sub else k
        sl = f"{dl['ms_per_frame']:.2f} ms" if dl else "-"
        s1 = f"{d1['ms_per_frame']:.2f} ms ({d1['pct_of_frame']:4.1f}%)" if d1 else "-"
        ss = f"{ds['ms_per_frame']:.2f} ms ({ds['pct_of_frame']:4.1f}%)" if ds else "-"
        _row(label[:26], sl, s1, ss)

    vs = attr.get("vulkend_summary") or {}
    if vs:
        stage_keys = (
            "desc_parse_ms", "srdt_parse_ms", "shader_lift_ms", "pso_lookup_ms",
            "h2d_upload_ms", "tex_upload_ms", "rt_preload_ms", "cmd_record_ms",
            "vk_submit_ms", "fence_wait_ms", "d2h_readback_ms", "gpu_ms",
        )
        present = [(k, vs[k]) for k in stage_keys if k in vs and float(vs[k]) > 0.0]
        if present:
            print("\nCumulative vulkend_summary totals (entire run):")
            print("  " + ", ".join(f"{k}={float(v):.1f}" for k, v in present))


def _print_fps_summary(
    trace_path: Path,
    driver_short: str,
    host_icd: str,
    metrics: Dict[str, Any],
    out_dir: Path,
) -> None:
    print(f"\n=== FPS Summary: {trace_path.name} ({driver_short} / {Path(host_icd).name}) ===")
    print(f"Frames measured     : {metrics['frame_count']} (steady-state: {metrics['steady_frame_count']})")
    print(
        f"Time to first frame : {metrics['time_to_first_frame_ms']:.2f} ms "
        f"(load: {metrics['load_time_ms']:.2f} ms + frame 1: {metrics['first_frame_ms']:.2f} ms)"
    )
    print(
        f"Avg FPS (no F1)     : {metrics['avg_fps']:.2f} fps "
        f"({metrics['avg_frame_ms']:.2f} ms/frame)"
    )
    print(
        f"p50 FPS             : {metrics['p50_fps']:.2f} fps ({metrics['p50_ms']:.2f} ms)"
    )
    print(
        f"p90 FPS             : {metrics['p90_fps']:.2f} fps ({metrics['p90_ms']:.2f} ms)"
    )
    print(
        f"p99 FPS             : {metrics['p99_fps']:.2f} fps ({metrics['p99_ms']:.2f} ms)"
    )
    print(
        f"Min/Max frame time  : {metrics['min_frame_ms']:.2f} ms / {metrics['max_frame_ms']:.2f} ms "
        f"(total replay: {metrics['total_time_ms']:.2f} ms, all-frames FPS: {metrics['avg_fps_all']:.2f})"
    )
    print(f"Artifacts           : {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Measure .gfxr replay FPS (TTFF, avg no-F1, p50/p90/p99) with optional Perfetto/perf profiling."
    )
    p.add_argument("trace", help="Path to input .gfxr capture file.")
    p.add_argument(
        "--driver",
        default="panvk-libpanthor",
        help="Target driver: panvk-libpanthor (panvk, default), ddk_r54p3, or baremetal (native ICD).",
    )
    p.add_argument(
        "--host",
        default="lvp",
        help="Vulkan ICD: lvp (default), host, radv, anv, nvidia, or .so/.json path.",
    )
    p.add_argument(
        "--backend",
        choices=("valhall2spirv", "nterp", "lockstep"),
        default="valhall2spirv",
        help="Shader execution backend for emulated drivers (default: valhall2spirv).",
    )
    p.add_argument(
        "--frames",
        default=None,
        help="Frame count (e.g. '20') or 1-based inclusive range (e.g. '1-20'). Default: all frames.",
    )
    p.add_argument(
        "--sync",
        action="store_true",
        help="Pass --sync to gfxrecon-replay (vkQueueWaitIdle per submit; default: off for FPS).",
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="Enable Perfetto trace (+ phase-tagged split traces), perf record, /usr/bin/time -v, and attribution.",
    )
    p.add_argument("--perf-freq", type=int, default=999, help="perf record sampling frequency (default: 999).")
    p.add_argument("--perf-callgraph", default="dwarf,16384", help="perf --call-graph mode (default: dwarf,16384; use 'none' to disable).")
    p.add_argument("--perf-steady-only", action="store_true", help="Hint to restrict perf attribution focus to steady-state window.")
    p.add_argument("--no-perf", action="store_true", help="Disable perf record in --profile mode.")
    p.add_argument("--no-keep-perf-data", action="store_true", help="Remove perf.data after generating reports.")
    p.add_argument("--no-perfetto", action="store_true", help="Disable VULKEND_TRACE_JSON in --profile mode.")
    p.add_argument("--no-gpu-pass-timing", action="store_true", help="Disable VULKEND_GPU_PASS_TIMING=1 default in --profile mode.")
    p.add_argument("--no-split-traces", action="store_true", help="Skip writing split load/first_frame/steady_state traces.")
    p.add_argument("--dump-shaders", action="store_true", help="Dump translated shaders to <out-dir>/shaders.")
    p.add_argument("--screenshots", default=None, help="Optional screenshot frame range (e.g. '1-4'); off by default.")
    p.add_argument("--screenshot-prefix", default=None, help="Optional prefix for --screenshots PNG files.")
    p.add_argument("--direct-desc-fastpath", choices=("0", "1"), default=None, help="Override VULKEND_DIRECT_DESC_FASTPATH.")
    p.add_argument("--gdb-sampler", action="store_true", help="Always run periodic RSS/CPU + gdb backtrace sampler in --profile.")
    p.add_argument("--vulkend-profile", type=int, choices=(0, 1, 2), default=None, help="Set VULKEND_PROFILE=0|1|2.")
    p.add_argument("--vulkend-debug", action="store_true", help="Enable VULKEND_DEBUG=1.")
    p.add_argument(
        "--log-level",
        default="error",
        choices=("off", "error", "warn", "info", "debug", "verbose", "trace"),
        help="MALI_EMU_LOG_LEVEL (default: error).",
    )
    p.add_argument("--exec-debug", type=int, choices=(0, 1, 2, 3), default=None)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--allow-fallback", action="store_true")
    p.add_argument("--gpu-arch", choices=("v10", "g610", "v11", "g715", "v12", "g720", "v13", "g725"), default=None)
    p.add_argument("--no-spv-cache", action="store_true")
    p.add_argument("--spv-disk-cache", action="store_true")
    p.add_argument("--bcn-layer", dest="bcn_layer", action="store_true", default=None)
    p.add_argument("--no-bcn-layer", dest="bcn_layer", action="store_false")
    p.add_argument("--timeout", type=float, default=600.0, help="Replay timeout in seconds (default: 600).")
    p.add_argument("--out-dir", default=None, help="Output directory for measurements and profile artifacts.")
    p.add_argument("--json", dest="out_json", default=None, help="Also write summary JSON to this path.")
    p.add_argument("--build-dir", default=str(DEFAULT_BUILD_DIR))
    p.add_argument("--prebuilts-dir", default=str(DEFAULT_PREBUILTS_DIR))
    p.add_argument("--prefix", default=None)
    p.add_argument("--env", action="append", default=[], help="Extra env var KEY=VALUE (repeatable).")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    driver, driver_short = _resolve_driver(args.driver)
    trace_path = Path(args.trace).expanduser().resolve()
    build_dir = Path(args.build_dir).expanduser().resolve()
    prebuilts_dir = Path(args.prebuilts_dir).expanduser().resolve()
    prefix = find_gfxrecon_prefix(Path(args.prefix) if args.prefix else None)
    replay_bin = find_gfxrecon_tool("gfxrecon-replay", prefix)
    gfxrecon_lib_dir = find_gfxrecon_lib_dir(prefix)

    if not replay_bin:
        print(
            "ERROR: gfxrecon-replay not found. Run "
            "`python3 tools/setup_prebuilts.py --only gfxreconstruct --strict` or pass --prefix.",
            file=sys.stderr,
        )
        return 1
    if not args.dry_run and not trace_path.is_file():
        print(f"ERROR: trace file not found: {trace_path}", file=sys.stderr)
        return 1

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "_prof" if args.profile else ""
    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else (build_dir / "gfxrecord_fps" / f"{trace_path.stem}_{driver_short}{suffix}_{ts}")
    )

    trace_count = probe_trace_frame_count(trace_path, prefix) if trace_path.is_file() else None
    start_frame, end_frame = _parse_frame_range(args.frames, trace_count)
    meas_path = out_dir / "measurements.json"
    perfetto_path = out_dir / "perfetto_trace.json"
    perf_data_path = out_dir / "perf.data"
    time_v_path = out_dir / "time_v.txt"
    shaders_dir = out_dir / "shaders"
    screenshots_dir = out_dir / "screenshots"
    gdb_samples_path = out_dir / "gdb_samples.txt"
    log_path = out_dir / ("replay_timestamped.log" if args.profile else "replay.log")

    if driver == "baremetal":
        manifest, warnings = resolve_icd_manifest(args.host)
        for w in warnings:
            print(f"[fps] WARNING: {w}", file=sys.stderr)
        host_icd_label = manifest
        env = os.environ.copy()
        delta: Dict[str, str] = {}
        env["VK_ICD_FILENAMES"] = manifest
        delta["VK_ICD_FILENAMES"] = manifest
        env["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"
        delta["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"
        if gfxrecon_lib_dir:
            prepend_env_path(env, "LD_LIBRARY_PATH", str(gfxrecon_lib_dir))
            delta["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]
        for item in args.env:
            if "=" not in item:
                raise ValueError(f"Invalid --env '{item}'; expected KEY=VALUE.")
            k, v = item.split("=", 1)
            env[k] = v
            delta[k] = v
    else:
        host_icd_so, host_warnings = resolve_vulkend_host_icd(args.host)
        for w in host_warnings:
            print(f"[fps] WARNING: {w}", file=sys.stderr)
        host_icd_label = host_icd_so
        proxy = _build_replay_args_proxy(args)
        env, delta, warnings = _build_replay_env(
            proxy,
            driver=driver,
            host_icd_so=host_icd_so,
            out_dir=out_dir,
            build_dir=build_dir,
            prebuilts_dir=prebuilts_dir,
            gfxrecon_lib_dir=gfxrecon_lib_dir,
            create_dirs=not args.dry_run,
        )
        for w in warnings:
            print(f"[fps] WARNING: {w}", file=sys.stderr)
        if args.dump_shaders:
            env["VALHALL2SPIRV_DUMP_DIR"] = str(shaders_dir)
            delta["VALHALL2SPIRV_DUMP_DIR"] = str(shaders_dir)
        if args.direct_desc_fastpath is not None:
            env["VULKEND_DIRECT_DESC_FASTPATH"] = args.direct_desc_fastpath
            delta["VULKEND_DIRECT_DESC_FASTPATH"] = args.direct_desc_fastpath
        if args.profile and not args.no_perfetto:
            env["VULKEND_TRACE_JSON"] = str(perfetto_path)
            delta["VULKEND_TRACE_JSON"] = str(perfetto_path)
            env.setdefault("VULKEND_TRACE_SUBSPANS", "1")
            delta["VULKEND_TRACE_SUBSPANS"] = env["VULKEND_TRACE_SUBSPANS"]
        is_lvp_host = "lvp" in str(host_icd_so).lower() if host_icd_so else False
        if args.profile and not args.no_gpu_pass_timing and not is_lvp_host:
            env.setdefault("VULKEND_GPU_PASS_TIMING", "1")
            delta["VULKEND_GPU_PASS_TIMING"] = env["VULKEND_GPU_PASS_TIMING"]

    replay_cmd: List[str] = [str(replay_bin), "-m", "rebind"]
    if args.sync:
        replay_cmd.append("--sync")
    replay_cmd.extend([
        "--remove-unsupported",
        "--swapchain", "offscreen",
    ])
    if args.screenshots:
        prefix_name = args.screenshot_prefix or f"{trace_path.stem}_{driver_short}_prof"
        replay_cmd.extend([
            "--screenshots", args.screenshots,
            "--screenshot-dir", str(screenshots_dir),
            "--screenshot-format", "png",
            "--screenshot-prefix", prefix_name,
        ])
    replay_cmd.extend([
        "--measurement-frame-range", f"{start_frame}-{end_frame}",
        "--quit-after-measurement-range",
        "--measurement-file", str(meas_path),
        str(trace_path),
    ])

    perf_mode = _probe_perf() if (args.profile and not args.no_perf) else "none"
    if args.profile and not args.no_perf and perf_mode == "none":
        print("[fps] WARNING: perf unavailable or restricted; falling back to periodic gdb sampler.", file=sys.stderr)

    run_cmd: List[str] = list(replay_cmd)
    if args.profile and Path("/usr/bin/time").is_file():
        run_cmd = ["/usr/bin/time", "-v", "-o", str(time_v_path), *run_cmd]
    if perf_mode in ("direct", "sudo"):
        perf_prefix = (["sudo"] if perf_mode == "sudo" else []) + ["perf", "record", "-F", str(args.perf_freq)]
        if args.perf_callgraph and args.perf_callgraph.lower() != "none":
            perf_prefix.extend(["--call-graph", args.perf_callgraph])
        perf_prefix.extend(["-o", str(perf_data_path), "--"])
        if perf_mode == "sudo":
            # Pass delta env explicitly because sudo -E is often disabled in CI.
            env_pairs = [f"{k}={v}" for k, v in sorted(delta.items())]
            run_cmd = [*perf_prefix, "env", *env_pairs, *run_cmd]
        else:
            run_cmd = [*perf_prefix, *run_cmd]

    if args.dry_run:
        sys.stdout.write(format_shell_command(delta, run_cmd))
        print(
            f"# driver={driver} host={host_icd_label} frames={start_frame}-{end_frame - 1} "
            f"profile={args.profile} perf_mode={perf_mode}"
        )
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dump_shaders:
        shaders_dir.mkdir(parents=True, exist_ok=True)
    if args.screenshots:
        screenshots_dir.mkdir(parents=True, exist_ok=True)

    repro_sh = out_dir / "repro.sh"
    repro_sh.write_text(format_shell_command(delta, run_cmd), encoding="utf-8")
    repro_sh.chmod(0o755)

    print(
        f"[fps] Replaying {trace_path.name} ({driver_short}, host={Path(host_icd_label).name}, "
        f"frames={start_frame}-{end_frame - 1}, sync={args.sync}, profile={args.profile}, perf={perf_mode})...",
        file=sys.stderr,
    )
    use_sampler = args.profile and (args.gdb_sampler or perf_mode == "none")
    rc, timed_out, elapsed_s = _run_with_optional_timestamping(
        run_cmd,
        env,
        log_path,
        args.timeout,
        timestamp_lines=args.profile,
        sampler_path=gdb_samples_path if use_sampler else None,
        sampler_gdb=(perf_mode == "none" or args.gdb_sampler),
    )
    print(
        f"[fps] Finished (rc={rc}, timeout={timed_out}, {elapsed_s:.2f}s) -> {out_dir}",
        file=sys.stderr,
    )

    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    metrics = _compute_fps_metrics(meas_path, log_text, elapsed_s)
    _print_fps_summary(trace_path, driver_short, host_icd_label, metrics, out_dir)

    report: Dict[str, Any] = {
        "trace": str(trace_path),
        "driver": driver,
        "host": host_icd_label,
        "backend": args.backend if driver != "baremetal" else "native",
        "sync": args.sync,
        "returncode": rc,
        "timed_out": timed_out,
        "elapsed_s": round(elapsed_s, 3),
        "perf_mode": perf_mode,
        "metrics": metrics,
    }

    if args.profile:
        _write_top_gaps(log_path, out_dir / "top_gaps.txt", shaders_dir=shaders_dir if args.dump_shaders else None)
        if perf_mode in ("direct", "sudo"):
            dso_txt, sym_txt = _generate_perf_reports(
                perf_data_path, out_dir, perf_mode, keep_perf_data=not args.no_keep_perf_data
            )
            _print_perf_summary(dso_txt, sym_txt)
            report["perf_data"] = str(perf_data_path) if perf_data_path.is_file() else None
            report["perf_dso"] = str(dso_txt) if dso_txt else None
            report["perf_top_symbols"] = str(sym_txt) if sym_txt else None

        if driver != "baremetal" and not args.no_perfetto and perfetto_path.is_file():
            attr = _analyze_perfetto_by_frame(
                perfetto_path,
                metrics,
                inject_frames_track=True,
                write_split_traces=not args.no_split_traces,
            )
            if attr:
                report["perfetto_attribution"] = attr
                _print_attribution_report(attr)
                md = _format_attribution_markdown(metrics, attr)
                (out_dir / "frame_attribution.md").write_text(md, encoding="utf-8")
            analyzer = REPO_ROOT / "tools" / "analyze_vulkend_trace.py"
            if analyzer.is_file():
                try:
                    ar = subprocess.run(
                        [sys.executable, str(analyzer), "--trace", str(perfetto_path), "--log", str(log_path)],
                        capture_output=True, text=True, errors="replace", timeout=30,
                    )
                    (out_dir / "perfetto_trace_analysis.md").write_text(ar.stdout, encoding="utf-8")
                except Exception:
                    pass
            report["perfetto_trace"] = str(perfetto_path)

    profile_json = out_dir / "fps_report.json"
    profile_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_json:
        out_json = Path(args.out_json).expanduser().resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return rc


if __name__ == "__main__":
    raise SystemExit(main())

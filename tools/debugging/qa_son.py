#!/usr/bin/env python3
"""Auto-QA harness for Slot or Not (son.exe).

Uses visual state detection (mean luma + white-card coverage) with x11_input.py
(XTest, no xdotool needed) to reliably navigate:
  splash -> title -> Save Select -> Save 1 gameplay
regardless of startup speed variance. Captures milestone screenshots, counts
runtime error patterns, and optionally records perf + VULKEND_TRACE_JSON during
actual gameplay. Never uses pkill -f.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
X11_INPUT = REPO_ROOT / "tools" / "debugging" / "x11_input.py"
RUN_APP = REPO_ROOT / "tools" / "run_dxvk_app.sh"
ANALYZE_TRACE = REPO_ROOT / "tools" / "analyze_vulkend_trace.py"
INSPECT_TRACE = REPO_ROOT / "tools" / "debugging" / "inspect_vulkend_trace.py"


def find_wid(title: str) -> str:
    try:
        out = subprocess.check_output(["xwininfo", "-root", "-tree"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return ""
    needle = f'"{title}"'
    for line in out.splitlines():
        if needle in line:
            parts = line.strip().split()
            if parts:
                return parts[0]
    return ""


def capture(wid: str, out_path: Path) -> tuple[bool, float, float, float, str]:
    rc = subprocess.call(["import", "-window", wid, str(out_path)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if rc != 0 or not out_path.exists():
        return False, 0.0, 0.0, 0.0, ""
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    with Image.open(out_path) as im:
        rgb = im.convert("RGB").resize((160, 90))
        px = list(rgb.get_flattened_data() if hasattr(rgb, "get_flattened_data") else rgb.getdata())
        n = len(px) or 1
        mean_luma = sum(0.299 * r + 0.587 * g + 0.114 * b for r, g, b in px) / n
        white_frac = sum(1 for r, g, b in px if r > 225 and g > 225 and b > 225) / n
        green_frac = sum(1 for r, g, b in px if g > r + 10 and g > b + 15 and g > 70) / n
    return True, mean_luma, white_frac, green_frac, sha


def send_key(wid: str, key: str, hold_ms: int = 120, mode: str = "sendevent") -> None:
    rc = subprocess.call([sys.executable, str(X11_INPUT), "key", wid, key, "--hold-ms", str(hold_ms), "--mode", mode])
    if rc != 0:
        print(f"[qa_son] WARN: send_key({key}) rc={rc}", flush=True)


def send_click(wid: str, x: int, y: int, hold_ms: int = 120, mode: str = "sendevent") -> None:
    rc = subprocess.call([sys.executable, str(X11_INPUT), "click", wid, str(x), str(y), "--hold-ms", str(hold_ms), "--mode", mode])
    if rc != 0:
        print(f"[qa_son] WARN: send_click({x},{y}) rc={rc}", flush=True)


def find_game_pid(comm: str) -> str:
    try:
        out = subprocess.check_output(["pgrep", "-x", comm], text=True, stderr=subprocess.DEVNULL)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return lines[0] if lines else ""
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prefix", default="qa")
    ap.add_argument("--exe", default=str(Path.home() / "Games/Slot.or.Not/game/son.exe"))
    ap.add_argument("--title", default="Slot or Not")
    ap.add_argument("--host-icd", default="auto")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--perf-sec", type=int, default=12)
    ap.add_argument("--profile", type=int, default=2, help="VULKEND_PROFILE level")
    ap.add_argument("--exec-debug", action="store_true", help="Enable PANTHOR_EXEC_DEBUG=1")
    ap.add_argument("--input-mode", choices=("sendevent", "xtest"), default="sendevent",
                    help="X11 input mode: sendevent avoids stealing focus/pointer")
    ap.add_argument("--spam-space-sec", type=int, default=0,
                    help="After reaching gameplay, press space once per second for N seconds before perf")
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / f"{args.prefix}.log"
    trace_path = args.out_dir / f"{args.prefix}_trace.json"
    perf_path = args.out_dir / f"{args.prefix}.perf.data"
    for p in (log_path, trace_path, perf_path):
        p.unlink(missing_ok=True)

    env = os.environ.copy()
    env.update({
        "VULKEND_UNCAPPED": "1",
        "VULKEND_EXIT_DIAG": "1",
        "VULKEND_HOST_ICD": args.host_icd,
        "VULKEND_PROFILE": str(args.profile),
    })
    if args.exec_debug:
        env["PANTHOR_EXEC_DEBUG"] = "1"
    if args.trace:
        env.update({
            "VULKEND_TRACE_JSON": str(trace_path),
            "VULKEND_TRACE_FLUSH_EVERY_N": "500",
            "VULKEND_TRACE_MAX_EVENTS": "250000",
        })

    t0 = time.monotonic()
    with log_path.open("wb") as logf:
        proc = subprocess.Popen([str(RUN_APP), args.exe], env=env, stdout=logf, stderr=subprocess.STDOUT)

    try:
        print(f"[qa_son] waiting for window '{args.title}'...", flush=True)
        wid = ""
        while time.monotonic() - t0 < 40:
            wid = find_wid(args.title)
            if wid:
                print(f"[qa_son] found wid={wid} at t={time.monotonic()-t0:.1f}s", flush=True)
                break
            time.sleep(1.0)
        if not wid:
            print("[qa_son] ERROR: window did not appear", file=sys.stderr)
            return 1

        # Brief settle after window creation before sending input.
        time.sleep(2.0)
        probe_png = args.out_dir / f"{args.prefix}_probe.png"
        state = "wait_save_select"
        save_select_seen_at = 0.0
        main_menu_snapped = False
        save_select_snapped = False
        gameplay_snapped = False
        deadline = t0 + args.timeout

        while time.monotonic() < deadline:
            wid = find_wid(args.title) or wid
            ok, luma, white_frac, green_frac, sha = capture(wid, probe_png)
            elapsed = time.monotonic() - t0
            if not ok:
                time.sleep(1.0)
                continue

            if state == "wait_save_select":
                if white_frac > 0.35:
                    state = "save_select"
                    save_select_seen_at = time.monotonic()
                    if not save_select_snapped:
                        dst = args.out_dir / f"{args.prefix}_01_save_select.png"
                        dst.write_bytes(probe_png.read_bytes())
                        save_select_snapped = True
                        print(f"[qa_son] t={elapsed:.1f}s REACHED Save Select (luma={luma:.1f} white={white_frac:.2f}) -> {dst}", flush=True)
                elif green_frac > 0.20:
                    state = "main_menu"
                else:
                    tries = getattr(main, "_title_tries", 0)
                    main._title_tries = tries + 1  # type: ignore[attr-defined]
                    if tries % 3 == 0:
                        send_click(wid, 960, 540, hold_ms=80, mode=args.input_mode)
                        time.sleep(0.2)
                    print(f"[qa_son] t={elapsed:.1f}s luma={luma:.1f} white={white_frac:.2f} (title/splash) -> send space", flush=True)
                    send_key(wid, "space", hold_ms=100, mode=args.input_mode)
                    time.sleep(1.0)
                    continue

            if state == "save_select":
                if green_frac > 0.20:
                    state = "main_menu"
                elif white_frac < 0.25 and luma > 40.0:
                    state = "gameplay"
                    time.sleep(2.0)
                    continue
                else:
                    print(f"[qa_son] t={elapsed:.1f}s Save Select (white={white_frac:.2f}) -> Return + click Select (1410,875)", flush=True)
                    send_key(wid, "Return", hold_ms=100, mode=args.input_mode)
                    time.sleep(0.15)
                    send_click(wid, 1410, 875, hold_ms=100, mode=args.input_mode)
                    time.sleep(1.0)
                    continue

            if state == "main_menu":
                if not main_menu_snapped:
                    dst = args.out_dir / f"{args.prefix}_02_main_menu.png"
                    dst.write_bytes(probe_png.read_bytes())
                    main_menu_snapped = True
                    print(f"[qa_son] t={elapsed:.1f}s REACHED Main Menu (green={green_frac:.2f}) -> {dst}", flush=True)
                if green_frac < 0.15:
                    state = "gameplay"
                    print(f"[qa_son] t={elapsed:.1f}s LEFT Main Menu (luma={luma:.1f} green={green_frac:.2f}) -> entering gameplay", flush=True)
                    time.sleep(2.0)
                    continue
                print(f"[qa_son] t={elapsed:.1f}s Main Menu (green={green_frac:.2f}) -> click NEW GAME (360,505) + Return", flush=True)
                send_click(wid, 360, 505, hold_ms=80, mode=args.input_mode)
                time.sleep(0.15)
                send_key(wid, "Return", hold_ms=100, mode=args.input_mode)
                time.sleep(1.0)
                continue

            if state == "gameplay":
                if not gameplay_snapped:
                    dst = args.out_dir / f"{args.prefix}_03_gameplay.png"
                    dst.write_bytes(probe_png.read_bytes())
                    gameplay_snapped = True
                    print(f"[qa_son] t={elapsed:.1f}s CAPTURED gameplay (luma={luma:.1f}, sha={sha[:12]}) -> {dst}", flush=True)
                if args.spam_space_sec > 0:
                    print(f"[qa_son] spamming space once/sec for {args.spam_space_sec}s to advance past cutscene...", flush=True)
                    for i in range(args.spam_space_sec):
                        wid = find_wid(args.title) or wid
                        send_key(wid, "space", hold_ms=100, mode=args.input_mode)
                        if (i + 1) % 10 == 0:
                            snap = args.out_dir / f"{args.prefix}_spam_{i+1:02d}s.png"
                            capture(wid, snap)
                            print(f"[qa_son] t={time.monotonic()-t0:.1f}s spam {i+1}/{args.spam_space_sec}s -> {snap}", flush=True)
                        time.sleep(1.0)
                    dst_after = args.out_dir / f"{args.prefix}_03b_after_spam.png"
                    capture(wid, dst_after)
                    print(f"[qa_son] t={time.monotonic()-t0:.1f}s CAPTURED after spam -> {dst_after}", flush=True)
                if args.perf_sec > 0:
                    gpid = find_game_pid("son.exe") or str(proc.pid)
                    print(f"[qa_son] recording perf on pid={gpid} for {args.perf_sec}s -> {perf_path}", flush=True)
                    subprocess.call([
                        "perf", "record", "-F", "99", "-g", "--call-graph", "dwarf",
                        "-p", gpid, "-o", str(perf_path), "--", "sleep", str(args.perf_sec),
                    ])
                    dst2 = args.out_dir / f"{args.prefix}_04_post_perf.png"
                    capture(wid, dst2)
                    print(f"[qa_son] CAPTURED post-perf -> {dst2}", flush=True)
                break

        print(f"[qa_son] finished in state='{state}' (elapsed={time.monotonic()-t0:.1f}s)", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    print(f"=== LOG ERROR COUNTS ({log_path}) ===")
    log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    for pat in ("BDA_HASH_OVERFLOW", "BDA_RADIX_OVERFLOW", "VULKEND_COMPUTE_FAIL_EARLY", "FAIL_EARLY", "EMU_FAIL_LOUD"):
        print(f"  {pat}: {log_text.count(pat)}")

    if perf_path.exists():
        print("=== PERF REPORT (top 25 self symbols) ===")
        out = subprocess.check_output(
            ["perf", "report", "--stdio", "--no-children", "--no-call-graph", "-i", str(perf_path)],
            text=True, stderr=subprocess.DEVNULL,
        )
        print("\n".join(out.splitlines()[:37]))

    if args.trace and trace_path.exists():
        print(f"=== TRACE ANALYSIS ({trace_path}) ===")
        subprocess.call([sys.executable, str(ANALYZE_TRACE), "--trace", str(trace_path), "--log", str(log_path)])
        subprocess.call([sys.executable, str(INSPECT_TRACE), str(trace_path)])

    return 0 if state == "gameplay" else 2


if __name__ == "__main__":
    raise SystemExit(main())

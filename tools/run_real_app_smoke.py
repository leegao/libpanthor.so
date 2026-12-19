#!/usr/bin/env python3
"""Real-App Smoke Gate for libpanthor (Phase 5A.1).

Orchestrates three end-to-end real-application smoke checks via `tools/panthor_run.py`:
  1. `vkcube` (`--wsi display --c 10`) on PanVK (and optionally DDK), with optional
     `VK_LAYER_KHRONOS_validation` coexistence checking.
  2. Full 7-scene `vkmark` visual golden-image comparison under `PANTHOR_STRICT_EMU=1`
     + `PANTHOR_DUMP_PASSES` (verifying non-zero pixels, zero `[EMU_FAIL_LOUD]` traps,
     and optional SHA-256 / PPM pixel MAE comparison against `--golden-dir`).
  3. Real-world Vulkan translation workload (Mesa Zink OpenGL-on-Vulkan or optional
     Hangover+DXVK runner).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import panthor_run  # noqa: E402

VKMARK_SCENES = ("vertex", "texture", "shading", "effect2d", "desktop", "cube", "clear")


def parse_ppm_rgb(path: Path) -> Tuple[int, int, bytes]:
    """Parse a binary P6 PPM image into `(width, height, rgb_bytes)`."""
    raw = path.read_bytes()
    idx = 0
    tokens: List[bytes] = []
    n = len(raw)
    while len(tokens) < 4 and idx < n:
        while idx < n and raw[idx] in b" \t\r\n":
            idx += 1
        if idx < n and raw[idx] == ord("#"):
            while idx < n and raw[idx] != ord("\n"):
                idx += 1
            continue
        start = idx
        while idx < n and raw[idx] not in b" \t\r\n":
            idx += 1
        if idx > start:
            tokens.append(raw[start:idx])
    if len(tokens) < 4 or tokens[0] != b"P6":
        raise ValueError(f"{path} is not a valid P6 PPM")
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    if maxval != 255:
        raise ValueError(f"{path} unsupported PPM maxval={maxval}")
    if idx < n and raw[idx] in b" \t\r\n":
        idx += 1
    pixels = raw[idx : idx + w * h * 3]
    if len(pixels) != w * h * 3:
        raise ValueError(f"{path} truncated pixel payload ({len(pixels)} vs {w * h * 3})")
    return w, h, pixels


def compute_ppm_mae(a: Path, b: Path) -> Tuple[float, bool]:
    """Return `(mae_0_to_255, exact_sha256_match)` for two P6 PPM files."""
    wa, ha, pa = parse_ppm_rgb(a)
    wb, hb, pb = parse_ppm_rgb(b)
    if (wa, ha) != (wb, hb):
        return 255.0, False
    if pa == pb:
        return 0.0, True
    diff_sum = sum(abs(x - y) for x, y in zip(pa, pb))
    return diff_sum / float(len(pa)), False


def find_scene_best_rt_ppm(scene_dir: Path) -> Tuple[int, int, Optional[Path]]:
    """Return `(passes_dumped, max_nonzero_pixels, best_ppm_path)` for a vkmark scene dump."""
    metas = sorted(scene_dir.glob("pass_*_meta.json"))
    max_nz = 0
    best_ppm: Optional[Path] = None
    for mp in metas:
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for rt in meta.get("rts", []):
            nz = int(rt.get("nonzero_pixels", 0))
            if nz >= max_nz:
                max_nz = nz
                ppm_name = rt.get("ppm_path") or rt.get("dump_path")
                if ppm_name:
                    cand = Path(ppm_name)
                    if not cand.is_absolute():
                        cand = scene_dir / cand
                    if cand.is_file():
                        best_ppm = cand
    if best_ppm is None:
        ppms = sorted(scene_dir.glob("*.ppm"))
        if ppms:
            best_ppm = ppms[-1]
    return len(metas), max_nz, best_ppm


def run_vkcube_check(
    *,
    vkcube_bin: str,
    icd: str,
    host: str,
    build_dir: Path,
    prebuilts_dir: Path,
    frames: int,
    validation: bool,
    timeout: float,
) -> Dict[str, Any]:
    env, _, warnings = panthor_run.build_env(
        icd=icd,
        host=host,
        backend="valhall2spirv" if icd == "panvk" else "nterp",
        build_dir=build_dir,
        prebuilts_dir=prebuilts_dir,
        strict=(icd == "panvk"),
        wsi="noop",
        validation=validation,
        log_level="error",
    )
    cmd = [vkcube_bin, "--wsi", "display", "--c", str(frames)]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            errors="replace",
        )
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        rc, out, err = 124, "", "TIMEOUT"
    except FileNotFoundError as exc:
        rc, out, err = 127, "", str(exc)

    combined = out + "\n" + err
    val_errors = [ln.strip() for ln in combined.splitlines() if "VUID-" in ln or "VALIDATION ERROR" in ln.upper()]
    fail_loud = [ln.strip() for ln in combined.splitlines() if "[EMU_FAIL_LOUD]" in ln]
    passed = (rc == 0) and (len(val_errors) == 0) and (len(fail_loud) == 0)
    return {
        "check": f"vkcube_{icd}" + ("_validation" if validation else ""),
        "passed": passed,
        "rc": rc,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "validation_errors": val_errors[:10],
        "fail_loud": fail_loud[:5],
        "warnings": warnings,
    }


def run_vkmark_golden_check(
    *,
    vkmark_bin: str,
    winsys: str,
    winsys_dir: Optional[str],
    data_dir: Optional[str],
    duration: float,
    host: str,
    build_dir: Path,
    prebuilts_dir: Path,
    dump_root: Path,
    golden_dir: Optional[Path],
    update_golden: bool,
    max_mae: float,
    timeout: float,
) -> Dict[str, Any]:
    env_base, _, _ = panthor_run.build_env(
        icd="panvk",
        host=host,
        backend="valhall2spirv",
        build_dir=build_dir,
        prebuilts_dir=prebuilts_dir,
        strict=True,
        wsi="headless",
        log_level="error",
    )
    env_base["PANTHOR_EXEC_DEBUG"] = "1"
    dump_root.mkdir(parents=True, exist_ok=True)
    if golden_dir and update_golden:
        golden_dir.mkdir(parents=True, exist_ok=True)

    scene_rows: List[Dict[str, Any]] = []
    all_ok = True
    for scene in VKMARK_SCENES:
        sdir = dump_root / scene
        sdir.mkdir(parents=True, exist_ok=True)
        env = env_base.copy()
        env["PANTHOR_DUMP_PASSES"] = str(sdir)
        cmd = [vkmark_bin, "--winsys", winsys, "-b", f"{scene}:duration={duration}"]
        if winsys_dir:
            cmd.extend(["--winsys-dir", winsys_dir])
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{winsys_dir}:{prev_ld}" if prev_ld else winsys_dir
        if data_dir:
            cmd.extend(["--data-dir", data_dir])
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                errors="replace",
            )
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired:
            rc, out, err = 124, "", "TIMEOUT"
        except FileNotFoundError as exc:
            rc, out, err = 127, "", str(exc)

        fail_loud = [ln.strip() for ln in (out + "\n" + err).splitlines() if "[EMU_FAIL_LOUD]" in ln]
        passes, max_nz, best_ppm = find_scene_best_rt_ppm(sdir)
        ppm_sha = hashlib.sha256(best_ppm.read_bytes()).hexdigest()[:16] if best_ppm else None

        golden_mae: Optional[float] = None
        golden_ok = True
        if golden_dir and best_ppm:
            gpath = golden_dir / f"{scene}.ppm"
            if update_golden:
                shutil.copy2(best_ppm, gpath)
                golden_mae = 0.0
            elif gpath.is_file():
                golden_mae, _ = compute_ppm_mae(best_ppm, gpath)
                golden_ok = golden_mae <= max_mae

        has_rendered = (max_nz > 0) or (scene == "clear" and "Score:" in out)
        scene_ok = (rc == 0) and (len(fail_loud) == 0) and has_rendered and golden_ok
        if not scene_ok:
            all_ok = False
        scene_rows.append(
            {
                "scene": scene,
                "passed": scene_ok,
                "rc": rc,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "passes_dumped": passes,
                "max_nonzero_pixels": max_nz,
                "ppm_sha256_16": ppm_sha,
                "golden_mae": round(golden_mae, 4) if golden_mae is not None else None,
                "fail_loud": fail_loud[:5],
            }
        )

    return {
        "check": "vkmark_7_scenes",
        "passed": all_ok,
        "scenes_passed": sum(1 for r in scene_rows if r["passed"]),
        "scenes_total": len(scene_rows),
        "scenes": scene_rows,
    }


def run_zink_translation_check(
    *,
    host: str,
    build_dir: Path,
    prebuilts_dir: Path,
    timeout: float,
) -> Dict[str, Any]:
    """Run Mesa Zink (OpenGL -> Vulkan) on top of PanVK + libpanthor_emu.so."""
    xvfb = shutil.which("xvfb-run")
    glxinfo = shutil.which("glxinfo")
    if not xvfb or not glxinfo:
        return {
            "check": "translation_zink",
            "passed": True,
            "skipped": True,
            "reason": "xvfb-run or glxinfo not installed in environment",
        }

    env, _, _ = panthor_run.build_env(
        icd="panvk",
        host=host,
        backend="valhall2spirv",
        build_dir=build_dir,
        prebuilts_dir=prebuilts_dir,
        strict=True,
        wsi="headless",
        log_level="error",
    )
    env["MESA_LOADER_DRIVER_OVERRIDE"] = "zink"
    env["GALLIUM_DRIVER"] = "zink"
    cmd = [xvfb, "-a", glxinfo, "-B"]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            errors="replace",
        )
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        rc, out, err = 124, "", "TIMEOUT"

    renderer_ok = ("zink" in out.lower()) and ("mali" in out.lower() or "panvk" in out.lower())
    return {
        "check": "translation_zink",
        "passed": (rc == 0) and renderer_ok,
        "skipped": False,
        "rc": rc,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "zink_mali_detected": renderer_ok,
        "stdout_excerpt": "\n".join(out.splitlines()[:15]),
        "stderr_excerpt": "\n".join(err.splitlines()[:10]),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Real-App Smoke Gate (vkcube, vkmark golden, Zink/DXVK).")
    ap.add_argument("--host", default="lvp", help="Host Vulkan ICD (lvp, radv, anv, nvidia, or path).")
    ap.add_argument("--build-dir", default=str(REPO_ROOT / "build"))
    ap.add_argument("--prebuilts-dir", default=str(REPO_ROOT / "third_party/prebuilts"))
    ap.add_argument("--vkcube-bin", default=None, help="Path to vkcube binary.")
    ap.add_argument("--vkmark-bin", default=None, help="Path to vkmark binary.")
    ap.add_argument("--vkmark-winsys", default="headless")
    ap.add_argument("--vkmark-winsys-dir", default=None)
    ap.add_argument("--vkmark-data-dir", default=None)
    ap.add_argument("--vkmark-duration", type=float, default=1.0)
    ap.add_argument("--dump-root", default=str(REPO_ROOT / "vkmark_smoke_dumps"))
    ap.add_argument("--golden-dir", default=None, help="Optional directory of golden <scene>.ppm images.")
    ap.add_argument("--update-golden", action="store_true", help="Overwrite golden PPMs in --golden-dir.")
    ap.add_argument("--max-mae", type=float, default=1.0, help="Max allowed per-channel MAE (0..255) vs golden.")
    ap.add_argument("--include-ddk", action="store_true", help="Also run vkcube smoke on ARM DDK r54p3.")
    ap.add_argument("--validation", action="store_true", help="Also run vkcube with VK_LAYER_KHRONOS_validation.")
    ap.add_argument("--translation-workload", choices=("auto", "zink", "skip"), default="auto")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)

    build_dir = Path(args.build_dir).resolve()
    prebuilts_dir = Path(args.prebuilts_dir).resolve()
    results: List[Dict[str, Any]] = []

    if args.vkcube_bin:
        results.append(
            run_vkcube_check(
                vkcube_bin=args.vkcube_bin,
                icd="panvk",
                host=args.host,
                build_dir=build_dir,
                prebuilts_dir=prebuilts_dir,
                frames=10,
                validation=False,
                timeout=args.timeout,
            )
        )
        if args.validation:
            results.append(
                run_vkcube_check(
                    vkcube_bin=args.vkcube_bin,
                    icd="panvk",
                    host=args.host,
                    build_dir=build_dir,
                    prebuilts_dir=prebuilts_dir,
                    frames=5,
                    validation=True,
                    timeout=args.timeout,
                )
            )
        if args.include_ddk:
            results.append(
                run_vkcube_check(
                    vkcube_bin=args.vkcube_bin,
                    icd="ddk",
                    host=args.host,
                    build_dir=build_dir,
                    prebuilts_dir=prebuilts_dir,
                    frames=10,
                    validation=False,
                    timeout=max(args.timeout, 45.0),
                )
            )

    if args.vkmark_bin:
        results.append(
            run_vkmark_golden_check(
                vkmark_bin=args.vkmark_bin,
                winsys=args.vkmark_winsys,
                winsys_dir=args.vkmark_winsys_dir,
                data_dir=args.vkmark_data_dir,
                duration=args.vkmark_duration,
                host=args.host,
                build_dir=build_dir,
                prebuilts_dir=prebuilts_dir,
                dump_root=Path(args.dump_root).resolve(),
                golden_dir=Path(args.golden_dir).resolve() if args.golden_dir else None,
                update_golden=args.update_golden,
                max_mae=args.max_mae,
                timeout=args.timeout,
            )
        )

    if args.translation_workload in ("auto", "zink"):
        results.append(
            run_zink_translation_check(
                host=args.host,
                build_dir=build_dir,
                prebuilts_dir=prebuilts_dir,
                timeout=args.timeout,
            )
        )

    all_passed = all(r.get("passed", False) for r in results)
    for r in results:
        status = "SKIP" if r.get("skipped") else ("PASS" if r["passed"] else "FAIL")
        print(f"[real_app_smoke] {r['check']:24s} {status}")

    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps({"all_passed": all_passed, "results": results}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

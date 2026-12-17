#!/usr/bin/env python3
"""Scene-by-scene vkmark audit under PANTHOR_STRICT_EMU=1 + PANTHOR_DUMP_PASSES (Phase 0C.2)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SCENES = ["vertex", "texture", "shading", "effect2d", "pulsar", "desktop", "cube", "clear"]


def detect_host_icd(explicit: str | None) -> str:
    if explicit:
        return explicit
    for cand in (
        "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        "/usr/share/vulkan/icd.d/lvp_icd.json",
    ):
        if Path(cand).is_file():
            return cand
    return "/usr/share/vulkan/icd.d/lvp_icd.json"


def main() -> int:
    ap = argparse.ArgumentParser(description="Run all vkmark scenes under PANTHOR_STRICT_EMU=1 + PANTHOR_DUMP_PASSES.")
    ap.add_argument("--vkmark-bin", default="vkmark")
    ap.add_argument("--winsys", default="headless")
    ap.add_argument("--winsys-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--duration", type=float, default=1.0)
    ap.add_argument("--dump-root", required=True)
    ap.add_argument("--build-dir", default=str(REPO_ROOT / "build"))
    ap.add_argument("--prebuilts-dir", default=str(REPO_ROOT / "third_party/prebuilts"))
    ap.add_argument("--host-icd", default=None)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    build_dir = Path(args.build_dir).resolve()
    prebuilts_dir = Path(args.prebuilts_dir).resolve()
    dump_root = Path(args.dump_root).resolve()
    dump_root.mkdir(parents=True, exist_ok=True)

    base_env = os.environ.copy()
    base_env["VK_ICD_FILENAMES"] = str(
        prebuilts_dir / "vulkan_panfrost/headless/panfrost_devenv_icd.x86_64.json"
    )
    base_env["PAN_I_WANT_A_BROKEN_VULKAN_DRIVER"] = "1"
    base_env["PANTHOR_EMU_FW_DIR"] = str(REPO_ROOT / "firmware")
    base_env["LD_PRELOAD"] = str(build_dir / "libpanthor_emu.so")
    base_env["VULKEND_HOST_ICD"] = detect_host_icd(args.host_icd)
    base_env["MALI_EMU_LOG_LEVEL"] = "error"
    base_env["PANTHOR_EXEC_BACKEND"] = "valhall2spirv"
    base_env["PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK"] = "0"
    base_env["PANTHOR_STRICT_EMU"] = "1"
    base_env["PANTHOR_EXEC_DEBUG"] = "1"

    rows = []
    for scene in SCENES:
        sdir = dump_root / scene
        sdir.mkdir(parents=True, exist_ok=True)
        env = base_env.copy()
        env["PANTHOR_DUMP_PASSES"] = str(sdir)
        cmd = [args.vkmark_bin, "--winsys", args.winsys, "-b", f"{scene}:duration={args.duration}"]
        if args.winsys_dir:
            cmd.extend(["--winsys-dir", args.winsys_dir])
        if args.data_dir:
            cmd.extend(["--data-dir", args.data_dir])
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, timeout=args.timeout, errors="replace")
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            rc = -9
            out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        elapsed = round(time.monotonic() - t0, 2)
        fail_loud = [ln.strip() for ln in (err + "\n" + out).splitlines() if "[EMU_FAIL_LOUD]" in ln]
        rejects = [ln.strip() for ln in (err + "\n" + out).splitlines() if "PREPARE_REJECT" in ln or "FAIL_EARLY" in ln]
        metas = sorted(sdir.glob("pass_*_meta.json"))
        max_nz = 0
        for mp in metas:
            try:
                m = json.loads(mp.read_text())
                for rt in m.get("rts", []):
                    max_nz = max(max_nz, int(rt.get("nonzero_pixels", 0)))
            except Exception:
                pass
        row = {
            "scene": scene,
            "rc": rc,
            "elapsed_s": elapsed,
            "passes_dumped": len(metas),
            "max_nonzero_pixels": max_nz,
            "fail_loud": fail_loud[:5],
            "rejects": rejects[:5],
        }
        rows.append(row)
        print(f"scene={scene:10s} rc={rc:4d} passes={len(metas):3d} max_nz={max_nz:7d} fail_loud={len(fail_loud)} ({elapsed:.2f}s)")
        for fl in fail_loud[:2]:
            print(f"    {fl}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""One-command failure reproducer & 4-mode blame-attribution tool (Phase 0B.1).

Runs a failing Vulkan CTS case (--case) or arbitrary Vulkan app (--cmd) across:
  1. valhall2spirv (fallback=0, PANTHOR_STRICT_EMU=1) on host Vulkan ICD
  2. nterp (CPU reference interpreter)
  3. lockstep (PANTHOR_VULKEND_LOCKSTEP=1 + VULKEND_REPRO_DIR)
  4. host_native (direct host Vulkan ICD, bypassing libpanthor_emu + guest ICD)

Prints a single classification verdict:
  [PASS] | [EMU_FAIL_LOUD] | [V2S_VULKEND_BUG] | [SHARED_CSF_OR_AFBC_BUG] |
  [HOST_ICD_BUG] | [ICD_OR_LIFTER_BUG]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent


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


def build_base_env(
    icd: str,
    build_dir: Path,
    prebuilts_dir: Path,
    host_icd: str,
    use_wsi_layer: bool,
) -> dict[str, str]:
    env = os.environ.copy()
    env["VULKEND_HOST_ICD"] = host_icd
    env["MALI_EMU_LOG_LEVEL"] = "error"
    if use_wsi_layer:
        layer_dir = build_dir / "tools/wsi_noop_layer"
        if layer_dir.is_dir():
            env["VK_LAYER_PATH"] = str(layer_dir)
            env["VK_INSTANCE_LAYERS"] = "VK_LAYER_PANTHOR_wsi_noop"
    if icd == "panvk":
        env["VK_ICD_FILENAMES"] = str(
            prebuilts_dir / "vulkan_panfrost/headless/panfrost_devenv_icd.x86_64.json"
        )
        env["PAN_I_WANT_A_BROKEN_VULKAN_DRIVER"] = "1"
        env["PANTHOR_EMU_FW_DIR"] = str(REPO_ROOT / "firmware")
        env["LD_PRELOAD"] = str(build_dir / "libpanthor_emu.so")
        env.pop("MALI_VULKAN_ICD_AUTO_BOOTSTRAP", None)
        env.pop("MALI_VULKAN_ICD_DDK_SO", None)
    elif icd == "ddk_r54p3":
        ddk_dir = prebuilts_dir / "ddk_r54p3_vulkan_icd"
        env["VK_ICD_FILENAMES"] = str(
            ddk_dir / "mali_google_r54p3_icd_kbase_direct.x86_64.json"
        )
        env["LD_PRELOAD"] = str(build_dir / "mali_kbase_ko/libmali_kbase_emu.so")
        env["LD_LIBRARY_PATH"] = f"{ddk_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        env["MALI_VULKAN_ICD_AUTO_BOOTSTRAP"] = "1"
        env["MALI_VULKAN_ICD_DDK_SO"] = str(ddk_dir / "libGLES_mali.so")
    else:
        raise ValueError(f"Unsupported ICD: {icd}")
    return env


def parse_deqp_status(stdout: str, stderr: str, rc: int, timed_out: bool) -> str:
    if timed_out:
        return "TIMEOUT"
    combined = stdout + "\n" + stderr
    if re.search(r"Passed:\s+1/1", combined) or "Result: Pass" in combined:
        return "PASS"
    if re.search(r"Not supported:\s+1/1", combined) or "Result: NotSupported" in combined:
        return "NOT_SUPPORTED"
    if re.search(r"Quality warning:\s+1/1", combined):
        return "PASS"
    if re.search(r"Failed:\s+1/1", combined) or "Result: Fail" in combined:
        return "FAIL"
    if rc < 0 or rc >= 128:
        return f"CRASH(rc={rc})"
    return "PASS" if rc == 0 else f"FAIL(rc={rc})"


def extract_diagnostics(stderr: str, stdout: str) -> dict[str, list[str]]:
    combined = stderr + "\n" + stdout
    fail_loud: list[str] = []
    rejects: list[str] = []
    lockstep: list[str] = []
    for line in combined.splitlines():
        if "[EMU_FAIL_LOUD]" in line:
            fail_loud.append(line.strip())
        elif "PREPARE_REJECT" in line or "VULKEND_GFX_FAIL_EARLY" in line or "VULKEND_COMPUTE_FAIL_EARLY" in line:
            rejects.append(line.strip())
        elif "LOCKSTEP" in line or "lockstep" in line:
            lockstep.append(line.strip())
    return {
        "fail_loud": fail_loud[:20],
        "rejects": rejects[:20],
        "lockstep": lockstep[:20],
    }


def run_mode(
    mode_name: str,
    cmd: list[str],
    env: dict[str, str],
    cwd: Path,
    timeout: float,
    is_deqp: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            errors="replace",
        )
        rc = proc.returncode
        out, err = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -9
        out = (exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        err = (exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
    elapsed = time.monotonic() - t0
    if is_deqp:
        status = parse_deqp_status(out, err, rc, timed_out)
    else:
        if timed_out:
            status = "TIMEOUT"
        elif rc == 0:
            status = "PASS"
        elif rc < 0 or rc >= 128:
            status = f"CRASH(rc={rc})"
        else:
            status = f"FAIL(rc={rc})"
    diags = extract_diagnostics(err, out)
    # In strict mode for non-deqp apps (like vkmark/vkcube), a fail-loud rejection
    # inside a frame may still return rc=0 from the app; treat fail_loud as FAIL.
    if not is_deqp and status == "PASS" and diags["fail_loud"]:
        status = "FAIL(fail_loud)"
    return {
        "mode": mode_name,
        "status": status,
        "rc": rc,
        "elapsed_s": round(elapsed, 3),
        "fail_loud": diags["fail_loud"],
        "rejects": diags["rejects"],
        "lockstep": diags["lockstep"],
        "stderr_tail": err.splitlines()[-8:],
    }


def classify_verdict(results: dict[str, dict[str, Any]]) -> tuple[str, str]:
    v2s = results["v2s_strict"]
    nterp = results["nterp"]
    host = results["host_native"]

    if v2s["status"] == "PASS":
        return "[PASS]", "Passed under valhall2spirv (fallback=0, PANTHOR_STRICT_EMU=1)."
    if v2s["status"] == "NOT_SUPPORTED":
        return "[NOT_SUPPORTED]", "Case reported NotSupported by guest ICD."
    if v2s["fail_loud"]:
        first = v2s["fail_loud"][0]
        return "[EMU_FAIL_LOUD]", f"Strict fail-loud trap triggered: {first}"
    if host["status"] not in ("PASS", "NOT_SUPPORTED"):
        return "[HOST_ICD_BUG]", f"Host native ICD failed ({host['status']}); test or host ICD issue."
    if v2s["status"].startswith("CRASH") and nterp["status"].startswith("CRASH"):
        return "[ICD_OR_LIFTER_BUG]", f"Both v2s and nterp crashed ({v2s['status']})."
    if nterp["status"] == "PASS":
        extra = f" ({v2s['rejects'][0]})" if v2s["rejects"] else ""
        return "[V2S_VULKEND_BUG]", f"nterp PASS vs v2s_strict {v2s['status']}{extra}."
    return (
        "[SHARED_CSF_OR_AFBC_BUG]",
        f"Both nterp ({nterp['status']}) and v2s_strict ({v2s['status']}) failed while host native passed.",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="4-mode Vulkan failure reproducer & blame-attribution CLI.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--case", help="dEQP-VK test case name to triage.")
    grp.add_argument("--cmd", help="Arbitrary Vulkan command string to triage (e.g. vkmark_patched ...).")
    ap.add_argument("--icd", choices=("panvk", "ddk_r54p3"), default="panvk")
    ap.add_argument("--build-dir", default=str(REPO_ROOT / "build"))
    ap.add_argument("--prebuilts-dir", default=str(REPO_ROOT / "third_party/prebuilts"))
    ap.add_argument("--deqp-bin", default=None)
    ap.add_argument("--host-icd", default=None)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--repro-dir", default=None)
    ap.add_argument("--dump-passes", default=None, help="Optional dir for PANTHOR_DUMP_PASSES on v2s_strict.")
    ap.add_argument("--wsi-layer", action="store_true", help="Enable VK_LAYER_PANTHOR_wsi_noop.")
    ap.add_argument("--skip-lockstep-on-pass", action="store_true", default=True)
    ap.add_argument("--json", dest="out_json", default=None, help="Write structured JSON report.")
    args = ap.parse_args()

    build_dir = Path(args.build_dir).resolve()
    prebuilts_dir = Path(args.prebuilts_dir).resolve()
    host_icd = detect_host_icd(args.host_icd)

    is_deqp = args.case is not None
    if is_deqp:
        deqp_bin = Path(
            args.deqp_bin
            or (prebuilts_dir / "vkcts/external/vulkancts/modules/vulkan/deqp-vk")
        ).resolve()
        cmd = [
            str(deqp_bin),
            f"--deqp-case={args.case}",
            "--deqp-log-images=disable",
            "--deqp-log-shader-sources=disable",
            "--deqp-surface-type=fbo",
        ]
        cwd = deqp_bin.parent
    else:
        cmd = shlex.split(args.cmd)
        cwd = REPO_ROOT

    repro_dir = Path(args.repro_dir) if args.repro_dir else Path(tempfile.mkdtemp(prefix="vulkend_triage_"))
    repro_dir.mkdir(parents=True, exist_ok=True)

    base_env = build_base_env(args.icd, build_dir, prebuilts_dir, host_icd, args.wsi_layer)

    # Mode 1: valhall2spirv (fallback=0, PANTHOR_STRICT_EMU=1)
    env_v2s = base_env.copy()
    env_v2s["PANTHOR_EXEC_BACKEND"] = "valhall2spirv"
    env_v2s["PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK"] = "0"
    env_v2s["PANTHOR_STRICT_EMU"] = "1"
    env_v2s["PANTHOR_EXEC_DEBUG"] = "1"
    if args.dump_passes:
        env_v2s["PANTHOR_DUMP_PASSES"] = args.dump_passes
    res_v2s = run_mode("v2s_strict", cmd, env_v2s, cwd, args.timeout, is_deqp)

    # Mode 2: nterp (CPU reference interpreter)
    env_nterp = base_env.copy()
    env_nterp["PANTHOR_EXEC_BACKEND"] = "nterp"
    env_nterp.pop("PANTHOR_STRICT_EMU", None)
    res_nterp = run_mode("nterp", cmd, env_nterp, cwd, args.timeout, is_deqp)

    # Mode 3: lockstep (skip if v2s_strict passed and skip_lockstep_on_pass)
    if res_v2s["status"] == "PASS" and args.skip_lockstep_on_pass:
        res_lockstep = {"mode": "lockstep", "status": "SKIPPED(v2s_pass)", "rc": 0, "elapsed_s": 0.0,
                        "fail_loud": [], "rejects": [], "lockstep": [], "stderr_tail": []}
    else:
        env_ls = base_env.copy()
        env_ls["PANTHOR_EXEC_BACKEND"] = "valhall2spirv"
        env_ls["PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK"] = "0"
        env_ls["PANTHOR_VULKEND_LOCKSTEP"] = "1"
        env_ls["VULKEND_REPRO_DIR"] = str(repro_dir)
        env_ls.pop("PANTHOR_STRICT_EMU", None)
        res_lockstep = run_mode("lockstep", cmd, env_ls, cwd, args.timeout, is_deqp)

    # Mode 4: host native Lavapipe (bypassing LD_PRELOAD + guest ICD)
    env_host = os.environ.copy()
    env_host.pop("LD_PRELOAD", None)
    env_host["VK_ICD_FILENAMES"] = host_icd
    if args.wsi_layer:
        layer_dir = build_dir / "tools/wsi_noop_layer"
        if layer_dir.is_dir():
            env_host["VK_LAYER_PATH"] = str(layer_dir)
            env_host["VK_INSTANCE_LAYERS"] = "VK_LAYER_PANTHOR_wsi_noop"
    res_host = run_mode("host_native", cmd, env_host, cwd, args.timeout, is_deqp)

    results = {
        "v2s_strict": res_v2s,
        "nterp": res_nterp,
        "lockstep": res_lockstep,
        "host_native": res_host,
    }
    verdict, reason = classify_verdict(results)

    target = args.case or args.cmd
    print(f"=== TRIAGE VERDICT: {verdict} ===")
    print(f"Target: {target} (icd={args.icd})")
    print(f"Reason: {reason}")
    for name in ("v2s_strict", "nterp", "lockstep", "host_native"):
        r = results[name]
        print(f"  - {name:12s}: {r['status']:18s} ({r['elapsed_s']:.2f}s)")
        for fl in r["fail_loud"][:2]:
            print(f"      {fl}")
        for rj in r["rejects"][:2]:
            print(f"      {rj}")

    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps({"target": target, "icd": args.icd, "verdict": verdict, "reason": reason, "modes": results}, indent=2)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

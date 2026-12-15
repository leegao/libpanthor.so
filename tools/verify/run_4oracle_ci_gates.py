#!/usr/bin/env python3
"""Unified 4-Oracle CI Verification Gate for src/nterp & src/vulkend (WS-5).

Executes and summarizes all four independent verification oracles:
  - Oracle A (Bit-Exact Soft-Float / ARM DDK _mali_*_sf32): test_nterp_softfloat_alu
  - Oracle B (Lavapipe Host Vulkan Lockstep Differential):  test_vulkend_lockstep_diff
                                                            + test_vulkend_graphics_lockstep_diff
  - Oracle C (Z3 Formal SMT Miter & Codegen Drift):         tools/verify/gen_nterp_z3.py --check
                                                            + tools/verify/run_nterp_z3_miter.py
  - Oracle D (Real Mali Hardware Shader Corpus & 639 C_exec): test_valhall_isa_cts
                                                            + tools/audit_valhall_isa_coverage.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def run_step(name: str, cmd: List[str], env: dict[str, str]) -> Tuple[bool, float, str]:
    t0 = time.monotonic()
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    ok = res.returncode == 0
    detail = (res.stdout + "\n" + res.stderr).strip().splitlines()
    summary = detail[-1] if detail else f"rc={res.returncode}"
    return ok, dt, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all 4 nterp/vulkend CI verification oracles.")
    parser.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build")
    parser.add_argument(
        "--vk-icd",
        default=os.environ.get("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"),
        help="Host Vulkan ICD JSON for Oracle B (default: Lavapipe).",
    )
    args = parser.parse_args()

    build = args.build_dir.resolve()
    env = os.environ.copy()
    if args.vk_icd and Path(args.vk_icd).is_file():
        env["VK_ICD_FILENAMES"] = args.vk_icd

    gates: List[Tuple[str, List[str]]] = [
        ("Oracle A (Soft-Float _mali_*_sf32)", [str(build / "src/nterp/test_nterp_softfloat_alu")]),
        ("Oracle B1 (Lavapipe Compute Lockstep)", [str(build / "src/nterp/test_vulkend_lockstep_diff")]),
        ("Oracle B2 (Lavapipe Graphics Lockstep)", [str(build / "src/nterp/test_vulkend_graphics_lockstep_diff")]),
        ("Oracle C1 (Z3 Codegen Drift)", [sys.executable, str(REPO_ROOT / "tools/verify/gen_nterp_z3.py"), "--check"]),
        ("Oracle C2 (Z3 Formal SMT Miter)", [sys.executable, str(REPO_ROOT / "tools/verify/run_nterp_z3_miter.py")]),
        ("Oracle D1 (Real Mali Corpus + 639 C_exec)", [str(build / "src/nterp/test_valhall_isa_cts")]),
        ("Oracle D2 (ISA Coverage Audit Gate)", [sys.executable, str(REPO_ROOT / "tools/audit_valhall_isa_coverage.py")]),
        ("Fuzzer Smoke (Lanes A+B+C + Queue)", [str(build / "tools/fuzzer/test_panthor_fuzzer_smoke")]),
    ]

    all_ok = True
    for label, cmd in gates:
        ok, dt, summary = run_step(label, cmd, env)
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {label:42s} ({dt:.2f}s) :: {summary}")
        if not ok:
            all_ok = False

    print(f"\n4-Oracle CI Gate Summary: {'PASS (8/8)' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

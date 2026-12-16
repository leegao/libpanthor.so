#!/usr/bin/env python3
"""Unified local fuzzing runner for valhall2spirv / vulkend / nterp (Lanes A, B, and C).

Operationalizes:
  - Lane A: native panthor_fuzzer compute/ALU differential fuzzing (vulkend vs nterp)
  - Lane B: native panthor_fuzzer graphics/fragment differential fuzzing
  - Lane C: SPIR-V -> PanVK/DDK -> valhall2spirv -> vulkend/nterp driver (spv_fuzz_driver.py)
  - Corpus regeneration (tools/fuzzer/corpus/master_v2.nvh2) and single-bucket replay.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def build_env(repo: Path) -> dict:
    env = os.environ.copy()
    env.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json")
    env["PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK"] = "0"
    spv_dir = repo / "third_party/prebuilts/spirv-tools"
    if spv_dir.exists():
        env["SPIRV_TOOLS_BIN_DIR"] = str(spv_dir)
        env["PATH"] = f"{spv_dir}:{env.get('PATH', '')}"
    return env


def run_cmd(cmd: list, cwd: Path, env: dict) -> int:
    print(f"[run_local_fuzzer] $ {' '.join(str(c) for c in cmd)}", flush=True)
    return subprocess.call([str(c) for c in cmd], cwd=str(cwd), env=env)


def main() -> int:
    parser = argparse.ArgumentParser(description="Local multi-lane fuzzer runner for libpanthor")
    parser.add_argument("--lane", choices=["a", "b", "c", "all", "replay"], default="a")
    parser.add_argument("--seconds", type=int, default=60, help="Duration per lane in seconds")
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/fuzzer_local"))
    parser.add_argument("--bucket", type=Path, default=None, help="Bucket file for --lane=replay")
    parser.add_argument("--regen-corpus", action="store_true", help="Regenerate master_v2.nvh2 corpus first")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent.parent.parent
    build_dir = (repo / args.build_dir).resolve()
    out_dir = (repo / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = build_env(repo)

    fuzzer_bin = build_dir / "tools/fuzzer/panthor_fuzzer"
    corpus_file = repo / "tools/fuzzer/corpus/master_v2.nvh2"

    if args.regen_corpus:
        corpus_file.parent.mkdir(parents=True, exist_ok=True)
        rc = run_cmd([fuzzer_bin, "--mode=gen-corpus", f"--out={corpus_file}"], repo, env)
        if rc != 0:
            return rc

    if args.lane == "replay":
        if not args.bucket:
            print("[run_local_fuzzer] --bucket is required for --lane=replay", file=sys.stderr)
            return 2
        return run_cmd([fuzzer_bin, "--mode=replay-single", f"--input={args.bucket}"], repo, env)

    rc_total = 0
    if args.lane in ("a", "all"):
        lane_dir = out_dir / "lane_a"
        lane_dir.mkdir(parents=True, exist_ok=True)
        cmd = [fuzzer_bin, "--mode=fuzz", f"--duration={args.seconds}", f"--out-dir={lane_dir}"]
        if corpus_file.exists():
            cmd.append(f"--corpus={corpus_file}")
        rc_total |= run_cmd(cmd, repo, env)

    if args.lane in ("b", "all"):
        lane_dir = out_dir / "lane_b"
        lane_dir.mkdir(parents=True, exist_ok=True)
        cmd = [fuzzer_bin, "--mode=fuzz-gfx", f"--duration={args.seconds}", f"--out-dir={lane_dir}"]
        rc_total |= run_cmd(cmd, repo, env)

    if args.lane in ("c", "all"):
        lane_dir = out_dir / "lane_c"
        lane_dir.mkdir(parents=True, exist_ok=True)
        spv_driver = repo / "tools/fuzzer/py/spv_fuzz_driver.py"
        if spv_driver.exists():
            cmd = [sys.executable, spv_driver, "--stage=graphics", "--ubo-tex",
                   f"--duration={args.seconds}", f"--out-dir={lane_dir}"]
            rc_total |= run_cmd(cmd, repo, env)

    return rc_total


if __name__ == "__main__":
    raise SystemExit(main())

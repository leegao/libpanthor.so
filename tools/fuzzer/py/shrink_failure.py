#!/usr/bin/env python3
"""
Automated SPIR-V failure shrinker using vendored spirv-reduce (Milestone F3.3).

Given a failing SPIR-V binary and a target failure verdict (e.g. V2S_BUG,
ICD_OR_EMU_BUG, TRIPLE_DIVERGE, CRASH), generates a self-contained
interestingness script that invokes `panthor_fuzzer --mode=spv-e2e`, runs
`third_party/prebuilts/spirv-tools/bin/spirv-reduce`, and emits:
  - reduced.spv
  - reduced.spvasm (via spirv-dis)
  - repro.sh       (1-command reproducer)
"""

import argparse
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path


def find_spirv_tool(repo_root: Path, name: str) -> Path:
    vendored = repo_root / "third_party/prebuilts/spirv-tools/bin" / name
    if vendored.is_file():
        return vendored
    found = shutil.which(name)
    if found:
        return Path(found)
    raise FileNotFoundError(f"SPIRV-Tools binary not found: {name}")


def spv_word_count(path: Path) -> int:
    return path.stat().st_size // 4 if path.is_file() else 0


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Shrink a failing SPIR-V shader via spirv-reduce")
    parser.add_argument("--spv", required=True, type=Path, help="Input failing .spv file")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for reduced bundle")
    parser.add_argument("--verdict", default="V2S_BUG", help="Target E2E verdict string to preserve")
    parser.add_argument("--icd", choices=["panvk", "ddk"], default="panvk", help="Guest ICD to reproduce on")
    parser.add_argument("--fuzzer", type=Path, default=None, help="Path to panthor_fuzzer binary")
    parser.add_argument("--step-limit", type=int, default=2000, help="spirv-reduce --step-limit (default: 2000)")
    parser.add_argument("--timeout-ms", type=int, default=8000, help="Per-case timeout in ms")
    parser.add_argument("--extra-env", action="append", default=[],
                        help="Optional KEY=VAL env var to pass to panthor_fuzzer (repeatable)")
    args = parser.parse_args()

    if not args.spv.is_file():
        sys.stderr.write(f"Input SPIR-V not found: {args.spv}\n")
        return 2

    fuzzer = (args.fuzzer or (repo_root / "build/tools/fuzzer/panthor_fuzzer")).resolve()
    if not fuzzer.is_file():
        sys.stderr.write(f"panthor_fuzzer not found: {fuzzer}\n")
        return 2

    spirv_reduce = find_spirv_tool(repo_root, "spirv-reduce")
    spirv_dis = find_spirv_tool(repo_root, "spirv-dis")
    spirv_val = find_spirv_tool(repo_root, "spirv-val")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_copy = out_dir / "original.spv"
    shutil.copy2(args.spv, orig_copy)

    env_exports = []
    for kv in args.extra_env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            env_exports.append(f'export {k}="{v}"')
    env_block = "\n".join(env_exports)

    interesting = out_dir / "interesting.sh"
    interesting.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
SPV="$1"
{env_block}
"{spirv_val}" --target-env vulkan1.1 "$SPV" >/dev/null 2>&1 || exit 1
OUT=$("{fuzzer}" --mode=spv-e2e --spv="$SPV" --icd="{args.icd}" --timeout-ms={args.timeout_ms} 2>&1 || true)
echo "$OUT" | grep -q "verdict={args.verdict}"
""",
        encoding="utf-8",
    )
    interesting.chmod(interesting.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # Verify the original input actually satisfies the interestingness predicate first.
    pre = subprocess.run([str(interesting), str(orig_copy)], capture_output=True, text=True)
    if pre.returncode != 0:
        sys.stderr.write(
            f"Original SPIR-V {args.spv} did not reproduce verdict={args.verdict} on icd={args.icd}\n"
        )
        return 1

    orig_words = spv_word_count(orig_copy)
    reduced_spv = out_dir / "reduced.spv"
    tmp_prefix = out_dir / "reduce_tmp_"
    cmd = [
        str(spirv_reduce),
        f"--step-limit={args.step_limit}",
        f"--temp-file-prefix={tmp_prefix}",
        str(orig_copy),
        "-o", str(reduced_spv),
        "--", str(interesting),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    for tf in out_dir.glob("reduce_tmp_*.spv"):
        tf.unlink(missing_ok=True)
    if not reduced_spv.is_file() or reduced_spv.stat().st_size == 0:
        # If spirv-reduce made 0 steps, fall back to original copy.
        shutil.copy2(orig_copy, reduced_spv)

    reduced_words = spv_word_count(reduced_spv)
    reduced_asm = out_dir / "reduced.spvasm"
    dis_res = subprocess.run([str(spirv_dis), str(reduced_spv), "-o", str(reduced_asm)],
                             capture_output=True, text=True)
    if dis_res.returncode != 0:
        reduced_asm.write_text(f"; spirv-dis failed: {dis_res.stderr}\n", encoding="utf-8")

    repro_sh = out_dir / "repro.sh"
    repro_sh.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
{env_block}
"{fuzzer}" --mode=spv-e2e --spv="{reduced_spv}" --icd="{args.icd}" --timeout-ms={args.timeout_ms}
""",
        encoding="utf-8",
    )
    repro_sh.chmod(repro_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(
        f"Shrunk {orig_words} -> {reduced_words} SPIR-V words "
        f"(verdict={args.verdict}, icd={args.icd}, spirv-reduce rc={res.returncode}): {reduced_spv}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

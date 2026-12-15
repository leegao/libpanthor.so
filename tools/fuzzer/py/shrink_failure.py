#!/usr/bin/env python3
"""
Automated failure shrinker for both SPIR-V (Lane C) and Valhall (Lanes A/B).

Modes:
  - `--mode=spv` (default): invokes vendored `spirv-reduce` against
    `panthor_fuzzer --mode=spv-e2e`, emitting `reduced.spv`, `reduced.spvasm`,
    and `repro.sh`.
  - `--mode=valhall`: delegates to `tools/verify/ddmin.py` (`ddmin` with
    PC-relative BRANCH offset remapping) against `panthor_fuzzer
    --mode=replay-single`, emitting `reduced.bin` and `repro.sh`.
"""

import argparse
import importlib.util
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List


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


def load_ddmin_module(repo_root: Path):
    ddmin_path = repo_root / "tools/verify/ddmin.py"
    spec = importlib.util.spec_from_file_location("panthor_ddmin", ddmin_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {ddmin_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_valhall_shrink(args: argparse.Namespace, repo_root: Path, fuzzer: Path) -> int:
    if args.bin is None or not args.bin.is_file():
        sys.stderr.write("Valhall shrink mode requires --bin=<shader.bin>\n")
        return 2

    raw = args.bin.read_bytes()
    if len(raw) < 8 or (len(raw) % 8) != 0:
        sys.stderr.write(f"Invalid Valhall binary size ({len(raw)} bytes): {args.bin}\n")
        return 2

    words: List[int] = list(struct.unpack(f"<{len(raw) // 8}Q", raw))
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_copy = out_dir / "original.bin"
    shutil.copy2(args.bin, orig_copy)

    env = os.environ.copy()
    env_exports = []
    for kv in args.extra_env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k] = v
            env_exports.append(f'export {k}="{v}"')
    env_block = "\n".join(env_exports)

    state_flag = f'--state="{args.state.resolve()}"' if args.state and args.state.is_file() else ""

    with tempfile.TemporaryDirectory(prefix="vh_ddmin_") as td_str:
        td = Path(td_str)

        def fails_predicate(cand_words: List[int]) -> bool:
            if not cand_words:
                return False
            cand_bin = td / "cand.bin"
            cand_bin.write_bytes(struct.pack(f"<{len(cand_words)}Q", *cand_words))
            cmd = [
                str(fuzzer),
                "--mode=replay-single",
                f"--input={cand_bin}",
                f"--arch={args.arch}",
                f"--stage={args.stage}",
                f"--timeout-ms={args.timeout_ms}",
            ]
            if args.state and args.state.is_file():
                cmd.append(f"--state={args.state.resolve()}")
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if args.match_pattern:
                combined = (res.stdout or "") + "\n" + (res.stderr or "")
                return args.match_pattern in combined
            return res.returncode != 0

        if not fails_predicate(words):
            sys.stderr.write(f"Original Valhall shader {args.bin} did not reproduce failure.\n")
            return 1

        ddmin_mod = load_ddmin_module(repo_root)
        reduced_words, checks = ddmin_mod.ddmin(words, fails_predicate)

    reduced_bin = out_dir / "reduced.bin"
    reduced_bin.write_bytes(struct.pack(f"<{len(reduced_words)}Q", *reduced_words))

    repro_sh = out_dir / "repro.sh"
    repro_sh.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
{env_block}
"{fuzzer}" --mode=replay-single --input="{reduced_bin}" {state_flag} --arch={args.arch} --stage={args.stage} --timeout-ms={args.timeout_ms}
""",
        encoding="utf-8",
    )
    repro_sh.chmod(repro_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(
        f"Shrunk Valhall {len(words)} -> {len(reduced_words)} instructions "
        f"({checks} oracle checks): {reduced_bin}"
    )
    return 0


def run_spv_shrink(args: argparse.Namespace, repo_root: Path, fuzzer: Path) -> int:
    if args.spv is None or not args.spv.is_file():
        sys.stderr.write(f"Input SPIR-V not found: {args.spv}\n")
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

    is_graphics = (args.stage == "graphics")
    if is_graphics and (args.vs is None or not args.vs.is_file()):
        sys.stderr.write(f"Graphics shrink requires --vs=<vert.spv> (got: {args.vs})\n")
        return 2
    vs_copy: Optional[Path] = None
    if is_graphics and args.vs is not None:
        vs_copy = out_dir / "vertex.spv"
        shutil.copy2(args.vs, vs_copy)

    ubo_flag = " --ubo-tex" if (is_graphics and args.ubo_tex) else ""
    if is_graphics and vs_copy is not None:
        fuzzer_inv_interesting = (
            f'"{fuzzer}" --mode=spv-e2e --stage=graphics --spv="{vs_copy}" --fs="$SPV"{ubo_flag} '
            f'--icd="{args.icd}" --timeout-ms={args.timeout_ms}'
        )
        fuzzer_inv_repro = (
            f'"{fuzzer}" --mode=spv-e2e --stage=graphics --spv="{vs_copy}" --fs="{out_dir / "reduced.spv"}"{ubo_flag} '
            f'--icd="{args.icd}" --timeout-ms={args.timeout_ms}'
        )
    else:
        fuzzer_inv_interesting = (
            f'"{fuzzer}" --mode=spv-e2e --spv="$SPV" --icd="{args.icd}" --timeout-ms={args.timeout_ms}'
        )
        fuzzer_inv_repro = (
            f'"{fuzzer}" --mode=spv-e2e --spv="{out_dir / "reduced.spv"}" --icd="{args.icd}" --timeout-ms={args.timeout_ms}'
        )

    interesting = out_dir / "interesting.sh"
    interesting.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
SPV="$1"
{env_block}
"{spirv_val}" --target-env vulkan1.1 "$SPV" >/dev/null 2>&1 || exit 1
OUT=$({fuzzer_inv_interesting} 2>&1 || true)
echo "$OUT" | grep -q "verdict={args.verdict}"
""",
        encoding="utf-8",
    )
    interesting.chmod(interesting.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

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
{fuzzer_inv_repro}
""",
        encoding="utf-8",
    )
    repro_sh.chmod(repro_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(
        f"Shrunk {orig_words} -> {reduced_words} SPIR-V words "
        f"(verdict={args.verdict}, icd={args.icd}, spirv-reduce rc={res.returncode}): {reduced_spv}"
    )
    return 0


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Shrink a failing SPIR-V or Valhall shader")
    parser.add_argument("--mode", choices=["spv", "valhall"], default="spv",
                        help="Shrinking mode: spv (spirv-reduce) or valhall (ddmin)")
    parser.add_argument("--spv", type=Path, default=None, help="Input failing .spv file (--mode=spv; fragment shader when --stage=graphics)")
    parser.add_argument("--vs", type=Path, default=None, help="Paired vertex shader .spv when --mode=spv --stage=graphics")
    parser.add_argument("--ubo-tex", action="store_true", help="Pass --ubo-tex when --mode=spv --stage=graphics")
    parser.add_argument("--bin", type=Path, default=None, help="Input failing Valhall .bin file (--mode=valhall)")
    parser.add_argument("--state", type=Path, default=None, help="Optional initial register state .bin (--mode=valhall)")
    parser.add_argument("--arch", type=int, default=11, help="Valhall arch 9..14 (--mode=valhall)")
    parser.add_argument("--stage", default="compute", help="Shader stage (--mode=valhall)")
    parser.add_argument("--match-pattern", default="", help="Optional stdout/stderr substring to preserve (--mode=valhall)")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for reduced bundle")
    parser.add_argument("--verdict", default="V2S_BUG", help="Target E2E verdict string to preserve (--mode=spv)")
    parser.add_argument("--icd", choices=["panvk", "ddk"], default="panvk", help="Guest ICD to reproduce on (--mode=spv)")
    parser.add_argument("--fuzzer", type=Path, default=None, help="Path to panthor_fuzzer binary")
    parser.add_argument("--step-limit", type=int, default=2000, help="spirv-reduce --step-limit (default: 2000)")
    parser.add_argument("--timeout-ms", type=int, default=8000, help="Per-case timeout in ms")
    parser.add_argument("--extra-env", action="append", default=[],
                        help="Optional KEY=VAL env var to pass to panthor_fuzzer (repeatable)")
    args = parser.parse_args()

    fuzzer = (args.fuzzer or (repo_root / "build/tools/fuzzer/panthor_fuzzer")).resolve()
    if not fuzzer.is_file():
        sys.stderr.write(f"panthor_fuzzer not found at {fuzzer}\n")
        return 2

    if args.mode == "valhall":
        return run_valhall_shrink(args, repo_root, fuzzer)
    return run_spv_shrink(args, repo_root, fuzzer)


if __name__ == "__main__":
    sys.exit(main())

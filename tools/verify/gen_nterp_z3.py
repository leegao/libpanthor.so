#!/usr/bin/env python3
"""
Single-source Z3 & bit-exact miter code generator for src/nterp (Task N7 / DES-2).

Delegates to tools/nterp_dsl.py so that C++20 evaluation (nterp_eval_gen.{h,cpp})
and Python Z3/BV32 verification (nterp_z3_gen.py) are emitted from the exact same
validated Layer-2 operational IR AST in specs/valhall_v9_v14/semantics_v9_v14.json.

Usage:
  python3 tools/verify/gen_nterp_z3.py          # regenerate
  python3 tools/verify/gen_nterp_z3.py --check  # verify zero drift (CI gate)
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import nterp_dsl  # noqa: E402

OUT_PATH = nterp_dsl.GEN_Z3_PATH


def generate_source() -> str:
    ast_list, overlay = nterp_dsl.load_dsl_ast()
    return nterp_dsl.emit_z3_python(ast_list, overlay)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate single-source Z3 miter tables from Valhall v9-v14 Layer-2 DSL specs."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated file matches specs with 0 drift.",
    )
    args = parser.parse_args()

    content = generate_source()
    if args.check:
        if not OUT_PATH.exists():
            print(f"[FAIL] Missing generated file: {OUT_PATH}", file=sys.stderr)
            return 1
        existing = OUT_PATH.read_text(encoding="utf-8")
        if existing != content:
            print(
                f"[FAIL] Drift detected in {OUT_PATH}; run tools/verify/gen_nterp_z3.py",
                file=sys.stderr,
            )
            return 1
        print(f"[PASS] {OUT_PATH.relative_to(REPO_ROOT)} is up-to-date (0 drift).")
        return 0

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(content, encoding="utf-8")
    print(f"[OK] Generated {OUT_PATH.relative_to(REPO_ROOT)} ({len(content)} bytes).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

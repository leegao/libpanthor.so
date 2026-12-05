#!/usr/bin/env python3
"""Self-test for tools/diff_equiv_traces.py (mali_equiv + basedpan VA alpha-renaming)."""

import os
import subprocess
import sys
import tempfile

TOOL = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools", "diff_equiv_traces.py"))


def run_tool(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, TOOL, *args],
        capture_output=True,
        text=True,
        check=False,
    )


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        # 1. Identical mali_equiv traces (with shifted SRDT VA in SHADER_EXEC) -> PASS
        a = os.path.join(td, "a.jsonl")
        b = os.path.join(td, "b.jsonl")
        with open(a, "w") as f:
            f.write('{"seq":1,"kind":"HW_INIT","as":0,"arg0":2818637824,"arg1":10288,"arg2":15,"arg3":255}\n')
            f.write('{"seq":2,"kind":"SHADER_EXEC","as":1,"arg0":32,"arg1":268435456,"arg2":64,"arg3":1}\n')
        with open(b, "w") as f:
            f.write('{"seq":1,"kind":"HW_INIT","as":0,"arg0":2818637824,"arg1":10288,"arg2":15,"arg3":255}\n')
            f.write('{"seq":2,"kind":"SHADER_EXEC","as":1,"arg0":32,"arg1":536870912,"arg2":64,"arg3":1}\n')
        res = run_tool(a, b)
        assert res.returncode == 0, f"expected pass: {res.stdout} {res.stderr}"

        # 2. basedpan VA alpha-renaming (BO 1 shifted by +0x10000000) -> PASS
        bp_a = os.path.join(td, "bp_a.jsonl")
        bp_b = os.path.join(td, "bp_b.jsonl")
        with open(bp_a, "w") as f:
            f.write('{"event":"va_bind","logical_bo_id":1,"gpu_va":"0x10000000","size_bytes":65536}\n')
            f.write('{"event":"dispatch","wg_x":8,"wg_y":4,"wg_z":1,"srdt_va":"0x10000400"}\n')
        with open(bp_b, "w") as f:
            f.write('{"event":"va_bind","logical_bo_id":1,"gpu_va":"0x20000000","size_bytes":65536}\n')
            f.write('{"event":"dispatch","wg_x":8,"wg_y":4,"wg_z":1,"srdt_va":"0x20000400"}\n')
        res = run_tool(bp_a, bp_b)
        assert res.returncode == 0, f"expected basedpan pass: {res.stdout} {res.stderr}"

        # 3. Divergent basedpan SRDT offset -> FAIL (exit code 1)
        bp_bad = os.path.join(td, "bp_bad.jsonl")
        with open(bp_bad, "w") as f:
            f.write('{"event":"va_bind","logical_bo_id":1,"gpu_va":"0x20000000","size_bytes":65536}\n')
            f.write('{"event":"dispatch","wg_x":8,"wg_y":4,"wg_z":1,"srdt_va":"0x20000800"}\n')
        res = run_tool(bp_a, bp_bad)
        assert res.returncode == 1, f"expected divergence failure, got {res.returncode}"

    print("test_diff_equiv_traces: PASS (mali_equiv + basedpan VA alpha-renaming + divergence check)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

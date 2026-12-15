#!/usr/bin/env python3
"""
639-Spec Gap Filler wrapper (Milestone F2.3).

Invokes `panthor_fuzzer --mode=fill-specs` to synthesize minimal legal Valhall
probes for every 0-hit spec ID in 0..638 and merge them into an NVHC v2 corpus.
"""

import argparse
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Fill missing Valhall 0..638 spec IDs into an NVHC v2 corpus")
    parser.add_argument("--fuzzer", default="build/tools/fuzzer/panthor_fuzzer")
    parser.add_argument("--corpus", default="", help="Optional input NVHC v1/v2 corpus")
    parser.add_argument("--out", required=True, help="Output NVHC v2 corpus path")
    args = parser.parse_args()

    cmd = [args.fuzzer, "--mode=fill-specs", f"--out={args.out}"]
    if args.corpus:
        cmd.append(f"--corpus={args.corpus}")
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())

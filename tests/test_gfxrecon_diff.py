#!/usr/bin/env python3
"""Unit tests for tools/debugging/gfxrecon_diff.py (O2 structured diagnostics summary)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "debugging"))

import gfxrecon_diff  # noqa: E402


class TestGfxreconDiffSummary(unittest.TestCase):
    def test_summarize_replay_log_counts_and_dedups(self) -> None:
        lines = [
            "[EMU_FAIL_LOUD] [BDA_FAULT] stage=batch as=1 count=141 first_va=0x7fffc0e21000 pc=0x68 access=1 type=1 guest_mapped=1 perms=0x3 bda_probed=0 radix_gen=175 cached_radix_gen=0 persist_radix_gen=0 shader_hash=0xcb7f3418a9238e29",
            "[EMU_FAIL_LOUD] [BDA_FAULT] stage=batch as=1 count=141 first_va=0x7fffc0e21000 pc=0x68 access=1 type=1 guest_mapped=1 perms=0x3 bda_probed=0 radix_gen=175 cached_radix_gen=0 persist_radix_gen=0 shader_hash=0xcb7f3418a9238e29",
            "[EMU_FAIL_LOUD] [BDA_FAULT] stage=graphics as=0 count=1814400 first_va=0x0 pc=0x10 access=1 type=1 guest_mapped=0 perms=0x0 bda_probed=0 radix_gen=42 cached_radix_gen=0 persist_radix_gen=0 shader_hash=0xc3f10891c9b06fd9",
            "[vulkend] COMPUTE_REJECT shader=0x80000000b000 rc=-1",
            "[vulkend] COMPUTE_REJECT shader=0x80000000b000 rc=-1",
            "[nterp_csf_bridge] VULKEND_GFX_LOCKSTEP DIFF fbd=0x100 max_delta=12",
            "[vulkend:lockstep] VULKEND_LOCKSTEP DIFF shader=0x85814d73e6ebf099 max_delta=73",
            "[vulkend:lockstep] LOCKSTEP DIFF shader=0x1234 max_delta=4",
        ]
        summary = gfxrecon_diff.summarize_replay_log(lines)
        self.assertEqual(summary["bda_fault_count"], 3)
        self.assertEqual(summary["compute_reject_count"], 2)
        self.assertEqual(summary["gfx_lockstep_diffs"], 1)
        self.assertEqual(summary["comp_lockstep_diffs"], 2)
        self.assertEqual(len(summary["distinct_bda_faults"]), 2)

    def test_summarize_log_cli_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "replay.log"
            log_path.write_text(
                "[EMU_FAIL_LOUD] [BDA_FAULT] stage=graphics as=0 count=1 first_va=0x0 pc=0x10\n"
                "[vulkend] COMPUTE_REJECT rc=-1\n"
                "[nterp_csf_bridge] VULKEND_GFX_LOCKSTEP DIFF fbd=0x1 max_delta=3\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / "debugging" / "gfxrecon_diff.py"),
                 "summarize-log", "--log", str(log_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("### Runtime Diagnostics Summary", proc.stdout)
            self.assertIn("| `bda_fault_count` | `1` |", proc.stdout)
            self.assertIn("| `compute_reject_count` | `1` |", proc.stdout)
            self.assertIn("| `gfx_lockstep_diffs` | `1` |", proc.stdout)
            self.assertIn("| `comp_lockstep_diffs` | `0` |", proc.stdout)
            self.assertIn("Distinct [BDA_FAULT] signatures (1)", proc.stdout)


if __name__ == "__main__":
    unittest.main()

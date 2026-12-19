#!/usr/bin/env python3
"""Unit and integration tests for Phase 5 tooling:
  - tools/panthor_run.py (5B.2 + 5B.1 layer ordering)
  - tools/run_vk_cts_discovery.py (5A.1 flake retry + triage candidate selection)
  - tools/run_real_app_smoke.py (5A.1 PPM golden comparison)
  - .github/workflows/{pr_gate,vk_cts_nightly,sanitizer_nightly}.yml structure
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import panthor_run  # noqa: E402
import run_real_app_smoke  # noqa: E402
import run_vk_cts_discovery  # noqa: E402


class TestPanthorRun(unittest.TestCase):
    def setUp(self) -> None:
        self.build_dir = REPO_ROOT / "build"
        self.prebuilts_dir = REPO_ROOT / "third_party/prebuilts"

    def test_panvk_strict_lockstep_arch_env(self) -> None:
        env, delta, _ = panthor_run.build_env(
            icd="panvk",
            host="lvp",
            backend="valhall2spirv",
            build_dir=self.build_dir,
            prebuilts_dir=self.prebuilts_dir,
            arch="g720",
            strict=True,
            lockstep=True,
            profile=2,
            log_level="warn",
            base_env={},
        )
        self.assertEqual(delta["PANTHOR_EXEC_BACKEND"], "valhall2spirv")
        self.assertEqual(delta["PANTHOR_GPU_ARCH"], "g720")
        self.assertEqual(delta["PANTHOR_STRICT_EMU"], "1")
        self.assertEqual(delta["PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK"], "0")
        self.assertEqual(delta["PANTHOR_VULKEND_LOCKSTEP"], "1")
        self.assertEqual(delta["VULKEND_PROFILE"], "2")
        self.assertEqual(delta["MALI_EMU_LOG_LEVEL"], "warn")
        self.assertEqual(delta["MESA_LOG_LEVEL"], "warn")
        self.assertTrue(delta["LD_PRELOAD"].endswith("libpanthor_emu.so"))
        self.assertIn("panfrost_devenv_icd.x86_64.json", delta["VK_ICD_FILENAMES"])
        self.assertNotIn("MALI_VULKAN_ICD_AUTO_BOOTSTRAP", env)

    def test_ddk_env_and_aliases(self) -> None:
        env, delta, _ = panthor_run.build_env(
            icd="ddk",
            host="/custom/host_icd.json",
            backend="nterp",
            build_dir=self.build_dir,
            prebuilts_dir=self.prebuilts_dir,
            base_env={"LD_LIBRARY_PATH": "/existing/lib"},
        )
        self.assertEqual(delta["VULKEND_HOST_ICD"], "/custom/host_icd.json")
        self.assertEqual(delta["MALI_VULKAN_ICD_AUTO_BOOTSTRAP"], "1")
        self.assertTrue(delta["MALI_VULKAN_ICD_DDK_SO"].endswith("libGLES_mali.so"))
        self.assertTrue(delta["LD_PRELOAD"].endswith("libmali_kbase_emu.so"))
        self.assertIn("/existing/lib", env["LD_LIBRARY_PATH"])

    def test_layer_ordering_invariant_for_validation_and_renderdoc(self) -> None:
        _, delta, _ = panthor_run.build_env(
            icd="panvk",
            host="lvp",
            backend="valhall2spirv",
            build_dir=self.build_dir,
            prebuilts_dir=self.prebuilts_dir,
            wsi="noop",
            validation=True,
            renderdoc=True,
            extra_layers=("VK_LAYER_MESA_overlay",),
            base_env={},
        )
        layers = delta["VK_INSTANCE_LAYERS"].split(":")
        self.assertEqual(
            layers,
            [
                "VK_LAYER_KHRONOS_validation",
                "VK_LAYER_RENDERDOC_Capture",
                "VK_LAYER_MESA_overlay",
                "VK_LAYER_PANTHOR_wsi_noop",
            ],
        )
        self.assertEqual(delta["ENABLE_VULKAN_RENDERDOC_CAPTURE"], "1")
        self.assertIn("tools/wsi_noop_layer", delta["VK_LAYER_PATH"])

    def test_invalid_icd_or_arch_raises(self) -> None:
        with self.assertRaises(ValueError):
            panthor_run.build_env(
                icd="unknown_icd",
                host="lvp",
                backend="valhall2spirv",
                build_dir=self.build_dir,
                prebuilts_dir=self.prebuilts_dir,
                base_env={},
            )
        with self.assertRaises(ValueError):
            panthor_run.build_env(
                icd="panvk",
                host="lvp",
                backend="valhall2spirv",
                build_dir=self.build_dir,
                prebuilts_dir=self.prebuilts_dir,
                arch="v99",
                base_env={},
            )

    def test_cli_dry_run_and_repro_on_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repro_dir = Path(tmp) / "repro_bundle"
            # Run dry-run
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools/panthor_run.py"),
                    "--icd",
                    "panvk",
                    "--strict",
                    "--dry-run",
                    "--",
                    "echo",
                    "hello",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            self.assertIn("export PANTHOR_STRICT_EMU=1", proc.stdout)
            self.assertIn("exec echo hello", proc.stdout)

            # Run a failing command with --repro-on-fail (using a nonexistent preload cleared via env -u)
            rc = panthor_run.main(
                [
                    "--icd",
                    "panvk",
                    "--strict",
                    "--repro-on-fail",
                    str(repro_dir),
                    "--",
                    "/usr/bin/env",
                    "-u",
                    "LD_PRELOAD",
                    sys.executable,
                    "-c",
                    "import sys; print('boom-out'); print('boom-err', file=sys.stderr); sys.exit(7)",
                    "--deqp-case=dEQP-VK.api.smoke.triangle",
                ]
            )
            self.assertEqual(rc, 7)
            self.assertTrue((repro_dir / "repro.sh").is_file())
            self.assertTrue(os.access(repro_dir / "repro.sh", os.X_OK))
            meta = json.loads((repro_dir / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["returncode"], 7)
            self.assertEqual(meta["deqp_case"], "dEQP-VK.api.smoke.triangle")
            self.assertIn("triage_failure.py", meta["triage_hint"])
            self.assertIn("boom-out", (repro_dir / "stdout.log").read_text(encoding="utf-8"))
            self.assertIn("boom-err", (repro_dir / "stderr.log").read_text(encoding="utf-8"))


class TestDiscoveryFlakesAndTriage(unittest.TestCase):
    def test_flake_retry_recovers_transient_failure(self) -> None:
        rows = [
            {"subsystem": "draw", "case": "dEQP-VK.draw.a", "status": "PASS", "sig": ""},
            {"subsystem": "draw", "case": "dEQP-VK.draw.flaky", "status": "TIMEOUT", "sig": "[TIMEOUT]"},
            {"subsystem": "draw", "case": "dEQP-VK.draw.hard_fail", "status": "FAIL", "sig": "[BDA_FAULT]"},
        ]

        def fake_runner(sub, cases, _deqp, _env, _to, _wd, _bid):
            c = cases[0]
            if c == "dEQP-VK.draw.flaky":
                return [{"subsystem": sub, "case": c, "status": "PASS", "sig": ""}]
            return [{"subsystem": sub, "case": c, "status": "FAIL", "sig": "[BDA_FAULT]"}]

        with tempfile.TemporaryDirectory() as tmp:
            updated, flaky = run_vk_cts_discovery.retry_non_passing_cases(
                rows,
                retries=1,
                deqp_bin=Path("/bin/true"),
                env={},
                retry_timeout=5.0,
                work_dir=Path(tmp),
                runner=fake_runner,
            )
        self.assertEqual(len(flaky), 1)
        self.assertEqual(flaky[0]["case"], "dEQP-VK.draw.flaky")
        self.assertEqual(updated[1]["status"], "PASS")
        self.assertTrue(updated[1]["flaky"])
        self.assertEqual(updated[2]["status"], "FAIL")
        self.assertFalse(updated[2]["flaky"])

    def test_triage_selection_prioritizes_distinct_signatures(self) -> None:
        rows = [
            {"subsystem": "a", "case": "c1", "status": "FAIL", "sig": "sigA"},
            {"subsystem": "a", "case": "c2", "status": "FAIL", "sig": "sigA"},
            {"subsystem": "b", "case": "c3", "status": "FAIL", "sig": "sigB"},
            {"subsystem": "c", "case": "c4", "status": "TIMEOUT", "sig": "sigC"},
        ]
        chosen = run_vk_cts_discovery.select_triage_candidates(rows, max_triage=3)
        self.assertEqual([r["case"] for r in chosen], ["c1", "c3", "c4"])


class TestRealAppSmokePPM(unittest.TestCase):
    def test_ppm_mae_exact_and_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.ppm"
            p2 = Path(tmp) / "b.ppm"
            p3 = Path(tmp) / "c.ppm"
            header = b"P6\n2 1\n255\n"
            p1.write_bytes(header + bytes([10, 20, 30, 40, 50, 60]))
            p2.write_bytes(header + bytes([10, 20, 30, 40, 50, 60]))
            p3.write_bytes(header + bytes([16, 20, 30, 40, 50, 60]))

            mae_eq, exact_eq = run_real_app_smoke.compute_ppm_mae(p1, p2)
            self.assertEqual(mae_eq, 0.0)
            self.assertTrue(exact_eq)

            mae_diff, exact_diff = run_real_app_smoke.compute_ppm_mae(p1, p3)
            self.assertAlmostEqual(mae_diff, 1.0, places=5)
            self.assertFalse(exact_diff)


class TestCIWorkflowsPresent(unittest.TestCase):
    def test_tiered_workflows_exist_and_reference_tools(self) -> None:
        wf_dir = REPO_ROOT / ".github/workflows"
        pr_gate = (wf_dir / "pr_gate.yml").read_text(encoding="utf-8")
        nightly = (wf_dir / "vk_cts_nightly.yml").read_text(encoding="utf-8")
        sanitizer = (wf_dir / "sanitizer_nightly.yml").read_text(encoding="utf-8")

        self.assertIn("audit_valhall_isa_coverage.py", pr_gate)
        self.assertIn("run_nterp_z3_miter.py", pr_gate)
        self.assertIn("audit_preload_parity.py", pr_gate)
        self.assertIn("PANTHOR_STRICT_EMU: '1'", pr_gate)

        self.assertIn("default: '650'", nightly)
        self.assertIn("--retry-flakes", nightly)
        self.assertIn("--triage-on-fail", nightly)
        self.assertIn("run_real_app_smoke.py", nightly)
        self.assertIn("vulkan-validationlayers", nightly)

        self.assertIn("-fsanitize=address,undefined", sanitizer)
        self.assertIn("build-asan", sanitizer)
        self.assertIn("ASAN_OPTIONS", sanitizer)
        self.assertIn("UBSAN_OPTIONS", sanitizer)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Freeze-proof headless Vulkan CTS runner for PanVK (panthor_ko) and ARM DDK r54p3 (mali_kbase_ko).

Runs each dEQP-VK test case in an isolated process group with a hard wall-clock
timeout and SIGKILL cleanup (os.killpg) so stalled tests can never freeze the runner.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_CASES: List[str] = [
    # 1. Info & Device Enumeration
    "dEQP-VK.info.build",
    "dEQP-VK.info.device",
    "dEQP-VK.info.device_extensions",
    "dEQP-VK.info.device_memory_properties",
    "dEQP-VK.info.device_mandatory_features",
    # 2. API Smoke (Graphics, Compute, Shaders, Samplers)
    "dEQP-VK.api.smoke.create_sampler",
    "dEQP-VK.api.smoke.create_shader",
    "dEQP-VK.api.smoke.triangle",
    "dEQP-VK.api.smoke.asm_triangle",
    "dEQP-VK.api.smoke.compute",
    # 3. Device Init & Priorities
    "dEQP-VK.api.device_init.create_device_features2.basic",
    "dEQP-VK.api.device_init.create_device_global_priority.basic",
    "dEQP-VK.api.device_init.create_device_global_priority_query.basic",
    # 4. Object Management
    "dEQP-VK.api.object_management.single.buffer_storage_small",
    "dEQP-VK.api.object_management.single.buffer_storage_large",
    "dEQP-VK.api.object_management.single.buffer_uniform_small",
    "dEQP-VK.api.object_management.single.buffer_view_storage_r8g8b8a8_unorm",
    # 5. Memory Allocation & Mapping
    "dEQP-VK.memory.allocation.basic.size_128.forward.count_1",
    "dEQP-VK.memory.allocation.basic.size_128.forward.count_100",
    "dEQP-VK.memory.allocation.basic.size_128.mixed.count_1",
    "dEQP-VK.memory.mapping.dedicated_alloc.buffer.full.1048577.flush",
    "dEQP-VK.memory.mapping.dedicated_alloc.buffer.full.1048577.invalidate",
    "dEQP-VK.memory.mapping.dedicated_alloc.buffer.full.1048577.remap",
    # 6. Synchronization Smoke
    "dEQP-VK.synchronization.smoke.fences",
    "dEQP-VK.synchronization.smoke.binary_semaphores",
    "dEQP-VK.synchronization.smoke.compute",
    # 7. Synchronization Basic Fences
    "dEQP-VK.synchronization.basic.fence.empty_submit",
    "dEQP-VK.synchronization.basic.fence.one",
    "dEQP-VK.synchronization.basic.fence.multi",
    "dEQP-VK.synchronization.basic.fence.multi_waitall_false",
    "dEQP-VK.synchronization.basic.fence.multiple_signaled",
    # 8. Synchronization Basic Binary Semaphores
    "dEQP-VK.synchronization.basic.binary_semaphore.one_queue",
    "dEQP-VK.synchronization.basic.binary_semaphore.chain",
    "dEQP-VK.synchronization.basic.binary_semaphore.multi_queue",
    # 9. Synchronization Basic Timeline Semaphores
    "dEQP-VK.synchronization.basic.timeline_semaphore.one_queue",
    "dEQP-VK.synchronization.basic.timeline_semaphore.chain",
    "dEQP-VK.synchronization.basic.timeline_semaphore.two_threads",
    "dEQP-VK.synchronization.basic.timeline_semaphore.wait_for_all_current_value",
    # 10. External Memory / Fence / Semaphore (DMA-BUF & sync_file)
    "dEQP-VK.api.external.memory.opaque_fd.dedicated.buffer.info",
    "dEQP-VK.api.external.memory.opaque_fd.dedicated.buffer.bind_export_import_bind",
    "dEQP-VK.api.external.fence.sync_fd.dup_temporary",
    "dEQP-VK.api.external.fence.sync_fd.export_multiple_times_temporary",
    "dEQP-VK.api.external.semaphore.sync_fd.dup_temporary",
    "dEQP-VK.api.external.semaphore.opaque_fd.dup2_permanent",
    # 11. Copy & Blit
    "dEQP-VK.api.copy_and_blit.core.buffer_to_buffer.partial",
    "dEQP-VK.api.copy_and_blit.core.buffer_to_buffer.regions",
    # 12. Compute Pipeline
    "dEQP-VK.compute.pipeline.basic.atomic_barrier_sum_small",
    "dEQP-VK.compute.pipeline.basic.concurrent_compute",
    # 13. Graphics Draw & Renderpass (Tiler Heap)
    "dEQP-VK.draw.renderpass.simple_draw.simple_draw_triangle_list",
    "dEQP-VK.draw.renderpass.simple_draw.simple_draw_instanced_triangle_list",
    # 14. Query Pool & Headless WSI
    "dEQP-VK.query_pool.occlusion_query.basic_precise",
    "dEQP-VK.wsi.headless.colorspace.basic",
    "dEQP-VK.wsi.headless.colorspace.extensions",
    # 15. Wave-2 Extended Coverage (sync2, external opaque_fd dup2/dup3, stress, command buffers)
    "dEQP-VK.api.external.semaphore.opaque_fd.dup2_temporary",
    "dEQP-VK.api.external.semaphore.opaque_fd.dup3_permanent",
    "dEQP-VK.api.external.fence.opaque_fd.dup2_permanent",
    "dEQP-VK.api.external.fence.opaque_fd.dup3_permanent",
    "dEQP-VK.api.external.fence.sync_fd.dup2_temporary",
    "dEQP-VK.api.external.semaphore.sync_fd.dup2_temporary",
    "dEQP-VK.synchronization2.smoke.binary_semaphores",
    "dEQP-VK.synchronization2.basic.binary_semaphore.chain",
    "dEQP-VK.synchronization2.basic.timeline_semaphore.one_queue",
    "dEQP-VK.synchronization2.basic.timeline_semaphore.chain",
    "dEQP-VK.memory.allocation.basic.size_128.forward.count_1000",
    "dEQP-VK.api.command_buffers.allocate_many_primary",
    "dEQP-VK.api.device_init.create_device_queue2.basic",
    # 16. Wave-3 Extended Coverage (sparse_resources, sync2 multi-queue, external opaque_fd images, memory random stress)
    "dEQP-VK.sparse_resources.buffer.index_buffer.device_group_sparse_binding",
    "dEQP-VK.sparse_resources.buffer.index_buffer.device_group_sparse_residency",
    "dEQP-VK.sparse_resources.image_sparse_residency.2d.a8_unorm.512_256_1",
    "dEQP-VK.sparse_resources.shader_intrinsics.2d_array_sparse_fetch.b10x6g10x6r10x6g10x6_422_unorm_4pack16.128_128_8",
    "dEQP-VK.synchronization2.basic.binary_semaphore.multi_queue",
    "dEQP-VK.synchronization2.basic.binary_semaphore.multi_queue_typed",
    "dEQP-VK.synchronization2.basic.timeline_semaphore.multi_queue",
    "dEQP-VK.synchronization2.op.multi_queue.binary_semaphore.write_blit_image_read_blit_image.image_128_r32_uint_concurrent",
    "dEQP-VK.api.external.memory.opaque_fd.dedicated.image.info",
    "dEQP-VK.api.external.memory.opaque_fd.dedicated.image.bind_export_import_bind",
    "dEQP-VK.api.external.memory.opaque_fd.dedicated.image.export_bind_import_bind",
    "dEQP-VK.api.external.memory.opaque_fd.suballocated.image.info",
    "dEQP-VK.api.external.memory.opaque_fd.suballocated.image.bind_export_import_bind",
    "dEQP-VK.api.external.memory.opaque_fd.suballocated.image.export_bind_import_bind",
    "dEQP-VK.memory.allocation.random.0",
    "dEQP-VK.memory.allocation.random.1",
    "dEQP-VK.memory.allocation.random.10",
    "dEQP-VK.memory.allocation.random.11",
]


def build_icd_env(
    icd: str,
    repo_root: Path,
    session_root: Path,
    log_level: str,
) -> Dict[str, str]:
    env = os.environ.copy()
    env["MALI_EMU_LOG_LEVEL"] = log_level
    if icd == "panvk":
        env["VK_ICD_FILENAMES"] = str(session_root / "artifacts/tools/panfrost_headless_local_icd.json")
        env["PAN_I_WANT_A_BROKEN_VULKAN_DRIVER"] = "1"
        env["PANTHOR_EMU_FW_DIR"] = str(repo_root / "firmware")
        env["LD_PRELOAD"] = str(repo_root / "build/libpanthor_emu.so")
        env.pop("MALI_VULKAN_ICD_AUTO_BOOTSTRAP", None)
        env.pop("MALI_VULKAN_ICD_DDK_SO", None)
    elif icd == "ddk_r54p3":
        ddk_dir = session_root / "work/prebuilt_ddk_r54p3"
        env["VK_ICD_FILENAMES"] = str(ddk_dir / "mali_google_r54p3_icd_kbase_direct.x86_64.json")
        env["MALI_VULKAN_ICD_AUTO_BOOTSTRAP"] = "1"
        env["MALI_VULKAN_ICD_DDK_SO"] = str(ddk_dir / "libGLES_mali.so")
        ld_lib = f"{ddk_dir}:{repo_root / 'build/mali_kbase_ko'}"
        if env.get("LD_LIBRARY_PATH"):
            ld_lib = f"{ld_lib}:{env['LD_LIBRARY_PATH']}"
        env["LD_LIBRARY_PATH"] = ld_lib
        env["LD_PRELOAD"] = str(repo_root / "build/mali_kbase_ko/libmali_kbase_emu.so")
    else:
        raise ValueError(f"Unknown ICD: {icd}")
    return env


def parse_deqp_result(stdout: str, stderr: str, returncode: int, timed_out: bool) -> Dict[str, Any]:
    if timed_out:
        return {"status": "TIMEOUT", "detail": "killed via SIGKILL after timeout"}

    if returncode < 0:
        sig_num = -returncode
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            sig_name = f"SIG{sig_num}"
        return {"status": "CRASH", "detail": f"terminated by {sig_name}"}

    # Parse dEQP per-case result line:
    #   Pass (...)
    #   Fail (...)
    #   NotSupported (...)
    #   QualityWarning (...)
    #   CompatibilityWarning (...)
    #   InternalError (...)
    #   ResourceError (...)
    m = re.search(
        r"^\s+(Pass|Fail|NotSupported|QualityWarning|CompatibilityWarning|InternalError|ResourceError)\s*\(([^)]*)\)",
        stdout,
        re.M,
    )
    if m:
        raw_status = m.group(1)
        reason = m.group(2).strip()
        status_map = {
            "Pass": "PASS",
            "Fail": "FAIL",
            "NotSupported": "NOT_SUPPORTED",
            "QualityWarning": "WARNING",
            "CompatibilityWarning": "WARNING",
            "InternalError": "INTERNAL_ERROR",
            "ResourceError": "RESOURCE_ERROR",
        }
        return {"status": status_map[raw_status], "detail": reason}

    if "Test run totals:" in stdout and "Passed:        0/0" in stdout:
        return {"status": "MISSING_CASE", "detail": "0/0 cases matched"}

    if returncode != 0:
        tail = (stderr or stdout).strip().splitlines()[-3:]
        return {"status": "CRASH", "detail": f"rc={returncode}: {' | '.join(tail)}"}

    return {"status": "UNKNOWN", "detail": "no dEQP status line found"}


def run_single_case(
    deqp_bin: Path,
    case_name: str,
    env: Dict[str, str],
    timeout_s: float,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    cmd = [
        str(deqp_bin),
        f"--deqp-case={case_name}",
        "--deqp-log-filename=/dev/null",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(deqp_bin.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    timed_out = False
    stdout = ""
    stderr = ""
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
    elapsed = round(time.monotonic() - t0, 3)
    parsed = parse_deqp_result(stdout, stderr, proc.returncode if proc.returncode is not None else -9, timed_out)
    parsed["elapsed_s"] = elapsed
    parsed["returncode"] = proc.returncode
    # Keep short diagnostic tail for non-pass cases
    if parsed["status"] in ("CRASH", "TIMEOUT", "INTERNAL_ERROR", "RESOURCE_ERROR"):
        err_lines = [ln for ln in (stderr + "\n" + stdout).splitlines() if ln.strip()]
        parsed["tail"] = err_lines[-12:]
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze-proof headless Vulkan CTS runner.")
    parser.add_argument("--deqp-bin", type=Path, required=True, help="Path to deqp-vk binary.")
    parser.add_argument("--session-root", type=Path, required=True, help="Path to /working_dir/c_<session>.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--icd", choices=["panvk", "ddk_r54p3", "both"], default="both")
    parser.add_argument("--timeout", type=float, default=10.0, help="Per-case timeout in seconds.")
    parser.add_argument("--log-level", default="error", help="MALI_EMU_LOG_LEVEL (default: error).")
    parser.add_argument("--cases-file", type=Path, default=None, help="Optional newline-separated cases file.")
    parser.add_argument("--case", action="append", default=[], help="Specific case(s) to run.")
    parser.add_argument("--out-json", type=Path, default=None, help="Write full JSON report here.")
    args = parser.parse_args()

    if args.case:
        cases = args.case
    elif args.cases_file:
        cases = [ln.strip() for ln in args.cases_file.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    else:
        cases = DEFAULT_CASES

    icds = ["panvk", "ddk_r54p3"] if args.icd == "both" else [args.icd]
    envs = {icd: build_icd_env(icd, args.repo_root, args.session_root, args.log_level) for icd in icds}

    results: List[Dict[str, Any]] = []
    counts: Dict[str, Dict[str, int]] = {icd: {} for icd in icds}

    for idx, case_name in enumerate(cases, 1):
        row: Dict[str, Any] = {"case": case_name}
        parts = [f"[{idx:02d}/{len(cases):02d}] {case_name}"]
        for icd in icds:
            res = run_single_case(args.deqp_bin, case_name, envs[icd], args.timeout)
            row[icd] = res
            st = res["status"]
            counts[icd][st] = counts[icd].get(st, 0) + 1
            parts.append(f"{icd}={st}({res['elapsed_s']:.2f}s)")
        print(" | ".join(parts), flush=True)
        results.append(row)

    print("\n=== SUMMARY ===")
    for icd in icds:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(counts[icd].items()))
        print(f"  {icd:10s}: {summary}")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"counts": counts, "results": results}, indent=2), encoding="utf-8")
        print(f"Wrote JSON report to {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

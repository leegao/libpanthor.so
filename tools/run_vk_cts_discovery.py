#!/usr/bin/env python3
"""Stratified PanVK Vulkan CTS Unknown-Unknown Discovery Sweep (Phase 0C.1).

Samples 2,000-5,000 deqp-vk cases across all 16 PanVK-advertised subsystems,
runs them in batches under PANTHOR_STRICT_EMU=1 + fallback=0, isolates crashes
and timeouts, and emits a Pareto-ranked failure/fail-loud report.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent

SUBSYSTEMS: list[tuple[str, str]] = [
    ("draw", "dEQP-VK.draw.*"),
    ("pipeline", "dEQP-VK.pipeline.*"),
    ("texture", "dEQP-VK.texture.*"),
    ("subgroups", "dEQP-VK.subgroups.*"),
    ("renderpass2", "dEQP-VK.renderpasses.renderpass2.*"),
    ("dynamic_rendering", "dEQP-VK.renderpasses.dynamic_rendering.*"),
    ("synchronization2", "dEQP-VK.synchronization2.*"),
    ("compute", "dEQP-VK.compute.*"),
    ("image", "dEQP-VK.image.*"),
    ("fragment_operations", "dEQP-VK.fragment_operations.*"),
    ("descriptor_indexing", "dEQP-VK.descriptor_indexing.*"),
    ("memory_model", "dEQP-VK.memory_model.*"),
    ("robustness", "dEQP-VK.robustness.*"),
    ("sparse_resources", "dEQP-VK.sparse_resources.*"),
    ("query_pool", "dEQP-VK.query_pool.*"),
    ("wsi", "dEQP-VK.wsi.*"),
]


def detect_host_icd(explicit: str | None) -> str:
    if explicit:
        return explicit
    for cand in (
        "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
        "/usr/share/vulkan/icd.d/lvp_icd.json",
    ):
        if Path(cand).is_file():
            return cand
    return "/usr/share/vulkan/icd.d/lvp_icd.json"


def list_subsystem_cases(deqp_bin: Path, pattern: str, work_dir: Path) -> list[str]:
    out_dir = work_dir / re.sub(r"[^a-zA-Z0-9_]", "_", pattern)
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(deqp_bin), "--deqp-runmode=txt-caselist", f"--deqp-case={pattern}"],
        cwd=str(out_dir),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
        check=False,
    )
    txt = out_dir / "dEQP-VK-cases.txt"
    if not txt.is_file():
        return []
    cases: list[str] = []
    for line in txt.read_text(errors="replace").splitlines():
        if line.startswith("TEST: "):
            cases.append(line[6:].strip())
    return cases


def stratified_sample(cases: list[str], k: int) -> list[str]:
    n = len(cases)
    if n <= k or k <= 0:
        return cases
    step = n / float(k)
    return [cases[int(i * step)] for i in range(k)]


def normalize_fail_signature(line: str) -> str:
    s = line.strip()
    if "[EMU_FAIL_LOUD]" in s:
        m = re.search(r"\[EMU_FAIL_LOUD\]\s+(\[[^\]]+\])(.*)", s)
        if m:
            tag, rest = m.group(1), m.group(2)
            if tag == "[UNHANDLED_DESC_BIT]":
                dm = re.search(r"desc=(\S+)\s+field=(\S+)", rest)
                if dm:
                    return f"[EMU_FAIL_LOUD] {tag} desc={dm.group(1)} field={dm.group(2)}"
            if tag == "[UNSUPPORTED_TEX]":
                dm = re.search(r"stage=(\S+).*dim=(\d+).*fmt22=(0x[0-9a-fA-F]+).*afbc=(\d)", rest)
                if dm:
                    return f"[EMU_FAIL_LOUD] {tag} stage={dm.group(1)} dim={dm.group(2)} fmt22={dm.group(3)} afbc={dm.group(4)}"
            if tag == "[BDA_FAULT]":
                dm = re.search(r"stage=(\S+)", rest)
                if dm:
                    return f"[EMU_FAIL_LOUD] {tag} stage={dm.group(1)}"
            return f"[EMU_FAIL_LOUD] {tag}"
    m = re.search(r"PREPARE_REJECT\s+why=(\S+)", s)
    if m:
        return f"[PREPARE_REJECT] why={m.group(1)}"
    if "VULKEND_COMPUTE_FAIL_EARLY" in s:
        return "[VULKEND_COMPUTE_FAIL_EARLY]"
    if "VULKEND_GFX_FAIL_EARLY" in s:
        return "[VULKEND_GFX_FAIL_EARLY]"
    return ""


def parse_deqp_stdout_results(stdout: str) -> dict[str, str]:
    results: dict[str, str] = {}
    cur_case: str | None = None
    for line in stdout.splitlines():
        m = re.match(r"Test case '([^']+)'\.\.", line.strip())
        if m:
            cur_case = m.group(1)
            continue
        if cur_case:
            s = line.strip()
            if s.startswith("Pass (") or s == "Pass":
                results[cur_case] = "PASS"
                cur_case = None
            elif s.startswith("QualityWarning (") or s.startswith("CompatibilityWarning ("):
                results[cur_case] = "PASS"
                cur_case = None
            elif s.startswith("NotSupported (") or s == "NotSupported":
                results[cur_case] = "NOT_SUPPORTED"
                cur_case = None
            elif s.startswith("Fail (") or s == "Fail" or s.startswith("ResourceError (") or s.startswith("InternalError ("):
                results[cur_case] = "FAIL"
                cur_case = None
    return results


def run_batch(
    subsystem: str,
    cases: list[str],
    deqp_bin: Path,
    env: dict[str, str],
    timeout: float,
    work_dir: Path,
    batch_id: int,
) -> list[dict[str, Any]]:
    cl_path = work_dir / f"batch_{subsystem}_{batch_id}.txt"
    qpa_path = work_dir / f"batch_{subsystem}_{batch_id}.qpa"
    cl_path.write_text("\n".join(cases) + "\n")
    cmd = [
        str(deqp_bin),
        f"--deqp-caselist-file={cl_path}",
        f"--deqp-log-filename={qpa_path}",
        "--deqp-log-images=disable",
        "--deqp-log-shader-sources=disable",
        "--deqp-surface-type=fbo",
    ]
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=str(deqp_bin.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            errors="replace",
        )
        rc = proc.returncode
        out, err = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -9
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")

    parsed = parse_deqp_stdout_results(out)
    # Collect per-batch signatures from stderr
    sigs: list[str] = []
    for line in err.splitlines():
        sig = normalize_fail_signature(line)
        if sig and sig not in sigs:
            sigs.append(sig)
    primary_sig = sigs[0] if sigs else ""

    rows: list[dict[str, Any]] = []
    for c in cases:
        st = parsed.get(c)
        if st is None:
            st = "TIMEOUT" if timed_out else (f"CRASH(rc={rc})" if (rc < 0 or rc >= 128) else "UNRUN")
        sig = primary_sig if st not in ("PASS", "NOT_SUPPORTED") else ""
        rows.append({"subsystem": subsystem, "case": c, "status": st, "sig": sig})

    # Clean up qpa to conserve disk space
    if qpa_path.exists():
        qpa_path.unlink(missing_ok=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Stratified PanVK CTS Unknown-Unknown Discovery Sweep.")
    ap.add_argument("--per-subsystem", type=int, default=140, help="Cases sampled per subsystem (default: 140 -> ~2,240 total).")
    ap.add_argument("--batch-size", type=int, default=20, help="Cases per deqp-vk invocation (default: 20).")
    ap.add_argument("--workers", type=int, default=2, help="Parallel worker processes (default: 2).")
    ap.add_argument("--batch-timeout", type=float, default=35.0, help="Per-batch timeout in seconds.")
    ap.add_argument("--build-dir", default=str(REPO_ROOT / "build"))
    ap.add_argument("--prebuilts-dir", default=str(REPO_ROOT / "third_party/prebuilts"))
    ap.add_argument("--host-icd", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--subsystems", default="", help="Optional comma-separated subset of subsystem names.")
    ap.add_argument("--out-md", default=str(REPO_ROOT / "docs/discovery_sweep_baseline.md"))
    args = ap.parse_args()

    build_dir = Path(args.build_dir).resolve()
    prebuilts_dir = Path(args.prebuilts_dir).resolve()
    deqp_bin = (prebuilts_dir / "vkcts/external/vulkancts/modules/vulkan/deqp-vk").resolve()
    host_icd = detect_host_icd(args.host_icd)

    env = os.environ.copy()
    env["VK_ICD_FILENAMES"] = str(
        prebuilts_dir / "vulkan_panfrost/headless/panfrost_devenv_icd.x86_64.json"
    )
    env["PAN_I_WANT_A_BROKEN_VULKAN_DRIVER"] = "1"
    env["PANTHOR_EMU_FW_DIR"] = str(REPO_ROOT / "firmware")
    env["LD_PRELOAD"] = str(build_dir / "libpanthor_emu.so")
    env["VULKEND_HOST_ICD"] = host_icd
    env["MALI_EMU_LOG_LEVEL"] = "error"
    env["PANTHOR_EXEC_BACKEND"] = "valhall2spirv"
    env["PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK"] = "0"
    env["PANTHOR_STRICT_EMU"] = "1"
    env["PANTHOR_EXEC_DEBUG"] = "1"

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="vkcts_discovery_") as tmp:
        work_dir = Path(tmp)
        all_tasks: list[tuple[str, list[str], int]] = []
        sub_totals: dict[str, int] = {}
        batch_id = 0
        wanted = {s.strip() for s in args.subsystems.split(",") if s.strip()}
        active_subs = [(n, pat) for (n, pat) in SUBSYSTEMS if not wanted or n in wanted]
        for sub_name, pat in active_subs:
            all_cases = list_subsystem_cases(deqp_bin, pat, work_dir)
            sampled = stratified_sample(all_cases, args.per_subsystem)
            sub_totals[sub_name] = len(all_cases)
            for i in range(0, len(sampled), args.batch_size):
                all_tasks.append((sub_name, sampled[i : i + args.batch_size], batch_id))
                batch_id += 1

        total_sampled = sum(len(b[1]) for b in all_tasks)
        print(f"Sampled {total_sampled} cases across {len(SUBSYSTEMS)} subsystems ({len(all_tasks)} batches)...", flush=True)

        all_rows: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [
                ex.submit(run_batch, sub, cases, deqp_bin, env, args.batch_timeout, work_dir, bid)
                for (sub, cases, bid) in all_tasks
            ]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                all_rows.extend(fut.result())
                done += 1
                if done % 20 == 0 or done == len(all_tasks):
                    print(f"  completed {done}/{len(all_tasks)} batches ({time.monotonic() - t0:.1f}s)", flush=True)

    elapsed = time.monotonic() - t0
    by_status = collections.Counter(r["status"] for r in all_rows)
    by_sub: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    sig_counts: collections.Counter[str] = collections.Counter()
    sig_examples: dict[str, list[str]] = collections.defaultdict(list)

    for r in all_rows:
        st_bucket = "CRASH" if r["status"].startswith("CRASH") else r["status"]
        by_sub[r["subsystem"]][st_bucket] += 1
        if st_bucket not in ("PASS", "NOT_SUPPORTED"):
            sig = r["sig"] or f"[{st_bucket}] (no fail-loud tag)"
            sig_counts[sig] += 1
            if len(sig_examples[sig]) < 3:
                sig_examples[sig].append(r["case"])

    n_total = len(all_rows)
    n_pass = by_status["PASS"]
    n_ns = by_status["NOT_SUPPORTED"]
    n_fail = by_status["FAIL"]
    n_to = by_status["TIMEOUT"]
    n_crash = sum(v for k, v in by_status.items() if k.startswith("CRASH"))
    n_unrun = by_status["UNRUN"]
    n_runnable = n_total - n_ns
    pass_rate = (100.0 * n_pass / n_runnable) if n_runnable > 0 else 0.0

    # Generate Markdown report
    lines: list[str] = [
        "# PanVK Vulkan CTS Unknown-Unknown Discovery Sweep Baseline (Phase 0C.1)",
        "",
        f"**Mode:** `PANTHOR_EXEC_BACKEND=valhall2spirv`, `PANTHOR_VULKEND_ALLOW_NTERP_FALLBACK=0`, `PANTHOR_STRICT_EMU=1` on Lavapipe",
        f"**Sampled:** {n_total} stratified cases across {len(SUBSYSTEMS)} PanVK-advertised subsystems in {elapsed:.1f}s (`--per-subsystem={args.per_subsystem}`, `--batch-size={args.batch_size}`, `--workers={args.workers}`)",
        "",
        "## 1. Executive Summary",
        "",
        "| Metric | Count |",
        "| :--- | ---: |",
        f"| Total Sampled | {n_total} |",
        f"| **PASS** | **{n_pass}** |",
        f"| NOT_SUPPORTED | {n_ns} |",
        f"| FAIL | {n_fail} |",
        f"| TIMEOUT | {n_to} |",
        f"| CRASH | {n_crash} |",
        f"| UNRUN (aborted batch tail) | {n_unrun} |",
        f"| **Runnable Pass Rate** (`PASS / (Total - NOT_SUPPORTED)`) | **{pass_rate:.1f}%** ({n_pass}/{n_runnable}) |",
        "",
        "## 2. Per-Subsystem Breakdown",
        "",
        "| Subsystem | Pool Size | Sampled | PASS | NOT_SUP | FAIL | TIMEOUT | CRASH | UNRUN | Runnable Pass% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sub_name, _ in SUBSYSTEMS:
        c = by_sub[sub_name]
        s_tot = sum(c.values())
        s_run = s_tot - c["NOT_SUPPORTED"]
        s_pct = (100.0 * c["PASS"] / s_run) if s_run > 0 else 0.0
        lines.append(
            f"| `{sub_name}` | {sub_totals.get(sub_name, 0)} | {s_tot} | {c['PASS']} | {c['NOT_SUPPORTED']} | {c['FAIL']} | {c['TIMEOUT']} | {c['CRASH']} | {c['UNRUN']} | {s_pct:.1f}% |"
        )

    lines.extend([
        "",
        "## 3. Pareto-Ranked Failure & `[EMU_FAIL_LOUD]` Histogram",
        "",
        "| Rank | Count | Share | Signature | Example Case |",
        "| ---: | ---: | ---: | :--- | :--- |",
    ])
    total_non_pass = sum(sig_counts.values())
    for rank, (sig, cnt) in enumerate(sig_counts.most_common(30), start=1):
        share = (100.0 * cnt / total_non_pass) if total_non_pass > 0 else 0.0
        ex = sig_examples[sig][0] if sig_examples[sig] else ""
        lines.append(f"| {rank} | {cnt} | {share:.1f}% | `{sig}` | `{ex}` |")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_md} (PASS={n_pass}/{n_runnable} runnable = {pass_rate:.1f}%, NOT_SUP={n_ns}, FAIL={n_fail}, TO={n_to}, CRASH={n_crash})")

    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps(
                {
                    "elapsed_s": round(elapsed, 2),
                    "summary": {
                        "total": n_total,
                        "pass": n_pass,
                        "not_supported": n_ns,
                        "fail": n_fail,
                        "timeout": n_to,
                        "crash": n_crash,
                        "unrun": n_unrun,
                        "runnable_pass_rate": round(pass_rate, 2),
                    },
                    "pareto": [
                        {"signature": s, "count": cnt, "examples": sig_examples[s]}
                        for s, cnt in sig_counts.most_common(50)
                    ],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Package screenshots, diff reports, and logs from GitHub Actions runs of
.github/workflows/vkcube_gfxrecon_panvk.yml for the most recent commit on origin.

Requires `gh` CLI (authenticated) and `git`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path


DEFAULT_WORKFLOW = "vkcube_gfxrecon_panvk.yml"
DEFAULT_REMOTE = "origin"
DEFAULT_REF = "main"


def run_cmd(cmd: list[str], *, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        capture_output=capture,
    )


def resolve_commit(commit: str | None, remote: str, ref: str) -> str:
    if commit:
        return run_cmd(["git", "rev-parse", commit]).stdout.strip()
    run_cmd(["git", "fetch", "--quiet", remote, ref], check=False)
    for cand in (f"{remote}/{ref}", f"{remote}/HEAD", "HEAD"):
        res = run_cmd(["git", "rev-parse", "--verify", cand], check=False)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    raise RuntimeError(f"Could not resolve commit from {remote}/{ref}")


def list_runs_for_commit(workflow: str, sha: str, repo: str | None, limit: int) -> list[dict]:
    cmd = [
        "gh", "run", "list",
        "--workflow", workflow,
        "--limit", str(limit),
        "--json", "databaseId,headSha,headBranch,event,status,conclusion,createdAt,updatedAt,displayTitle,url",
    ]
    if repo:
        cmd.extend(["--repo", repo])
    res = run_cmd(cmd)
    runs = json.loads(res.stdout)
    return [r for r in runs if r.get("headSha") == sha]


def get_run_jobs(run_id: int, repo: str | None) -> list[dict]:
    cmd = [
        "gh", "run", "view", str(run_id),
        "--json", "jobs,conclusion,status,url,workflowName,event,headSha,headBranch,createdAt,updatedAt",
    ]
    if repo:
        cmd.extend(["--repo", repo])
    res = run_cmd(cmd, check=False)
    if res.returncode != 0:
        return []
    data = json.loads(res.stdout)
    return data.get("jobs", [])


def download_run_artifacts(run_id: int, dest: Path, repo: str | None) -> tuple[bool, str]:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["gh", "run", "download", str(run_id), "--dir", str(dest)]
    if repo:
        cmd.extend(["--repo", repo])
    res = run_cmd(cmd, check=False)
    if res.returncode != 0:
        return False, (res.stderr or res.stdout).strip()
    return True, ""


def download_run_log(run_id: int, dest_file: Path, repo: str | None) -> tuple[bool, str]:
    cmd = ["gh", "run", "view", str(run_id), "--log"]
    if repo:
        cmd.extend(["--repo", repo])
    res = run_cmd(cmd, check=False)
    if res.returncode != 0:
        return False, (res.stderr or res.stdout).strip()
    dest_file.write_text(res.stdout, encoding="utf-8", errors="replace")
    return True, ""


def write_index_md(
    out_root: Path,
    *,
    workflow: str,
    sha: str,
    commit_subject: str,
    runs_summary: list[dict],
) -> None:
    lines: list[str] = [
        f"# GFXReconstruct CI Artifact Bundle",
        "",
        f"- **Workflow:** `{workflow}`",
        f"- **Commit:** `{sha}` — {commit_subject}",
        f"- **Packaged at (UTC):** `{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}`",
        f"- **Runs included:** `{len(runs_summary)}`",
        "",
        "## Runs",
        "",
        "| Run ID | Event | Status | Conclusion | Artifacts | Job Log | URL |",
        "| ---: | --- | --- | --- | ---: | --- | --- |",
    ]
    for r in runs_summary:
        log_cell = f"`{r['job_log']}`" if r.get("job_log") else "unavailable"
        lines.append(
            f"| {r['run_id']} | `{r['event']}` | `{r['status']}` | `{r['conclusion'] or '-'}` "
            f"| {len(r['artifacts'])} | {log_cell} | {r['url']} |"
        )
    lines.append("")

    for r in runs_summary:
        lines.append(f"## Run {r['run_id']} (`{r['event']}`, `{r['conclusion'] or r['status']}`)")
        lines.append("")
        if r.get("jobs"):
            lines.append("### Jobs")
            lines.append("")
            lines.append("| Job | Status | Conclusion |")
            lines.append("| --- | --- | --- |")
            for j in r["jobs"]:
                lines.append(f"| {j.get('name', '?')} | `{j.get('status', '?')}` | `{j.get('conclusion') or '-'}` |")
            lines.append("")

        if r.get("artifacts_error"):
            lines.append(f"> Artifact download warning: `{r['artifacts_error']}`")
            lines.append("")

        lines.append("### Artifacts & Logs")
        lines.append("")
        for art in r["artifacts"]:
            lines.append(f"- **`{art['name']}`**")
            for f in art["files"]:
                lines.append(f"  - `{f}`")
        if r.get("job_log"):
            lines.append(f"- Full GitHub Actions log: `{r['job_log']}`")
        elif r.get("job_log_error"):
            lines.append(f"- Full GitHub Actions log unavailable: `{r['job_log_error']}`")
        lines.append("")

    lines.extend([
        "## Quick Debugging Commands",
        "",
        "```bash",
        "# Check image stats (dimensions, SHA-256, magenta pixels) on a screenshot",
        "python3 tools/debugging/check_image_stats.py <path/to/frame.png>",
        "",
        "# Re-run diff report against the bundled LVP control screenshots",
        "python3 tools/debugging/gfxrecon_diff.py compare-frames \\",
        "  --control-dir <run>/artifacts/gfxrecon-<sample>-lvp-control/control_screenshots \\",
        "  --test-dir <run>/artifacts/gfxrecon-<sample>-panvk-screenshots/gfxrecon_screenshots \\",
        "  --diff-out /tmp/first_diff.png",
        "",
        "# Extract first lockstep divergence from a replay log",
        "python3 tools/debugging/gfxrecon_diff.py first-divergence \\",
        "  --log <run>/artifacts/gfxrecon-<sample>-panvk-screenshots/gfxrecon_replay_<sample>_panvk.log",
        "```",
        "",
    ])
    (out_root / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")


def create_archive(src_dir: Path, out_path: Path, fmt: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "zip":
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(src_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(Path(src_dir.name) / p.relative_to(src_dir)))
    else:
        with tarfile.open(out_path, "w:gz") as tf:
            tf.add(src_dir, arcname=src_dir.name)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Package screenshots, diff reports, and logs from vkcube_gfxrecon_panvk.yml runs for the latest origin commit."
    )
    p.add_argument("--workflow", default=DEFAULT_WORKFLOW, help=f"Workflow file name or ID (default: {DEFAULT_WORKFLOW})")
    p.add_argument("--remote", default=DEFAULT_REMOTE, help=f"Git remote (default: {DEFAULT_REMOTE})")
    p.add_argument("--ref", default=DEFAULT_REF, help=f"Branch/ref on remote (default: {DEFAULT_REF})")
    p.add_argument("--commit", help="Explicit commit SHA/ref (overrides --remote/--ref)")
    p.add_argument("--repo", help="GitHub repo owner/name override for gh CLI")
    p.add_argument("--limit", type=int, default=50, help="Max recent workflow runs to scan (default: 50)")
    p.add_argument("--format", choices=("tar.gz", "zip"), default="tar.gz", help="Output archive format (default: tar.gz)")
    p.add_argument("--output", help="Output archive path (default: gfxrecon_ci_<shortsha>.tar.gz|.zip)")
    p.add_argument("--keep-dir", help="Optional directory to keep extracted bundle contents instead of a temp dir")
    p.add_argument("--no-job-logs", action="store_true", help="Skip downloading full GitHub Actions job logs via gh run view --log")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if shutil.which("gh") is None:
        print("ERROR: `gh` CLI not found in PATH.", file=sys.stderr)
        return 1

    sha = resolve_commit(args.commit, args.remote, args.ref)
    short_sha = sha[:12]
    commit_subject = run_cmd(["git", "log", "-1", "--format=%s", sha], check=False).stdout.strip()
    print(f"Target commit: {sha} ({commit_subject})")

    runs = list_runs_for_commit(args.workflow, sha, args.repo, args.limit)
    if not runs:
        print(f"ERROR: No workflow runs found for {args.workflow} on commit {sha}.", file=sys.stderr)
        return 1
    print(f"Found {len(runs)} run(s) for commit {short_sha}.")

    bundle_name = f"gfxrecon_ci_{short_sha}"
    tmp_ctx = None
    if args.keep_dir:
        out_root = Path(args.keep_dir).resolve()
        if out_root.exists():
            shutil.rmtree(out_root)
        out_root.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="gfxrecon_ci_pkg_")
        out_root = Path(tmp_ctx.name) / bundle_name
        out_root.mkdir(parents=True, exist_ok=True)

    try:
        runs_summary: list[dict] = []
        for r in runs:
            run_id = int(r["databaseId"])
            event = r.get("event", "unknown")
            status = r.get("status", "unknown")
            conclusion = r.get("conclusion") or ""
            run_dir = out_root / "runs" / f"{run_id}_{event}"
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"  -> Run {run_id} ({event}, status={status}, conclusion={conclusion or '-'})")

            jobs = get_run_jobs(run_id, args.repo)
            meta = {"run": r, "jobs": jobs}
            (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            art_dir = run_dir / "artifacts"
            ok_art, art_err = download_run_artifacts(run_id, art_dir, args.repo)
            artifacts_info: list[dict] = []
            if art_dir.is_dir():
                for child in sorted(art_dir.iterdir()):
                    if child.is_dir():
                        files = [str(p.relative_to(out_root)) for p in sorted(child.rglob("*")) if p.is_file()]
                        artifacts_info.append({"name": child.name, "files": files})
            if not ok_art:
                print(f"     WARNING: artifact download issue: {art_err}", file=sys.stderr)

            job_log_rel = None
            job_log_err = None
            if not args.no_job_logs:
                log_file = run_dir / "gh_run.log"
                ok_log, log_err = download_run_log(run_id, log_file, args.repo)
                if ok_log:
                    job_log_rel = str(log_file.relative_to(out_root))
                else:
                    job_log_err = log_err
                    print(f"     WARNING: full job log unavailable: {log_err}", file=sys.stderr)

            runs_summary.append({
                "run_id": run_id,
                "event": event,
                "status": status,
                "conclusion": conclusion,
                "url": r.get("url", ""),
                "jobs": jobs,
                "artifacts": artifacts_info,
                "artifacts_error": "" if ok_art else art_err,
                "job_log": job_log_rel,
                "job_log_error": job_log_err or "",
            })

        manifest = {
            "workflow": args.workflow,
            "commit": sha,
            "commit_subject": commit_subject,
            "packaged_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "runs": runs_summary,
        }
        (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        write_index_md(
            out_root,
            workflow=args.workflow,
            sha=sha,
            commit_subject=commit_subject,
            runs_summary=runs_summary,
        )

        ext = ".zip" if args.format == "zip" else ".tar.gz"
        out_path = Path(args.output).resolve() if args.output else Path.cwd() / f"{bundle_name}{ext}"
        create_archive(out_root, out_path, args.format)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"Packaged bundle: {out_path} ({size_mb:.2f} MiB)")
        if args.keep_dir:
            print(f"Extracted contents kept at: {out_root}")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())

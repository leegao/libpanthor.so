#!/usr/bin/env bash
# Dispatch the standard post-commit GFXReconstruct CI workflow runs via `gh`:
#   1. (implicit on push) default samples under valhall2spirv
#   2. non-default samples ("others") under valhall2spirv
#   3. all samples ("all") under lockstep
#
# Usage:
#   tools/run_gfxrecon_ci_suite.sh [options]
#
# Examples:
#   # After pushing your current branch:
#   tools/run_gfxrecon_ci_suite.sh
#
#   # Pass an env override to the lockstep run:
#   tools/run_gfxrecon_ci_suite.sh \
#     --lockstep-env PANTHOR_VULKEND_LOCKSTEP_HASH=0x814c7b68a7889580,0x3266d7df77cc51c0
#
#   # Preview the commands without triggering CI:
#   tools/run_gfxrecon_ci_suite.sh --dry-run

set -euo pipefail

WORKFLOW="vkcube_gfxrecon_panvk.yml"
REPO=""
REF=""
SAMPLES_RELEASE_TAG=""
SCREENSHOT_FRAMES=""
INCLUDE_DEFAULT=0
SKIP_OTHERS=0
SKIP_LOCKSTEP=0
DRY_RUN=0
COMMON_ENVS=()
LOCKSTEP_ENVS=()

usage() {
  cat <<'EOF'
Usage: tools/run_gfxrecon_ci_suite.sh [options]

Dispatches additional GFXReconstruct CI workflow runs for a pushed commit/branch:
  - samples=others, exec_mode=valhall2spirv
  - samples=all,    exec_mode=lockstep
  (The default valhall2spirv run is triggered implicitly on push.)

Options:
  --ref <branch|tag>         Git ref to run workflows on (default: current branch)
  --repo <OWNER/REPO>        Optional GitHub repository override
  --workflow <file|id>       Workflow file or ID (default: vkcube_gfxrecon_panvk.yml)
  --env <KEY=VALUE>          Env override for all dispatched runs (repeatable)
  --lockstep-env <KEY=VALUE> Env override for the lockstep run only (repeatable)
  --samples-release-tag <t>  Override samples_release_tag input
  --screenshot-frames <rng>  Override screenshot_frames input (e.g. 1-5)
  --include-default          Also explicitly dispatch samples=default, exec_mode=valhall2spirv
  --skip-others              Skip samples=others, exec_mode=valhall2spirv
  --skip-lockstep            Skip samples=all, exec_mode=lockstep
  --dry-run                  Print gh commands without executing them
  -h, --help                 Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ref)
      REF="${2:?--ref requires a value}"
      shift 2
      ;;
    --repo)
      REPO="${2:?--repo requires a value}"
      shift 2
      ;;
    --workflow)
      WORKFLOW="${2:?--workflow requires a value}"
      shift 2
      ;;
    --env)
      COMMON_ENVS+=("${2:?--env requires KEY=VALUE}")
      shift 2
      ;;
    --lockstep-env)
      LOCKSTEP_ENVS+=("${2:?--lockstep-env requires KEY=VALUE}")
      shift 2
      ;;
    --samples-release-tag)
      SAMPLES_RELEASE_TAG="${2:?--samples-release-tag requires a value}"
      shift 2
      ;;
    --screenshot-frames)
      SCREENSHOT_FRAMES="${2:?--screenshot-frames requires a value}"
      shift 2
      ;;
    --include-default)
      INCLUDE_DEFAULT=1
      shift
      ;;
    --skip-others)
      SKIP_OTHERS=1
      shift
      ;;
    --skip-lockstep)
      SKIP_LOCKSTEP=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "$REF" ]]; then
  REF="$(git rev-parse --abbrev-ref HEAD)"
  if [[ "$REF" == "HEAD" ]]; then
    echo "ERROR: detached HEAD; pass --ref <branch|tag> explicitly." >&2
    exit 1
  fi
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  if ! command -v gh >/dev/null 2>&1; then
    echo "ERROR: gh CLI not found in PATH." >&2
    exit 1
  fi
  if ! gh auth status >/dev/null 2>&1; then
    echo "ERROR: gh CLI is not authenticated. Run 'gh auth login'." >&2
    exit 1
  fi
fi

join_lines() {
  local out=""
  local item
  for item in "$@"; do
    [[ -z "$item" ]] && continue
    if [[ -n "$out" ]]; then
      out+=$'\n'
    fi
    out+="$item"
  done
  printf '%s' "$out"
}

dispatch() {
  local label="$1"
  local samples="$2"
  local exec_mode="$3"
  local env_overrides="$4"

  local cmd=(gh workflow run "$WORKFLOW" --ref "$REF")
  [[ -n "$REPO" ]] && cmd+=(-R "$REPO")
  cmd+=(-f "samples=${samples}" -f "exec_mode=${exec_mode}")
  [[ -n "$SAMPLES_RELEASE_TAG" ]] && cmd+=(-f "samples_release_tag=${SAMPLES_RELEASE_TAG}")
  [[ -n "$SCREENSHOT_FRAMES" ]] && cmd+=(-f "screenshot_frames=${SCREENSHOT_FRAMES}")
  [[ -n "$env_overrides" ]] && cmd+=(-f "env_overrides=${env_overrides}")

  echo "[gfxrecon-ci] Dispatching ${label} (samples=${samples}, exec_mode=${exec_mode}, ref=${REF})"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  %q' "${cmd[@]}"
    echo
  else
    "${cmd[@]}"
  fi
}

dispatched=0

if [[ "$INCLUDE_DEFAULT" -eq 1 ]]; then
  env_str="$(join_lines "${COMMON_ENVS[@]}")"
  dispatch "default valhall2spirv" "default" "valhall2spirv" "$env_str"
  dispatched=$((dispatched + 1))
else
  echo "[gfxrecon-ci] Skipping explicit default valhall2spirv (triggered implicitly on push)."
fi

if [[ "$SKIP_OTHERS" -eq 0 ]]; then
  env_str="$(join_lines "${COMMON_ENVS[@]}")"
  dispatch "others valhall2spirv" "others" "valhall2spirv" "$env_str"
  dispatched=$((dispatched + 1))
fi

if [[ "$SKIP_LOCKSTEP" -eq 0 ]]; then
  all_lockstep_envs=("${COMMON_ENVS[@]}" "${LOCKSTEP_ENVS[@]}")
  env_str="$(join_lines "${all_lockstep_envs[@]}")"
  dispatch "others lockstep" "others" "lockstep" "$env_str"
  dispatched=$((dispatched + 1))
fi

if [[ "$dispatched" -eq 0 ]]; then
  echo "[gfxrecon-ci] Nothing dispatched."
else
  echo "[gfxrecon-ci] Dispatched ${dispatched} workflow run(s) on ref '${REF}'."
fi

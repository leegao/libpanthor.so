#!/usr/bin/env bash
set -euo pipefail

# Bisect a rendering bug across candidate ENV=VAL flags using capture_window_timeline.sh.
#
# Usage:
#   tools/debugging/bisect_env_flags.sh \
#     --title "Slot or Not" \
#     --out-dir /tmp/bisect \
#     --time 22 \
#     --flags "BASELINE VULKEND_COALESCE_DRAWS=0 VULKEND_PUSH_DESC=0" \
#     -- ./tools/run_dxvk_app.sh ~/Games/Slot.or.Not/game/son.exe

TITLE=""
OUT_DIR=""
CAP_TIME="20"
FLAGS="BASELINE"
REF=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --title)   TITLE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --time)    CAP_TIME="$2"; shift 2 ;;
    --flags)   FLAGS="$2"; shift 2 ;;
    --ref)     REF="$2"; shift 2 ;;
    --)        shift; break ;;
    -h|--help)
      sed -n '3,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$TITLE" || -z "$OUT_DIR" || $# -eq 0 ]]; then
  echo "Usage: $0 --title <window-title> --out-dir <dir> --flags \"BASELINE FOO=0 ...\" [--time 20] [--ref ref.png] -- <cmd> [args...]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT_DIR"

for flag in $FLAGS; do
  safe="${flag//[^a-zA-Z0-9_-]/_}"
  echo "=== Running: $flag ==="
  if [[ "$flag" == "BASELINE" ]]; then
    "$SCRIPT_DIR/capture_window_timeline.sh" \
      --title "$TITLE" --out-dir "$OUT_DIR" --times "$CAP_TIME" --prefix "$safe" -- "$@"
  else
    "$SCRIPT_DIR/capture_window_timeline.sh" \
      --title "$TITLE" --out-dir "$OUT_DIR" --times "$CAP_TIME" --prefix "$safe" -- "$flag" "$@"
  fi
  png="$OUT_DIR/${safe}_${CAP_TIME}s.png"
  if [[ -f "$png" ]]; then
    if [[ -n "$REF" ]]; then
      python3 "$SCRIPT_DIR/check_image_stats.py" --ref "$REF" "$png"
    else
      python3 "$SCRIPT_DIR/check_image_stats.py" "$png"
    fi
  fi
done

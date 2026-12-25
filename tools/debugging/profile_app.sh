#!/usr/bin/env bash
set -euo pipefail

# Reusable profiling harness for panthor_emu / vulkend apps.
# Supports optional VULKEND_TRACE_JSON tracing, Linux perf sampling,
# optional xdotool keypress injection, and automatic log counter summaries.
# Never uses pkill -f.
#
# Usage:
#   tools/debugging/profile_app.sh \
#     --out-dir /tmp/prof_son \
#     --duration 30 \
#     [--perf-sec 12 --perf-delay 15 --perf-comm son.exe] \
#     [--trace] \
#     [--window-title "Slot or Not" --key space --key-at 20] \
#     -- [ENV=VAL...] <cmd> [args...]

OUT_DIR=""
DURATION=30
PERF_SEC=0
PERF_DELAY=15
PERF_COMM=""
ENABLE_TRACE=0
WINDOW_TITLE=""
KEY=""
KEY_AT=0
PREFIX="run"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)      OUT_DIR="$2"; shift 2 ;;
    --prefix)       PREFIX="$2"; shift 2 ;;
    --duration)     DURATION="$2"; shift 2 ;;
    --perf-sec)     PERF_SEC="$2"; shift 2 ;;
    --perf-delay)   PERF_DELAY="$2"; shift 2 ;;
    --perf-comm)    PERF_COMM="$2"; shift 2 ;;
    --trace)        ENABLE_TRACE=1; shift ;;
    --window-title) WINDOW_TITLE="$2"; shift 2 ;;
    --key)          KEY="$2"; shift 2 ;;
    --key-at)       KEY_AT="$2"; shift 2 ;;
    --)             shift; break ;;
    -h|--help)
      sed -n '3,16p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$OUT_DIR" || $# -eq 0 ]]; then
  echo "Usage: $0 --out-dir <dir> [options] -- [ENV=VAL...] <cmd> [args...]" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/${PREFIX}.log"
TRACE="$OUT_DIR/${PREFIX}_trace.json"
PERF_DATA="$OUT_DIR/${PREFIX}.perf.data"
rm -f "$LOG" "$TRACE" "$PERF_DATA"

EXTRA_ENV=("VULKEND_PROFILE=2")
if [[ "$ENABLE_TRACE" -eq 1 ]]; then
  EXTRA_ENV+=(
    "VULKEND_TRACE_JSON=$TRACE"
    "VULKEND_TRACE_FLUSH_EVERY_N=500"
    "VULKEND_TRACE_MAX_EVENTS=250000"
  )
fi

env "${EXTRA_ENV[@]}" "$@" >"$LOG" 2>&1 &
APP_PID=$!

cleanup() {
  kill "$APP_PID" 2>/dev/null || true
  wait "$APP_PID" 2>/dev/null || true
}
trap cleanup EXIT

send_key_if_configured() {
  if [[ -n "$KEY" && -n "$WINDOW_TITLE" ]] && command -v xdotool >/dev/null 2>&1; then
    local wid
    wid="$(xdotool search --name "$WINDOW_TITLE" 2>/dev/null | head -n1 || true)"
    if [[ -n "$wid" ]]; then
      echo "[profile] sending key '$KEY' to wid=$wid ($WINDOW_TITLE)"
      xdotool windowactivate --sync "$wid" key "$KEY" || true
    fi
  fi
}

elapsed=0
perf_done=0
key_done=0

while (( elapsed < DURATION )); do
  if [[ "$KEY" != "" && "$key_done" -eq 0 && "$elapsed" -ge "$KEY_AT" ]]; then
    send_key_if_configured
    key_done=1
  fi
  if [[ "$PERF_SEC" -gt 0 && "$perf_done" -eq 0 && "$elapsed" -ge "$PERF_DELAY" ]]; then
    target_pid="$APP_PID"
    if [[ -n "$PERF_COMM" ]]; then
      found="$(pgrep -x "$PERF_COMM" 2>/dev/null | head -n1 || true)"
      if [[ -n "$found" ]]; then
        target_pid="$found"
      fi
    fi
    echo "[profile] recording perf on pid=$target_pid for ${PERF_SEC}s -> $PERF_DATA"
    perf record -F 99 -g --call-graph dwarf -p "$target_pid" -o "$PERF_DATA" -- sleep "$PERF_SEC" || true
    perf_done=1
    elapsed=$(( elapsed + PERF_SEC ))
    continue
  fi
  sleep 1
  elapsed=$(( elapsed + 1 ))
done

cleanup
trap - EXIT

echo "=== LOG ERROR COUNTS ($LOG) ==="
for pat in "BDA_HASH_OVERFLOW" "BDA_RADIX_OVERFLOW" "FAIL_EARLY" "EMU_FAIL_LOUD"; do
  cnt="$(grep -c "$pat" "$LOG" 2>/dev/null || true)"
  echo "  $pat: ${cnt:-0}"
done

if [[ -f "$PERF_DATA" ]]; then
  echo "=== PERF REPORT (top 25 self symbols) ==="
  perf report --stdio --no-children --no-call-graph -i "$PERF_DATA" 2>/dev/null | head -n 37 || true
fi

if [[ "$ENABLE_TRACE" -eq 1 && -f "$TRACE" ]]; then
  echo "=== TRACE ANALYSIS ($TRACE) ==="
  python3 "$REPO_ROOT/tools/analyze_vulkend_trace.py" --trace "$TRACE" --log "$LOG" || true
  python3 "$REPO_ROOT/tools/debugging/inspect_vulkend_trace.py" "$TRACE" || true
fi

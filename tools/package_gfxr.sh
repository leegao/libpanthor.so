#!/usr/bin/env bash
set -euo pipefail

# Package gfxr/*.gfxr captures into .tar.xz archives preserving the gfxr/ prefix.
#
# Usage:
#   tools/package_gfxr [all|core|others] [--individual]
#   tools/package_gfxr [--all|--core|--others] [--individual]
#
# Modes:
#   all (default)  All gfxr/*.gfxr files
#   core           gfxr/aio_dx11_*.gfxr and gfxr/spiritfall_mainmenu_radv_frames1000-1009_nobcn.gfxr
#   others         All remaining gfxr/*.gfxr files not in core
#
# Options:
#   --individual   Create gfxr/<name>.gfxr.tar.xz for each file instead of
#                  predownloaded/<mode>_gfxr.tar.xz
#   -h, --help     Show this help and exit

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

MODE="all"
INDIVIDUAL=0

CORE_EXTRA="gfxr/spiritfall_mainmenu_radv_frames1000-1009_nobcn.gfxr"

usage() {
    cat <<EOF
Usage: $(basename "$0") [all|core|others] [--individual]
       $(basename "$0") [--all|--core|--others] [--individual]

Modes:
  all, --all         Package all gfxr/*.gfxr files (default)
  core, --core       Package gfxr/aio_dx11_*.gfxr and ${CORE_EXTRA}
  others, --others   Package all gfxr/*.gfxr files not in core

Options:
  --individual       Create gfxr/<name>.gfxr.tar.xz for each file instead of
                     bundling into predownloaded/<mode>_gfxr.tar.xz
  -h, --help         Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        all|--all)
            MODE="all"
            shift
            ;;
        core|--core)
            MODE="core"
            shift
            ;;
        others|--others)
            MODE="others"
            shift
            ;;
        --individual)
            INDIVIDUAL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

is_core() {
    local f="$1"
    [[ "$f" == gfxr/aio_dx11_*.gfxr || "$f" == "$CORE_EXTRA" ]]
}

shopt -s nullglob
ALL_FILES=(gfxr/*.gfxr)
shopt -u nullglob

if [[ ${#ALL_FILES[@]} -eq 0 ]]; then
    echo "ERROR: no gfxr/*.gfxr files found in ${REPO_ROOT}" >&2
    exit 1
fi

FILES=()
for f in "${ALL_FILES[@]}"; do
    case "$MODE" in
        all)
            FILES+=("$f")
            ;;
        core)
            if is_core "$f"; then
                FILES+=("$f")
            fi
            ;;
        others)
            if ! is_core "$f"; then
                FILES+=("$f")
            fi
            ;;
    esac
done

if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "ERROR: no gfxr/*.gfxr files matched mode '${MODE}'" >&2
    exit 1
fi

if [[ "$INDIVIDUAL" -eq 1 ]]; then
    for f in "${FILES[@]}"; do
        out="${f}.tar.xz"
        echo "Packaging ${out} (${f})..."
        tar -I 'xz -9 -T4 -v' -cf "$out" "$f"
    done
else
    mkdir -p predownloaded
    out="predownloaded/${MODE}_gfxr.tar.xz"
    echo "Packaging ${out} (${#FILES[@]} files)..."
    tar -I 'xz -9 -T4 -v' -cf "$out" "${FILES[@]}"
fi

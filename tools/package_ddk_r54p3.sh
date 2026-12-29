#!/usr/bin/env bash
set -euo pipefail

# Download and verify the latest Mali DDK r54p3 Vulkan ICD release bundle from
# leegao/mali_ddk_compilers-x86-64 into:
#   predownloaded/mali_google_r54p3_vulkan_icd-bookworm-release-mode.tar.xz
#
# Usage:
#   tools/package_ddk_r54p3.sh [--tag TAG] [--repo OWNER/REPO] [--output PATH]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

REPO="leegao/mali_ddk_compilers-x86-64"
TAG=""
ASSET="mali_google_r54p3_vulkan_icd-bookworm-release-mode.tar.xz"
CHECKSUM_ASSET="SHA256SUMS.txt"
OUTPUT="$REPO_ROOT/predownloaded/$ASSET"
TAG_SUFFIX="-vulkan-icd"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --tag TAG          Release tag to download (default: latest *${TAG_SUFFIX})
  --repo OWNER/REPO  GitHub repository (default: ${REPO})
  --output PATH      Output tarball path (default: predownloaded/${ASSET})
  -h, --help         Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)
            TAG="${2:-}"
            shift 2
            ;;
        --repo)
            REPO="${2:-}"
            shift 2
            ;;
        --output)
            OUTPUT="${2:-}"
            shift 2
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

for cmd in python3 tar xz sha256sum; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "ERROR: required command not found: $cmd" >&2
        exit 1
    fi
done

USE_GH=0
if command -v gh >/dev/null 2>&1 && { [[ -n "${GH_TOKEN:-}${GITHUB_TOKEN:-}" ]] || gh auth status >/dev/null 2>&1; }; then
    USE_GH=1
elif ! command -v curl >/dev/null 2>&1; then
    echo "ERROR: either authenticated 'gh' or 'curl' is required" >&2
    exit 1
fi

fetch_releases_json() {
    if [[ "$USE_GH" -eq 1 ]]; then
        gh api "repos/${REPO}/releases?per_page=100"
    else
        curl -fsSL \
            -H "Accept: application/vnd.github+json" \
            "https://api.github.com/repos/${REPO}/releases?per_page=100"
    fi
}

if [[ -z "$TAG" ]]; then
    echo "Looking up latest *${TAG_SUFFIX} release in ${REPO}..."
    TAG="$(fetch_releases_json | python3 -c '
import json, re, sys

suffix = sys.argv[1]
releases = json.load(sys.stdin)
candidates = [
    r for r in releases
    if not r.get("draft", False) and r.get("tag_name", "").endswith(suffix)
]
if not candidates:
    sys.exit(f"No release matching suffix {suffix!r} found")

def sort_key(r):
    tag = r.get("tag_name", "")
    # Tag format: release-v0.68-vulkan-icd
    m = re.search(r"v(\d+)\.(\d+)(?:\.(\d+))?", tag)
    ver = tuple(int(x) if x is not None else 0 for x in m.groups()) if m else (0, 0, 0)
    return (r.get("published_at") or "", ver, tag)

candidates.sort(key=sort_key, reverse=True)
print(candidates[0]["tag_name"])
' "$TAG_SUFFIX")"
fi

echo "Using release tag: ${TAG}"

TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/package_ddk_r54p3.XXXXXX")"
TMP_OUT=""
cleanup() {
    rm -rf "$TMPDIR"
    if [[ -n "$TMP_OUT" && -f "$TMP_OUT" ]]; then
        rm -f "$TMP_OUT"
    fi
}
trap cleanup EXIT

download_asset() {
    local asset="$1"
    local required="${2:-1}"
    if [[ "$USE_GH" -eq 1 ]]; then
        if gh release download "$TAG" \
            --repo "$REPO" \
            --pattern "$asset" \
            --dir "$TMPDIR"; then
            return 0
        fi
    else
        local url="https://github.com/${REPO}/releases/download/${TAG}/${asset}"
        if curl -fL --retry 3 -o "$TMPDIR/$asset" "$url"; then
            return 0
        fi
    fi

    if [[ "$required" -eq 1 ]]; then
        echo "ERROR: failed to download required asset: ${asset}" >&2
        exit 1
    fi
    return 1
}

echo "Downloading ${ASSET}..."
download_asset "$ASSET" 1

if download_asset "$CHECKSUM_ASSET" 0; then
    echo "Verifying SHA-256 against ${CHECKSUM_ASSET}..."
    expected_line="$(grep -E "[[:space:]\*]${ASSET}\$" "$TMPDIR/$CHECKSUM_ASSET" || true)"
    if [[ -n "$expected_line" ]]; then
        (cd "$TMPDIR" && echo "$expected_line" | sha256sum -c -)
    else
        echo "WARNING: ${ASSET} not listed in ${CHECKSUM_ASSET}; skipping checksum verification" >&2
    fi
else
    echo "WARNING: ${CHECKSUM_ASSET} not found; skipping checksum verification" >&2
fi

OUTPUT_DIR="$(dirname "$OUTPUT")"
mkdir -p "$OUTPUT_DIR"
TMP_OUT="$(mktemp "$OUTPUT_DIR/.${ASSET}.XXXXXX")"
cp "$TMPDIR/$ASSET" "$TMP_OUT"
chmod 0644 "$TMP_OUT"
mv "$TMP_OUT" "$OUTPUT"
TMP_OUT=""

echo "Done! Packaged contents:"
tar -tvJf "$OUTPUT"

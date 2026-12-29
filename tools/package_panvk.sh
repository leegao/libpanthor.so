#!/usr/bin/env bash
set -euo pipefail

# Package the latest bookworm kraid Panfrost Vulkan ICD release from
# leegao/mesa-upstream into predownloaded/vulkan_panfrost.tar.xz matching
# the layout expected by tools/setup_prebuilts.py:
#
#   third_party/prebuilts/vulkan_panfrost/
#   ├── headed/
#   │   ├── libvulkan_panfrost.so
#   │   ├── panfrost_devenv_icd.x86_64.json
#   │   └── panfrost_icd.x86_64.json
#   ├── headless/
#   │   ├── libvulkan_panfrost.so
#   │   ├── panfrost_devenv_icd.x86_64.json
#   │   └── panfrost_icd.x86_64.json
#   └── panfrost_vk_compile
#
# Usage:
#   tools/package_panvk.sh [--tag TAG] [--repo OWNER/REPO] [--output PATH] [-0..-9 | --compression LEVEL]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

REPO="leegao/mesa-upstream"
TAG=""
OUTPUT="$REPO_ROOT/predownloaded/vulkan_panfrost.tar.xz"
COMPRESSION="6"
TAG_PREFIX="panfrost-vulkan-icd-bookworm-"
HEADED_ASSET="panfrost-vulkan-icd-bookworm-headed-kraid.tar.xz"
HEADLESS_ASSET="panfrost-vulkan-icd-bookworm-headless-kraid.tar.xz"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --tag TAG            Release tag to download (default: latest ${TAG_PREFIX}*)
  --repo OWNER/REPO    GitHub repository (default: ${REPO})
  --output PATH        Output tarball path (default: predownloaded/vulkan_panfrost.tar.xz)
  --compression LEVEL  xz compression level 0-9 (default: ${COMPRESSION})
  -0 .. -9             Shorthand for --compression 0 .. --compression 9
  -h, --help           Show this help and exit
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
        --compression)
            COMPRESSION="${2:-}"
            shift 2
            ;;
        -[0-9])
            COMPRESSION="${1#-}"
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

if [[ ! "$COMPRESSION" =~ ^[0-9]$ ]]; then
    echo "ERROR: invalid compression level: $COMPRESSION (expected 0-9)" >&2
    exit 1
fi

for cmd in python3 tar xz; do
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
    echo "Looking up latest ${TAG_PREFIX}* release in ${REPO}..."
    TAG="$(fetch_releases_json | python3 -c '
import json, sys

prefix = sys.argv[1]
releases = json.load(sys.stdin)
candidates = [
    r for r in releases
    if not r.get("draft", False) and r.get("tag_name", "").startswith(prefix)
]
if not candidates:
    sys.exit(f"No release matching prefix {prefix!r} found")

def sort_key(r):
    tag = r.get("tag_name", "")
    # Tag format: panfrost-vulkan-icd-bookworm-YYYYMMDD-<sha>-<unix_ts>
    parts = tag.rsplit("-", 1)
    ts = int(parts[-1]) if len(parts) == 2 and parts[-1].isdigit() else 0
    return (r.get("published_at") or "", ts, tag)

candidates.sort(key=sort_key, reverse=True)
print(candidates[0]["tag_name"])
' "$TAG_PREFIX")"
fi

echo "Using release tag: ${TAG}"

TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/package_panvk.XXXXXX")"
trap 'rm -rf "$TMPDIR"' EXIT

DL_DIR="$TMPDIR/downloads"
EXTRACT_HEADED="$TMPDIR/headed"
EXTRACT_HEADLESS="$TMPDIR/headless"
STAGE_ROOT="$TMPDIR/stage"
PAYLOAD="$STAGE_ROOT/third_party/prebuilts/vulkan_panfrost"

mkdir -p "$DL_DIR" "$EXTRACT_HEADED" "$EXTRACT_HEADLESS" "$PAYLOAD/headed" "$PAYLOAD/headless"

download_asset() {
    local asset="$1"
    if [[ "$USE_GH" -eq 1 ]]; then
        gh release download "$TAG" \
            --repo "$REPO" \
            --pattern "$asset" \
            --dir "$DL_DIR"
    else
        local url="https://github.com/${REPO}/releases/download/${TAG}/${asset}"
        curl -fL --retry 3 -o "$DL_DIR/$asset" "$url"
    fi
}

echo "Downloading kraid build assets..."
download_asset "$HEADED_ASSET"
download_asset "$HEADLESS_ASSET"

echo "Extracting assets..."
tar -xJf "$DL_DIR/$HEADED_ASSET" -C "$EXTRACT_HEADED"
tar -xJf "$DL_DIR/$HEADLESS_ASSET" -C "$EXTRACT_HEADLESS"

patch_devenv_icd() {
    local src="$1"
    local dst="$2"
    python3 -c '
import json, sys
src, dst = sys.argv[1], sys.argv[2]
with open(src, "r", encoding="utf-8") as f:
    data = json.load(f)
data["ICD"]["library_path"] = "./libvulkan_panfrost.so"
with open(dst, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4)
    f.write("\n")
' "$src" "$dst"
}

stage_variant() {
    local src_dir="$1"
    local dst_dir="$2"
    local label="$3"

    for f in libvulkan_panfrost.so panfrost_icd.x86_64.json panfrost_devenv_icd.x86_64.json; do
        if [[ ! -f "$src_dir/$f" ]]; then
            echo "ERROR: missing $f in ${label} archive" >&2
            exit 1
        fi
    done

    cp "$src_dir/libvulkan_panfrost.so" "$dst_dir/libvulkan_panfrost.so"
    chmod 0755 "$dst_dir/libvulkan_panfrost.so"
    cp "$src_dir/panfrost_icd.x86_64.json" "$dst_dir/panfrost_icd.x86_64.json"
    chmod 0644 "$dst_dir/panfrost_icd.x86_64.json"
    patch_devenv_icd "$src_dir/panfrost_devenv_icd.x86_64.json" "$dst_dir/panfrost_devenv_icd.x86_64.json"
    chmod 0644 "$dst_dir/panfrost_devenv_icd.x86_64.json"
}

stage_variant "$EXTRACT_HEADED" "$PAYLOAD/headed" "headed-kraid"
stage_variant "$EXTRACT_HEADLESS" "$PAYLOAD/headless" "headless-kraid"

if [[ -f "$EXTRACT_HEADED/panfrost_vk_compile" && -f "$EXTRACT_HEADLESS/panfrost_vk_compile" ]]; then
    if ! cmp -s "$EXTRACT_HEADED/panfrost_vk_compile" "$EXTRACT_HEADLESS/panfrost_vk_compile"; then
        echo "WARNING: panfrost_vk_compile differs between headed and headless archives; using headed copy" >&2
    fi
fi

if [[ -f "$EXTRACT_HEADED/panfrost_vk_compile" ]]; then
    cp "$EXTRACT_HEADED/panfrost_vk_compile" "$PAYLOAD/panfrost_vk_compile"
elif [[ -f "$EXTRACT_HEADLESS/panfrost_vk_compile" ]]; then
    cp "$EXTRACT_HEADLESS/panfrost_vk_compile" "$PAYLOAD/panfrost_vk_compile"
else
    echo "ERROR: missing panfrost_vk_compile in both kraid archives" >&2
    exit 1
fi
chmod 0755 "$PAYLOAD/panfrost_vk_compile"

OUTPUT_DIR="$(dirname "$OUTPUT")"
mkdir -p "$OUTPUT_DIR"
TMP_OUT="$(mktemp "$OUTPUT_DIR/.vulkan_panfrost.tar.xz.XXXXXX")"
trap 'rm -rf "$TMPDIR" "$TMP_OUT"' EXIT

echo "Creating ${OUTPUT} (xz -${COMPRESSION})..."
tar -cf - -C "$STAGE_ROOT" third_party/prebuilts/vulkan_panfrost | xz "-${COMPRESSION}" -T0 > "$TMP_OUT"
chmod 0644 "$TMP_OUT"
mv "$TMP_OUT" "$OUTPUT"

echo "Done! Packaged contents:"
tar -tvJf "$OUTPUT"

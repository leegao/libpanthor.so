#!/usr/bin/env bash
set -euo pipefail

# Run a Windows Direct3D executable through Wine + DXVK over headed PanVK
# (libpanthor_emu) or ARM DDK r54p3 (libmali_kbase_emu), and vulkend+valhall2spirv.
#
# Usage:
#   tools/run_dxvk_app.sh [path/to/app.exe] [app args...]
#
# Driver selection:
#   PANTHOR_DRIVER=panvk         (default) headed PanVK + libpanthor_emu.so
#   PANTHOR_DRIVER=ddk_r54p3     ARM DDK r54p3 + libmali_kbase_emu.so
#                                (aliases: ddk, mali_kbase, ddk+mali_kbase)
#                                defaults VULKEND_WSI_HOST_PRESENT=1 for live present.
#
# Defaults to: ~/Downloads/AIO-Graphics-Test-64bit.exe
# All key environment variables can be overridden by setting them before calling.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

APP_EXE="${1:-$HOME/Downloads/AIO-Graphics-Test-64bit.exe}"
if [[ $# -gt 0 ]]; then
    shift
fi
if [[ "${1:-}" == "--" ]]; then
    shift
fi

if [[ ! -f "$APP_EXE" ]]; then
    echo "ERROR: executable not found: $APP_EXE" >&2
    exit 1
fi
APP_EXE="$(realpath "$APP_EXE")"

PANTHOR_DRIVER="${PANTHOR_DRIVER:-panvk}"
case "$PANTHOR_DRIVER" in
    panvk)
        EMU_SO="${PANTHOR_EMU_SO:-$REPO_ROOT/build/libpanthor_emu.so}"
        if [[ ! -f "$EMU_SO" ]]; then
            echo "ERROR: libpanthor_emu.so not found: $EMU_SO" >&2
            exit 1
        fi
        ICD_JSON="${VK_ICD_FILENAMES:-$REPO_ROOT/third_party/prebuilts/vulkan_panfrost/headed/panfrost_devenv_icd.x86_64.json}"
        if [[ ! -f "$ICD_JSON" ]]; then
            echo "ERROR: PanVK ICD JSON not found: $ICD_JSON" >&2
            exit 1
        fi
        ;;
    ddk|ddk_r54p3|mali_kbase|ddk+mali_kbase)
        PANTHOR_DRIVER="ddk_r54p3"
        DDK_DIR="${MALI_DDK_DIR:-$REPO_ROOT/third_party/prebuilts/ddk_r54p3_vulkan_icd}"
        EMU_SO="${PANTHOR_EMU_SO:-$REPO_ROOT/build/mali_kbase_ko/libmali_kbase_emu.so}"
        if [[ ! -f "$EMU_SO" ]]; then
            echo "ERROR: libmali_kbase_emu.so not found: $EMU_SO" >&2
            exit 1
        fi
        ICD_JSON="${VK_ICD_FILENAMES:-$DDK_DIR/mali_google_r54p3_icd_kbase_direct.x86_64.json}"
        if [[ ! -f "$ICD_JSON" ]]; then
            echo "ERROR: DDK r54p3 ICD JSON not found: $ICD_JSON" >&2
            exit 1
        fi
        export MALI_VULKAN_ICD_AUTO_BOOTSTRAP="${MALI_VULKAN_ICD_AUTO_BOOTSTRAP:-1}"
        export MALI_VULKAN_ICD_DDK_SO="${MALI_VULKAN_ICD_DDK_SO:-$DDK_DIR/libGLES_mali.so}"
        export LD_LIBRARY_PATH="$DDK_DIR:$REPO_ROOT/build/mali_kbase_ko${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        # External DDK r54p3 ICD's vkQueuePresentKHR is a no-op stub; enable host present by default.
        export VULKEND_WSI_HOST_PRESENT="${VULKEND_WSI_HOST_PRESENT:-1}"
        # Legalize DXVK OpConstantComposite with spec-constant operands (rejected by strict DDK r54p3).
        _spv_legalize_dir="$REPO_ROOT/build/tools/spv_legalize_layer"
        if [[ -f "$_spv_legalize_dir/libVkLayer_panthor_spv_legalize.so" && -f "$_spv_legalize_dir/VkLayer_panthor_spv_legalize.json" ]]; then
            if [[ ":${VK_ADD_LAYER_PATH:-}:" != *":$_spv_legalize_dir:"* ]]; then
                export VK_ADD_LAYER_PATH="${_spv_legalize_dir}${VK_ADD_LAYER_PATH:+:$VK_ADD_LAYER_PATH}"
            fi
            if [[ ":${VK_INSTANCE_LAYERS:-}:" != *":VK_LAYER_PANTHOR_spv_legalize:"* ]]; then
                export VK_INSTANCE_LAYERS="VK_LAYER_PANTHOR_spv_legalize${VK_INSTANCE_LAYERS:+:$VK_INSTANCE_LAYERS}"
            fi
        else
            echo "[run_dxvk_app] WARNING: VK_LAYER_PANTHOR_spv_legalize not found in $_spv_legalize_dir (build with: cmake --build build --target VkLayer_panthor_spv_legalize)." >&2
        fi
        ;;
    *)
        echo "ERROR: unknown PANTHOR_DRIVER='$PANTHOR_DRIVER' (expected panvk or ddk_r54p3)" >&2
        exit 1
        ;;
esac
ICD_JSON="$(realpath "$ICD_JSON")"

WINE_BIN="${WINE_BIN:-wine}"
if ! command -v "$WINE_BIN" >/dev/null 2>&1; then
    echo "ERROR: wine binary not found: $WINE_BIN" >&2
    exit 1
fi

export PANTHOR_EXEC_BACKEND="${PANTHOR_EXEC_BACKEND:-valhall2spirv}"
export PANTHOR_EXEC_DEBUG="${PANTHOR_EXEC_DEBUG:-0}"

# Auto-detect a hardware Vulkan host ICD when VULKEND_HOST_ICD is unset (or "auto")
# and a DRM render node exists; fall back to Lavapipe only when no hardware ICD is found.
_icd_source="env"
if [[ -z "${VULKEND_HOST_ICD:-}" || "${VULKEND_HOST_ICD:-}" == "auto" ]]; then
    _detected_icd=""
    if ls /dev/dri/renderD* >/dev/null 2>&1; then
        for _cand in \
            /usr/lib/x86_64-linux-gnu/libvulkan_radeon.so \
            /usr/lib64/libvulkan_radeon.so \
            /usr/lib/libvulkan_radeon.so \
            /usr/lib/x86_64-linux-gnu/libvulkan_intel.so \
            /usr/lib64/libvulkan_intel.so \
            /usr/lib/libvulkan_intel.so \
            /usr/lib/x86_64-linux-gnu/libvulkan_intel_hasvk.so \
            /usr/lib/x86_64-linux-gnu/libvulkan_nouveau.so \
            /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0 \
            /usr/lib64/libGLX_nvidia.so.0; do
            if [[ -f "$_cand" ]]; then
                _detected_icd="$_cand"
                break
            fi
        done
    fi
    if [[ -n "$_detected_icd" ]]; then
        export VULKEND_HOST_ICD="$_detected_icd"
        _icd_source="auto-detected"
    else
        export VULKEND_HOST_ICD="/usr/lib/x86_64-linux-gnu/libvulkan_lvp.so"
        _icd_source="fallback"
        echo "[run_dxvk_app] WARNING: no hardware host Vulkan ICD found (or no /dev/dri/renderD*); falling back to Lavapipe CPU rasterizer ($VULKEND_HOST_ICD). Set VULKEND_HOST_ICD=<path> to override." >&2
    fi
else
    export VULKEND_HOST_ICD
    if [[ "$VULKEND_HOST_ICD" == *libvulkan_lvp.so* ]]; then
        echo "[run_dxvk_app] WARNING: VULKEND_HOST_ICD=$VULKEND_HOST_ICD (inherited from environment) is Lavapipe CPU software rasterizer! Run with VULKEND_HOST_ICD=auto or unset VULKEND_HOST_ICD for hardware GPU acceleration." >&2
    fi
fi

# Implicit layer discovery: use ONLY VK_ADD_IMPLICIT_LAYER_PATH (never overwrite
# VK_IMPLICIT_LAYER_PATH) so Khronos loader preserves system AND user-local
# (~/.local/share/vulkan/implicit_layer.d) implicit layers such as dxvk_mali_compat.
if [[ "${VULKEND_WSI_HOST_PRESENT:-0}" == "1" ]]; then
    _wsi_layer_dir="$REPO_ROOT/build/tools/wsi_host_present_layer"
    if [[ -d "$_wsi_layer_dir" ]]; then
        if [[ ":${VK_ADD_IMPLICIT_LAYER_PATH:-}:" != *":$_wsi_layer_dir:"* ]]; then
            export VK_ADD_IMPLICIT_LAYER_PATH="${_wsi_layer_dir}${VK_ADD_IMPLICIT_LAYER_PATH:+:$VK_ADD_IMPLICIT_LAYER_PATH}"
        fi
    fi
fi
export MALI_EMU_LOG_LEVEL="${MALI_EMU_LOG_LEVEL:-warn}"
export MALI_EMU_UNWIND_ON_ERROR="${MALI_EMU_UNWIND_ON_ERROR:-1}"
export PAN_I_WANT_A_BROKEN_VULKAN_DRIVER="${PAN_I_WANT_A_BROKEN_VULKAN_DRIVER:-1}"
export PANVK_DEBUG="${PANVK_DEBUG:-linear,noafbc,wsi_no_afbc}"
export VULKEND_DEMAND_D2H="${VULKEND_DEMAND_D2H:-1}"
export VULKEND_SPV_DISK_CACHE="${VULKEND_SPV_DISK_CACHE:-0}"
export VULKEND_SPIRV_OPT="${VULKEND_SPIRV_OPT:-0}"
export VK_ICD_FILENAMES="$ICD_JSON"
export PANTHOR_EMU_FW_DIR="${PANTHOR_EMU_FW_DIR:-$REPO_ROOT/firmware}"
export LD_PRELOAD="$EMU_SO${LD_PRELOAD:+:$LD_PRELOAD}"

# Wine + DXVK defaults
export WINEPREFIX="${WINEPREFIX:-$HOME/.wine}"
export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:-d3d11,d3d10core,d3d10,d3d10_1,d3d9,dxgi=n,b}"
export ENABLE_DXVK_MALI_COMPAT_LAYER="${ENABLE_DXVK_MALI_COMPAT_LAYER:-1}"
export ENABLE_BCN_COMPUTE="${ENABLE_BCN_COMPUTE:-1}"
export DXVK_LOG_LEVEL="${DXVK_LOG_LEVEL:-info}"
export DXVK_LOG_PATH="${DXVK_LOG_PATH:-$REPO_ROOT/build/dxvk_logs}"
export DXVK_HUD="${DXVK_HUD:-devinfo,fps}"

if [[ "$DXVK_LOG_PATH" != "none" ]]; then
    mkdir -p "$DXVK_LOG_PATH"
fi

# Guaranteed DXVK 1.10.3 uncapped VSync override (DXVK_CONFIG env var alone
# can be missed on swapchain recreation; DXVK_CONFIG_FILE is always honored).
if [[ "${VULKEND_UNCAPPED:-0}" == "1" || "${DXVK_UNCAPPED:-0}" == "1" ]]; then
    if [[ -z "${DXVK_CONFIG_FILE:-}" ]]; then
        _uncap_dir="$REPO_ROOT/build"
        mkdir -p "$_uncap_dir"
        export DXVK_CONFIG_FILE="$_uncap_dir/dxvk_uncapped.conf"
        printf "dxgi.syncInterval = 0\nd3d9.presentInterval = 0\n" > "$DXVK_CONFIG_FILE"
    fi
    export DXVK_CONFIG="${DXVK_CONFIG:-dxgi.syncInterval = 0}"
    echo "[run_dxvk_app] UNCAPPED=1 DXVK_CONFIG_FILE=$DXVK_CONFIG_FILE" >&2
fi

echo "[run_dxvk_app] EXE=$APP_EXE" >&2
echo "[run_dxvk_app] PANTHOR_DRIVER=$PANTHOR_DRIVER" >&2
echo "[run_dxvk_app] WINE=$WINE_BIN WINEPREFIX=$WINEPREFIX" >&2
echo "[run_dxvk_app] VK_ICD_FILENAMES=$VK_ICD_FILENAMES" >&2
if [[ "$PANTHOR_DRIVER" == "ddk_r54p3" ]]; then
    echo "[run_dxvk_app] MALI_VULKAN_ICD_DDK_SO=$MALI_VULKAN_ICD_DDK_SO" >&2
    echo "[run_dxvk_app] LD_LIBRARY_PATH=$LD_LIBRARY_PATH" >&2
    echo "[run_dxvk_app] VK_ADD_LAYER_PATH=${VK_ADD_LAYER_PATH:-}" >&2
    echo "[run_dxvk_app] VK_INSTANCE_LAYERS=${VK_INSTANCE_LAYERS:-}" >&2
fi
echo "[run_dxvk_app] VULKEND_HOST_ICD=$VULKEND_HOST_ICD (source=$_icd_source)" >&2
if [[ "${VULKEND_WSI_HOST_PRESENT:-0}" == "1" ]]; then
    echo "[run_dxvk_app] VK_ADD_IMPLICIT_LAYER_PATH=${VK_ADD_IMPLICIT_LAYER_PATH:-}" >&2
fi
echo "[run_dxvk_app] PANTHOR_EXEC_BACKEND=$PANTHOR_EXEC_BACKEND PANTHOR_EXEC_DEBUG=$PANTHOR_EXEC_DEBUG" >&2
echo "[run_dxvk_app] PANVK_DEBUG=$PANVK_DEBUG" >&2
echo "[run_dxvk_app] ENABLE_DXVK_MALI_COMPAT_LAYER=$ENABLE_DXVK_MALI_COMPAT_LAYER ENABLE_BCN_COMPUTE=$ENABLE_BCN_COMPUTE" >&2
echo "[run_dxvk_app] MALI_EMU_LOG_LEVEL=$MALI_EMU_LOG_LEVEL" >&2
echo "[run_dxvk_app] LD_PRELOAD=$LD_PRELOAD" >&2
echo "[run_dxvk_app] DXVK_LOG_PATH=$DXVK_LOG_PATH" >&2

# Note: do not preload libpanthor_emu into wineserver if it already exists or if it is started fresh
# unnecessarily, or let it inherit if needed; run the exe directly via wine.
exec "$WINE_BIN" "$APP_EXE" "$@"

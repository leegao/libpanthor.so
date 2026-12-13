# libpanthor.so
Usespace (lifted) emulated panthor.ko  "kernel" module for testing/compatibility testing

```bash
MALI_EMU_LOG_LEVEL=trace \
MALI_EMU_UNWIND_ON_ERROR=1 \
PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1 \
VK_ICD_FILENAMES=third_party/prebuilts/vulkan_panfrost/headed/panfrost_devenv_icd.x86_64.json \
PANTHOR_EMU_FW_DIR="$PWD/firmware" \
LD_PRELOAD="$PWD/build/libpanthor_emu.so" \
vulkaninfo
```

---

```bash
DDK_DIR="$PWD/third_party/prebuilts/ddk_r54p3_vulkan_icd"

LD_LIBRARY_PATH="$DDK_DIR" \
MALI_VULKAN_ICD_AUTO_BOOTSTRAP=1 \
MALI_VULKAN_ICD_DDK_SO="$DDK_DIR/libGLES_mali.so" \
VK_LOADER_DEBUG=all \
MALI_SO_DEBUG_FLAGS=15 \
MALI_KBASE_STUB_TRACE=1 \
MALI_BIONIC_LOGCAT=1 \
MALI_AOT_ICD_LOG=1 \
MALI_EMU_LOG_LEVEL=trace \
MALI_EMU_UNWIND_ON_ERROR=1 \
KBASE_EMU_DEBUG=1 \
VK_ICD_FILENAMES="$DDK_DIR/mali_google_r54p3_icd_kbase_direct.x86_64.json" \
LD_PRELOAD="$PWD/build/mali_kbase_ko/libmali_kbase_emu.so" \
vulkaninfo
```

---

```bash
python3 -B tools/run_vk_cts_headless.py --build-dir build --icd both --out-json cts_out.json
```

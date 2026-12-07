# libpanthor.so
Usespace (lifted) emulated panthor.ko  "kernel" module for testing/compatibility testing

```
PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1 \
VK_ICD_FILENAMES=third_party/prebuilts/vulkan_panfrost/headless/panfrost_devenv_icd.x86_64.json \
PANTHOR_EMU_FW_DIR="$PWD/firmware" \
LD_PRELOAD="$PWD/build/libpanthor_emu.so" \
vulkaninfo
```

---

```bash
MALI_EMU_LOG_LEVEL=verbose MALI_EMU_UNWIND_ON_ERROR=1 KBASE_EMU_DEBUG=1 \
VK_ICD_FILENAMES=third_party/prebuilts/ddk_r54p3_vulkan_icd/mali_google_r54p3_icd_uapi.x86_64.json PANTHOR_EMU_FW_DIR="$PWD/firmware" LD_PRELOAD="$PWD/build/mali_kbase_ko/libmali_kbase_emu.so" vkcube
```

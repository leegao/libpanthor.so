# Versioned ARM mali_kbase userspace kernel-driver modules.
# Select active variant via MALI_KBASE_VARIANT (default: AX504X08X-r54p3,
# ARM-reference Valhall Gen-5 r54p3 kernel module). Future Gen-4/older-release
# variants (e.g. VX504X08X-r54p3, AX504X08X-r44p0) can be added as sibling
# directories under mali_kbase_ko/.
set(MALI_KBASE_VARIANT "AX504X08X-r54p3" CACHE STRING
    "Active versioned mali_kbase_ko directory under mali_kbase_ko/")
set(MALI_KBASE_KO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${MALI_KBASE_VARIANT}" PARENT_SCOPE)
add_subdirectory("${MALI_KBASE_VARIANT}")

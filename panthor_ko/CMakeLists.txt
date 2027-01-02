# Source-lifted Linux DRM Panthor userspace kernel-driver library & /dev/dri/renderD128 emulator.
# Shares panthor_host_runtime (src/ukshim_phys_arena.c + src/csf_emu/) with mali_kbase_ko.

set(PANTHOR_UPSTREAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/upstream")
set(PANTHOR_DRV_DIR "${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/panthor")

# Unmodified upstream Linux rbtree linked by panthor_host_runtime (shared with mali_kbase_ko)
add_library(ukshim_rbtree STATIC
    ${PANTHOR_UPSTREAM_DIR}/lib/rbtree.c
)
target_include_directories(ukshim_rbtree PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${PANTHOR_UPSTREAM_DIR}/include
)
target_compile_options(ukshim_rbtree PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers
)

# Virtual Mali CSF GPU model implementing struct panthor_host_abi
add_library(panthor_vgpu STATIC
    src/panthor_vgpu.c
    src/panthor_flat_mmu.c
)
target_include_directories(panthor_vgpu
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src/csf_emu
)
target_compile_options(panthor_vgpu PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers
)
target_link_libraries(panthor_vgpu PUBLIC panthor_host_runtime)

# Unmodified upstream kernel & DRM C sources compiled for x86-64 userspace
add_library(panthor_kernel_lifted STATIC
    src/ukshim_core.c
    ${PANTHOR_UPSTREAM_DIR}/lib/xarray.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/dma-buf/dma-fence.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/dma-buf/dma-resv.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/dma-buf/dma-fence-array.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/dma-buf/dma-fence-chain.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/dma-buf/dma-fence-unwrap.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/dma-buf/sync_file.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/drm_vma_manager.c
    src/ukshim_vfs_file.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/scheduler/sched_rq.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/scheduler/sched_fence.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/scheduler/sched_entity.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/scheduler/sched_main.c
    src/ukshim_drm_gem.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/drm_syncobj.c
    src/ukshim_drm_syncobj.c
    src/ukshim_panthor_glue.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/drm_mm.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/drm_exec.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/drm_gpuvm.c
    src/panthor_io_pgtable_dispatch.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/iommu/io-pgtable-arm.c
    src/panthor_flat_io_pgtable.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/drm_managed.c
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/drm_cache.c
    ${PANTHOR_DRV_DIR}/panthor_hw.c
    ${PANTHOR_DRV_DIR}/panthor_gpu.c
    ${PANTHOR_DRV_DIR}/panthor_pwr.c
    ${PANTHOR_DRV_DIR}/panthor_mmu.c
    ${PANTHOR_DRV_DIR}/panthor_fw.c
    ${PANTHOR_DRV_DIR}/panthor_heap.c
    ${PANTHOR_DRV_DIR}/panthor_sched.c
    ${PANTHOR_DRV_DIR}/panthor_device.c
    ${PANTHOR_DRV_DIR}/panthor_drv.c
    ${PANTHOR_DRV_DIR}/panthor_devfreq.c
    ${PANTHOR_DRV_DIR}/panthor_gem.c
)
set_source_files_properties(
    ${PANTHOR_UPSTREAM_DIR}/drivers/gpu/drm/scheduler/sched_main.c
    PROPERTIES COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/shim_include/ukshim_sched_main_fix.h"
)
target_include_directories(panthor_kernel_lifted
    PUBLIC
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
        ${PANTHOR_UPSTREAM_DIR}/include
        ${PANTHOR_UPSTREAM_DIR}/include/uapi
        ${PANTHOR_UPSTREAM_DIR}/drivers/iommu
        ${PANTHOR_DRV_DIR}
)
target_compile_definitions(panthor_kernel_lifted PRIVATE
    CONFIG_ARM_ARCH_TIMER=1
    CONFIG_IOMMU_IO_PGTABLE_LPAE=1
)
target_compile_options(panthor_kernel_lifted PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare
    -Wno-missing-field-initializers -Wno-pointer-arith -Wno-unused-function
)
target_link_libraries(panthor_kernel_lifted PUBLIC panthor_vgpu panthor_host_runtime)

# Aggregate interface target
add_library(panthor_lifted INTERFACE)
target_link_libraries(panthor_lifted INTERFACE panthor_kernel_lifted panthor_vgpu panthor_host_runtime)

# Userspace DRM/IOCTL kernel bridge (static, safe for direct linking / basedpan)
add_library(panthor_emu_core STATIC
    src/panthor_emu_kernel_bridge.c
)
target_include_directories(panthor_emu_core
    PUBLIC
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
        ${PANTHOR_UPSTREAM_DIR}/include
        ${PANTHOR_UPSTREAM_DIR}/include/uapi
        ${PANTHOR_DRV_DIR}
)
target_compile_definitions(panthor_emu_core PRIVATE
    PANTHOR_DEFAULT_FW_DIR="${CMAKE_SOURCE_DIR}/firmware"
)
target_compile_options(panthor_emu_core PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers
)
target_link_libraries(panthor_emu_core PUBLIC panthor_lifted)

# LD_PRELOAD shared library (`build/libpanthor_emu.so`) for unmodified Mesa libvulkan_panfrost.so
add_library(panthor_emu SHARED
    src/panthor_emu_preload.c
)
set_target_properties(panthor_emu PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
target_include_directories(panthor_emu PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(panthor_emu PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare
)
target_link_libraries(panthor_emu PRIVATE panthor_emu_core dl pthread)

# Panthor unit tests
add_executable(test_uapi_audit tests/test_uapi_audit.c)
target_link_libraries(test_uapi_audit PRIVATE panthor_lifted)
add_test(NAME test_uapi_audit COMMAND test_uapi_audit)

add_executable(test_lpae_pgtable tests/test_lpae_pgtable.c)
target_link_libraries(test_lpae_pgtable PRIVATE panthor_lifted)
add_test(NAME test_lpae_pgtable COMMAND test_lpae_pgtable)
set_tests_properties(test_lpae_pgtable PROPERTIES ENVIRONMENT "PANTHOR_MMU_MODE=strict")

add_executable(test_lpae_tlb_and_arena tests/test_lpae_tlb_and_arena.c)
target_link_libraries(test_lpae_tlb_and_arena PRIVATE panthor_lifted)
add_test(NAME test_lpae_tlb_and_arena COMMAND test_lpae_tlb_and_arena)
set_tests_properties(test_lpae_tlb_and_arena PROPERTIES ENVIRONMENT "PANTHOR_MMU_MODE=strict")

add_executable(test_flat_mmu_intervals tests/test_flat_mmu_intervals.c)
target_link_libraries(test_flat_mmu_intervals PRIVATE panthor_lifted)
add_test(NAME test_flat_mmu_intervals COMMAND test_flat_mmu_intervals)

add_executable(test_panthor_hw_boot tests/test_panthor_hw_boot.c)
target_link_libraries(test_panthor_hw_boot PRIVATE panthor_lifted)
add_test(NAME test_panthor_hw_boot COMMAND test_panthor_hw_boot)

add_executable(test_drm_gpuvm_lpae tests/test_drm_gpuvm_lpae.c)
target_link_libraries(test_drm_gpuvm_lpae PRIVATE panthor_lifted)
add_test(NAME test_drm_gpuvm_lpae COMMAND test_drm_gpuvm_lpae)
set_tests_properties(test_drm_gpuvm_lpae PROPERTIES ENVIRONMENT "PANTHOR_MMU_MODE=strict")

add_executable(test_csf_emu_async_lpae tests/test_csf_emu_async_lpae.c)
target_link_libraries(test_csf_emu_async_lpae PRIVATE panthor_lifted)
add_test(NAME test_csf_emu_async_lpae COMMAND test_csf_emu_async_lpae)

add_executable(test_ukshim_subsystems tests/test_ukshim_subsystems.c)
target_compile_definitions(test_ukshim_subsystems PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_SOURCE_DIR}/firmware"
)
target_link_libraries(test_ukshim_subsystems PRIVATE panthor_lifted)
add_test(NAME test_ukshim_subsystems COMMAND test_ukshim_subsystems)

add_executable(test_upstream_xarray_dmabuf_selftests tests/test_upstream_xarray_dmabuf_selftests.c)
target_link_libraries(test_upstream_xarray_dmabuf_selftests PRIVATE panthor_kernel_lifted)
add_test(NAME test_upstream_xarray_dmabuf_selftests COMMAND test_upstream_xarray_dmabuf_selftests)

add_executable(test_panthor_mmu_fw_boot tests/test_panthor_mmu_fw_boot.c)
target_compile_definitions(test_panthor_mmu_fw_boot PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_SOURCE_DIR}/firmware"
)
target_link_libraries(test_panthor_mmu_fw_boot PRIVATE panthor_lifted)
add_test(NAME test_panthor_mmu_fw_boot COMMAND test_panthor_mmu_fw_boot)

add_executable(test_panthor_group_submit tests/test_panthor_group_submit.c)
target_include_directories(test_panthor_group_submit PRIVATE
    ${PANTHOR_UPSTREAM_DIR}/include/uapi
)
target_compile_definitions(test_panthor_group_submit PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_SOURCE_DIR}/firmware"
)
target_link_libraries(test_panthor_group_submit PRIVATE panthor_emu_core)
add_test(NAME test_panthor_group_submit COMMAND test_panthor_group_submit)
add_test(NAME test_panthor_group_submit_strict COMMAND test_panthor_group_submit)
add_test(NAME test_panthor_group_submit_relaxed COMMAND test_panthor_group_submit)
set_tests_properties(test_panthor_group_submit_strict PROPERTIES ENVIRONMENT "PANTHOR_MMU_MODE=strict;PANTHOR_EMU_FW_DIR=${CMAKE_SOURCE_DIR}/firmware")
set_tests_properties(test_panthor_group_submit_relaxed PROPERTIES ENVIRONMENT "PANTHOR_MMU_MODE=relaxed;PANTHOR_EMU_FW_DIR=${CMAKE_SOURCE_DIR}/firmware")

add_executable(test_v162_drain_csf_cpu tests/test_v162_drain_csf_cpu.c)
target_include_directories(test_v162_drain_csf_cpu PRIVATE
    ${PANTHOR_UPSTREAM_DIR}/include/uapi
)
target_compile_definitions(test_v162_drain_csf_cpu PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_SOURCE_DIR}/firmware"
)
target_link_libraries(test_v162_drain_csf_cpu PRIVATE panthor_emu_core pthread)
add_test(NAME test_v162_drain_csf_cpu COMMAND test_v162_drain_csf_cpu)

add_executable(test_semantic_audit_regressions tests/test_semantic_audit_regressions.c)
target_link_libraries(test_semantic_audit_regressions PRIVATE panthor_lifted pthread)
add_test(NAME test_semantic_audit_regressions COMMAND test_semantic_audit_regressions)

add_executable(test_wsi_prime_syncobj_dump tests/test_wsi_prime_syncobj_dump.c)
target_include_directories(test_wsi_prime_syncobj_dump PRIVATE
    ${PANTHOR_UPSTREAM_DIR}/include/uapi
)
target_compile_definitions(test_wsi_prime_syncobj_dump PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_SOURCE_DIR}/firmware"
)
target_link_libraries(test_wsi_prime_syncobj_dump PRIVATE panthor_emu_core)
add_test(NAME test_wsi_prime_syncobj_dump COMMAND test_wsi_prime_syncobj_dump)

add_executable(test_uapi_panthor_v18_vkmark_host_mirror tests/test_uapi_panthor_v18_vkmark_host_mirror.cpp)
target_include_directories(test_uapi_panthor_v18_vkmark_host_mirror PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PANTHOR_UPSTREAM_DIR}/include/uapi
)
target_compile_definitions(test_uapi_panthor_v18_vkmark_host_mirror PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_SOURCE_DIR}/firmware"
)
target_link_libraries(test_uapi_panthor_v18_vkmark_host_mirror PRIVATE panthor_emu_core pthread)
add_test(NAME test_uapi_panthor_v18_vkmark_host_mirror COMMAND test_uapi_panthor_v18_vkmark_host_mirror)

add_executable(test_v25_panthor_lifted tests/test_v25_panthor_lifted.c)
target_link_libraries(test_v25_panthor_lifted PRIVATE panthor_lifted)
add_test(NAME test_v25_panthor_lifted COMMAND test_v25_panthor_lifted)

set_tests_properties(
    test_csf_emu_async_lpae
    test_panthor_mmu_fw_boot
    PROPERTIES
        ENVIRONMENT "PANTHOR_MMU_MODE=strict;PANTHOR_EMU_FW_DIR=${CMAKE_SOURCE_DIR}/firmware"
)
set_tests_properties(
    test_panthor_group_submit
    test_v162_drain_csf_cpu
    test_semantic_audit_regressions
    test_wsi_prime_syncobj_dump
    test_uapi_panthor_v18_vkmark_host_mirror
    test_v25_panthor_lifted
    PROPERTIES
        ENVIRONMENT "PANTHOR_EMU_FW_DIR=${CMAKE_SOURCE_DIR}/firmware"
)

add_executable(test_v91_preload_rtld_local tests/test_v91_preload_rtld_local.c)
target_link_libraries(test_v91_preload_rtld_local PRIVATE dl)
add_dependencies(test_v91_preload_rtld_local panthor_emu)
add_test(NAME test_v91_preload_rtld_local COMMAND test_v91_preload_rtld_local)
set_tests_properties(test_v91_preload_rtld_local PROPERTIES
    ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:panthor_emu>;PANTHOR_EMU_FW_DIR=${CMAKE_SOURCE_DIR}/firmware"
)

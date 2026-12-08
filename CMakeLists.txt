cmake_minimum_required(VERSION 3.20)
project(panthor_lifted LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
enable_testing()

set(PANTHOR_KERNEL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset")
set(PANTHOR_DRV_DIR "${PANTHOR_KERNEL_ROOT}/drivers/gpu/drm/panthor")
set(CSF_EMU_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/csf_emu")

# Target 1: Pure userspace host runtime + Virtual GPU + Lifted CSF FW (csf_emu)
# Strictly isolated from kernel_subset/include to avoid glibc/kernel header collisions.
# Standalone valhall2spirv subproject (override VALHALL2SPIRV_DIR to drop in an external repo)
set(VALHALL2SPIRV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/valhall2spirv" CACHE PATH
    "Path to valhall2spirv subproject")
add_subdirectory("${VALHALL2SPIRV_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/valhall2spirv")

add_library(panthor_host_runtime STATIC
    ukshim/src/ukshim_phys_arena.c
    src/mali_emu_log.c
    src/mali_uapi_recorder.c
    src/panthor_vgpu.c
    ${CSF_EMU_DIR}/lifted_csffw.c
    ${CSF_EMU_DIR}/csffw_dump.c
    ${CSF_EMU_DIR}/valhall_exec.c
)
target_include_directories(panthor_host_runtime
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CSF_EMU_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/ukshim/include
)
target_compile_options(panthor_host_runtime PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers
)
add_library(ukshim_rbtree STATIC
    ${PANTHOR_KERNEL_ROOT}/lib/rbtree.c
)
target_include_directories(ukshim_rbtree PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/ukshim/include
    ${PANTHOR_KERNEL_ROOT}/include
)
target_compile_options(ukshim_rbtree PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers
)
target_link_libraries(panthor_host_runtime PUBLIC pthread ${CMAKE_DL_LIBS} valhall2spirv ukshim_rbtree)

# Target 2: Unmodified upstream kernel & DRM C sources compiled for x86-64 userspace
add_library(panthor_kernel_lifted STATIC
    ukshim/src/ukshim_core.c
    kernel_subset/lib/xarray.c
    kernel_subset/drivers/dma-buf/dma-fence.c
    kernel_subset/drivers/dma-buf/dma-resv.c
    kernel_subset/drivers/dma-buf/dma-fence-array.c
    kernel_subset/drivers/dma-buf/dma-fence-chain.c
    kernel_subset/drivers/dma-buf/dma-fence-unwrap.c
  kernel_subset/drivers/dma-buf/sync_file.c
  kernel_subset/drivers/gpu/drm/drm_vma_manager.c
  ukshim/src/ukshim_vfs_file.c
    kernel_subset/drivers/gpu/drm/scheduler/sched_rq.c
    kernel_subset/drivers/gpu/drm/scheduler/sched_fence.c
    kernel_subset/drivers/gpu/drm/scheduler/sched_entity.c
    kernel_subset/drivers/gpu/drm/scheduler/sched_main.c
    ukshim/src/ukshim_drm_gem.c
    kernel_subset/drivers/gpu/drm/drm_syncobj.c
    ukshim/src/ukshim_drm_syncobj.c
    ukshim/src/ukshim_panthor_glue.c
    ${PANTHOR_KERNEL_ROOT}/drivers/gpu/drm/drm_mm.c
    ${PANTHOR_KERNEL_ROOT}/drivers/gpu/drm/drm_exec.c
    ${PANTHOR_KERNEL_ROOT}/drivers/gpu/drm/drm_gpuvm.c
    ${PANTHOR_KERNEL_ROOT}/drivers/iommu/io-pgtable.c
    ${PANTHOR_KERNEL_ROOT}/drivers/iommu/io-pgtable-arm.c
    ${PANTHOR_KERNEL_ROOT}/drivers/gpu/drm/drm_managed.c
    ${PANTHOR_KERNEL_ROOT}/drivers/gpu/drm/drm_cache.c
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
set_source_files_properties(kernel_subset/drivers/gpu/drm/scheduler/sched_main.c PROPERTIES COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/ukshim/include/ukshim_sched_main_fix.h")
target_include_directories(panthor_kernel_lifted
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/ukshim/include
        ${PANTHOR_KERNEL_ROOT}/include
        ${PANTHOR_KERNEL_ROOT}/include/uapi
        ${PANTHOR_KERNEL_ROOT}/drivers/iommu
        ${PANTHOR_DRV_DIR}
)
target_compile_definitions(panthor_kernel_lifted PRIVATE CONFIG_ARM_ARCH_TIMER=1 CONFIG_IOMMU_IO_PGTABLE_LPAE=1)
target_compile_options(panthor_kernel_lifted PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare
    -Wno-missing-field-initializers -Wno-pointer-arith -Wno-unused-function
)
target_link_libraries(panthor_kernel_lifted PUBLIC panthor_host_runtime)

# Aggregate interface target
add_library(panthor_lifted INTERFACE)
target_link_libraries(panthor_lifted INTERFACE panthor_kernel_lifted panthor_host_runtime)


# Target 3: Userspace DRM/IOCTL kernel bridge (static, safe for direct linking / basedpan)
add_library(panthor_emu_core STATIC
    src/panthor_emu_kernel_bridge.c
)
target_include_directories(panthor_emu_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/ukshim/include
        ${PANTHOR_KERNEL_ROOT}/include
        ${PANTHOR_KERNEL_ROOT}/include/uapi
        ${PANTHOR_DRV_DIR}
)
target_compile_definitions(panthor_emu_core PRIVATE
    PANTHOR_DEFAULT_FW_DIR="${CMAKE_CURRENT_SOURCE_DIR}/firmware"
)
target_compile_options(panthor_emu_core PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers
)
target_link_libraries(panthor_emu_core PUBLIC panthor_lifted)

# Target 4: LD_PRELOAD shared library (`libpanthor_emu.so`) for unmodified Mesa libvulkan_panfrost.so
add_library(panthor_emu SHARED
    src/panthor_emu_preload.c
)
target_include_directories(panthor_emu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(panthor_emu PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare
)
target_link_libraries(panthor_emu PRIVATE panthor_emu_core dl pthread)

add_executable(test_uapi_audit tests/test_uapi_audit.c)
target_link_libraries(test_uapi_audit PRIVATE panthor_lifted)
add_test(NAME test_uapi_audit COMMAND test_uapi_audit)

add_executable(test_lpae_pgtable tests/test_lpae_pgtable.c)
target_link_libraries(test_lpae_pgtable PRIVATE panthor_lifted)
add_test(NAME test_lpae_pgtable COMMAND test_lpae_pgtable)

add_executable(test_panthor_hw_boot tests/test_panthor_hw_boot.c)
target_link_libraries(test_panthor_hw_boot PRIVATE panthor_lifted)
add_test(NAME test_panthor_hw_boot COMMAND test_panthor_hw_boot)

add_executable(test_drm_gpuvm_lpae tests/test_drm_gpuvm_lpae.c)
target_link_libraries(test_drm_gpuvm_lpae PRIVATE panthor_lifted)
add_test(NAME test_drm_gpuvm_lpae COMMAND test_drm_gpuvm_lpae)

add_executable(test_csf_emu_async_lpae tests/test_csf_emu_async_lpae.c)
target_link_libraries(test_csf_emu_async_lpae PRIVATE panthor_lifted)
add_test(NAME test_csf_emu_async_lpae COMMAND test_csf_emu_async_lpae)

add_executable(test_ukshim_subsystems tests/test_ukshim_subsystems.c)
target_compile_definitions(test_ukshim_subsystems PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_CURRENT_SOURCE_DIR}/firmware"
)
target_link_libraries(test_ukshim_subsystems PRIVATE panthor_lifted)
add_test(NAME test_ukshim_subsystems COMMAND test_ukshim_subsystems)

add_executable(test_upstream_xarray_dmabuf_selftests tests/test_upstream_xarray_dmabuf_selftests.c)
target_link_libraries(test_upstream_xarray_dmabuf_selftests PRIVATE panthor_kernel_lifted)
add_test(NAME test_upstream_xarray_dmabuf_selftests COMMAND test_upstream_xarray_dmabuf_selftests)

add_executable(test_panthor_mmu_fw_boot tests/test_panthor_mmu_fw_boot.c)
target_compile_definitions(test_panthor_mmu_fw_boot PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_CURRENT_SOURCE_DIR}/firmware"
)
target_link_libraries(test_panthor_mmu_fw_boot PRIVATE panthor_lifted)
add_test(NAME test_panthor_mmu_fw_boot COMMAND test_panthor_mmu_fw_boot)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME test_diff_equiv_traces
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_diff_equiv_traces.py
)

add_executable(test_panthor_group_submit tests/test_panthor_group_submit.c)
target_include_directories(test_panthor_group_submit PRIVATE
    ${PANTHOR_KERNEL_ROOT}/include/uapi
)
target_compile_definitions(test_panthor_group_submit PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_CURRENT_SOURCE_DIR}/firmware"
)
target_link_libraries(test_panthor_group_submit PRIVATE panthor_emu_core)
add_test(NAME test_panthor_group_submit COMMAND test_panthor_group_submit)

add_executable(test_semantic_audit_regressions tests/test_semantic_audit_regressions.c)
target_link_libraries(test_semantic_audit_regressions PRIVATE panthor_lifted pthread)
add_test(NAME test_semantic_audit_regressions COMMAND test_semantic_audit_regressions)


add_executable(test_wsi_prime_syncobj_dump tests/test_wsi_prime_syncobj_dump.c)
target_include_directories(test_wsi_prime_syncobj_dump PRIVATE
    ${PANTHOR_KERNEL_ROOT}/include/uapi
)
target_compile_definitions(test_wsi_prime_syncobj_dump PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_CURRENT_SOURCE_DIR}/firmware"
)
target_link_libraries(test_wsi_prime_syncobj_dump PRIVATE panthor_emu_core)
add_test(NAME test_wsi_prime_syncobj_dump COMMAND test_wsi_prime_syncobj_dump)

# ARM mali_kbase r54p3 userspace kernel-driver library & /dev/mali0 emulator
add_subdirectory(mali_kbase_ko)

add_executable(test_m5_kbase_gpuprops_valhall_exec
    tests/test_m5_kbase_gpuprops_valhall_exec.c
)
target_link_libraries(test_m5_kbase_gpuprops_valhall_exec PRIVATE mali_kbase_ko panthor_kernel_lifted panthor_host_runtime)
add_test(NAME test_m5_kbase_gpuprops_valhall_exec COMMAND test_m5_kbase_gpuprops_valhall_exec)

add_executable(test_m6_valhall_jit_kbase_core
    tests/test_m6_valhall_jit_kbase_core.c
)
target_link_libraries(test_m6_valhall_jit_kbase_core PRIVATE mali_kbase_ko panthor_kernel_lifted panthor_host_runtime)
add_test(NAME test_m6_valhall_jit_kbase_core COMMAND test_m6_valhall_jit_kbase_core)

add_executable(test_m7_subproject_fp32_gfx_kbase
    tests/test_m7_subproject_fp32_gfx_kbase.c
)
target_link_libraries(test_m7_subproject_fp32_gfx_kbase PRIVATE mali_kbase_ko panthor_kernel_lifted panthor_host_runtime m)
add_test(NAME test_m7_subproject_fp32_gfx_kbase COMMAND test_m7_subproject_fp32_gfx_kbase)

add_executable(test_m8_kbase_sync_uapi_audit
    tests/test_m8_kbase_sync_uapi_audit.c
)
target_compile_definitions(test_m8_kbase_sync_uapi_audit PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_CURRENT_SOURCE_DIR}/firmware"
)
target_link_libraries(test_m8_kbase_sync_uapi_audit PRIVATE mali_kbase_ko panthor_emu_core panthor_kernel_lifted panthor_host_runtime)
add_test(NAME test_m8_kbase_sync_uapi_audit COMMAND test_m8_kbase_sync_uapi_audit)

add_executable(test_m9_unified_log_syncobj_bridge
    tests/test_m9_unified_log_syncobj_bridge.c
)
target_compile_definitions(test_m9_unified_log_syncobj_bridge PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_CURRENT_SOURCE_DIR}/firmware"
)
target_link_libraries(test_m9_unified_log_syncobj_bridge PRIVATE mali_kbase_ko panthor_emu_core panthor_kernel_lifted panthor_host_runtime)
add_test(NAME test_m9_unified_log_syncobj_bridge COMMAND test_m9_unified_log_syncobj_bridge)

add_executable(test_m10_syncfile_kbase_direct tests/test_m10_syncfile_kbase_direct.c)
target_include_directories(test_m10_syncfile_kbase_direct PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/ukshim/include
    ${CMAKE_SOURCE_DIR}/mali_kbase_ko/include
    ${CMAKE_SOURCE_DIR}/third_party/csf_emu
)
target_link_libraries(test_m10_syncfile_kbase_direct PRIVATE
    panthor_emu_core mali_kbase_ko pthread dl
)
add_test(NAME test_m10_syncfile_kbase_direct COMMAND test_m10_syncfile_kbase_direct)


add_executable(uapi_replay tools/uapi_replay.c)
target_link_libraries(uapi_replay PRIVATE mali_kbase_ko panthor_host_runtime)

add_executable(test_m11_csf_logic_kbase_replay tests/test_m11_csf_logic_kbase_replay.c)
target_link_libraries(test_m11_csf_logic_kbase_replay PRIVATE mali_kbase_ko panthor_host_runtime)
add_test(NAME test_m11_csf_logic_kbase_replay COMMAND test_m11_csf_logic_kbase_replay)

# E2E UAPI Coverage Tests (tests/uapi_coverage/test_uapi_*.cpp)
foreach(t IN ITEMS
    test_uapi_panthor_core_bo_vm
    test_uapi_panthor_csf_sync_prime
)
    add_executable(${t} tests/uapi_coverage/${t}.cpp)
    target_include_directories(${t} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/include/uapi
    )
    target_link_libraries(${t} PRIVATE panthor_emu_core)
    add_test(NAME ${t} COMMAND ${t})
endforeach()

foreach(t IN ITEMS
    test_uapi_kbase_core_mem
    test_uapi_kbase_csf_kcpu_sync
)
    add_executable(${t} tests/uapi_coverage/${t}.cpp)
    target_include_directories(${t} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include
        ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include/uapi
    )
    target_link_libraries(${t} PRIVATE mali_kbase_ko)
    add_test(NAME ${t} COMMAND ${t})
endforeach()

# Panthor UAPI CTS Suite (tests/uapi_coverage/panthor_cts/test_uapi_*.cpp)
foreach(t IN ITEMS
    test_uapi_panthor_drm_core_caps
    test_uapi_panthor_dev_query
    test_uapi_panthor_bo_lifecycle
    test_uapi_panthor_vm_bind_sync
    test_uapi_panthor_vm_bind_async
    test_uapi_panthor_tiler_heap
    test_uapi_panthor_group_submit
    test_uapi_panthor_prime_dmabuf
    test_uapi_panthor_syncobj_binary
    test_uapi_panthor_syncobj_timeline
    test_uapi_panthor_gem_devfreq_lifecycle
    test_uapi_panthor_xarray_dma_resv
    test_uapi_panthor_dmabuf_sync_and_faults
  test_uapi_panthor_vkmark_sync_and_fault
)
    add_executable(${t} tests/uapi_coverage/panthor_cts/${t}.cpp)
    target_include_directories(${t} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/include/uapi
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/uapi_coverage/panthor_cts
    )
    target_link_libraries(${t} PRIVATE panthor_emu_core)
    add_test(NAME ${t} COMMAND ${t})
endforeach()

# ARM mali_kbase r54p3 UAPI CTS Suite (tests/uapi_coverage/mali_kbase_cts/test_uapi_*.cpp)
foreach(t IN ITEMS
    test_uapi_kbase_version_context
    test_uapi_kbase_mem_alloc_lifecycle
    test_uapi_kbase_mem_import_alias_lookup
    test_uapi_kbase_mem_jit_exec_profile
    test_uapi_kbase_csf_glb_group
    test_uapi_kbase_csf_queue_exec
    test_uapi_kbase_csf_tiler_heap
    test_uapi_kbase_kcpu_sync_stream
    test_uapi_kbase_tlstream_prfcnt
    test_uapi_kbase_sync_event_lifecycle
    test_uapi_kbase_mgm_mmu_mem_stress
    test_uapi_kbase_timeinfo_regtrack
    test_uapi_kbase_kcpu_timeinfo_gaps
    test_uapi_kbase_v17_regtrack_allocex_dump
)
    add_executable(${t} tests/uapi_coverage/mali_kbase_cts/${t}.cpp)
    target_include_directories(${t} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include
        ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include/uapi
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/uapi_coverage/mali_kbase_cts
    )
    target_link_libraries(${t} PRIVATE mali_kbase_ko)
    add_test(NAME ${t} COMMAND ${t})
endforeach()

add_executable(test_uapi_panthor_v18_vkmark_host_mirror tests/test_uapi_panthor_v18_vkmark_host_mirror.cpp)
target_include_directories(test_uapi_panthor_v18_vkmark_host_mirror PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PANTHOR_KERNEL_ROOT}/include/uapi
)
target_compile_definitions(test_uapi_panthor_v18_vkmark_host_mirror PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_CURRENT_SOURCE_DIR}/firmware"
)
target_link_libraries(test_uapi_panthor_v18_vkmark_host_mirror PRIVATE panthor_emu_core pthread)
add_test(NAME test_uapi_panthor_v18_vkmark_host_mirror COMMAND test_uapi_panthor_v18_vkmark_host_mirror)

# Standalone headless WSI no-op Vulkan layer (decoupled from panthor_ko & mali_kbase_ko)
add_subdirectory(tools/wsi_noop_layer)

add_executable(test_v19_watch_va_cqs tests/test_v19_watch_va_cqs.cpp)
target_include_directories(test_v19_watch_va_cqs PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/csf_emu
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include/uapi
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/uapi_coverage/mali_kbase_cts
)
target_link_libraries(test_v19_watch_va_cqs PRIVATE mali_kbase_ko panthor_host_runtime pthread)
add_test(NAME test_v19_watch_va_cqs COMMAND test_v19_watch_va_cqs)

add_executable(test_v21_uapi_recorder_and_ioctls tests/test_v21_uapi_recorder_and_ioctls.cpp)
target_include_directories(test_v21_uapi_recorder_and_ioctls PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PANTHOR_KERNEL_ROOT}/include/uapi
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include/uapi
)
target_compile_definitions(test_v21_uapi_recorder_and_ioctls PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_CURRENT_SOURCE_DIR}/firmware"
)
target_link_libraries(test_v21_uapi_recorder_and_ioctls PRIVATE panthor_emu_core pthread)
add_test(NAME test_v21_uapi_recorder_and_ioctls COMMAND test_v21_uapi_recorder_and_ioctls)

add_test(NAME test_gen_uapi_ioctl_headers_check
    COMMAND ${Python3_EXECUTABLE} -B -m tools.gen_uapi_ioctl_headers --check
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(test_v21_vkcts_regressions tests/test_v21_vkcts_regressions.cpp)
target_include_directories(test_v21_vkcts_regressions PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PANTHOR_KERNEL_ROOT}/include/uapi
    ${CMAKE_CURRENT_SOURCE_DIR}/ukshim/include
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include/uapi
)
target_compile_definitions(test_v21_vkcts_regressions PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_CURRENT_SOURCE_DIR}/firmware"
)
target_link_libraries(test_v21_vkcts_regressions PRIVATE panthor_emu_core mali_kbase_ko pthread)
add_test(NAME test_v21_vkcts_regressions COMMAND test_v21_vkcts_regressions)

add_executable(test_v22_kbase_preload_dup_and_stress tests/test_v22_kbase_preload_dup_and_stress.cpp)
target_include_directories(test_v22_kbase_preload_dup_and_stress PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include/uapi
)
target_compile_definitions(test_v22_kbase_preload_dup_and_stress PRIVATE
    KBASE_EMU_SO_PATH="$<TARGET_FILE:mali_kbase_emu>"
)
target_link_libraries(test_v22_kbase_preload_dup_and_stress PRIVATE mali_kbase_ko dl pthread)
add_dependencies(test_v22_kbase_preload_dup_and_stress mali_kbase_emu)
add_test(NAME test_v22_kbase_preload_dup_and_stress COMMAND test_v22_kbase_preload_dup_and_stress)

add_executable(test_v23_kbase_extmem_sync_and_mmu_fault tests/test_v23_kbase_extmem_sync_and_mmu_fault.cpp)
target_include_directories(test_v23_kbase_extmem_sync_and_mmu_fault PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include/uapi
)
target_compile_definitions(test_v23_kbase_extmem_sync_and_mmu_fault PRIVATE
    KBASE_EMU_SO_PATH="$<TARGET_FILE:mali_kbase_emu>"
    PANTHOR_EMU_SO_PATH="$<TARGET_FILE:panthor_emu>"
)
target_link_libraries(test_v23_kbase_extmem_sync_and_mmu_fault PRIVATE mali_kbase_ko panthor_host_runtime dl pthread)
add_dependencies(test_v23_kbase_extmem_sync_and_mmu_fault mali_kbase_emu panthor_emu)
add_test(NAME test_v23_kbase_extmem_sync_and_mmu_fault COMMAND test_v23_kbase_extmem_sync_and_mmu_fault)

add_test(NAME test_audit_preload_parity
    COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tools/audit_preload_parity.py
            --repo-root ${CMAKE_CURRENT_SOURCE_DIR}
            --build-dir ${CMAKE_BINARY_DIR}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(test_v25_panthor_lifted tests/test_v25_panthor_lifted.c)
target_link_libraries(test_v25_panthor_lifted PRIVATE panthor_lifted)
add_test(NAME test_v25_panthor_lifted COMMAND test_v25_panthor_lifted)

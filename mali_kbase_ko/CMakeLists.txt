# ARM mali_kbase r54p3 userspace kernel-driver library & /dev/mali0 emulator.
# Shares panthor_host_runtime (ukshim_phys_arena + third_party/csf_emu/lifted_csffw.c)
# with panthor_ko to prevent drift across the two Mali kernel UAPIs.

add_library(mali_kbase_ko STATIC
    src/kbase_ko_host_abi_default.c
    src/kbase_ko_device.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_cache_policy.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_disjoint_events.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_fence_ops.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_gpuprops.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_hw.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_mem_pool.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_mem_pool_group.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_sync.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_sync_common.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_sync_file.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_native_mgm.c
    kernel_subset/drivers/gpu/arm/midgard/mmu/mali_kbase_mmu_mode_aarch64.c
    kernel_subset/drivers/gpu/arm/midgard/mmu/mali_kbase_mmu_faults_decoder.c
    kernel_subset/drivers/gpu/arm/midgard/mmu/mali_kbase_mmu_faults_decoder_luts.c
    kernel_subset/drivers/gpu/arm/midgard/mmu/backend/mali_kbase_mmu_faults_decoder_luts_csf.c
    kernel_subset/drivers/gpu/arm/midgard/mmu/backend/mali_kbase_mmu_csf.c
    kernel_subset/drivers/gpu/arm/midgard/mmu/mali_kbase_mmu_hw_direct.c
    kernel_subset/drivers/gpu/arm/midgard/device/mali_kbase_device_hw.c
    kernel_subset/drivers/gpu/arm/midgard/gpu/mali_kbase_gpu.c
    kernel_subset/drivers/gpu/arm/midgard/gpu/backend/mali_kbase_gpu_fault_csf.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_event.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_heap_context_alloc.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_util.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_tiler_heap.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_tiler_heap_reclaim.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_csg.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_cpu_queue.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_kcpu.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_time.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_reg_track.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_mem_migrate.c
    kernel_subset/drivers/gpu/arm/midgard/context/mali_kbase_context.c
    kernel_subset/drivers/gpu/arm/midgard/context/backend/mali_kbase_context_csf.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_io.c
    kernel_subset/drivers/gpu/arm/midgard/hw_access/mali_kbase_hw_access.c
    kernel_subset/drivers/gpu/arm/midgard/hw_access/backend/mali_kbase_hw_access_real_hw.c
    kernel_subset/drivers/gpu/arm/midgard/hw_access/regmap/mali_kbase_regmap_csf.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_gpuprops_backend.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_cache_policy_backend.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_l2_mmu_config.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_config.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_protected_memory.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_timeout.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_platform_fake.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_pbha.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_gpu_metrics.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_softjobs.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_clk_rate_trace_mgr.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_pm.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_ca.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_always_on.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_coarse_demand.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_policy.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_metrics.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_backend.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_ctx_sched.c
    kernel_subset/drivers/gpu/arm/midgard/mmu/mali_kbase_mmu.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_mem.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_mem_linux.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_devfreq.c
    kernel_subset/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_driver.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_fw_io_no_mali.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_firmware_no_mali.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_mcu_shared_reg.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_reset_gpu.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_firmware_log.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_trace_buffer.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_debug_csf_fault.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf.c
    kernel_subset/drivers/gpu/arm/midgard/csf/mali_kbase_csf_scheduler.c
    kernel_subset/drivers/gpu/arm/midgard/device/mali_kbase_device.c
    kernel_subset/drivers/gpu/arm/midgard/device/backend/mali_kbase_device_csf.c
    kernel_subset/drivers/gpu/arm/midgard/mali_kbase_core_linux.c
    src/kbase_ko_shim_runtime.c
    src/kbase_ko_gpuprops_backend.c
    src/kbase_ko_lifted_bridge.c
)
target_include_directories(mali_kbase_ko
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/include/uapi
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
        ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/mmu
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/include
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/csf
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/mmu
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/context
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access/regmap
)
target_compile_options(mali_kbase_ko PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers
    -Werror=implicit-function-declaration -Werror=int-conversion
    -Werror=incompatible-pointer-types -Werror=implicit-int
    -include ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/linux/kconfig.h
)
target_link_libraries(mali_kbase_ko PUBLIC panthor_host_runtime)

add_library(mali_kbase_emu SHARED
    src/kbase_emu_preload.c
)
target_include_directories(mali_kbase_emu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(mali_kbase_emu PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare
)
target_link_libraries(mali_kbase_emu PRIVATE mali_kbase_ko dl pthread)

add_executable(test_kbase_uapi_audit tests/test_kbase_uapi_audit.c)
target_link_libraries(test_kbase_uapi_audit PRIVATE mali_kbase_ko)
add_test(NAME test_kbase_uapi_audit COMMAND test_kbase_uapi_audit)

add_executable(test_kbase_ko_host_abi tests/test_kbase_ko_host_abi.c)
target_link_libraries(test_kbase_ko_host_abi PRIVATE mali_kbase_ko)
target_include_directories(test_kbase_ko_host_abi PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/csf)
add_test(NAME test_kbase_ko_host_abi COMMAND test_kbase_ko_host_abi)

add_executable(test_v25_kbase_lifted tests/test_v25_kbase_lifted.c)
target_link_libraries(test_v25_kbase_lifted PRIVATE mali_kbase_ko)
target_include_directories(test_v25_kbase_lifted PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access/regmap)
add_test(NAME test_v25_kbase_lifted COMMAND test_v25_kbase_lifted)

add_executable(test_v26_fault_regs_and_device_hw tests/test_v26_fault_regs_and_device_hw.c)
target_link_libraries(test_v26_fault_regs_and_device_hw PRIVATE mali_kbase_ko)
target_include_directories(test_v26_fault_regs_and_device_hw PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access/regmap)
add_test(NAME test_v26_fault_regs_and_device_hw COMMAND test_v26_fault_regs_and_device_hw)

add_executable(test_v27_pm_and_m2_lifted tests/test_v27_pm_and_m2_lifted.c)
target_link_libraries(test_v27_pm_and_m2_lifted PRIVATE mali_kbase_ko)
target_include_directories(test_v27_pm_and_m2_lifted PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access/regmap)
target_compile_options(test_v27_pm_and_m2_lifted PRIVATE
    -include ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/linux/kconfig.h)
add_test(NAME test_v27_pm_and_m2_lifted COMMAND test_v27_pm_and_m2_lifted)

add_executable(test_v28_mmu_mem_lifted
    tests/test_v28_mmu_mem_lifted.c
)
target_include_directories(test_v28_mmu_mem_lifted PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/uapi
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/context
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access/regmap
)
target_compile_options(test_v28_mmu_mem_lifted PRIVATE
    -include ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/linux/kconfig.h
)
target_link_libraries(test_v28_mmu_mem_lifted PRIVATE mali_kbase_ko pthread)
add_test(NAME test_v28_mmu_mem_lifted COMMAND test_v28_mmu_mem_lifted)

add_executable(test_v29_pm_driver_devfreq
    tests/test_v29_pm_driver_devfreq.c
)
target_include_directories(test_v29_pm_driver_devfreq PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/uapi
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/context
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access/regmap
)
target_compile_options(test_v29_pm_driver_devfreq PRIVATE
    -include ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/linux/kconfig.h
)
target_link_libraries(test_v29_pm_driver_devfreq PRIVATE mali_kbase_ko pthread)
add_test(NAME test_v29_pm_driver_devfreq COMMAND test_v29_pm_driver_devfreq)

add_executable(test_v30_csf_fw_reset_lifted tests/test_v30_csf_fw_reset_lifted.c)
target_link_libraries(test_v30_csf_fw_reset_lifted PRIVATE mali_kbase_ko)
target_include_directories(test_v30_csf_fw_reset_lifted PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access/regmap)
target_compile_options(test_v30_csf_fw_reset_lifted PRIVATE
    -include ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/linux/kconfig.h)
add_test(NAME test_v30_csf_fw_reset_lifted COMMAND test_v30_csf_fw_reset_lifted)
add_executable(test_v31_csf_m4b_m5_lifted tests/test_v31_csf_m4b_m5_lifted.c)
target_link_libraries(test_v31_csf_m4b_m5_lifted PRIVATE mali_kbase_ko pthread dl)
target_include_directories(test_v31_csf_m4b_m5_lifted PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/include
)
target_compile_options(test_v31_csf_m4b_m5_lifted PRIVATE -include ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/linux/kconfig.h)
add_test(NAME test_v31_csf_m4b_m5_lifted COMMAND test_v31_csf_m4b_m5_lifted)

add_executable(test_v32_gcc14_and_uapi_audit tests/test_v32_gcc14_and_uapi_audit.c)
target_link_libraries(test_v32_gcc14_and_uapi_audit PRIVATE mali_kbase_ko pthread dl)
target_include_directories(test_v32_gcc14_and_uapi_audit PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_subset/include
)
target_compile_options(test_v32_gcc14_and_uapi_audit PRIVATE -include ${CMAKE_CURRENT_SOURCE_DIR}/shim_include/linux/kconfig.h)
add_test(NAME test_v32_gcc14_and_uapi_audit COMMAND test_v32_gcc14_and_uapi_audit)

add_executable(test_v33_m5_5_lifted_cutover tests/test_v33_m5_5_lifted_cutover.c)
target_include_directories(test_v33_m5_5_lifted_cutover PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/uapi
)
target_link_libraries(test_v33_m5_5_lifted_cutover PRIVATE mali_kbase_ko)
add_test(NAME test_v33_m5_5_lifted_cutover COMMAND test_v33_m5_5_lifted_cutover)

add_executable(test_v34_m5_6_full_lifted_cutover tests/test_v34_m5_6_full_lifted_cutover.c)
target_include_directories(test_v34_m5_6_full_lifted_cutover PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/uapi
)
target_link_libraries(test_v34_m5_6_full_lifted_cutover PRIVATE mali_kbase_ko)
add_test(NAME test_v34_m5_6_full_lifted_cutover COMMAND test_v34_m5_6_full_lifted_cutover)

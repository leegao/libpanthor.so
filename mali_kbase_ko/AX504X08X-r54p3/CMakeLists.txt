set(MALI_KBASE_SHARED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")

# ARM mali_kbase r54p3 userspace kernel-driver library & /dev/mali0 emulator.
# Shares panthor_host_runtime (ukshim_phys_arena + src/csf_emu/lifted_csffw.c)
# with panthor_ko to prevent drift across the two Mali kernel UAPIs.

add_library(mali_kbase_ko STATIC
    ${MALI_KBASE_SHARED_DIR}/src/kbase_ko_host_abi_default.c
    ${MALI_KBASE_SHARED_DIR}/src/kbase_ko_device.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_cache_policy.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_disjoint_events.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_fence_ops.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_gpuprops.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_hw.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_mem_pool.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_mem_pool_group.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_sync.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_sync_common.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_sync_file.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_native_mgm.c
    upstream/drivers/gpu/arm/midgard/mmu/mali_kbase_mmu_mode_aarch64.c
    upstream/drivers/gpu/arm/midgard/mmu/mali_kbase_mmu_faults_decoder.c
    upstream/drivers/gpu/arm/midgard/mmu/mali_kbase_mmu_faults_decoder_luts.c
    upstream/drivers/gpu/arm/midgard/mmu/backend/mali_kbase_mmu_faults_decoder_luts_csf.c
    upstream/drivers/gpu/arm/midgard/mmu/backend/mali_kbase_mmu_csf.c
    upstream/drivers/gpu/arm/midgard/mmu/mali_kbase_mmu_hw_direct.c
    upstream/drivers/gpu/arm/midgard/device/mali_kbase_device_hw.c
    upstream/drivers/gpu/arm/midgard/device/backend/mali_kbase_device_hw_csf.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_irq_linux.c
    upstream/drivers/gpu/arm/midgard/gpu/mali_kbase_gpu.c
    upstream/drivers/gpu/arm/midgard/gpu/backend/mali_kbase_gpu_fault_csf.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_event.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_heap_context_alloc.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_util.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_tiler_heap.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_tiler_heap_reclaim.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_csg.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_cpu_queue.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_kcpu.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_time.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_reg_track.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_mem_migrate.c
    upstream/drivers/gpu/arm/midgard/context/mali_kbase_context.c
    upstream/drivers/gpu/arm/midgard/context/backend/mali_kbase_context_csf.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_io.c
    upstream/drivers/gpu/arm/midgard/hw_access/mali_kbase_hw_access.c
    upstream/drivers/gpu/arm/midgard/hw_access/backend/mali_kbase_hw_access_real_hw.c
    upstream/drivers/gpu/arm/midgard/hw_access/regmap/mali_kbase_regmap_csf.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_gpuprops_backend.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_cache_policy_backend.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_l2_mmu_config.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_config.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_protected_memory.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_timeout.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_platform_fake.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_pbha.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_gpu_metrics.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_softjobs.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_clk_rate_trace_mgr.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_pm.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_ca.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_always_on.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_coarse_demand.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_policy.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_metrics.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_backend.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_ctx_sched.c
    upstream/drivers/gpu/arm/midgard/mmu/mali_kbase_mmu.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_mem.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_mem_linux.c
    upstream/drivers/gpu/arm/midgard/thirdparty/mali_kbase_mmap.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_devfreq.c
    upstream/drivers/gpu/arm/midgard/backend/gpu/mali_kbase_pm_driver.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_fw_io.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_firmware.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_firmware_cfg.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_firmware_core_dump.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_mcu_shared_reg.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_reset_gpu.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_firmware_log.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_trace_buffer.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_debug_csf_fault.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf.c
    upstream/drivers/gpu/arm/midgard/csf/mali_kbase_csf_scheduler.c
    upstream/drivers/gpu/arm/midgard/device/mali_kbase_device.c
    upstream/drivers/gpu/arm/midgard/device/backend/mali_kbase_device_csf.c
    upstream/drivers/gpu/arm/midgard/mali_kbase_core_linux.c
    ${MALI_KBASE_SHARED_DIR}/src/kbase_ko_shim_runtime.c
    ${MALI_KBASE_SHARED_DIR}/src/kbase_ko_gpuprops_backend.c
    ${MALI_KBASE_SHARED_DIR}/src/kbase_ko_lifted_bridge.c
)
target_include_directories(mali_kbase_ko
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
        ${MALI_KBASE_SHARED_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include/uapi
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
        ${MALI_KBASE_SHARED_DIR}/shim_include
        ${MALI_KBASE_SHARED_DIR}/shim_include/mmu
        ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
        ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
        ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
        ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/mmu
        ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/context
        ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access
        ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access/regmap
)
target_compile_options(mali_kbase_ko PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers
    -Werror=implicit-function-declaration -Werror=int-conversion
    -Werror=incompatible-pointer-types -Werror=implicit-int
    -include ${MALI_KBASE_SHARED_DIR}/shim_include/linux/kconfig.h
)
target_compile_definitions(mali_kbase_ko PUBLIC MALI_KBASE_VARIANT_AX504X08X=1)
target_link_libraries(mali_kbase_ko PUBLIC panthor_host_runtime)

add_library(mali_kbase_emu SHARED
    ${MALI_KBASE_SHARED_DIR}/src/kbase_emu_preload.c
)
set_target_properties(mali_kbase_emu PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/mali_kbase_ko"
)
target_include_directories(mali_kbase_emu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
)
target_compile_options(mali_kbase_emu PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare
)
target_link_libraries(mali_kbase_emu PRIVATE mali_kbase_ko dl pthread)

add_executable(test_kbase_uapi_audit ${MALI_KBASE_SHARED_DIR}/tests/test_kbase_uapi_audit.c)
target_link_libraries(test_kbase_uapi_audit PRIVATE mali_kbase_ko)
add_test(NAME test_kbase_uapi_audit COMMAND test_kbase_uapi_audit)

add_executable(test_kbase_ko_host_abi ${MALI_KBASE_SHARED_DIR}/tests/test_kbase_ko_host_abi.c)
target_link_libraries(test_kbase_ko_host_abi PRIVATE mali_kbase_ko)
target_include_directories(test_kbase_ko_host_abi PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf)
add_test(NAME test_kbase_ko_host_abi COMMAND test_kbase_ko_host_abi)

add_executable(test_v25_kbase_lifted ${MALI_KBASE_SHARED_DIR}/tests/test_v25_kbase_lifted.c)
target_link_libraries(test_v25_kbase_lifted PRIVATE mali_kbase_ko)
target_include_directories(test_v25_kbase_lifted PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access/regmap)
add_test(NAME test_v25_kbase_lifted COMMAND test_v25_kbase_lifted)

add_executable(test_v26_fault_regs_and_device_hw ${MALI_KBASE_SHARED_DIR}/tests/test_v26_fault_regs_and_device_hw.c)
target_link_libraries(test_v26_fault_regs_and_device_hw PRIVATE mali_kbase_ko)
target_include_directories(test_v26_fault_regs_and_device_hw PRIVATE
    ${MALI_KBASE_SHARED_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access/regmap)
add_test(NAME test_v26_fault_regs_and_device_hw COMMAND test_v26_fault_regs_and_device_hw)

add_executable(test_v27_pm_and_m2_lifted ${MALI_KBASE_SHARED_DIR}/tests/test_v27_pm_and_m2_lifted.c)
target_link_libraries(test_v27_pm_and_m2_lifted PRIVATE mali_kbase_ko)
target_include_directories(test_v27_pm_and_m2_lifted PRIVATE
    ${MALI_KBASE_SHARED_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access/regmap)
target_compile_options(test_v27_pm_and_m2_lifted PRIVATE
    -include ${MALI_KBASE_SHARED_DIR}/shim_include/linux/kconfig.h)
add_test(NAME test_v27_pm_and_m2_lifted COMMAND test_v27_pm_and_m2_lifted)

add_executable(test_v28_mmu_mem_lifted
    ${MALI_KBASE_SHARED_DIR}/tests/test_v28_mmu_mem_lifted.c
)
target_include_directories(test_v28_mmu_mem_lifted PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include/uapi
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/context
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access/regmap
)
target_compile_options(test_v28_mmu_mem_lifted PRIVATE
    -include ${MALI_KBASE_SHARED_DIR}/shim_include/linux/kconfig.h
)
target_link_libraries(test_v28_mmu_mem_lifted PRIVATE mali_kbase_ko pthread)
add_test(NAME test_v28_mmu_mem_lifted COMMAND test_v28_mmu_mem_lifted)

add_executable(test_v29_pm_driver_devfreq
    ${MALI_KBASE_SHARED_DIR}/tests/test_v29_pm_driver_devfreq.c
)
target_include_directories(test_v29_pm_driver_devfreq PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include/uapi
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/context
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access/regmap
)
target_compile_options(test_v29_pm_driver_devfreq PRIVATE
    -include ${MALI_KBASE_SHARED_DIR}/shim_include/linux/kconfig.h
)
target_link_libraries(test_v29_pm_driver_devfreq PRIVATE mali_kbase_ko pthread)
add_test(NAME test_v29_pm_driver_devfreq COMMAND test_v29_pm_driver_devfreq)

add_executable(test_v30_csf_fw_reset_lifted ${MALI_KBASE_SHARED_DIR}/tests/test_v30_csf_fw_reset_lifted.c)
target_link_libraries(test_v30_csf_fw_reset_lifted PRIVATE mali_kbase_ko)
target_include_directories(test_v30_csf_fw_reset_lifted PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access/regmap)
target_compile_options(test_v30_csf_fw_reset_lifted PRIVATE
    -include ${MALI_KBASE_SHARED_DIR}/shim_include/linux/kconfig.h)
add_test(NAME test_v30_csf_fw_reset_lifted COMMAND test_v30_csf_fw_reset_lifted)
add_executable(test_v31_csf_m4b_m5_lifted ${MALI_KBASE_SHARED_DIR}/tests/test_v31_csf_m4b_m5_lifted.c)
target_link_libraries(test_v31_csf_m4b_m5_lifted PRIVATE mali_kbase_ko pthread dl)
target_include_directories(test_v31_csf_m4b_m5_lifted PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
)
target_compile_options(test_v31_csf_m4b_m5_lifted PRIVATE -include ${MALI_KBASE_SHARED_DIR}/shim_include/linux/kconfig.h)
add_test(NAME test_v31_csf_m4b_m5_lifted COMMAND test_v31_csf_m4b_m5_lifted)

add_executable(test_v32_gcc14_and_uapi_audit ${MALI_KBASE_SHARED_DIR}/tests/test_v32_gcc14_and_uapi_audit.c)
target_link_libraries(test_v32_gcc14_and_uapi_audit PRIVATE mali_kbase_ko pthread dl)
target_include_directories(test_v32_gcc14_and_uapi_audit PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
)
target_compile_options(test_v32_gcc14_and_uapi_audit PRIVATE -include ${MALI_KBASE_SHARED_DIR}/shim_include/linux/kconfig.h)
add_test(NAME test_v32_gcc14_and_uapi_audit COMMAND test_v32_gcc14_and_uapi_audit)

add_executable(test_v33_m5_5_lifted_cutover ${MALI_KBASE_SHARED_DIR}/tests/test_v33_m5_5_lifted_cutover.c)
target_include_directories(test_v33_m5_5_lifted_cutover PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include/uapi
)
target_link_libraries(test_v33_m5_5_lifted_cutover PRIVATE mali_kbase_ko)
add_test(NAME test_v33_m5_5_lifted_cutover COMMAND test_v33_m5_5_lifted_cutover)

add_executable(test_v34_m5_6_full_lifted_cutover ${MALI_KBASE_SHARED_DIR}/tests/test_v34_m5_6_full_lifted_cutover.c)
target_include_directories(test_v34_m5_6_full_lifted_cutover PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include/uapi
)
target_link_libraries(test_v34_m5_6_full_lifted_cutover PRIVATE mali_kbase_ko)
add_test(NAME test_v34_m5_6_full_lifted_cutover COMMAND test_v34_m5_6_full_lifted_cutover)

add_executable(test_v38_irq_hw_vma_lpae ${MALI_KBASE_SHARED_DIR}/tests/test_v38_irq_hw_vma_lpae.c)
target_include_directories(test_v38_irq_hw_vma_lpae PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include/uapi
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access/regmap
)
target_compile_options(test_v38_irq_hw_vma_lpae PRIVATE
    -include ${MALI_KBASE_SHARED_DIR}/shim_include/linux/kconfig.h
)
target_link_libraries(test_v38_irq_hw_vma_lpae PRIVATE mali_kbase_ko pthread)
add_test(NAME test_v38_irq_hw_vma_lpae COMMAND test_v38_irq_hw_vma_lpae)

add_executable(test_v39_mmap_sync_event_lpae ${MALI_KBASE_SHARED_DIR}/tests/test_v39_mmap_sync_event_lpae.c)
target_include_directories(test_v39_mmap_sync_event_lpae PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include/uapi
)
target_link_libraries(test_v39_mmap_sync_event_lpae PRIVATE mali_kbase_ko pthread)
add_test(NAME test_v39_mmap_sync_event_lpae COMMAND test_v39_mmap_sync_event_lpae)

add_executable(test_v40_g4_g5_fw_dmabuf_async ${MALI_KBASE_SHARED_DIR}/tests/test_v40_g4_g5_fw_dmabuf_async.c)
target_include_directories(test_v40_g4_g5_fw_dmabuf_async PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include/uapi
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access/regmap
)
target_compile_options(test_v40_g4_g5_fw_dmabuf_async PRIVATE
    -include ${MALI_KBASE_SHARED_DIR}/shim_include/linux/kconfig.h
)
target_link_libraries(test_v40_g4_g5_fw_dmabuf_async PRIVATE mali_kbase_ko pthread)
add_test(NAME test_v40_g4_g5_fw_dmabuf_async COMMAND test_v40_g4_g5_fw_dmabuf_async)

add_executable(test_v40_preload_epoll_mprotect ${MALI_KBASE_SHARED_DIR}/tests/test_v40_preload_epoll_mprotect.c)
target_include_directories(test_v40_preload_epoll_mprotect PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include/uapi
)
target_compile_definitions(test_v40_preload_epoll_mprotect PRIVATE
    KBASE_EMU_SO_PATH="$<TARGET_FILE:mali_kbase_emu>"
)
target_link_libraries(test_v40_preload_epoll_mprotect PRIVATE dl pthread)
add_dependencies(test_v40_preload_epoll_mprotect mali_kbase_emu)
add_test(NAME test_v40_preload_epoll_mprotect COMMAND test_v40_preload_epoll_mprotect)

add_executable(test_v41_g6_g7_g8_async_fault_wq ${MALI_KBASE_SHARED_DIR}/tests/test_v41_g6_g7_g8_async_fault_wq.c)
target_include_directories(test_v41_g6_g7_g8_async_fault_wq PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include/uapi
    ${CMAKE_CURRENT_SOURCE_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include
    ${MALI_KBASE_SHARED_DIR}/shim_include/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/csf
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/mmu
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/drivers/gpu/arm/midgard/hw_access/regmap
)
target_compile_options(test_v41_g6_g7_g8_async_fault_wq PRIVATE
    -include ${MALI_KBASE_SHARED_DIR}/shim_include/linux/kconfig.h
)
target_link_libraries(test_v41_g6_g7_g8_async_fault_wq PRIVATE mali_kbase_ko pthread)
add_test(NAME test_v41_g6_g7_g8_async_fault_wq COMMAND test_v41_g6_g7_g8_async_fault_wq)

add_executable(test_v109_doorbell_hook_tls ${MALI_KBASE_SHARED_DIR}/tests/test_v109_doorbell_hook_tls.c)
target_include_directories(test_v109_doorbell_hook_tls PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
)
target_link_libraries(test_v109_doorbell_hook_tls PRIVATE mali_kbase_ko pthread)
add_test(NAME test_v109_doorbell_hook_tls COMMAND test_v109_doorbell_hook_tls)

add_executable(test_v116_munmap_deadlock ${MALI_KBASE_SHARED_DIR}/tests/test_v116_munmap_deadlock.c)
target_include_directories(test_v116_munmap_deadlock PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MALI_KBASE_SHARED_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include/uapi
)
target_link_libraries(test_v116_munmap_deadlock PRIVATE mali_kbase_ko pthread)
add_test(NAME test_v116_munmap_deadlock COMMAND test_v116_munmap_deadlock)

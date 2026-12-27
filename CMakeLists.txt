cmake_minimum_required(VERSION 3.20)
project(panthor_lifted LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
enable_testing()

set(PANTHOR_KO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/panthor_ko")
set(PANTHOR_UPSTREAM_DIR "${PANTHOR_KO_DIR}/upstream")
set(CSF_EMU_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/csf_emu")

# Standalone valhall2spirv subproject (override VALHALL2SPIRV_DIR to drop in an external repo)
option(PANTHOR_BUILD_KERNEL_EMUS "Build lifted panthor_ko and mali_kbase_ko userspace kernel emulators" ON)
set(_PANTHOR_HAS_UPSTREAM_KERNELS OFF)
if(EXISTS "${PANTHOR_UPSTREAM_DIR}/lib/rbtree.c" AND
   EXISTS "${PANTHOR_UPSTREAM_DIR}/lib/xarray.c" AND
   (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/AX504X08X-r54p3/upstream/drivers/gpu/arm/midgard/mali_kbase_cache_policy.c" OR
    EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/VX504X08X-r54p3/upstream/drivers/gpu/arm/midgard/mali_kbase_cache_policy.c"))
    set(_PANTHOR_HAS_UPSTREAM_KERNELS ON)
endif()
set(PANTHOR_KERNEL_EMUS_ENABLED OFF)
if(PANTHOR_BUILD_KERNEL_EMUS AND _PANTHOR_HAS_UPSTREAM_KERNELS)
    set(PANTHOR_KERNEL_EMUS_ENABLED ON)
else()
    message(STATUS "Upstream kernel sources absent or PANTHOR_BUILD_KERNEL_EMUS=OFF; skipping panthor_ko / mali_kbase_ko targets (run `python3 tools/setup_prebuilts.py` to provision upstream kernel sources).")
endif()

set(VALHALL2SPIRV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/valhall2spirv" CACHE PATH
    "Path to valhall2spirv subproject")
add_subdirectory("${VALHALL2SPIRV_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/valhall2spirv")

# Standalone headless WSI no-op Vulkan layer (decoupled from panthor_ko & mali_kbase_ko)
add_subdirectory(tools/wsi_noop_layer)
add_subdirectory(tools/wsi_host_present_layer)
add_subdirectory(tools/vk_frame_capture)
add_subdirectory(tools/spv_legalize_layer)

# Host Vulkan execution backend (decoupled from valhall2spirv; Phases V0-V3+)
add_subdirectory(src/vulkend)

if(PANTHOR_KERNEL_EMUS_ENABLED)
# Shared first-party userspace host runtime + physical arena + Lifted CSF FW (src/csf_emu)
# Strictly isolated from kernel upstream headers to avoid glibc/kernel header collisions.
add_library(panthor_host_runtime STATIC
    src/ukshim_phys_arena.c
    src/mali_emu_log.c
    src/mali_uapi_recorder.c
    ${CSF_EMU_DIR}/lifted_csffw.c
    ${CSF_EMU_DIR}/csffw_dump.c
    ${CSF_EMU_DIR}/csf_vulkend_dispatch.cpp
)
target_include_directories(panthor_host_runtime
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CSF_EMU_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkend/include
)
target_compile_options(panthor_host_runtime PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers
)
target_link_libraries(panthor_host_runtime PUBLIC pthread ${CMAKE_DL_LIBS} valhall2spirv)

# Linux DRM Panthor userspace kernel-driver library & /dev/dri/renderD128 emulator
add_subdirectory(panthor_ko)
target_link_libraries(panthor_host_runtime PUBLIC ukshim_rbtree)

# Versioned ARM mali_kbase userspace kernel-driver library & /dev/mali0 emulator
add_subdirectory(mali_kbase_ko)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME test_diff_equiv_traces
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_diff_equiv_traces.py
)
add_test(
    NAME test_gfxrecon_diff
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gfxrecon_diff.py
)

# Cross-driver / multi-ICD integration tests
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
    ${PANTHOR_KO_DIR}/include
    ${PANTHOR_KO_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include
    ${MALI_KBASE_KO_DIR}/include
    ${CSF_EMU_DIR}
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

add_executable(test_v142_csg_coalesce tests/test_v142_csg_coalesce.c)
target_link_libraries(test_v142_csg_coalesce PRIVATE panthor_host_runtime)
add_test(NAME test_v142_csg_coalesce COMMAND test_v142_csg_coalesce)

# E2E UAPI Coverage Tests (tests/uapi_coverage/test_uapi_*.cpp)
foreach(t IN ITEMS
    test_uapi_panthor_core_bo_vm
    test_uapi_panthor_csf_sync_prime
)
    add_executable(${t} tests/uapi_coverage/${t}.cpp)
    target_include_directories(${t} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${PANTHOR_KO_DIR}/include
        ${PANTHOR_UPSTREAM_DIR}/include/uapi
    )
    target_link_libraries(${t} PRIVATE panthor_emu_core)
    add_test(NAME ${t} COMMAND ${t})
    set_tests_properties(${t} PROPERTIES ENVIRONMENT "PANTHOR_EMU_FW_DIR=${CMAKE_CURRENT_SOURCE_DIR}/firmware")
endforeach()

foreach(t IN ITEMS
    test_uapi_kbase_core_mem
    test_uapi_kbase_csf_kcpu_sync
)
    add_executable(${t} tests/uapi_coverage/${t}.cpp)
    target_include_directories(${t} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include
    ${MALI_KBASE_KO_DIR}/include
        ${MALI_KBASE_KO_DIR}/upstream/include/uapi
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
        ${PANTHOR_KO_DIR}/include
        ${PANTHOR_UPSTREAM_DIR}/include/uapi
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/uapi_coverage/panthor_cts
    )
    target_link_libraries(${t} PRIVATE panthor_emu_core)
    add_test(NAME ${t} COMMAND ${t})
endforeach()

# ARM mali_kbase UAPI CTS Suite (tests/uapi_coverage/mali_kbase_cts/test_uapi_*.cpp)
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
    ${MALI_KBASE_KO_DIR}/include
        ${MALI_KBASE_KO_DIR}/upstream/include/uapi
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/uapi_coverage/mali_kbase_cts
    )
    target_link_libraries(${t} PRIVATE mali_kbase_ko)
    add_test(NAME ${t} COMMAND ${t})
endforeach()


add_executable(test_v19_watch_va_cqs tests/test_v19_watch_va_cqs.cpp)
target_include_directories(test_v19_watch_va_cqs PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CSF_EMU_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include
    ${MALI_KBASE_KO_DIR}/include
    ${MALI_KBASE_KO_DIR}/upstream/include/uapi
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/uapi_coverage/mali_kbase_cts
)
target_link_libraries(test_v19_watch_va_cqs PRIVATE mali_kbase_ko panthor_host_runtime pthread)
add_test(NAME test_v19_watch_va_cqs COMMAND test_v19_watch_va_cqs)

add_executable(test_v21_uapi_recorder_and_ioctls tests/test_v21_uapi_recorder_and_ioctls.cpp)
target_include_directories(test_v21_uapi_recorder_and_ioctls PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PANTHOR_KO_DIR}/include
    ${PANTHOR_UPSTREAM_DIR}/include/uapi
    ${MALI_KBASE_KO_DIR}/upstream/include/uapi
)
target_compile_definitions(test_v21_uapi_recorder_and_ioctls PRIVATE
    MALI_USE_CSF=1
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
    ${PANTHOR_KO_DIR}/include
    ${PANTHOR_UPSTREAM_DIR}/include/uapi
    ${PANTHOR_KO_DIR}/shim_include
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include
    ${MALI_KBASE_KO_DIR}/include
    ${MALI_KBASE_KO_DIR}/upstream/include/uapi
)
target_compile_definitions(test_v21_vkcts_regressions PRIVATE
    PANTHOR_TEST_FW_DIR="${CMAKE_CURRENT_SOURCE_DIR}/firmware"
)
target_link_libraries(test_v21_vkcts_regressions PRIVATE panthor_emu_core mali_kbase_ko pthread)
add_test(NAME test_v21_vkcts_regressions COMMAND test_v21_vkcts_regressions)

add_executable(test_v22_kbase_preload_dup_and_stress tests/test_v22_kbase_preload_dup_and_stress.cpp)
target_include_directories(test_v22_kbase_preload_dup_and_stress PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/mali_kbase_ko/include
    ${MALI_KBASE_KO_DIR}/include
    ${MALI_KBASE_KO_DIR}/upstream/include/uapi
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
    ${MALI_KBASE_KO_DIR}/include
    ${MALI_KBASE_KO_DIR}/upstream/include/uapi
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

target_link_libraries(panthor_host_runtime PUBLIC vulkend)
endif() # PANTHOR_KERNEL_EMUS_ENABLED

# Valhall v9-v14 Reference Interpreter (Phases N0-N3+)
add_subdirectory(src/nterp)

# Wire live CSF -> src/nterp execution bridge into both LD_PRELOAD driver emulators
if(TARGET panthor_emu)
    target_sources(panthor_emu PRIVATE $<TARGET_OBJECTS:nterp_csf_bridge_obj>)
    target_link_libraries(panthor_emu PRIVATE nterp vulkend)
endif()
if(TARGET mali_kbase_emu)
    target_sources(mali_kbase_emu PRIVATE $<TARGET_OBJECTS:nterp_csf_bridge_obj>)
    target_link_libraries(mali_kbase_emu PRIVATE nterp vulkend)
endif()

# Self-contained differential fuzzer & corpus harness (Milestone F1+)
option(PANTHOR_BUILD_FUZZER "Build self-contained differential fuzzer under tools/fuzzer" ON)
if(PANTHOR_BUILD_FUZZER)
    add_subdirectory(tools/fuzzer)
endif()

add_test(NAME test_panthor_run
    COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_panthor_run.py
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

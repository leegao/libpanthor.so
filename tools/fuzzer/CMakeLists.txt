# tools/fuzzer/CMakeLists.txt
# Self-contained differential fuzzer & corpus harness for valhall2spirv + nterp.
# Architectural invariant (Gate 7): nothing in src/vulkend/, src/nterp/, or
# valhall2spirv/ may depend on or include anything from tools/fuzzer/.

option(PANTHOR_FUZZER_ASAN "Build panthor_fuzzer + valhall2spirv with AddressSanitizer + UBSan" OFF)
option(PANTHOR_FUZZER_SANCOV "Instrument valhall2spirv + panthor_fuzzer with SanitizerCoverage" OFF)

add_library(panthor_fuzzer_core STATIC
    src/corpus_db.cpp
    src/coverage_map.cpp
    src/isa_synthesizer.cpp
    src/oracle_nterp.cpp
    src/oracle_spv_e2e.cpp
    src/oracle_v2s.cpp
    src/triage.cpp
    src/valhall_mutator.cpp
    src/worker_pool.cpp
)
target_compile_features(panthor_fuzzer_core PUBLIC cxx_std_20)
target_include_directories(panthor_fuzzer_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src/nterp/include
        ${CMAKE_SOURCE_DIR}/valhall2spirv/include
)
target_link_libraries(panthor_fuzzer_core
    PUBLIC
        nterp
        vulkend
        valhall2spirv
        dl
        pthread
)

add_executable(panthor_fuzzer src/main.cpp)
target_compile_features(panthor_fuzzer PRIVATE cxx_std_20)
target_compile_definitions(panthor_fuzzer PRIVATE
    PANTHOR_REPO_ROOT="${CMAKE_SOURCE_DIR}"
    PANTHOR_BUILD_DIR="${CMAKE_BINARY_DIR}"
)
target_include_directories(panthor_fuzzer PRIVATE
    ${CMAKE_SOURCE_DIR}/src/nterp/include
)
target_link_libraries(panthor_fuzzer PRIVATE panthor_fuzzer_core)

# Opt-in Vulkan layer capturing guest SPIR-V modules on vkCreateShaderModule (Milestone F2.1)
add_library(VkLayer_panthor_spv_tap SHARED
    harness/csf_shader_tap.cpp
)
target_compile_features(VkLayer_panthor_spv_tap PRIVATE cxx_std_20)
if(DEFINED WSI_NOOP_VULKAN_INCLUDE_DIR AND EXISTS "${WSI_NOOP_VULKAN_INCLUDE_DIR}")
    target_include_directories(VkLayer_panthor_spv_tap PRIVATE "${WSI_NOOP_VULKAN_INCLUDE_DIR}")
endif()
target_link_libraries(VkLayer_panthor_spv_tap PRIVATE pthread)
set(SPV_TAP_LAYER_LIB_PATH "${CMAKE_CURRENT_BINARY_DIR}/libVkLayer_panthor_spv_tap.so")
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/harness/VkLayer_panthor_spv_tap.json.in
    ${CMAKE_CURRENT_BINARY_DIR}/VkLayer_panthor_spv_tap.json
    @ONLY
)

# Standardized Compute & Graphics SPIR-V Harnesses (Milestone F3.1)
add_executable(spv_compute_harness harness/spv_compute_harness.cpp)
target_compile_features(spv_compute_harness PRIVATE cxx_std_20)
if(DEFINED WSI_NOOP_VULKAN_INCLUDE_DIR AND EXISTS "${WSI_NOOP_VULKAN_INCLUDE_DIR}")
    target_include_directories(spv_compute_harness PRIVATE "${WSI_NOOP_VULKAN_INCLUDE_DIR}")
endif()
target_link_libraries(spv_compute_harness PRIVATE dl)

add_executable(spv_graphics_harness harness/spv_graphics_harness.cpp)
target_compile_features(spv_graphics_harness PRIVATE cxx_std_20)
if(DEFINED WSI_NOOP_VULKAN_INCLUDE_DIR AND EXISTS "${WSI_NOOP_VULKAN_INCLUDE_DIR}")
    target_include_directories(spv_graphics_harness PRIVATE "${WSI_NOOP_VULKAN_INCLUDE_DIR}")
endif()
target_link_libraries(spv_graphics_harness PRIVATE dl)

add_executable(test_fuzzer_worker_isolation tests/test_fuzzer_worker_isolation.cpp)
target_compile_features(test_fuzzer_worker_isolation PRIVATE cxx_std_20)
target_compile_definitions(test_fuzzer_worker_isolation PRIVATE
    PANTHOR_REPO_ROOT="${CMAKE_SOURCE_DIR}"
    PANTHOR_BUILD_DIR="${CMAKE_BINARY_DIR}"
    PANTHOR_FUZZER_TEST_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}"
)
target_link_libraries(test_fuzzer_worker_isolation PRIVATE panthor_fuzzer_core)
add_dependencies(test_fuzzer_worker_isolation panthor_fuzzer)
set(_PANTHOR_LVP_ICD "/usr/share/vulkan/icd.d/lvp_icd.json")
if(NOT EXISTS "${_PANTHOR_LVP_ICD}" AND EXISTS "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json")
    set(_PANTHOR_LVP_ICD "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json")
endif()
add_test(NAME test_fuzzer_worker_isolation COMMAND test_fuzzer_worker_isolation)
set_tests_properties(test_fuzzer_worker_isolation PROPERTIES
    ENVIRONMENT "VK_ICD_FILENAMES=${_PANTHOR_LVP_ICD}"
)

add_executable(test_fuzzer_lane_c_e2e tests/test_fuzzer_lane_c_e2e.cpp)
target_compile_features(test_fuzzer_lane_c_e2e PRIVATE cxx_std_20)
target_compile_definitions(test_fuzzer_lane_c_e2e PRIVATE
    PANTHOR_REPO_ROOT="${CMAKE_SOURCE_DIR}"
    PANTHOR_BUILD_DIR="${CMAKE_BINARY_DIR}"
    PANTHOR_FUZZER_TEST_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}"
)
target_link_libraries(test_fuzzer_lane_c_e2e PRIVATE panthor_fuzzer_core)
add_dependencies(test_fuzzer_lane_c_e2e
    panthor_fuzzer
    spv_compute_harness
    spv_graphics_harness
    VkLayer_panthor_spv_tap
)
add_test(NAME test_fuzzer_lane_c_e2e COMMAND test_fuzzer_lane_c_e2e)

add_executable(test_panthor_fuzzer_smoke tests/test_panthor_fuzzer_smoke.cpp)
target_compile_features(test_panthor_fuzzer_smoke PRIVATE cxx_std_20)
target_compile_definitions(test_panthor_fuzzer_smoke PRIVATE
    PANTHOR_REPO_ROOT="${CMAKE_SOURCE_DIR}"
    PANTHOR_BUILD_DIR="${CMAKE_BINARY_DIR}"
    PANTHOR_FUZZER_TEST_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}"
)
target_link_libraries(test_panthor_fuzzer_smoke PRIVATE panthor_fuzzer_core)
add_dependencies(test_panthor_fuzzer_smoke
    panthor_fuzzer
    spv_compute_harness
    spv_graphics_harness
    VkLayer_panthor_spv_tap
)
add_test(NAME test_panthor_fuzzer_smoke COMMAND test_panthor_fuzzer_smoke)
set_tests_properties(test_panthor_fuzzer_smoke PROPERTIES
    ENVIRONMENT "VK_ICD_FILENAMES=${_PANTHOR_LVP_ICD}"
)

if(PANTHOR_FUZZER_ASAN)
    if(TARGET valhall2spirv)
        target_compile_options(valhall2spirv PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(valhall2spirv INTERFACE -fsanitize=address,undefined)
    endif()
    foreach(_tgt panthor_fuzzer_core panthor_fuzzer test_fuzzer_worker_isolation test_fuzzer_lane_c_e2e test_panthor_fuzzer_smoke)
        target_compile_options(${_tgt} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${_tgt} PRIVATE -fsanitize=address,undefined)
    endforeach()
endif()

if(PANTHOR_FUZZER_SANCOV)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(_SANCOV_FLAG "-fsanitize-coverage=trace-pc-guard")
        set(_NO_SANCOV_FLAG "-fno-sanitize-coverage=trace-pc-guard")
    else()
        set(_SANCOV_FLAG "-fsanitize-coverage=trace-pc")
        set(_NO_SANCOV_FLAG "-fno-sanitize-coverage=trace-pc")
    endif()

    target_compile_definitions(panthor_fuzzer_core PUBLIC PANTHOR_FUZZER_SANCOV_ENABLED=1)
    if(TARGET valhall2spirv)
        target_compile_definitions(valhall2spirv PRIVATE V2S_SANCOV_WEAK_STUBS=1)
        target_compile_options(valhall2spirv PRIVATE ${_SANCOV_FLAG})
    endif()
    foreach(_tgt panthor_fuzzer_core panthor_fuzzer)
        target_compile_options(${_tgt} PRIVATE ${_SANCOV_FLAG})
    endforeach()
    set_source_files_properties(src/coverage_map.cpp PROPERTIES
        COMPILE_OPTIONS "${_NO_SANCOV_FLAG}"
    )
endif()

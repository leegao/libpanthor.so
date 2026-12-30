cmake_minimum_required(VERSION 3.16)
project(valhall2spirv LANGUAGES C CXX)

add_library(valhall2spirv STATIC
    src/valhall_to_spirv_vulkend.c
    src/ir/spv_module.cpp
    src/ir/spv_validate.cpp
    generated/vh_decode_gen.cpp
    generated/valhall_spirv_lower_gen.cpp
    src/lower/vh_combinators.cpp
    src/lower/vh_mem_lower.cpp
    src/lower/vh_subgroup_lower.cpp
    src/lower/vh_tex_lower.cpp
    src/lower/vh_gfx_lower.cpp
    src/lower/vh_rt_geom_lower.cpp
    src/cache/vh_shader_cache.cpp
    src/frontend/vh_cfg.cpp
    src/analysis/vh_dom.cpp
    src/analysis/vh_liveness.cpp
    src/analysis/vh_direct_desc_precheck.cpp
    src/analysis/vh_structurize.cpp
)

set_target_properties(valhall2spirv PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

# Deterministic compiler source hash for spv_cache_v1 disk cache invalidation.
set(VALHALL2SPIRV_BUILD_HASH_HEADER "${CMAKE_CURRENT_BINARY_DIR}/valhall2spirv_build_hash.h")
add_custom_target(valhall2spirv_build_hash ALL
    COMMAND ${CMAKE_COMMAND}
        -DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}
        -DOUT_HEADER=${VALHALL2SPIRV_BUILD_HASH_HEADER}
        -DMACRO_NAME=VALHALL2SPIRV_COMPILER_BUILD_HASH
        -P "${CMAKE_SOURCE_DIR}/cmake/gen_source_hash.cmake"
    COMMENT "Updating valhall2spirv compiler build hash"
)
add_dependencies(valhall2spirv valhall2spirv_build_hash)

target_include_directories(valhall2spirv PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
)

target_include_directories(valhall2spirv PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/generated
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/vulkend/include
)

target_compile_options(valhall2spirv PRIVATE
    -Wall -Wextra -Wno-unused-parameter
)

add_executable(v2s_cli
    tools/v2s_cli.cpp
)
set_target_properties(v2s_cli PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)
target_link_libraries(v2s_cli PRIVATE valhall2spirv)
target_compile_options(v2s_cli PRIVATE -Wall -Wextra -Wno-unused-parameter)

add_executable(test_valhall2spirv_m1
    tests/test_valhall2spirv_m1.cpp
)
set_target_properties(test_valhall2spirv_m1 PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)
target_link_libraries(test_valhall2spirv_m1 PRIVATE valhall2spirv)
target_compile_options(test_valhall2spirv_m1 PRIVATE -Wall -Wextra -Wno-unused-parameter)

add_test(NAME test_valhall2spirv_m1 COMMAND test_valhall2spirv_m1)

find_path(V2S_TEST_VULKAN_INCLUDE_DIR
    NAMES vulkan/vulkan.h
    HINTS
        "$ENV{VULKAN_SDK}/include"
        ENV CPATH
        "${VULKEND_VULKAN_INCLUDE_DIR}"
)
if(V2S_TEST_VULKAN_INCLUDE_DIR)
    add_executable(test_valhall2spirv_m2_alu
        tests/test_valhall2spirv_m2_alu.cpp
    )
    set_target_properties(test_valhall2spirv_m2_alu PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
    )
    target_include_directories(test_valhall2spirv_m2_alu PRIVATE
        ${V2S_TEST_VULKAN_INCLUDE_DIR}
    )
    target_link_libraries(test_valhall2spirv_m2_alu PRIVATE
        valhall2spirv
        nterp
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(test_valhall2spirv_m2_alu PRIVATE -Wall -Wextra -Wno-unused-parameter)
    add_test(NAME test_valhall2spirv_m2_alu COMMAND test_valhall2spirv_m2_alu)

    add_executable(test_valhall2spirv_m3_cfg
        tests/test_valhall2spirv_m3_cfg.cpp
    )
    set_target_properties(test_valhall2spirv_m3_cfg PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
    )
    target_include_directories(test_valhall2spirv_m3_cfg PRIVATE
        ${V2S_TEST_VULKAN_INCLUDE_DIR}
    )
    target_link_libraries(test_valhall2spirv_m3_cfg PRIVATE
        valhall2spirv
        nterp
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(test_valhall2spirv_m3_cfg PRIVATE -Wall -Wextra -Wno-unused-parameter)
    add_test(NAME test_valhall2spirv_m3_cfg COMMAND test_valhall2spirv_m3_cfg)

    add_executable(test_valhall2spirv_m4_mem
        tests/test_valhall2spirv_m4_mem.cpp
    )
    set_target_properties(test_valhall2spirv_m4_mem PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
    )
    target_include_directories(test_valhall2spirv_m4_mem PRIVATE
        ${V2S_TEST_VULKAN_INCLUDE_DIR}
    )
    target_link_libraries(test_valhall2spirv_m4_mem PRIVATE
        valhall2spirv
        nterp
        vulkend
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(test_valhall2spirv_m4_mem PRIVATE -Wall -Wextra -Wno-unused-parameter)
    add_test(NAME test_valhall2spirv_m4_mem COMMAND test_valhall2spirv_m4_mem)

    add_executable(test_valhall2spirv_m5_gfx_tex
        tests/test_valhall2spirv_m5_gfx_tex.cpp
    )
    set_target_properties(test_valhall2spirv_m5_gfx_tex PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
    )
    target_include_directories(test_valhall2spirv_m5_gfx_tex PRIVATE
        ${V2S_TEST_VULKAN_INCLUDE_DIR}
    )
    target_link_libraries(test_valhall2spirv_m5_gfx_tex PRIVATE
        valhall2spirv
        nterp
        vulkend
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(test_valhall2spirv_m5_gfx_tex PRIVATE -Wall -Wextra -Wno-unused-parameter)
    add_test(NAME test_valhall2spirv_m5_gfx_tex COMMAND test_valhall2spirv_m5_gfx_tex)

    add_executable(test_valhall2spirv_m6_cutover
        tests/test_valhall2spirv_m6_cutover.cpp
    )
    set_target_properties(test_valhall2spirv_m6_cutover PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
    )
    target_include_directories(test_valhall2spirv_m6_cutover PRIVATE
        ${V2S_TEST_VULKAN_INCLUDE_DIR}
    )
    target_link_libraries(test_valhall2spirv_m6_cutover PRIVATE
        valhall2spirv
        nterp
        vulkend
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(test_valhall2spirv_m6_cutover PRIVATE -Wall -Wextra -Wno-unused-parameter)
    add_test(NAME test_valhall2spirv_m6_cutover COMMAND test_valhall2spirv_m6_cutover)

    add_executable(test_valhall2spirv_v128_gpu_desc_walk
        tests/test_valhall2spirv_v128_gpu_desc_walk.cpp
    )
    set_target_properties(test_valhall2spirv_v128_gpu_desc_walk PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
    )
    target_include_directories(test_valhall2spirv_v128_gpu_desc_walk PRIVATE
        ${V2S_TEST_VULKAN_INCLUDE_DIR}
    )
    target_link_libraries(test_valhall2spirv_v128_gpu_desc_walk PRIVATE
        valhall2spirv
        nterp
        vulkend
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(test_valhall2spirv_v128_gpu_desc_walk PRIVATE -Wall -Wextra -Wno-unused-parameter -UNDEBUG)
    add_test(NAME test_valhall2spirv_v128_gpu_desc_walk COMMAND test_valhall2spirv_v128_gpu_desc_walk)

    if(PANTHOR_KERNEL_EMUS_ENABLED)
        add_executable(test_valhall2spirv_v71_audit
            tests/test_valhall2spirv_v71_audit.cpp
            $<TARGET_OBJECTS:nterp_csf_bridge_obj>
        )
        set_target_properties(test_valhall2spirv_v71_audit PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
        )
        target_include_directories(test_valhall2spirv_v71_audit PRIVATE
            ${V2S_TEST_VULKAN_INCLUDE_DIR}
        )
        target_link_libraries(test_valhall2spirv_v71_audit PRIVATE
            valhall2spirv
            nterp
            vulkend
            panthor_host_runtime
            ${CMAKE_DL_LIBS}
        )
        target_compile_options(test_valhall2spirv_v71_audit PRIVATE -Wall -Wextra -Wno-unused-parameter)
        add_test(NAME test_valhall2spirv_v71_audit COMMAND test_valhall2spirv_v71_audit)

        add_executable(test_valhall2spirv_bda_tlb
            tests/test_valhall2spirv_bda_tlb.cpp
        )
        target_include_directories(test_valhall2spirv_bda_tlb PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/generated
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/vulkend/include
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/nterp/include
            ${V2S_TEST_VULKAN_INCLUDE_DIR}
        )
        target_link_libraries(test_valhall2spirv_bda_tlb PRIVATE
            valhall2spirv
            nterp
            vulkend
            panthor_host_runtime
            ${CMAKE_DL_LIBS}
        )
        target_compile_features(test_valhall2spirv_bda_tlb PRIVATE cxx_std_20)
        target_compile_options(test_valhall2spirv_bda_tlb PRIVATE -Wall -Wextra -Wno-unused-parameter)
        add_test(NAME test_valhall2spirv_bda_tlb COMMAND test_valhall2spirv_bda_tlb)
    endif()
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
    add_test(
        NAME test_gen_spirv_emitter_check
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/gen_spirv_emitter.py --check
    )
    add_test(
        NAME test_spirv_z3_lifter_selftest
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/verify/run_spirv_z3_lifter_selftest.py
                --v2s-cli $<TARGET_FILE:v2s_cli>
    )
    add_test(
        NAME test_valhall2spirv_m3_ddmin_selftest
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/verify/ddmin.py --selftest
    )
    if(V2S_TEST_VULKAN_INCLUDE_DIR)
        add_test(
            NAME test_valhall2spirv_m3_fuzz_smoke
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/verify/fuzz_valhall2spirv.py
                    --iterations 100 --workers 2 --spirv-val-every 1 --lavapipe-every 1
                    --runner $<TARGET_FILE:test_valhall2spirv_m3_cfg>
        )
    endif()
endif()

cmake_minimum_required(VERSION 3.20)

# Strictly decoupled from valhall2spirv: never add valhall2spirv or libvulkan.so.1 here.
find_path(VULKEND_VULKAN_INCLUDE_DIR
    NAMES vulkan/vulkan.h
    HINTS
        "$ENV{VULKAN_SDK}/include"
        "/working_dir/c_10e3f35568c59d8e/build_env/tools/vulkan-headers/include"
)

if(NOT VULKEND_VULKAN_INCLUDE_DIR)
    message(FATAL_ERROR "src/vulkend requires vulkan/vulkan.h (VK_NO_PROTOTYPES)")
endif()

add_library(vulkend STATIC
    src/valhall_csf_gpu/vulkend_faults.cpp
    src/valhall_csf_gpu/vulkend_mem.cpp
    src/valhall_csf_gpu/vulkend_csf_decode.cpp
    src/valhall_csf_gpu/vulkend_descriptors.cpp
    src/valhall_csf_gpu/vulkend_desc_audit.cpp
    src/valhall_csf_gpu/vulkend_format_tile.cpp
    src/runtime/vulkend_shader_cache.cpp
    src/runtime/vulkend_runtime.cpp
    src/runtime/vulkend_state.cpp
    src/runtime/vulkend_device.cpp
    src/runtime/vulkend_write_watch.cpp
    src/runtime/vulkend_demand_d2h.cpp
    src/runtime/vulkend_gpu_pt.cpp
    src/runtime/vulkend_flat_slab_pool.cpp
    src/runtime/vulkend_flat_desc.cpp
    src/runtime/vulkend_host_present.cpp
)

set_target_properties(vulkend PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)

target_include_directories(vulkend
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/generated"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/valhall_csf_gpu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime"
        "${VULKEND_VULKAN_INCLUDE_DIR}"
)

target_compile_options(vulkend PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
)

target_link_libraries(vulkend PRIVATE pthread ${CMAKE_DL_LIBS})

# CI drift gate for generated CSF v10-v14 descriptor unpackers
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME test_gen_csf_descriptors_check
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tools/gen_csf_descriptors.py" --check
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

foreach(t IN ITEMS
    test_vulkend_arena
    test_vulkend_mem_faults
    test_vulkend_csf_decode
    test_vulkend_compute
    test_vulkend_format_tile
    test_vulkend_graphics
    test_vulkend_blend_msaa_indirect
    test_vulkend_batching
    test_vulkend_batching_leak
    test_vulkend_compute_to_gfx_zerocopy
    test_vulkend_desc_audit
    test_vulkend_phase8
    test_vulkend_phase9
    test_vulkend_v121
    test_vulkend_v122
    test_vulkend_v123
    test_vulkend_v124
    test_vulkend_v125
    test_vulkend_v126
    test_vulkend_v127
    test_vulkend_v128
    test_vulkend_v129
    test_vulkend_v130
    test_vulkend_v131
    test_vulkend_v132
    test_vulkend_v134
    test_vulkend_v135
    test_vulkend_v136
    test_vulkend_v137
    test_vulkend_v138
    test_vulkend_v142
    test_vulkend_v143
    test_vulkend_v144
    test_vulkend_v146
    test_vulkend_v148
    test_vulkend_v150
    test_vulkend_v151
    test_vulkend_v152
    test_vulkend_v154
    test_vulkend_v155
    test_vulkend_v156
    test_vulkend_v157
    test_vulkend_v158
    test_vulkend_v159
    test_vulkend_v160
    test_vulkend_v161
    test_vulkend_v162
    test_vulkend_v163
    test_vulkend_v164
    test_vulkend_v166
    test_vulkend_v168
    test_vulkend_v186
    test_vulkend_v196
    test_vulkend_v197
    test_vulkend_v198
    test_vulkend_v199
    test_vulkend_v200
    test_vulkend_v202
    test_vulkend_v209
    test_vulkend_v203
    test_vulkend_v204
    test_vulkend_v213
    test_vulkend_relaxed_slab_reclaim
    test_vulkend_flat_srdt
    test_vulkend_v237_g2g_persist
    test_vulkend_v238_afbc_tiled_gpu
    test_vulkend_v239_sprint3_d2h_sync
)
    add_executable(${t} "tests/${t}.cpp")
    set_target_properties(${t} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
    target_compile_options(${t} PRIVATE -UNDEBUG)
    target_include_directories(${t} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/generated"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/valhall_csf_gpu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime"
        "${VULKEND_VULKAN_INCLUDE_DIR}"
    )
    target_link_libraries(${t} PRIVATE vulkend pthread ${CMAKE_DL_LIBS})
    add_test(NAME ${t} COMMAND ${t})
endforeach()

target_include_directories(test_vulkend_v196 PRIVATE "${CMAKE_SOURCE_DIR}/valhall2spirv/include")
target_link_libraries(test_vulkend_v196 PRIVATE valhall2spirv)

target_include_directories(test_vulkend_v197 PRIVATE "${CMAKE_SOURCE_DIR}/valhall2spirv/include")
target_link_libraries(test_vulkend_v197 PRIVATE valhall2spirv)

target_include_directories(test_vulkend_v198 PRIVATE "${CMAKE_SOURCE_DIR}/valhall2spirv/include")
target_link_libraries(test_vulkend_v198 PRIVATE valhall2spirv)

target_include_directories(test_vulkend_v199 PRIVATE "${CMAKE_SOURCE_DIR}/valhall2spirv/include")
target_link_libraries(test_vulkend_v199 PRIVATE valhall2spirv)

target_include_directories(test_vulkend_v200 PRIVATE "${CMAKE_SOURCE_DIR}/valhall2spirv/include")
target_link_libraries(test_vulkend_v200 PRIVATE valhall2spirv)

target_include_directories(test_vulkend_v202 PRIVATE "${CMAKE_SOURCE_DIR}/valhall2spirv/include")
target_link_libraries(test_vulkend_v202 PRIVATE valhall2spirv)

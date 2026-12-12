cmake_minimum_required(VERSION 3.16)
project(valhall2spirv C)

add_library(valhall2spirv STATIC
    src/valhall_to_spirv.c
    src/valhall_to_spirv_vulkend.c
)

set_target_properties(valhall2spirv PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
)

target_include_directories(valhall2spirv PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/vulkend/include
)

target_compile_options(valhall2spirv PRIVATE
    -Wall -Wextra -Wno-unused-parameter
)

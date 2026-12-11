cmake_minimum_required(VERSION 3.20)

add_library(nterp STATIC
    generated/nterp_decode_gen.cpp
    src/nterp_warp.cpp
    src/nterp_softfloat.cpp
    src/nterp_alu.cpp
)

set_target_properties(nterp PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)

target_include_directories(nterp
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/generated"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_compile_options(nterp PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
)

# Task N0 CI drift gate: verify unified v9-v14 spec & generated decoder tables are in sync
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(
    NAME test_gen_nterp_spec_check
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tools/gen_nterp_spec.py" --check
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

# Task N1: Zero-allocation decoder & harvested v10/v11/v12 corpus + negative fault tests
add_executable(test_nterp_decode tests/test_nterp_decode.cpp)
set_target_properties(test_nterp_decode PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_include_directories(test_nterp_decode PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
)
target_compile_definitions(test_nterp_decode PRIVATE
    NTERP_CORPUS_PATH="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/valhall_corpus_v10_v12.bin"
)
target_link_libraries(test_nterp_decode PRIVATE nterp)
add_test(NAME test_nterp_decode COMMAND test_nterp_decode)

# Task N2: 16/32-lane warp state & Stage A/C unit suite
add_executable(test_nterp_stage_ac tests/test_nterp_stage_ac.cpp)
set_target_properties(test_nterp_stage_ac PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_include_directories(test_nterp_stage_ac PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
)
target_link_libraries(test_nterp_stage_ac PRIVATE nterp)
add_test(NAME test_nterp_stage_ac COMMAND test_nterp_stage_ac)

# Task N3: Bit-exact soft-float (_mali_*_sf32) & SWAR/SFU ALU boundary matrix
add_executable(test_nterp_softfloat_alu tests/test_nterp_softfloat_alu.cpp)
set_target_properties(test_nterp_softfloat_alu PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_include_directories(test_nterp_softfloat_alu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
)
target_link_libraries(test_nterp_softfloat_alu PRIVATE nterp)
add_test(NAME test_nterp_softfloat_alu COMMAND test_nterp_softfloat_alu)

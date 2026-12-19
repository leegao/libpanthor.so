cmake_minimum_required(VERSION 3.20)

add_library(nterp STATIC
    generated/nterp_decode_gen.cpp
    generated/nterp_eval_gen.cpp
    src/nterp_warp.cpp
    src/nterp_softfloat.cpp
    src/nterp_alu.cpp
    src/nterp_control_flow.cpp
    src/nterp_scoreboard.cpp
    src/nterp_mem.cpp
    src/nterp_gfx.cpp
    src/nterp_tex_fmt.cpp
    src/nterp_vulkend_adapter.cpp
)

set_target_properties(nterp PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)

target_include_directories(nterp
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/generated"
        "${CMAKE_SOURCE_DIR}/src/vulkend/include"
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
target_compile_options(test_nterp_decode PRIVATE -UNDEBUG)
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
target_compile_options(test_nterp_stage_ac PRIVATE -UNDEBUG)
target_include_directories(test_nterp_stage_ac PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
)
target_link_libraries(test_nterp_stage_ac PRIVATE nterp)
add_test(NAME test_nterp_stage_ac COMMAND test_nterp_stage_ac)

# Task N3: Bit-exact soft-float (_mali_*_sf32) & SWAR/SFU ALU boundary matrix
add_executable(test_nterp_softfloat_alu tests/test_nterp_softfloat_alu.cpp)
set_target_properties(test_nterp_softfloat_alu PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_options(test_nterp_softfloat_alu PRIVATE -UNDEBUG)
target_include_directories(test_nterp_softfloat_alu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
)
target_link_libraries(test_nterp_softfloat_alu PRIVATE nterp)
add_test(NAME test_nterp_softfloat_alu COMMAND test_nterp_softfloat_alu)

# Task N4: Divergent CFG reconvergence, 2x2 quad DISCARD, CLPER, WMASK, BARRIER, KABOOM
add_executable(test_nterp_control_flow tests/test_nterp_control_flow.cpp)
set_target_properties(test_nterp_control_flow PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_options(test_nterp_control_flow PRIVATE -UNDEBUG)
target_include_directories(test_nterp_control_flow PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
)
target_link_libraries(test_nterp_control_flow PRIVATE nterp)
add_test(NAME test_nterp_control_flow COMMAND test_nterp_control_flow)

# Task N5: LPAE memory, LOAD/STORE i8..i128, LD/ST_CHECKED, ATOM/ACMPXCHG, WLS/TLS, 8-slot scoreboard
add_executable(test_nterp_mem_scoreboard tests/test_nterp_mem_scoreboard.cpp)
set_target_properties(test_nterp_mem_scoreboard PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_options(test_nterp_mem_scoreboard PRIVATE -UNDEBUG)
target_include_directories(test_nterp_mem_scoreboard PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
)
target_link_libraries(test_nterp_mem_scoreboard PRIVATE nterp)
add_test(NAME test_nterp_mem_scoreboard COMMAND test_nterp_mem_scoreboard)

# Task N6: Software graphics units (LD_VAR, TEX, ATEST/r60, BLEND, LD/ST_TILE) & 2x2-quad rasterizer
add_executable(test_nterp_gfx_units tests/test_nterp_gfx_units.cpp)
set_target_properties(test_nterp_gfx_units PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_options(test_nterp_gfx_units PRIVATE -UNDEBUG)
target_include_directories(test_nterp_gfx_units PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
)
target_link_libraries(test_nterp_gfx_units PRIVATE nterp)
add_test(NAME test_nterp_gfx_units COMMAND test_nterp_gfx_units)

# Task N7: Single-source Z3 codegen drift gate & full-modifier miter
add_test(
    NAME test_gen_nterp_z3_check
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tools/verify/gen_nterp_z3.py" --check
)
add_test(
    NAME test_nterp_z3_miter
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tools/verify/run_nterp_z3_miter.py"
)

# Task N8: Valhall v9-v14 ISA Coverage Audit Gate
add_test(
    NAME test_audit_valhall_isa_coverage
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/tools/audit_valhall_isa_coverage.py"
)

# Task N8: Tier 1-3 Valhall ISA Conformance Test Suite
add_executable(test_valhall_isa_cts ${CMAKE_SOURCE_DIR}/tests/valhall_isa_cts/test_valhall_isa_cts.cpp)
set_target_properties(test_valhall_isa_cts PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_options(test_valhall_isa_cts PRIVATE -UNDEBUG)
target_include_directories(test_valhall_isa_cts PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/generated
    ${CMAKE_SOURCE_DIR}/src/vulkend/include
)
target_compile_definitions(test_valhall_isa_cts PRIVATE
    VALHALL_CORPUS_PATH="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/valhall_corpus_v10_v12.bin"
)
target_link_libraries(test_valhall_isa_cts PRIVATE nterp vulkend pthread ${CMAKE_DL_LIBS})
add_test(NAME test_valhall_isa_cts COMMAND test_valhall_isa_cts)

# Task V8: Lockstep differential verification (Lavapipe vs src/nterp)
add_executable(test_vulkend_lockstep_diff ${CMAKE_SOURCE_DIR}/src/vulkend/tests/test_vulkend_lockstep_diff.cpp)
set_target_properties(test_vulkend_lockstep_diff PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_options(test_vulkend_lockstep_diff PRIVATE -UNDEBUG)
target_include_directories(test_vulkend_lockstep_diff PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/generated
    ${CMAKE_SOURCE_DIR}/src/vulkend/include
)
target_link_libraries(test_vulkend_lockstep_diff PRIVATE vulkend nterp pthread ${CMAKE_DL_LIBS})
add_test(NAME test_vulkend_lockstep_diff COMMAND test_vulkend_lockstep_diff)

# Live CSF-to-nterp execution bridge (linked into libpanthor_emu.so & libmali_kbase_emu.so)
add_library(nterp_csf_bridge_obj OBJECT
    src/nterp_csf_bridge.cpp
    src/nterp_csf_gfx.cpp
)
set_target_properties(nterp_csf_bridge_obj PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(nterp_csf_bridge_obj PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
    "${CMAKE_SOURCE_DIR}/src/vulkend/include"
    "${CMAKE_SOURCE_DIR}/src/csf_emu"
    "${CMAKE_SOURCE_DIR}/valhall2spirv/include"
)
target_compile_options(nterp_csf_bridge_obj PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
)

# Checkpoint v48: Live CSF-to-nterp compute execution bridge end-to-end test
if(TARGET panthor_host_runtime)
add_executable(test_nterp_csf_live_bridge
    tests/test_nterp_csf_live_bridge.cpp
    $<TARGET_OBJECTS:nterp_csf_bridge_obj>
)
set_target_properties(test_nterp_csf_live_bridge PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_options(test_nterp_csf_live_bridge PRIVATE -UNDEBUG)
target_include_directories(test_nterp_csf_live_bridge PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/generated
    ${CMAKE_SOURCE_DIR}/src/vulkend/include
    ${CMAKE_SOURCE_DIR}/src/csf_emu
)
target_link_libraries(test_nterp_csf_live_bridge PRIVATE
    nterp vulkend panthor_host_runtime pthread ${CMAKE_DL_LIBS}
)
add_test(NAME test_nterp_csf_live_bridge COMMAND test_nterp_csf_live_bridge)

add_executable(test_nterp_v49_images_subgroups_ddk tests/test_nterp_v49_images_subgroups_ddk.cpp)
target_link_libraries(test_nterp_v49_images_subgroups_ddk PRIVATE nterp vulkend)
add_test(NAME test_nterp_v49_images_subgroups_ddk COMMAND test_nterp_v49_images_subgroups_ddk)

add_executable(test_nterp_v50_compute_lpae tests/test_nterp_v50_compute_lpae.cpp)
target_include_directories(test_nterp_v50_compute_lpae PRIVATE ${CMAKE_SOURCE_DIR}/src/csf_emu)
target_link_libraries(test_nterp_v50_compute_lpae PRIVATE nterp vulkend panthor_host_runtime)
add_test(NAME test_nterp_v50_compute_lpae COMMAND test_nterp_v50_compute_lpae)

add_executable(test_nterp_v51_compute_gfx tests/test_nterp_v51_compute_gfx.cpp)
set_target_properties(test_nterp_v51_compute_gfx PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_options(test_nterp_v51_compute_gfx PRIVATE -UNDEBUG)
target_link_libraries(test_nterp_v51_compute_gfx PRIVATE nterp vulkend pthread ${CMAKE_DL_LIBS})
add_test(NAME test_nterp_v51_compute_gfx COMMAND test_nterp_v51_compute_gfx)

add_executable(test_vulkend_graphics_lockstep_diff ${CMAKE_SOURCE_DIR}/src/vulkend/tests/test_vulkend_graphics_lockstep_diff.cpp)
set_target_properties(test_vulkend_graphics_lockstep_diff PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_options(test_vulkend_graphics_lockstep_diff PRIVATE -UNDEBUG)
target_include_directories(test_vulkend_graphics_lockstep_diff PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/generated
    ${CMAKE_SOURCE_DIR}/src/vulkend/include
    ${CMAKE_SOURCE_DIR}/valhall2spirv/include
)
target_link_libraries(test_vulkend_graphics_lockstep_diff PRIVATE vulkend nterp valhall2spirv pthread ${CMAKE_DL_LIBS})
add_test(NAME test_vulkend_graphics_lockstep_diff COMMAND test_vulkend_graphics_lockstep_diff)

add_executable(test_nterp_v52_blend_earlyzs_tex tests/test_nterp_v52_blend_earlyzs_tex.cpp)
set_target_properties(test_nterp_v52_blend_earlyzs_tex PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_options(test_nterp_v52_blend_earlyzs_tex PRIVATE -UNDEBUG)
target_link_libraries(test_nterp_v52_blend_earlyzs_tex PRIVATE nterp vulkend pthread ${CMAKE_DL_LIBS})
add_test(NAME test_nterp_v52_blend_earlyzs_tex COMMAND test_nterp_v52_blend_earlyzs_tex)

add_executable(test_nterp_v53_ddk_parity tests/test_nterp_v53_ddk_parity.cpp)
set_target_properties(test_nterp_v53_ddk_parity PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_include_directories(test_nterp_v53_ddk_parity PRIVATE ${CMAKE_SOURCE_DIR}/src/csf_emu)
target_link_libraries(test_nterp_v53_ddk_parity PRIVATE nterp vulkend panthor_host_runtime pthread ${CMAKE_DL_LIBS})
add_test(NAME test_nterp_v53_ddk_parity COMMAND test_nterp_v53_ddk_parity)

# Checkpoint v56 (M-56): Single-source Layer-2 DSL evaluator & 20-seed scoreboard fuzzing
add_executable(test_nterp_v56_dsl_scoreboard tests/test_nterp_v56_dsl_scoreboard.cpp)
set_target_properties(test_nterp_v56_dsl_scoreboard PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_include_directories(test_nterp_v56_dsl_scoreboard PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
    "${CMAKE_SOURCE_DIR}/src/vulkend/include"
)
target_link_libraries(test_nterp_v56_dsl_scoreboard PRIVATE nterp vulkend)
add_test(NAME test_nterp_v56_dsl_scoreboard COMMAND test_nterp_v56_dsl_scoreboard)

# Checkpoint v57 (M-57): ARM DDK r54p3 graphics parity (LD_VAR_SPECIAL frag_z, large points, depth clamp, blend)
add_executable(test_nterp_v57_gfx_parity tests/test_nterp_v57_gfx_parity.cpp)
set_target_properties(test_nterp_v57_gfx_parity PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_include_directories(test_nterp_v57_gfx_parity PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
    "${CMAKE_SOURCE_DIR}/src/vulkend/include"
    "${CMAKE_SOURCE_DIR}/src/csf_emu"
)
target_link_libraries(test_nterp_v57_gfx_parity PRIVATE nterp vulkend panthor_host_runtime pthread ${CMAKE_DL_LIBS})
add_test(NAME test_nterp_v57_gfx_parity COMMAND test_nterp_v57_gfx_parity)

add_executable(test_nterp_v60_var_tex_3d_cube tests/test_nterp_v60_var_tex_3d_cube.cpp)
target_link_libraries(test_nterp_v60_var_tex_3d_cube PRIVATE nterp vulkend)
target_include_directories(test_nterp_v60_var_tex_3d_cube PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/vulkend/include
)
add_test(NAME test_nterp_v60_var_tex_3d_cube COMMAND test_nterp_v60_var_tex_3d_cube)

add_executable(test_nterp_v62_acmpxchg_idvs_v11
    tests/test_nterp_v62_acmpxchg_idvs_v11.cpp
    $<TARGET_OBJECTS:nterp_csf_bridge_obj>
)
set_target_properties(test_nterp_v62_acmpxchg_idvs_v11 PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_include_directories(test_nterp_v62_acmpxchg_idvs_v11 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
    "${CMAKE_SOURCE_DIR}/src/vulkend/include"
    "${CMAKE_SOURCE_DIR}/src/csf_emu"
)
target_link_libraries(test_nterp_v62_acmpxchg_idvs_v11 PRIVATE nterp vulkend panthor_host_runtime pthread ${CMAKE_DL_LIBS})
add_test(NAME test_nterp_v62_acmpxchg_idvs_v11 COMMAND test_nterp_v62_acmpxchg_idvs_v11)

add_executable(test_nterp_v63_msaa_stride_atom
    tests/test_nterp_v63_msaa_stride_atom.cpp
    $<TARGET_OBJECTS:nterp_csf_bridge_obj>
)
set_target_properties(test_nterp_v63_msaa_stride_atom PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_include_directories(test_nterp_v63_msaa_stride_atom PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
    "${CMAKE_SOURCE_DIR}/src/vulkend/include"
    "${CMAKE_SOURCE_DIR}/src/csf_emu"
)
target_link_libraries(test_nterp_v63_msaa_stride_atom PRIVATE nterp vulkend panthor_host_runtime pthread ${CMAKE_DL_LIBS})
add_test(NAME test_nterp_v63_msaa_stride_atom COMMAND test_nterp_v63_msaa_stride_atom)

add_executable(test_nterp_v64_afbc_depth_clamp
    tests/test_nterp_v64_afbc_depth_clamp.cpp
    $<TARGET_OBJECTS:nterp_csf_bridge_obj>
)
set_target_properties(test_nterp_v64_afbc_depth_clamp PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_include_directories(test_nterp_v64_afbc_depth_clamp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
    "${CMAKE_SOURCE_DIR}/src/vulkend/include"
    "${CMAKE_SOURCE_DIR}/src/csf_emu"
)
target_link_libraries(test_nterp_v64_afbc_depth_clamp PRIVATE nterp vulkend panthor_host_runtime pthread ${CMAKE_DL_LIBS})
add_test(NAME test_nterp_v64_afbc_depth_clamp COMMAND test_nterp_v64_afbc_depth_clamp)

add_executable(test_nterp_v109_oracle_and_v12
    tests/test_nterp_v109_oracle_and_v12.cpp
    $<TARGET_OBJECTS:nterp_csf_bridge_obj>
)
set_target_properties(test_nterp_v109_oracle_and_v12 PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_include_directories(test_nterp_v109_oracle_and_v12 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated"
    "${CMAKE_SOURCE_DIR}/src/vulkend/include"
    "${CMAKE_SOURCE_DIR}/src/csf_emu"
)
target_link_libraries(test_nterp_v109_oracle_and_v12 PRIVATE nterp vulkend panthor_host_runtime pthread ${CMAKE_DL_LIBS})
add_test(NAME test_nterp_v109_oracle_and_v12 COMMAND test_nterp_v109_oracle_and_v12)

# WS-5: 4-Oracle CI CTest Labels (Oracle A: soft-float, B: Lavapipe, C: Z3 miter, D: HW corpus + 639 C_exec)
set_tests_properties(test_nterp_softfloat_alu PROPERTIES LABELS "oracle;oracle_a")
set_tests_properties(test_vulkend_lockstep_diff PROPERTIES LABELS "oracle;oracle_b")
set_tests_properties(test_gen_nterp_z3_check test_nterp_z3_miter PROPERTIES LABELS "oracle;oracle_c")
set_tests_properties(test_valhall_isa_cts test_audit_valhall_isa_coverage PROPERTIES LABELS "oracle;oracle_d")

endif() # TARGET panthor_host_runtime

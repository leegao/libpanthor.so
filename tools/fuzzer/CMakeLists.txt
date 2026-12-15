# tools/fuzzer/CMakeLists.txt
# Self-contained differential fuzzer & corpus harness for valhall2spirv + nterp.
# Architectural invariant (Gate 7): nothing in src/vulkend/, src/nterp/, or
# valhall2spirv/ may depend on or include anything from tools/fuzzer/.

option(PANTHOR_FUZZER_ASAN "Build panthor_fuzzer with AddressSanitizer + UBSan" OFF)

add_library(panthor_fuzzer_core STATIC
    src/corpus_db.cpp
    src/oracle_nterp.cpp
    src/oracle_v2s.cpp
    src/triage.cpp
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
target_include_directories(panthor_fuzzer PRIVATE
    ${CMAKE_SOURCE_DIR}/src/nterp/include
)
target_link_libraries(panthor_fuzzer PRIVATE panthor_fuzzer_core)

add_executable(test_fuzzer_worker_isolation tests/test_fuzzer_worker_isolation.cpp)
target_compile_features(test_fuzzer_worker_isolation PRIVATE cxx_std_20)
target_compile_definitions(test_fuzzer_worker_isolation PRIVATE
    PANTHOR_REPO_ROOT="${CMAKE_SOURCE_DIR}"
    PANTHOR_FUZZER_TEST_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}"
)
target_link_libraries(test_fuzzer_worker_isolation PRIVATE panthor_fuzzer_core)
add_test(NAME test_fuzzer_worker_isolation COMMAND test_fuzzer_worker_isolation)
set_tests_properties(test_fuzzer_worker_isolation PROPERTIES
    ENVIRONMENT "VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
)

if(PANTHOR_FUZZER_ASAN)
    foreach(_tgt panthor_fuzzer_core panthor_fuzzer test_fuzzer_worker_isolation)
        target_compile_options(${_tgt} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${_tgt} PRIVATE -fsanitize=address,undefined)
    endforeach()
endif()

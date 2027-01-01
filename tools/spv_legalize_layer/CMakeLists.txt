# Opt-in Vulkan explicit layer (VK_LAYER_PANTHOR_spv_legalize) legalizing
# DXVK OpConstantComposite with spec-constant operands into OpSpecConstantComposite.

add_library(spv_legalize_pass STATIC
    spv_legalize_pass.cpp
)
target_include_directories(spv_legalize_pass PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_compile_options(spv_legalize_pass PRIVATE
    -Wall -Wextra -Wno-unused-parameter -fPIC
)

add_executable(test_spv_legalize_layer
    test_spv_legalize_layer.cpp
)
target_link_libraries(test_spv_legalize_layer PRIVATE spv_legalize_pass)
add_test(NAME test_spv_legalize_layer COMMAND test_spv_legalize_layer)

find_path(SPV_LEGALIZE_VULKAN_INCLUDE_DIR
    NAMES vulkan/vk_layer.h
    HINTS ENV CPATH
)

if(SPV_LEGALIZE_VULKAN_INCLUDE_DIR)
    add_library(VkLayer_panthor_spv_legalize SHARED
        spv_legalize_layer.cpp
    )
    target_include_directories(VkLayer_panthor_spv_legalize PRIVATE
        ${SPV_LEGALIZE_VULKAN_INCLUDE_DIR}
    )
    target_compile_options(VkLayer_panthor_spv_legalize PRIVATE
        -Wall -Wextra -Wno-unused-parameter -fvisibility=hidden
    )
    target_link_libraries(VkLayer_panthor_spv_legalize PRIVATE spv_legalize_pass pthread ${CMAKE_DL_LIBS})

    set(SPV_LEGALIZE_LAYER_LIB_PATH "${CMAKE_CURRENT_BINARY_DIR}/libVkLayer_panthor_spv_legalize.so")
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/VkLayer_panthor_spv_legalize.json.in"
        "${CMAKE_CURRENT_BINARY_DIR}/VkLayer_panthor_spv_legalize.json"
        @ONLY
    )
else()
    message(STATUS "spv_legalize_layer: vulkan/vk_layer.h not found; skipping VkLayer_panthor_spv_legalize")
endif()

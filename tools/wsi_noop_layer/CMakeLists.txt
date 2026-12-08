# Standalone headless WSI no-op Vulkan explicit layer.
# Kept strictly separate from panthor_ko and mali_kbase_ko.

find_path(WSI_NOOP_VULKAN_INCLUDE_DIR
    NAMES vulkan/vk_layer.h
    HINTS ENV CPATH
)

if(WSI_NOOP_VULKAN_INCLUDE_DIR)
    add_library(VkLayer_wsi_noop SHARED
        wsi_noop_layer.c
    )
    target_include_directories(VkLayer_wsi_noop PRIVATE
        ${WSI_NOOP_VULKAN_INCLUDE_DIR}
    )
    target_compile_options(VkLayer_wsi_noop PRIVATE
        -Wall -Wextra -Wno-unused-parameter -fvisibility=hidden
    )
    target_link_libraries(VkLayer_wsi_noop PRIVATE pthread)

    set(WSI_NOOP_LAYER_LIB_PATH "${CMAKE_CURRENT_BINARY_DIR}/libVkLayer_wsi_noop.so")
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/VkLayer_wsi_noop.json.in"
        "${CMAKE_CURRENT_BINARY_DIR}/VkLayer_wsi_noop.json"
        @ONLY
    )

    add_executable(test_v19_wsi_noop_layer
        test_v19_wsi_noop_layer.c
    )
    target_include_directories(test_v19_wsi_noop_layer PRIVATE
        ${WSI_NOOP_VULKAN_INCLUDE_DIR}
    )
    target_compile_definitions(test_v19_wsi_noop_layer PRIVATE
        WSI_NOOP_LAYER_DIR="${CMAKE_CURRENT_BINARY_DIR}"
        WSI_NOOP_LAYER_SO="${CMAKE_CURRENT_BINARY_DIR}/libVkLayer_wsi_noop.so"
    )
    target_link_libraries(test_v19_wsi_noop_layer PRIVATE ${CMAKE_DL_LIBS} pthread)
    add_test(NAME test_v19_wsi_noop_layer COMMAND test_v19_wsi_noop_layer)
else()
    message(STATUS "wsi_noop_layer: vulkan/vk_layer.h not found; skipping standalone WSI no-op layer")
endif()

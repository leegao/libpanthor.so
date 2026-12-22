# Standalone headed zero-copy WSI host-present Vulkan layer (Phase 7D Option B).
# Kept strictly separate from panthor_ko and mali_kbase_ko; resolves
# nterp_csf_bridge_export_wsi_dmabuf() dynamically via dlsym() when present.

find_path(WSI_HOST_PRESENT_VULKAN_INCLUDE_DIR
    NAMES vulkan/vk_layer.h
    HINTS ENV CPATH
)

if(WSI_HOST_PRESENT_VULKAN_INCLUDE_DIR)
    add_library(VkLayer_panthor_wsi_host_present SHARED
        wsi_host_present_layer.c
    )
    target_include_directories(VkLayer_panthor_wsi_host_present PRIVATE
        ${WSI_HOST_PRESENT_VULKAN_INCLUDE_DIR}
    )
    target_compile_options(VkLayer_panthor_wsi_host_present PRIVATE
        -Wall -Wextra -Wno-unused-parameter -fvisibility=hidden
    )
    target_link_libraries(VkLayer_panthor_wsi_host_present PRIVATE ${CMAKE_DL_LIBS} pthread)

    set(WSI_HOST_PRESENT_LAYER_LIB_PATH
        "${CMAKE_CURRENT_BINARY_DIR}/libVkLayer_panthor_wsi_host_present.so")
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/VkLayer_panthor_wsi_host_present.json.in"
        "${CMAKE_CURRENT_BINARY_DIR}/VkLayer_panthor_wsi_host_present.json"
        @ONLY
    )

    add_executable(test_v121_wsi_host_present_layer
        test_wsi_host_present_layer.c
    )
    target_include_directories(test_v121_wsi_host_present_layer PRIVATE
        ${WSI_HOST_PRESENT_VULKAN_INCLUDE_DIR}
        ${CMAKE_SOURCE_DIR}/src/nterp/include
    )
    target_compile_definitions(test_v121_wsi_host_present_layer PRIVATE
        WSI_HOST_PRESENT_LAYER_DIR="${CMAKE_CURRENT_BINARY_DIR}"
        WSI_HOST_PRESENT_LAYER_SO="${CMAKE_CURRENT_BINARY_DIR}/libVkLayer_panthor_wsi_host_present.so"
    )
    target_link_libraries(test_v121_wsi_host_present_layer PRIVATE ${CMAKE_DL_LIBS} pthread)
    add_test(NAME test_v121_wsi_host_present_layer COMMAND test_v121_wsi_host_present_layer)
else()
    message(STATUS "wsi_host_present_layer: vulkan/vk_layer.h not found; skipping")
endif()

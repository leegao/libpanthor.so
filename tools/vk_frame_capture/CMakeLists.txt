# Standalone Vulkan-layer frame capture & cross-ICD replay tool.
# Records at the Vulkan API layer so captured .vkfc frames can be replayed
# on any ICD (panvk + libpanthor_emu.so, RADV, Lavapipe, etc.).

find_path(VKFC_VULKAN_INCLUDE_DIR
    NAMES vulkan/vk_layer.h
    HINTS ENV CPATH
)

if(VKFC_VULKAN_INCLUDE_DIR)
    add_library(VkLayer_panthor_frame_capture SHARED
        vkfc_layer.cpp
    )
    target_include_directories(VkLayer_panthor_frame_capture PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${VKFC_VULKAN_INCLUDE_DIR}
    )
    target_compile_features(VkLayer_panthor_frame_capture PRIVATE cxx_std_17)
    target_compile_options(VkLayer_panthor_frame_capture PRIVATE
        -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -fvisibility=hidden
    )
    target_link_libraries(VkLayer_panthor_frame_capture PRIVATE ${CMAKE_DL_LIBS} pthread)

    set(VKFC_LAYER_LIB_PATH
        "${CMAKE_CURRENT_BINARY_DIR}/libVkLayer_panthor_frame_capture.so")
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/VkLayer_panthor_frame_capture.json.in"
        "${CMAKE_CURRENT_BINARY_DIR}/VkLayer_panthor_frame_capture.json"
        @ONLY
    )

    add_executable(vk_frame_replay
        vkfc_replay.cpp
    )
    target_include_directories(vk_frame_replay PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${VKFC_VULKAN_INCLUDE_DIR}
    )
    target_compile_features(vk_frame_replay PRIVATE cxx_std_17)
    target_compile_options(vk_frame_replay PRIVATE -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
    target_link_libraries(vk_frame_replay PRIVATE vulkan ${CMAKE_DL_LIBS} pthread)

    add_executable(test_vk_frame_capture
        test_vk_frame_capture.cpp
    )
    target_include_directories(test_vk_frame_capture PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${VKFC_VULKAN_INCLUDE_DIR}
    )
    target_compile_features(test_vk_frame_capture PRIVATE cxx_std_17)
    target_compile_definitions(test_vk_frame_capture PRIVATE
        VKFC_LAYER_DIR="${CMAKE_CURRENT_BINARY_DIR}"
        VKFC_REPLAY_BIN="$<TARGET_FILE:vk_frame_replay>"
    )
    target_link_libraries(test_vk_frame_capture PRIVATE vulkan ${CMAKE_DL_LIBS} pthread)
    add_test(NAME test_vk_frame_capture COMMAND test_vk_frame_capture)
else()
    message(STATUS "vk_frame_capture: vulkan/vk_layer.h not found; skipping")
endif()

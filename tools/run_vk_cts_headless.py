#!/usr/bin/env python3
"""Freeze-proof headless Vulkan CTS runner for PanVK (panthor_ko) and ARM DDK r54p3 (mali_kbase_ko).

Uses self-contained repository-relative paths under `third_party/prebuilts/`
(populated via `tools/setup_prebuilts.py`) so it runs identically on local
workstations and GitHub CI with zero external session paths.

Runs each dEQP-VK test case in an isolated process group with a hard wall-clock
timeout and SIGKILL cleanup (`os.killpg`) so stalled tests can never freeze the runner.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_CASES: List[str] = [
    # 1. Info & Device Enumeration
    "dEQP-VK.info.build",
    "dEQP-VK.info.device",
    "dEQP-VK.info.device_extensions",
    "dEQP-VK.info.device_memory_properties",
    "dEQP-VK.info.device_mandatory_features",
    # 2. API Smoke (Graphics, Compute, Shaders, Samplers)
    "dEQP-VK.api.smoke.create_sampler",
    "dEQP-VK.api.smoke.create_shader",
    "dEQP-VK.api.smoke.triangle",
    "dEQP-VK.api.smoke.asm_triangle",
    "dEQP-VK.api.smoke.compute",
    # 3. Device Init & Priorities
    "dEQP-VK.api.device_init.create_device_features2.basic",
    "dEQP-VK.api.device_init.create_device_global_priority.basic",
    "dEQP-VK.api.device_init.create_device_global_priority_query.basic",
    # 4. Object Management
    "dEQP-VK.api.object_management.single.buffer_storage_small",
    "dEQP-VK.api.object_management.single.buffer_storage_large",
    "dEQP-VK.api.object_management.single.buffer_uniform_small",
    "dEQP-VK.api.object_management.single.buffer_view_storage_r8g8b8a8_unorm",
    # 5. Memory Allocation & Mapping
    "dEQP-VK.memory.allocation.basic.size_128.forward.count_1",
    "dEQP-VK.memory.allocation.basic.size_128.forward.count_100",
    "dEQP-VK.memory.allocation.basic.size_128.mixed.count_1",
    "dEQP-VK.memory.mapping.dedicated_alloc.buffer.full.1048577.flush",
    "dEQP-VK.memory.mapping.dedicated_alloc.buffer.full.1048577.invalidate",
    "dEQP-VK.memory.mapping.dedicated_alloc.buffer.full.1048577.remap",
    # 6. Synchronization Smoke
    "dEQP-VK.synchronization.smoke.fences",
    "dEQP-VK.synchronization.smoke.binary_semaphores",
    "dEQP-VK.synchronization.smoke.compute",
    # 7. Synchronization Basic Fences
    "dEQP-VK.synchronization.basic.fence.empty_submit",
    "dEQP-VK.synchronization.basic.fence.one",
    "dEQP-VK.synchronization.basic.fence.multi",
    "dEQP-VK.synchronization.basic.fence.multi_waitall_false",
    "dEQP-VK.synchronization.basic.fence.multiple_signaled",
    # 8. Synchronization Basic Binary Semaphores
    "dEQP-VK.synchronization.basic.binary_semaphore.one_queue",
    "dEQP-VK.synchronization.basic.binary_semaphore.chain",
    "dEQP-VK.synchronization.basic.binary_semaphore.multi_queue",
    # 9. Synchronization Basic Timeline Semaphores
    "dEQP-VK.synchronization.basic.timeline_semaphore.one_queue",
    "dEQP-VK.synchronization.basic.timeline_semaphore.chain",
    "dEQP-VK.synchronization.basic.timeline_semaphore.two_threads",
    "dEQP-VK.synchronization.basic.timeline_semaphore.wait_for_all_current_value",
    # 10. External Memory / Fence / Semaphore (DMA-BUF & sync_file)
    "dEQP-VK.api.external.memory.opaque_fd.dedicated.buffer.info",
    "dEQP-VK.api.external.memory.opaque_fd.dedicated.buffer.bind_export_import_bind",
    "dEQP-VK.api.external.fence.sync_fd.dup_temporary",
    "dEQP-VK.api.external.fence.sync_fd.export_multiple_times_temporary",
    "dEQP-VK.api.external.semaphore.sync_fd.dup_temporary",
    "dEQP-VK.api.external.semaphore.opaque_fd.dup2_permanent",
    # 11. Copy & Blit
    "dEQP-VK.api.copy_and_blit.core.buffer_to_buffer.partial",
    "dEQP-VK.api.copy_and_blit.core.buffer_to_buffer.regions",
    # 12. Compute Pipeline
    "dEQP-VK.compute.pipeline.basic.atomic_barrier_sum_small",
    "dEQP-VK.compute.pipeline.basic.concurrent_compute",
    # 13. Graphics Draw & Renderpass (Tiler Heap)
    "dEQP-VK.draw.renderpass.simple_draw.simple_draw_triangle_list",
    "dEQP-VK.draw.renderpass.simple_draw.simple_draw_instanced_triangle_list",
    # 14. Query Pool & Headless WSI
    "dEQP-VK.query_pool.occlusion_query.basic_precise",
    "dEQP-VK.wsi.headless.colorspace.basic",
    "dEQP-VK.wsi.headless.colorspace.extensions",
    # 15. Wave-2 Extended Coverage (sync2, external opaque_fd dup2/dup3, stress, command buffers)
    "dEQP-VK.api.external.semaphore.opaque_fd.dup2_temporary",
    "dEQP-VK.api.external.semaphore.opaque_fd.dup3_permanent",
    "dEQP-VK.api.external.fence.opaque_fd.dup2_permanent",
    "dEQP-VK.api.external.fence.opaque_fd.dup3_permanent",
    "dEQP-VK.api.external.fence.sync_fd.dup2_temporary",
    "dEQP-VK.api.external.semaphore.sync_fd.dup2_temporary",
    "dEQP-VK.synchronization2.smoke.binary_semaphores",
    "dEQP-VK.synchronization2.basic.binary_semaphore.chain",
    "dEQP-VK.synchronization2.basic.timeline_semaphore.one_queue",
    "dEQP-VK.synchronization2.basic.timeline_semaphore.chain",
    "dEQP-VK.memory.allocation.basic.size_128.forward.count_1000",
    "dEQP-VK.api.command_buffers.allocate_many_primary",
    "dEQP-VK.api.device_init.create_device_queue2.basic",
    # 16. Wave-3 Extended Coverage (sparse_resources, sync2 multi-queue, external opaque_fd images, memory random stress)
    "dEQP-VK.sparse_resources.buffer.index_buffer.device_group_sparse_binding",
    "dEQP-VK.sparse_resources.buffer.index_buffer.device_group_sparse_residency",
    "dEQP-VK.sparse_resources.image_sparse_residency.2d.a8_unorm.512_256_1",
    "dEQP-VK.sparse_resources.shader_intrinsics.2d_array_sparse_fetch.b10x6g10x6r10x6g10x6_422_unorm_4pack16.128_128_8",
    "dEQP-VK.synchronization2.basic.binary_semaphore.multi_queue",
    "dEQP-VK.synchronization2.basic.binary_semaphore.multi_queue_typed",
    "dEQP-VK.synchronization2.basic.timeline_semaphore.multi_queue",
    "dEQP-VK.synchronization2.op.multi_queue.binary_semaphore.write_blit_image_read_blit_image.image_128_r32_uint_concurrent",
    "dEQP-VK.api.external.memory.opaque_fd.dedicated.image.info",
    "dEQP-VK.api.external.memory.opaque_fd.dedicated.image.bind_export_import_bind",
    "dEQP-VK.api.external.memory.opaque_fd.dedicated.image.export_bind_import_bind",
    "dEQP-VK.api.external.memory.opaque_fd.suballocated.image.info",
    "dEQP-VK.api.external.memory.opaque_fd.suballocated.image.bind_export_import_bind",
    "dEQP-VK.api.external.memory.opaque_fd.suballocated.image.export_bind_import_bind",
    "dEQP-VK.memory.allocation.random.0",
    "dEQP-VK.memory.allocation.random.1",
    "dEQP-VK.memory.allocation.random.10",
    "dEQP-VK.memory.allocation.random.11",
    # 17. Wave-4 Broad Module Coverage (pipeline, ubo, ssbo, texture, robustness, subgroups, memory_model,
    #     fragment_ops, clipping, rasterization, spirv, glsl, descriptor_indexing, image atomics,
    #     indirect_dispatch, api.buffer, api.image_clearing, api.descriptor_pool, binding_model, cmdbuf)
    "dEQP-VK.pipeline.monolithic.blend.format.r8g8b8a8_unorm.states.color_1mca_1mca_rsub_alpha_o_1mdc_sub-color_sc_dc_add_alpha_1mcc_ca_add-color_sc_da_rsub_alpha_sa_ca_min-color_o_1msc_max_alpha_ca_1msc_max",
    "dEQP-VK.pipeline.monolithic.push_constant.compute_pipeline.non_uniform_index",
    "dEQP-VK.pipeline.monolithic.push_constant.compute_pipeline.overwrite",
    "dEQP-VK.pipeline.monolithic.push_constant.compute_pipeline.simple_test",
    "dEQP-VK.pipeline.monolithic.creation_feedback.compute_tests.compute_stage",
    "dEQP-VK.pipeline.monolithic.creation_feedback.compute_tests.compute_stage_delayed_destroy",
    "dEQP-VK.pipeline.monolithic.creation_feedback.compute_tests.compute_stage_no_cache",
    "dEQP-VK.ubo.single_basic_type.std140.bool.both",
    "dEQP-VK.ubo.single_basic_type.std140.bool.both_comp_access",
    "dEQP-VK.ubo.single_basic_type.std140.bool.compute",
    "dEQP-VK.ssbo.layout.single_basic_type.std430.bool",
    "dEQP-VK.ssbo.layout.single_basic_type.std430.bvec2",
    "dEQP-VK.ssbo.layout.single_basic_type.std430.bvec3",
    "dEQP-VK.texture.filtering.2d.formats.r8g8b8a8_unorm.cubic",
    "dEQP-VK.texture.filtering.2d.formats.r8g8b8a8_unorm.cubic_compute",
    "dEQP-VK.texture.filtering.2d.formats.r8g8b8a8_unorm.cubic_mipmap_linear",
    "dEQP-VK.robustness.buffer_access.through_pointers.compute.reads.16B_in_memory_with_scalar_f32",
    "dEQP-VK.robustness.buffer_access.through_pointers.compute.reads.16B_in_memory_with_scalar_s32",
    "dEQP-VK.robustness.buffer_access.through_pointers.compute.reads.16B_in_memory_with_scalar_s64",
    "dEQP-VK.query_pool.statistics_query.host_query_reset.clipping_invocations.primary.32bits_cmdcopyquerypoolresults_line_list_clear_color_geometry",
    "dEQP-VK.query_pool.statistics_query.host_query_reset.clipping_invocations.primary.32bits_cmdcopyquerypoolresults_line_list_clear_color_vertex",
    "dEQP-VK.subgroups.basic.compute.subgroupbarrier",
    "dEQP-VK.subgroups.basic.compute.subgroupbarrier_requiredsubgroupsize",
    "dEQP-VK.subgroups.basic.compute.subgroupelect",
    "dEQP-VK.memory_model.message_passing.core11.u32.coherent.control_and_memory_barrier.atomicwrite.subgroup.payload_local.buffer.guard_nonlocal.buffer.comp",
    "dEQP-VK.memory_model.message_passing.core11.u32.coherent.control_and_memory_barrier.atomicwrite.subgroup.payload_local.image.guard_nonlocal.buffer.comp",
    "dEQP-VK.fragment_operations.early_fragment.discard_early_and_late_fragment_tests_depth",
    "dEQP-VK.fragment_operations.early_fragment.discard_early_and_late_fragment_tests_stencil",
    "dEQP-VK.fragment_operations.early_fragment.discard_early_fragment_tests_depth",
    "dEQP-VK.clipping.clip_volume.clipped.large_points",
    "dEQP-VK.clipping.clip_volume.clipped.wide_lines_axis_aligned",
    "dEQP-VK.clipping.clip_volume.clipped.wide_lines_diagonal",
    "dEQP-VK.rasterization.primitives.dynamic_stipple.bresenham_line_strip",
    "dEQP-VK.rasterization.primitives.dynamic_stipple.bresenham_line_strip_wide",
    "dEQP-VK.spirv_assembly.instruction.compute.opnop.all",
    "dEQP-VK.glsl.builtin.function.common.abs.int_highp_compute",
    "dEQP-VK.glsl.builtin.function.common.abs.int_mediump_compute",
    "dEQP-VK.glsl.builtin.function.common.abs.ivec2_highp_compute",
    "dEQP-VK.descriptor_indexing.after_bind_and_loop.combined_image_sampler",
    "dEQP-VK.descriptor_indexing.after_bind_and_loop.combined_image_sampler_after_bind",
    "dEQP-VK.descriptor_indexing.after_bind_and_loop.combined_image_sampler_after_bind_in_loop",
    "dEQP-VK.image.atomic_operations.add.1d.notransfer.normal_read.normal_img.r32f_end_result",
    "dEQP-VK.image.atomic_operations.add.1d.notransfer.normal_read.normal_img.r32f_end_result_linear",
    "dEQP-VK.compute.pipeline.indirect_dispatch.gen_in_compute.empty_command",
    "dEQP-VK.compute.pipeline.indirect_dispatch.gen_in_compute.empty_command_x",
    "dEQP-VK.compute.pipeline.indirect_dispatch.gen_in_compute.empty_command_x_device_address",
    "dEQP-VK.api.buffer.basic.max_size",
    "dEQP-VK.api.buffer.basic.max_size_sparse",
    "dEQP-VK.api.buffer.basic.size_max_uint64",
    "dEQP-VK.api.image_clearing.core.clear_color_image.2d.linear.multiple_layers.a1b5g5r5_unorm_pack16",
    "dEQP-VK.api.image_clearing.core.clear_color_image.2d.linear.multiple_layers.a1b5g5r5_unorm_pack16_1x33",
    "dEQP-VK.api.descriptor_pool.out_of_bounds_set_count_1024_combined_sampler",
    "dEQP-VK.api.descriptor_pool.out_of_bounds_set_count_1024_storage_buffer",
    "dEQP-VK.api.descriptor_pool.out_of_bounds_set_count_1024_uniform_buffer",
    "dEQP-VK.api.pipeline.pipeline_layout.lifetime.compute",
    "dEQP-VK.api.pipeline.pipeline_layout.lifetime.destroy_after_compute_pipeline_construction",
    "dEQP-VK.api.pipeline.pipeline_layout.lifetime.destroy_after_end",
    "dEQP-VK.binding_model.shader_access.primary_cmd_buf.bind.combined_image_sampler_immutable.compute.descriptor_array.1d",
    "dEQP-VK.binding_model.shader_access.primary_cmd_buf.bind.combined_image_sampler_immutable.compute.descriptor_array.1d_array",
    "dEQP-VK.api.command_buffers.allocate_many_secondary",
    "dEQP-VK.api.command_buffers.allocate_single_primary",
    # Wave-5: Renderpass, Dynamic Rendering & Headless WSI Swapchain
    "dEQP-VK.api.pipeline.renderpass.destroy_pipeline_renderpass",
    "dEQP-VK.api.pipeline.renderpass.framebuffer_compatible_renderpass",
    "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.basic_draw.draw.line_list.1",
    "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.basic_draw.draw.line_strip.1",
    "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.basic_draw.draw.triangle_list.1",
    "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.basic_draw.draw.triangle_strip.1",
    "dEQP-VK.wsi.headless.colorspace.basic",
    "dEQP-VK.wsi.headless.swapchain.create.clipped",
    "dEQP-VK.wsi.headless.swapchain.create.composite_alpha",
    "dEQP-VK.wsi.headless.swapchain.create.exclusive_nonzero_queues",
    "dEQP-VK.wsi.headless.swapchain.create.image_array_layers",
    "dEQP-VK.wsi.headless.swapchain.create.image_extent",
    "dEQP-VK.wsi.headless.swapchain.create.image_format",
    "dEQP-VK.wsi.headless.swapchain.acquire.too_many",
    "dEQP-VK.wsi.headless.swapchain.acquire.too_many_timeout",
]



# Wave-6 (Checkpoint v58): Extended Compute, Shared Memory, Subgroup Barriers/Arithmetic,
# Image Clearing, Renderpass Strip, and Dynamic Rendering Point List (16 cases).
WAVE6_CASES: List[str] = [
    "dEQP-VK.subgroups.basic.compute.subgroupmemorybarrier",
    "dEQP-VK.subgroups.basic.compute.subgroupmemorybarrierbuffer",
    "dEQP-VK.subgroups.basic.compute.subgroupmemorybarriershared",
    "dEQP-VK.subgroups.arithmetic.compute.subgroupadd_uint",
    "dEQP-VK.subgroups.arithmetic.compute.subgroupmin_int",
    "dEQP-VK.compute.pipeline.basic.ubo_to_ssbo_single_invocation",
    "dEQP-VK.compute.pipeline.basic.copy_ssbo_single_invocation",
    "dEQP-VK.compute.pipeline.basic.copy_ssbo_multiple_invocations",
    "dEQP-VK.compute.pipeline.basic.copy_ssbo_multiple_groups",
    "dEQP-VK.compute.pipeline.basic.shared_var_single_invocation",
    "dEQP-VK.compute.pipeline.basic.shared_var_single_group",
    "dEQP-VK.compute.pipeline.basic.ssbo_local_barrier_single_group",
    "dEQP-VK.api.image_clearing.core.clear_color_image.2d.optimal.single_layer.r8g8b8a8_unorm",
    "dEQP-VK.api.image_clearing.core.clear_color_image.2d.linear.single_layer.r8g8b8a8_unorm",
    "dEQP-VK.draw.renderpass.simple_draw.simple_draw_triangle_strip",
    "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.basic_draw.draw.point_list.1",
]

WAVE7_CASES: List[str] = [
    # Compute subgroup shuffle, clustered, and quad operations (10 cases)
    "dEQP-VK.subgroups.shuffle.compute.subgroupshuffle_uint",
    "dEQP-VK.subgroups.shuffle.compute.subgroupshuffle_float",
    "dEQP-VK.subgroups.shuffle.compute.subgroupshuffleup_uint",
    "dEQP-VK.subgroups.shuffle.compute.subgroupshuffledown_uint",
    "dEQP-VK.subgroups.clustered.compute.subgroupclusteredadd_uint",
    "dEQP-VK.subgroups.clustered.compute.subgroupclusteredadd_float",
    "dEQP-VK.subgroups.clustered.compute.subgroupclusteredmax_int",
    "dEQP-VK.subgroups.quad.compute.subgroupquadbroadcast_uint",
    "dEQP-VK.subgroups.quad.compute.subgroupquadswaphorizontal_uint",
    "dEQP-VK.subgroups.quad.compute.subgroupquadswapvertical_float",
    # 3D and cube texture sampling (8 cases)
    "dEQP-VK.texture.filtering.3d.combinations.nearest.nearest.clamp_to_edge.clamp_to_edge.clamp_to_edge",
    "dEQP-VK.texture.filtering.3d.combinations.linear.linear.clamp_to_edge.clamp_to_edge.clamp_to_edge",
    "dEQP-VK.texture.filtering.3d.combinations.nearest.nearest.repeat.repeat.repeat",
    "dEQP-VK.texture.filtering.3d.combinations.linear.linear.repeat.repeat.repeat",
    "dEQP-VK.texture.filtering.3d.combinations.nearest.nearest.mirrored_repeat.mirrored_repeat.mirrored_repeat",
    "dEQP-VK.texture.filtering.cube.combinations.nearest.nearest.clamp_to_edge.clamp_to_edge.seamless",
    "dEQP-VK.texture.filtering.cube.combinations.nearest.nearest.clamp_to_edge.clamp_to_edge.non_seamless",
    "dEQP-VK.texture.filtering.cube.combinations.linear.linear.clamp_to_edge.clamp_to_edge.non_seamless",
    # Dynamic rendering draws and multi-clear passes (6 cases)
    "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.simple_draw.simple_draw_triangle_list",
    "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.simple_draw.simple_draw_triangle_strip",
    "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.simple_draw.simple_draw_instanced_triangle_list",
    "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.basic_draw.draw.triangle_list.1",
    "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.multiple_clears_within_render_pass.clear_clear_c_r8g8b8a8_unorm_big_triangle",
    "dEQP-VK.draw.dynamic_rendering.primary_cmd_buff.multiple_clears_within_render_pass.clear_clear_c_r8g8b8a8_unorm_triangles",
]



WAVE8_CASES: List[str] = [
    # Indirect indexed draw & multi-draw (3 cases)
    "dEQP-VK.draw.renderpass.indirect_draw.indexed.indirect_draw.triangle_list",
    "dEQP-VK.draw.renderpass.indirect_draw.indexed.indirect_draw.triangle_list_multi_draw",
    "dEQP-VK.draw.renderpass.indirect_draw.indexed.indirect_draw.triangle_strip",
    # Synchronization2 binary semaphore, fence & barrier (3 cases)
    "dEQP-VK.synchronization2.op.single_queue.binary_semaphore.write_copy_buffer_read_copy_buffer.buffer_16384",
    "dEQP-VK.synchronization2.op.single_queue.fence.write_fill_buffer_read_copy_buffer.buffer_16384",
    "dEQP-VK.synchronization2.op.single_queue.barrier.write_fill_buffer_read_copy_buffer.buffer_16384",
    # Compute SSBO atomic operations (3 cases)
    "dEQP-VK.glsl.atomic_operations.add_unsigned_compute",
    "dEQP-VK.glsl.atomic_operations.min_signed_compute",
    "dEQP-VK.glsl.atomic_operations.comp_swap_unsigned_compute",
    # Dynamic state: viewport, scissor & blend constants (3 cases)
    "dEQP-VK.dynamic_state.monolithic.vp_state.viewport",
    "dEQP-VK.dynamic_state.monolithic.vp_state.scissor",
    "dEQP-VK.dynamic_state.monolithic.cb_state.blend_constants",
]


WAVE9_CASES: List[str] = [
    # Storage image load/store (3 cases)
    "dEQP-VK.image.load_store.with_format.2d.r32_uint",
    "dEQP-VK.image.load_store.with_format.2d.r32_sfloat",
    "dEQP-VK.image.load_store.with_format.2d.r8g8b8a8_unorm",
    # Storage image atomic operations (3 cases)
    "dEQP-VK.image.atomic_operations.add.2d.notransfer.normal_read.normal_img.r32ui_end_result",
    "dEQP-VK.image.atomic_operations.exchange.2d.notransfer.normal_read.normal_img.r32ui_end_result",
    "dEQP-VK.image.atomic_operations.compare_exchange.2d.notransfer.normal_read.normal_img.r32ui_end_result",
    # Multisample resolve (3 cases)
    "dEQP-VK.api.copy_and_blit.core.resolve_image.whole_array_image.4_bit",
    "dEQP-VK.api.copy_and_blit.core.resolve_image.whole_array_image.8_bit",
    "dEQP-VK.api.copy_and_blit.core.resolve_image.whole_array_image.32_bit",
    # Push descriptors & indirect compute dispatch (3 cases)
    "dEQP-VK.api.descriptor_set.descriptor_set_layout.empty_set.push_descriptor",
    "dEQP-VK.compute.pipeline.indirect_dispatch.upload_buffer.multi_dispatch",
    "dEQP-VK.compute.pipeline.indirect_dispatch.upload_buffer.large_offset_multiple_invocations",
]


WAVE10_CASES: List[str] = [
    # Image blits & depth/stencil clear (3 cases)
    "dEQP-VK.api.copy_and_blit.core.blit_image.all_formats.color.2d.r8g8b8a8_unorm.r8g8b8a8_unorm.optimal_optimal_nearest",
    "dEQP-VK.api.copy_and_blit.core.blit_image.all_formats.color.2d.r8g8b8a8_unorm.r8g8b8a8_unorm.optimal_optimal_linear",
    "dEQP-VK.api.image_clearing.core.clear_depth_stencil_image.2d.multiple_layers.d16_unorm",
    # Subgroup vote & ballot (3 cases)
    "dEQP-VK.subgroups.vote.compute.subgroupall_uint",
    "dEQP-VK.subgroups.vote.compute.subgroupallequal_bool",
    "dEQP-VK.subgroups.ballot.compute.compute",
    # Compute bitwise SSBO atomics (3 cases)
    "dEQP-VK.glsl.atomic_operations.and_unsigned_compute",
    "dEQP-VK.glsl.atomic_operations.or_unsigned_compute",
    "dEQP-VK.glsl.atomic_operations.xor_unsigned_compute",
    # Instanced draw & depth clamp/clip (3 cases)
    "dEQP-VK.draw.renderpass.simple_draw.simple_draw_instanced_triangle_strip",
    "dEQP-VK.pipeline.monolithic.depth.depth_clamp_zero_one.d32_sfloat_no_clamp_no_clip",
    "dEQP-VK.pipeline.monolithic.depth.depth_clamp_zero_one.d32_sfloat_s8_uint_no_clamp_no_clip",
]


def _prepend_sanitizer_preload(existing_preload: str, emu_so: Path) -> str:
    """Preserve any ASan runtime already in LD_PRELOAD ahead of the emulator shim."""
    asan_entries = [
        tok for tok in existing_preload.replace(":", " ").split()
        if "asan" in Path(tok).name.lower()
    ]
    return ":".join([*asan_entries, str(emu_so)])


def build_icd_env(
    icd: str,
    repo_root: Path,
    build_dir: Path,
    prebuilts_dir: Path,
    log_level: str,
) -> Dict[str, str]:
    env = os.environ.copy()
    env["MALI_EMU_LOG_LEVEL"] = log_level
    if icd == "panvk":
        panfrost_icd = prebuilts_dir / "vulkan_panfrost/headless/panfrost_devenv_icd.x86_64.json"
        if not panfrost_icd.is_file():
            raise FileNotFoundError(
                f"Panfrost headless ICD not found at {panfrost_icd}. "
                "Run `python3 tools/setup_prebuilts.py` first."
            )
        env["VK_ICD_FILENAMES"] = str(panfrost_icd)
        env["PAN_I_WANT_A_BROKEN_VULKAN_DRIVER"] = "1"
        env["PANTHOR_EMU_FW_DIR"] = str(repo_root / "firmware")
        env["LD_PRELOAD"] = _prepend_sanitizer_preload(env.get("LD_PRELOAD", ""), build_dir / "libpanthor_emu.so")
        env.pop("MALI_VULKAN_ICD_AUTO_BOOTSTRAP", None)
        env.pop("MALI_VULKAN_ICD_DDK_SO", None)
    elif icd == "ddk_r54p3":
        ddk_dir = prebuilts_dir / "ddk_r54p3_vulkan_icd"
        ddk_icd = ddk_dir / "mali_google_r54p3_icd_kbase_direct.x86_64.json"
        if not ddk_icd.is_file():
            raise FileNotFoundError(
                f"DDK r54p3 ICD not found at {ddk_icd}. "
                "Run `python3 tools/setup_prebuilts.py` first."
            )
        env["VK_ICD_FILENAMES"] = str(ddk_icd)
        env["MALI_VULKAN_ICD_AUTO_BOOTSTRAP"] = "1"
        env["MALI_VULKAN_ICD_DDK_SO"] = str(ddk_dir / "libGLES_mali.so")
        ld_lib = f"{ddk_dir}:{build_dir / 'mali_kbase_ko'}"
        if env.get("LD_LIBRARY_PATH"):
            ld_lib = f"{ld_lib}:{env['LD_LIBRARY_PATH']}"
        env["LD_LIBRARY_PATH"] = ld_lib
        env["LD_PRELOAD"] = _prepend_sanitizer_preload(env.get("LD_PRELOAD", ""), build_dir / "mali_kbase_ko/libmali_kbase_emu.so")
    else:
        raise ValueError(f"Unknown ICD: {icd}")
    return env


def parse_deqp_result(stdout: str, stderr: str, returncode: int, timed_out: bool) -> Dict[str, Any]:
    if timed_out:
        return {"status": "TIMEOUT", "detail": "killed via SIGKILL after timeout"}

    if returncode < 0:
        sig_num = -returncode
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            sig_name = f"SIG{sig_num}"
        return {"status": "CRASH", "detail": f"terminated by {sig_name}"}

    m = re.search(
        r"^.*\s+(Pass|Fail|NotSupported|QualityWarning|CompatibilityWarning|InternalError|ResourceError)\s*\(([^)]*)\)",
        stdout,
        re.M,
    )
    if m:
        raw_status = m.group(1)
        reason = m.group(2).strip()
        status_map = {
            "Pass": "PASS",
            "Fail": "FAIL",
            "NotSupported": "NOT_SUPPORTED",
            "QualityWarning": "WARNING",
            "CompatibilityWarning": "WARNING",
            "InternalError": "INTERNAL_ERROR",
            "ResourceError": "RESOURCE_ERROR",
        }
        return {"status": status_map[raw_status], "detail": reason}

    if "Test run totals:" in stdout and "Passed:        0/0" in stdout:
        return {"status": "MISSING_CASE", "detail": "0/0 cases matched"}

    if returncode != 0:
        tail = (stderr or stdout).strip().splitlines()[-3:]
        return {"status": "CRASH", "detail": f"rc={returncode}: {' | '.join(tail)}"}

    return {"status": "UNKNOWN", "detail": "no dEQP status line found"}


def run_single_case(
    deqp_bin: Path,
    case_name: str,
    env: Dict[str, str],
    timeout_s: float,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    cmd = [
        str(deqp_bin),
        f"--deqp-case={case_name}",
        "--deqp-log-filename=/dev/null",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(deqp_bin.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    timed_out = False
    stdout = ""
    stderr = ""
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
    elapsed = round(time.monotonic() - t0, 3)
    parsed = parse_deqp_result(stdout, stderr, proc.returncode if proc.returncode is not None else -9, timed_out)
    parsed["elapsed_s"] = elapsed
    parsed["returncode"] = proc.returncode
    if parsed["status"] in ("CRASH", "TIMEOUT", "INTERNAL_ERROR", "RESOURCE_ERROR"):
        err_lines = [ln for ln in (stderr + "\n" + stdout).splitlines() if ln.strip()]
        parsed["tail"] = err_lines[-12:]
    return parsed


def main() -> int:
    repo_root_default = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Freeze-proof headless Vulkan CTS runner using third_party/prebuilts/."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=repo_root_default,
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="CMake build directory (default: <repo-root>/build).",
    )
    parser.add_argument(
        "--prebuilts-dir",
        type=Path,
        default=None,
        help="Prebuilts root (default: <repo-root>/third_party/prebuilts).",
    )
    parser.add_argument(
        "--deqp-bin",
        type=Path,
        default=None,
        help="Path to deqp-vk binary (default: <prebuilts>/vkcts/external/vulkancts/modules/vulkan/deqp-vk).",
    )
    parser.add_argument("--icd", choices=["panvk", "ddk_r54p3", "both"], default="both")
    parser.add_argument("--timeout", type=float, default=8.0, help="Per-case timeout in seconds (default: 8.0).")
    parser.add_argument("--log-level", default="error", help="MALI_EMU_LOG_LEVEL (default: error).")
    parser.add_argument("--cases-file", type=Path, default=None, help="Optional newline-separated cases file.")
    parser.add_argument("--case", action="append", default=[], help="Specific case(s) to run.")
    parser.add_argument("--wave6", action="store_true", help="Run the 16-case Wave-6 expansion suite.")
    parser.add_argument("--wave7", action="store_true", help="Run the 24-case Wave-7 expansion suite (subgroups, 3D/cube textures, dynamic rendering).")
    parser.add_argument("--wave8", action="store_true", help="Run the 12-case Wave-8 expansion suite (indirect draw, sync2, compute atomics, dynamic state).")
    parser.add_argument("--wave9", action="store_true", help="Run the 12-case Wave-9 expansion suite (storage image load/store & atomics, MSAA resolve, push descriptors, indirect compute).")
    parser.add_argument("--wave10", action="store_true", help="Run the 12-case Wave-10 expansion suite (AFBC blits, depth clear, subgroup vote/ballot, bitwise atomics, depth clamp/clip).")
    parser.add_argument("--all-waves", action="store_true", help="Run Wave-1..5 (160) + Wave-6 (16) + Wave-7 (24) + Wave-8 (12) + Wave-9 (12) + Wave-10 (12) = 236 cases.")
    parser.add_argument("--filter", default="", help="Optional substring filter on selected cases.")
    parser.add_argument("--out-json", type=Path, default=None, help="Write full JSON report here.")
    parser.add_argument(
        "--known-external",
        type=str,
        default=None,
        help="Path to JSON manifest of known non-emulator/external exclusions (auto-loads tests/ddk_oracle_known_external.json for ddk_r54p3 if present; pass 'none' to disable).",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    build_dir = (args.build_dir or (repo_root / "build")).resolve()
    prebuilts_dir = (args.prebuilts_dir or (repo_root / "third_party/prebuilts")).resolve()
    deqp_bin = (
        args.deqp_bin
        or (prebuilts_dir / "vkcts/external/vulkancts/modules/vulkan/deqp-vk")
    ).resolve()

    if not deqp_bin.is_file():
        print(
            f"ERROR: deqp-vk binary not found at {deqp_bin}. "
            "Run `python3 tools/setup_prebuilts.py` first.",
            file=sys.stderr,
        )
        return 2

    if args.case:
        cases = args.case
    elif args.cases_file:
        cases = [
            ln.strip()
            for ln in args.cases_file.read_text().splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
    else:
        if args.all_waves:
            cases = DEFAULT_CASES + WAVE6_CASES + WAVE7_CASES + WAVE8_CASES + WAVE9_CASES + WAVE10_CASES
        elif args.wave10:
            cases = WAVE10_CASES
        elif args.wave9:
            cases = WAVE9_CASES
        elif args.wave8:
            cases = WAVE8_CASES
        elif args.wave7:
            cases = WAVE7_CASES
        elif args.wave6:
            cases = WAVE6_CASES
        else:
            cases = DEFAULT_CASES
        if args.filter:
            cases = [c for c in cases if args.filter in c]

    icds = ["panvk", "ddk_r54p3"] if args.icd == "both" else [args.icd]
    envs = {
        icd: build_icd_env(icd, repo_root, build_dir, prebuilts_dir, args.log_level)
        for icd in icds
    }

    known_external_by_icd: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if args.known_external != "none":
        manifest_path: Optional[Path] = None
        if args.known_external:
            manifest_path = Path(args.known_external).resolve()
        elif "ddk_r54p3" in icds:
            default_manifest = repo_root / "tests/ddk_oracle_known_external.json"
            if default_manifest.is_file():
                manifest_path = default_manifest
        if manifest_path is not None:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_icd = manifest.get("icd", "ddk_r54p3")
            known_external_by_icd[manifest_icd] = manifest.get("cases", {})

    results: List[Dict[str, Any]] = []
    counts: Dict[str, Dict[str, int]] = {icd: {} for icd in icds}
    known_ext_counts: Dict[str, Dict[str, int]] = {
        icd: {"known_external": 0, "emulator_attributed": 0} for icd in icds
    }

    for idx, case_name in enumerate(cases, 1):
        row: Dict[str, Any] = {"case": case_name}
        parts = [f"[{idx:03d}/{len(cases):03d}] {case_name}"]
        for icd in icds:
            res = run_single_case(deqp_bin, case_name, envs[icd], args.timeout)
            st = res["status"]
            ext_entry = known_external_by_icd.get(icd, {}).get(case_name)
            tag = ""
            if ext_entry and st != "PASS" and st == ext_entry.get("expected_status"):
                res["known_external"] = True
                res["known_external_category"] = ext_entry.get("category", "external")
                known_ext_counts[icd]["known_external"] += 1
                tag = "[known-external]"
            elif st not in ("PASS", "NOT_SUPPORTED", "WARNING"):
                known_ext_counts[icd]["emulator_attributed"] += 1
            row[icd] = res
            counts[icd][st] = counts[icd].get(st, 0) + 1
            parts.append(f"{icd}={st}{tag}({res['elapsed_s']:.2f}s)")
        print(" | ".join(parts), flush=True)
        results.append(row)

    print("\n=== SUMMARY ===")
    for icd in icds:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(counts[icd].items()))
        if icd in known_external_by_icd:
            ext_n = known_ext_counts[icd]["known_external"]
            emu_n = known_ext_counts[icd]["emulator_attributed"]
            summary += f" | known_external={ext_n}, emulator_attributed={emu_n}"
        print(f"  {icd:10s}: {summary}")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {"counts": counts, "results": results}
        if known_external_by_icd:
            payload["known_external_summary"] = {
                icd: known_ext_counts[icd] for icd in icds if icd in known_external_by_icd
            }
        args.out_json.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote JSON report to {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

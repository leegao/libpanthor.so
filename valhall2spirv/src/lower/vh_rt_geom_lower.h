#pragma once

#include "frontend/vh_cfg.h"
#include "ir/spv_module.h"
#include "lower/vh_combinators.h"

namespace v2s {

/** Returns true if `insn` is one of the 6 `VH_LDISP_RT_GEOM` instructions. */
bool vh_is_supported_rt_geom(const VhInsn &insn) noexcept;

/**
 * Lowers the 6 Valhall ray-tracing and geometry-transform instructions
 * (`RT_RAY_BOX`, `RT_RAY_TRI`, `RT_RAY_TRI_CO`, `VIEWPORT_TRANSFORM`,
 * `VIEWPORT_TRANSFORM_W1`, `VIEWPORT_TRANSFORM_Z0W1`) to pure Vulkan 1.3
 * core SPIR-V arithmetic so they execute identically on Lavapipe and
 * hardware ICDs without requiring `SPV_KHR_ray_query`.
 */
class VhRtGeomLower {
public:
    explicit VhRtGeomLower(SpvModule &mod) noexcept : mod_(mod) {}

    /** Lowers a single `VH_LDISP_RT_GEOM` instruction. */
    bool lower_insn(VhLowerCtx &ctx, const VhInsn &insn);

private:
    bool lower_rt_ray_box(VhLowerCtx &ctx, const VhInsn &insn);
    bool lower_rt_ray_tri(VhLowerCtx &ctx, const VhInsn &insn, bool cull_backface);
    bool lower_viewport_transform(VhLowerCtx &ctx, const VhInsn &insn, bool force_w1, bool force_z0);

    SpvId read_f32_reg(VhLowerCtx &ctx, uint8_t reg);
    void write_f32_reg(VhLowerCtx &ctx, uint8_t reg, SpvId fval);

    SpvModule &mod_;
};

}  // namespace v2s

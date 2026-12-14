#include "lower/vh_rt_geom_lower.h"

#include "valhall_spirv_lower_gen.h"

#include <cmath>
#include <cstdint>

namespace v2s {

bool vh_is_supported_rt_geom(const VhInsn &insn) noexcept {
    if (insn.opcode >= kVhTotalSpecs) return false;
    return kVhLowerRules[insn.opcode].dispatch == VH_LDISP_RT_GEOM;
}

SpvId VhRtGeomLower::read_f32_reg(VhLowerCtx &ctx, uint8_t reg) {
    const uint8_t r = static_cast<uint8_t>(reg & 0x3Fu);
    return mod_.emit_bitcast(ctx.t_f32(), ctx.regs().read_gpr32(r));
}

void VhRtGeomLower::write_f32_reg(VhLowerCtx &ctx, uint8_t reg, SpvId fval) {
    const uint8_t r = static_cast<uint8_t>(reg & 0x3Fu);
    ctx.regs().write_gpr32(r, mod_.emit_bitcast(ctx.t_u32(), fval));
}

bool VhRtGeomLower::lower_rt_ray_box(VhLowerCtx &ctx, const VhInsn &insn) {
    // Slab intersection test:
    // Inputs packed in staging/source registers:
    //   ray origin  = (sr+0, sr+1, sr+2), ray inv_dir = (sr+3, sr+4, sr+5)
    //   aabb min    = (src0+0, src0+1, src0+2), aabb max = (src1+0, src1+1, src1+2)
    // Outputs written to staging register tuple @sr..sr+2:
    //   sr+0 = hit mask (0xFFFFFFFFu if t_enter <= t_exit && t_exit >= 0.0f, else 0u)
    //   sr+1 = t_enter (f32)
    //   sr+2 = t_exit  (f32)
    const SpvTypeId t_f32 = ctx.t_f32();
    const SpvTypeId t_u32 = ctx.t_u32();
    const SpvTypeId t_bool = ctx.t_bool();

    const uint8_t sr = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint8_t s0 = (insn.num_srcs >= 1u && insn.src[0] < 0x80u) ? static_cast<uint8_t>(insn.src[0] & 0x3Fu) : 0u;

    const SpvId ox = read_f32_reg(ctx, sr);
    const SpvId oy = read_f32_reg(ctx, static_cast<uint8_t>(sr + 1u));
    const SpvId oz = read_f32_reg(ctx, static_cast<uint8_t>(sr + 2u));
    const SpvId ix = read_f32_reg(ctx, static_cast<uint8_t>(sr + 3u));
    const SpvId iy = read_f32_reg(ctx, static_cast<uint8_t>(sr + 4u));
    const SpvId iz = read_f32_reg(ctx, static_cast<uint8_t>(sr + 5u));

    const SpvId bmin_x = read_f32_reg(ctx, s0);
    const SpvId bmin_y = read_f32_reg(ctx, static_cast<uint8_t>(s0 + 1u));
    const SpvId bmin_z = read_f32_reg(ctx, static_cast<uint8_t>(s0 + 2u));
    const SpvId bmax_x = read_f32_reg(ctx, static_cast<uint8_t>(s0 + 3u));
    const SpvId bmax_y = read_f32_reg(ctx, static_cast<uint8_t>(s0 + 4u));
    const SpvId bmax_z = read_f32_reg(ctx, static_cast<uint8_t>(s0 + 5u));

    auto fmin2 = [&](SpvId a, SpvId b) {
        const SpvId args[2] = {a, b};
        return mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::FMin, args);
    };
    auto fmax2 = [&](SpvId a, SpvId b) {
        const SpvId args[2] = {a, b};
        return mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::FMax, args);
    };
    auto slab_axis = [&](SpvId orig, SpvId inv_d, SpvId lo, SpvId hi, SpvId &tmin, SpvId &tmax) {
        const SpvId t0 = mod_.emit_f_mul(t_f32, mod_.emit_f_sub(t_f32, lo, orig), inv_d);
        const SpvId t1 = mod_.emit_f_mul(t_f32, mod_.emit_f_sub(t_f32, hi, orig), inv_d);
        tmin = fmin2(t0, t1);
        tmax = fmax2(t0, t1);
    };

    SpvId tx0{0u}, tx1{0u}, ty0{0u}, ty1{0u}, tz0{0u}, tz1{0u};
    slab_axis(ox, ix, bmin_x, bmax_x, tx0, tx1);
    slab_axis(oy, iy, bmin_y, bmax_y, ty0, ty1);
    slab_axis(oz, iz, bmin_z, bmax_z, tz0, tz1);

    const SpvId t_enter = fmax2(fmax2(tx0, ty0), tz0);
    const SpvId t_exit = fmin2(fmin2(tx1, ty1), tz1);

    const SpvId f_zero = mod_.const_f32(0.0f);
    const SpvId le = mod_.emit_f_ord_less_than_equal(t_bool, t_enter, t_exit);
    const SpvId ge = mod_.emit_f_ord_greater_than_equal(t_bool, t_exit, f_zero);
    const SpvId hit = mod_.emit_logical_and(t_bool, le, ge);
    const SpvId hit_u32 = mod_.emit_select(t_u32, hit, mod_.const_u32(0xFFFFFFFFu), mod_.const_u32(0u));

    ctx.regs().write_gpr32(sr, hit_u32);
    if (sr + 1u < 64u) write_f32_reg(ctx, static_cast<uint8_t>(sr + 1u), t_enter);
    if (sr + 2u < 64u) write_f32_reg(ctx, static_cast<uint8_t>(sr + 2u), t_exit);
    return !mod_.oom();
}

bool VhRtGeomLower::lower_rt_ray_tri(VhLowerCtx &ctx, const VhInsn &insn, bool cull_backface) {
    // Möller–Trumbore ray-triangle intersection:
    //   ray origin = (sr+0..2), ray dir = (sr+3..5)
    //   v0 = (src0+0..2), e1 = (src1+0..2), e2 = (src1+3..5)
    // Outputs to @sr..sr+3:
    //   sr+0 = hit mask (0xFFFFFFFFu on hit, 0u on miss)
    //   sr+1 = t, sr+2 = u, sr+3 = v
    const SpvTypeId t_f32 = ctx.t_f32();
    const SpvTypeId t_u32 = ctx.t_u32();
    const SpvTypeId t_bool = ctx.t_bool();

    const uint8_t sr = static_cast<uint8_t>((insn.raw >> 40) & 0x3Fu);
    const uint8_t s0 = (insn.num_srcs >= 1u && insn.src[0] < 0x80u) ? static_cast<uint8_t>(insn.src[0] & 0x3Fu) : 0u;
    const uint8_t s1 = (insn.num_srcs >= 2u && insn.src[1] < 0x80u) ? static_cast<uint8_t>(insn.src[1] & 0x3Fu) : 4u;

    const SpvId ox = read_f32_reg(ctx, sr);
    const SpvId oy = read_f32_reg(ctx, static_cast<uint8_t>(sr + 1u));
    const SpvId oz = read_f32_reg(ctx, static_cast<uint8_t>(sr + 2u));
    const SpvId dx = read_f32_reg(ctx, static_cast<uint8_t>(sr + 3u));
    const SpvId dy = read_f32_reg(ctx, static_cast<uint8_t>(sr + 4u));
    const SpvId dz = read_f32_reg(ctx, static_cast<uint8_t>(sr + 5u));

    const SpvId v0x = read_f32_reg(ctx, s0);
    const SpvId v0y = read_f32_reg(ctx, static_cast<uint8_t>(s0 + 1u));
    const SpvId v0z = read_f32_reg(ctx, static_cast<uint8_t>(s0 + 2u));

    const SpvId e1x = read_f32_reg(ctx, s1);
    const SpvId e1y = read_f32_reg(ctx, static_cast<uint8_t>(s1 + 1u));
    const SpvId e1z = read_f32_reg(ctx, static_cast<uint8_t>(s1 + 2u));
    const SpvId e2x = read_f32_reg(ctx, static_cast<uint8_t>(s1 + 3u));
    const SpvId e2y = read_f32_reg(ctx, static_cast<uint8_t>(s1 + 4u));
    const SpvId e2z = read_f32_reg(ctx, static_cast<uint8_t>(s1 + 5u));

    auto cross3 = [&](SpvId ax, SpvId ay, SpvId az, SpvId bx, SpvId by, SpvId bz,
                      SpvId &cx, SpvId &cy, SpvId &cz) {
        cx = mod_.emit_f_sub(t_f32, mod_.emit_f_mul(t_f32, ay, bz), mod_.emit_f_mul(t_f32, az, by));
        cy = mod_.emit_f_sub(t_f32, mod_.emit_f_mul(t_f32, az, bx), mod_.emit_f_mul(t_f32, ax, bz));
        cz = mod_.emit_f_sub(t_f32, mod_.emit_f_mul(t_f32, ax, by), mod_.emit_f_mul(t_f32, ay, bx));
    };
    auto dot3 = [&](SpvId ax, SpvId ay, SpvId az, SpvId bx, SpvId by, SpvId bz) -> SpvId {
        return mod_.emit_f_add(
            t_f32,
            mod_.emit_f_add(t_f32, mod_.emit_f_mul(t_f32, ax, bx), mod_.emit_f_mul(t_f32, ay, by)),
            mod_.emit_f_mul(t_f32, az, bz));
    };

    SpvId px{0u}, py{0u}, pz{0u};
    cross3(dx, dy, dz, e2x, e2y, e2z, px, py, pz);
    const SpvId det = dot3(e1x, e1y, e1z, px, py, pz);

    const SpvId f_zero = mod_.const_f32(0.0f);
    const SpvId f_one = mod_.const_f32(1.0f);
    const SpvId eps = mod_.const_f32(1e-7f);
    const SpvId det_ok = cull_backface
        ? mod_.emit_f_ord_greater_than(t_bool, det, eps)
        : mod_.emit_f_ord_greater_than(t_bool, [&]() { const SpvId a[1] = {det}; return mod_.emit_glsl_ext(t_f32, spv::GLSLstd450::FAbs, a); }(), eps);

    const SpvId safe_det = mod_.emit_select(t_f32, det_ok, det, f_one);
    const SpvId inv_det = mod_.emit_f_div(t_f32, f_one, safe_det);

    const SpvId tx = mod_.emit_f_sub(t_f32, ox, v0x);
    const SpvId ty = mod_.emit_f_sub(t_f32, oy, v0y);
    const SpvId tz = mod_.emit_f_sub(t_f32, oz, v0z);
    const SpvId u = mod_.emit_f_mul(t_f32, dot3(tx, ty, tz, px, py, pz), inv_det);

    SpvId qx{0u}, qy{0u}, qz{0u};
    cross3(tx, ty, tz, e1x, e1y, e1z, qx, qy, qz);
    const SpvId v = mod_.emit_f_mul(t_f32, dot3(dx, dy, dz, qx, qy, qz), inv_det);
    const SpvId t = mod_.emit_f_mul(t_f32, dot3(e2x, e2y, e2z, qx, qy, qz), inv_det);

    const SpvId u_ok = mod_.emit_logical_and(
        t_bool,
        mod_.emit_f_ord_greater_than_equal(t_bool, u, f_zero),
        mod_.emit_f_ord_less_than_equal(t_bool, u, f_one));
    const SpvId v_ok = mod_.emit_logical_and(
        t_bool,
        mod_.emit_f_ord_greater_than_equal(t_bool, v, f_zero),
        mod_.emit_f_ord_less_than_equal(t_bool, mod_.emit_f_add(t_f32, u, v), f_one));
    const SpvId t_ok = mod_.emit_f_ord_greater_than_equal(t_bool, t, f_zero);

    const SpvId hit = mod_.emit_logical_and(
        t_bool, det_ok, mod_.emit_logical_and(t_bool, u_ok, mod_.emit_logical_and(t_bool, v_ok, t_ok)));
    const SpvId hit_u32 = mod_.emit_select(t_u32, hit, mod_.const_u32(0xFFFFFFFFu), mod_.const_u32(0u));

    ctx.regs().write_gpr32(sr, hit_u32);
    if (sr + 1u < 64u) write_f32_reg(ctx, static_cast<uint8_t>(sr + 1u), t);
    if (sr + 2u < 64u) write_f32_reg(ctx, static_cast<uint8_t>(sr + 2u), u);
    if (sr + 3u < 64u) write_f32_reg(ctx, static_cast<uint8_t>(sr + 3u), v);
    return !mod_.oom();
}

bool VhRtGeomLower::lower_viewport_transform(VhLowerCtx &ctx,
                                             const VhInsn &insn,
                                             bool force_w1,
                                             bool force_z0) {
    // Perspective divide on clip-space coordinates starting at src0:
    //   (x, y, z, w) -> (x * inv_w, y * inv_w, z * inv_w, inv_w)
    // Specializations:
    //   VIEWPORT_TRANSFORM_W1:   w = 1.0 (inv_w = 1.0)
    //   VIEWPORT_TRANSFORM_Z0W1: z = 0.0, w = 1.0
    const SpvTypeId t_f32 = ctx.t_f32();
    const uint8_t s0 = (insn.num_srcs >= 1u && insn.src[0] < 0x80u) ? static_cast<uint8_t>(insn.src[0] & 0x3Fu) : 0u;
    const uint8_t dst = (insn.dst < 64u) ? insn.dst : s0;

    const SpvId x = read_f32_reg(ctx, s0);
    const SpvId y = read_f32_reg(ctx, static_cast<uint8_t>(s0 + 1u));
    const SpvId z = force_z0 ? mod_.const_f32(0.0f)
                             : read_f32_reg(ctx, static_cast<uint8_t>(s0 + 2u));
    const SpvId f_one = mod_.const_f32(1.0f);
    SpvId inv_w = f_one;
    if (!force_w1) {
        const SpvId w = read_f32_reg(ctx, static_cast<uint8_t>(s0 + 3u));
        const SpvId nz = mod_.emit_f_ord_not_equal(ctx.t_bool(), w, mod_.const_f32(0.0f));
        const SpvId safe_w = mod_.emit_select(t_f32, nz, w, f_one);
        inv_w = mod_.emit_f_div(t_f32, f_one, safe_w);
    }

    const SpvId ox = force_w1 ? x : mod_.emit_f_mul(t_f32, x, inv_w);
    const SpvId oy = force_w1 ? y : mod_.emit_f_mul(t_f32, y, inv_w);
    const SpvId oz = (force_z0 || force_w1) ? z : mod_.emit_f_mul(t_f32, z, inv_w);

    write_f32_reg(ctx, dst, ox);
    if (dst + 1u < 64u) write_f32_reg(ctx, static_cast<uint8_t>(dst + 1u), oy);
    if (dst + 2u < 64u) write_f32_reg(ctx, static_cast<uint8_t>(dst + 2u), oz);
    if (dst + 3u < 64u) write_f32_reg(ctx, static_cast<uint8_t>(dst + 3u), inv_w);
    return !mod_.oom();
}

bool VhRtGeomLower::lower_insn(VhLowerCtx &ctx, const VhInsn &insn) {
    if (insn.opcode >= kVhTotalSpecs) return false;
    const VhLowerRule &rule = kVhLowerRules[insn.opcode];
    switch (rule.op) {
        case VH_LOP_RT_RAY_BOX:
            return lower_rt_ray_box(ctx, insn);
        case VH_LOP_RT_RAY_TRI:
            return lower_rt_ray_tri(ctx, insn, false);
        case VH_LOP_RT_RAY_TRI_CO:
            return lower_rt_ray_tri(ctx, insn, true);
        case VH_LOP_VIEWPORT_TRANSFORM:
            return lower_viewport_transform(ctx, insn, false, false);
        case VH_LOP_VIEWPORT_TRANSFORM_W1:
            return lower_viewport_transform(ctx, insn, true, false);
        case VH_LOP_VIEWPORT_TRANSFORM_Z0W1:
            return lower_viewport_transform(ctx, insn, true, true);
        default:
            return false;
    }
}

}  // namespace v2s
